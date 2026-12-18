#!/usr/bin/env python3
"""Drive-only 5-minute backtest: hydrate -> frozen-bundle replay -> stability/P&L report.

This is also the Cloud Run Job entrypoint. It reads the stored archive from Google
Drive (or a local mounted Drive), replays a *frozen* horizon bundle, and writes the
report to ``--out`` and optionally to
``production_data/backtests/intraday_5m/runs/<run_id>/``.

Frozen-bundle rule
------------------
A candidate retrained at a 350/150 cutoff is fit on the first 350 sessions only
(``retrain_to_close_job.py --horizon-model --target-session-date <cutoff>``). The last
150 sessions are therefore untouched by the fit and are the only ones evaluated. This
module refuses to run when the bundle's ``trained_through`` reaches into that holdout,
because replaying the live nightly champion over its own training window is in-sample.
Override only with ``--allow-in-sample``, which is recorded in ``run.json``.

The INDstocks fetch is never imported or called here. Missing bars are reported, not
repaired.
"""
from __future__ import annotations

import argparse
import io
import json
import sys
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import analyse_5m_stability as A
import audit_5m_leakage as L
import backtest_5m_hydrate as H
import replay_5m_predictions as RP
import retrain_to_close_job as R

IST = R.IST
RUN_FILE = "run.json"
DEFAULT_UPLOAD_PREFIX = "production_data/backtests/intraday_5m"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _run_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


# --------------------------------------------------------------------------------------
# bundle resolution
# --------------------------------------------------------------------------------------
def download_bundle(prefix: str, work: Path, *, run_id: str = "") -> tuple[Path, dict[str, Any]]:
    """Download a verified bundle from Drive.

    ``run_id`` selects ``<prefix>/runs/<run_id>/candidate_bundle.joblib`` (an unpromoted
    retrain candidate). Otherwise ``<prefix>/champion.json`` is read and verified.
    """
    import joblib

    import daily_cycle as D

    store = D.make_drive_store(prefix.strip().strip("/"))
    if run_id:
        rel = f"runs/{run_id}/candidate_bundle.joblib"
        blob = store.read(rel)
        if not blob:
            raise RuntimeError(f"bundle not found on Drive: {prefix}/{rel}")
        meta: dict[str, Any] = {"source": f"{prefix}/{rel}", "run_id": run_id}
        for name in ("retrain_status.json", "retrain_horizon_status.json", "training_report.json"):
            blob_doc = store.read(f"runs/{run_id}/{name}")
            if blob_doc:
                try:
                    meta[name.split(".")[0]] = json.loads(blob_doc)
                except ValueError:
                    pass
        # Record the sha the retrain computed for the uploaded file, so every nightly
        # replay of the same frozen candidate carries the same bundle_sha256.
        for key in ("retrain_horizon_status", "retrain_status"):
            status_doc = meta.get(key)
            if isinstance(status_doc, dict) and status_doc.get("candidate_bundle_sha256"):
                meta["bundle_sha256"] = str(status_doc["candidate_bundle_sha256"])
                break
    else:
        champ, bundle, err = D.load_champion_bundle(store)
        if err or not bundle:
            raise RuntimeError(f"no usable champion under {prefix}: {err}")
        buffer = io.BytesIO()
        joblib.dump(bundle, buffer)
        blob = buffer.getvalue()
        meta = {
            "source": f"{prefix}/champion.json",
            "version": champ.get("version"),
            "trained_through": champ.get("trained_through"),
            "bundle_sha256": champ.get("bundle_sha256"),
            "horizon_model": champ.get("horizon_model"),
        }

    path = work / "bundle.joblib"
    path.write_bytes(blob)
    meta.setdefault("bundle_sha256", "")
    return path, meta


def candidate_metadata(meta: dict[str, Any], deploy: dict[str, Any]) -> dict[str, Any]:
    """Best-effort ``trained_through`` / version for an arbitrary bundle source."""
    out = dict(meta)
    statuses: list[dict[str, Any]] = []
    for key in ("retrain_horizon_status", "retrain_status"):
        value = meta.get(key) or {}
        if isinstance(value, str):
            try:
                value = json.loads(value)
            except ValueError:
                value = {}
        if isinstance(value, dict):
            statuses.append(value)
    report = meta.get("training_report") or {}
    if isinstance(report, str):
        try:
            report = json.loads(report)
        except ValueError:
            report = {}
    data = report.get("data") if isinstance(report, dict) else {}
    result = report.get("result") if isinstance(report, dict) else {}
    candidates = [
        *((status or {}).get("trained_through") for status in statuses),
        *((status or {}).get("covered_end") for status in statuses),
        (report or {}).get("trained_through") if isinstance(report, dict) else None,
        (result or {}).get("trained_through") if isinstance(result, dict) else None,
        (data or {}).get("last_session") if isinstance(data, dict) else None,
        (data or {}).get("end") if isinstance(data, dict) else None,
        deploy.get("trained_through"),
    ]
    for candidate in candidates:
        if candidate:
            out["trained_through"] = candidate
            break
    out.setdefault("trained_through", None)
    latest_status = statuses[0] if statuses else {}
    out.setdefault(
        "version",
        deploy.get("version") or latest_status.get("run_id") or meta.get("run_id") or "",
    )
    out.setdefault("horizon_model", bool(deploy.get("horizon_model")))
    return out


# --------------------------------------------------------------------------------------
# upload
# --------------------------------------------------------------------------------------
def upload_report(
    out_dir: Path,
    run_doc: dict[str, Any],
    *,
    prefix: str = DEFAULT_UPLOAD_PREFIX,
) -> dict[str, Any]:
    """Upload the small report artifacts (never the multi-GB ledger unless asked)."""
    from persistent_store import GoogleDriveStore

    store = GoogleDriveStore()
    run_id = run_doc["run_id"]
    base = f"{prefix.strip().strip('/')}/runs/{run_id}"
    uploaded: list[dict[str, Any]] = []
    names = [
        "summary.json",
        "verdict.json",
        "calendar.json",
        "universe.json",
        "leakage.json",
        "calibration.parquet",
        "flip_matrix.parquet",
        "lead_time.parquet",
        "equity.parquet",
    ]
    for name in names:
        path = out_dir / name
        if not path.is_file() or path.stat().st_size == 0:
            continue
        mime = "application/json" if path.suffix == ".json" else "application/octet-stream"
        result = store.upload_or_update(path, f"{base}/{name}", mime_type=mime)
        uploaded.append({"name": name, "remote_path": f"{base}/{name}", "drive_status": result.get("status")})

    latest = {**run_doc, "updated_at_utc": _now(), "remote_base": base, "artifacts": uploaded}
    latest_path = out_dir / "latest.json"
    latest_path.write_text(json.dumps(latest, indent=2, sort_keys=True, default=str), encoding="utf-8")
    store.upload_or_update(latest_path, f"{prefix.strip().strip('/')}/latest.json", mime_type="application/json")
    return {"remote_base": base, "uploaded": uploaded}


# --------------------------------------------------------------------------------------
# orchestration
# --------------------------------------------------------------------------------------
def run(
    work_root: str | Path,
    *,
    drive_root: str | Path | None = None,
    bundle_file: str | Path | None = None,
    bundle_prefix: str = "production_data/all_nse_horizon_champion",
    bundle_run: str = "",
    sessions: int = 500,
    holdout_sessions: int = 150,
    min_bars_per_session: int = H.BACKTEST_MIN_SESSION_BARS,
    universe: str = "pinned",
    max_symbols: int = 500,
    symbols: list[str] | None = None,
    horizons: list[str] | None = None,
    cost_bps: float = 30.0,
    trained_through: str = "",
    allow_in_sample: bool = False,
    allow_to_close: bool = False,
    upload_prefix: str = "",
    no_upload: bool = True,
    clean: bool = False,
    audit_only: bool = False,
) -> dict[str, Any]:
    """Run all three stages and return the run document."""
    work = Path(work_root).resolve()
    work.mkdir(parents=True, exist_ok=True)
    run_id = _run_id()
    started = _now()

    if bundle_file:
        bundle_path = Path(bundle_file).resolve()
        meta: dict[str, Any] = {"source": str(bundle_path)}
        for report_name, key in (("training_report.json", "training_report"),
                                 ("retrain_status.json", "retrain_status")):
            report_path = bundle_path.parent / report_name
            if report_path.is_file():
                try:
                    meta[key] = json.loads(report_path.read_text(encoding="utf-8"))
                except ValueError:
                    pass
    else:
        bundle_path, meta = download_bundle(bundle_prefix, work, run_id=bundle_run)

    deploy, embedded = RP.load_bundle(bundle_path)
    meta = candidate_metadata(meta, deploy)
    if not deploy.get("horizon_model") and not allow_to_close:
        raise RuntimeError(
            "bundle was not trained with --horizon-model; a to-close bundle cannot be "
            "replayed per slot (pass --allow-to-close to force the close horizon only)"
        )

    hydration = H.hydrate(
        work,
        drive_root=drive_root,
        sessions=sessions,
        min_bars_per_session=min_bars_per_session,
        universe=universe,
        max_symbols=max_symbols,
        symbols=symbols,
        clean=clean,
    )

    # ---- frozen-bundle guard (before the expensive replay) -------------------------
    dates = H.session_window(hydration)
    holdout = max(1, min(int(holdout_sessions), len(dates))) if dates else 0
    holdout_start = dates[-holdout] if holdout else None
    known = [date.fromisoformat(str(d)[:10]) for d in (trained_through, meta.get("trained_through"), deploy.get("trained_through")) if d]
    trained = max(known).isoformat() if known else ""
    if not trained or not holdout_start:
        raise RuntimeError("unverified holdout: missing trained_through or holdout_start")
    in_sample = date.fromisoformat(trained) >= date.fromisoformat(holdout_start)
    if in_sample and not allow_in_sample:
        raise RuntimeError(
            f"bundle trained_through {trained} reaches into the {holdout}-session holdout "
            f"starting {holdout_start}; replay would be in-sample. Retrain with "
            "--target-session-date before the holdout (or pass --allow-in-sample)."
        )

    # ---- no-look-ahead audit (before the expensive replay) -------------------------
    # Cheap proof on a few symbols that a decision at t cannot see past t. The full
    # detail goes to leakage.json; summary.json carries a compact digest.
    try:
        leakage = L.audit_work_root(work, bundle_path, max_symbols=3, sessions=20)
    except Exception as exc:  # noqa: BLE001 - the audit must not hide the report
        leakage = {"ok": None, "error": f"{type(exc).__name__}: {exc}", "checks": []}
    print("BACKTEST_LEAKAGE=" + json.dumps(
        {"ok": leakage.get("ok"), "symbols": leakage.get("symbols"),
         "error": leakage.get("error")}, sort_keys=True, default=str), flush=True)

    if audit_only:
        # Diagnostic mode: hydrate a few symbols, prove/disprove look-ahead and stop
        # before the expensive replay. Prints the full report so CI logs carry it.
        print("BACKTEST_LEAKAGE_DETAIL=" + json.dumps(
            leakage, sort_keys=True, default=str), flush=True)
        return {"audit_only": True, "leakage": leakage}

    ledger_doc = RP.replay(
        work,
        bundle_path,
        hydration=hydration,
        symbols=symbols,
        sessions=sessions,
        horizons=horizons,
        bundle_sha256=str(meta.get("bundle_sha256") or ""),
        bundle_version=str(meta.get("version") or ""),
        bundle_meta=meta,
    )
    result = A.analyse(work, holdout_sessions=holdout_sessions, cost_bps=cost_bps, symbols=symbols)
    summary = result["summary"]
    verdict = result["verdict"]

    summary["holdout_clean"] = not in_sample
    summary["trained_through"] = trained or None
    summary["holdout_start"] = holdout_start
    if in_sample:
        summary["in_sample_warning"] = (
            f"bundle trained_through {trained} >= holdout start {holdout_start}; "
            "accuracy and P&L are in-sample and must not be read as evidence"
        )
        verdict["in_sample"] = True
        verdict["verdict"] = "FAIL"
        verdict.setdefault("failed", []).append("holdout_not_out_of_sample")

    out_dir = Path(result["out_dir"])
    (out_dir / "leakage.json").write_text(json.dumps(leakage, indent=2, default=A._json_default), encoding="utf-8")
    summary["leakage"] = L.digest(leakage)

    leak_ok = leakage.get("ok")
    verdict["checks"]["no_lookahead"] = leak_ok is True
    if leak_ok is False:
        verdict.setdefault("failed", []).append("lookahead_detected")
        verdict["verdict"] = "FAIL"
    elif leak_ok is not True:
        verdict.setdefault("failed", []).append("leakage_audit_inconclusive")
        verdict["verdict"] = "FAIL"

    (out_dir / "summary.json").write_text(json.dumps(A._finite_report(summary), indent=2, default=A._json_default, allow_nan=False), encoding="utf-8")
    (out_dir / "verdict.json").write_text(json.dumps(verdict, indent=2, sort_keys=True), encoding="utf-8")

    # Small, human-readable evidence of exactly which sessions were replayed and where the
    # holdout starts. hydration.json is too large to upload (per-symbol session lists).
    calendar = {
        "session_close_ist": hydration.get("session_close_ist"),
        "sessions_requested": hydration.get("sessions_requested"),
        "session_count": hydration.get("session_count"),
        "session_dates": hydration.get("session_dates"),
        "holdout_sessions": holdout,
        "holdout_start": holdout_start,
        "missing_1530_symbol_sessions": hydration.get("missing_1530_symbol_sessions"),
        "open_stamped_sessions_shifted": hydration.get("open_stamped_sessions_shifted"),
        "partial_sessions_excluded": hydration.get("partial_sessions_excluded"),
        "symbols_ready": hydration.get("symbols_ready"),
        "symbols_skipped": hydration.get("symbols_skipped"),
    }
    (out_dir / "calendar.json").write_text(json.dumps(calendar, indent=2), encoding="utf-8")

    universe = summary.get("universe") or {}
    if universe:
        payload = dict(universe)
        payload["roster"] = (result.get("roster") if isinstance(result, dict) else None) or []
        (out_dir / "universe.json").write_text(
            json.dumps(payload, indent=2, default=A._json_default), encoding="utf-8")

    run_doc: dict[str, Any] = {
        "run_id": run_id,
        "started_at_utc": started,
        "finished_at_utc": _now(),
        "work_root": str(work),
        "mode": "local" if drive_root else "drive",
        "bundle": {
            "source": meta.get("source"),
            "version": meta.get("version"),
            "sha256": meta.get("bundle_sha256") or ledger_doc.get("bundle_sha256"),
            "gate": deploy.get("gate"),
            "policy_active": ledger_doc.get("policy_active"),
            "feature_count": ledger_doc.get("feature_count"),
            "feature_warmup": ledger_doc.get("feature_warmup"),
            "trained_through": trained or None,
        },
        "data": {
            "sessions_hydrated": hydration.get("session_count"),
            "first_session": hydration.get("first_session"),
            "last_session": hydration.get("last_session"),
            "symbols_hydrated": hydration.get("symbols_ready"),
            "symbols_replayed": ledger_doc.get("symbols_written"),
            "rows": ledger_doc.get("rows"),
            "indstocks_fetch": False,
            "native_5m_backfill_called": False,
        },
        "settings": {
            "sessions": sessions,
            "holdout_sessions": holdout,
            "holdout_start": holdout_start,
            "min_bars_per_session": min_bars_per_session,
            "universe": universe,
            "max_symbols": max_symbols,
            "horizons": ledger_doc.get("horizons"),
            "cost_bps": cost_bps,
        },
        "holdout_clean": not in_sample,
        "verdict": verdict,
        "summary": str(out_dir / "summary.json"),
        "out_dir": str(out_dir),
    }
    if upload_prefix and not no_upload:
        try:
            run_doc["upload"] = upload_report(out_dir, run_doc, prefix=upload_prefix)
        except Exception as exc:  # noqa: BLE001 - a report that exists locally still counts
            run_doc["upload_error"] = f"{type(exc).__name__}: {exc}"
            print("BACKTEST_UPLOAD_FAILED " + run_doc["upload_error"], flush=True)

    (work / RUN_FILE).write_text(json.dumps(run_doc, indent=2, sort_keys=True, default=str), encoding="utf-8")
    print("BACKTEST_RUN=" + json.dumps({k: run_doc[k] for k in ("run_id", "holdout_clean", "verdict")},
                                       default=str, sort_keys=True), flush=True)
    if in_sample and allow_in_sample:
        print("BACKTEST_IN_SAMPLE_WARNING " + summary["in_sample_warning"], flush=True)
    return run_doc


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-root", type=Path, default=Path("/tmp/backtest_5m"))
    parser.add_argument("--drive-root", type=Path, default=None, help="Local mounted Drive (skips download)")
    parser.add_argument("--bundle-file", type=Path, default=None, help="Local bundle (skips Drive download)")
    parser.add_argument("--bundle-prefix", default="production_data/all_nse_horizon_champion")
    parser.add_argument("--bundle-run", default="", help="Read <prefix>/runs/<id>/candidate_bundle.joblib")
    parser.add_argument("--sessions", type=int, default=500)
    parser.add_argument("--holdout-sessions", type=int, default=150)
    parser.add_argument("--min-bars-per-session", type=int, default=H.BACKTEST_MIN_SESSION_BARS)
    parser.add_argument("--universe", choices=("pinned", "focused", "fno", "all"), default="pinned")
    parser.add_argument("--max-symbols", type=int, default=500)
    parser.add_argument("--symbols", default="")
    parser.add_argument("--horizons", default="1,3,6,left")
    parser.add_argument("--cost-bps", type=float, default=30.0)
    parser.add_argument("--trained-through", default="")
    parser.add_argument("--allow-in-sample", action="store_true")
    parser.add_argument("--allow-to-close", action="store_true")
    parser.add_argument("--upload-prefix", default=DEFAULT_UPLOAD_PREFIX)
    parser.add_argument("--no-upload", action="store_true")
    parser.add_argument("--clean", action="store_true")
    parser.add_argument("--audit-only", action="store_true",
                        help="Hydrate and run the look-ahead audit, then stop before the replay")
    args = parser.parse_args(argv)
    symbols = [s.strip().upper() for s in args.symbols.split(",") if s.strip()] or None
    horizons = [h.strip() for h in args.horizons.split(",") if h.strip()]
    try:
        run(
            args.work_root,
            drive_root=args.drive_root,
            bundle_file=args.bundle_file,
            bundle_prefix=args.bundle_prefix,
            bundle_run=args.bundle_run,
            sessions=args.sessions,
            holdout_sessions=args.holdout_sessions,
            min_bars_per_session=args.min_bars_per_session,
            universe=args.universe,
            max_symbols=args.max_symbols,
            symbols=symbols,
            horizons=horizons,
            cost_bps=args.cost_bps,
            trained_through=args.trained_through,
            allow_in_sample=args.allow_in_sample,
            allow_to_close=args.allow_to_close,
            upload_prefix=args.upload_prefix,
            no_upload=args.no_upload,
            clean=args.clean,
            audit_only=args.audit_only,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"BACKTEST_RUN_FAILED {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
