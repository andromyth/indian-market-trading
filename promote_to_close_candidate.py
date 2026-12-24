#!/usr/bin/env python3
"""Promote a validated to-close retrain candidate to the live champion.

``retrain_to_close_job.py`` only publishes a *candidate* under
``models/to_close/runs/<run_id>/`` plus a pointer ``models/to_close/latest.json``.
This script performs the separate promotion step:

  1. read the candidate pointer (or an explicit ``--run-id``),
  2. verify the bundle SHA-256 matches the published status,
  3. apply the gate and the three-night hysteresis (a FAIL never moves the pointer),
  4. write ``versions/<v>/bundle.joblib``, read it back and hash-check it,
  5. write ``champion.json`` LAST so serving swaps only to a verified bundle.

The Drive layout is exactly the one ``daily_cycle`` serves, so
``champion_model_api`` picks the new champion up unchanged. ``--dry-run`` prints
the decision and writes nothing.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
from datetime import datetime, timezone

import joblib

CANDIDATE_PREFIX = "models/to_close"
CHAMPION_PREFIX = "production_data/all_nse_champion"
HORIZON_CANDIDATE_PREFIX = "models/horizon"
HORIZON_CHAMPION_PREFIX = "production_data/all_nse_horizon_champion"
ACTIVATE_AFTER = 3


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _make_store(prefix: str):
    import daily_cycle

    return daily_cycle.make_drive_store(prefix)


def _read_json(store, rel: str) -> dict | None:
    raw = store.read(rel)
    return json.loads(raw) if raw else None


def _load_candidate(store, run_id: str | None):
    latest = _read_json(store, "latest.json")
    if latest is None:
        raise RuntimeError(f"{CANDIDATE_PREFIX}/latest.json not found")
    rid = run_id or latest.get("run_id")
    if not rid:
        raise RuntimeError("candidate status has no run_id")
    base = f"runs/{rid}"
    if run_id and rid != latest.get("run_id"):
        latest = (_read_json(store, f"{base}/retrain_status.json")
                  or _read_json(store, f"{base}/retrain_horizon_status.json"))
        if not latest or latest.get("run_id") != rid or not latest.get("candidate_bundle_sha256"):
            raise RuntimeError(f"No verified status for candidate {rid}")
    bundle_raw = store.read(f"{base}/candidate_bundle.joblib")
    report_raw = store.read(f"{base}/training_report.json")
    if not bundle_raw or not report_raw:
        raise RuntimeError(f"candidate artifacts missing for run {rid}")
    sha = _sha256(bundle_raw)
    expected = latest.get("candidate_bundle_sha256") if rid == latest.get("run_id") else None
    if expected and expected != sha:
        raise RuntimeError(
            f"candidate bundle sha256 mismatch (status {expected[:12]}, bundle {sha[:12]})"
        )
    report = json.loads(report_raw)
    return rid, latest, bundle_raw, sha, report


def _verify_bundle(bundle_raw: bytes) -> dict:
    bundle = joblib.load(io.BytesIO(bundle_raw))
    if "close" not in bundle:
        raise RuntimeError("candidate bundle has no 'close' model")
    deploy = bundle["close"]
    if not deploy.get("features"):
        raise RuntimeError("candidate bundle has no feature list")
    if deploy.get("thresholds") is None:
        raise RuntimeError("candidate bundle has no thresholds")
    return deploy


def _execution_signature(execution: dict | None) -> dict:
    """Normalized execution regime used to detect policy changes across promotions."""
    if not isinstance(execution, dict) or not execution:
        return {}
    return {
        "cost_bps": round(float(execution["cost_bps"]), 6) if execution.get("cost_bps") is not None else None,
        "entry_lag_bars": int(execution.get("entry_lag_bars") or 0),
        "min_price": round(float(execution.get("min_price") or 0.0), 6),
        "min_liquidity_quantile": round(float(execution.get("min_liquidity_quantile") or 0.0), 6),
        "long_only": bool(execution.get("long_only", False)),
    }


def _tradability_status(
    result: dict, *, max_top_share: float | None = None
) -> tuple[bool, str]:
    """Fail-closed check on the holdout tradability gate (35 bps, next-open, liquid, >=Rs 100)."""
    tc = result.get("tradability_check")
    if not isinstance(tc, dict):
        return False, "missing tradability_check"
    verdict = str(tc.get("verdict") or "UNKNOWN").upper()
    if verdict != "PASS":
        return False, f"tradability_check={verdict}"
    ht = tc.get("holdout_trading") or {}
    lower_bps = ht.get("lower_net_bps")
    lower = ht.get("lower")
    bound = lower_bps if lower_bps is not None else lower
    if bound is not None:
        try:
            bval = float(bound)
        except (TypeError, ValueError):
            return False, "tradability lower bound invalid"
        if bval != bval or bval <= 0.0:  # NaN or non-positive
            return False, f"tradability lower bound <= 0 ({bval})"
    if max_top_share is not None:
        gc = tc.get("gross_concentration") or {}
        share = gc.get("top_symbols_gross_share")
        if share is not None:
            try:
                sval = float(share)
            except (TypeError, ValueError):
                return False, "tradability concentration invalid"
            if sval != sval or sval > max_top_share:
                return False, f"top-20 gross share {sval:.3f} > {max_top_share:.3f}"
    return True, "PASS"


def _streak(
    previous: dict | None,
    *,
    trained_through: str,
    passed: bool,
    activate_after: int,
    execution: dict | None = None,
):
    hz_prev = ((previous or {}).get("horizons") or {}).get("close") or {}
    prev_exec = _execution_signature((previous or {}).get("execution") or hz_prev.get("execution"))
    curr_exec = _execution_signature(execution)
    regime_changed = previous is not None and prev_exec != curr_exec
    if regime_changed:
        old = {"pass_streak": 0, "fail_streak": 0, "active": False}
    else:
        base = hz_prev.get("streak_base") or {} if previous and previous.get("trained_through") == trained_through else hz_prev
        old = {
            "pass_streak": int(base.get("pass_streak", 0) or 0),
            "fail_streak": int(base.get("fail_streak", 0) or 0),
            "active": bool(base.get("active", False)),
        }
    pass_streak = old["pass_streak"] + 1 if passed else 0
    fail_streak = 0 if passed else old["fail_streak"] + 1
    active = bool(passed and (old["active"] or pass_streak >= activate_after))
    return old, pass_streak, fail_streak, active, regime_changed


def _version(champion_store, trained_through: str, sha: str) -> str:
    version = f"v{trained_through}"
    rel = f"versions/{version}/bundle.joblib"
    existing = champion_store.read(rel)
    if existing is not None and _sha256(existing) != sha:
        version = f"{version}-{sha[:8]}"
    return version


def _display_verdict(result: dict) -> tuple[str, str]:
    """PASS/FAIL for SHOWING a horizon bundle's per-slot forecasts (not for trading on them), and where it came from.

    Uses the training report's ``forecast_verdict``. Candidates trained before that field existed are judged from their holdout AUC
    (upper bound not below chance, probabilities inside 2% to 98%); with nothing to judge from the answer is FAIL."""
    fv = result.get("forecast_verdict")
    if fv in ("PASS", "FAIL"):
        return fv, "training_report"
    auc = result.get("holdout_auc") or {}
    try:
        upper = 2.0 * float(auc.get("mean")) - float(auc.get("lower"))
    except (TypeError, ValueError):
        return "FAIL", "no_forecast_evidence"
    rng = result.get("holdout_p_range")
    in_range = rng is None or (float(rng[0]) >= 0.02 - 1e-9 and float(rng[1]) <= 0.98 + 1e-9)
    return ("PASS" if upper >= 0.5 and in_range else "FAIL"), "derived_from_holdout_auc"


def promote(
    candidate_store,
    champion_store,
    *,
    run_id: str | None = None,
    dry_run: bool = False,
    force: bool = False,
    activate_after: int = ACTIVATE_AFTER,
    required_session: str | None = None,
    max_top_share: float | None = None,
) -> dict:
    rid, latest, bundle_raw, sha, report = _load_candidate(candidate_store, run_id)
    deploy = _verify_bundle(bundle_raw)
    result = report.get("result") or {}
    raw_verdict = result.get("verdict") or latest.get("training_verdict") or "UNKNOWN"
    trained_through = latest.get("trained_through") or latest.get("covered_end")
    if not trained_through:
        raise RuntimeError("candidate status has no trained_through/covered_end; re-run the retrain")
    trained_through = str(trained_through)[:10]

    is_horizon = bool(deploy.get("horizon_model"))
    tradability_ok, tradability_reason = _tradability_status(result, max_top_share=max_top_share)
    display_verdict, display_source = _display_verdict(result) if is_horizon else (None, None)

    previous = _read_json(champion_store, "champion.json")
    if required_session:
        base_ok = (
            trained_through == required_session
            and latest.get("status") == "COMPLETED_PASS"
            and raw_verdict == "PASS"
            and bool(latest.get("candidate_bundle_sha256"))
            and (previous or {}).get("trained_through", "") <= trained_through
        )
        # Horizon bundles may still update display forecasts when tradability fails (signals stay HOLD).
        # To-close bundles must pass realistic tradability checks to be promoted.
        if is_horizon:
            if not (base_ok and display_verdict == "PASS"):
                raise RuntimeError(f"Candidate {rid} does not pass promotion checks for {required_session}")
        elif not (base_ok and tradability_ok):
            reason_suffix = "" if tradability_ok else f" ({tradability_reason})"
            raise RuntimeError(f"Candidate {rid} does not pass promotion checks for {required_session}{reason_suffix}")

    passed = (raw_verdict == "PASS") and tradability_ok
    verdict = "PASS" if passed else "FAIL"
    # A per-slot (horizon) bundle is served for its forecasts; BUY/SELL stay gated by the trading verdict,
    # realistic tradability check, and streak, so a bundle that cannot beat realistic costs is promoted for
    # display with every signal held. A to-close bundle must pass both trading and tradability gates.
    serve_ok = (display_verdict == "PASS") if is_horizon else passed
    execution = result.get("execution") or deploy.get("execution") or {}
    old, pass_streak, fail_streak, active, regime_changed = _streak(
        previous,
        trained_through=trained_through,
        passed=passed,
        activate_after=activate_after,
        execution=execution,
    )
    thresholds = deploy.get("thresholds") or {}
    horizon = {
        "verdict": verdict,
        "raw_trading_verdict": raw_verdict,
        "tradability_passed": tradability_ok,
        "tradability_reason": tradability_reason,
        "tradability_check": result.get("tradability_check"),
        "execution": execution,
        "pass_streak": pass_streak,
        "fail_streak": fail_streak,
        "active": active,
        "streak_base": old,
        "regime_changed": regime_changed,
        "thresholds": thresholds,
        "holdout_auc": result.get("holdout_auc"),
        "holdout_auc_by_time_left": result.get("holdout_auc_by_time_left"),
        "holdout_trading": result.get("holdout_trading"),
        "holdout_gross_concentration": result.get("holdout_gross_concentration"),
        "capital_plan_simulation": result.get("capital_plan_simulation"),
        "gate": result.get("gate") or deploy.get("gate"),
    }
    if is_horizon:
        horizon["forecast_verdict"] = display_verdict
        horizon["forecast_verdict_source"] = display_source
        for extra_key in ("forecast_gate", "holdout_zscore_r2"):
            if extra_key in result:
                horizon[extra_key] = result.get(extra_key)
    for extra_key in ("holdout_auc_by_horizon", "holdout_calibration_by_horizon",
                      "holdout_trading_by_horizon", "holdout_return_ic"):
        if extra_key in result:
            horizon[extra_key] = result.get(extra_key)

    decision = "DRY_RUN" if dry_run else ("PROMOTE" if serve_ok or force else "KEEP_PREVIOUS")
    if previous and previous.get("bundle_sha256") == sha:
        decision = "ALREADY_PROMOTED"

    version = _version(champion_store, trained_through, sha)
    champion = {
        "version": version,
        "trained_through": trained_through,
        "bundle_path": f"versions/{version}/bundle.joblib",
        "bundle_sha256": sha,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "feature_module": deploy.get("feature_module", "features_5m"),
        "feature_set": deploy.get("feature_set", "v1"),
        "target_mode": deploy.get("target_mode", "sign"),
        "include_open": bool(deploy.get("include_open", False)),
        "horizon_model": bool(deploy.get("horizon_model", False)),
        "target": "target_session_close",
        "feature_count": len(deploy.get("features") or []),
        "feature_warmup": deploy.get("feature_warmup"),
        "execution": execution,
        "signal_rule": {
            "use_edge": thresholds.get("min_edge") is not None,
            "min_edge": thresholds.get("min_edge"),
        },
        "sessions_used": latest.get("training_sessions"),
        "symbols_trained": deploy.get("training_symbols") or [],
        "coverage": report.get("coverage"),
        "horizons": {"close": horizon},
        "source_run_id": rid,
    }
    out = {
        "decision": decision,
        "run_id": rid,
        "verdict": verdict,
        "raw_trading_verdict": raw_verdict,
        "tradability_passed": tradability_ok,
        "tradability_reason": tradability_reason,
        "regime_changed": regime_changed,
        "gate": horizon["gate"],
        "trained_through": trained_through,
        "version": version,
        "pass_streak": pass_streak,
        "active": active,
        "bundle_sha256": sha,
        "previous_version": (previous or {}).get("version"),
    }
    if execution:
        out["execution"] = _execution_signature(execution)
    if is_horizon:
        out["forecast_verdict"] = display_verdict
        out["signals_active"] = active

    if decision in {"DRY_RUN", "KEEP_PREVIOUS", "ALREADY_PROMOTED"}:
        return out

    champion_store.write(champion["bundle_path"], bundle_raw)
    back = champion_store.read(champion["bundle_path"])
    if back is None or _sha256(back) != sha:
        raise RuntimeError("bundle read-back hash mismatch; champion pointer NOT changed")
    joblib.load(io.BytesIO(back))  # must deserialize before the pointer moves
    champion_store.write("champion.json", json.dumps(champion, indent=2, default=str).encode())
    out["champion_path"] = champion["bundle_path"]
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-id", help="candidate run id (default: models/to_close/latest.json)")
    ap.add_argument("--required-session", help="Require a passing candidate trained through this date")
    ap.add_argument("--dry-run", action="store_true", help="print the decision, write nothing")
    ap.add_argument("--force", action="store_true", help="publish even when the gate verdict is FAIL")
    ap.add_argument("--activate-after", type=int, default=ACTIVATE_AFTER,
                    help="consecutive PASS nights before serving leaves HOLD")
    ap.add_argument("--horizon", action="store_true",
                    help="promote the multi-horizon per-slot candidate (models/horizon -> production_data/all_nse_horizon_champion)")
    ap.add_argument("--max-top-share", type=float, default=None,
                    help="Optional cap on top-20 symbols' share of tradable gross P&L (e.g. 0.60)")
    ap.add_argument("--candidate-prefix", default="")
    ap.add_argument("--champion-prefix", default="")
    a = ap.parse_args(argv)

    cand_prefix = a.candidate_prefix.strip().strip("/") or (
        HORIZON_CANDIDATE_PREFIX if a.horizon else CANDIDATE_PREFIX
    )
    champ_prefix = a.champion_prefix.strip().strip("/") or (
        HORIZON_CHAMPION_PREFIX if a.horizon else CHAMPION_PREFIX
    )
    candidate_store = _make_store(cand_prefix)
    champion_store = _make_store(champ_prefix)
    try:
        out = promote(candidate_store, champion_store, run_id=a.run_id, dry_run=a.dry_run,
                      force=a.force, activate_after=a.activate_after, required_session=a.required_session,
                      max_top_share=a.max_top_share)
    except Exception as exc:  # noqa: BLE001 - the workflow must see a clean failure
        print("PROMOTE_ERROR=" + json.dumps({"error": f"{type(exc).__name__}: {exc}"}))
        return 1
    print("PROMOTE_RESULT=" + json.dumps(out, sort_keys=True, default=str))
    return 0 if out["decision"] != "KEEP_PREVIOUS" else 3


if __name__ == "__main__":
    sys.exit(main())
