#!/usr/bin/env python3
"""Cloud Run Job entrypoint for the single to-close retraining run.

The job downloads the native 5-minute archive, NIFTY context and F&O features
from Google Drive into ephemeral local storage, audits the requested window,
assembles the long training frame, runs ``pretrain_pipeline.py`` and uploads a
candidate bundle plus its report to ``models/to_close/runs/<run_id>/``.

It never changes the live champion. Promotion remains a separate step.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import traceback
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

from market_session_guard import is_nse_trading_day, latest_completed_nse_session

ARCHIVE_REL = "production_data/nse_official/intraday_seed/olo_5m_archive/symbols"
FNO_REL = "production_data/nse_official/fno"
CONTEXT_REL = "production_data/nse_official/context"
CONTEXT_FILES = ("daily_context.parquet",)
NIFTY_SYMBOL = "__NIFTY50__"
NIFTY_FILES = (
    "nifty50_5m_merged_close_only.parquet",
    "nifty50_kaggle_5m_close_only.parquet",
)
FNO_FILES = (
    "fno_daily_features_2024_2026.parquet",
    "fno_daily_features_2025_2026.parquet",
    "fno_daily_features_2024_2025.parquet",
    "fno_daily_features_2026.parquet",
)
INDEX_SYMBOLS = {
    "NIFTY",
    "BANKNIFTY",
    "FINNIFTY",
    "MIDCPNIFTY",
    "NIFTYNXT50",
    "NIFTY50",
}
REMOTE_MODELS = "models/to_close"
REMOTE_HORIZON_MODELS = "models/horizon"
FOLDER_MIME = "application/vnd.google-apps.folder"
IST = ZoneInfo("Asia/Kolkata")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def archive_freshness(last_session: object, expected_session: object) -> tuple[bool, str]:
    """Compare the archive's newest session with the latest completed NSE session."""
    last = str(last_session or "")[:10]
    expected = str(expected_session or "")[:10]
    if not last or not expected:
        return False, f"archive session missing (last={last!r}, expected={expected!r})"
    if last < expected:
        return False, f"archive is stale: last session {last}, expected {expected}"
    return True, ""


def previous_nse_session(session_iso: object) -> str:
    """Return the NSE trading session immediately preceding ``session_iso``."""
    raw = str(session_iso or "")[:10]
    if not raw:
        return ""
    d = date.fromisoformat(raw) - timedelta(days=1)
    for _ in range(30):
        if is_nse_trading_day(d):
            return d.isoformat()
        d -= timedelta(days=1)
    return (date.fromisoformat(raw) - timedelta(days=1)).isoformat()


def context_freshness(
    equity_last: object,
    nifty_last: object,
    fno_last: object,
    expected_session: object,
) -> tuple[bool, str, dict[str, Any]]:
    """Verify equity 5m, NIFTY 5m, and PIT F&O inputs are all fresh for ``expected_session``.

    Training on session D reads F&O rows strictly prior to D (``date < D``),
    so the minimum F&O date required to cover 100% of ``expected_session`` is
    ``previous_nse_session(expected_session)``.
    """
    expected = str(expected_session or "")[:10]
    expected_fno = previous_nse_session(expected)
    eq_ok, eq_reason = archive_freshness(equity_last, expected)
    nifty_ok, nifty_reason = archive_freshness(nifty_last, expected)
    fno_ok, fno_reason = archive_freshness(fno_last, expected_fno)
    reasons = []
    if not eq_ok:
        reasons.append(f"equity: {eq_reason}")
    if not nifty_ok:
        reasons.append(f"nifty_5m: {nifty_reason}")
    if not fno_ok:
        reasons.append(f"fno: {fno_reason}")
    fno_str = str(fno_last or "")[:10]
    details = {
        "expected_latest_session": expected,
        "expected_fno_session": expected_fno,
        "archive_last_session": str(equity_last or "")[:10] or None,
        "nifty_last_session": str(nifty_last or "")[:10] or None,
        "fno_last_date": fno_str or None,
        "equity_fresh": eq_ok,
        "nifty_fresh": nifty_ok,
        "fno_fresh": fno_ok,
        "fno_up_to_target_session": bool(fno_str and expected and fno_str >= expected),
    }
    return (not reasons), "; ".join(reasons), details


def _norm_symbol(value: object) -> str:
    text = str(value or "").strip().upper()
    for suffix in (".NS", ".BO"):
        if text.endswith(suffix):
            text = text[: -len(suffix)]
    return text


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


MIN_TRAINABLE_SESSIONS = 45


def training_window(sessions: int) -> tuple[int, int]:
    """Return (min_train_sessions, holdout_sessions) for the available window.

    The 200/500 tiers are preferred. Below 200 we keep going with a smaller
    window (flagged in the status) down to the technical floor, because the
    user explicitly prefers a flagged weak model over no training run.
    """
    if sessions >= 500:
        return 150, 60
    if sessions >= 200:
        return 80, 40
    if sessions >= 120:
        return 50, 30
    if sessions >= 80:
        return 35, 20
    if sessions >= MIN_TRAINABLE_SESSIONS:
        return 20, 12
    raise ValueError(
        f"only {sessions} covered sessions; at least {MIN_TRAINABLE_SESSIONS} are required to fit"
    )


def choose_universe(
    available: dict[str, Any],
    fno: pd.DataFrame,
    *,
    universe: str = "pinned",
    max_symbols: int = 500,
) -> list[str]:
    """Pick trainable archive symbols, defaulting to the owner-pinned 500 roster."""
    names = set(available)
    if universe in ("pinned", "focused"):
        from prediction_universe import authoritative_roster

        roster = authoritative_roster()
        chosen = [s for s in roster if s in names and s not in INDEX_SYMBOLS]
    elif universe == "fno":
        if "symbol" not in fno.columns:
            raise RuntimeError("F&O parquet has no symbol column")
        counts = fno["symbol"].map(_norm_symbol)
        counts = counts[counts.ne("")]
        ordered = counts.value_counts().index.tolist()
        chosen = [s for s in ordered if s in names and s not in INDEX_SYMBOLS]
    elif universe == "all":
        chosen = sorted(s for s in names if s not in INDEX_SYMBOLS)
    else:
        raise ValueError("universe must be 'pinned', 'fno', or 'all'")
    if max_symbols > 0:
        chosen = chosen[:max_symbols]
    return chosen


def _run(cmd: list[str], log_path: Path) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print("RUN " + " ".join(cmd), flush=True)
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="", flush=True)
            log.write(line)
        return process.wait()


def _local_first(root: Path, relative_dir: str, names: tuple[str, ...]) -> Path | None:
    for name in names:
        path = root / relative_dir / name
        if path.is_file() and path.stat().st_size > 0:
            return path
    return None


def _remote_first(store: Any, relative_dir: str, names: tuple[str, ...]) -> Path | None:
    import rebuild_all_nse_intraday_5m_model_from_drive as bridge

    folder_id = bridge._resolve_folder(store, relative_dir)
    if not folder_id:
        return None
    present = {
        str(item.get("name"))
        for item in bridge._list_children(store, folder_id)
        if item.get("mimeType") != FOLDER_MIME
    }
    for name in names:
        if name in present:
            remote = f"{relative_dir}/{name}"
            if bridge._download_optional_path(store, remote, Path(store.local_root)):
                return Path(store.local_root) / remote
    return None


def _symbol_folders(store: Any) -> dict[str, str]:
    import rebuild_all_nse_intraday_5m_model_from_drive as bridge

    folder_id = bridge._resolve_folder(store, ARCHIVE_REL)
    if not folder_id:
        raise RuntimeError(f"Drive archive folder is missing: {ARCHIVE_REL}")
    out: dict[str, str] = {}
    for item in bridge._list_children(store, folder_id):
        if item.get("mimeType") != FOLDER_MIME:
            continue
        name = str(item.get("name") or "")
        if not name.startswith("symbol="):
            continue
        symbol = _norm_symbol(name.split("=", 1)[1])
        if symbol and "__NIFTY" not in symbol and symbol not in INDEX_SYMBOLS:
            out[symbol] = item["id"]
    return out


def _download_inputs(root: Path, args: argparse.Namespace) -> tuple[Path, Path, list[str]]:
    from persistent_store import GoogleDriveStore, drive_status

    preflight = drive_status(require_write=True)
    print(
        "DRIVE_PREFLIGHT="
        + json.dumps(
            {
                key: preflight.get(key)
                for key in (
                    "configured",
                    "reachable",
                    "write_ready",
                    "auth_method",
                    "write_auth_method",
                    "root_name",
                    "reason",
                )
            },
            sort_keys=True,
        ),
        flush=True,
    )
    if (
        not preflight.get("configured")
        or preflight.get("reachable") is not True
        or preflight.get("write_ready") is not True
    ):
        raise RuntimeError("Google Drive read/write preflight failed")

    store = GoogleDriveStore()
    if args.consolidate_live_days > 0:
        import consolidate_live_5m_into_archive as consolidation

        # Consolidate only through the target/latest completed session. Using "now"
        # folds a partial in-progress session into the archive and then fails
        # the slot-coverage gate against an incomplete day.
        if getattr(args, "target_session_date", None) and str(args.target_session_date).strip():
            from datetime import date
            consolidate_end = date.fromisoformat(str(args.target_session_date).strip())
        else:
            consolidate_end = latest_completed_nse_session(datetime.now(IST))
        print(
            "RETRAIN_CONSOLIDATE_END_DATE=" + consolidate_end.isoformat(),
            flush=True,
        )
        with tempfile.TemporaryDirectory(prefix="retrain_consolidate_", dir=root) as tmp:
            consolidation_report = consolidation.consolidate(
                store=store,
                symbols=consolidation.authoritative_roster(),
                days=args.consolidate_live_days,
                end_date=pd.Timestamp(consolidate_end, tz=IST),
                dry_run=False,
                work_root=Path(tmp),
            )
        print(
            "RETRAIN_CONSOLIDATION=" + json.dumps(consolidation_report, sort_keys=True),
            flush=True,
        )
        if consolidation_report.get("symbols_without_archive"):
            print(
                "RETRAIN_WARNING_SYMBOLS_WITHOUT_ARCHIVE="
                + json.dumps(consolidation_report["symbols_without_archive"]),
                flush=True,
            )
        session_coverage = consolidation_report.get("latest_session_coverage") or {}
        if not session_coverage.get("complete") and not args.allow_stale_archive:
            raise RuntimeError(
                "incomplete five-minute session coverage: "
                + json.dumps(session_coverage, sort_keys=True)
            )
    store.local_root = root  # used only by the download helpers below
    import rebuild_all_nse_intraday_5m_model_from_drive as bridge

    fno_path = _remote_first(store, FNO_REL, FNO_FILES)
    if fno_path is None:
        raise RuntimeError(
            "No multi-year F&O parquet found in Drive. Run "
            "nse_fno_udiff_ingest.py --rebuild-derived-start 2024-11-01 first."
        )
    if fno_path.name != "fno_daily_features_2026.parquet":
        current_fno_path = _remote_first(store, FNO_REL, ("fno_daily_features_2026.parquet",))
        if current_fno_path is not None and current_fno_path != fno_path:
            base_fno = pd.read_parquet(fno_path)
            cur_fno = pd.read_parquet(current_fno_path)
            if not cur_fno.empty and {"symbol", "date"}.issubset(cur_fno.columns):
                merged_fno = pd.concat([base_fno, cur_fno], ignore_index=True, sort=False)
                merged_fno["symbol"] = merged_fno["symbol"].astype(str).str.upper()
                merged_fno["date"] = pd.to_datetime(merged_fno["date"], errors="coerce").dt.normalize()
                merged_fno = (
                    merged_fno.dropna(subset=["symbol", "date"])
                    .drop_duplicates(["symbol", "date"], keep="last")
                    .sort_values(["symbol", "date"])
                    .reset_index(drop=True)
                )
                merged_fno.to_parquet(fno_path, index=False)
    nifty_path = _remote_first(
        store, f"{ARCHIVE_REL}/symbol={NIFTY_SYMBOL}", NIFTY_FILES
    )
    if nifty_path is None:
        raise RuntimeError(
            "NIFTY 50 five-minute context is missing. Run "
            "indstocks_backfill_nifty_5m.py first."
        )

    available = _symbol_folders(store)
    fno = pd.read_parquet(fno_path)
    chosen = choose_universe(
        available,
        fno,
        universe=args.universe,
        max_symbols=args.max_symbols,
    )
    if len(chosen) < 20:
        raise RuntimeError(
            f"only {len(chosen)} archive symbols overlap the {args.universe} universe; "
            "refusing to train"
        )

    print(
        "TRAIN_UNIVERSE="
        + json.dumps(
            {
                "mode": args.universe,
                "archive_symbols": len(available),
                "fno_symbols": len(chosen),
                "max_symbols": args.max_symbols,
                "first_symbols": chosen[:10],
            },
            sort_keys=True,
        ),
        flush=True,
    )
    downloaded = 0
    for index, symbol in enumerate(chosen, 1):
        _, size = bridge._download_tree(
            store,
            available[symbol],
            f"{ARCHIVE_REL}/symbol={symbol}",
            root,
        )
        if size > 0:
            downloaded += 1
        if index % 25 == 0:
            print(
                f"DOWNLOAD_PROGRESS symbols={index}/{len(chosen)} "
                f"with_data={downloaded}",
                flush=True,
            )
    if downloaded < 20:
        raise RuntimeError(f"only {downloaded} symbol archives downloaded")
    return fno_path, nifty_path, chosen


def _upload_run(
    store: Any,
    run_id: str,
    status: dict[str, Any],
    artifacts: list[Path],
    status_path: Path,
    remote_models: str = REMOTE_MODELS,
) -> dict[str, Any]:
    remote_base = f"{remote_models}/runs/{run_id}"
    uploaded = []
    for path in artifacts:
        if not path.is_file() or path.stat().st_size == 0:
            continue
        remote = f"{remote_base}/{path.name}"
        result = store.upload_or_update(
            path,
            remote,
            mime_type="application/json" if path.suffix == ".json" else "application/octet-stream",
        )
        uploaded.append(
            {
                "name": path.name,
                "remote_path": remote,
                "bytes": path.stat().st_size,
                "sha256": _sha256(path),
                "drive_status": result.get("status"),
            }
        )
    latest = {
        **status,
        "updated_at_utc": _now(),
        "remote_base": remote_base,
        "artifacts": uploaded,
    }
    latest_path = status_path.parent / "latest.json"
    latest_path.write_text(json.dumps(latest, indent=2, sort_keys=True), encoding="utf-8")
    store.upload_or_update(
        latest_path,
        f"{remote_models}/latest.json",
        mime_type="application/json",
    )
    return {"uploaded": uploaded, "latest": f"{remote_models}/latest.json"}


def _log_tail(path: Path, lines: int = 40) -> list[str]:
    try:
        return path.read_text(encoding="utf-8", errors="replace").splitlines()[-lines:]
    except OSError:
        return []


MIN_CTX_SESSIONS = 120  # a context column needs this many populated sessions to be usable in training


def _cleanup_symbol_archives(data_root: Path) -> int:
    """Remove downloaded equity symbol parquets after assembly to reclaim Cloud Run tmpfs RAM."""
    archive_dir = data_root / ARCHIVE_REL
    if not archive_dir.is_dir():
        return 0
    removed = 0
    for path in archive_dir.glob("symbol=*"):
        if not path.is_dir() or path.name == f"symbol={NIFTY_SYMBOL}":
            continue
        shutil.rmtree(path, ignore_errors=True)
        removed += 1
    return removed


def _usable_context_columns(
    ctx: pd.DataFrame, min_sessions: int = MIN_CTX_SESSIONS
) -> tuple[list[str], list[str]]:
    """Split context columns into (kept, dropped).

    A column populated on fewer than ``min_sessions`` distinct dates (for example a newly
    started news archive) is all-NaN in CV training folds and only widens the training table.
    """
    lower = {str(c).strip().lower(): c for c in ctx.columns}
    date_col = next((lower[k] for k in ("date", "valid_from", "trade_date") if k in lower), None)
    skip = {lower[k] for k in ("date", "symbol", "valid_from", "trade_date") if k in lower}
    kept: list[str] = []
    dropped: list[str] = []
    for c in ctx.columns:
        if c in skip:
            continue
        values = pd.to_numeric(ctx[c], errors="coerce")
        if date_col is None:
            populated = int(values.notna().sum())
        else:
            populated = int(pd.to_datetime(ctx.loc[values.notna(), date_col], errors="coerce").nunique())
        (kept if populated >= min_sessions else dropped).append(c)
    return kept, dropped


def _v2_context_args(
    data_root: Path,
    store: Any,
    fno_path: Path,
    local_mode: bool,
    min_ctx_sessions: int = MIN_CTX_SESSIONS,
) -> tuple[list[str], str]:
    """Build v2 context flags (F&O extra columns + optional daily_context.parquet)."""
    ctx_path = None
    try:
        ctx_path = (
            _local_first(data_root, CONTEXT_REL, CONTEXT_FILES)
            if local_mode
            else _remote_first(store, CONTEXT_REL, CONTEXT_FILES)
        )
    except Exception:  # noqa: BLE001 - context is optional; the F&O columns still apply
        ctx_path = None
    ctx_label = str(ctx_path) if ctx_path else "ABSENT: global cues, news and delivery factors not used"
    args = ["--context-parquet", f"{fno_path}:trade_date"]
    include = ["fno_atm_iv", "fno_iv_change"]
    if ctx_path:
        kept, dropped = _usable_context_columns(pd.read_parquet(ctx_path), min_sessions=min_ctx_sessions)
        if kept:
            args += ["--context-parquet", str(ctx_path)]
            include += kept
        else:
            ctx_label = f"DROPPED_LOW_COVERAGE: {ctx_path}"
        if dropped:
            print("CONTEXT_COLUMNS_DROPPED_LOW_COVERAGE=" + ",".join(dropped), flush=True)
    args += ["--context-include", ",".join(include)]
    return args, ctx_label


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--universe", choices=("pinned", "focused", "fno", "all"), default="pinned")
    parser.add_argument("--sessions", type=int, default=500)
    parser.add_argument("--max-symbols", type=int, default=500)
    parser.add_argument("--target-session-date", type=str, default="", help="Explicit NSE session date YYYY-MM-DD for freshness comparison (default: latest completed session)")
    from pretrain_pipeline import add_execution_args, validate_execution_args

    add_execution_args(parser, default_cost=0.0011)
    parser.add_argument("--warmup-bars", type=int, default=3)
    parser.add_argument(
        "--consolidate-live-days",
        type=int,
        default=5,
        help="Trading-day lookback for the pre-training live-snapshot consolidation (0 disables)",
    )
    parser.add_argument(
        "--allow-stale-archive",
        action="store_true",
        help="Continue even when the archive is stale or a five-minute slot is missing",
    )
    parser.add_argument(
        "--v2",
        action="store_true",
        help="train the v2 candidate: extra price-structure factors, 09:15 open row, z-score target, flat rows dropped, "
        "F&O ATM IV / IV change and (if present on Drive) daily_context.parquet; also reports the v1 baseline on the same rows",
    )
    parser.add_argument(
        "--horizon-model",
        action="store_true",
        help="train the pooled multi-horizon per-slot candidate (implies v2 + zscore + drop-flat + include-open, uploaded to models/horizon)",
    )
    parser.add_argument(
        "--also-horizon",
        action="store_true",
        help="after training the primary to-close candidate, also train and upload the multi-horizon per-slot candidate to models/horizon",
    )
    parser.add_argument("--candidate-prefix", type=str, default="", help="Override Drive candidate prefix (default: models/horizon for --horizon-model, else models/to_close)")
    parser.add_argument("--stride", type=int, default=3)
    parser.add_argument("--n-splits", type=int, default=4)
    parser.add_argument("--max-train-rows", type=int, default=2_500_000)
    parser.add_argument(
        "--allow-primary-publish",
        action="store_true",
        help="Allow tradable execution options to publish under models/to_close (scheduled production runs).",
    )
    parser.add_argument("--work-root", type=Path, default=Path("/tmp/to_close"))
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--drive-root", type=Path, default=None, help="Local mounted Drive for debugging")
    parser.add_argument("--no-upload", action="store_true")
    args = parser.parse_args(argv)
    tradable = validate_execution_args(parser, args)
    if tradable and not args.allow_primary_publish:
        # Manual experiments must not replace the regular candidate pointer.
        args.candidate_prefix = "models/to_close_tradable"
        args.also_horizon = False
    if args.consolidate_live_days < 0 or args.consolidate_live_days > 30:
        raise ValueError("--consolidate-live-days must be between 0 and 30")
    remote_prefix = (
        args.candidate_prefix.strip().strip("/")
        or (REMOTE_HORIZON_MODELS if args.horizon_model else REMOTE_MODELS)
    )

    work = args.work_root.resolve()
    data_root = args.drive_root.resolve() if args.drive_root else work / "drive"
    out = (args.out or work / "out").resolve()
    log_dir = work / "logs"
    if not args.drive_root:
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir(parents=True, exist_ok=True)
        data_root.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    run_id = os.environ.get("RETRAIN_RUN_ID") or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    status_path = work / "retrain_status.json"
    status: dict[str, Any] = {
        "run_id": run_id,
        "started_at_utc": _now(),
        "universe": args.universe,
        "sessions_requested": args.sessions,
        "max_symbols": args.max_symbols,
        "cost": args.cost,
        "warmup_bars": args.warmup_bars,
        "horizon_model": bool(args.horizon_model),
        "status": "STARTED",
    }
    store = None
    artifacts: list[Path] = []
    log_path = log_dir / "retrain.log"

    def write_status(**updates: Any) -> None:
        status.update(updates)
        status["updated_at_utc"] = _now()
        status_path.write_text(json.dumps(status, indent=2, sort_keys=True), encoding="utf-8")

    def finish(code: int) -> int:
        write_status(finished_at_utc=_now())
        if status_path not in artifacts:
            artifacts.append(status_path)
        if store is not None and not args.no_upload:
            try:
                uploaded = _upload_run(store, run_id, status, artifacts, status_path, remote_models=remote_prefix)
                status.update(uploaded)
                status_path.write_text(
                    json.dumps(status, indent=2, sort_keys=True), encoding="utf-8"
                )
            except Exception as exc:
                status["upload_error"] = f"{type(exc).__name__}: {exc}"
                status_path.write_text(
                    json.dumps(status, indent=2, sort_keys=True), encoding="utf-8"
                )
                print("UPLOAD_FAILED " + status["upload_error"], flush=True)
                return 1
        print("RETRAIN_STATUS=" + json.dumps(status, sort_keys=True), flush=True)
        return code

    try:
        if args.drive_root:
            fno_path = _local_first(data_root, FNO_REL, FNO_FILES)
            nifty_path = _local_first(
                data_root, f"{ARCHIVE_REL}/symbol={NIFTY_SYMBOL}", NIFTY_FILES
            )
            if fno_path is None or nifty_path is None:
                raise RuntimeError("local Drive root is missing the F&O or NIFTY input")
            available = {
                _norm_symbol(path.name.split("=", 1)[1]): path
                for path in (data_root / ARCHIVE_REL).glob("symbol=*")
                if path.is_dir()
                and "__NIFTY" not in path.name.upper()
                and _norm_symbol(path.name.split("=", 1)[1]) not in INDEX_SYMBOLS
            }
            chosen = choose_universe(
                available,
                pd.read_parquet(fno_path),
                universe=args.universe,
                max_symbols=args.max_symbols,
            )
        else:
            if args.no_upload:
                raise RuntimeError("--no-upload is only valid with --drive-root")
            from persistent_store import GoogleDriveStore

            store = GoogleDriveStore()
            fno_path, nifty_path, chosen = _download_inputs(data_root, args)
            store.local_root = data_root

        status.update(
            {
                "fno_parquet": str(fno_path),
                "nifty_parquet": str(nifty_path),
                "symbols_selected": len(chosen),
            }
        )
        write_status()

        audit_json = work / "input_audit.json"
        audit_md = work / "input_audit.md"
        artifacts.extend([audit_json, audit_md])
        audit_cmd = [
            sys.executable,
            "audit_retraining_inputs.py",
            "--drive-root",
            str(data_root),
            "--fno-parquet",
            str(fno_path),
            "--nifty-parquet",
            str(nifty_path),
            "--max-equity-symbols",
            "40",
            "--json-out",
            str(audit_json),
            "--md-out",
            str(audit_md),
        ]
        audit_code = _run(audit_cmd, log_dir / "audit.log")
        if not audit_json.is_file():
            write_status(
                status="DATA_NOT_READY",
                reason="input audit produced no report (missing NIFTY/FNO or unreadable inputs)",
                audit_exit_code=audit_code,
            )
            return finish(2)

        report = json.loads(audit_json.read_text(encoding="utf-8"))
        ready = report.get("largest_ready_window") or {}
        sessions = int(ready.get("sessions") or 0)
        status.update(
            {
                "audit_verdict": report.get("verdict"),
                "audit_exit_code": audit_code,
                "covered_sessions": sessions,
                "covered_start": ready.get("start"),
                "covered_end": ready.get("end"),
            }
        )
        if not args.drive_root:
            expected = (
                str(args.target_session_date).strip()
                if getattr(args, "target_session_date", None) and str(args.target_session_date).strip()
                else latest_completed_nse_session(datetime.now(IST)).isoformat()
            )
            equity_last = (report.get("equity") or {}).get("last_session")
            nifty_last = (report.get("nifty") or {}).get("max_date")
            fno_last = (report.get("fno") or {}).get("max_date")
            fresh, freshness_reason, freshness_details = context_freshness(
                equity_last, nifty_last, fno_last, expected
            )
            status.update(
                {
                    **freshness_details,
                    "archive_fresh": fresh,
                }
            )
            print("RETRAIN_CONTEXT_FRESHNESS=" + json.dumps(freshness_details, sort_keys=True), flush=True)
            if not fresh and not args.allow_stale_archive:
                write_status(
                    status="DATA_NOT_READY",
                    reason=freshness_reason,
                    stale_archive=True,
                )
                return finish(2)
        try:
            min_train, holdout = training_window(sessions)
        except ValueError as exc:
            write_status(
                status="DATA_NOT_READY",
                reason=str(exc),
                insufficient_history=True,
            )
            return finish(2)
        status.update({"min_train_sessions": min_train, "holdout_sessions": holdout})
        if sessions < 200:
            warning = (
                f"only {sessions} covered sessions (<200); continuing with a reduced "
                f"window (min_train={min_train}, holdout={holdout}) by operator request"
            )
            status.update({"insufficient_history": True, "history_warning": warning})
            write_status()
            print("HISTORY_WARNING " + warning, flush=True)
        else:
            status["insufficient_history"] = False

        bars_dir = work / "bars_5m"
        min_symbol_sessions = 200 if sessions >= 200 else 0
        assemble_cmd = [
            sys.executable,
            "assemble_native_5m_bars.py",
            "--drive-root",
            str(data_root),
            "--out-dir",
            str(bars_dir),
            "--sessions",
            str(args.sessions),
            "--min-sessions",
            str(min_symbol_sessions),
            "--clean",
            "--symbols",
            ",".join(chosen),
        ]
        if getattr(args, "target_session_date", None) and str(args.target_session_date).strip():
            assemble_cmd.extend(["--end", str(args.target_session_date).strip()])
        if _run(assemble_cmd, log_dir / "assemble.log") != 0:
            write_status(status="ASSEMBLE_FAILED")
            return finish(1)
        bars_manifest = bars_dir / "manifest.json"
        artifacts.append(bars_manifest)
        if bars_manifest.is_file():
            manifest = json.loads(bars_manifest.read_text(encoding="utf-8"))
            status.update(
                {
                    "trained_through": manifest.get("last_session"),
                    "training_first_session": manifest.get("first_session"),
                    "training_sessions": manifest.get("sessions"),
                    "training_rows": manifest.get("rows"),
                    "training_symbols_written": manifest.get("symbols_written"),
                }
            )
            write_status()
        if not list((bars_dir / "parts").glob("part-*.parquet")):
            raise RuntimeError("assembler produced no training parts")
        if not args.drive_root:
            # Release tmpfs memory held by the 500 downloaded symbol archives before training starts.
            removed = _cleanup_symbol_archives(data_root)
            print(f"TMPFS_CLEANUP_SYMBOL_DIRS={removed}", flush=True)

        def _build_train_cmd(target_out: Path, *, use_v2: bool, use_horizon: bool) -> list[str]:
            cmd = [
                sys.executable,
                "pretrain_pipeline.py",
                "--backfill-parquet",
                str(bars_dir / "parts"),
                "--market-parquet",
                str(nifty_path),
                "--fno-parquet",
                str(fno_path),
                "--out",
                str(target_out),
                "--cost",
                str(args.cost),
                "--warmup-bars",
                "0" if (use_v2 or use_horizon) else str(args.warmup_bars),
                "--min-train-sessions",
                str(min_train),
                "--holdout-sessions",
                str(holdout),
                "--n-splits",
                str(args.n_splits),
                "--stride",
                str(args.stride),
                "--max-train-rows",
                str(args.max_train_rows),
            ]
            if tradable and not use_horizon:
                cmd += ["--entry-lag-bars", str(args.entry_lag_bars), "--min-price", str(args.min_price),
                        "--min-liquidity-quantile", str(args.min_liquidity_quantile)]
                if args.long_only:
                    cmd.append("--long-only")
            if use_v2 or use_horizon:
                min_ctx = MIN_CTX_SESSIONS if sessions >= 200 else min(MIN_CTX_SESSIONS, max(20, sessions // 2))
                ctx_args, ctx_label = _v2_context_args(
                    data_root, store, fno_path, bool(args.drive_root), min_ctx_sessions=min_ctx
                )
                status["daily_context"] = ctx_label
                write_status()
                cmd += ["--feature-set", "v2", "--target-mode", "zscore", "--drop-flat", "--include-open"]
                if use_horizon:
                    cmd += ["--horizon-model"]
                else:
                    cmd += ["--ab"]
                cmd += ctx_args
            return cmd

        train_log = log_dir / "train.log"
        train_cmd = _build_train_cmd(out, use_v2=bool(args.v2), use_horizon=bool(args.horizon_model))
        train_rc = _run(train_cmd, train_log)
        if train_rc != 0:
            # A negative code is a signal (e.g. -9 = SIGKILL from the container memory limit). Keep the tail in
            # status and upload the log so failures explain themselves.
            write_status(
                status="TRAINING_FAILED",
                train_returncode=train_rc,
                train_log_tail=_log_tail(train_log),
            )
            artifacts.append(train_log)
            return finish(1)

        training_report = out / "training_report.json"
        bundle = out / "candidate_bundle.joblib"
        artifacts.extend([training_report, bundle, train_log])
        if not bundle.is_file() or not training_report.is_file():
            raise RuntimeError("trainer did not write the candidate bundle and report")
        report_doc = json.loads(training_report.read_text(encoding="utf-8"))
        result = report_doc.get("result", {})
        training_coverage = report_doc.get("coverage")
        print("COVERAGE_REPORT=" + json.dumps(training_coverage, sort_keys=True), flush=True)
        gate = result.get("gate") or {}
        status.update(
            {
                "status": "COMPLETED_PASS" if result.get("verdict") == "PASS" else "COMPLETED_FAIL",
                "training_verdict": result.get("verdict"),
                "training_coverage": training_coverage,
                "gate": gate,
                "holdout_auc": result.get("holdout_auc"),
                "holdout_trading": result.get("holdout_trading"),
                "tradability_check": result.get("tradability_check"),
                "capital_plan_simulation": result.get("capital_plan_simulation"),
                "execution": result.get("execution"),
                "holdout_gross_concentration": result.get("holdout_gross_concentration"),
                "candidate_bundle_sha256": _sha256(bundle),
                "training_report_sha256": _sha256(training_report),
            }
        )
        if args.horizon_model:
            status["holdout_auc_by_horizon"] = result.get("holdout_auc_by_horizon")
            status["holdout_return_ic"] = result.get("holdout_return_ic")
        write_status()

        if args.also_horizon and not args.horizon_model:
            hz_out = out.parent / f"{out.name}_horizon"
            hz_out.mkdir(parents=True, exist_ok=True)
            hz_log = log_dir / "train_horizon.log"
            hz_cmd = _build_train_cmd(hz_out, use_v2=True, use_horizon=True)
            hz_rc = _run(hz_cmd, hz_log)
            if hz_rc != 0:
                hz_fail: dict[str, Any] = {
                    "run_id": run_id,
                    "horizon_model": True,
                    "status": "TRAINING_FAILED",
                    "train_returncode": hz_rc,
                    "train_log_tail": _log_tail(hz_log),
                    "finished_at_utc": _now(),
                }
                hz_status_path = work / "retrain_horizon_status.json"
                hz_status_path.write_text(json.dumps(hz_fail, indent=2, sort_keys=True), encoding="utf-8")
                if store is not None and not args.no_upload:
                    try:
                        hz_up = _upload_run(
                            store,
                            run_id,
                            hz_fail,
                            [hz_log, hz_status_path],
                            hz_status_path,
                            remote_models=REMOTE_HORIZON_MODELS,
                        )
                        hz_fail.update(hz_up)
                    except Exception as exc:  # noqa: BLE001
                        hz_fail["upload_error"] = f"{type(exc).__name__}: {exc}"
                status["horizon_run"] = hz_fail
                artifacts.append(hz_log)
                print("HORIZON_RETRAIN_STATUS=" + json.dumps(hz_fail, sort_keys=True), flush=True)
                write_status()
            else:
                hz_report = hz_out / "training_report.json"
                hz_bundle = hz_out / "candidate_bundle.joblib"
                if not hz_bundle.is_file() or not hz_report.is_file():
                    raise RuntimeError("horizon trainer did not write candidate bundle and report")
                hz_doc = json.loads(hz_report.read_text(encoding="utf-8"))
                hz_res = hz_doc.get("result", {})
                # ``training_sessions`` is the union calendar across symbols, so it is
                # legitimately larger than the per-symbol ``sessions_requested`` retention.
                bars_manifest_path = bars_dir / "manifest.json"
                bars_doc = (
                    json.loads(bars_manifest_path.read_text(encoding="utf-8"))
                    if bars_manifest_path.is_file()
                    else {}
                )
                hz_status_path = work / "retrain_horizon_status.json"
                hz_status: dict[str, Any] = {
                    **{k: status[k] for k in ("run_id", "started_at_utc", "universe", "sessions_requested", "max_symbols", "cost", "trained_through", "daily_context") if k in status},
                    "warmup_bars": 0,
                    "horizon_model": True,
                    "status": "COMPLETED_PASS" if hz_res.get("verdict") == "PASS" else "COMPLETED_FAIL",
                    "training_verdict": hz_res.get("verdict"),
                    "training_sessions": status.get("training_sessions"),
                    "training_sessions_union": True,
                    "sessions_retained_per_symbol": bars_doc.get("sessions_retained_per_symbol"),
                    "training_coverage": hz_doc.get("coverage"),
                    "gate": hz_res.get("gate") or {},
                    "holdout_auc": hz_res.get("holdout_auc"),
                    "holdout_auc_by_horizon": hz_res.get("holdout_auc_by_horizon"),
                    "holdout_return_ic": hz_res.get("holdout_return_ic"),
                    "holdout_trading": hz_res.get("holdout_trading"),
                    "tradability_check": hz_res.get("tradability_check"),
                    "capital_plan_simulation": hz_res.get("capital_plan_simulation"),
                    "execution": hz_res.get("execution"),
                    "holdout_gross_concentration": hz_res.get("holdout_gross_concentration"),
                    "candidate_bundle_sha256": _sha256(hz_bundle),
                    "training_report_sha256": _sha256(hz_report),
                    "finished_at_utc": _now(),
                }
                hz_status_path.write_text(json.dumps(hz_status, indent=2, sort_keys=True), encoding="utf-8")
                if store is not None and not args.no_upload:
                    hz_up = _upload_run(store, run_id, hz_status, [hz_report, hz_bundle, hz_log, hz_status_path], hz_status_path, remote_models=REMOTE_HORIZON_MODELS)
                    hz_status.update(hz_up)
                status["horizon_run"] = hz_status
                print("HORIZON_RETRAIN_STATUS=" + json.dumps(hz_status, sort_keys=True), flush=True)
                write_status()

        return finish(0)
    except Exception as exc:
        traceback.print_exc()
        write_status(
            status="FAILED",
            reason=f"{type(exc).__name__}: {exc}",
        )
        artifacts.extend([log_path])
        return finish(1)


if __name__ == "__main__":
    raise SystemExit(main())
