#!/usr/bin/env python3
"""Backfill missing 15:30 IST close snapshots across all previous trading sessions.

Drive-only script: scans ``production_data/all_universe_minute_snapshots/YYYY/MM/DD``
for completed NSE trading sessions lacking a valid ``snapshot_YYYYMMDD_1530.parquet``
and ``manifest_YYYYMMDD_1530.json``. Each missing 15:30 slot is reconstructed first
from any complete Drive shard set, and otherwise from the persisted 5-minute archive
(``olo_5m_archive`` plus any ``intraday_5m_live`` captures for that date). Never
calls INDstocks and never fabricates prices.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import tempfile
from datetime import date, datetime, time
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

from all_universe_snapshot_assembly import (
    FOLDER_MIME,
    SHARD_SUBDIR,
    canonical_artifact_names,
    normalized_cycle_minute,
)
from audit_all_universe_minute_snapshots import (
    _download_json,
    _find_folder,
    _list_children,
)
from market_session_guard import is_nse_trading_day
from repair_missing_minute_snapshots import (
    _shard_worker_count,
    build_archive_snapshot_frame,
    repair_slot,
    repair_slot_from_archive,
)

IST = ZoneInfo("Asia/Kolkata")
SNAPSHOT_ROOT_PARTS = ["production_data", "all_universe_minute_snapshots"]
ARCHIVE_HISTORY_ROOT = "production_data/nse_official/intraday_seed/olo_5m_archive/symbols"
CLOSE_TIME = time(15, 30)
POST_CLOSE_READY_TIME = time(15, 32)
YEAR_RE = re.compile(r"^\d{4}$")
TWO_DIGIT_RE = re.compile(r"^\d{2}$")


def _slot_key(session_date: date) -> str:
    return f"{session_date:%Y%m%d}_1530"


def _is_completed_session(session_date: date, now_ist: datetime) -> bool:
    if not is_nse_trading_day(session_date):
        return False
    if session_date < now_ist.date():
        return True
    if session_date == now_ist.date():
        return now_ist.time() >= POST_CLOSE_READY_TIME
    return False


def discover_session_folders(
    store: Any,
    *,
    now_ist: datetime | None = None,
    start_date: date | None = None,
    end_date: date | None = None,
) -> list[tuple[date, str]]:
    """Return sorted ``(session_date, folder_id)`` for completed session folders on Drive."""
    now = now_ist or datetime.now(IST)
    now = now.replace(tzinfo=IST) if now.tzinfo is None else now.astimezone(IST)

    root_id = _find_folder(store, SNAPSHOT_ROOT_PARTS)
    if not root_id:
        return []

    sessions_by_date: dict[date, str] = {}
    for year_item in _list_children(store, root_id):
        if year_item.get("mimeType") != FOLDER_MIME:
            continue
        year_name = str(year_item.get("name") or "")
        if not YEAR_RE.match(year_name):
            continue
        year_num = int(year_name)
        for month_item in _list_children(store, year_item["id"]):
            if month_item.get("mimeType") != FOLDER_MIME:
                continue
            month_name = str(month_item.get("name") or "")
            if not TWO_DIGIT_RE.match(month_name):
                continue
            month_num = int(month_name)
            for day_item in _list_children(store, month_item["id"]):
                if day_item.get("mimeType") != FOLDER_MIME:
                    continue
                day_name = str(day_item.get("name") or "")
                if not TWO_DIGIT_RE.match(day_name):
                    continue
                try:
                    session_date = date(year_num, month_num, int(day_name))
                except ValueError:
                    continue
                if start_date and session_date < start_date:
                    continue
                if end_date and session_date > end_date:
                    continue
                if not _is_completed_session(session_date, now):
                    continue
                sessions_by_date.setdefault(session_date, str(day_item["id"]))

    return sorted(sessions_by_date.items(), key=lambda item: item[0])


def session_needs_1530_backfill(
    store: Any,
    session_date: date,
    day_files: list[dict[str, Any]],
) -> tuple[bool, str]:
    """Return ``(needs_backfill, reason)`` for one session's 15:30 slot."""
    minute = normalized_cycle_minute(datetime.combine(session_date, CLOSE_TIME, tzinfo=IST))
    names = canonical_artifact_names(minute)
    by_name = {str(item.get("name") or ""): item for item in day_files}
    has_snapshot = names["snapshot_name"] in by_name
    manifest_item = by_name.get(names["manifest_name"])

    if not has_snapshot and not manifest_item:
        return True, "MISSING_SNAPSHOT_AND_MANIFEST"
    if not has_snapshot:
        return True, "MISSING_SNAPSHOT"
    if not manifest_item:
        return True, "MISSING_MANIFEST"

    try:
        manifest = _download_json(store, manifest_item["id"])
    except Exception as exc:
        return True, f"CORRUPT_MANIFEST:{type(exc).__name__}"

    status = str(manifest.get("status") or "").upper()
    if status not in {"STORED", "OK"}:
        return True, f"NON_STORED_MANIFEST:{status or 'EMPTY'}"
    if manifest.get("snapshot_persisted") is False:
        return True, "MANIFEST_NOT_PERSISTED"
    return False, "ALREADY_AVAILABLE"


def _load_full_archive_histories(
    store: Any,
    roster: list[str],
    work_dir: Path,
    max_minute: pd.Timestamp,
) -> dict[str, pd.DataFrame]:
    """Load full-history 5m archive frames once across all missing sessions."""
    from drive_all_nse_prediction_compiler import (
        MARKET_CONTEXT_SYMBOL,
        _download,
        _download_symbol_histories,
        _find_remote,
        _list_children,
    )

    cache_dir = work_dir / "history_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    index_path = cache_dir / "index.json"
    try:
        cache_index = json.loads(index_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        cache_index = {}

    history: dict[str, pd.DataFrame] = {}
    archive_folder = _find_remote(store, ARCHIVE_HISTORY_ROOT)
    if archive_folder:
        wanted = {str(s).strip().upper() for s in roster if str(s).strip()}
        tasks: list[tuple[str, str]] = []
        for folder in _list_children(store, archive_folder["id"]):
            name = str(folder.get("name") or "")
            if folder.get("mimeType") != FOLDER_MIME or not name.startswith("symbol="):
                continue
            symbol = name.split("=", 1)[1].strip().upper()
            if symbol in wanted and symbol != MARKET_CONTEXT_SYMBOL:
                tasks.append((symbol, str(folder["id"])))
        if tasks:
            # Pass a generous lookback (e.g. 500 sessions * 75 bars = 37,500) so
            # every historical trading session in the 500-day archive is retained.
            _download_symbol_histories(
                store, tasks, cache_dir, max_minute, 50_000, history, cache_index
            )
    index_path.write_text(json.dumps(cache_index, sort_keys=True), encoding="utf-8")
    return history


def _merge_live_day_bars(
    store: Any,
    history: dict[str, pd.DataFrame],
    session_date: date,
    roster: list[str],
    work_dir: Path,
) -> dict[str, pd.DataFrame]:
    """Overlay ``intraday_5m_live`` captures for ``session_date`` onto ``history``."""
    from consolidate_live_5m_into_archive import OHLCV, _day_snapshots

    live_frames = _day_snapshots(
        store,
        pd.Timestamp(datetime.combine(session_date, CLOSE_TIME, tzinfo=IST)),
        set(roster),
        work_dir / "live_day_cache",
    )
    if not live_frames:
        return history

    merged = dict(history)
    for symbol, live_df in live_frames.items():
        if live_df is None or live_df.empty:
            continue
        existing = merged.get(symbol)
        if existing is None or existing.empty:
            merged[symbol] = live_df[OHLCV]
        else:
            combined = pd.concat([existing[OHLCV], live_df[OHLCV]]).sort_index()
            merged[symbol] = combined.loc[~combined.index.duplicated(keep="last")]
    return merged


def run_1530_backfill(
    *,
    dry_run: bool = False,
    start_date: date | None = None,
    end_date: date | None = None,
    roster: list[str] | None = None,
    history_work_dir: Path | None = None,
) -> dict[str, Any]:
    """Backfill missing 15:30 IST snapshots across all discovered Drive sessions."""
    from persistent_store import GoogleDriveStore
    from prediction_universe import authoritative_roster

    store = GoogleDriveStore()
    now_ist = datetime.now(IST)
    sessions = discover_session_folders(
        store, now_ist=now_ist, start_date=start_date, end_date=end_date
    )

    already_available: list[str] = []
    missing_sessions: list[dict[str, Any]] = []
    for session_date, folder_id in sessions:
        day_files = _list_children(store, folder_id)
        needs, reason = session_needs_1530_backfill(store, session_date, day_files)
        if needs:
            missing_sessions.append({
                "session_date": session_date,
                "folder_id": folder_id,
                "day_files": day_files,
                "reason": reason,
            })
        else:
            already_available.append(session_date.isoformat())

    if dry_run or not missing_sessions:
        return {
            "status": "DRY_RUN" if dry_run else "NO_GAPS",
            "sessions_scanned": len(sessions),
            "already_available_count": len(already_available),
            "missing_count": len(missing_sessions),
            "missing_dates": [
                {"date": item["session_date"].isoformat(), "reason": item["reason"]}
                for item in missing_sessions
            ],
            "backfilled_count": 0,
            "skipped_count": 0,
            "backfilled": [],
            "skipped": [],
        }

    selected_roster = sorted(roster or authoritative_roster())
    work_root = history_work_dir or Path(tempfile.mkdtemp(prefix="backfill_1530_"))
    max_minute = pd.Timestamp(
        datetime.combine(missing_sessions[-1]["session_date"], CLOSE_TIME, tzinfo=IST)
    )
    archive_history: dict[str, pd.DataFrame] | None = None

    backfilled: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []

    for item in missing_sessions:
        session_date = item["session_date"]
        day_files = item["day_files"]
        minute = normalized_cycle_minute(datetime.combine(session_date, CLOSE_TIME, tzinfo=IST))
        key = _slot_key(session_date)

        # 1) Prefer deterministic shard re-assembly if all shards exist.
        by_name = {str(entry.get("name") or ""): entry for entry in day_files}
        shards_folder = by_name.get(SHARD_SUBDIR)
        shard_files = (
            _list_children(store, shards_folder["id"])
            if shards_folder and shards_folder.get("mimeType") == FOLDER_MIME
            else []
        )
        worker_count = _shard_worker_count(shard_files, key) if shard_files else None
        shard_result: dict[str, Any] | None = None
        if worker_count is not None:
            shard_result = repair_slot(
                store,
                minute,
                worker_count=worker_count,
                work_dir=work_root,
                expected_universe=selected_roster if len(selected_roster) == 500 else None,
            )
            if shard_result["status"] == "VALIDATED" and shard_result["snapshot_persisted"]:
                backfilled.append({
                    "session_date": session_date.isoformat(),
                    "method": "SHARD_REASSEMBLY",
                    **shard_result,
                })
                continue

        # 2) Otherwise reconstruct from the 5m archive (+ any live 5m capture for that day).
        if archive_history is None:
            archive_history = _load_full_archive_histories(
                store, selected_roster, work_root, max_minute
            )
        frame = build_archive_snapshot_frame(archive_history, minute, selected_roster)
        if len(frame) < len(selected_roster):
            session_history = _merge_live_day_bars(
                store, archive_history, session_date, selected_roster, work_root
            )
            frame = build_archive_snapshot_frame(session_history, minute, selected_roster)
        if frame.empty:
            skipped.append({
                "session_date": session_date.isoformat(),
                "reason": "NO_1530_ARCHIVE_OR_LIVE_BARS",
                "missing_reason": item["reason"],
                "shard_repair_status": shard_result.get("status") if shard_result else None,
            })
            continue

        try:
            repaired = repair_slot_from_archive(
                store,
                minute,
                frame,
                roster_size=len(selected_roster),
                work_dir=work_root,
            )
            backfilled.append({
                "session_date": session_date.isoformat(),
                "method": "ARCHIVE_REPAIR",
                **repaired,
            })
        except Exception as exc:
            skipped.append({
                "session_date": session_date.isoformat(),
                "reason": f"ARCHIVE_REPAIR_FAILED:{type(exc).__name__}:{str(exc)[:240]}",
                "missing_reason": item["reason"],
            })

    return {
        "status": "COMPLETED" if not skipped else "COMPLETED_WITH_SKIPS",
        "sessions_scanned": len(sessions),
        "already_available_count": len(already_available),
        "missing_count": len(missing_sessions),
        "backfilled_count": len(backfilled),
        "skipped_count": len(skipped),
        "backfilled": backfilled,
        "skipped": skipped,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="List missing 15:30 sessions without writing")
    parser.add_argument("--start-date", default="", help="Optional earliest YYYY-MM-DD session to check")
    parser.add_argument("--end-date", default="", help="Optional latest YYYY-MM-DD session to check")
    parser.add_argument(
        "--work-dir",
        default="",
        help="Optional cache directory for downloaded archive histories",
    )
    parser.add_argument(
        "--output-json",
        default="",
        help="Optional path to write the clean JSON report",
    )
    args = parser.parse_args(argv)

    start_date = date.fromisoformat(args.start_date.strip()) if args.start_date.strip() else None
    end_date = date.fromisoformat(args.end_date.strip()) if args.end_date.strip() else None
    work_dir = Path(args.work_dir.strip()) if args.work_dir.strip() else None
    if work_dir is not None:
        work_dir.mkdir(parents=True, exist_ok=True)

    report = run_1530_backfill(
        dry_run=args.dry_run,
        start_date=start_date,
        end_date=end_date,
        history_work_dir=work_dir,
    )
    rendered = json.dumps(report, indent=2, sort_keys=True, default=str)
    if args.output_json.strip():
        out_path = Path(args.output_json.strip())
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(rendered, encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
