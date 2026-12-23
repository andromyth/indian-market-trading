#!/usr/bin/env python3
"""Fill same-day five-minute history gaps after the close and before consolidation.

The live worker can miss a five-minute history capture while still writing the
quote snapshot. Drive-only recovery cannot create those bars. This script
discovers the affected slots, triggers the existing Cloud Run provider backfill
for the pinned roster, and waits for it to finish. It never writes snapshots or
predictions itself and never runs during the cash session.
"""
from __future__ import annotations

import argparse
import io
import tempfile
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import date, datetime, time as clock_time, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

IST = ZoneInfo("Asia/Kolkata")
PROJECT_ID = os.getenv("PROJECT_ID", "indian-market-trading")
REGION = os.getenv("REGION", "asia-south1")
SERVICE = os.getenv("SERVICE", "indian-market-intraday-worker")
LIVE_HISTORY_ROOT = "production_data/nse_official/intraday_5m_live"
PREDICTION_ROOT = "production_data/all_nse_minute_predictions"
SNAPSHOT_ROOT = "production_data/all_universe_minute_snapshots"
CONFIRM = "START_NATIVE_5M_BACKFILL"
MAX_BACKFILL_REQUEST_BYTES = 8192
DONE_STATUSES = {"COMPLETED", "COMPLETED_WITH_GAPS"}
FAILED_STATUSES = {"FAILED", "ERROR"}
ACTIVE_STATUSES = {"RUNNING", "PAUSED_FOR_LIVE_MARKET"}
MANIFEST_RE = re.compile(r"^manifest_(\d{8}_\d{4})\.json$")


def resolve_session_date(raw: str | None = None) -> date:
    from market_session_guard import is_nse_trading_day

    if raw:
        return date.fromisoformat(raw)
    now = datetime.now(IST)
    session = now.date()
    if now.time() < clock_time(9, 15):
        session -= timedelta(days=1)
    while not is_nse_trading_day(session):
        session -= timedelta(days=1)
    return session


def missing_live_history_slots(files: list[dict[str, Any]], session_date: date) -> list[str]:
    from consolidate_live_5m_into_archive import expected_session_slots

    stamp = f"{session_date:%Y%m%d}"
    present = {str(item.get("name") or "") for item in files}
    missing: list[str] = []
    for slot in expected_session_slots():
        label = slot.strftime("%H%M")
        if f"capture_{stamp}_{label}.parquet" not in present:
            missing.append(label)
    return missing


def missing_snapshot_slots(
    files: list[dict[str, Any]],
    session_date: date,
    as_of: datetime | None = None,
) -> list[str]:
    from audit_all_universe_minute_snapshots import expected_minutes

    present = {str(item.get("name") or "") for item in files}
    missing: list[str] = []
    for key in expected_minutes(session_date, as_of=as_of):
        if f"snapshot_{key}.parquet" not in present:
            missing.append(key)
    return missing


def warming_prediction_slots(
    manifests: list[tuple[str, dict[str, Any]]],
) -> list[str]:
    slots: list[str] = []
    for name, manifest in manifests:
        match = MANIFEST_RE.match(name)
        if not match:
            continue
        counts = manifest.get("prediction_status_counts") or {}
        if int(manifest.get("prediction_count") or 0) == 0 and int(
            counts.get("WARMING_HISTORY") or 0
        ) > 0:
            slots.append(match.group(1))
    return sorted(set(slots))


def discover_gap_state(
    *,
    session_date: date,
    live_history_files: list[dict[str, Any]],
    prediction_manifests: list[tuple[str, dict[str, Any]]],
    snapshot_files: list[dict[str, Any]] | None = None,
    roster: list[str],
    as_of: datetime | None = None,
) -> dict[str, Any]:
    missing_history = missing_live_history_slots(live_history_files, session_date)
    warming = warming_prediction_slots(prediction_manifests)
    missing_snapshots = (
        missing_snapshot_slots(snapshot_files, session_date, as_of=as_of)
        if snapshot_files is not None
        else []
    )
    needs_backfill = bool(missing_history or warming or missing_snapshots)
    return {
        "session_date": session_date.isoformat(),
        "needs_backfill": needs_backfill,
        "missing_live_history_slots": missing_history,
        "warming_prediction_slots": warming,
        "missing_snapshot_slots": missing_snapshots,
        "gap_symbol_count": len(roster) if needs_backfill else 0,
        "reason": (
            "missing_live_history_slots"
            if missing_history
            else "warming_prediction_slots"
            if warming
            else "missing_snapshot_slots"
            if missing_snapshots
            else "none"
        ),
    }


def backfill_symbol_argument(symbols: list[str], max_chars: int = 800) -> str:
    joined = ",".join(symbols)
    return joined if len(joined) <= max_chars else ""


def backfill_payload(session_date: date, symbols: list[str]) -> dict[str, str]:
    return {
        "confirm": CONFIRM,
        "end_date": session_date.isoformat(),
        "replace_existing_history": "no",
        "symbols": backfill_symbol_argument(symbols),
    }


def classify_backfill_status(status: str) -> str:
    value = str(status or "").upper()
    if value in DONE_STATUSES:
        return "DONE"
    if value in FAILED_STATUSES:
        return "FAILED"
    if value in ACTIVE_STATUSES:
        return "ACTIVE"
    if value in {"IDLE", ""}:
        return "IDLE"
    return "UNKNOWN"


def _gcloud(*args: str) -> str:
    result = subprocess.run(
        ["gcloud", *args],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    return result.stdout.strip()


def service_url() -> str:
    configured = os.getenv("BACKFILL_SERVICE_URL", "").strip()
    if configured:
        return configured.rstrip("/")
    return _gcloud(
        "run",
        "services",
        "describe",
        SERVICE,
        f"--project={PROJECT_ID}",
        f"--region={REGION}",
        "--format=value(status.url)",
    )


def identity_token(audience: str, service_account: str | None = None) -> str:
    configured = os.getenv("BACKFILL_IDENTITY_TOKEN", "").strip()
    if configured:
        return configured
    args = [
        "auth",
        "print-identity-token",
        f"--audiences={audience}",
    ]
    if service_account:
        args.append(f"--impersonate-service-account={service_account}")
    return _gcloud(*args)


def _request_json(
    url: str,
    token: str,
    *,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
) -> tuple[int, dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    request = urllib.request.Request(
        url,
        data=data,
        method=method,
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/json",
            "Content-Type": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            raw = response.read().decode("utf-8")
            return response.status, json.loads(raw or "{}")
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            body = json.loads(raw or "{}")
        except json.JSONDecodeError:
            body = {"raw": raw}
        return exc.code, body


TRANSIENT_START_HTTP_CODES = frozenset({429, 502, 503, 504})


def start_backfill(
    url: str,
    token: str,
    session_date: date,
    symbols: list[str],
    *,
    exact_symbols: bool = False,
    retries: int = 3,
    retry_delay_seconds: float = 5.0,
) -> dict[str, Any]:
    payload = backfill_payload(session_date, symbols)
    if exact_symbols:
        payload["symbols"] = ",".join(symbols)
    size = len(json.dumps(payload).encode("utf-8"))
    if size > MAX_BACKFILL_REQUEST_BYTES:
        raise ValueError(f"BACKFILL_PAYLOAD_TOO_LARGE bytes={size} limit={MAX_BACKFILL_REQUEST_BYTES}")
    attempts = max(1, int(retries))
    code = 0
    body: dict[str, Any] = {}
    status = ""
    for attempt in range(1, attempts + 1):
        code, body = _request_json(
            f"{url}/backfill",
            token,
            method="POST",
            payload=payload,
        )
        status = str(body.get("status") or "").upper()
        if code == 202 and status == "BACKFILL_STARTED":
            return {"http_status": code, "status": status}
        if code == 409 and status in {"BACKFILL_ALREADY_RUNNING", "BACKFILL_START_IN_PROGRESS"}:
            return {"http_status": code, "status": status}
        if code == 423 and status == "BACKFILL_OUTSIDE_ALLOWED_WINDOW":
            # A delayed scheduled run can land inside the live-priority window.
            # Treat it as a benign deferral so consolidation/retraining can still
            # proceed; the next in-window run will collect the missing bars.
            return {
                "http_status": code,
                "status": status,
                "next_allowed_time_ist": body.get("next_allowed_time_ist"),
            }
        if code in TRANSIENT_START_HTTP_CODES and attempt < attempts:
            delay = max(0.0, float(retry_delay_seconds)) * attempt
            print(
                f"SAME_DAY_BACKFILL_START_RETRY attempt={attempt}/{attempts} "
                f"http={code} status={status} sleep_seconds={delay:.1f}",
                flush=True,
            )
            if delay > 0:
                time.sleep(delay)
            continue
        break
    detail = body.get("reason") or body.get("error") or ""
    suffix = f" detail={detail}" if detail else ""
    raise RuntimeError(
        "BACKFILL_START_FAILED http=" + str(code) + " status=" + status + suffix
    )


def backfill_state(url: str, token: str) -> dict[str, Any]:
    code, body = _request_json(f"{url}/backfillz", token)
    if code != 200:
        return {"http_status": code, "status": "", "state": {}}
    state = body.get("five_minute_backfill") or {}
    return {
        "http_status": code,
        "status": str(body.get("status") or state.get("status") or "").upper(),
        "state": state,
    }


def _belongs_to_session(current: dict[str, Any], session_date: date) -> bool:
    state = current.get("state") or {}
    target_end_date = str(state.get("target_end_date") or "").strip()
    if target_end_date:
        try:
            return date.fromisoformat(target_end_date[:10]) == session_date
        except ValueError:
            pass
    started = str(state.get("started_at_utc") or "")
    return bool(started) and started[:10] == session_date.isoformat()


def should_skip_existing_backfill(
    current: dict[str, Any],
    session_date: date,
    *,
    force: bool = False,
    now: datetime | None = None,
    retry_minutes: int = 30,
) -> bool:
    """Skip only a clean session run, or a gapped run still inside its cooldown."""
    if force or not _belongs_to_session(current, session_date):
        return False
    status = str(current.get("status") or "").upper()
    if status == "COMPLETED":
        return True
    if status != "COMPLETED_WITH_GAPS":
        return False
    updated_raw = str((current.get("state") or {}).get("updated_at_utc") or "")
    if not updated_raw:
        return False
    try:
        updated_at = datetime.fromisoformat(updated_raw.replace("Z", "+00:00"))
    except ValueError:
        return False
    if updated_at.tzinfo is None:
        updated_at = updated_at.replace(tzinfo=timezone.utc)
    reference = now or datetime.now(timezone.utc)
    return (reference - updated_at) < timedelta(minutes=max(0, int(retry_minutes)))


def wait_for_backfill(
    url: str,
    token: str,
    *,
    session_date: date,
    max_wait_minutes: int,
    interval_seconds: int = 15,
) -> dict[str, Any]:
    deadline = time.monotonic() + max(1, int(max_wait_minutes)) * 60
    started = time.monotonic()
    saw_active = False
    last: dict[str, Any] = {"status": "UNKNOWN"}
    while time.monotonic() < deadline:
        current = backfill_state(url, token)
        last = current
        kind = classify_backfill_status(current.get("status", ""))
        print(
            "SAME_DAY_BACKFILL_STATE="
            + json.dumps(
                {
                    "status": current.get("status"),
                    "http_status": current.get("http_status"),
                    "phase": (current.get("state") or {}).get("phase"),
                    "updated_at_utc": (current.get("state") or {}).get("updated_at_utc"),
                },
                sort_keys=True,
            ),
            flush=True,
        )
        if kind in {"DONE", "FAILED"}:
            if _belongs_to_session(current, session_date):
                return current
            return {"status": "IDLE", "http_status": current.get("http_status"), "state": current.get("state") or {}}
        if kind == "ACTIVE":
            saw_active = True
        if kind == "IDLE" and not saw_active and time.monotonic() - started >= 60:
            return current
        time.sleep(max(1, int(interval_seconds)))
    return {"status": "TIMEOUT", "http_status": last.get("http_status"), "state": last.get("state") or {}}


def _load_live_history_files(store: Any, session_date: date) -> list[dict[str, Any]]:
    from audit_all_universe_minute_snapshots import _find_folder, _list_children

    folder_id = _find_folder(
        store,
        LIVE_HISTORY_ROOT.split("/")
        + [f"{session_date:%Y}", f"{session_date:%m}", f"{session_date:%d}"],
    )
    return _list_children(store, folder_id) if folder_id else []


def _load_prediction_manifests(
    store: Any, session_date: date
) -> list[tuple[str, dict[str, Any]]]:
    from audit_all_universe_minute_snapshots import (
        _download_json,
        _find_folder,
        _list_children,
    )

    folder_id = _find_folder(
        store,
        PREDICTION_ROOT.split("/")
        + [f"{session_date:%Y}", f"{session_date:%m}", f"{session_date:%d}"],
    )
    files = _list_children(store, folder_id) if folder_id else []
    manifests: list[tuple[str, dict[str, Any]]] = []
    for item in files:
        name = str(item.get("name") or "")
        if not MANIFEST_RE.match(name):
            continue
        manifest = _download_json(store, item["id"])
        if manifest:
            manifests.append((name, manifest))
    return manifests


def _load_snapshot_files(store: Any, session_date: date) -> list[dict[str, Any]]:
    from audit_all_universe_minute_snapshots import _find_folder, _list_children

    folder_id = _find_folder(
        store,
        SNAPSHOT_ROOT.split("/")
        + [f"{session_date:%Y}", f"{session_date:%m}", f"{session_date:%d}"],
    )
    return _list_children(store, folder_id) if folder_id else []


def snapshot_symbol_gaps(store, session_date, roster, *, repair=False):
    """Check all 76 canonical observations and optionally fill missing roster rows."""
    import numpy as np
    import pandas as pd
    from audit_all_universe_minute_snapshots import expected_minutes
    from repair_missing_minute_snapshots import (
        build_archive_snapshot_frame, load_archive_histories, repair_slot_from_archive,
    )

    if not roster:
        raise ValueError("Cannot check snapshot coverage without a roster")
    files = _load_snapshot_files(store, session_date)
    by_name = {}
    for item in files:
        by_name.setdefault(item["name"], []).append(item)
    history = None
    gaps = {}
    with tempfile.TemporaryDirectory() as tmp:
        for key in expected_minutes(session_date):
            minute = pd.Timestamp(datetime.strptime(key, "%Y%m%d_%H%M"), tz=IST)
            matches = by_name.get(f"snapshot_{key}.parquet", [])
            if len(matches) > 1:
                raise ValueError(f"Duplicate canonical snapshots for {key}")
            frame = pd.DataFrame()
            valid = set()
            if matches:
                from persistent_store import _drive_execute_with_retry

                file_id = matches[0]["id"]
                raw = _drive_execute_with_retry(
                    "same_day_gap_download_snapshot",
                    lambda file_id=file_id: store.service.files().get_media(fileId=file_id).execute(),
                )
                frame = pd.read_parquet(io.BytesIO(raw))
                price = pd.to_numeric(frame["actual_observed_price"], errors="coerce")
                stamp = pd.to_datetime(frame["cycle_minute_ist"], utc=True, errors="coerce")
                ok = price.gt(0) & np.isfinite(price) & stamp.eq(minute) & frame["quote_status"].eq("PASS")
                valid = set(frame.loc[ok, "symbol"])
            missing = sorted(set(roster) - valid)
            if not missing:
                continue
            if repair:
                if history is None:
                    history = load_archive_histories(store, session_date, roster, Path(tmp))
                recovered = build_archive_snapshot_frame(history, minute, missing)
                if not recovered.empty:
                    if not frame.empty:
                        frame = frame.loc[~frame["symbol"].isin(recovered["symbol"])]
                    combined = pd.concat([frame, recovered], ignore_index=True)
                    repair_slot_from_archive(store, minute, combined, roster_size=len(roster),
                                             work_dir=Path(tmp))
                    missing = sorted(set(missing) - set(recovered["symbol"]))
            if missing:
                gaps[key] = missing
    return gaps


def blocking_snapshot_gaps(gaps, roster):
    """Keep every canonical timestamp mandatory; tolerate only the archive's existing per-slot sparsity budget."""
    from consolidate_live_5m_into_archive import MIN_SLOT_COVERAGE

    if not roster:
        raise ValueError("Cannot check snapshot coverage without a roster")
    return {
        slot: missing for slot, missing in gaps.items()
        if len(roster) - len(missing) < MIN_SLOT_COVERAGE * len(roster)
    }


def verified_bar_coverage(store, session_date, roster):
    """Check the requested date, not the latest available (possibly stale) session."""
    import pandas as pd
    from consolidate_live_5m_into_archive import session_coverage_report
    from repair_missing_minute_snapshots import load_archive_histories

    with tempfile.TemporaryDirectory() as tmp:
        histories = load_archive_histories(store, session_date, roster, Path(tmp))
        frames = {}
        for symbol in roster:
            frame = histories.get(symbol)
            if frame is None or frame.empty:
                continue
            index = pd.DatetimeIndex(frame.index)
            index = index.tz_convert(IST) if index.tz is not None else index.tz_localize(IST)
            day = frame.loc[index.date == session_date].copy()
            if not day.empty:
                day.index = index[index.date == session_date]
                frames[symbol] = day
        coverage = session_coverage_report(frames, roster)
    return coverage


def verify_session(store, session_date, roster, *, repair=True):
    from audit_all_universe_minute_snapshots import run_audit
    from consolidate_live_5m_into_archive import MIN_SLOT_COVERAGE

    if repair:
        snapshot_symbol_gaps(store, session_date, roster, repair=True)
    gaps = snapshot_symbol_gaps(store, session_date, roster)
    blocking_gaps = blocking_snapshot_gaps(gaps, roster)
    bar_coverage = verified_bar_coverage(store, session_date, roster)
    report, _ = run_audit(session_date, sync_drive=repair)
    failures = {k: report[k] for k in (
        "missing_prediction_minutes", "missing_prediction_manifest_minutes",
        "corrupt_prediction_manifest_minutes", "prediction_row_count_errors",
        "prediction_snapshot_link_diagnostics", "prediction_model_diagnostics",
    ) if report[k]}
    sparse = []
    for name, manifest in _load_prediction_manifests(store, session_date):
        key = MANIFEST_RE.fullmatch(name).group(1)
        if report["prediction_warmup_until"] <= key < f"{session_date:%Y%m%d}_1530":
            if int(manifest.get("prediction_count") or 0) < MIN_SLOT_COVERAGE * len(roster):
                sparse.append(key)
    print("SESSION_VERIFICATION=" + json.dumps({
        "missing_symbols_by_snapshot": gaps, "blocking_snapshot_gaps": blocking_gaps,
        "bar_coverage": bar_coverage, "prediction_failures": failures,
        "sparse_prediction_slots": sparse,
    }), flush=True)
    return 1 if blocking_gaps or not bar_coverage.get("complete") or failures or sparse else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", default="", help="NSE session date YYYY-MM-DD")
    parser.add_argument("--max-wait-minutes", type=int, default=12)
    parser.add_argument("--wait-only", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--symbols", default="", help="Comma-separated override")
    parser.add_argument(
        "--repair-snapshots",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Repair missing canonical snapshots from archive after backfill (default: true)",
    )
    parser.add_argument("--strict-session", action="store_true")
    parser.add_argument("--verify-only", action="store_true",
                        help="Read-only target-session readiness; never trigger provider backfill or write Drive")
    args = parser.parse_args()

    session_date = resolve_session_date(args.date or None)
    from market_session_guard import is_nse_trading_day

    if not is_nse_trading_day(session_date):
        print(
            "SAME_DAY_BACKFILL_JSON="
            + json.dumps(
                {"session_date": session_date.isoformat(), "status": "SKIPPED_NON_TRADING_DAY"},
                sort_keys=True,
            ),
            flush=True,
        )
        return 0

    if args.verify_only and args.wait_only:
        parser.error("--verify-only cannot be combined with --wait-only")
    if args.wait_only:
        url = service_url()
        token = identity_token(url)
        current = wait_for_backfill(
            url,
            token,
            session_date=session_date,
            max_wait_minutes=args.max_wait_minutes,
        )
        status = str(current.get("status") or "").upper()
        print(
            "SAME_DAY_BACKFILL_JSON="
            + json.dumps({"mode": "wait", "status": status}, sort_keys=True),
            flush=True,
        )
        return 0 if classify_backfill_status(status) in {"DONE", "IDLE"} else 1

    from persistent_store import GoogleDriveStore
    from prediction_universe import authoritative_roster

    store = GoogleDriveStore()
    roster = authoritative_roster()
    if args.verify_only:
        return verify_session(store, session_date, roster, repair=False)
    snapshot_files = _load_snapshot_files(store, session_date)
    state = discover_gap_state(
        session_date=session_date,
        live_history_files=_load_live_history_files(store, session_date),
        prediction_manifests=_load_prediction_manifests(store, session_date),
        snapshot_files=snapshot_files,
        roster=roster,
    )
    print(
        "SAME_DAY_BACKFILL_DISCOVERY="
        + json.dumps(state, sort_keys=True),
        flush=True,
    )
    affected = []
    if args.strict_session:
        import pandas as pd
        from consolidate_live_5m_into_archive import _day_snapshots, expected_session_slots
        snapshot_gaps = snapshot_symbol_gaps(store, session_date, roster)
        with tempfile.TemporaryDirectory() as tmp:
            frames = _day_snapshots(store, session_date, set(roster), Path(tmp))
        bar_gaps = {}
        for slot in expected_session_slots():
            stamp = pd.Timestamp(datetime.combine(session_date, slot), tz=IST)
            missing = sorted(symbol for symbol in roster
                             if symbol not in frames or stamp not in frames[symbol].index)
            if missing:
                bar_gaps[slot.isoformat()] = missing
        affected = sorted({symbol for missing in [*bar_gaps.values(), *snapshot_gaps.values()]
                           for symbol in missing})
        print("SESSION_BACKFILL_GAPS=" + json.dumps({
            "snapshots": snapshot_gaps, "bars": bar_gaps,
        }), flush=True)
        if affected:
            state.update(needs_backfill=True, gap_symbol_count=len(affected),
                         reason="strict_symbol_gaps" if not state["needs_backfill"] else state["reason"])
        if not state["needs_backfill"] and not args.dry_run:
            return verify_session(store, session_date, roster, repair=args.repair_snapshots)
    if not state["needs_backfill"]:
        print(
            "SAME_DAY_BACKFILL_JSON="
            + json.dumps({"status": "NO_GAPS", **state}, sort_keys=True),
            flush=True,
        )
        return 0

    symbols = affected or (
        [part.strip().upper() for part in args.symbols.split(",") if part.strip()]
        if args.symbols
        else roster
    )
    if args.dry_run:
        print(
            "SAME_DAY_BACKFILL_JSON="
            + json.dumps(
                {"status": "DRY_RUN", "symbols": len(symbols), **state},
                sort_keys=True,
            ),
            flush=True,
        )
        return 0

    url = service_url()
    token = identity_token(url)
    symbols_mode = "exact_symbols" if affected else (
        "explicit" if backfill_symbol_argument(symbols) else "runner_gap_detection"
    )
    force = str(os.getenv("SAME_DAY_BACKFILL_FORCE") or "").strip().lower() in {
        "1", "true", "yes",
    }
    existing = backfill_state(url, token)
    if existing.get("http_status") in {401, 403} and not os.getenv("BACKFILL_IDENTITY_TOKEN", "").strip():
        for sa in (
            f"indian-market-scheduler@{PROJECT_ID}.iam.gserviceaccount.com",
            f"intraday-scheduler@{PROJECT_ID}.iam.gserviceaccount.com",
        ):
            try:
                candidate = identity_token(url, service_account=sa)
            except Exception:
                continue
            probe = backfill_state(url, candidate)
            if probe.get("http_status") == 200:
                token = candidate
                existing = probe
                break
    try:
        retry_minutes = max(
            0, int(os.getenv("SAME_DAY_BACKFILL_GAP_RETRY_MINUTES", "30") or 30)
        )
    except ValueError:
        retry_minutes = 30
    # A clean COMPLETED session never needs another fetch. COMPLETED_WITH_GAPS is
    # retried by the later fallback runs once the cooldown expires, because the
    # provider can publish the last candles a little after the 16:05 attempt.
    already_completed = should_skip_existing_backfill(
        existing, session_date, force=force, retry_minutes=retry_minutes
    )
    if already_completed:
        started = {
            "status": "SKIPPED_ALREADY_COMPLETED",
            "previous_status": existing.get("status"),
            "updated_at_utc": (existing.get("state") or {}).get("updated_at_utc"),
        }
        current = existing
    else:
        if args.strict_session and affected:
            started = start_backfill(url, token, session_date, affected, exact_symbols=True)
        else:
            started = start_backfill(url, token, session_date, symbols)
        if str(started.get("status") or "").upper() == "BACKFILL_OUTSIDE_ALLOWED_WINDOW":
            print(
                "SAME_DAY_BACKFILL_TRIGGER=" + json.dumps(started, sort_keys=True),
                flush=True,
            )
            print(
                "SAME_DAY_BACKFILL_JSON="
                + json.dumps(
                    {
                        "status": "SKIPPED_OUTSIDE_WINDOW",
                        "trigger": started,
                        "symbols": len(symbols),
                        "symbols_mode": symbols_mode,
                        **state,
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
            return 1 if args.strict_session else 0
        current = wait_for_backfill(
            url,
            token,
            session_date=session_date,
            max_wait_minutes=args.max_wait_minutes,
        )
    print(
        "SAME_DAY_BACKFILL_TRIGGER=" + json.dumps(started, sort_keys=True),
        flush=True,
    )
    status = str(current.get("status") or "").upper()
    repair_result = None
    if (
        args.repair_snapshots
        and (classify_backfill_status(status) == "DONE" or status == "TIMEOUT")
        and state.get("missing_snapshot_slots")
    ):
        try:
            from repair_missing_minute_snapshots import run_repair

            print(
                f"Starting post-backfill snapshot repair for {len(state['missing_snapshot_slots'])} missing slot(s)...",
                flush=True,
            )
            repair_result = run_repair(
                session_date,
                minutes=state["missing_snapshot_slots"],
                expected_universe=roster,
            )
            print(
                "POST_BACKFILL_SNAPSHOT_REPAIR="
                + json.dumps(repair_result, sort_keys=True),
                flush=True,
            )
        except Exception as exc:
            print(
                f"POST_BACKFILL_SNAPSHOT_REPAIR_ERROR={type(exc).__name__}: {exc}",
                flush=True,
            )
    print(
        "SAME_DAY_BACKFILL_JSON="
        + json.dumps(
            {
                "status": status,
                "trigger": started,
                "symbols": len(symbols),
                "symbols_mode": symbols_mode,
                "snapshot_repair": repair_result,
                **state,
            },
            sort_keys=True,
        ),
        flush=True,
    )
    if args.strict_session and classify_backfill_status(status) == "DONE":
        return verify_session(store, session_date, roster, repair=args.repair_snapshots)
    return 0 if classify_backfill_status(status) == "DONE" else 1


if __name__ == "__main__":
    raise SystemExit(main())
