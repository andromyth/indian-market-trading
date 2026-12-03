"""Cloud Run Job entrypoint for the daily missing Delivery PIT snapshot backfill.

This job runs BEFORE compilation and model retraining each trading day.
It detects any NSE sessions within the lookback window that are missing
Delivery PIT snapshots (but have both EOD and delivery source files on Drive)
and rebuilds them by calling delivery_production_refresh.py for each gap.

Design constraints
------------------
* The job must complete (or cleanly stop at the time window boundary) before
  the compilation workflow fires at ~15:29 IST (09:59 UTC).
* It is non-blocking: a partial backfill records a BACKFILL_BATCH_COMPLETED
  status so the compilation + retraining steps still run on the most recent
  completed data.
* Idempotent: re-running the job for the same day has no side-effects;
  sessions already present in Drive are skipped by plan_snapshot_backfill.
* Never issues provider calls or touches model weights.

Scheduling (via Cloud Scheduler → Cloud Run Job)
-------------------------------------------------
The Cloud Scheduler job fires at 06:00 IST (00:30 UTC) on weekdays so the
backfill can complete comfortably before the 15:29 IST compile window.
If all gaps are closed in one run the job exits with code 0 immediately.
If the STOP_BEFORE_IST wall-clock guard fires (default 08:30 IST), the job
exits 0 and the next scheduled run continues from the remaining gap list.
"""

from __future__ import annotations

import json
import os
import sys
import time
import traceback
from datetime import date, datetime, timezone
from zoneinfo import ZoneInfo

from backfill_missing_delivery_pit_snapshots import (
    load_drive_inventory,
    plan_snapshot_backfill,
    _run_refresh,
    _write_report,
    expected_nse_sessions,
)
from market_session_guard import is_nse_trading_day
from persistent_store import GoogleDriveStore

IST = ZoneInfo("Asia/Kolkata")
JOB_NAME = "daily-snapshot-backfill"

# Stop issuing new refresh subprocesses after this IST wall-clock time so the
# Cloud Run Job execution is guaranteed to finish before the compilation runs.
STOP_BEFORE_IST_HOUR = int(os.getenv("BACKFILL_STOP_HOUR", "8"))
STOP_BEFORE_IST_MIN = int(os.getenv("BACKFILL_STOP_MIN", "30"))

# How many calendar days to look back for missing PIT snapshots per run.
DEFAULT_LOOKBACK_DAYS = int(os.getenv("BACKFILL_LOOKBACK_DAYS", "30"))

# Max PIT sessions rebuilt per Cloud Run execution (guards against very long runs).
DEFAULT_MAX_BACKFILLS = int(os.getenv("BACKFILL_MAX_PER_RUN", "10"))

# Exit codes
EXIT_OK = 0
EXIT_OUTSIDE_WINDOW = 3  # job fired outside the allowed IST window
EXIT_ERROR = 1


class BackfillStop(Exception):
    """Raised to cleanly halt when the wall-clock stop boundary is reached."""


def _truthy(value: str | None) -> bool:
    return str(value or "").strip().lower() in {"1", "true", "yes", "on"}


def _past_stop_window(now: datetime, *, started_at: datetime | None = None) -> bool:
    """Return True if we have passed the IST stop boundary.

    On NSE non-trading days no live market needs protecting, so the job may
    run all day to drain remaining gaps. Morning stop hours (< 12:00 IST) only
    guard against spilling into the 09:15 market open, and evening stop hours
    only stop runs that started before that cutoff.
    """
    if not is_nse_trading_day(now.date()):
        return False
    current_minutes = now.hour * 60 + now.minute
    stop_minutes = STOP_BEFORE_IST_HOUR * 60 + STOP_BEFORE_IST_MIN
    if STOP_BEFORE_IST_HOUR < 12:
        return stop_minutes <= current_minutes < 16 * 60
    if started_at is not None and (started_at.hour * 60 + started_at.minute) >= stop_minutes:
        return False
    return current_minutes >= stop_minutes


def _inside_start_window(now: datetime, *, smoke: bool) -> bool:
    """True if the job is allowed to start given the current IST time.

    Full runs are allowed from 16:00 IST (previous session close) until
    STOP_BEFORE_IST_HOUR:STOP_BEFORE_IST_MIN on the next trading day.
    Smoke runs are always allowed so CI can validate job auth/Drive paths.
    """
    if smoke:
        return True
    if not is_nse_trading_day(now.date()):
        return True
    minutes = now.hour * 60 + now.minute
    # Allow from 16:00 IST onwards (post-close of previous day)
    if minutes >= 16 * 60:
        return True
    # Or before the stop window on the same calendar day
    stop_minutes = STOP_BEFORE_IST_HOUR * 60 + STOP_BEFORE_IST_MIN
    return minutes < stop_minutes


def _resolve_target_date(now: datetime) -> date:
    """Determine the most recent completed NSE session date.

    If we're running early morning (before 16:00 IST) the most recent completed
    session is yesterday; otherwise it's today (post-close).
    """
    today = now.date()
    minutes = now.hour * 60 + now.minute
    # Before 16:00 IST, yesterday was the last completed session
    if minutes < 16 * 60:
        from datetime import timedelta
        candidate = today - timedelta(days=1)
    else:
        candidate = today
    # Walk back to the nearest NSE trading day
    from datetime import timedelta
    for _ in range(10):
        sessions = expected_nse_sessions(candidate, candidate)
        if sessions:
            return candidate
        candidate -= timedelta(days=1)
    raise RuntimeError("Could not resolve the most recent NSE trading session")


def _smoke_args() -> dict:
    return {
        "lookback_calendar_days": 7,
        "max_backfills_per_run": 2,
    }


def main() -> int:
    smoke = _truthy(os.getenv("BACKFILL_SMOKE"))
    now = datetime.now(IST)

    print(
        "SNAPSHOT_BACKFILL_JOB_START="
        + repr(
            {
                "job": os.getenv("CLOUD_RUN_JOB", ""),
                "execution": os.getenv("CLOUD_RUN_EXECUTION", ""),
                "smoke": smoke,
                "ist": now.isoformat(),
                "stop_before_ist": f"{STOP_BEFORE_IST_HOUR:02d}:{STOP_BEFORE_IST_MIN:02d}",
            }
        ),
        flush=True,
    )

    if not _inside_start_window(now, smoke=smoke):
        print("SNAPSHOT_BACKFILL_OUTSIDE_WINDOW — skipping (live market hours)", flush=True)
        return EXIT_OUTSIDE_WINDOW

    target_date = _resolve_target_date(now)
    print(f"SNAPSHOT_BACKFILL_TARGET_DATE={target_date.isoformat()}", flush=True)

    cfg = _smoke_args() if smoke else {
        "lookback_calendar_days": DEFAULT_LOOKBACK_DAYS,
        "max_backfills_per_run": DEFAULT_MAX_BACKFILLS,
    }

    try:
        store = GoogleDriveStore()
        inventory = load_drive_inventory(store)
    except Exception:
        traceback.print_exc()
        print("SNAPSHOT_BACKFILL_DRIVE_READ_ERROR", flush=True)
        return EXIT_ERROR

    plan = plan_snapshot_backfill(
        target_date=target_date,
        lookback_calendar_days=cfg["lookback_calendar_days"],
        eod_dates=inventory["eod"],
        delivery_dates=inventory["delivery"],
        pit_dates=inventory["pit"],
        max_backfills_per_run=cfg["max_backfills_per_run"],
        include_target=False,
    )

    report: dict = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "generated_at_ist": now.isoformat(),
        "job": JOB_NAME,
        "smoke": smoke,
        "target_date": target_date.isoformat(),
        "lookback_calendar_days": cfg["lookback_calendar_days"],
        "max_backfills_per_run": cfg["max_backfills_per_run"],
        "model_weights_changed": False,
        "model_promotion_performed": False,
        "orders_placed": False,
        "inventory_counts": {
            "eod_dates": len(inventory["eod"]),
            "delivery_dates": len(inventory["delivery"]),
            "pit_dates": len(inventory["pit"]),
        },
        "plan": plan,
        "backfill_results": [],
        "warnings": [],
        "status": "BACKFILL_STARTED",
    }

    dates_to_backfill = plan["backfill_dates_this_run"]
    if not dates_to_backfill:
        report["status"] = "NO_GAPS_FOUND"
        print("SNAPSHOT_BACKFILL_NO_GAPS — all PIT snapshots present in window", flush=True)
    else:
        print(
            f"SNAPSHOT_BACKFILL_PLAN backfill_count={len(dates_to_backfill)} "
            f"deferred={len(plan['deferred_backfill_dates'])} dates={dates_to_backfill}",
            flush=True,
        )

        for text_day in dates_to_backfill:
            # Time-window guard: stop cleanly if we're approaching compile time.
            check_now = datetime.now(IST)
            if _past_stop_window(check_now, started_at=now):
                msg = (
                    f"IST wall-clock passed stop boundary "
                    f"{STOP_BEFORE_IST_HOUR:02d}:{STOP_BEFORE_IST_MIN:02d} "
                    f"after {len(report['backfill_results'])} sessions — stopping resumably"
                )
                print(f"SNAPSHOT_BACKFILL_STOP_RESUMABLE {msg}", flush=True)
                report["warnings"].append(msg)
                report["status"] = "BACKFILL_STOPPED_RESUMABLE"
                break

            result = _run_refresh(date.fromisoformat(text_day))
            report["backfill_results"].append(result)
            if result["status"] != "PASS":
                report["warnings"].append(
                    f"PIT snapshot backfill failed for {text_day} "
                    f"with return code {result['return_code']}."
                )

        # Re-query Drive so the final inventory counts are authoritative.
        try:
            inventory_after = load_drive_inventory(store)
            report["inventory_counts_after"] = {
                "eod_dates": len(inventory_after["eod"]),
                "delivery_dates": len(inventory_after["delivery"]),
                "pit_dates": len(inventory_after["pit"]),
            }
            final_plan = plan_snapshot_backfill(
                target_date=target_date,
                lookback_calendar_days=cfg["lookback_calendar_days"],
                eod_dates=inventory_after["eod"],
                delivery_dates=inventory_after["delivery"],
                pit_dates=inventory_after["pit"],
                max_backfills_per_run=cfg["max_backfills_per_run"],
                include_target=False,
            )
            report["plan_after_backfill"] = final_plan

            if report["status"] == "BACKFILL_STARTED":
                if final_plan["missing_pit_dates_with_sources_ready"]:
                    report["status"] = "BACKFILL_BATCH_COMPLETED_GAPS_REMAIN"
                else:
                    report["status"] = "BACKFILL_COMPLETED"
        except Exception:
            traceback.print_exc()
            report["warnings"].append("Post-backfill Drive re-read failed; gap status may be stale.")

    try:
        _write_report(store, report)
    except Exception:
        traceback.print_exc()
        print("SNAPSHOT_BACKFILL_REPORT_WRITE_ERROR — continuing", flush=True)

    print(
        f"SNAPSHOT_BACKFILL_JOB_DONE status={report['status']} "
        f"sessions_rebuilt={len(report['backfill_results'])} "
        f"warnings={len(report['warnings'])}",
        flush=True,
    )
    print(json.dumps(report, indent=2, default=str))

    # Always exit 0: backfill gaps are non-fatal for the downstream compile step.
    # The compilation and retraining workflows must still run against the most
    # recent complete data even if older gaps remain.
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
