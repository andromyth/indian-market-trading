"""The intraday 5-minute slot table must stay visible after market close.

The desk previously returned early at 15:30 with ``SESSION_CLOSED`` and no
slots, so the completed session's slot record disappeared from the UI. It now
keeps showing the most recently completed session's 09:15-15:30 table until a
new session actually starts (including overnight and weekends).
"""
from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from slot_table import build_slot_table_rows
from slot_window import is_slot_lagging, session_slot_window

REPO_ROOT = Path(__file__).resolve().parent.parent
IST = ZoneInfo("Asia/Kolkata")


def test_app_builds_the_slot_table_until_the_next_session():
    source = (REPO_ROOT / "app.py").read_text(encoding="utf-8")

    # The old hard stop returned SESSION_CLOSED with an empty slot list.
    assert '"status": "SESSION_CLOSED",' not in source
    # The display session is resolved to the last completed session outside
    # live hours, and the same date drives both slot labels and Drive folders.
    assert "def _intraday_display_session(" in source
    assert "display_session = _intraday_display_session(now_ist)" in source
    assert '"session_date": display_session.isoformat()' in source
    assert "f\"{display_session:%Y}\", f\"{display_session:%m}\", f\"{display_session:%d}\"" in source
    assert '"session_complete": session_complete' in source


def _post_close_table(session_date):
    """Build the rows the desk renders for a completed session."""
    close_time = datetime.combine(
        session_date, datetime.min.time().replace(hour=15, minute=30), tzinfo=IST
    )
    start, end, current, close = session_slot_window(close_time)
    assert start.date() == session_date == end.date()

    slots = []
    cursor = start
    while cursor <= end:
        slots.append({
            "slot_label": cursor.strftime("%H:%M IST"),
            "horizon_minutes": int((close - cursor).total_seconds() // 60),
            "is_upcoming": cursor >= current,
            "is_lagging": is_slot_lagging(cursor, current),
            "prediction": None,
            "actual_price": None,
            "prediction_file_stored": False,
        })
        cursor += timedelta(minutes=5)
    return build_slot_table_rows(slots)


def test_post_close_table_covers_full_session_after_close():
    table = _post_close_table(datetime(2026, 11, 30).date())  # Monday

    assert len(table) == 76
    assert table.iloc[0]["Slot (IST)"] == "09:15 IST"
    assert table.iloc[-1]["Slot (IST)"] == "15:30 IST"
    assert table["Slot (IST)"].nunique() == 76
    # The final slot is PENDING at the close; earlier empty slots are explicit
    # MISSING gaps so a real pipeline hole stays visible.
    assert table.iloc[-1]["Status"] == "PENDING"
    assert "MISSING" in set(table["Status"])


def test_post_close_table_covers_last_session_overnight_and_weekend():
    # 2026-11-30 is a Monday, so the previous completed session is Friday.
    friday = datetime(2026, 11, 27).date()
    for label in ("overnight", "weekend"):
        table = _post_close_table(friday)
        assert len(table) == 76, label
        assert table.iloc[0]["Slot (IST)"] == "09:15 IST", label
        assert table.iloc[-1]["Slot (IST)"] == "15:30 IST", label
