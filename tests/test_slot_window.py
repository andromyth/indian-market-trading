"""Tests for the intraday desk's five-minute slot window helpers."""
from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

from slot_window import (
    is_slot_lagging,
    session_slot_window,
    trim_leading_empty_slots,
)

IST = ZoneInfo("Asia/Kolkata")


def _ist(hour: int, minute: int, second: int = 0) -> datetime:
    return datetime(2026, 11, 30, hour, minute, second, tzinfo=IST)


def test_slot_window_includes_recent_stored_slots_before_current():
    start, end, current, close = session_slot_window(_ist(11, 31), history_slots=12)

    # 11:31 floors to the 11:30 cycle; an hour of persisted slots precedes it.
    assert current.strftime("%H:%M") == "11:30"
    assert start.strftime("%H:%M") == "10:30"
    # Every remaining slot is listed through the close so future slots are
    # visible (as PENDING) instead of being silently dropped.
    assert end.strftime("%H:%M") == "15:30"
    assert close.strftime("%H:%M") == "15:30"
    assert current.tzinfo is not None


def test_slot_window_never_starts_before_session_open():
    start, end, current, close = session_slot_window(_ist(9, 20), history_slots=12)

    assert start.strftime("%H:%M") == "09:15"
    assert end.strftime("%H:%M") == "15:30"
    assert current.strftime("%H:%M") == "09:20"
    assert close.strftime("%H:%M") == "15:30"


def test_slot_window_before_open_starts_at_first_slot():
    start, end, current, _ = session_slot_window(_ist(9, 5), history_slots=12)

    assert start.strftime("%H:%M") == "09:15"
    assert end.strftime("%H:%M") == "15:30"
    assert current.strftime("%H:%M") == "09:15"


def test_slot_window_without_history_starts_at_current_slot():
    start, _, current, _ = session_slot_window(_ist(11, 31), history_slots=0)

    assert start == current
    assert start.strftime("%H:%M") == "11:30"


def test_slot_window_never_ends_after_the_session_close():
    _, end, current, close = session_slot_window(_ist(15, 25))

    assert current.strftime("%H:%M") == "15:25"
    assert end == close
    assert end.strftime("%H:%M") == "15:30"


def test_slot_window_rejects_values_that_are_not_datetimes():
    with pytest.raises(TypeError):
        session_slot_window("2026-11-30T11:31:00")


def test_is_slot_lagging_marks_the_last_two_elapsed_slots():
    current = _ist(12, 20)

    assert is_slot_lagging(_ist(12, 15), current)
    assert is_slot_lagging(_ist(12, 10), current)
    # Three slots behind is a genuine pipeline hole.
    assert not is_slot_lagging(_ist(12, 5), current)


def test_is_slot_lagging_never_marks_the_current_or_future_slot():
    current = _ist(12, 20)

    assert not is_slot_lagging(_ist(12, 20), current)
    assert not is_slot_lagging(_ist(12, 25), current)


def test_is_slot_lagging_honours_a_zero_grace_window():
    current = _ist(12, 20)

    assert not is_slot_lagging(_ist(12, 15), current, lag_slots=0)


def _slot(label: str, *, stored: bool = False, upcoming: bool = False) -> dict:
    return {
        "slot_label": label,
        "prediction": {"signal": "HOLD"} if stored else None,
        "is_upcoming": upcoming,
    }


def test_trim_leading_empty_slots_starts_at_the_oldest_stored_cycle():
    slots = [
        _slot("10:30"),
        _slot("10:35"),
        _slot("10:40", stored=True),
        _slot("10:45", stored=True),
        _slot("11:30", upcoming=True),
    ]

    trimmed = trim_leading_empty_slots(slots)

    assert [item["slot_label"] for item in trimmed] == ["10:40", "10:45", "11:30"]


def test_trim_leading_empty_slots_starts_at_current_when_nothing_is_stored():
    slots = [
        _slot("11:00"),
        _slot("11:05"),
        _slot("11:30", upcoming=True),
        _slot("11:35", upcoming=True),
    ]

    trimmed = trim_leading_empty_slots(slots)

    assert [item["slot_label"] for item in trimmed] == ["11:30", "11:35"]


def test_trim_leading_empty_slots_keeps_gaps_between_stored_cycles():
    slots = [
        _slot("11:00", stored=True),
        _slot("11:05"),
        _slot("11:10", stored=True),
    ]

    assert trim_leading_empty_slots(slots) == slots
    assert trim_leading_empty_slots([]) == []
