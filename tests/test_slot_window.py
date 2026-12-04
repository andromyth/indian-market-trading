"""Tests for the intraday desk's five-minute slot window helpers."""
from __future__ import annotations

from datetime import date, datetime
from zoneinfo import ZoneInfo

import pytest

from slot_window import (
    is_slot_lagging,
    resolve_intraday_display_session,
    session_slot_window,
    trim_leading_empty_slots,
)

IST = ZoneInfo("Asia/Kolkata")


def _ist(hour: int, minute: int, second: int = 0) -> datetime:
    return datetime(2026, 11, 30, hour, minute, second, tzinfo=IST)


def _at(day: str, hour: int, minute: int) -> datetime:
    return datetime.fromisoformat(f"{day}T{hour:02d}:{minute:02d}:00").replace(
        tzinfo=IST
    )


def test_slot_window_starts_at_session_open():
    start, end, current, close = session_slot_window(_ist(11, 31))

    # The desk shows every slot from market open through the session close.
    assert current.strftime("%H:%M") == "11:30"
    assert start.strftime("%H:%M") == "09:15"
    assert end.strftime("%H:%M") == "15:30"
    assert close.strftime("%H:%M") == "15:30"
    assert current.tzinfo is not None


def test_slot_window_never_starts_before_session_open():
    start, end, current, close = session_slot_window(_ist(9, 20))

    assert start.strftime("%H:%M") == "09:15"
    assert end.strftime("%H:%M") == "15:30"
    assert current.strftime("%H:%M") == "09:20"
    assert close.strftime("%H:%M") == "15:30"


def test_slot_window_before_open_starts_at_first_slot():
    start, end, current, _ = session_slot_window(_ist(9, 5))

    assert start.strftime("%H:%M") == "09:15"
    assert end.strftime("%H:%M") == "15:30"
    assert current.strftime("%H:%M") == "09:15"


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


def test_display_session_during_market_hours_is_live():
    display = resolve_intraday_display_session(_at("2026-11-26", 10, 0))

    assert display.session_date == date(2026, 11, 26)
    assert display.retained_after_close is False
    assert display.is_reset is False
    assert display.next_open == _at("2026-11-27", 9, 15)
    assert display.retention_until is None


def test_display_session_after_close_retains_current_session():
    display = resolve_intraday_display_session(_at("2026-11-26", 16, 5))

    assert display.session_date == date(2026, 11, 26)
    assert display.retained_after_close is True
    assert display.next_open == _at("2026-11-27", 9, 15)
    assert display.retention_until == _at("2026-11-27", 7, 15)


def test_display_session_at_close_retains_current_session():
    display = resolve_intraday_display_session(_at("2026-11-26", 15, 30))

    assert display.session_date == date(2026, 11, 26)
    assert display.retained_after_close is True


def test_display_session_before_cutoff_retains_previous_session():
    display = resolve_intraday_display_session(_at("2026-11-27", 6, 0))

    assert display.session_date == date(2026, 11, 26)
    assert display.retained_after_close is True
    assert display.retention_until == _at("2026-11-27", 7, 15)


def test_display_session_one_minute_before_cutoff_retains_previous_session():
    display = resolve_intraday_display_session(_at("2026-11-27", 7, 14))

    assert display.session_date == date(2026, 11, 26)
    assert display.retained_after_close is True


def test_display_session_resets_at_two_hours_before_open():
    display = resolve_intraday_display_session(_at("2026-11-27", 7, 15))

    assert display.is_reset is True
    assert display.session_date is None
    assert display.retained_after_close is False
    assert display.retention_until == _at("2026-11-27", 7, 15)


def test_display_session_weekend_retains_friday_until_monday_cutoff():
    display = resolve_intraday_display_session(_at("2026-11-28", 11, 0))

    assert display.session_date == date(2026, 11, 27)
    assert display.retained_after_close is True
    assert display.next_open == _at("2026-11-30", 9, 15)
    assert display.retention_until == _at("2026-11-30", 7, 15)


def test_display_session_holiday_retains_previous_trading_day():
    display = resolve_intraday_display_session(_at("2026-11-24", 11, 0))

    assert display.session_date == date(2026, 11, 23)
    assert display.retained_after_close is True
    assert display.retention_until == _at("2026-11-25", 7, 15)


def test_slot_window_uses_explicit_session_day_and_clamps_after_close():
    start, end, current, close = session_slot_window(
        _at("2026-11-27", 6, 0), session_day=date(2026, 11, 26)
    )

    assert start == _at("2026-11-26", 9, 15)
    assert end == _at("2026-11-26", 15, 30)
    assert current == _at("2026-11-26", 15, 30)
    assert close == _at("2026-11-26", 15, 30)
