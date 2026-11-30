from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

from intraday_prediction_cycle import (
    select_prediction_complete_cycles,
    session_slot_window,
    slots_between,
    trim_leading_empty_slots,
)


def _candidate(key: str, *, prediction: bool = True, status: str = "STORED",
               snapshot: bool = True) -> dict:
    return {
        "minute_key": key,
        "snapshot_stored": snapshot,
        "prediction_file_stored": prediction,
        "prediction_manifest_status": status,
    }


def test_selects_newest_complete_cycle_after_skipping_incomplete_ones():
    candidates = [
        _candidate("20261126_1235", prediction=False),
        _candidate("20261126_1230", status="PERSISTENCE_ERROR"),
        _candidate("20261126_1225"),
        _candidate("20261126_1220"),
    ]

    complete, skipped = select_prediction_complete_cycles(candidates, max_lookback_slots=6)

    assert [c["minute_key"] for c in complete] == [
        "20261126_1225", "20261126_1220",
    ]
    assert skipped == ["20261126_1235", "20261126_1230"]


def test_status_is_case_and_whitespace_insensitive():
    complete, skipped = select_prediction_complete_cycles(
        [_candidate("20261126_1200", status=" stored ")],
        max_lookback_slots=6,
    )
    assert [c["minute_key"] for c in complete] == ["20261126_1200"]
    assert skipped == []


def test_returns_no_cycles_when_all_predictions_are_missing():
    candidates = [
        _candidate("20261126_1235", prediction=False),
        _candidate("20261126_1230", prediction=False),
    ]

    complete, skipped = select_prediction_complete_cycles(candidates, max_lookback_slots=6)

    assert complete == []
    assert skipped == ["20261126_1235", "20261126_1230"]


def test_lookback_cap_bounds_the_search():
    candidates = [
        _candidate(f"20261126_{900 + offset:04d}", prediction=False)
        for offset in range(10)
    ]

    complete, skipped = select_prediction_complete_cycles(candidates, max_lookback_slots=3)

    assert complete == []
    assert len(skipped) == 3
    assert skipped == ["20261126_0900", "20261126_0901", "20261126_0902"]


def test_snapshots_without_stored_quote_do_not_consume_lookback():
    candidates = [
        _candidate("20261126_1235", snapshot=False),
        _candidate("20261126_1230"),
    ]

    complete, skipped = select_prediction_complete_cycles(candidates, max_lookback_slots=1)

    assert [c["minute_key"] for c in complete] == ["20261126_1230"]
    assert skipped == []


@pytest.mark.parametrize(
    "newest, chosen, expected",
    [
        ("20261126_1235", "20261126_1225", 2),
        ("20261126_1235", "20261126_1235", 0),
        ("20261126_0000", "20261126_2355", 0),
        ("not-a-minute", "20261126_1230", 0),
        (None, "20261126_1230", 0),
    ],
)
def test_slots_between(newest, chosen, expected):
    assert slots_between(newest, chosen) == expected


IST = ZoneInfo("Asia/Kolkata")


def _ist(hour: int, minute: int, second: int = 0) -> datetime:
    return datetime(2026, 11, 30, hour, minute, second, tzinfo=IST)


def test_slot_window_includes_recent_stored_slots_before_current():
    start, end, current, close = session_slot_window(_ist(11, 31), history_slots=12)

    # 11:31 floors to the 11:30 cycle; an hour of persisted slots precedes it.
    assert current.strftime("%H:%M") == "11:30"
    assert start.strftime("%H:%M") == "10:30"
    # Only the next few placeholders follow: every forecast targets 15:30.
    assert end.strftime("%H:%M") == "12:00"
    assert close.strftime("%H:%M") == "15:30"
    assert current.tzinfo is not None


def test_slot_window_never_starts_before_session_open():
    start, end, current, close = session_slot_window(_ist(9, 20), history_slots=12)

    assert start.strftime("%H:%M") == "09:15"
    assert end.strftime("%H:%M") == "09:50"
    assert current.strftime("%H:%M") == "09:20"
    assert close.strftime("%H:%M") == "15:30"


def test_slot_window_before_open_starts_at_first_slot():
    start, end, current, _ = session_slot_window(_ist(9, 5), history_slots=12)

    assert start.strftime("%H:%M") == "09:15"
    assert end.strftime("%H:%M") == "09:45"
    assert current.strftime("%H:%M") == "09:15"


def test_slot_window_without_history_starts_at_current_slot():
    start, _, current, _ = session_slot_window(_ist(11, 31), history_slots=0)

    assert start == current
    assert start.strftime("%H:%M") == "11:30"


def test_slot_window_never_ends_after_the_session_close():
    _, end, current, close = session_slot_window(_ist(15, 25), upcoming_slots=6)

    assert current.strftime("%H:%M") == "15:25"
    assert end == close
    assert end.strftime("%H:%M") == "15:30"


def test_slot_window_rejects_naive_values_that_are_not_datetimes():
    with pytest.raises(TypeError):
        session_slot_window("2026-11-30T11:31:00")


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

