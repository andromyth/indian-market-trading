"""Tests for the intraday desk's 5-minute slot table rows."""
from __future__ import annotations

import pytest

from slot_table import SLOT_TABLE_COLUMNS, build_slot_table_rows


def test_slot_table_keeps_stored_rows_and_explains_empty_slots():
    slots = [
        {
            "slot_label": "11:20 IST",
            "horizon_minutes": 250,
            "prediction": {
                "prediction_status": "PREDICTED",
                "signal": "BUY",
                "probability_up": 0.61,
                "expected_return": 0.012,
                "actual_market_value": 100.0,
            },
        },
        {"slot_label": "11:25 IST", "horizon_minutes": 245, "is_upcoming": False},
        {"slot_label": "11:30 IST", "horizon_minutes": 240, "is_upcoming": True},
        {
            "slot_label": "11:35 IST",
            "horizon_minutes": 235,
            "prediction_file_stored": True,
            "is_upcoming": True,
        },
    ]

    table = build_slot_table_rows(slots)

    assert list(table.columns) == list(SLOT_TABLE_COLUMNS)
    assert list(table["Slot (IST)"]) == ["11:20 IST", "11:25 IST", "11:30 IST", "11:35 IST"]
    assert table.loc[0, "Status"] == "PREDICTED"
    assert table.loc[0, "Signal"] == "BUY"
    assert table.loc[0, "P(up)"] == 61.0
    assert table.loc[0, "Exp. return (%)"] == 1.2
    assert table.loc[0, "Target close"] == 101.2
    assert table.loc[0, "Horizon (min)"] == 250.0

    # Elapsed slot without a stored prediction is a pipeline gap, an upcoming
    # slot is merely pending, and a stored file with no symbol row is explicit.
    assert table.loc[1, "Status"] == "MISSING"
    assert table.loc[2, "Status"] == "PENDING"
    assert table.loc[3, "Status"] == "NO_ROW"

    # Empty slots must render blank, never the literal string "None". The
    # horizon is a property of the slot, so it stays populated.
    for column in ("P(up)", "Exp. return (%)", "Target close"):
        assert table[column].dtype == float
        assert table.loc[[1, 2, 3], column].isna().all()
    assert table["Horizon (min)"].tolist() == [250.0, 245.0, 240.0, 235.0]


def test_slot_table_uses_slot_horizon_when_prediction_lacks_one():
    table = build_slot_table_rows(
        [{"slot_label": "11:20 IST", "horizon_minutes": 250, "prediction": {"signal": "HOLD"}}]
    )

    assert table.loc[0, "Horizon (min)"] == 250.0
    assert table.loc[0, "Status"] == "STORED"


@pytest.mark.parametrize("slots", [None, []])
def test_slot_table_returns_typed_empty_frame(slots):
    table = build_slot_table_rows(slots)

    assert table.empty
    assert list(table.columns) == list(SLOT_TABLE_COLUMNS)
