"""Tests for the intraday desk's 5-minute slot table rows."""
from __future__ import annotations

import pytest

from slot_table import SLOT_TABLE_COLUMNS, build_slot_table_rows


def _stored(label: str, **prediction) -> dict:
    row = {
        "prediction_status": "PREDICTED",
        "signal": "BUY",
        "probability_up": 0.61,
        "expected_return": 0.012,
        "actual_market_value": 100.0,
        **prediction,
    }
    return {"slot_label": label, "horizon_minutes": 250, "prediction": row}


def test_slot_table_keeps_stored_rows_and_explains_empty_slots():
    slots = [
        {"slot_label": "11:20 IST", "horizon_minutes": 250, "actual_price": 100.0,
         "prediction": {"prediction_status": "PREDICTED", "signal": "BUY",
                        "probability_up": 0.61, "expected_return": 0.012,
                        "actual_market_value": 100.0}},
        {"slot_label": "11:25 IST", "horizon_minutes": 245, "is_upcoming": False,
         "actual_price": 100.50},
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
    assert table.loc[0, "Exp. return (%)"] == "+1.20%"
    assert table.loc[0, "Target close"] == "₹101.20"
    assert table.loc[0, "Actual (₹)"] == "₹100.00"
    assert table.loc[0, "Horizon (min)"] == 250.0

    # Elapsed slot without a stored prediction is a pipeline gap, an upcoming
    # slot is merely pending, and a stored file with no symbol row is explicit.
    assert table.loc[1, "Status"] == "MISSING"
    assert table.loc[2, "Status"] == "PENDING"
    assert table.loc[3, "Status"] == "NO_ROW"

    # Slots without predictions may still have live actual prices where the
    # quote snapshot exists. Slots with neither stay blank.
    assert table.loc[1, "Actual (₹)"] == "₹100.50"
    assert table.loc[2, "Actual (₹)"] == "—"
    assert table.loc[3, "Actual (₹)"] == "—"

    # Exp. return and Target close are pre-formatted strings so no grid can
    # print the literal "None" for a missing value.
    for column in ("Exp. return (%)", "Target close"):
        assert table.loc[[1, 2, 3], column].tolist() == ["—", "—", "—"]

    # P(up) stays numeric so it renders as a progress bar; NaN is blank there.
    assert table["P(up)"].dtype == float
    assert table.loc[[1, 2, 3], "P(up)"].isna().all()

    # Horizon is a property of the slot, so it stays populated.
    assert table["Horizon (min)"].notna().all()


def test_slot_table_marks_recently_elapsed_slots_pending_not_missing():
    slots = [
        {"slot_label": "12:05 IST", "horizon_minutes": 205},
        {"slot_label": "12:10 IST", "horizon_minutes": 200, "is_lagging": True},
        {"slot_label": "12:15 IST", "horizon_minutes": 195, "is_lagging": True},
        {"slot_label": "12:35 IST", "horizon_minutes": 175, "is_upcoming": True},
    ]

    table = build_slot_table_rows(slots)

    # Inference trails capture: the newest elapsed slots are pending.
    assert table["Status"].tolist() == ["MISSING", "PENDING", "PENDING", "PENDING"]


def test_slot_table_never_emits_the_none_literal():
    table = build_slot_table_rows(
        [
            {"slot_label": "12:05 IST", "horizon_minutes": 205},
            {"slot_label": "12:10 IST", "horizon_minutes": 200, "is_upcoming": True},
            _stored("12:15 IST", probability_up=None, expected_return=None,
                    actual_market_value=None),
        ]
    )

    assert table.astype(str).apply(lambda col: col.eq("None")).to_numpy().sum() == 0
    assert table.loc[2, "Exp. return (%)"] == "—"
    assert table.loc[2, "Target close"] == "—"
    assert table.loc[2, "Actual (₹)"] == "—"
    assert table.loc[2, "Signal"] == "BUY"


def test_slot_table_carries_the_latest_forecast_with_an_explicit_label():
    latest = {"prediction_status": "PREDICTED", "signal": "HOLD",
              "probability_up": 0.476, "expected_return": 0.0003,
              "actual_market_value": 308.80, "actual_price": 308.80,
              "horizon_minutes": 176}
    slots = [
        {"slot_label": "12:30 IST", "horizon_minutes": 180, "prediction": dict(latest),
         "actual_price": 308.80},
        {"slot_label": "12:35 IST", "horizon_minutes": 175, "is_upcoming": True,
         "carried_prediction": dict(latest), "carried_from_label": "12:30 IST",
         "actual_price": 309.20},
        {"slot_label": "12:40 IST", "horizon_minutes": 170, "is_upcoming": True,
         "carried_prediction": dict(latest), "carried_from_label": "12:30 IST",
         "actual_price": 309.50},
    ]

    table = build_slot_table_rows(slots)

    # The stored row shows its own prediction ...
    assert table.loc[0, "P(up)"] == pytest.approx(47.6)
    assert table.loc[0, "Exp. return (%)"] == "+0.03%"
    assert table.loc[0, "Target close"] == "₹308.89"
    assert table.loc[0, "Status"] == "PREDICTED"
    assert table.loc[0, "Actual (₹)"] == "₹308.80"

    # Carried rows preserve the carried 15:30 target close instead of
    # compounding it per slot, and update Exp. return (%) from each slot's
    # live actual price instead of repeating a stale source return.
    assert table.loc[1, "P(up)"] == pytest.approx(47.6)
    assert table.loc[1, "Exp. return (%)"] == "-0.10%"
    assert table.loc[1, "Target close"] == "₹308.89"
    assert table.loc[1, "Status"] == "LATEST · 12:30 IST"
    assert table.loc[1, "Horizon (min)"] == 175.0
    assert table.loc[1, "Actual (₹)"] == "₹309.20"

    assert table.loc[2, "P(up)"] == pytest.approx(47.6)
    assert table.loc[2, "Exp. return (%)"] == "-0.20%"
    assert table.loc[2, "Target close"] == "₹308.89"
    assert table.loc[2, "Status"] == "LATEST · 12:30 IST"
    assert table.loc[2, "Horizon (min)"] == 170.0
    assert table.loc[2, "Actual (₹)"] == "₹309.50"


def test_slot_table_scales_future_expected_return_without_compounding_target_close():
    latest = {
        "prediction_status": "PREDICTED",
        "signal": "HOLD",
        "probability_up": 0.48435,
        "expected_return": 0.000645,
        "actual_market_value": 309.95,
        "reference_price": 309.95,
        "predicted_price": 310.15,
        "horizon_minutes": 184,
    }
    slots = [
        {"slot_label": "12:25 IST", "horizon_minutes": 185, "prediction": dict(latest), "actual_price": 309.95},
        {"slot_label": "12:30 IST", "horizon_minutes": 180, "carried_prediction": dict(latest), "carried_from_label": "12:25 IST", "actual_price": 309.15},
        {"slot_label": "12:35 IST", "horizon_minutes": 175, "carried_prediction": dict(latest), "carried_from_label": "12:25 IST", "actual_price": 309.30},
        {"slot_label": "12:40 IST", "horizon_minutes": 170, "is_upcoming": True, "carried_prediction": dict(latest), "carried_from_label": "12:25 IST"},
        {"slot_label": "14:00 IST", "horizon_minutes": 90, "is_upcoming": True, "carried_prediction": dict(latest), "carried_from_label": "12:25 IST"},
        {"slot_label": "15:25 IST", "horizon_minutes": 5, "is_upcoming": True, "carried_prediction": dict(latest), "carried_from_label": "12:25 IST"},
        {"slot_label": "15:30 IST", "horizon_minutes": 0, "is_upcoming": True, "carried_prediction": dict(latest), "carried_from_label": "12:25 IST"},
    ]

    table = build_slot_table_rows(slots)

    assert table["Target close"].tolist() == ["₹310.15"] * 7
    assert table.loc[0, "Exp. return (%)"] == "+0.06%"
    assert table.loc[1, "Exp. return (%)"] == "+0.32%"
    assert table.loc[2, "Exp. return (%)"] == "+0.27%"
    assert table.loc[3, "Exp. return (%)"] == "+0.27%"
    assert table.loc[4, "Exp. return (%)"] == "+0.14%"
    assert table.loc[5, "Exp. return (%)"] == "+0.01%"
    assert table.loc[6, "Exp. return (%)"] == "+0.00%"
    assert table.loc[6, "Status"] == "LATEST · 12:25 IST"


def test_slot_table_renders_direct_model_forecasts_without_carry_override():
    table = build_slot_table_rows([
        {
            "slot_label": "13:55 IST",
            "horizon_minutes": 95,
            "actual_price": 308.45,
            "prediction": {
                "prediction_status": "PREDICTED",
                "signal": "HOLD",
                "probability_up": 0.4681,
                "expected_return": -0.00003,
                "predicted_price": 308.44,
            },
        },
        {
            "slot_label": "14:00 IST",
            "horizon_minutes": 90,
            "actual_price": 308.65,
            "forecast_from_label": "14:00 IST",
            "forecast_prediction": {
                "prediction_status": "MODEL_FORECAST",
                "signal": "BUY",
                "probability_up": 0.625,
                "expected_return": 0.0032,
                "predicted_price": 309.64,
            },
        },
    ])

    assert table.loc[1, "Status"] == "FORECAST · 14:00 IST"
    assert table.loc[1, "Signal"] == "BUY"
    assert table.loc[1, "P(up)"] == pytest.approx(62.5)
    assert table.loc[1, "Exp. return (%)"] == "+0.32%"
    assert table.loc[1, "Target close"] == "₹309.64"


def test_slot_table_uses_chained_previous_predicted_close_as_base():
    table = build_slot_table_rows([
        {
            "slot_label": "13:10 IST",
            "horizon_minutes": 140,
            "prediction": {
                "prediction_status": "PREDICTED",
                "signal": "BUY",
                "probability_up": 0.63,
                "expected_return": 0.012,
                "actual_market_value": None,
                "reference_price": 102.50,
                "reference_price_source": "PREVIOUS_PREDICTED_CLOSE",
                "predicted_price": 103.73,
            },
        },
        {
            "slot_label": "13:15 IST",
            "horizon_minutes": 135,
            "prediction": {
                "prediction_status": "PREDICTED",
                "signal": "BUY",
                "probability_up": 0.64,
                "expected_return": 0.01,
                "actual_market_value": None,
                "reference_price": 103.73,
                "reference_price_source": "PREVIOUS_PREDICTED_CLOSE",
            },
        },
    ])

    # The chained row uses the previous predicted close, not a made-up actual.
    assert table.loc[0, "Target close"] == "₹103.73"
    assert table.loc[0, "Status"] == "PREDICTED · CHAINED"
    assert table.loc[0, "Actual (₹)"] == "—"
    # Without a persisted target, the table reconstructs it from the base.
    assert table.loc[1, "Target close"] == "₹104.77"
    assert table.loc[1, "Status"] == "PREDICTED · CHAINED"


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


def test_slot_table_preserves_t_minus_5_target_price_when_t_arrives():
    slots = [
        {
            "slot_label": "15:20 IST",
            "horizon_minutes": 10,
            "actual_price": 1080.30,
            "prediction": {
                "prediction_status": "PREDICTED",
                "signal": "HOLD",
                "probability_up": 0.51,
                "expected_return": 0.0004,
                "reference_price": 1080.30,
                "predicted_price": 1080.73,
            },
            "prior_slot_forecast": {
                "predicted_price": 1079.90,
                "issued_at": "2026-12-21T15:15:00+05:30",
            },
        },
        {
            "slot_label": "15:25 IST",
            "horizon_minutes": 5,
            "actual_price": 1081.20,
            "forecast_from_label": "REPLAYED",
            "forecast_prediction": {
                "prediction_status": "MODEL_FORECAST",
                "status_label": "REPLAYED",
                "signal": "HOLD",
                "probability_up": 0.52,
                "expected_return": 0.001,
                "reference_price": 1081.20,
                "predicted_price": 1082.28,
                "return_basis": "slot_price",
            },
            "prior_slot_forecast": {
                "predicted_price": 1080.55,
                "issued_at": "2026-12-21T15:20:00+05:30",
            },
        },
        {
            "slot_label": "15:30 IST",
            "horizon_minutes": 0,
            "is_upcoming": True,
            "carried_from_label": "15:25 IST",
            "carried_prediction": {
                "prediction_status": "MODEL_FORECAST",
                "signal": "HOLD",
                "probability_up": 0.52,
                "expected_return": 0.001,
                "reference_price": 1081.20,
                "predicted_price": 1082.28,
            },
        },
    ]

    table = build_slot_table_rows(slots)

    # Both PREDICTED (15:20) and REPLAYED (15:25) keep their T-5m forecast as Target close.
    assert table.loc[0, "Target close"] == "₹1,079.90"
    assert table.loc[0, "Status"] == "PREDICTED"
    assert table.loc[1, "Target close"] == "₹1,080.55"
    assert table.loc[1, "Status"] == "REPLAYED"
    # Carried fallback for 15:30 still carries 15:25's session-close target (₹1,082.28),
    # not 15:25's T-5m slot target (₹1,080.55).
    assert table.loc[2, "Target close"] == "₹1,082.28"
    assert table.loc[2, "Status"] == "LATEST · 15:25 IST"
