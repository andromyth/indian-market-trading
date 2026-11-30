"""Tests for interactive Altair chart builders and trading-desk UI components."""
from __future__ import annotations

import pandas as pd

import ui_charts


def test_delivery_candlestick_forecast_chart_builds_valid_spec():
    dates = pd.date_range("2026-10-01", periods=20, freq="B", tz="Asia/Kolkata")
    hist = pd.DataFrame(
        {
            "open": [100.0 + i for i in range(20)],
            "high": [103.0 + i for i in range(20)],
            "low": [98.5 + i for i in range(20)],
            "close": [101.2 + i for i in range(20)],
        },
        index=dates,
    )
    forecast = {
        "status": "CALCULATED",
        "target_sessions": ["2026-10-29", "2026-10-30"],
        "forecasts": [
            {"horizon": 1, "open": 121.0, "high": 124.0, "low": 119.5, "close": 122.5},
            {"horizon": 2, "open": 122.5, "high": 125.0, "low": 121.0, "close": 124.0},
        ],
    }

    chart = ui_charts.build_delivery_candlestick_forecast_chart(hist, forecast)
    assert chart is not None
    spec = chart.to_dict()
    assert "layer" in spec
    assert len(spec["layer"]) == 5


def test_intraday_price_and_slot_charts_handle_valid_and_empty_inputs():
    assert ui_charts.build_intraday_price_chart(pd.DataFrame()) is None
    assert ui_charts.build_slot_trajectory_chart([]) is None

    times = pd.date_range("2026-11-27 09:15", periods=15, freq="5min", tz="Asia/Kolkata")
    bars = pd.DataFrame({"close": [820.0 + i * 0.5 for i in range(15)]}, index=times)
    px_chart = ui_charts.build_intraday_price_chart(bars, target_close=835.0, signal="BUY")
    assert px_chart is not None
    assert len(px_chart.to_dict()["layer"]) == 2

    slots = [
        {"slot_label": "09:20 IST", "prediction": {"expected_return": 0.012, "probability_up": 0.61, "signal": "BUY"}},
        {"slot_label": "09:25 IST", "prediction": {"expected_return": -0.004, "probability_up": 0.46, "signal": "HOLD"}},
    ]
    slot_chart = ui_charts.build_slot_trajectory_chart(slots)
    assert slot_chart is not None
    assert len(slot_chart.to_dict()["layer"]) == 2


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

    table = ui_charts.build_slot_table_rows(slots)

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
    table = ui_charts.build_slot_table_rows(
        [{"slot_label": "11:20 IST", "horizon_minutes": 250, "prediction": {"signal": "HOLD"}}]
    )

    assert table.loc[0, "Horizon (min)"] == 250.0
    assert table.loc[0, "Status"] == "STORED"


def test_breadth_buzz_and_portfolio_charts_serialize_cleanly():
    breadth = ui_charts.build_market_breadth_chart(
        pd.DataFrame({"signal": ["BUY", "BUY", "HOLD", "SELL"]})
    )
    assert breadth is not None and "mark" in breadth.to_dict()

    buzz = ui_charts.build_watchlist_buzz_chart(
        [{"symbol": "RELIANCE.NS", "mention_count": 8, "source_count": 4}]
    )
    assert buzz is not None and "mark" in buzz.to_dict()

    pos = pd.DataFrame(
        [
            {"Symbol": "SBIN", "Position": "LONG", "Long market value": 15000.0, "Short liability": 0.0},
            {"Symbol": "TCS", "Position": "SHORT", "Long market value": 0.0, "Short liability": 12000.0},
        ]
    )
    alloc = ui_charts.build_portfolio_allocation_chart(pos)
    assert alloc is not None and "mark" in alloc.to_dict()

    curve = ui_charts.build_realised_equity_curve_chart(
        [{"id": 1, "symbol": "SBIN", "side": "BUY", "gross": 8200.0, "charges": 12.5, "timestamp_ist": "2026-11-27T10:00:00+05:30"}],
        100_000.0,
    )
    assert curve is not None and "mark" in curve.to_dict()


def test_app_has_no_clutter_or_1m_regressions():
    from pathlib import Path

    app_text = Path(__file__).resolve().parents[1].joinpath("app.py").read_text(encoding="utf-8")
    assert "Intraday · 5 minute" in app_text
    assert "5-minute Intraday signals" in app_text
    assert "How to read this forecast" not in app_text
    assert "Intraday · 1 minute" not in app_text


def test_ui_selectors_and_chips_stay_inside_authoritative_500_roster():
    from pathlib import Path
    import paper_trading
    from prediction_universe import authoritative_roster

    roster = set(authoritative_roster())
    assert len(roster) == 500
    assert all(chip in roster for chip in paper_trading.POPULAR_NSE_CHIPS)

    app_text = Path(__file__).resolve().parents[1].joinpath("app.py").read_text(encoding="utf-8")
    assert "def _pinned_roster_symbols" in app_text
    assert "paper_symbols: list[str] | None = _pinned_roster_symbols() or None" in app_text
    assert "pinned_roster = _pinned_roster_symbols()" in app_text
    assert ".isin(roster_set)" in app_text
