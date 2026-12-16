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


def test_charts_handle_case_colliding_and_date_column_frames():
    dates = pd.date_range("2026-10-01", periods=12, freq="B", tz="Asia/Kolkata")
    hist_with_dupes = pd.DataFrame(
        {
            "Symbol": ["RELIANCE"] * 12,
            "symbol": ["RELIANCE"] * 12,
            "Series": ["EQ"] * 12,
            "Open": [100.0 + i for i in range(12)],
            "High": [103.0 + i for i in range(12)],
            "Low": [98.5 + i for i in range(12)],
            "Close": [101.2 + i for i in range(12)],
        },
        index=dates,
    )
    candle = ui_charts.build_delivery_candlestick_forecast_chart(hist_with_dupes, None)
    assert candle is not None
    candle_spec = candle.to_dict()
    assert "layer" in candle_spec

    # Direct NSE frames use a RangeIndex and a "date" column instead of DatetimeIndex.
    hist_range_idx = hist_with_dupes.reset_index().rename(columns={"index": "date"})
    candle_from_date_col = ui_charts.build_delivery_candlestick_forecast_chart(hist_range_idx, None)
    assert candle_from_date_col is not None
    candle_from_date_spec = candle_from_date_col.to_dict()
    datasets = list(candle_from_date_spec["datasets"].values())
    assert any("2026-10-01" in str(row["session_dt"]) for ds in datasets for row in ds)

    times = pd.date_range("2026-11-27 09:15", periods=12, freq="5min", tz="Asia/Kolkata")
    bars_with_dupes = pd.DataFrame(
        {
            "Symbol": ["RELIANCE"] * 12,
            "symbol": ["RELIANCE"] * 12,
            "close": [820.0 + i * 0.5 for i in range(12)],
        },
        index=times,
    )
    px = ui_charts.build_intraday_price_chart(bars_with_dupes, target_close=830.0, signal="BUY")
    assert px is not None
    assert "layer" in px.to_dict()


def test_candlestick_forecast_axis_uses_trading_sessions_without_weekend_dates():
    dates = pd.bdate_range("2026-10-15", "2026-12-04", tz="Asia/Kolkata") + pd.Timedelta(hours=9, minutes=15)
    hist = pd.DataFrame(
        {
            "open": [50.0 + i * 0.2 for i in range(len(dates))],
            "high": [51.0 + i * 0.2 for i in range(len(dates))],
            "low": [49.0 + i * 0.2 for i in range(len(dates))],
            "close": [50.5 + i * 0.2 for i in range(len(dates))],
        },
        index=dates,
    )
    forecast = {
        "status": "CALCULATED",
        "target_sessions": [
            "2026-12-07",
            "2026-12-08",
            "2026-12-09",
            "2026-12-10",
            "2026-12-11",
            "2026-12-14",
            "2026-12-15",
        ],
        "forecasts": [
            {"horizon": i + 1, "open": 62.5, "high": 63.5, "low": 61.0, "close": 62.4}
            for i in range(7)
        ],
    }

    chart = ui_charts.build_delivery_candlestick_forecast_chart(hist, forecast)
    assert chart is not None
    spec = chart.to_dict(validate=True)
    x_enc = spec["layer"][0]["encoding"]["x"]
    assert x_enc["field"] == "bar_idx"
    axis_expr = x_enc["axis"]["labelExpr"]
    assert "07 Dec" in axis_expr
    assert "15 Dec" in axis_expr
    assert "05 Dec" not in axis_expr
    assert "13 Dec" not in axis_expr

    # Forecast-only chart should still validate and configure the x-axis.
    fc_only = ui_charts.build_delivery_candlestick_forecast_chart(pd.DataFrame(), forecast)
    assert fc_only is not None
    fc_spec = fc_only.to_dict(validate=True)
    assert fc_spec["layer"][0]["encoding"]["x"]["axis"]["values"] == list(range(7))


def test_forecast_line_starts_at_first_target_session_not_last_history_close():
    """The graph's forecast must begin where the forecast table's Day +1 begins.

    Anchoring the dashed forecast line to the previous session's close made the
    graph start the outlook one session before the table (e.g. Friday's close vs
    Monday's Day +1 target), which read as a date/time mismatch around weekends.
    """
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

    spec = ui_charts.build_delivery_candlestick_forecast_chart(hist, forecast).to_dict(validate=True)
    line_layer = next(
        layer
        for layer in spec["layer"]
        if isinstance(layer.get("mark"), dict) and layer["mark"].get("type") == "line"
    )
    line_rows = spec["datasets"][line_layer["data"]["name"]]

    # First plotted forecast point is Day +1 on the first target session, not
    # the last historical close (2026-10-28).
    assert line_rows[0]["session_dt"] == "2026-10-29T00:00:00"
    assert line_rows[0]["horizon"] == "Day +1"
    assert all(row["session_dt"] != "2026-10-28T00:00:00" for row in line_rows)
    assert all(
        row.get("horizon") != "Latest Close"
        for dataset in spec["datasets"].values()
        for row in dataset
    )


def test_forecast_chart_window_spans_last_trading_day_through_day_plus_7():
    """The chart should cover d-1 through d+7, not a long history."""
    dates = pd.bdate_range("2026-10-15", "2026-12-04", tz="Asia/Kolkata") + pd.Timedelta(hours=9, minutes=15)
    hist = pd.DataFrame(
        {
            "open": [50.0 + i * 0.2 for i in range(len(dates))],
            "high": [51.0 + i * 0.2 for i in range(len(dates))],
            "low": [49.0 + i * 0.2 for i in range(len(dates))],
            "close": [50.5 + i * 0.2 for i in range(len(dates))],
        },
        index=dates,
    )
    targets = [
        "2026-12-07",
        "2026-12-08",
        "2026-12-09",
        "2026-12-10",
        "2026-12-11",
        "2026-12-14",
        "2026-12-15",
    ]
    forecast = {
        "status": "CALCULATED",
        "target_sessions": targets,
        "forecasts": [
            {"horizon": i + 1, "open": 62.5, "high": 63.5, "low": 61.0, "close": 62.4}
            for i in range(7)
        ],
    }

    spec = ui_charts.build_delivery_candlestick_forecast_chart(hist, forecast).to_dict(validate=True)
    sessions = sorted(
        {
            str(row["session_dt"])[:10]
            for dataset in spec["datasets"].values()
            for row in dataset
            if "session_dt" in row
        }
    )
    assert sessions == ["2026-12-04", *targets]
    assert len(sessions) == 8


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

    assert ui_charts.build_daily_history_chart([]) is None
    daily_chart = ui_charts.build_daily_history_chart(
        [
            {"trading_date": "2026-11-28", "ending_equity": 100250.0, "starting_capital": 100000.0, "daily_pnl": 250.0, "total_pnl": 250.0, "trades_count": 2},
            {"trading_date": "2026-11-29", "ending_equity": 100100.0, "starting_capital": 100000.0, "daily_pnl": -150.0, "total_pnl": 100.0, "trades_count": 1},
        ]
    )
    assert daily_chart is not None and "vconcat" in daily_chart.to_dict()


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
    assert "intraday_slot_prediction_loader=_cached_all_nse_session_close_predictions" in app_text


def test_render_slot_predictions_table_handles_all_states(monkeypatch):
    from slot_table import SLOT_TABLE_COLUMNS

    events: list[tuple[str, object]] = []

    class _ColumnConfig:
        @staticmethod
        def TextColumn(*args, **kwargs):
            return ("TextColumn", args, kwargs)

        @staticmethod
        def NumberColumn(*args, **kwargs):
            return ("NumberColumn", args, kwargs)

        @staticmethod
        def ProgressColumn(*args, **kwargs):
            return ("ProgressColumn", args, kwargs)

    class _FakeSt:
        column_config = _ColumnConfig()

        def warning(self, msg):
            events.append(("warning", str(msg)))

        def info(self, msg):
            events.append(("info", str(msg)))

        def markdown(self, msg, **kwargs):
            events.append(("markdown", str(msg)))

        def caption(self, msg):
            events.append(("caption", str(msg)))

        def altair_chart(self, chart, **kwargs):
            events.append(("altair_chart", chart))

        def dataframe(self, df, **kwargs):
            events.append(("dataframe", df))

    monkeypatch.setattr(ui_charts, "st", _FakeSt())

    ui_charts.render_slot_predictions_table(
        {"status": "DRIVE_UNAVAILABLE", "reason": "Drive offline"},
        "SBIN",
    )
    assert events[-1] == ("warning", "Drive offline")

    ui_charts.render_slot_predictions_table({"status": "PRE_OPEN_RESET"}, "SBIN")
    assert events[-1] == (
        "info",
        "The intraday prediction table resets two hours before the next NSE open.",
    )

    ui_charts.render_slot_predictions_table({"status": "OK", "slots": []}, "SBIN")
    assert events[-1] == ("info", "No 5-minute prediction slots found for today's session.")

    events.clear()
    ui_charts.render_slot_predictions_table(
        {
            "status": "OK",
            "session_date": "2026-12-04",
            "retained_after_close": True,
            "retention_until": "2026-12-07T07:15:00+05:30",
            "forecast_meta": {
                "status": "OK",
                "model_family": "pooled_horizon_v2",
                "model_version": "v2.1",
                "gate": "PASS",
            },
            "slots": [
                {
                    "slot_label": "15:20 IST",
                    "horizon_minutes": 10,
                    "actual_price": 820.0,
                    "prediction": {
                        "signal": "BUY",
                        "probability_up": 0.64,
                        "expected_return": 0.008,
                        "reference_price": 820.0,
                        "predicted_price": 826.56,
                        "prediction_status": "PREDICTED",
                    },
                },
                {
                    "slot_label": "15:25 IST",
                    "horizon_minutes": 5,
                    "forecast_from_label": "15:20 IST",
                    "forecast_prediction": {
                        "signal": "BUY",
                        "probability_up": 0.62,
                        "expected_return": 0.005,
                        "reference_price": 820.0,
                        "predicted_price": 824.10,
                    },
                },
            ],
        },
        "SBIN",
    )
    assert ("markdown", "#### 5-Minute Session Slots · SBIN (2026-12-04)") in events
    captions = [val for kind, val in events if kind == "caption"]
    assert any("07 Dec 2026 07:15 IST" in c for c in captions)
    assert any("1 stored cycle(s)" in c and "pooled horizon v2" in c for c in captions)
    assert any(kind == "altair_chart" for kind, _ in events)
    df_calls = [val for kind, val in events if kind == "dataframe"]
    assert len(df_calls) == 1
    assert tuple(df_calls[0].columns) == SLOT_TABLE_COLUMNS
    assert len(df_calls[0]) == 2


def test_slot_head_and_grid_render_independently(monkeypatch):
    events: list[tuple[str, object]] = []

    class _ColumnConfig:
        @staticmethod
        def TextColumn(*args, **kwargs):
            return ("TextColumn", args, kwargs)

        @staticmethod
        def NumberColumn(*args, **kwargs):
            return ("NumberColumn", args, kwargs)

        @staticmethod
        def ProgressColumn(*args, **kwargs):
            return ("ProgressColumn", args, kwargs)

    class _FakeSt:
        column_config = _ColumnConfig()

        def warning(self, msg):
            events.append(("warning", str(msg)))

        def info(self, msg):
            events.append(("info", str(msg)))

        def markdown(self, msg, **kwargs):
            events.append(("markdown", str(msg)))

        def caption(self, msg):
            events.append(("caption", str(msg)))

        def altair_chart(self, chart, **kwargs):
            events.append(("altair_chart", chart))

        def dataframe(self, df, **kwargs):
            events.append(("dataframe", df))

    monkeypatch.setattr(ui_charts, "st", _FakeSt())
    payload = {
        "status": "OK",
        "session_date": "2026-12-07",
        "slots": [
            {
                "slot_label": "09:30 IST",
                "horizon_minutes": 360,
                "actual_price": 100.5,
                "prediction": {
                    "signal": "BUY",
                    "probability_up": 0.6,
                    "expected_return": 0.01,
                    "reference_price": 100.0,
                    "predicted_price": 101.0,
                    "prediction_status": "PREDICTED",
                },
            }
        ],
    }

    ui_charts.render_slot_predictions_head(payload, "SBIN")
    assert any(kind == "markdown" for kind, _ in events)
    assert not any(kind == "dataframe" for kind, _ in events)

    events.clear()
    ui_charts.render_slot_predictions_grid(payload, "SBIN")
    assert not any(kind in {"markdown", "altair_chart"} for kind, _ in events)
    assert len([kind for kind, _ in events if kind == "dataframe"]) == 1

    events.clear()
    ui_charts.render_slot_predictions_grid({"status": "DRIVE_UNAVAILABLE"}, "SBIN")
    assert events == []


def test_delivery_basket_and_benchmark_charts():
    assert ui_charts.build_delivery_basket_holdings_chart(pd.DataFrame()) is None
    pos_df = pd.DataFrame(
        [
            {"Symbol": "AAA", "Long market value": 500_000.0, "Short liability": 0.0, "Unrealised P&L": 10_000.0, "Unrealised return %": 2.0},
            {"Symbol": "BBB", "Long market value": 400_000.0, "Short liability": 0.0, "Unrealised P&L": -5_000.0, "Unrealised return %": -1.2},
        ]
    )
    tgt_df = pd.DataFrame(
        [
            {"symbol": "AAA", "target_weight": 0.55},
            {"symbol": "BBB", "target_weight": 0.45},
        ]
    )
    bar_fig = ui_charts.build_delivery_basket_holdings_chart(pos_df, targets_df=tgt_df, top_n=10)
    assert bar_fig is not None and "layer" in bar_fig.to_dict()

    assert ui_charts.build_delivery_vs_universe_chart({}) is None
    bench_fig = ui_charts.build_delivery_vs_universe_chart(
        {
            "inception_date": "2026-05-07",
            "performance": {
                "trailing_1m_21d": {"net_ret_pct": -0.1, "univ_ret_pct": -1.19},
                "trailing_3m_63d": {"net_ret_pct": -3.49, "univ_ret_pct": -4.02},
                "since_inception": {"net_ret_pct": 13.24, "univ_ret_pct": 7.23},
            },
        }
    )
    assert bench_fig is not None and "mark" in bench_fig.to_dict()


