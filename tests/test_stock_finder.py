"""Tests for the unified Intraday + Delivery Stock Finder tab."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

import stock_finder

REPO_ROOT = Path(__file__).resolve().parents[1]


def _sample_intraday() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "symbol": "reliance.ns",
                "actual_market_value": 2950.5,
                "signal": "BUY",
                "probability_up_session_close": 0.68,
                "expected_return_session_close": 0.015,
                "prediction_status": "PREDICTED",
                "prediction_snapshot_link_status": "MATCHED_TO_SNAPSHOT_QUOTE",
                "capture_complete": True,
                "prediction_stored": True,
                "data_readiness_score": 0.92,
                "horizon_minutes": 180,
                "minutes_to_close": 180,
                "snapshot_minute_ist": "2026-12-23T10:30:00+05:30",
                "target_timestamp": "2026-12-23T15:30:00+05:30",
                "model_version": "champ-v1",
            },
            {
                "symbol": "TCS",
                "actual_observed_price": 4120.0,
                "signal": "SELL",
                "probability_up_session_close": 0.31,
                "expected_return_session_close": -0.012,
                "prediction_status": "WARMING_HISTORY",
                "capture_complete": True,
                "prediction_stored": True,
            },
            {
                "symbol": "INFY",
                "actual_market_value": 1890.0,
                "signal": "HOLD",
                "probability_up_session_close": 0.51,
                "expected_return_session_close": 0.001,
                "prediction_status": "WARMING_HISTORY",
            },
        ]
    )


def _sample_delivery_targets() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "rank": 1,
                "symbol": "RELIANCE",
                "close": 2945.0,
                "target_weight": 0.042,
                "deliv_ma10": 62.5,
                "ret_60": 0.18,
                "blend_ma10_mom60": 0.94,
                "adv_20d_inr": 150_000_000.0,
                "is_circuit_locked": False,
            },
            {
                "rank": 2,
                "symbol": "KPITTECH",
                "close": 1420.0,
                "target_weight": 0.031,
                "deliv_ma10": 55.2,
                "ret_60": 0.24,
                "blend_ma10_mom60": 0.89,
                "adv_20d_inr": 80_000_000.0,
                "is_circuit_locked": False,
            },
        ]
    )


def _sample_delivery_trades() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"symbol": "RELIANCE", "action": "REWEIGHT"},
            {"symbol": "KPITTECH", "action": "BUY"},
        ]
    )


def test_build_unified_stock_table_merges_all_sources_and_sorts_by_fit():
    df = stock_finder.build_unified_stock_table(
        intraday_df=_sample_intraday(),
        selection_picks=[
            {"symbol": "INFY.NS", "side": "LONG", "minutes": 30, "period": "1015", "score": 18.4},
        ],
        delivery_targets_df=_sample_delivery_targets(),
        delivery_trades_df=_sample_delivery_trades(),
    )

    assert df["Symbol"].tolist() == ["RELIANCE", "INFY", "TCS", "KPITTECH"]

    rel = df.loc[df["Symbol"] == "RELIANCE"].iloc[0]
    assert rel["Best Fit"] == "Both"
    assert rel["LTP (₹)"] == 2950.5  # prefers intraday live quote over delivery close
    assert rel["Intraday Signal"] == "BUY"
    assert rel["Intraday P(up) %"] == 68.0
    assert rel["Intraday Exp %"] == 1.5
    assert rel["Delivery Rank"] == 1
    assert rel["Delivery Action"] == "REWEIGHT"
    assert rel["Delivery Wt %"] == 4.2
    assert rel["ADV (₹ Cr)"] == 15.0

    infy = df.loc[df["Symbol"] == "INFY"].iloc[0]
    assert infy["Best Fit"] == "Intraday"  # promoted by Selection qualification
    assert "10:15 LONG · 30m (+18.4 bps)" in infy["Selection Watch"]

    kpit = df.loc[df["Symbol"] == "KPITTECH"].iloc[0]
    assert kpit["Best Fit"] == "Delivery"
    assert kpit["LTP (₹)"] == 1420.0  # falls back to delivery close
    assert kpit["Delivery Action"] == "BUY"
    assert kpit["Intraday Signal"] == ""


def test_build_unified_stock_table_handles_empty_sources():
    empty = stock_finder.build_unified_stock_table()
    assert empty.empty
    assert list(empty.columns) == stock_finder.UNIFIED_COLUMNS


def test_filter_unified_stocks_modes_signals_query_and_actionable():
    df = stock_finder.build_unified_stock_table(
        intraday_df=_sample_intraday(),
        selection_picks=[],
        delivery_targets_df=_sample_delivery_targets(),
        delivery_trades_df=_sample_delivery_trades(),
    )

    assert stock_finder.filter_unified_stocks(df, mode="Both")["Symbol"].tolist() == ["RELIANCE"]
    assert stock_finder.filter_unified_stocks(df, mode="Delivery")["Symbol"].tolist() == ["RELIANCE", "KPITTECH"]
    assert stock_finder.filter_unified_stocks(df, mode="Intraday", signal_filter="SELL")["Symbol"].tolist() == ["TCS"]
    assert stock_finder.filter_unified_stocks(df, mode="Delivery", signal_filter="BUY")["Symbol"].tolist() == ["KPITTECH"]
    assert stock_finder.filter_unified_stocks(df, query="rel")["Symbol"].tolist() == ["RELIANCE"]

    actionable = stock_finder.filter_unified_stocks(df, actionable_only=True)
    # INFY (HOLD warming, not in delivery) is excluded; delivery picks remain
    assert "INFY" not in actionable["Symbol"].tolist()
    assert "KPITTECH" in actionable["Symbol"].tolist()


def test_streamlit_apptest_stock_finder_tab_renders_cleanly(monkeypatch):
    from streamlit.testing.v1 import AppTest

    # Exercise the original two-track finder when the display pause is lifted.
    monkeypatch.setattr("ui_charts.INTRADAY_UI_PAUSED", False)
    at = AppTest.from_file(str(REPO_ROOT / "app.py"), default_timeout=30)
    at.run()
    assert list(at.exception) == []
    ws = next(sc for sc in at.segmented_control if sc.key == "trading_workspace")
    assert ws.options[0] == "Stock Finder"
    assert ws.value == "Stock Finder"
    # Either renders the populated toolbar or the honest empty-source message with retry button.
    has_mode = any(sc.key == "stock_finder_mode" for sc in at.segmented_control)
    has_empty_info = any("No live Intraday or Delivery signal files" in info.value for info in at.info)
    assert has_mode or has_empty_info


def test_streamlit_apptest_stock_finder_populated_view(monkeypatch):
    """Verify filters, table, and side-by-side inspector render with populated signals."""
    from streamlit.testing.v1 import AppTest

    monkeypatch.setattr(stock_finder, "_safe_drive_store", lambda _fn: None)
    monkeypatch.setattr(
        stock_finder,
        "_load_delivery_basket",
        lambda _store, _rev=0: (_sample_delivery_targets(), _sample_delivery_trades(), "2 names (Test)"),
    )
    monkeypatch.setattr(
        stock_finder,
        "_load_selection_watchlist",
        lambda _store, _rev=0: (
            [{"symbol": "RELIANCE", "side": "LONG", "minutes": 30, "period": "0930", "score": 14.0}],
            "1 qualified (Test)",
        ),
    )

    def _script():
        import pandas as pd
        import stock_finder as sf

        sf.render_stock_finder(
            get_intraday_snapshot=lambda *_a, **_kw: {
                "status": "OK",
                "cycle_minute_ist": "2026-12-23T10:30:00+05:30",
                "rows": pd.DataFrame(
                    [
                        {
                            "symbol": "RELIANCE",
                            "actual_market_value": 2950.5,
                            "signal": "BUY",
                            "probability_up_session_close": 0.68,
                            "expected_return_session_close": 0.015,
                            "prediction_status": "PREDICTED",
                            "prediction_snapshot_link_status": "MATCHED_TO_SNAPSHOT_QUOTE",
                            "capture_complete": True,
                            "prediction_stored": True,
                            "data_readiness_score": 0.92,
                            "horizon_minutes": 180,
                            "minutes_to_close": 180,
                            "snapshot_minute_ist": "2026-12-23T10:30:00+05:30",
                            "target_timestamp": "2026-12-23T15:30:00+05:30",
                            "model_version": "champ-v1",
                        }
                    ]
                ),
            },
            get_drive_store=None,
            pinned_roster=["RELIANCE", "KPITTECH"],
            on_open_in_live_desk=lambda _s, _w: None,
        )

    at = AppTest.from_function(_script, default_timeout=30)
    at.run()
    assert list(at.exception) == []
    assert any(sc.key == "stock_finder_mode" for sc in at.segmented_control)
    assert any(btn.key == "stock_finder_open_live_intraday" for btn in at.button)
    assert any(btn.key == "stock_finder_open_live_delivery" for btn in at.button)
    assert len(at.dataframe) == 1
    assert at.dataframe[0].value["Symbol"].tolist() == ["RELIANCE", "KPITTECH"]

