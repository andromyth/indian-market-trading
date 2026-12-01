from __future__ import annotations

import pandas as pd
"""Unit tests for long/short paper ledger, margin and backward compatibility."""

import pytest

import paper_trading as paper


def test_calculate_portfolio_buy_then_partial_sell_includes_costs():
    state = paper.calculate_portfolio(
        100_000,
        [
            {"id": 1, "symbol": "SBIN", "side": "BUY", "quantity": 10,
             "fill_price": 100, "gross": 1000, "charges": 1},
            {"id": 2, "symbol": "SBIN", "side": "SELL", "quantity": 4,
             "fill_price": 120, "gross": 480, "charges": 0.48},
        ],
    )

    assert state["cash"] == pytest.approx(99_478.52)
    assert state["realised_pnl"] == pytest.approx(79.12)
    assert state["positions"]["SBIN"]["quantity"] == 6
    assert state["positions"]["SBIN"]["side"] == "LONG"
    assert state["positions"]["SBIN"]["average_cost"] == pytest.approx(100.1)


def test_calculate_portfolio_short_then_partial_buy_to_cover_includes_both_fees():
    state = paper.calculate_portfolio(
        10_000,
        [
            {"id": 1, "symbol": "IDEA", "side": "SELL", "quantity": 10,
             "fill_price": 100, "gross": 1000, "charges": 1},
            {"id": 2, "symbol": "IDEA", "side": "BUY", "quantity": 4,
             "fill_price": 80, "gross": 320, "charges": 0.32},
        ],
    )

    assert state["cash"] == pytest.approx(10_678.68)
    assert state["realised_pnl"] == pytest.approx(79.28)
    assert state["positions"]["IDEA"]["quantity"] == -6
    assert state["positions"]["IDEA"]["side"] == "SHORT"
    assert state["positions"]["IDEA"]["average_cost"] == pytest.approx(99.9)


def test_sell_reverses_long_to_short_and_buy_reverses_short_to_long():
    state = paper.calculate_portfolio(
        1_000,
        [
            {"id": 1, "symbol": "SBIN", "side": "BUY", "quantity": 5,
             "fill_price": 100, "gross": 500, "charges": 0},
            {"id": 2, "symbol": "SBIN", "side": "SELL", "quantity": 8,
             "fill_price": 120, "gross": 960, "charges": 0},
            {"id": 3, "symbol": "SBIN", "side": "BUY", "quantity": 5,
             "fill_price": 90, "gross": 450, "charges": 0},
        ],
    )

    # SELL closes five longs and opens three shorts; BUY covers all three
    # shorts and opens two longs.
    assert state["positions"]["SBIN"]["quantity"] == 2
    assert state["positions"]["SBIN"]["side"] == "LONG"
    assert state["realised_pnl"] == pytest.approx(190.0)


def test_short_position_marks_to_market_and_reserves_margin():
    state = paper.calculate_portfolio(
        10_000,
        [{"id": 1, "symbol": "IDEA", "side": "SELL", "quantity": 100,
          "fill_price": 50, "gross": 5_000, "charges": 0}],
        market_prices={"IDEA": 60},
    )

    assert state["cash"] == pytest.approx(15_000)
    assert state["short_liability"] == pytest.approx(6_000)
    assert state["equity"] == pytest.approx(9_000)
    assert state["unrealised_pnl"] == pytest.approx(-1_000)
    assert state["initial_margin_required"] == pytest.approx(9_000)
    assert state["maintenance_margin_required"] == pytest.approx(1_800)
    assert state["available_cash"] == pytest.approx(6_000)
    assert state["margin_excess"] == pytest.approx(7_200)
    assert state["margin_status"] == "OK"


def test_short_mark_to_market_flags_maintenance_margin_call():
    state = paper.calculate_portfolio(
        10_000,
        [{"id": 1, "symbol": "IDEA", "side": "SELL", "quantity": 100,
          "fill_price": 50, "gross": 5_000, "charges": 0}],
        market_prices={"IDEA": 150},
    )

    assert state["equity"] == pytest.approx(0)
    assert state["maintenance_margin_required"] == pytest.approx(4_500)
    assert state["margin_status"] == "CALL"

    stressed = paper.calculate_portfolio(
        10_000,
        [{"id": 1, "symbol": "IDEA", "side": "SELL", "quantity": 100,
          "fill_price": 50, "gross": 5_000, "charges": 0}],
        market_prices={"IDEA": 250},
    )
    assert stressed["equity"] == pytest.approx(-10_000)
    assert stressed["margin_status"] == "CALL"


def test_place_order_rejects_insufficient_long_cash_but_allows_short_and_cover(tmp_path, monkeypatch):
    monkeypatch.setenv("PAPER_TRADING_DB_PATH", str(tmp_path / "paper.sqlite3"))
    paper.init_db()
    paper.create_account(1_000, fee_bps=0, slippage_bps=0)
    account = paper.get_account()

    with pytest.raises(ValueError, match="Insufficient free cash"):
        paper.place_order("SBIN", "BUY", 11, 100, account, segment="INTRADAY")

    short_fill = paper.place_order("IDEA", "SELL", 19, 100, account, segment="INTRADAY")
    assert short_fill["side"] == "SELL"
    state = paper.calculate_portfolio(account["initial_cash"], paper.list_fills())
    assert state["positions"]["IDEA"]["quantity"] == -19
    assert state["available_cash"] >= 0

    cover_fill = paper.place_order("IDEA", "BUY", 5, 90, account, segment="INTRADAY")
    assert cover_fill["side"] == "BUY"
    state = paper.calculate_portfolio(account["initial_cash"], paper.list_fills())
    assert state["positions"]["IDEA"]["quantity"] == -14


def test_place_order_blocks_new_short_when_initial_margin_is_insufficient(tmp_path, monkeypatch):
    monkeypatch.setenv("PAPER_TRADING_DB_PATH", str(tmp_path / "paper.sqlite3"))
    paper.init_db()
    paper.create_account(1_000, fee_bps=0, slippage_bps=0)
    account = paper.get_account()

    with pytest.raises(ValueError, match="Insufficient free cash"):
        paper.place_order("IDEA", "SELL", 21, 100, account, segment="INTRADAY")

    fill = paper.place_order("IDEA", "SELL", 19, 100, account, segment="INTRADAY")
    assert fill["quantity"] == 19


def test_place_order_applies_buy_slippage_and_charges(tmp_path, monkeypatch):
    monkeypatch.setenv("PAPER_TRADING_DB_PATH", str(tmp_path / "paper.sqlite3"))
    paper.init_db()
    paper.create_account(10_000, fee_bps=10, slippage_bps=5)
    fill = paper.place_order("RELIANCE", "BUY", 2, 1_000, paper.get_account())

    assert fill["fill_price"] == pytest.approx(1_000.5)
    assert fill["gross"] == pytest.approx(2_001.0)
    assert fill["charges"] == pytest.approx(4.73)
    assert fill["brokerage"] == pytest.approx(2.00)
    assert fill["stt"] == pytest.approx(2.00)
    assert fill["stamp_duty"] == pytest.approx(0.30)
    assert fill["gst"] == pytest.approx(0.37)


def test_existing_long_only_ledger_history_remains_readable_and_can_open_short(tmp_path, monkeypatch):
    monkeypatch.setenv("PAPER_TRADING_DB_PATH", str(tmp_path / "paper.sqlite3"))
    paper.init_db()
    paper.create_account(5_000, fee_bps=0, slippage_bps=0)
    account = paper.get_account()

    # A legacy ledger created by the previous long-only implementation.
    paper.place_order("SBIN", "BUY", 10, 100, account, segment="INTRADAY")
    paper.place_order("SBIN", "SELL", 4, 110, account, segment="INTRADAY")
    old_fills = paper.list_fills()
    assert len(old_fills) == 2
    assert paper.calculate_portfolio(5_000, old_fills)["positions"]["SBIN"]["quantity"] == 6

    # Append a short on another symbol without resetting or migrating the ledger.
    paper.place_order("IDEA", "SELL", 20, 100, account, segment="INTRADAY")
    new_fills = paper.list_fills()
    state = paper.calculate_portfolio(5_000, new_fills)
    assert len(new_fills) == 3
    assert state["positions"]["SBIN"]["quantity"] == 6
    assert state["positions"]["IDEA"]["quantity"] == -20


def test_live_market_overview_uses_selected_and_watchlist_quotes(monkeypatch):
    calls = []
    class FakeSt:
        def expander(self, *args, **kwargs):
            from contextlib import nullcontext
            return nullcontext()
        def button(self, *args, **kwargs):
            return False
        def dataframe(self, frame, **kwargs):
            self.frame = frame
        def caption(self, value):
            self.note = value
        session_state = {}

    fake = FakeSt()
    monkeypatch.setattr(paper, "st", fake)
    def loader(symbol, revision, include_predictions):
        calls.append((symbol, include_predictions))
        return {
            "symbol": symbol.replace(".NS", ""),
            "price": 125.5,
            "price_fresh": True,
            "source": "YFINANCE",
            "quote_timestamp": "2026-11-03T10:00:00+05:30",
            "change_percent": 1.25,
        }

    paper._render_live_market_overview(
        [{"symbol": "IDEA"}],
        {
            "symbol": "SBIN",
            "price": 800.0,
            "price_fresh": True,
            "source": "NSE",
            "quote_timestamp": "2026-11-03T10:00:00+05:30",
            "change_percent": -0.5,
        },
        loader,
        1,
    )
    assert calls[0] == ("IDEA.NS", False)
    assert all(include_predictions is False for _, include_predictions in calls)
    frame = fake.frame
    selected = frame.loc[frame["Symbol"] == "SBIN"].iloc[0]
    assert selected["Last price"] == 800.0
    assert selected["Source"] == "NSE"
    assert selected["Status"] == "FRESH"
    idea = frame.loc[frame["Symbol"] == "IDEA"].iloc[0]
    assert idea["Last price"] == 125.5
    assert idea["Change %"] == 1.25


def test_live_market_overview_preserves_unavailable_quote_status(monkeypatch):
    class FakeSt:
        def expander(self, *args, **kwargs):
            from contextlib import nullcontext
            return nullcontext()
        def button(self, *args, **kwargs):
            return False
        def dataframe(self, frame, **kwargs):
            self.frame = frame
        def caption(self, value):
            self.note = value
        session_state = {}

    fake = FakeSt()
    monkeypatch.setattr(paper, "st", fake)
    paper._render_live_market_overview(
        [],
        {"symbol": "SBIN", "price": None, "price_fresh": False,
         "price_freshness_status": "NO_USABLE_PRICE"},
        lambda *args: {},
        0,
    )
    row = fake.frame.loc[fake.frame["Symbol"] == "SBIN"].iloc[0]
    assert pd.isna(row["Last price"])
    assert row["Status"] == "NO_USABLE_PRICE"
    assert row["Source"] == "UNAVAILABLE"



def test_open_positions_marks_report_live_quote_source():
    state = {
        "positions": {
            "SBIN": {"quantity": 10, "cost_basis": 1_000.0, "average_cost": 100.0},
            "IDEA": {"quantity": -5, "cost_basis": 500.0, "average_cost": 100.0},
        }
    }

    def loader(symbol, revision, include_predictions):
        return {
            "price": 90.0,
            "quote_timestamp": "2026-11-03T12:00:00+05:30",
        }

    frame, prices = paper._open_positions_with_marks(
        state,
        {
            "symbol": "SBIN",
            "price": 110.0,
            "quote_timestamp": "2026-11-03T12:01:00+05:30",
        },
        loader,
        0,
    )

    assert prices == {"SBIN": 110.0, "IDEA": 90.0}
    assert frame.set_index("Symbol").loc["SBIN", "Price source"] == "LIVE_QUOTE"
    assert frame.set_index("Symbol").loc["IDEA", "Price source"] == "LIVE_QUOTE"


def test_open_positions_marks_report_entry_basis_fallback():
    state = {
        "positions": {
            "IDEA": {"quantity": -5, "cost_basis": 500.0, "average_cost": 100.0},
        }
    }

    frame, prices = paper._open_positions_with_marks(
        state,
        {"symbol": "SBIN", "price": 800.0},
        lambda *args: {},
        0,
    )

    assert prices == {"IDEA": 100.0}
    assert frame.iloc[0]["Price source"] == "ENTRY_BASIS_FALLBACK"
    assert frame.iloc[0]["Mark price"] == 100.0



def test_segmented_portfolio_keeps_intraday_and_delivery_positions_separate():
    fills = [
        {"id": 1, "segment": "INTRADAY", "symbol": "SBIN", "side": "BUY",
         "quantity": 10, "fill_price": 100, "gross": 1000, "charges": 0},
        {"id": 2, "segment": "DELIVERY", "symbol": "SBIN", "side": "SELL",
         "quantity": 5, "fill_price": 100, "gross": 500, "charges": 0},
    ]

    state = paper.calculate_segmented_portfolio(
        10_000, fills, market_prices={"SBIN": 110}
    )

    intraday = state["segments"]["INTRADAY"]
    delivery = state["segments"]["DELIVERY"]
    assert intraday["positions"]["SBIN"]["quantity"] == 10
    assert delivery["positions"]["SBIN"]["quantity"] == -5
    assert intraday["unrealised_pnl"] == pytest.approx(100)
    assert delivery["unrealised_pnl"] == pytest.approx(-50)
    assert state["cash"] == pytest.approx(9_500)
    assert state["long_market_value"] == pytest.approx(1_100)
    assert state["short_liability"] == pytest.approx(550)
    assert state["unrealised_pnl"] == pytest.approx(50)
    assert state["equity"] == pytest.approx(10_050)


def test_place_order_persists_separate_intraday_and_delivery_books(tmp_path, monkeypatch):
    monkeypatch.setenv("PAPER_TRADING_DB_PATH", str(tmp_path / "paper.sqlite3"))
    paper.init_db()
    paper.create_account(10_000, fee_bps=0, slippage_bps=0)
    account = paper.get_account()

    intraday_fill = paper.place_order(
        "SBIN", "BUY", 10, 100, account, segment="INTRADAY"
    )
    delivery_fill = paper.place_order(
        "SBIN", "SELL", 5, 100, account, segment="DELIVERY"
    )

    assert intraday_fill["segment"] == "INTRADAY"
    assert delivery_fill["segment"] == "DELIVERY"
    assert len(paper.list_fills(segment="INTRADAY")) == 1
    assert len(paper.list_fills(segment="DELIVERY")) == 1
    assert paper.list_fills(segment="LEGACY") == []

    state = paper.calculate_segmented_portfolio(
        account["initial_cash"], paper.list_fills(), market_prices={"SBIN": 110}
    )
    assert state["segments"]["INTRADAY"]["positions"]["SBIN"]["quantity"] == 10
    assert state["segments"]["DELIVERY"]["positions"]["SBIN"]["quantity"] == -5


def test_existing_unclassified_database_fills_migrate_to_legacy_without_loss(tmp_path, monkeypatch):
    import sqlite3

    db_path = tmp_path / "paper.sqlite3"
    monkeypatch.setenv("PAPER_TRADING_DB_PATH", str(db_path))
    with sqlite3.connect(db_path) as connection:
        connection.execute(
            """CREATE TABLE paper_account (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                initial_cash REAL NOT NULL,
                fee_bps REAL NOT NULL,
                slippage_bps REAL NOT NULL,
                created_at TEXT NOT NULL
            )"""
        )
        connection.execute(
            """INSERT INTO paper_account VALUES (1, 10000, 10, 5, '2026-11-03T09:00:00+05:30')"""
        )
        connection.execute(
            """CREATE TABLE paper_fills (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp_ist TEXT NOT NULL,
                symbol TEXT NOT NULL,
                side TEXT NOT NULL,
                quantity INTEGER NOT NULL,
                reference_price REAL NOT NULL,
                fill_price REAL NOT NULL,
                gross REAL NOT NULL,
                charges REAL NOT NULL,
                source TEXT NOT NULL DEFAULT '',
                quote_timestamp TEXT NOT NULL DEFAULT '',
                prediction_signal TEXT NOT NULL DEFAULT '',
                prediction_probability_up REAL,
                prediction_expected_return REAL,
                prediction_model_version TEXT NOT NULL DEFAULT '',
                prediction_decision_timestamp TEXT NOT NULL DEFAULT '',
                prediction_horizon_min INTEGER
            )"""
        )
        connection.execute(
            """INSERT INTO paper_fills(
                timestamp_ist, symbol, side, quantity, reference_price,
                fill_price, gross, charges
            ) VALUES ('2026-11-03T09:10:00+05:30', 'SBIN', 'BUY', 2, 100, 100, 200, 0)"""
        )

    paper.init_db()
    legacy = paper.list_fills(segment="LEGACY")
    assert len(legacy) == 1
    assert legacy[0]["symbol"] == "SBIN"
    assert legacy[0]["quantity"] == 2
    assert legacy[0]["segment"] == "LEGACY"
    assert paper.list_fills(segment="INTRADAY") == []
    assert paper.list_fills(segment="DELIVERY") == []



def test_nse_cash_equity_charge_rates_are_side_and_segment_specific():
    intraday_buy = paper.calculate_trade_charges("INTRADAY", "BUY", 100_000, 0)
    intraday_sell = paper.calculate_trade_charges("INTRADAY", "SELL", 100_000, 0)
    delivery_buy = paper.calculate_trade_charges("DELIVERY", "BUY", 100_000, 0)
    delivery_sell = paper.calculate_trade_charges("DELIVERY", "SELL", 100_000, 0)

    assert intraday_buy["stt"] == 0
    assert intraday_buy["stamp_duty"] == pytest.approx(3.00)
    assert intraday_sell["stt"] == pytest.approx(25.00)
    assert intraday_sell["stamp_duty"] == 0
    assert delivery_buy["stt"] == pytest.approx(100.00)
    assert delivery_buy["stamp_duty"] == pytest.approx(15.00)
    assert delivery_sell["stt"] == pytest.approx(100.00)
    assert delivery_sell["stamp_duty"] == 0
    assert intraday_buy["exchange_charges"] == pytest.approx(3.07)
    assert intraday_buy["sebi_charges"] == pytest.approx(0.10)
    assert intraday_buy["ipft_charges"] == 0
    # 0.475 rupees is rounded half-up to ₹0.48, not banker's-rounded to ₹0.47.
    assert paper.calculate_trade_charges("INTRADAY", "SELL", 1_900, 0)["stt"] == pytest.approx(0.48)


def test_realised_pnl_deducts_entry_and_exit_statutory_charges(tmp_path, monkeypatch):
    monkeypatch.setenv("PAPER_TRADING_DB_PATH", str(tmp_path / "paper.sqlite3"))
    paper.init_db()
    paper.create_account(5_000, fee_bps=10, slippage_bps=0)
    account = paper.get_account()

    buy = paper.place_order(
        "SBIN", "BUY", 10, 100, account, segment="INTRADAY"
    )
    sell = paper.place_order(
        "SBIN", "SELL", 10, 110, account, segment="INTRADAY"
    )
    state = paper.calculate_portfolio(5_000, paper.list_fills())

    expected = 100.00 - buy["charges"] - sell["charges"]
    assert state["positions"] == {}
    assert state["realised_pnl"] == pytest.approx(expected)
    assert state["realised_pnl"] == pytest.approx(97.14)
    assert state["cash"] == pytest.approx(5_000 + expected)


def test_cash_allocations_are_separate_and_sum_to_total(tmp_path, monkeypatch):
    monkeypatch.setenv("PAPER_TRADING_DB_PATH", str(tmp_path / "paper.sqlite3"))
    paper.init_db()
    paper.create_account(100_000, fee_bps=0, slippage_bps=0)
    account = paper.get_account()

    allocations = paper._segment_capitals_from_account(account)
    assert allocations == {
        "INTRADAY": 5_000.0,
        "DELIVERY": 95_000.0,
        "LEGACY": 0.0,
    }

    paper.update_segment_capital_allocations(7_500, 92_500, 0)
    updated = paper.get_account()
    assert paper._segment_capitals_from_account(updated) == {
        "INTRADAY": 7_500.0,
        "DELIVERY": 92_500.0,
        "LEGACY": 0.0,
    }


def test_segment_cash_and_risk_are_not_shared(tmp_path, monkeypatch):
    monkeypatch.setenv("PAPER_TRADING_DB_PATH", str(tmp_path / "paper.sqlite3"))
    paper.init_db()
    paper.create_account(100_000, fee_bps=0, slippage_bps=0)
    account = paper.get_account()

    # Intraday cannot use the unused ₹95,000 Delivery allocation.
    with pytest.raises(ValueError, match="Insufficient free cash in the Intraday book"):
        paper.place_order(
            "SBIN", "BUY", 51, 100, account, segment="INTRADAY"
        )

    fill = paper.place_order(
        "SBIN", "BUY", 50, 99, account, segment="INTRADAY"
    )
    assert fill["segment"] == "INTRADAY"
    state = paper.calculate_segmented_portfolio(
        100_000,
        paper.list_fills(),
        segment_capitals=paper._segment_capitals_from_account(account),
    )
    assert state["segments"]["INTRADAY"]["cash"] == pytest.approx(
        5_000 - fill["gross"] - fill["charges"]
    )
    assert state["segments"]["DELIVERY"]["cash"] == pytest.approx(95_000)
    assert state["cash"] == pytest.approx(95_000 + 5_000 - fill["gross"] - fill["charges"])



def test_session_close_prediction_reads_stored_row():
    stored = {
        "signal": "BUY",
        "probability_up": 0.62,
        "expected_return": 0.004,
        "minutes_to_close": 45,
        "target_timestamp": "2026-11-25T15:30:00+05:30",
    }
    prediction, status, reason = paper._session_close_prediction({
        "prediction": stored,
        "prediction_ready": True,
        "prediction_freshness_reason": "",
    })

    assert prediction == stored
    assert status == "READY"
    assert "session-close model" in reason


def test_session_close_prediction_never_runs_a_second_model():
    """Legacy per-horizon rows must not be promoted into the live prediction."""
    prediction, status, _ = paper._session_close_prediction({
        "prediction": {},
        "prediction_ready": False,
        "predictions": [{"horizon_min": 30, "signal": "SELL_30M"}],
    })

    assert prediction == {}
    assert status == "NOT READY"


def test_session_close_prediction_reports_blocking_reason():
    reason = "No stored ALL-NSE prediction for SBIN.NS at the latest session-close slot."
    prediction, status, returned_reason = paper._session_close_prediction({
        "prediction_ready": False,
        "prediction_freshness_reason": reason,
    })

    assert prediction == {}
    assert status == "NOT READY"
    assert returned_reason == reason


def test_build_square_off_order_handles_long_short_and_flat():
    assert paper.build_square_off_order("SBIN", 0) is None
    assert paper.build_square_off_order("sbin.ns", 25) == {
        "symbol": "SBIN",
        "side": "SELL",
        "quantity": 25,
    }
    assert paper.build_square_off_order("RELIANCE", -12) == {
        "symbol": "RELIANCE",
        "side": "BUY",
        "quantity": 12,
    }


def test_estimate_max_affordable_quantity_respects_charges_and_margin():
    max_buy = paper.estimate_max_affordable_quantity(
        "BUY",
        available_cash=5_000.0,
        execution_price=100.0,
        segment="INTRADAY",
        fee_bps=10.0,
        slippage_bps=5.0,
        current_qty=0,
        cash_fraction=1.0,
    )
    assert 45 <= max_buy <= 49
    # Verify buying max_buy fits inside available_cash after slippage + statutory fees
    fill_px = round(100.0 * (1 + 5.0 / 10_000), 2)
    turnover = round(max_buy * fill_px, 2)
    charges = float(paper.calculate_trade_charges("INTRADAY", "BUY", turnover, 10.0)["total_charges"])
    assert turnover + charges <= 5_000.0 + 0.01

    half_buy = paper.estimate_max_affordable_quantity(
        "BUY",
        available_cash=5_000.0,
        execution_price=100.0,
        segment="INTRADAY",
        fee_bps=10.0,
        slippage_bps=5.0,
        cash_fraction=0.5,
    )
    assert 20 <= half_buy < max_buy

    # Closing an existing long position returns its exact size on 100% SELL preset
    assert (
        paper.estimate_max_affordable_quantity(
            "SELL",
            available_cash=200.0,
            execution_price=100.0,
            segment="INTRADAY",
            fee_bps=10.0,
            slippage_bps=5.0,
            current_qty=18,
            cash_fraction=1.0,
        )
        == 18
    )


def test_calculate_margin_utilization_metrics():
    flat = paper.calculate_margin_utilization(
        {"equity": 100_000.0, "long_market_value": 0.0, "short_liability": 0.0, "initial_margin_required": 0.0, "available_cash": 100_000.0}
    )
    assert flat["utilization_pct"] == 0.0
    assert flat["gross_exposure"] == 0.0

    used = paper.calculate_margin_utilization(
        {"equity": 100_000.0, "long_market_value": 40_000.0, "short_liability": 10_000.0, "initial_margin_required": 15_000.0, "available_cash": 45_000.0}
    )
    assert used["gross_exposure"] == 50_000.0
    assert used["used_capital"] == 55_000.0
    assert 54.0 <= used["utilization_pct"] <= 56.0


def test_app_ui_uses_5_minute_intraday_labels():
    from pathlib import Path

    app_text = Path(__file__).resolve().parents[1].joinpath("app.py").read_text(encoding="utf-8")
    assert "Intraday · 5 minute" in app_text
    assert "5-minute Intraday signals" in app_text
    assert "Intraday · 1 minute" not in app_text
    assert "minute-level Intraday signals" not in app_text


def test_5x_margin_portfolio_long_and_short_accounting_and_margin_call():
    # ₹5,000 capital at 5x margin supports ₹25,000 gross exposure (20% initial / 10% maintenance)
    long_state = paper.calculate_portfolio(
        5_000,
        [{"id": 1, "symbol": "SBIN", "side": "BUY", "quantity": 250,
          "fill_price": 100, "gross": 25_000, "charges": 0}],
        market_prices={"SBIN": 100},
        margin_multiplier=5.0,
    )
    assert long_state["cash"] == pytest.approx(-20_000)
    assert long_state["equity"] == pytest.approx(5_000)
    assert long_state["initial_margin_required"] == pytest.approx(5_000)
    assert long_state["maintenance_margin_required"] == pytest.approx(2_500)
    assert long_state["available_cash"] == pytest.approx(0)
    assert long_state["buying_power"] == pytest.approx(0)
    assert long_state["margin_status"] == "OK"

    # A 12% drop pushes equity (₹2,000) below 10% maintenance margin (₹2,200) -> CALL
    stressed_long = paper.calculate_portfolio(
        5_000,
        [{"id": 1, "symbol": "SBIN", "side": "BUY", "quantity": 250,
          "fill_price": 100, "gross": 25_000, "charges": 0}],
        market_prices={"SBIN": 88},
        margin_multiplier=5.0,
    )
    assert stressed_long["equity"] == pytest.approx(2_000)
    assert stressed_long["maintenance_margin_required"] == pytest.approx(2_200)
    assert stressed_long["margin_status"] == "CALL"

    # Short ₹15,000 at 5x requires ₹3,000 margin, leaving ₹2,000 free margin (₹10,000 buying power)
    short_state = paper.calculate_portfolio(
        5_000,
        [{"id": 1, "symbol": "IDEA", "side": "SELL", "quantity": 150,
          "fill_price": 100, "gross": 15_000, "charges": 0}],
        market_prices={"IDEA": 100},
        margin_multiplier=5.0,
    )
    assert short_state["equity"] == pytest.approx(5_000)
    assert short_state["initial_margin_required"] == pytest.approx(3_000)
    assert short_state["available_cash"] == pytest.approx(2_000)
    assert short_state["buying_power"] == pytest.approx(10_000)
    assert short_state["margin_status"] == "OK"


def test_place_order_5x_intraday_margin_allows_up_to_5x_and_keeps_delivery_1x(tmp_path, monkeypatch):
    monkeypatch.setenv("PAPER_TRADING_DB_PATH", str(tmp_path / "paper.sqlite3"))
    paper.init_db()
    paper.create_account(100_000, fee_bps=0, slippage_bps=0, intraday_margin_multiplier=5.0)
    account = paper.get_account()
    assert account["intraday_margin_multiplier"] == pytest.approx(5.0)

    # Intraday Book Cap is ₹5,000 -> at 5x, statutory NSE levies leave room for 249 shares @ ₹100 (₹24,900 exposure)
    fill = paper.place_order("SBIN", "BUY", 249, 100, account, segment="INTRADAY")
    assert fill["quantity"] == 249

    # Even 1 extra share (250 -> ₹5,000 margin + statutory charges) exceeds ₹5,000 free margin
    with pytest.raises(ValueError, match="Insufficient free margin in the Intraday book at 5x"):
        paper.place_order("SBIN", "BUY", 1, 100, account, segment="INTRADAY")

    # Delivery stays 1x even when Intraday is 5x
    with pytest.raises(ValueError, match="1x cash"):
        paper.place_order("SBIN", "BUY", 10, 100, account, segment="DELIVERY", margin_multiplier=5.0)

    # Closing during a leveraged position is always permitted
    exit_fill = paper.place_order("SBIN", "SELL", 249, 90, account, segment="INTRADAY")
    assert exit_fill["quantity"] == 249


def test_place_order_5x_intraday_short_and_update_margin_multiplier(tmp_path, monkeypatch):
    monkeypatch.setenv("PAPER_TRADING_DB_PATH", str(tmp_path / "paper.sqlite3"))
    paper.init_db()
    paper.create_account(100_000, fee_bps=0, slippage_bps=0, intraday_margin_multiplier=1.0)

    paper.update_margin_multiplier(5.0)
    account = paper.get_account()
    assert account["intraday_margin_multiplier"] == pytest.approx(5.0)

    # Short ₹20,000 on ₹5,000 Intraday cap uses ₹4,000 margin, leaving ₹1,000 (₹5,000 buying power)
    short_fill = paper.place_order("IDEA", "SELL", 200, 100, account, segment="INTRADAY")
    assert short_fill["quantity"] == 200

    with pytest.raises(ValueError, match="Insufficient free margin"):
        paper.place_order("IDEA", "SELL", 60, 100, account, segment="INTRADAY")

    with pytest.raises(ValueError, match="between 1x and 5x"):
        paper.update_margin_multiplier(6.0)


def test_estimate_max_affordable_quantity_and_utilization_at_5x():
    max_buy_5x = paper.estimate_max_affordable_quantity(
        "BUY",
        available_cash=5_000.0,
        execution_price=100.0,
        segment="INTRADAY",
        fee_bps=10.0,
        slippage_bps=5.0,
        margin_multiplier=5.0,
    )
    assert 240 <= max_buy_5x <= 249

    max_short_5x = paper.estimate_max_affordable_quantity(
        "SELL",
        available_cash=5_000.0,
        execution_price=100.0,
        segment="INTRADAY",
        fee_bps=0.0,
        slippage_bps=0.0,
        margin_multiplier=5.0,
    )
    assert max_short_5x == 249

    # Covering 100 shorts (₹10,000 -> ₹2,000 margin) + ₹3,000 free margin = ₹5,000 -> 249 new longs (after statutory charges) = 349 total BUY
    cover_and_flip = paper.estimate_max_affordable_quantity(
        "BUY",
        available_cash=3_000.0,
        execution_price=100.0,
        segment="INTRADAY",
        fee_bps=0.0,
        slippage_bps=0.0,
        current_qty=-100,
        cash_fraction=1.0,
        margin_multiplier=5.0,
    )
    assert cover_and_flip == 349

    util = paper.calculate_margin_utilization(
        {
            "equity": 5_000.0,
            "long_market_value": 15_000.0,
            "short_liability": 0.0,
            "initial_margin_required": 3_000.0,
            "available_cash": 2_000.0,
            "margin_multiplier": 5.0,
        }
    )
    assert util["gross_exposure"] == pytest.approx(15_000.0)
    assert util["used_capital"] == pytest.approx(3_000.0)
    assert util["utilization_pct"] == pytest.approx(60.0)


def test_increase_and_decrease_book_cap_preserves_fills_and_guards_exposure(tmp_path, monkeypatch):
    monkeypatch.setenv("PAPER_TRADING_DB_PATH", str(tmp_path / "paper.sqlite3"))
    paper.init_db()
    paper.create_account(100_000, fee_bps=0, slippage_bps=0, intraday_margin_multiplier=5.0)
    account = paper.get_account()

    # Open ₹20,000 Intraday position (uses ₹4,000 margin out of ₹5,000 Book Cap)
    paper.place_order("SBIN", "BUY", 200, 100, account, segment="INTRADAY")

    # Increase Intraday Book Cap by +₹5,000 -> ₹10,000 (total capital rises to ₹105,000)
    caps = paper.adjust_book_capital("INTRADAY", 5_000)
    assert caps == {"INTRADAY": 10_000.0, "DELIVERY": 95_000.0, "LEGACY": 0.0}
    updated = paper.get_account()
    assert updated["initial_cash"] == pytest.approx(105_000.0)
    assert len(paper.list_fills(segment="INTRADAY")) == 1

    # Decrease Intraday Book Cap by -₹5,500 -> ₹4,500 (still covers ₹4,000 margin)
    caps = paper.adjust_book_capital("INTRADAY", -5_500)
    assert caps["INTRADAY"] == pytest.approx(4_500.0)
    assert paper.get_account()["initial_cash"] == pytest.approx(99_500.0)

    # Cannot decrease Intraday Book Cap below ₹4,000 required for open position
    with pytest.raises(ValueError, match="Cannot decrease Intraday book cap"):
        paper.update_book_capital("INTRADAY", 3_500)

    # Can independently decrease and increase Delivery Book Cap too
    caps = paper.update_book_capital("DELIVERY", 50_000)
    assert caps["DELIVERY"] == pytest.approx(50_000.0)
    assert paper.get_account()["initial_cash"] == pytest.approx(54_500.0)


def test_legacy_account_migration_adds_5x_intraday_margin_column(tmp_path, monkeypatch):
    import sqlite3

    db_path = tmp_path / "paper.sqlite3"
    monkeypatch.setenv("PAPER_TRADING_DB_PATH", str(db_path))
    with sqlite3.connect(db_path) as connection:
        connection.execute(
            """CREATE TABLE paper_account (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                initial_cash REAL NOT NULL,
                fee_bps REAL NOT NULL,
                slippage_bps REAL NOT NULL,
                created_at TEXT NOT NULL
            )"""
        )
        connection.execute(
            "INSERT INTO paper_account VALUES (1, 100000, 10, 5, '2026-11-03T09:00:00+05:30')"
        )
    account = paper.get_account()
    assert account["intraday_margin_multiplier"] == pytest.approx(5.0)
    assert paper._segment_margins_from_account(account) == {
        "INTRADAY": 5.0,
        "DELIVERY": 1.0,
        "LEGACY": 1.0,
    }
