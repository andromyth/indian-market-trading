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


def test_daily_history_consolidates_multi_day_trades_and_mark_to_market(tmp_path, monkeypatch):
    monkeypatch.setenv("PAPER_TRADING_DB_PATH", str(tmp_path / "paper.sqlite3"))
    day1_ts = "2026-11-28T10:15:00+05:30"
    day3_ts = "2026-11-30T14:20:00+05:30"
    monkeypatch.setattr(paper, "_now_ist", lambda: day1_ts)
    monkeypatch.setattr(paper, "_today_ist", lambda: "2026-11-28")
    paper.init_db()
    paper.create_account(100_000, fee_bps=0, slippage_bps=0, intraday_margin_multiplier=5.0)
    account = paper.get_account()

    paper.place_order("SBIN", "BUY", 50, 100, account, segment="INTRADAY")
    paper.place_order("SBIN", "SELL", 50, 104, account, segment="INTRADAY")
    paper.place_order("RELIANCE", "BUY", 10, 1000, account, segment="DELIVERY")

    day1_rows = paper.consolidate_daily_history(
        market_prices={"RELIANCE": 1020.0},
        as_of_date="2026-11-28",
        sync_drive=False,
    )
    assert [r["trading_date"] for r in day1_rows] == ["2026-11-28"]
    d1 = day1_rows[0]
    assert d1["valuation_source"] == "LIVE_MARK"
    assert d1["trades_count"] == 3
    assert d1["buy_count"] == 2
    assert d1["sell_count"] == 1
    assert d1["cumulative_realised_pnl"] == pytest.approx(200.0, abs=30.0)
    assert d1["unrealised_pnl"] > 0
    expected_d1_equity = d1["ending_equity"]
    expected_d1_total_pnl = d1["total_pnl"]

    # Day 2: no trades, only live quote fetch -> Day 1 LIVE_MARK must stay intact
    monkeypatch.setattr(paper, "_today_ist", lambda: "2026-11-29")
    paper.consolidate_daily_history(
        market_prices={"RELIANCE": 1050.0},
        as_of_date="2026-11-29",
        sync_drive=False,
    )
    combined_d2 = paper.get_daily_history("COMBINED", consolidate=False)
    by_date = {r["trading_date"]: r for r in combined_d2}
    assert by_date["2026-11-28"]["ending_equity"] == pytest.approx(expected_d1_equity)
    assert by_date["2026-11-29"]["trades_count"] == 0
    assert by_date["2026-11-29"]["opening_equity"] == pytest.approx(expected_d1_equity)
    assert by_date["2026-11-29"]["daily_pnl"] == pytest.approx(300.0)
    assert by_date["2026-11-29"]["total_pnl"] == pytest.approx(expected_d1_total_pnl + 300.0)

    # Day 3: sell RELIANCE @ 1040 -> close position and lock realised P&L
    monkeypatch.setattr(paper, "_now_ist", lambda: day3_ts)
    monkeypatch.setattr(paper, "_today_ist", lambda: "2026-11-30")
    paper.place_order("RELIANCE", "SELL", 10, 1040, account, segment="DELIVERY")
    paper.consolidate_daily_history(
        market_prices={"RELIANCE": 1040.0},
        as_of_date="2026-11-30",
        sync_drive=False,
    )
    combined_d3 = paper.get_daily_history("COMBINED", consolidate=False)
    by_date = {r["trading_date"]: r for r in combined_d3}
    assert by_date["2026-11-30"]["open_positions_count"] == 0
    assert by_date["2026-11-30"]["unrealised_pnl"] == pytest.approx(0.0)
    assert sum(r["daily_pnl"] for r in combined_d3) == pytest.approx(by_date["2026-11-30"]["total_pnl"])
    assert sum(r["daily_realised_pnl"] for r in combined_d3) == pytest.approx(
        by_date["2026-11-30"]["cumulative_realised_pnl"]
    )
    intraday_hist = paper.get_daily_history("INTRADAY", consolidate=False)
    delivery_hist = paper.get_daily_history("DELIVERY", consolidate=False)
    assert len(intraday_hist) == 3
    assert len(delivery_hist) == 3


def test_book_cap_adjustment_preserves_daily_pnl_and_updates_memory_json(tmp_path, monkeypatch):
    monkeypatch.setenv("PAPER_TRADING_DB_PATH", str(tmp_path / "paper.sqlite3"))
    paper.init_db()
    paper.create_account(100_000, fee_bps=0, slippage_bps=0)
    account = paper.get_account()
    paper.place_order("SBIN", "BUY", 10, 100, account, segment="INTRADAY")
    paper.place_order("SBIN", "SELL", 10, 110, account, segment="INTRADAY")

    before = paper.get_daily_history("COMBINED", consolidate=False)[0]
    paper.adjust_book_capital("INTRADAY", 5_000)
    after = paper.get_daily_history("COMBINED", consolidate=False)[0]

    assert after["starting_capital"] == pytest.approx(105_000.0)
    assert after["ending_equity"] == pytest.approx(before["ending_equity"] + 5_000.0)
    assert after["daily_pnl"] == pytest.approx(before["daily_pnl"])
    assert after["total_pnl"] == pytest.approx(before["total_pnl"])

    mem_path = tmp_path / "paper_memory.json"
    assert mem_path.exists()
    import json
    exported = json.loads(mem_path.read_text(encoding="utf-8"))
    assert exported["schema_version"] == paper.MEMORY_SCHEMA_VERSION
    assert len(exported["fills"]) == 2
    assert len(exported["daily_history"]) >= 4


def test_account_memory_restores_from_local_json_and_google_drive_after_sqlite_wipe(tmp_path, monkeypatch):
    db_path = tmp_path / "paper.sqlite3"
    mem_path = tmp_path / "paper_memory.json"
    monkeypatch.setenv("PAPER_TRADING_DB_PATH", str(db_path))

    # Fake Google Drive store in memory
    remote_files: dict[str, bytes] = {}
    import persistent_store

    class FakeDriveStore:
        root_id = "root"
        service = object()

        def _find_child(self, parent, name, mime_type=None):
            if mime_type == "application/vnd.google-apps.folder":
                return {"id": f"dir:{name}", "name": name}
            if name == "paper_trading_memory.json" and paper.REMOTE_MEMORY_PATH in remote_files:
                return {"id": "file:memory", "name": name}
            return None

        def upload_or_update(self, local_path, remote_relative_path, mime_type="application/json"):
            remote_files[remote_relative_path] = local_path.read_bytes()
            return {"status": "OK", "remote_path": remote_relative_path}

    def fake_download(service, file_id, destination, operation):
        destination.write_bytes(remote_files[paper.REMOTE_MEMORY_PATH])
        return destination

    monkeypatch.setattr(persistent_store, "GoogleDriveStore", FakeDriveStore)
    monkeypatch.setattr(persistent_store, "download_drive_file_with_retry", fake_download)
    monkeypatch.setattr(persistent_store, "gdrive_config", lambda: {"configured": True})

    paper.init_db()
    paper.create_account(100_000, fee_bps=0, slippage_bps=0)
    account = paper.get_account()
    paper.place_order("SBIN", "BUY", 10, 100, account, segment="INTRADAY")
    sync_out = paper.sync_account_memory(sync_drive=True)
    assert sync_out["persist"]["drive_synced"] is True
    assert paper.REMOTE_MEMORY_PATH in remote_files

    # Wipe SQLite only -> local JSON restores full memory
    db_path.unlink()
    restored_local = paper.get_account_memory(sync_drive=False)
    assert restored_local["account"]["initial_cash"] == pytest.approx(100_000.0)
    assert restored_local["fills_count"] == 1
    assert restored_local["days_recorded"] >= 1

    # Wipe BOTH SQLite and local JSON -> Google Drive restores full memory
    db_path.unlink()
    mem_path.unlink()
    hydrate_res = paper.hydrate_account_memory(force=True, sync_drive=True)
    assert hydrate_res["hydrated"] is True
    assert hydrate_res["source"] == "drive"
    restored_drive = paper.get_account_memory(hydrate=False, sync_drive=False)
    assert restored_drive["fills_count"] == 1
    assert restored_drive["daily_history"][0]["trades_count"] == 1


def test_reset_account_clears_history_and_blocks_stale_remote_resurrection(tmp_path, monkeypatch):
    monkeypatch.setenv("PAPER_TRADING_DB_PATH", str(tmp_path / "paper.sqlite3"))
    monkeypatch.setattr(paper, "_now_ist", lambda: "2026-12-01T10:00:00+05:30")
    paper.init_db()
    paper.create_account(100_000, fee_bps=0, slippage_bps=0)
    paper.place_order("SBIN", "BUY", 10, 100, paper.get_account(), segment="INTRADAY")
    old_snapshot = paper.export_account_memory()

    monkeypatch.setattr(paper, "_now_ist", lambda: "2026-12-02T09:15:00+05:30")
    paper.reset_account(50_000)

    assert paper.list_fills() == []
    history = paper.get_daily_history("COMBINED", consolidate=False)
    assert len(history) == 1
    assert history[0]["starting_capital"] == pytest.approx(50_000.0)
    assert history[0]["trades_count"] == 0

    res = paper.import_account_memory(old_snapshot, mode="merge_if_newer")
    assert res["imported"] is False
    assert res["reason"] == "LOCAL_RESET_NEWER"
    assert paper.list_fills() == []


def test_init_db_backfills_daily_history_for_legacy_sqlite_fills(tmp_path, monkeypatch):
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
            "INSERT INTO paper_account VALUES (1, 10000, 0, 0, '2026-11-01T09:00:00+05:30')"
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
                charges REAL NOT NULL
            )"""
        )
        connection.execute(
            """INSERT INTO paper_fills(
                timestamp_ist, symbol, side, quantity, reference_price, fill_price, gross, charges
            ) VALUES ('2026-11-02T10:00:00+05:30', 'SBIN', 'BUY', 5, 100, 100, 500, 0)"""
        )
        connection.execute(
            """INSERT INTO paper_fills(
                timestamp_ist, symbol, side, quantity, reference_price, fill_price, gross, charges
            ) VALUES ('2026-11-03T14:00:00+05:30', 'SBIN', 'SELL', 5, 120, 120, 600, 0)"""
        )

    paper.init_db()
    history = paper.get_daily_history("COMBINED", consolidate=False)
    dates = {row["trading_date"]: row for row in history}
    assert "2026-11-01" in dates
    assert "2026-11-02" in dates
    assert "2026-11-03" in dates
    assert dates["2026-11-03"]["cumulative_realised_pnl"] == pytest.approx(100.0)
    assert dates["2026-11-03"]["ending_equity"] == pytest.approx(10_100.0)


def test_execute_position_action_handles_square_off_reverse_exit_and_short_cover(tmp_path, monkeypatch):
    monkeypatch.setenv("PAPER_TRADING_DB_PATH", str(tmp_path / "paper.sqlite3"))
    paper.init_db()
    paper.create_account(100_000, fee_bps=0, slippage_bps=0, intraday_margin_multiplier=5.0)
    account = paper.get_account()

    # Open LONG 10 SBIN
    paper.place_order("SBIN", "BUY", 10, 100, account, segment="INTRADAY")
    fresh_sbin = {"symbol": "SBIN", "price": 110.0, "price_fresh": True, "source": "NSE", "quote_timestamp": "2026-12-02T14:00:00+05:30"}

    # 1. Reverse LONG 10 -> SHORT 10
    rev = paper.execute_position_action(
        "SBIN", 10, action="reverse", account=account, segment="INTRADAY", snapshot=fresh_sbin
    )
    assert rev["executed"] is True
    assert rev["side"] == "SELL"
    assert rev["quantity"] == 20
    state = paper.calculate_segmented_portfolio(
        account["initial_cash"], paper.list_fills(), segment_capitals=paper._segment_capitals_from_account(account)
    )
    assert state["segments"]["INTRADAY"]["positions"]["SBIN"]["quantity"] == -10

    # 2. Exit SHORT 10 (must BUY 10 to cover, not SELL 10!)
    exit_res = paper.execute_position_action(
        "SBIN", -10, action="exit", account=account, segment="INTRADAY",
        snapshot_loader=lambda sym, rev_id, intra: {"symbol": "SBIN", "price": 105.0, "price_fresh": True, "source": "NSE"},
    )
    assert exit_res["executed"] is True
    assert exit_res["side"] == "BUY"
    assert exit_res["quantity"] == 10
    state_after = paper.calculate_segmented_portfolio(
        account["initial_cash"], paper.list_fills(), segment_capitals=paper._segment_capitals_from_account(account)
    )
    assert "SBIN" not in state_after["segments"]["INTRADAY"]["positions"]

    # 3. Stale quote without override falls back to prefill metadata; allow_stale executes Square off
    paper.place_order("IDEA", "BUY", 5, 50, account, segment="INTRADAY")
    stale_idea = {"symbol": "IDEA", "price": 52.0, "price_fresh": False, "source": "YFINANCE"}
    prefill_only = paper.execute_position_action(
        "IDEA", 5, action="square_off", account=account, segment="INTRADAY", snapshot=stale_idea, allow_stale=False
    )
    assert prefill_only["executed"] is False
    assert prefill_only["side"] == "SELL"
    assert prefill_only["quantity"] == 5

    sq_stale = paper.execute_position_action(
        "IDEA", 5, action="square_off", account=account, segment="INTRADAY", snapshot=stale_idea, allow_stale=True
    )
    assert sq_stale["executed"] is True
    assert sq_stale["fill"]["fill_price"] == pytest.approx(52.0)


def test_delete_account_memory_wipes_local_and_drive_and_creates_fresh_account(tmp_path, monkeypatch):
    monkeypatch.setenv("PAPER_TRADING_DB_PATH", str(tmp_path / "paper.sqlite3"))

    import persistent_store

    remote_files: dict[str, bytes] = {}
    deleted_paths: list[str] = []

    class FakeDriveStore:
        root_id = "root"
        service = object()

        def delete_file(self, remote_relative_path, *, missing_ok=True):
            deleted_paths.append(remote_relative_path)
            existed = remote_files.pop(remote_relative_path, None) is not None
            return {
                "status": "OK" if existed else "MISSING",
                "remote_path": remote_relative_path,
            }

        def upload_or_update(self, local_path, remote_relative_path, mime_type="application/json"):
            remote_files[remote_relative_path] = local_path.read_bytes()
            return {"status": "OK", "remote_path": remote_relative_path}

    monkeypatch.setattr(persistent_store, "GoogleDriveStore", FakeDriveStore)
    monkeypatch.setattr(persistent_store, "gdrive_config", lambda: {"configured": True})

    paper.init_db()
    paper.create_account(100_000, fee_bps=0, slippage_bps=0)
    paper.place_order("SBIN", "BUY", 10, 100, paper.get_account(), segment="INTRADAY")
    paper.sync_account_memory(sync_drive=True)
    assert len(paper.list_fills()) == 1
    assert paper.REMOTE_MEMORY_PATH in remote_files

    result = paper.delete_account_memory(create_fresh=True, sync_drive=True)

    assert result["deleted"] is True
    assert result["created"] is True
    assert result["drive_deleted"] is True
    assert paper.REMOTE_MEMORY_PATH in deleted_paths

    # Fresh account: no fills, default capital, clean daily history, and a new
    # snapshot re-uploaded so every device converges on the empty account.
    assert paper.list_fills() == []
    account = paper.get_account()
    assert account["initial_cash"] == pytest.approx(paper.DEFAULT_CAPITAL)
    exported = paper.export_account_memory()
    assert exported["fills"] == []
    assert all(row["trades_count"] == 0 for row in exported["daily_history"])
    assert paper.REMOTE_MEMORY_PATH in remote_files


def test_delete_account_memory_can_remove_account_entirely(tmp_path, monkeypatch):
    monkeypatch.setenv("PAPER_TRADING_DB_PATH", str(tmp_path / "paper.sqlite3"))
    paper.init_db()
    paper.create_account(100_000)

    result = paper.delete_account_memory(create_fresh=False, sync_drive=False)

    assert result["created"] is False
    assert result["local_deleted"] is True
    assert paper.get_account(hydrate=False) is None
    assert not (tmp_path / "paper_memory.json").exists()


def test_google_drive_store_delete_file_is_idempotent():
    import persistent_store

    store = object.__new__(persistent_store.GoogleDriveStore)
    store.root_id = "root"
    store._write_service = None
    store.cfg = {"auth_method": "oauth"}

    deleted: list[str] = []

    class FakeFiles:
        def delete(self, **kwargs):
            deleted.append(kwargs["fileId"])

            class Request:
                def execute(self):
                    return {}

            return Request()

    class FakeService:
        def files(self):
            return FakeFiles()

    store.service = FakeService()
    store._find_child = lambda parent, name, mime_type=None, service=None: {"id": "file-1"}

    out = store.delete_file(paper.REMOTE_MEMORY_PATH)
    assert out["status"] == "OK"
    assert deleted == ["file-1"]

    store._find_child = lambda *args, **kwargs: None
    missing = store.delete_file(paper.REMOTE_MEMORY_PATH)
    assert missing["status"] == "MISSING"
    assert deleted == ["file-1"]


def test_render_paper_trading_displays_intraday_slot_prediction_table(tmp_path, monkeypatch):
    monkeypatch.setenv("PAPER_TRADING_DB_PATH", str(tmp_path / "paper.sqlite3"))
    paper.init_db()
    paper.create_account(100_000, fee_bps=10.0, slippage_bps=5.0)

    class _Ctx:
        def __init__(self, st_obj):
            self._st = st_obj

        def __enter__(self):
            return self._st

        def __exit__(self, *exc):
            return False

        def __getattr__(self, name):
            return getattr(self._st, name)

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
        def __init__(self, segment: str):
            self.session_state = {
                "paper_memory_hydrated": True,
                "paper_trading_segment": segment,
                "paper_symbol_input": "SBIN",
            }
            self.column_config = _ColumnConfig()
            self.dataframes = []
            self.charts = []
            self.warnings = []
            self.markdowns = []

        def markdown(self, msg, **kwargs):
            self.markdowns.append(str(msg))

        def info(self, *args, **kwargs):
            pass

        def warning(self, msg, *args, **kwargs):
            self.warnings.append(str(msg))

        def error(self, *args, **kwargs):
            pass

        def success(self, *args, **kwargs):
            pass

        def caption(self, *args, **kwargs):
            pass

        def divider(self):
            pass

        def stop(self):
            pass

        def rerun(self):
            pass

        def metric(self, *args, **kwargs):
            pass

        def button(self, *args, **kwargs):
            return False

        def checkbox(self, *args, **kwargs):
            return False

        def form_submit_button(self, *args, **kwargs):
            return False

        def download_button(self, *args, **kwargs):
            return False

        def number_input(self, label, value=0.0, min_value=0.0, key=None, **kwargs):
            if key and key in self.session_state:
                return self.session_state[key]
            return value if value is not None else min_value

        def text_input(self, label, key=None, **kwargs):
            return self.session_state.get(key, "SBIN") if key else "SBIN"

        def selectbox(self, label, options, index=0, key=None, **kwargs):
            if key and key in self.session_state and self.session_state[key] in options:
                return self.session_state[key]
            return options[index] if options else ""

        def radio(self, label, options, key=None, **kwargs):
            if key and key in self.session_state and self.session_state[key] in options:
                return self.session_state[key]
            return options[0]

        def segmented_control(self, label, options, default=None, key=None, **kwargs):
            if key and key in self.session_state and self.session_state[key] in options:
                return self.session_state[key]
            return default if default is not None else options[0]

        def columns(self, spec, **kwargs):
            count = spec if isinstance(spec, int) else len(spec)
            return [_Ctx(self) for _ in range(count)]

        def container(self, **kwargs):
            return _Ctx(self)

        def form(self, *args, **kwargs):
            return _Ctx(self)

        def popover(self, *args, **kwargs):
            return _Ctx(self)

        def expander(self, *args, **kwargs):
            return _Ctx(self)

        def tabs(self, labels):
            return [_Ctx(self) for _ in labels]

        def altair_chart(self, chart, **kwargs):
            self.charts.append(chart)

        def dataframe(self, df, **kwargs):
            self.dataframes.append(df)

    snapshot_payload = {
        "symbol": "SBIN",
        "price": 825.50,
        "price_fresh": True,
        "source": "INDSTOCKS",
        "quote_timestamp": "2026-12-07T11:25:00+05:30",
        "prediction_ready": True,
        "prediction": {
            "signal": "BUY",
            "probability_up": 0.63,
            "expected_return": 0.007,
            "minutes_to_close": 245,
            "model_version": "v2",
        },
    }
    slot_calls: list[tuple[str, int]] = []

    def _fake_slot_loader(sym: str, rev: int):
        slot_calls.append((sym, rev))
        return {
            "status": "OK",
            "session_date": "2026-12-07",
            "slots": [
                {
                    "slot_label": "11:20 IST",
                    "horizon_minutes": 250,
                    "actual_price": 824.0,
                    "prediction": {
                        "signal": "BUY",
                        "probability_up": 0.61,
                        "expected_return": 0.006,
                        "reference_price": 824.0,
                        "predicted_price": 828.94,
                        "prediction_status": "PREDICTED",
                    },
                },
                {
                    "slot_label": "11:25 IST",
                    "horizon_minutes": 245,
                    "actual_price": 825.5,
                    "forecast_from_label": "11:20 IST",
                    "forecast_prediction": {
                        "signal": "BUY",
                        "probability_up": 0.63,
                        "expected_return": 0.007,
                        "reference_price": 825.5,
                        "predicted_price": 831.28,
                    },
                },
            ],
            "forecast_meta": {"status": "OK", "model_family": "pooled_horizon_v2", "model_version": "v2", "gate": "PASS"},
        }

    # 1. INTRADAY renders the 5-minute session-slots table and chart under the same logic.
    fake_st_intraday = _FakeSt("INTRADAY")
    monkeypatch.setattr(paper, "st", fake_st_intraday)
    import ui_charts
    monkeypatch.setattr(ui_charts, "st", fake_st_intraday)

    paper.render_paper_trading(
        lambda sym, rev, intra: snapshot_payload,
        available_symbols=["SBIN", "RELIANCE"],
        intraday_slot_prediction_loader=_fake_slot_loader,
    )
    assert slot_calls == [("SBIN", 0)]
    assert any("5-Minute Session Slots · SBIN (2026-12-07)" in m for m in fake_st_intraday.markdowns)
    assert len(fake_st_intraday.charts) >= 1
    assert any(
        isinstance(df, pd.DataFrame) and "Slot (IST)" in df.columns and len(df) == 2
        for df in fake_st_intraday.dataframes
    )

    # 2. DELIVERY does not invoke the intraday slot prediction loader.
    slot_calls.clear()
    fake_st_delivery = _FakeSt("DELIVERY")
    monkeypatch.setattr(paper, "st", fake_st_delivery)
    monkeypatch.setattr(ui_charts, "st", fake_st_delivery)

    paper.render_paper_trading(
        lambda sym, rev, intra: snapshot_payload,
        delivery_prediction_loader=lambda sym, rev: {"status": "UNAVAILABLE", "reason": "No data"},
        available_symbols=["SBIN", "RELIANCE"],
        intraday_slot_prediction_loader=_fake_slot_loader,
    )
    assert slot_calls == []

    # 3. Loader exceptions surface as a warning without breaking the desk.
    fake_st_err = _FakeSt("INTRADAY")
    monkeypatch.setattr(paper, "st", fake_st_err)
    monkeypatch.setattr(ui_charts, "st", fake_st_err)

    def _boom_loader(sym: str, rev: int):
        raise RuntimeError("drive timeout")

    paper.render_paper_trading(
        lambda sym, rev, intra: snapshot_payload,
        available_symbols=["SBIN"],
        intraday_slot_prediction_loader=_boom_loader,
    )
    assert any("Per-slot predictions unavailable (ERROR)" in w and "drive timeout" in w for w in fake_st_err.warnings)

    # 4. DELIVERY shows the 7-day table even when the basket signal takes over
    #    the prediction status (the status used to hide the table entirely).
    fake_st_d7 = _FakeSt("DELIVERY")
    monkeypatch.setattr(paper, "st", fake_st_d7)
    monkeypatch.setattr(ui_charts, "st", fake_st_d7)
    d7_payload = {
        "status": "CALCULATED",
        "anchor_close": 800.0,
        "as_of_date": "2026-12-05",
        "model": "7-session daily OHLC model",
        "validation_status": "BASELINE_EDGE_ON_CHRONOLOGICAL_HOLDOUT",
        "target_sessions": [f"2026-12-{day:02d}" for day in range(7, 14)],
        "forecasts": [
            {
                "horizon": h,
                "open": 801.0 + h,
                "high": 805.0 + h,
                "low": 799.0 + h,
                "close": 802.0 + h,
                "probability_up": 0.55,
                "mean_mae_skill_vs_median": 0.02,
            }
            for h in range(1, 8)
        ],
    }
    paper.render_paper_trading(
        lambda sym, rev, intra: snapshot_payload,
        delivery_prediction_loader=lambda sym, rev: d7_payload,
        available_symbols=["SBIN", "RELIANCE"],
    )
    assert any("7-Day Forecast · SBIN" in m for m in fake_st_d7.markdowns)
    assert any(
        isinstance(df, pd.DataFrame) and "P(up)" in df.columns and len(df) == 7
        for df in fake_st_d7.dataframes
    )


def test_build_delivery_forecast_rows_for_seven_session_table():
    payload = {
        "anchor_close": 100.0,
        "target_sessions": [f"2026-12-{day:02d}" for day in range(14, 21)],
        "forecasts": [
            {
                "horizon": h,
                "open": 100.0 + h,
                "high": 102.0 + h,
                "low": 99.0 + h,
                "close": 101.0 + h,
                "probability_up": 0.50 + h / 100.0,
                "mean_mae_skill_vs_median": 0.01 * h,
            }
            for h in range(1, 8)
        ],
    }

    rows = paper.build_delivery_forecast_rows(payload)

    assert len(rows) == 7
    assert [row["Horizon"] for row in rows] == [f"+{h}d" for h in range(1, 8)]
    assert set(rows[0]) == {
        "Horizon", "Session", "Open", "High", "Low", "Close",
        "Move vs Spot", "P(up)", "Skill",
    }
    assert rows[0]["Session"] == "Mon, 14 Dec"
    assert rows[0]["Close"] == 102.0
    assert rows[0]["Move vs Spot"] == pytest.approx(2.0)
    assert rows[0]["P(up)"] == pytest.approx(51.0)
    assert rows[0]["Skill"] == pytest.approx(1.0)
    assert paper.build_delivery_forecast_rows({}) == []


def test_friction_entry_filter_computes_break_even_and_blocks_insufficient_edge(tmp_path, monkeypatch):
    friction = paper.estimate_round_trip_friction_bps(
        "INTRADAY", turnover=20_000.0, brokerage_bps=10.0, slippage_bps=5.0
    )
    assert 35.0 <= friction["total_friction_bps"] <= 38.0
    assert 0.0035 <= friction["break_even_return"] <= 0.0038

    blocked_eval = paper.evaluate_friction_entry_filter(
        0.0010, side="BUY", segment="INTRADAY", turnover=20_000.0, brokerage_bps=10.0, slippage_bps=5.0
    )
    assert blocked_eval["passed"] is False

    passed_eval = paper.evaluate_friction_entry_filter(
        -0.0050, side="SELL", segment="INTRADAY", turnover=20_000.0, brokerage_bps=10.0, slippage_bps=5.0
    )
    assert passed_eval["passed"] is True
    assert passed_eval["net_expected_return"] > 0.0

    monkeypatch.setenv("PAPER_TRADING_DB_PATH", str(tmp_path / "paper_friction.sqlite3"))
    paper.init_db()
    paper.create_account(100_000.0, fee_bps=10.0, slippage_bps=5.0)
    account = paper.get_account()

    with pytest.raises(ValueError, match="friction filter"):
        paper.place_order(
            "BPCL",
            "BUY",
            10,
            300.0,
            account,
            segment="INTRADAY",
            prediction={"signal": "BUY", "expected_return": 0.0010},
            enforce_friction_filter=True,
        )

    fill = paper.place_order(
        "BPCL",
        "BUY",
        10,
        300.0,
        account,
        segment="INTRADAY",
        prediction={"signal": "BUY", "expected_return": 0.0050},
        enforce_friction_filter=True,
        quote_timestamp="2026-12-08T14:35:00+05:30",
        bar_completed=True,
    )
    assert fill["symbol"] == "BPCL"
    assert fill["quote_timestamp"] == "2026-12-08T14:35:00+05:30"
    assert fill["bar_completed"] is True

    strict_3x = paper.evaluate_friction_entry_filter(
        0.0050, side="BUY", segment="INTRADAY", turnover=20_000.0, cost_multiplier=3.0
    )
    assert strict_3x["passed"] is False
    assert strict_3x["required_return"] > 0.010


def test_render_paper_trading_exposes_wipe_memory_controls_and_preserves_feedback(tmp_path, monkeypatch):
    monkeypatch.setenv("PAPER_TRADING_DB_PATH", str(tmp_path / "paper_wipe_ui.sqlite3"))
    monkeypatch.setenv("PAPER_TRADING_MEMORY_PATH", str(tmp_path / "paper_wipe_ui.json"))
    monkeypatch.setenv("PAPER_TRADING_DRIVE_SYNC", "0")
    paper.init_db()
    paper.create_account(100_000.0, fee_bps=10.0, slippage_bps=5.0)

    class _Ctx:
        def __init__(self, st_obj):
            self._st = st_obj

        def __enter__(self):
            return self._st

        def __exit__(self, *exc):
            return False

        def __getattr__(self, name):
            return getattr(self._st, name)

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
        def __init__(self, trigger_top_wipe: bool = False):
            self.session_state = {
                "paper_memory_hydrated": True,
                "paper_trading_segment": "DELIVERY",
                "paper_symbol_input": "SBIN",
                "paper_top_wipe_mode": "Leave uninitialized (setup wizard)",
                "paper_top_wipe_confirm": trigger_top_wipe,
            }
            self.column_config = _ColumnConfig()
            self.popovers = []
            self.buttons = []
            self.warnings = []
            self.successes = []
            self.infos = []
            self.trigger_top_wipe = trigger_top_wipe

        def markdown(self, *args, **kwargs):
            pass

        def info(self, msg, *args, **kwargs):
            self.infos.append(str(msg))

        def warning(self, msg, *args, **kwargs):
            self.warnings.append(str(msg))

        def error(self, *args, **kwargs):
            pass

        def success(self, msg, *args, **kwargs):
            self.successes.append(str(msg))

        def caption(self, *args, **kwargs):
            pass

        def divider(self):
            pass

        def stop(self):
            pass

        def rerun(self, **kwargs):
            pass

        def metric(self, *args, **kwargs):
            pass

        def button(self, label, key=None, **kwargs):
            self.buttons.append((label, key))
            return bool(self.trigger_top_wipe and key == "paper_top_wipe_btn")

        def checkbox(self, label, key=None, **kwargs):
            return bool(key and self.session_state.get(key, False))

        def form_submit_button(self, *args, **kwargs):
            return False

        def download_button(self, *args, **kwargs):
            return False

        def number_input(self, label, value=0.0, min_value=0.0, key=None, **kwargs):
            if key and key in self.session_state:
                return self.session_state[key]
            return value if value is not None else min_value

        def text_input(self, label, key=None, **kwargs):
            return self.session_state.get(key, "SBIN") if key else "SBIN"

        def selectbox(self, label, options, index=0, key=None, **kwargs):
            return options[index] if options else ""

        def radio(self, label, options, key=None, **kwargs):
            if key and key in self.session_state and self.session_state[key] in options:
                return self.session_state[key]
            return options[0]

        def segmented_control(self, label, options, default=None, key=None, **kwargs):
            if key and key in self.session_state and self.session_state[key] in options:
                return self.session_state[key]
            return default if default is not None else options[0]

        def columns(self, spec, **kwargs):
            count = spec if isinstance(spec, int) else len(spec)
            return [_Ctx(self) for _ in range(count)]

        def container(self, **kwargs):
            return _Ctx(self)

        def form(self, *args, **kwargs):
            return _Ctx(self)

        def popover(self, label, **kwargs):
            self.popovers.append(str(label))
            return _Ctx(self)

        def expander(self, *args, **kwargs):
            return _Ctx(self)

        def tabs(self, labels):
            return [_Ctx(self) for _ in labels]

        def altair_chart(self, *args, **kwargs):
            pass

        def dataframe(self, *args, **kwargs):
            pass

    snapshot_payload = {
        "symbol": "SBIN",
        "price": 825.50,
        "price_fresh": True,
        "source": "INDSTOCKS",
        "quote_timestamp": "2026-12-07T11:25:00+05:30",
    }

    fake_st = _FakeSt(trigger_top_wipe=False)
    monkeypatch.setattr(paper, "st", fake_st)
    import ui_charts
    monkeypatch.setattr(ui_charts, "st", fake_st)

    paper.render_paper_trading(
        lambda sym, rev, intra: snapshot_payload,
        delivery_prediction_loader=lambda sym, rev: {"status": "UNAVAILABLE", "reason": "No data"},
        available_symbols=["SBIN"],
    )
    assert any("Wipe Memory" in p for p in fake_st.popovers)
    button_keys = {k for _, k in fake_st.buttons}
    assert {"paper_top_wipe_btn", "paper_delete_memory_btn", "paper_settings_wipe_btn"} <= button_keys

    # Clicking the top Wipe Memory button with Leave uninitialized removes the account
    # and keeps the feedback banner visible on the setup-wizard render.
    wipe_st = _FakeSt(trigger_top_wipe=True)
    monkeypatch.setattr(paper, "st", wipe_st)
    monkeypatch.setattr(ui_charts, "st", wipe_st)
    paper.render_paper_trading(
        lambda sym, rev, intra: snapshot_payload,
        delivery_prediction_loader=lambda sym, rev: {"status": "UNAVAILABLE", "reason": "No data"},
        available_symbols=["SBIN"],
    )
    assert paper.get_account(hydrate=False) is None
    saved_feedback = wipe_st.session_state.get("paper_desk_feedback")
    assert saved_feedback is not None

    rerun_st = _FakeSt(trigger_top_wipe=False)
    rerun_st.session_state["paper_desk_feedback"] = saved_feedback
    monkeypatch.setattr(paper, "st", rerun_st)
    paper.render_paper_trading(
        lambda sym, rev, intra: snapshot_payload,
        delivery_prediction_loader=lambda sym, rev: {"status": "UNAVAILABLE", "reason": "No data"},
        available_symbols=["SBIN"],
    )
    assert any("Local paper memory wiped" in w for w in rerun_st.warnings)
    assert any("Create a virtual trading account" in i for i in rerun_st.infos)


def test_google_drive_store_delete_file_trashes_on_403():
    import persistent_store

    store = object.__new__(persistent_store.GoogleDriveStore)
    store.root_id = "root"
    store._write_service = None
    store.cfg = {"auth_method": "service_account"}

    trashed: list[tuple[str, dict]] = []

    class FakeFiles:
        def delete(self, **kwargs):
            class Request:
                def execute(self):
                    raise RuntimeError(
                        "<HttpError 403 when requesting files/file-1 returned "
                        '"The user does not have sufficient permissions for this file." '
                        "insufficientFilePermissions>"
                    )

            return Request()

        def update(self, **kwargs):
            trashed.append((kwargs["fileId"], kwargs["body"]))

            class Request:
                def execute(self):
                    return {"id": kwargs["fileId"], "trashed": True}

            return Request()

    class FakeService:
        def files(self):
            return FakeFiles()

    store.service = FakeService()
    store._find_child = lambda parent, name, mime_type=None, service=None: {"id": "file-1"}

    out = store.delete_file(paper.REMOTE_MEMORY_PATH)
    assert out["status"] == "OK"
    assert trashed == [("file-1", {"trashed": True})]


def test_delete_account_memory_falls_back_to_tombstone_overwrite_on_403(tmp_path, monkeypatch):
    import json
    import persistent_store

    monkeypatch.setenv("PAPER_TRADING_DB_PATH", str(tmp_path / "paper.sqlite3"))
    monkeypatch.setenv("PAPER_TRADING_MEMORY_PATH", str(tmp_path / "paper_mem.json"))

    remote_files: dict[str, bytes] = {}

    class EditorOnlyDriveStore:
        root_id = "root"
        service = object()

        def _find_child(self, parent, name, mime_type=None, service=None):
            if mime_type == "application/vnd.google-apps.folder":
                return {"id": f"dir-{name}"}
            if paper.REMOTE_MEMORY_PATH in remote_files:
                return {"id": "11F8twPjMuS0UySkOSlEmXAQ7LdzP65Ys"}
            return None

        def delete_file(self, remote_relative_path, *, missing_ok=True):
            raise RuntimeError(
                "<HttpError 403 when requesting files/11F8twPjMuS0UySkOSlEmXAQ7LdzP65Ys "
                'returned "The user does not have sufficient permissions for this file." '
                "insufficientFilePermissions>"
            )

        def upload_or_update(self, local_path, remote_relative_path, mime_type="application/json"):
            remote_files[remote_relative_path] = local_path.read_bytes()
            return {"status": "OK", "remote_path": remote_relative_path}

    monkeypatch.setattr(persistent_store, "GoogleDriveStore", EditorOnlyDriveStore)
    monkeypatch.setattr(persistent_store, "gdrive_config", lambda: {"configured": True})
    monkeypatch.setattr(
        paper,
        "_download_drive_memory_payload",
        lambda: (json.loads(remote_files[paper.REMOTE_MEMORY_PATH].decode("utf-8")), None)
        if paper.REMOTE_MEMORY_PATH in remote_files
        else (None, None),
    )

    paper.init_db()
    paper.create_account(100_000, fee_bps=0, slippage_bps=0)
    paper.place_order("SBIN", "BUY", 10, 100, paper.get_account(), segment="INTRADAY")
    paper.sync_account_memory(sync_drive=True)
    assert paper.REMOTE_MEMORY_PATH in remote_files

    # 1. Leave uninitialized: overwrites remote file with wiped tombstone on 403.
    res_uninit = paper.delete_account_memory(create_fresh=False, sync_drive=True)
    assert res_uninit["drive_deleted"] is True
    assert res_uninit["drive_wipe_method"] == "overwritten_tombstone"
    assert res_uninit["drive_error"] is None
    tombstone = json.loads(remote_files[paper.REMOTE_MEMORY_PATH].decode("utf-8"))
    assert tombstone["wiped"] is True
    assert tombstone["account"] is None

    # Re-hydrating must NOT resurrect the deleted account from Drive.
    hydrated = paper.hydrate_account_memory(force=True, sync_drive=True)
    assert hydrated["hydrated"] is False
    assert paper.get_account(hydrate=False) is None

    # 2. Restart fresh: overwrites remote file with clean fresh account on 403.
    res_fresh = paper.delete_account_memory(create_fresh=True, initial_cash=250_000.0, sync_drive=True)
    assert res_fresh["drive_deleted"] is True
    assert res_fresh["drive_error"] is None
    fresh_remote = json.loads(remote_files[paper.REMOTE_MEMORY_PATH].decode("utf-8"))
    assert fresh_remote["account"]["initial_cash"] == pytest.approx(250_000.0)
    assert fresh_remote["fills"] == []


def test_dispatch_wipe_memory_workflow_and_ui_controls(tmp_path, monkeypatch):
    import requests

    monkeypatch.delenv("GITHUB_PAT", raising=False)
    monkeypatch.delenv("GH_TOKEN", raising=False)
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    monkeypatch.setattr(paper.st, "secrets", {}, raising=False)

    ok_missing, msg_missing = paper.dispatch_wipe_memory_workflow()
    assert ok_missing is False
    assert "GitHub PAT not configured" in msg_missing

    captured: list[dict] = []

    class _Resp:
        def __init__(self, status_code: int, text: str = ""):
            self.status_code = status_code
            self.text = text

    def _fake_post(url, headers=None, json=None, timeout=30):
        captured.append({"url": url, "headers": headers, "json": json, "timeout": timeout})
        return _Resp(204)

    monkeypatch.setattr(requests, "post", _fake_post)
    ok_sent, url_sent = paper.dispatch_wipe_memory_workflow(
        restart_fresh=False,
        delivery_capital_inr=5_000_000.0,
        reset_basket_state=True,
        github_token="ghp_test_token",
        repo="andromyth/indian-market-trading",
    )
    assert ok_sent is True
    assert url_sent == "https://github.com/andromyth/indian-market-trading/actions/workflows/wipe_paper_trading_memory.yml"
    assert len(captured) == 1
    assert captured[0]["json"] == {
        "ref": "main",
        "inputs": {
            "confirm_phrase": "WIPE",
            "restart_mode": "leave_uninitialized",
            "delivery_capital_inr": "5000000",
            "reset_basket_state": "true",
        },
    }

    # Verify UI renders the GitHub Wipe Workflow buttons and triggers dispatch cleanly
    monkeypatch.setenv("PAPER_TRADING_DB_PATH", str(tmp_path / "paper_gh_ui.sqlite3"))
    monkeypatch.setenv("PAPER_TRADING_DRIVE_SYNC", "0")
    paper.init_db()
    paper.create_account(100_000.0)

    class _Ctx:
        def __init__(self, st_obj):
            self._st = st_obj

        def __enter__(self):
            return self._st

        def __exit__(self, *exc):
            return False

        def __getattr__(self, name):
            return getattr(self._st, name)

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
        secrets = {}

        def __init__(self):
            self.session_state = {
                "paper_memory_hydrated": True,
                "paper_trading_segment": "DELIVERY",
                "paper_symbol_input": "SBIN",
                "paper_top_wipe_gh_mode": "Restart fresh with Delivery capital",
                "paper_top_wipe_gh_delivery_cap": 10_000_000.0,
                "paper_top_wipe_gh_reset_basket": False,
                "paper_top_wipe_gh_pat": "ghp_ui_token",
                "paper_top_wipe_gh_confirm": True,
            }
            self.column_config = _ColumnConfig()
            self.buttons = []

        def markdown(self, *args, **kwargs):
            pass

        def info(self, *args, **kwargs):
            pass

        def warning(self, *args, **kwargs):
            pass

        def error(self, *args, **kwargs):
            pass

        def success(self, *args, **kwargs):
            pass

        def caption(self, *args, **kwargs):
            pass

        def divider(self):
            pass

        def stop(self):
            pass

        def rerun(self, **kwargs):
            pass

        def metric(self, *args, **kwargs):
            pass

        def button(self, label, key=None, **kwargs):
            self.buttons.append((label, key))
            return key == "paper_top_wipe_gh_btn"

        def checkbox(self, label, key=None, value=False, **kwargs):
            if key and key in self.session_state:
                return bool(self.session_state[key])
            return bool(value)

        def form_submit_button(self, *args, **kwargs):
            return False

        def download_button(self, *args, **kwargs):
            return False

        def number_input(self, label, value=0.0, min_value=0.0, key=None, **kwargs):
            if key and key in self.session_state:
                return self.session_state[key]
            return value if value is not None else min_value

        def text_input(self, label, value="", key=None, **kwargs):
            if key and key in self.session_state:
                return self.session_state[key]
            return value

        def selectbox(self, label, options, index=0, key=None, **kwargs):
            return options[index] if options else ""

        def radio(self, label, options, index=0, key=None, **kwargs):
            if key and key in self.session_state and self.session_state[key] in options:
                return self.session_state[key]
            return options[index]

        def segmented_control(self, label, options, default=None, key=None, **kwargs):
            if key and key in self.session_state and self.session_state[key] in options:
                return self.session_state[key]
            return default if default is not None else options[0]

        def columns(self, spec, **kwargs):
            count = spec if isinstance(spec, int) else len(spec)
            return [_Ctx(self) for _ in range(count)]

        def container(self, **kwargs):
            return _Ctx(self)

        def form(self, *args, **kwargs):
            return _Ctx(self)

        def popover(self, *args, **kwargs):
            return _Ctx(self)

        def expander(self, *args, **kwargs):
            return _Ctx(self)

        def tabs(self, labels):
            return [_Ctx(self) for _ in labels]

        def altair_chart(self, *args, **kwargs):
            pass

        def dataframe(self, *args, **kwargs):
            pass

    fake_st = _FakeSt()
    monkeypatch.setattr(paper, "st", fake_st)
    import ui_charts
    monkeypatch.setattr(ui_charts, "st", fake_st)

    paper.render_paper_trading(
        lambda sym, rev, intra: {"symbol": "SBIN", "price": 825.50, "price_fresh": True, "source": "INDSTOCKS"},
        delivery_prediction_loader=lambda sym, rev: {"status": "UNAVAILABLE", "reason": "No data"},
        available_symbols=["SBIN"],
    )
    button_keys = {k for _, k in fake_st.buttons}
    assert {"paper_top_wipe_gh_btn", "paper_delete_memory_gh_btn", "paper_settings_wipe_gh_btn"} <= button_keys
    assert len(captured) == 2
    assert captured[1]["headers"]["Authorization"] == "Bearer ghp_ui_token"
    assert fake_st.session_state["paper_desk_feedback"][0] == "success"
