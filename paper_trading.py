"""Long/short NSE cash-equity paper trading, isolated from broker execution.

The ledger records simulated fills in SQLite. It never submits broker orders.
"""
from __future__ import annotations

import html
import math
import os
import re
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import streamlit as st

from ui_charts import (
    build_delivery_candlestick_forecast_chart,
    build_intraday_price_chart,
    build_portfolio_allocation_chart,
    build_realised_equity_curve_chart,
    render_probability_gauge_html,
)

IST = ZoneInfo("Asia/Kolkata")
DEFAULT_CAPITAL = 100_000.0
DEFAULT_FEE_BPS = 10.0
DEFAULT_SLIPPAGE_BPS = 5.0
DEFAULT_INTRADAY_ALLOCATION = 5_000.0
# NSE cash-market rates currently in force (2026).
NSE_TRANSACTION_CHARGE_RATE = 0.000030699
NSE_IPFT_CHARGE_RATE = 0.000000001
SEBI_TURNOVER_FEE_RATE = 0.000001
GST_RATE = 0.18
# Illustrative simulator assumptions; these are not exchange or broker margin rates.
INITIAL_SHORT_MARGIN_RATE = 1.50
MAINTENANCE_SHORT_MARGIN_RATE = 0.30
DEFAULT_INTRADAY_MARGIN_MULTIPLIER = 5.0
MAX_INTRADAY_MARGIN_MULTIPLIER = 5.0
INTRADAY_MARGIN_OPTIONS = (1.0, 2.0, 3.0, 4.0, 5.0)
TRADING_SEGMENTS = ("INTRADAY", "DELIVERY", "LEGACY")
BOOK_CAP_COLUMNS = {
    "INTRADAY": "intraday_initial_cash",
    "DELIVERY": "delivery_initial_cash",
    "LEGACY": "legacy_initial_cash",
}


def _database_path() -> Path:
    configured = os.getenv("PAPER_TRADING_DB_PATH", "").strip()
    path = Path(configured) if configured else Path(__file__).resolve().parent / "data" / "paper_trading.sqlite3"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _connect() -> sqlite3.Connection:
    connection = sqlite3.connect(str(_database_path()), timeout=20)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


@contextmanager
def _connection():
    connection = _connect()
    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def _now_ist() -> str:
    return datetime.now(IST).isoformat(timespec="seconds")


def _money(value: float) -> float:
    """Round a rupee amount to paise using financial half-up rounding."""
    return float(Decimal(str(value)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def calculate_trade_charges(
    segment: str,
    side: str,
    turnover: float,
    brokerage_bps: float,
) -> dict[str, float | str]:
    """Estimate Indian NSE cash-equity charges for a single executed side.

    Per-fill paise rounding is a simulator estimate; broker/exchange contract
    note aggregation may differ by a few paise. Brokerage is configurable.
    """
    selected_segment = str(segment).strip().upper()
    direction = str(side).strip().upper()
    amount = float(turnover)
    brokerage_rate = float(brokerage_bps)
    if selected_segment not in {"INTRADAY", "DELIVERY"}:
        raise ValueError("Charges can only be estimated for INTRADAY or DELIVERY.")
    if direction not in {"BUY", "SELL"}:
        raise ValueError("Side must be BUY or SELL.")
    if not math.isfinite(amount) or amount < 0:
        raise ValueError("Turnover must be a finite non-negative amount.")
    if not math.isfinite(brokerage_rate) or not 0 <= brokerage_rate <= 500:
        raise ValueError("Brokerage rate must be between 0 and 500 bps.")

    brokerage = _money(amount * brokerage_rate / 10_000.0)
    if selected_segment == "INTRADAY":
        stt = _money(amount * 0.00025) if direction == "SELL" else 0.0
        stamp_duty = _money(amount * 0.00003) if direction == "BUY" else 0.0
    else:
        stt = _money(amount * 0.001)
        stamp_duty = _money(amount * 0.00015) if direction == "BUY" else 0.0

    exchange_charges = _money(amount * NSE_TRANSACTION_CHARGE_RATE)
    sebi_charges = _money(amount * SEBI_TURNOVER_FEE_RATE)
    ipft_charges = _money(amount * NSE_IPFT_CHARGE_RATE)
    gst = _money((brokerage + exchange_charges + sebi_charges + ipft_charges) * GST_RATE)
    total = _money(
        brokerage + stt + stamp_duty + exchange_charges
        + sebi_charges + ipft_charges + gst
    )
    return {
        "brokerage": brokerage,
        "stt": stt,
        "stamp_duty": stamp_duty,
        "exchange_charges": exchange_charges,
        "sebi_charges": sebi_charges,
        "ipft_charges": ipft_charges,
        "gst": gst,
        "total_charges": total,
        "charge_model_version": "NSE_CASH_EQUITY_2026",
    }


def normalize_symbol(value: str) -> str:
    """Return a bare NSE symbol; the simulator intentionally excludes indices."""
    symbol = str(value or "").strip().upper()
    for suffix in (".NS", ".BO"):
        if symbol.endswith(suffix):
            symbol = symbol[:-len(suffix)]
    if not symbol or len(symbol) > 30 or not re.fullmatch(r"[A-Z0-9&._-]+", symbol):
        raise ValueError("Enter a valid NSE cash-equity symbol, for example SBIN or RELIANCE.")
    if symbol.startswith("^"):
        raise ValueError("Index instruments cannot be traded in this cash-equity simulator.")
    return symbol


def init_db() -> None:
    with _connection() as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS paper_account (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                initial_cash REAL NOT NULL,
                fee_bps REAL NOT NULL,
                slippage_bps REAL NOT NULL,
                created_at TEXT NOT NULL,
                intraday_initial_cash REAL NOT NULL DEFAULT 0,
                delivery_initial_cash REAL NOT NULL DEFAULT 0,
                legacy_initial_cash REAL NOT NULL DEFAULT 0,
                intraday_margin_multiplier REAL NOT NULL DEFAULT 5.0
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS paper_fills (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp_ist TEXT NOT NULL,
                symbol TEXT NOT NULL,
                segment TEXT NOT NULL DEFAULT 'LEGACY',
                side TEXT NOT NULL CHECK (side IN ('BUY', 'SELL')),
                quantity INTEGER NOT NULL CHECK (quantity > 0),
                reference_price REAL NOT NULL,
                fill_price REAL NOT NULL,
                gross REAL NOT NULL,
                charges REAL NOT NULL,
                brokerage REAL,
                stt REAL,
                stamp_duty REAL,
                exchange_charges REAL,
                sebi_charges REAL,
                ipft_charges REAL,
                gst REAL,
                charge_model_version TEXT,
                source TEXT NOT NULL DEFAULT '',
                quote_timestamp TEXT NOT NULL DEFAULT '',
                prediction_signal TEXT NOT NULL DEFAULT '',
                prediction_probability_up REAL,
                prediction_expected_return REAL,
                prediction_model_version TEXT NOT NULL DEFAULT '',
                prediction_decision_timestamp TEXT NOT NULL DEFAULT '',
                prediction_horizon_min INTEGER
            )
            """
        )
        # Existing fills have no strategy classification. Preserve them in an
        # explicit LEGACY bucket instead of guessing Intraday or Delivery.
        columns = {
            str(row["name"])
            for row in connection.execute("PRAGMA table_info(paper_fills)").fetchall()
        }
        if "segment" not in columns:
            connection.execute(
                "ALTER TABLE paper_fills ADD COLUMN segment TEXT NOT NULL DEFAULT 'LEGACY'"
            )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_paper_fills_symbol_id ON paper_fills(symbol, id)"
        )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_paper_fills_segment_id ON paper_fills(segment, id)"
        )

        account_columns = {
            str(row["name"])
            for row in connection.execute("PRAGMA table_info(paper_account)").fetchall()
        }
        added_allocations = False
        for column in ("intraday_initial_cash", "delivery_initial_cash", "legacy_initial_cash"):
            if column not in account_columns:
                connection.execute(
                    f"ALTER TABLE paper_account ADD COLUMN {column} REAL NOT NULL DEFAULT 0"
                )
                added_allocations = True
        if added_allocations:
            account = connection.execute(
                "SELECT initial_cash FROM paper_account WHERE id = 1"
            ).fetchone()
            if account:
                total_capital = float(account["initial_cash"])
                has_legacy_fills = connection.execute(
                    "SELECT 1 FROM paper_fills WHERE segment = 'LEGACY' LIMIT 1"
                ).fetchone() is not None
                intraday_capital = min(DEFAULT_INTRADAY_ALLOCATION, total_capital)
                residual_capital = total_capital - intraday_capital
                if has_legacy_fills:
                    delivery_capital = 0.0
                    legacy_capital = residual_capital
                else:
                    delivery_capital = residual_capital
                    legacy_capital = 0.0
                connection.execute(
                    """
                    UPDATE paper_account
                    SET intraday_initial_cash = ?,
                        delivery_initial_cash = ?,
                        legacy_initial_cash = ?
                    WHERE id = 1
                    """,
                    (intraday_capital, delivery_capital, legacy_capital),
                )
        if "intraday_margin_multiplier" not in account_columns:
            connection.execute(
                "ALTER TABLE paper_account ADD COLUMN intraday_margin_multiplier REAL NOT NULL DEFAULT 5.0"
            )

        fill_columns = {
            str(row["name"])
            for row in connection.execute("PRAGMA table_info(paper_fills)").fetchall()
        }
        charge_columns = {
            "brokerage": "REAL",
            "stt": "REAL",
            "stamp_duty": "REAL",
            "exchange_charges": "REAL",
            "sebi_charges": "REAL",
            "ipft_charges": "REAL",
            "gst": "REAL",
            "charge_model_version": "TEXT",
        }
        for column, definition in charge_columns.items():
            if column not in fill_columns:
                connection.execute(
                    f"ALTER TABLE paper_fills ADD COLUMN {column} {definition}"
                )

        old_charge_rows = connection.execute(
            """
            SELECT id, segment, side, gross, charges
            FROM paper_fills
            WHERE charge_model_version IS NULL
            ORDER BY id
            """
        ).fetchall()
        for row in old_charge_rows:
            segment = str(row["segment"] or "LEGACY").upper()
            if segment in {"INTRADAY", "DELIVERY"}:
                # Preserve historic estimate as brokerage, then add statutory
                # levies that the previous one-rate model omitted.
                brokerage = _money(max(0.0, float(row["charges"])) )
                statutory = calculate_trade_charges(
                    segment, str(row["side"]), float(row["gross"]), 0.0
                )
                exchange = float(statutory["exchange_charges"])
                sebi = float(statutory["sebi_charges"])
                ipft = float(statutory["ipft_charges"])
                gst = _money((brokerage + exchange + sebi + ipft) * GST_RATE)
                stt = float(statutory["stt"])
                stamp_duty = float(statutory["stamp_duty"])
                total = _money(
                    brokerage + stt + stamp_duty + exchange + sebi + ipft + gst
                )
                connection.execute(
                    """
                    UPDATE paper_fills
                    SET brokerage = ?, stt = ?, stamp_duty = ?,
                        exchange_charges = ?, sebi_charges = ?,
                        ipft_charges = ?, gst = ?, charges = ?,
                        charge_model_version = 'NSE_CASH_EQUITY_2026_MIGRATED'
                    WHERE id = ?
                    """,
                    (
                        brokerage, stt, stamp_duty, exchange, sebi,
                        ipft, gst, total, int(row["id"]),
                    ),
                )
            else:
                connection.execute(
                    """
                    UPDATE paper_fills
                    SET charge_model_version = 'LEGACY_UNITEMIZED'
                    WHERE id = ?
                    """,
                    (int(row["id"]),),
                )


def get_account() -> dict | None:
    init_db()
    with _connection() as connection:
        row = connection.execute("SELECT * FROM paper_account WHERE id = 1").fetchone()
    return dict(row) if row else None


def _segment_capitals_from_account(account: dict) -> dict[str, float]:
    total = float(account["initial_cash"])
    values = {
        "INTRADAY": float(account.get("intraday_initial_cash", min(DEFAULT_INTRADAY_ALLOCATION, total))),
        "DELIVERY": float(account.get("delivery_initial_cash", max(0.0, total - DEFAULT_INTRADAY_ALLOCATION))),
        "LEGACY": float(account.get("legacy_initial_cash", 0.0)),
    }
    if any(not math.isfinite(value) or value < 0 for value in values.values()):
        raise ValueError("Paper account contains an invalid strategy cash allocation.")
    if abs(sum(values.values()) - total) > 0.01:
        raise ValueError("Strategy cash allocations must equal total starting capital.")
    return values


def _validate_margin_multiplier(value: float) -> float:
    multiplier = float(value)
    if (
        not math.isfinite(multiplier)
        or multiplier < 1.0
        or multiplier > MAX_INTRADAY_MARGIN_MULTIPLIER
    ):
        raise ValueError(
            f"Margin multiplier must be between 1x and {MAX_INTRADAY_MARGIN_MULTIPLIER:g}x."
        )
    return multiplier


def _segment_margins_from_account(account: dict) -> dict[str, float]:
    raw_intraday = account.get("intraday_margin_multiplier", 1.0)
    intraday_margin = _validate_margin_multiplier(
        1.0 if raw_intraday is None else float(raw_intraday)
    )
    return {
        "INTRADAY": intraday_margin,
        "DELIVERY": 1.0,
        "LEGACY": 1.0,
    }


def create_account(
    initial_cash: float,
    fee_bps: float = DEFAULT_FEE_BPS,
    slippage_bps: float = DEFAULT_SLIPPAGE_BPS,
    intraday_margin_multiplier: float = 1.0,
) -> None:
    values = (float(initial_cash), float(fee_bps), float(slippage_bps))
    if not all(math.isfinite(x) for x in values):
        raise ValueError("Account settings must be finite numbers.")
    if values[0] <= 0 or values[1] < 0 or values[2] < 0 or values[1] > 500 or values[2] > 500:
        raise ValueError("Capital must be positive; fee and slippage must be between 0 and 500 bps.")
    leverage = _validate_margin_multiplier(intraday_margin_multiplier)
    intraday_capital = min(DEFAULT_INTRADAY_ALLOCATION, values[0])
    delivery_capital = values[0] - intraday_capital
    init_db()
    with _connection() as connection:
        connection.execute(
            """
            INSERT INTO paper_account(
                id, initial_cash, fee_bps, slippage_bps, created_at,
                intraday_initial_cash, delivery_initial_cash, legacy_initial_cash,
                intraday_margin_multiplier
            )
            VALUES (1, ?, ?, ?, ?, ?, ?, 0, ?)
            """,
            (*values, _now_ist(), intraday_capital, delivery_capital, leverage),
        )


def update_margin_multiplier(intraday_margin_multiplier: float) -> float:
    """Persist the Intraday margin leverage multiplier (1x to 5x)."""
    leverage = _validate_margin_multiplier(intraday_margin_multiplier)
    init_db()
    with _connection() as connection:
        cursor = connection.execute(
            "UPDATE paper_account SET intraday_margin_multiplier = ? WHERE id = 1",
            (leverage,),
        )
        if cursor.rowcount != 1:
            raise RuntimeError("Paper account is not initialized.")
    return leverage


def update_book_capital(
    segment: str,
    new_capital: float,
    market_prices: dict[str, float] | None = None,
) -> dict[str, float]:
    """Set a single book's cap directly and adjust total account capital accordingly.

    Preserves all fill history. Decreases that would push the book into an
    unfunded margin deficit or margin call are rejected.
    """
    selected_segment = str(segment or "").strip().upper()
    if selected_segment not in BOOK_CAP_COLUMNS:
        raise ValueError("Segment must be INTRADAY, DELIVERY or LEGACY.")
    raw_target = float(new_capital)
    if not math.isfinite(raw_target) or raw_target < 0:
        raise ValueError("Book cap must be a finite, non-negative rupee amount.")
    target = _money(raw_target)

    init_db()
    with _connection() as connection:
        connection.execute("BEGIN IMMEDIATE")
        account_row = connection.execute(
            "SELECT * FROM paper_account WHERE id = 1"
        ).fetchone()
        if not account_row:
            raise RuntimeError("Paper account is not initialized.")
        account = dict(account_row)
        capitals = _segment_capitals_from_account(account)
        margins = _segment_margins_from_account(account)

        updated = dict(capitals)
        updated[selected_segment] = target
        new_total = _money(sum(updated.values()))
        if new_total <= 0:
            raise ValueError("Total virtual capital across all books must remain positive.")

        if target < capitals[selected_segment]:
            book_fills = [
                dict(row)
                for row in connection.execute(
                    "SELECT * FROM paper_fills WHERE segment = ? ORDER BY id",
                    (selected_segment,),
                ).fetchall()
            ]
            projected = calculate_portfolio(
                target,
                book_fills,
                market_prices=market_prices,
                margin_multiplier=margins[selected_segment],
            )
            if projected["available_cash"] < -0.005 or projected["margin_status"] == "CALL":
                shortfall = max(
                    -float(projected["available_cash"]),
                    -float(projected["margin_excess"]),
                    0.0,
                )
                min_required = _money(target + shortfall)
                raise ValueError(
                    f"Cannot decrease {selected_segment.title()} book cap to ₹{target:,.2f}: "
                    f"open exposure or realised losses require at least ₹{min_required:,.2f}."
                )

        connection.execute(
            """
            UPDATE paper_account
            SET initial_cash = ?,
                intraday_initial_cash = ?,
                delivery_initial_cash = ?,
                legacy_initial_cash = ?
            WHERE id = 1
            """,
            (
                new_total,
                updated["INTRADAY"],
                updated["DELIVERY"],
                updated["LEGACY"],
            ),
        )
    return updated


def adjust_book_capital(
    segment: str,
    delta: float,
    market_prices: dict[str, float] | None = None,
) -> dict[str, float]:
    """Increase or decrease a book's cap by delta rupees without erasing fills."""
    change = float(delta)
    if not math.isfinite(change):
        raise ValueError("Book cap adjustment must be a finite rupee amount.")
    selected_segment = str(segment or "").strip().upper()
    if selected_segment not in BOOK_CAP_COLUMNS:
        raise ValueError("Segment must be INTRADAY, DELIVERY or LEGACY.")
    account = get_account()
    if not account:
        raise RuntimeError("Paper account is not initialized.")
    current_cap = _segment_capitals_from_account(account)[selected_segment]
    target = _money(current_cap + change)
    if target < 0:
        raise ValueError(
            f"Cannot decrease {selected_segment.title()} book cap by ₹{abs(change):,.2f} "
            f"below ₹0.00 (current cap: ₹{current_cap:,.2f})."
        )
    return update_book_capital(selected_segment, target, market_prices=market_prices)


def update_segment_capital_allocations(
    intraday_initial_cash: float,
    delivery_initial_cash: float,
    legacy_initial_cash: float = 0.0,
) -> None:
    values = tuple(float(value) for value in (
        intraday_initial_cash, delivery_initial_cash, legacy_initial_cash
    ))
    if not all(math.isfinite(value) and value >= 0 for value in values):
        raise ValueError("Strategy allocations must be finite, non-negative amounts.")
    with _connection() as connection:
        account = connection.execute(
            "SELECT initial_cash FROM paper_account WHERE id = 1"
        ).fetchone()
        if not account:
            raise RuntimeError("Paper account is not initialized.")
        total = float(account["initial_cash"])
        if abs(sum(values) - total) > 0.01:
            raise ValueError(
                f"Allocations must total ₹{total:,.2f}; supplied total is ₹{sum(values):,.2f}."
            )
        connection.execute(
            """
            UPDATE paper_account
            SET intraday_initial_cash = ?, delivery_initial_cash = ?,
                legacy_initial_cash = ?
            WHERE id = 1
            """,
            values,
        )


def update_cost_settings(fee_bps: float, slippage_bps: float) -> None:
    fee, slippage = float(fee_bps), float(slippage_bps)
    if not math.isfinite(fee) or not math.isfinite(slippage) or not (0 <= fee <= 500) or not (0 <= slippage <= 500):
        raise ValueError("Fee and slippage must be between 0 and 500 bps.")
    with _connection() as connection:
        cursor = connection.execute(
            "UPDATE paper_account SET fee_bps = ?, slippage_bps = ? WHERE id = 1",
            (fee, slippage),
        )
        if cursor.rowcount != 1:
            raise RuntimeError("Paper account is not initialized.")


def reset_account(
    initial_cash: float,
    intraday_margin_multiplier: float | None = None,
) -> None:
    capital = float(initial_cash)
    if not math.isfinite(capital) or capital <= 0:
        raise ValueError("Starting capital must be a positive finite amount.")
    with _connection() as connection:
        account = connection.execute(
            "SELECT fee_bps, slippage_bps, intraday_margin_multiplier FROM paper_account WHERE id = 1"
        ).fetchone()
        if not account:
            raise RuntimeError("Paper account is not initialized.")
        leverage = (
            _validate_margin_multiplier(intraday_margin_multiplier)
            if intraday_margin_multiplier is not None
            else _validate_margin_multiplier(float(account["intraday_margin_multiplier"] or 1.0))
        )
        connection.execute("DELETE FROM paper_fills")
        intraday_capital = min(DEFAULT_INTRADAY_ALLOCATION, capital)
        delivery_capital = capital - intraday_capital
        connection.execute(
            """
            UPDATE paper_account
            SET initial_cash = ?, created_at = ?,
                intraday_initial_cash = ?, delivery_initial_cash = ?,
                legacy_initial_cash = 0,
                intraday_margin_multiplier = ?
            WHERE id = 1
            """,
            (capital, _now_ist(), intraday_capital, delivery_capital, leverage),
        )


def list_fills(limit: int | None = None, segment: str | None = None) -> list[dict]:
    init_db()
    query = "SELECT * FROM paper_fills"
    params: list = []
    if segment is not None:
        normalized_segment = str(segment).strip().upper()
        if normalized_segment not in TRADING_SEGMENTS:
            raise ValueError("Segment must be INTRADAY, DELIVERY or LEGACY.")
        query += " WHERE segment = ?"
        params.append(normalized_segment)
    query += " ORDER BY id DESC"
    if limit is not None:
        query += " LIMIT ?"
        params.append(max(1, int(limit)))
    with _connection() as connection:
        rows = connection.execute(query, tuple(params)).fetchall()
    return [dict(row) for row in rows]


def calculate_portfolio(
    initial_cash: float,
    fills: list[dict],
    market_prices: dict[str, float] | None = None,
    margin_multiplier: float = 1.0,
) -> dict:
    """Rebuild a netted long/short portfolio from immutable BUY/SELL fills.

    BUY covers an existing short before opening a long. SELL closes an existing
    long before opening a short. Entry charges are capitalised into position
    basis; exit charges reduce realised P&L. At 1x, longs are 100% cash-funded
    and shorts reserve INITIAL_SHORT_MARGIN_RATE against cash; at >1x (e.g. 5x
    Groww intraday margin), both long and short exposure require 1/margin_multiplier
    of gross exposure against book equity.
    """
    leverage = _validate_margin_multiplier(margin_multiplier)
    cash = float(initial_cash)
    positions: dict[str, dict[str, float]] = {}
    realised = 0.0

    for fill in sorted(fills, key=lambda item: int(item.get("id", 0))):
        symbol = normalize_symbol(fill["symbol"])
        side = str(fill["side"]).strip().upper()
        quantity = int(fill["quantity"])
        fill_price = float(fill["fill_price"])
        gross = float(fill.get("gross", quantity * fill_price))
        charges = float(fill.get("charges", 0.0))
        if (
            quantity <= 0
            or not all(math.isfinite(x) for x in (fill_price, gross, charges))
            or fill_price <= 0
            or gross < 0
            or charges < 0
            or side not in {"BUY", "SELL"}
        ):
            raise ValueError("Paper fill ledger contains invalid trade or numeric values.")

        position = positions.setdefault(symbol, {"quantity": 0, "cost_basis": 0.0})
        signed_qty = int(position["quantity"])
        basis = float(position["cost_basis"])
        unit_gross = gross / quantity
        fee_per_share = charges / quantity
        remaining = quantity

        if side == "BUY":
            cash -= gross + charges
            # First cover any short shares. Short basis is net sale proceeds
            # after the entry fee, so closing P&L includes both sides' charges.
            if signed_qty < 0:
                covered = min(remaining, -signed_qty)
                short_basis_per_share = basis / (-signed_qty)
                realised += (
                    short_basis_per_share - unit_gross - fee_per_share
                ) * covered
                basis -= short_basis_per_share * covered
                signed_qty += covered
                remaining -= covered
            # Any excess BUY opens or adds to a long position.
            if remaining:
                signed_qty += remaining
                basis += (unit_gross + fee_per_share) * remaining

        else:  # SELL
            cash += gross - charges
            # First close any existing long shares.
            if signed_qty > 0:
                closed = min(remaining, signed_qty)
                long_basis_per_share = basis / signed_qty
                realised += (
                    unit_gross - fee_per_share - long_basis_per_share
                ) * closed
                basis -= long_basis_per_share * closed
                signed_qty -= closed
                remaining -= closed
            # Any excess SELL opens or adds to a short position. Proceeds are
            # net of the entry fee and form the short position's cover basis.
            if remaining:
                signed_qty -= remaining
                basis += (unit_gross - fee_per_share) * remaining

        if signed_qty == 0:
            basis = 0.0
        position["quantity"] = signed_qty
        position["cost_basis"] = max(0.0, basis)

    open_positions: dict[str, dict[str, float | int | str]] = {}
    long_market_value = 0.0
    short_liability = 0.0
    unrealised = 0.0
    market_prices = market_prices or {}

    for symbol, values in positions.items():
        quantity = int(values["quantity"])
        if quantity == 0:
            continue
        basis = float(values["cost_basis"])
        units = abs(quantity)
        average_cost = basis / units
        mark = _finite_or_none(market_prices.get(symbol))
        if mark is None or mark <= 0:
            mark = average_cost
        position_value = units * mark
        position_pnl = (
            (mark - average_cost) * units
            if quantity > 0
            else (average_cost - mark) * units
        )
        unrealised += position_pnl
        if quantity > 0:
            long_market_value += position_value
            side_name = "LONG"
        else:
            short_liability += position_value
            side_name = "SHORT"
        open_positions[symbol] = {
            "side": side_name,
            "quantity": quantity,
            "cost_basis": _money(basis),
            "average_cost": average_cost,
            "mark_price": mark,
            "market_value": position_value,
            "unrealised_pnl": position_pnl,
        }

    equity = cash + long_market_value - short_liability
    gross_exposure = long_market_value + short_liability
    if leverage > 1.0:
        margin_rate = 1.0 / leverage
        maintenance_rate = 0.5 * margin_rate
        initial_margin = gross_exposure * margin_rate
        maintenance_margin = gross_exposure * maintenance_rate
        available_cash = equity - initial_margin
        buying_power = max(0.0, available_cash) * leverage
        in_margin_call = gross_exposure > 0 and (equity - maintenance_margin) < -0.005
    else:
        initial_margin = short_liability * INITIAL_SHORT_MARGIN_RATE
        maintenance_margin = short_liability * MAINTENANCE_SHORT_MARGIN_RATE
        available_cash = cash - initial_margin
        buying_power = max(0.0, available_cash)
        in_margin_call = short_liability > 0 and (equity - maintenance_margin) < -0.005
    margin_excess = equity - maintenance_margin
    return {
        "starting_capital": float(initial_cash),
        "cash": cash,
        "positions": open_positions,
        "realised_pnl": realised,
        "unrealised_pnl": unrealised,
        "long_market_value": long_market_value,
        "short_liability": short_liability,
        "equity": equity,
        "initial_margin_required": initial_margin,
        "maintenance_margin_required": maintenance_margin,
        "available_cash": available_cash,
        "buying_power": buying_power,
        "margin_multiplier": leverage,
        "margin_excess": margin_excess,
        "margin_status": "CALL" if in_margin_call else "OK",
    }


def calculate_segmented_portfolio(
    initial_cash: float,
    fills: list[dict],
    market_prices: dict[str, float] | None = None,
    segment_capitals: dict[str, float] | None = None,
    segment_margins: dict[str, float] | None = None,
) -> dict:
    """Calculate isolated books and aggregate their cash and equity.

    If segment_capitals is supplied, each book starts with its own allocation.
    Omitting it retains compatibility with previous callers.
    """
    grouped: dict[str, list[dict]] = {name: [] for name in TRADING_SEGMENTS}
    for fill in fills:
        segment = str(fill.get("segment") or "LEGACY").strip().upper()
        if segment not in TRADING_SEGMENTS:
            segment = "LEGACY"
        grouped[segment].append(fill)

    capital_map: dict[str, float] | None = None
    if segment_capitals is not None:
        capital_map = {
            name: float(segment_capitals.get(name, 0.0))
            for name in TRADING_SEGMENTS
        }
        if any(not math.isfinite(value) or value < 0 for value in capital_map.values()):
            raise ValueError("Strategy allocations must be finite, non-negative amounts.")
        if abs(sum(capital_map.values()) - float(initial_cash)) > 0.01:
            raise ValueError("Strategy allocations must equal total starting capital.")

    margin_map = {
        name: _validate_margin_multiplier(float((segment_margins or {}).get(name, 1.0)))
        for name in TRADING_SEGMENTS
    }
    segment_states = {
        name: calculate_portfolio(
            capital_map[name] if capital_map is not None else 0.0,
            rows,
            market_prices=market_prices,
            margin_multiplier=margin_map[name],
        )
        for name, rows in grouped.items()
    }
    starting_capital = (
        sum(capital_map.values()) if capital_map is not None else float(initial_cash)
    )
    cash = (
        sum(state["cash"] for state in segment_states.values())
        if capital_map is not None
        else starting_capital + sum(state["cash"] for state in segment_states.values())
    )
    long_market_value = sum(state["long_market_value"] for state in segment_states.values())
    short_liability = sum(state["short_liability"] for state in segment_states.values())
    realised = sum(state["realised_pnl"] for state in segment_states.values())
    unrealised = sum(state["unrealised_pnl"] for state in segment_states.values())
    initial_margin = sum(state["initial_margin_required"] for state in segment_states.values())
    maintenance_margin = sum(state["maintenance_margin_required"] for state in segment_states.values())
    equity = cash + long_market_value - short_liability
    available_cash = (
        sum(state["available_cash"] for state in segment_states.values())
        if capital_map is not None
        else starting_capital + sum(state["available_cash"] for state in segment_states.values())
    )
    buying_power = (
        sum(state["buying_power"] for state in segment_states.values())
        if capital_map is not None
        else max(0.0, available_cash)
    )
    margin_excess = equity - maintenance_margin
    in_call = any(state["margin_status"] == "CALL" for state in segment_states.values())
    return {
        "starting_capital": round(starting_capital, 2),
        "cash": _money(cash),
        "segments": segment_states,
        "realised_pnl": _money(realised),
        "unrealised_pnl": _money(unrealised),
        "long_market_value": _money(long_market_value),
        "short_liability": _money(short_liability),
        "equity": _money(equity),
        "initial_margin_required": _money(initial_margin),
        "maintenance_margin_required": _money(maintenance_margin),
        "available_cash": _money(available_cash),
        "buying_power": _money(buying_power),
        "margin_excess": _money(margin_excess),
        "margin_status": "CALL" if in_call else "OK",
    }


def place_order(
    symbol: str,
    side: str,
    quantity: int,
    reference_price: float,
    account: dict,
    *,
    source: str = "",
    quote_timestamp: str = "",
    prediction: dict | None = None,
    market_prices: dict[str, float] | None = None,
    segment: str = "DELIVERY",
    margin_multiplier: float | None = None,
) -> dict:
    """Create a simulated fill in the selected strategy book."""
    root = normalize_symbol(symbol)
    selected_segment = str(segment).strip().upper()
    if selected_segment not in {"INTRADAY", "DELIVERY"}:
        raise ValueError("New fills must belong to INTRADAY or DELIVERY.")
    if margin_multiplier is not None:
        explicit_margin = _validate_margin_multiplier(margin_multiplier)
        if selected_segment == "DELIVERY" and explicit_margin > 1.0:
            raise ValueError("Leverage >1x is available for INTRADAY orders only; DELIVERY uses 1x cash.")
    else:
        explicit_margin = None
    direction = str(side).strip().upper()
    if direction not in {"BUY", "SELL"}:
        raise ValueError("Side must be BUY or SELL.")
    if isinstance(quantity, bool) or int(quantity) != quantity or int(quantity) <= 0 or int(quantity) > 1_000_000:
        raise ValueError("Quantity must be a whole number between 1 and 1,000,000.")
    qty = int(quantity)
    reference = float(reference_price)
    if not math.isfinite(reference) or reference <= 0:
        raise ValueError("Reference price must be a positive finite number.")

    fee_bps = float(account["fee_bps"])
    slippage_bps = float(account["slippage_bps"])
    if not all(math.isfinite(x) and 0 <= x <= 500 for x in (fee_bps, slippage_bps)):
        raise ValueError("Invalid account fee or slippage settings.")
    impact = slippage_bps / 10_000.0
    fill_price = _money(reference * (1.0 + impact if direction == "BUY" else 1.0 - impact))
    gross = _money(qty * fill_price)
    charge_breakdown = calculate_trade_charges(
        selected_segment, direction, gross, fee_bps
    )
    charges = float(charge_breakdown["total_charges"])

    connection = _connect()
    try:
        connection.execute("BEGIN IMMEDIATE")
        current_account = connection.execute("SELECT * FROM paper_account WHERE id = 1").fetchone()
        if not current_account:
            raise RuntimeError("Paper account is not initialized.")
        fills = [
            dict(row) for row in connection.execute("SELECT * FROM paper_fills ORDER BY id").fetchall()
        ]
        initial_cash = float(current_account["initial_cash"])
        segment_capitals = _segment_capitals_from_account(dict(current_account))
        segment_margins = _segment_margins_from_account(dict(current_account))
        if explicit_margin is not None:
            segment_margins[selected_segment] = explicit_margin
        active_leverage = segment_margins[selected_segment]
        mark_prices = dict(market_prices or {})
        mark_prices[root] = fill_price
        before = calculate_segmented_portfolio(
            initial_cash, fills, market_prices=mark_prices,
            segment_capitals=segment_capitals,
            segment_margins=segment_margins,
        )
        before_book = before["segments"][selected_segment]
        before_qty = int(before_book["positions"].get(root, {}).get("quantity", 0))

        model = prediction or {}
        candidate = {
            "id": max((int(item.get("id", 0)) for item in fills), default=0) + 1,
            "symbol": root,
            "segment": selected_segment,
            "side": direction,
            "quantity": qty,
            "fill_price": fill_price,
            "gross": gross,
            "charges": charges,
        }
        after = calculate_segmented_portfolio(
            initial_cash,
            fills + [candidate],
            market_prices=mark_prices,
            segment_capitals=segment_capitals,
            segment_margins=segment_margins,
        )
        after_book = after["segments"][selected_segment]
        after_qty = int(after_book["positions"].get(root, {}).get("quantity", 0))
        increased_long = max(after_qty, 0) > max(before_qty, 0)
        increased_short = max(-after_qty, 0) > max(-before_qty, 0)

        # Existing positions can always be reduced or closed, including during
        # a margin call. New long or short exposure must fit available margin/cash.
        if (increased_long or increased_short) and after_book["available_cash"] < -0.005:
            if active_leverage > 1.0:
                raise ValueError(
                    f"Insufficient free margin in the {selected_segment.title()} book at {active_leverage:g}x leverage. "
                    f"Book equity: ₹{after_book['equity']:,.2f}; "
                    f"required margin: ₹{after_book['initial_margin_required']:,.2f}; "
                    f"free margin: ₹{after_book['available_cash']:,.2f}."
                )
            raise ValueError(
                f"Insufficient free cash in the {selected_segment.title()} book after "
                "reserving initial short margin. "
                f"Book cash: ₹{after_book['cash']:,.2f}; "
                f"required reserve: ₹{after_book['initial_margin_required']:,.2f}; "
                f"free cash: ₹{after_book['available_cash']:,.2f}."
            )
        if (increased_short or (active_leverage > 1.0 and increased_long)) and after_book["margin_excess"] < -0.005:
            raise ValueError(
                f"Order rejected: projected {selected_segment.title()} equity "
                "would fall below its maintenance-margin requirement by "
                f"₹{abs(after_book['margin_excess']):,.2f}."
            )

        cursor = connection.execute(
            """
            INSERT INTO paper_fills(
                timestamp_ist, symbol, segment, side, quantity, reference_price, fill_price,
                gross, charges, brokerage, stt, stamp_duty, exchange_charges,
                sebi_charges, ipft_charges, gst, charge_model_version,
                source, quote_timestamp, prediction_signal,
                prediction_probability_up, prediction_expected_return,
                prediction_model_version, prediction_decision_timestamp,
                prediction_horizon_min
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                _now_ist(), root, selected_segment, direction, qty, reference,
                fill_price, gross, charges,
                float(charge_breakdown["brokerage"]),
                float(charge_breakdown["stt"]),
                float(charge_breakdown["stamp_duty"]),
                float(charge_breakdown["exchange_charges"]),
                float(charge_breakdown["sebi_charges"]),
                float(charge_breakdown["ipft_charges"]),
                float(charge_breakdown["gst"]),
                str(charge_breakdown["charge_model_version"]),
                str(source or ""), str(quote_timestamp or ""),
                str(model.get("signal") or ""),
                _finite_or_none(model.get("probability_up")),
                _finite_or_none(model.get("expected_return")),
                str(model.get("model_version") or ""),
                str(model.get("decision_timestamp") or ""),
                _int_or_none(model.get("horizon_min")),
            ),
        )
        row = connection.execute("SELECT * FROM paper_fills WHERE id = ?", (cursor.lastrowid,)).fetchone()
        connection.commit()
        return dict(row)
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def _finite_or_none(value):
    try:
        number = float(value)
        return number if math.isfinite(number) else None
    except (TypeError, ValueError):
        return None


def _int_or_none(value):
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _session_close_prediction(snapshot: dict) -> tuple[dict, str, str]:
    """Read the stored same-session 15:30 prediction; never run a second model."""
    snapshot = snapshot or {}
    prediction = dict(snapshot.get("prediction") or {})
    status = "READY" if snapshot.get("prediction_ready") else "NOT READY"
    reason = snapshot.get("prediction_freshness_reason") or (
        "A fresh completed stock bar and fresh benchmark context are required "
        "for the session-close model."
    )
    return prediction, status, reason


def _format_timestamp(value: str):
    if not value:
        return "—"
    try:
        return pd.Timestamp(value).strftime("%d %b %Y, %H:%M:%S")
    except Exception:
        return str(value)


def _fetch_live_market_marks(
    fills: list[dict],
    selected_snapshot: dict,
    snapshot_loader,
    refresh_revision: int,
) -> dict[str, float]:
    """Fetch one usable mark per symbol held across all strategy books."""
    symbols: list[str] = []
    grouped: dict[str, list[dict]] = {name: [] for name in TRADING_SEGMENTS}
    for fill in fills:
        segment = str(fill.get("segment") or "LEGACY").upper()
        if segment not in TRADING_SEGMENTS:
            segment = "LEGACY"
        grouped[segment].append(fill)
    for rows in grouped.values():
        book_state = calculate_portfolio(0.0, rows)
        for symbol in book_state["positions"]:
            if symbol not in symbols:
                symbols.append(symbol)

    selected_symbol = str((selected_snapshot or {}).get("symbol") or "").upper()
    prices: dict[str, float] = {}
    for symbol in symbols:
        quote = None
        if symbol == selected_symbol:
            quote = _finite_or_none((selected_snapshot or {}).get("price"))
        if quote is None or quote <= 0:
            try:
                other = snapshot_loader(f"{symbol}.NS", refresh_revision, False) or {}
                quote = _finite_or_none(other.get("price"))
            except Exception:
                quote = None
        if quote is not None and quote > 0:
            prices[symbol] = float(quote)
    return prices


def _open_positions_with_marks(
    state: dict,
    snapshot: dict | None,
    snapshot_loader,
    refresh_revision: int,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Fetch best available marks; unpriced positions fall back to entry basis."""
    rows = []
    market_prices: dict[str, float] = {}
    selected_symbol = str((snapshot or {}).get("symbol") or "").upper()
    for symbol, position in state["positions"].items():
        mark = None
        quote_time = ""
        if symbol == selected_symbol:
            mark = _finite_or_none((snapshot or {}).get("price"))
            quote_time = str((snapshot or {}).get("quote_timestamp") or "")
        if mark is None or mark <= 0:
            try:
                other = snapshot_loader(f"{symbol}.NS", refresh_revision, False) or {}
                mark = _finite_or_none(other.get("price"))
                quote_time = str(other.get("quote_timestamp") or "")
            except Exception:
                mark = None
        if mark is None or mark <= 0:
            mark = float(position["average_cost"])
            quote_time = "Entry basis (no usable market mark)"
            mark_source = "ENTRY_BASIS_FALLBACK"
        else:
            mark_source = "LIVE_QUOTE"
        market_prices[symbol] = float(mark)

        signed_qty = int(position["quantity"])
        quantity = abs(signed_qty)
        side = "LONG" if signed_qty > 0 else "SHORT"
        value = quantity * mark
        average_cost = float(position["average_cost"])
        pnl = (
            (mark - average_cost) * quantity
            if signed_qty > 0
            else (average_cost - mark) * quantity
        )
        rows.append({
            "Price source": mark_source,
            "Symbol": symbol,
            "Position": side,
            "Quantity": quantity,
            "Average entry": round(average_cost, 2),
            "Mark price": round(mark, 2),
            "Long market value": round(value, 2) if signed_qty > 0 else 0.0,
            "Short liability": round(value, 2) if signed_qty < 0 else 0.0,
            "Unrealised P&L": round(pnl, 2),
            "Unrealised return %": round(
                pnl / float(position["cost_basis"]) * 100
                if position["cost_basis"] else 0,
                2,
            ),
            "Price timestamp": quote_time,
        })
    return pd.DataFrame(rows), market_prices


def _render_live_market_overview(
    fills: list[dict],
    selected_snapshot: dict,
    snapshot_loader,
    revision: int,
) -> None:
    """Show live/last available marks for held shares and a compact NSE watchlist."""
    symbols = list(dict.fromkeys(
        [str(row.get("symbol") or "").upper() for row in fills]
        + ["RELIANCE", "TCS", "INFY", "HDFCBANK", "ICICIBANK", "SBIN", "BHARTIARTL", "ITC", "IDEA"]
    ))
    selected_symbol = str((selected_snapshot or {}).get("symbol") or "").upper()
    if selected_symbol:
        symbols = [selected_symbol] + [value for value in symbols if value != selected_symbol]

    with st.expander("Live NSE market watch", expanded=True):
        refresh = st.button("Refresh market watch", key="paper_refresh_market_watch")
        if refresh:
            try:
                snapshot_loader.clear()
            except Exception:
                pass
            st.session_state["paper_refresh_revision"] = int(
                st.session_state.get("paper_refresh_revision", revision)
            ) + 1
            st.rerun()

        rows = []
        for root in symbols:
            try:
                snapshot = (
                    selected_snapshot if root == selected_symbol
                    else snapshot_loader(f"{root}.NS", revision, False) or {}
                )
                quote = _finite_or_none(snapshot.get("price"))
                if quote is None or quote <= 0:
                    rows.append({
                        "Symbol": root,
                        "Last price": None,
                        "Change %": None,
                        "Source": snapshot.get("price_source") or snapshot.get("source") or "UNAVAILABLE",
                        "Quote time": "Unavailable",
                        "Status": snapshot.get("price_freshness_status") or "NO_DATA",
                    })
                    continue
                change = _finite_or_none(snapshot.get("change_percent"))
                rows.append({
                    "Symbol": root,
                    "Last price": round(float(quote), 2),
                    "Change %": round(float(change), 2) if change is not None else None,
                    "Source": snapshot.get("price_source") or snapshot.get("source") or "UNKNOWN",
                    "Quote time": _format_timestamp(str(snapshot.get("quote_timestamp") or "")),
                    "Status": (
                        "FRESH" if snapshot.get("price_fresh")
                        else snapshot.get("price_freshness_status") or "UNVERIFIED"
                    ),
                })
            except Exception as exc:
                rows.append({
                    "Symbol": root, "Last price": None, "Change %": None,
                    "Source": "ERROR", "Quote time": "—",
                    "Status": f"{type(exc).__name__}",
                })
        if rows:
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        st.caption(
            "Quotes are fetched through the project's configured NSE/broker/Yahoo adapter. "
            "Freshness applies to the completed candle; standalone quote fallbacks are marked unverified."
        )


POPULAR_NSE_CHIPS = (
    "SBIN",
    "RELIANCE",
    "INFY",
    "BHARTIARTL",
    "ITC",
)


def build_square_off_order(symbol: str, position_qty: int) -> dict[str, int | str] | None:
    """Return closing side and quantity for an open position, or None if flat."""
    qty = int(position_qty or 0)
    if qty == 0:
        return None
    return {
        "symbol": normalize_symbol(symbol),
        "side": "SELL" if qty > 0 else "BUY",
        "quantity": abs(qty),
    }


def calculate_margin_utilization(book_state: dict) -> dict[str, float]:
    """Summarize gross exposure, margin reserve, and utilization percentage for a book."""
    equity = max(0.0, float(book_state.get("equity") or 0.0))
    long_val = max(0.0, float(book_state.get("long_market_value") or 0.0))
    short_val = max(0.0, float(book_state.get("short_liability") or 0.0))
    initial_margin = max(0.0, float(book_state.get("initial_margin_required") or 0.0))
    available_cash = float(book_state.get("available_cash") or 0.0)
    leverage = float(book_state.get("margin_multiplier") or 1.0)
    gross_exposure = long_val + short_val
    used_capital = initial_margin if leverage > 1.0 else long_val + initial_margin
    denominator = max(equity, used_capital + max(0.0, available_cash), 1.0)
    utilization_pct = min(100.0, max(0.0, (used_capital / denominator) * 100.0)) if used_capital > 0 else 0.0
    return {
        "gross_exposure": gross_exposure,
        "used_capital": used_capital,
        "utilization_pct": utilization_pct,
    }


def estimate_max_affordable_quantity(
    side: str,
    available_cash: float,
    execution_price: float | None,
    segment: str,
    fee_bps: float,
    slippage_bps: float,
    current_qty: int = 0,
    cash_fraction: float = 1.0,
    margin_multiplier: float = 1.0,
) -> int:
    """Estimate maximum integer shares affordable within the active book's cash/margin."""
    leverage = _validate_margin_multiplier(margin_multiplier)
    price = _finite_or_none(execution_price)
    if price is None or price <= 0 or available_cash <= 0:
        return 0
    fraction = min(1.0, max(0.0, float(cash_fraction)))
    budget = float(available_cash) * fraction
    direction = str(side or "BUY").strip().upper()
    slip = max(0.0, float(slippage_bps)) / 10_000.0
    fill_price = price * (1.0 + slip) if direction == "BUY" else price * (1.0 - slip)
    if fill_price <= 0:
        return 0

    if leverage > 1.0:
        margin_rate = 1.0 / leverage
        if direction == "SELL" and fraction >= 0.999 and int(current_qty) > 0:
            return int(current_qty)
        cover_qty = abs(int(current_qty)) if (direction == "BUY" and int(current_qty) < 0 and fraction >= 0.999) else 0
        if cover_qty > 0:
            upper = cover_qty + max(1, int((float(available_cash) + cover_qty * fill_price * margin_rate) / max(0.01, fill_price * margin_rate)))
            low, high = 0, upper
            while low < high:
                mid = (low + high + 1) // 2
                turnover = round(mid * fill_price, 2)
                charges = float(calculate_trade_charges(segment, direction, turnover, fee_bps)["total_charges"])
                covered = min(mid, cover_qty)
                new_long = max(0, mid - cover_qty)
                net_margin = (new_long - covered) * fill_price * margin_rate
                if net_margin + charges <= float(available_cash) + 0.01:
                    low = mid
                else:
                    high = mid - 1
            return max(0, low)
        upper = max(1, int(budget / max(0.01, fill_price * margin_rate)))
        low, high = 0, upper
        while low < high:
            mid = (low + high + 1) // 2
            turnover = round(mid * fill_price, 2)
            charges = float(calculate_trade_charges(segment, direction, turnover, fee_bps)["total_charges"])
            if turnover * margin_rate + charges <= budget + 0.01:
                low = mid
            else:
                high = mid - 1
        return max(0, low)

    if direction == "BUY":
        if int(current_qty) < 0 and fraction >= 0.999:
            cover_qty = abs(int(current_qty))
            approx_charges = float(
                calculate_trade_charges(segment, "BUY", cover_qty * fill_price, fee_bps)["total_charges"]
            )
            if cover_qty * fill_price + approx_charges <= float(available_cash) + 0.01:
                # Covering a short releases short margin; allow covering + additional long capacity.
                released_margin = cover_qty * fill_price * (INITIAL_SHORT_MARGIN_RATE - 1.0)
                budget = max(budget, float(available_cash) + released_margin)
        upper = max(1, int(budget / fill_price))
        low, high = 0, upper
        while low < high:
            mid = (low + high + 1) // 2
            turnover = round(mid * fill_price, 2)
            charges = float(calculate_trade_charges(segment, "BUY", turnover, fee_bps)["total_charges"])
            if turnover + charges <= budget + 0.01:
                low = mid
            else:
                high = mid - 1
        return max(0, low)

    # SELL: closing an existing long frees cash; opening/adding short reserves (1.5 - 1.0) * turnover + charges.
    closable_long = max(0, int(current_qty))
    if fraction >= 0.999 and closable_long > 0:
        return closable_long
    net_short_drain_rate = max(0.01, INITIAL_SHORT_MARGIN_RATE - 1.0)
    upper = max(1, int(budget / max(0.01, fill_price * net_short_drain_rate)))
    low, high = 0, upper
    while low < high:
        mid = (low + high + 1) // 2
        turnover = round(mid * fill_price, 2)
        charges = float(calculate_trade_charges(segment, "SELL", turnover, fee_bps)["total_charges"])
        required_reserve = turnover * net_short_drain_rate + charges
        if required_reserve <= budget + 0.01:
            low = mid
        else:
            high = mid - 1
    return max(0, low)


def _set_symbol_input(symbol: str) -> None:
    st.session_state["paper_symbol_input"] = normalize_symbol(symbol)


def _on_symbol_picker_change() -> None:
    chosen = str(st.session_state.get("paper_symbol_picker") or "").strip().upper()
    if chosen and chosen != "— Choose NSE symbol —":
        st.session_state["paper_symbol_input"] = chosen


def _set_order_qty(qty: int) -> None:
    st.session_state["paper_order_qty"] = max(1, int(qty))


def _prefill_order_ticket(symbol: str, side: str, quantity: int) -> None:
    st.session_state["paper_symbol_input"] = normalize_symbol(symbol)
    st.session_state["paper_order_side"] = "BUY" if str(side).upper() == "BUY" else "SELL"
    st.session_state["paper_order_qty"] = max(1, int(quantity))
    st.session_state["paper_manual_price"] = 0.0


def _signal_pill_html(signal: str) -> str:
    clean = str(signal or "HOLD").strip().upper()
    cls = "pill-buy" if clean == "BUY" else ("pill-sell" if clean == "SELL" else "pill-hold")
    return f'<span class="pill {cls}">{html.escape(clean)}</span>'


def _pnl_color_class(value: float) -> str:
    if value > 0.005:
        return "text-pos"
    if value < -0.005:
        return "text-neg"
    return "text-muted"


def render_paper_trading(
    snapshot_loader,
    delivery_prediction_loader=None,
    available_symbols: list[str] | None = None,
    intraday_chart_loader=None,
    daily_history_loader=None,
) -> None:
    """Render a broker-style two-column NSE cash-equity paper trading terminal."""
    init_db()
    st.markdown(
        """
        <div class="trading-hero">
          <div>
            <div class="trading-eyebrow">NSE Cash Equity · Simulated Terminal</div>
            <div class="trading-title">Paper Trading <span style="color:#5eead4">Desk</span></div>
            <div class="trading-subtitle">Real-time fallback quotes · Isolated Intraday &amp; Delivery books</div>
          </div>
          <div>
            <span class="hero-status-chip">SIMULATION ONLY · NO REAL ORDERS</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    account = get_account()
    if account is None:
        st.info("Create a virtual trading account to start. No real money is involved.")
        with st.form("paper_create_account"):
            capital = st.number_input("Starting virtual capital (₹)", min_value=1_000.0, value=DEFAULT_CAPITAL, step=10_000.0)
            c1, c2, c3 = st.columns(3)
            fee = c1.number_input("Brokerage (bps)", min_value=0.0, max_value=500.0, value=DEFAULT_FEE_BPS, step=1.0)
            slippage = c2.number_input("Slippage (bps)", min_value=0.0, max_value=500.0, value=DEFAULT_SLIPPAGE_BPS, step=1.0)
            initial_margin = c3.selectbox(
                "Intraday Margin (Groww)",
                options=list(reversed(INTRADAY_MARGIN_OPTIONS)),
                index=0,
                format_func=lambda v: "5x (Groww Intraday)" if v == 5.0 else (f"{int(v)}x (Cash Only)" if v == 1.0 else f"{int(v)}x"),
            )
            submitted = st.form_submit_button("Open Paper Account", type="primary")
        if submitted:
            try:
                create_account(
                    capital,
                    fee,
                    slippage,
                    intraday_margin_multiplier=float(initial_margin),
                )
                st.success("Paper account opened.")
                st.rerun()
            except Exception as exc:
                st.error(f"Could not create paper account: {type(exc).__name__}: {exc}")
        return

    roster_list = (
        sorted({normalize_symbol(s) for s in available_symbols if str(s).strip()})
        if available_symbols
        else []
    )
    roster_set = set(roster_list)

    if "paper_symbol_input" not in st.session_state:
        st.session_state["paper_symbol_input"] = (
            "SBIN" if (not roster_set or "SBIN" in roster_set) else roster_list[0]
        )
    elif roster_set and str(st.session_state["paper_symbol_input"]).strip().upper().replace(".NS", "") not in roster_set:
        st.session_state["paper_symbol_input"] = "SBIN" if "SBIN" in roster_set else roster_list[0]
    if "paper_order_side" not in st.session_state or st.session_state["paper_order_side"] not in {"BUY", "SELL"}:
        st.session_state["paper_order_side"] = "BUY"
    if "paper_order_qty" not in st.session_state:
        st.session_state["paper_order_qty"] = 1
    if "paper_manual_price" not in st.session_state:
        st.session_state["paper_manual_price"] = 0.0

    # Top track switcher + refresh control
    track_col, refresh_col = st.columns([3.4, 1.0])
    with track_col:
        segment = st.segmented_control(
            "Trading track",
            ["INTRADAY", "DELIVERY"],
            default="INTRADAY",
            key="paper_trading_segment",
            label_visibility="collapsed",
            width="stretch",
            format_func=lambda value: (
                "⚡ Intraday · 5m Session-Close"
                if value == "INTRADAY"
                else "📦 Delivery · 7-Session OHLC"
            ),
        ) or "INTRADAY"
    with refresh_col:
        refresh_pressed = st.button("↻ Refresh Quotes", type="primary", use_container_width=True)
    if refresh_pressed:
        st.session_state["paper_refresh_revision"] = int(st.session_state.get("paper_refresh_revision", 0)) + 1
    revision = int(st.session_state.get("paper_refresh_revision", 0))

    # Resolve symbol & fetch current snapshot / forecast early so Top KPI Strip and Order Ticket share live marks.
    symbol_input_raw = str(st.session_state.get("paper_symbol_input") or "SBIN")
    try:
        symbol = normalize_symbol(symbol_input_raw)
        symbol_error = ""
    except ValueError as exc:
        symbol, symbol_error = "", str(exc)

    snapshot: dict = {}
    delivery_forecast: dict = {}
    if symbol and not symbol_error:
        try:
            snapshot = snapshot_loader(f"{symbol}.NS", revision, segment == "INTRADAY") or {}
            if segment == "DELIVERY" and delivery_prediction_loader is not None:
                delivery_forecast = delivery_prediction_loader(symbol, revision) or {}
        except Exception as exc:
            snapshot = {"error": f"{type(exc).__name__}: {exc}"}

    price = _finite_or_none(snapshot.get("price"))
    fresh = bool(snapshot.get("price_fresh"))
    price_source = str(snapshot.get("price_source") or snapshot.get("source") or "UNKNOWN")
    quote_timestamp = str(snapshot.get("quote_timestamp") or "")

    if segment == "INTRADAY":
        selected_prediction, prediction_status, prediction_unavailable_reason = _session_close_prediction(snapshot)
    else:
        delivery_rows = delivery_forecast.get("forecasts", []) or []
        selected_prediction = {
            "signal": "7-SESSION OHLC" if delivery_forecast.get("status") == "CALCULATED" and delivery_rows else "UNAVAILABLE",
            "probability_up": None,
            "expected_return": None,
            "predicted_price": _finite_or_none(delivery_rows[-1].get("close")) if delivery_rows else None,
            "model_version": delivery_forecast.get("model") or "7-session daily OHLC model",
            "decision_timestamp": delivery_forecast.get("as_of_date") or "",
            "reason": delivery_forecast.get("reason") or "",
        }
        prediction_status = str(delivery_forecast.get("status") or "UNAVAILABLE").upper()
        prediction_unavailable_reason = (
            delivery_forecast.get("reason")
            or f"Seven-session OHLC forecast status: {prediction_status}."
        )

    # Load existing fills & mark-to-market book summary for the Top Margin & P&L Strip
    fills = list_fills()
    market_prices = _fetch_live_market_marks(fills, snapshot, snapshot_loader, revision)
    segment_capitals = _segment_capitals_from_account(account)
    segment_margins = _segment_margins_from_account(account)
    active_leverage = float(segment_margins[segment])
    state = calculate_segmented_portfolio(
        float(account["initial_cash"]),
        fills,
        market_prices=market_prices,
        segment_capitals=segment_capitals,
        segment_margins=segment_margins,
    )
    selected_book_state = state["segments"][segment]
    selected_book_capital = float(segment_capitals[segment])
    selected_book_pnl = _money(
        float(selected_book_state["realised_pnl"]) + float(selected_book_state["unrealised_pnl"])
    )
    selected_book_return = (selected_book_pnl / selected_book_capital * 100.0) if selected_book_capital > 0 else 0.0
    util = calculate_margin_utilization(selected_book_state)
    combined_pnl = _money(float(state["realised_pnl"]) + float(state["unrealised_pnl"]))
    combined_return = (combined_pnl / float(account["initial_cash"]) * 100.0) if float(account["initial_cash"]) > 0 else 0.0

    # ---- Top Portfolio & Margin KPI Strip ----
    pnl_card_cls = "terminal-card-pos" if selected_book_pnl >= 0 else "terminal-card-neg"
    pnl_text_cls = _pnl_color_class(selected_book_pnl)
    unr_text_cls = _pnl_color_class(float(selected_book_state["unrealised_pnl"]))
    margin_status = str(selected_book_state["margin_status"])
    margin_badge = (
        '<span class="pill pill-sell">MARGIN CALL</span>'
        if margin_status == "CALL"
        else (
            '<span class="pill pill-hold">DEFICIT</span>'
            if selected_book_state["available_cash"] < -0.005
            else '<span class="pill pill-buy">MARGIN OK</span>'
        )
    )
    leverage_badge = (
        f'<span class="pill pill-live">{active_leverage:g}x MARGIN</span>'
        if active_leverage > 1.0
        else '<span class="pill pill-closed">1x CASH</span>'
    )
    bar_color = "#dc2626" if util["utilization_pct"] >= 85 else ("#d97706" if util["utilization_pct"] >= 60 else "#10b981")

    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    with kpi1:
        st.markdown(
            f"""
            <div class="terminal-card terminal-card-info">
              <div class="terminal-label">{html.escape(segment.title())} Net Equity {leverage_badge}</div>
              <div class="terminal-value">₹{selected_book_state['equity']:,.2f}</div>
              <div class="terminal-sub">Book Cap ₹{selected_book_capital:,.0f} · Combined ₹{state['equity']:,.2f}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with kpi2:
        kpi2_sub = (
            f"Buying Power ({active_leverage:g}x) ₹{selected_book_state['buying_power']:,.0f} · "
            f"Used ₹{selected_book_state['initial_margin_required']:,.0f} ({util['utilization_pct']:.1f}%)"
            if active_leverage > 1.0
            else f"Utilization {util['utilization_pct']:.1f}% · Cash ₹{selected_book_state['cash']:,.2f}"
        )
        st.markdown(
            f"""
            <div class="terminal-card">
              <div class="terminal-label">{'Available Margin' if active_leverage > 1.0 else 'Available Cash / Margin'} {margin_badge}</div>
              <div class="terminal-value">₹{selected_book_state['available_cash']:,.2f}</div>
              <div class="margin-bar-track"><div class="margin-bar-fill" style="width:{util['utilization_pct']:.1f}%;background:{bar_color};"></div></div>
              <div class="terminal-sub">{kpi2_sub}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with kpi3:
        st.markdown(
            f"""
            <div class="terminal-card {pnl_card_cls}">
              <div class="terminal-label">{html.escape(segment.title())} Total P&amp;L</div>
              <div class="terminal-value {pnl_text_cls}">₹{selected_book_pnl:+,.2f} <span style="font-size:.95rem;">({selected_book_return:+.2f}%)</span></div>
              <div class="terminal-sub">Realised ₹{selected_book_state['realised_pnl']:+,.2f} · <span class="{unr_text_cls}">Unrealised ₹{selected_book_state['unrealised_pnl']:+,.2f}</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with kpi4:
        st.markdown(
            f"""
            <div class="terminal-card">
              <div class="terminal-label">Open Exposure &amp; Combined</div>
              <div class="terminal-value">₹{util['gross_exposure']:,.2f}</div>
              <div class="terminal-sub">Long ₹{selected_book_state['long_market_value']:,.0f} · Short ₹{selected_book_state['short_liability']:,.0f} · All P&amp;L ₹{combined_pnl:+,.0f} ({combined_return:+.1f}%)</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    feedback = st.session_state.pop("paper_desk_feedback", None)
    if isinstance(feedback, tuple) and len(feedback) == 2:
        fb_level, fb_msg = feedback
        if fb_level == "success":
            st.success(fb_msg)
        else:
            st.info(fb_msg)

    # ---- Quick Book Cap (+/-) & Groww-Style Margin Controls ----
    with st.container(border=True):
        cap_col, margin_col = st.columns([1.45, 1.0], gap="medium")
        with cap_col:
            st.caption(
                f"{segment.title()} Book Cap: **₹{selected_book_capital:,.2f}** "
                f"(Total Capital: ₹{float(account['initial_cash']):,.2f})"
            )
            b_dec5, b_dec1, b_inc1, b_inc5, b_custom = st.columns(5)
            for btn_col, delta_val, btn_label in (
                (b_dec5, -5_000.0, "-₹5k"),
                (b_dec1, -1_000.0, "-₹1k"),
                (b_inc1, 1_000.0, "+₹1k"),
                (b_inc5, 5_000.0, "+₹5k"),
            ):
                if btn_col.button(
                    btn_label,
                    key=f"paper_cap_adj_{segment}_{int(delta_val)}",
                    use_container_width=True,
                    disabled=(delta_val < 0 and selected_book_capital <= 0),
                ):
                    try:
                        updated_caps = adjust_book_capital(
                            segment, delta_val, market_prices=market_prices
                        )
                        st.session_state["paper_desk_feedback"] = (
                            "success",
                            f"{segment.title()} Book Cap updated to ₹{updated_caps[segment]:,.2f}.",
                        )
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Book Cap update rejected: {exc}")
            with b_custom.popover("Set Cap", use_container_width=True):
                with st.form(f"paper_custom_cap_form_{segment}"):
                    custom_cap_val = st.number_input(
                        f"{segment.title()} Book Cap (₹)",
                        min_value=0.0,
                        value=float(selected_book_capital),
                        step=1_000.0,
                    )
                    apply_custom_cap = st.form_submit_button("Apply Cap", type="primary", use_container_width=True)
                if apply_custom_cap:
                    try:
                        updated_caps = update_book_capital(
                            segment, custom_cap_val, market_prices=market_prices
                        )
                        st.session_state["paper_desk_feedback"] = (
                            "success",
                            f"{segment.title()} Book Cap set to ₹{updated_caps[segment]:,.2f}.",
                        )
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Book Cap update rejected: {exc}")

        with margin_col:
            if segment == "INTRADAY":
                st.caption("Groww Intraday Margin Leverage (20% margin at 5x)")
                if "paper_intraday_margin_control" not in st.session_state:
                    current_m = float(segment_margins["INTRADAY"])
                    st.session_state["paper_intraday_margin_control"] = (
                        current_m if current_m in INTRADAY_MARGIN_OPTIONS else DEFAULT_INTRADAY_MARGIN_MULTIPLIER
                    )
                chosen_margin = st.segmented_control(
                    "Intraday Margin Leverage",
                    list(INTRADAY_MARGIN_OPTIONS),
                    key="paper_intraday_margin_control",
                    label_visibility="collapsed",
                    width="stretch",
                    format_func=lambda v: "5x Groww" if v == 5.0 else f"{int(v)}x",
                )
                if chosen_margin is not None and abs(float(chosen_margin) - float(segment_margins["INTRADAY"])) > 1e-6:
                    try:
                        update_margin_multiplier(float(chosen_margin))
                        st.session_state["paper_desk_feedback"] = (
                            "success",
                            f"Intraday margin updated to {int(chosen_margin)}x "
                            f"(buying power: {int(chosen_margin)}x available margin).",
                        )
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Could not update margin: {exc}")
            else:
                st.caption("Delivery Margin")
                st.info("Delivery uses 1x cash (5x Groww leverage applies to Intraday).")

    if margin_status == "CALL":
        if active_leverage > 1.0:
            st.error(
                f"{segment.title()} MARGIN CALL: net equity (₹{selected_book_state['equity']:,.2f}) "
                f"is below maintenance margin (₹{selected_book_state['maintenance_margin_required']:,.2f}). "
                "Square off positions or increase Book Cap to restore margin."
            )
        else:
            st.error(
                f"{segment.title()} MARGIN CALL: net liquidation equity (₹{selected_book_state['equity']:,.2f}) "
                f"is below maintenance margin (₹{selected_book_state['maintenance_margin_required']:,.2f}). Cover shorts to restore margin."
            )
    elif selected_book_state["available_cash"] < -0.005:
        if active_leverage > 1.0:
            st.warning(
                f"{segment.title()} margin deficit at {active_leverage:g}x leverage: required margin exceeds book equity. "
                "Reduce positions or increase Book Cap."
            )
        elif selected_book_state["short_liability"] > 0:
            st.warning("Initial short-margin reserve exceeds cash balance in this track.")
        else:
            st.warning("This track has a cash funding deficit. New risk-increasing orders are blocked.")

    # ---- Main Two-Column Broker Trading Desk (Market & Signal Left | Order Ticket Right) ----
    desk_left, desk_right = st.columns([1.42, 1.0], gap="large")

    with desk_left:
        # Quick watchlist chips filtered to the 500-stock roster
        active_chips = [t for t in POPULAR_NSE_CHIPS if (not roster_set or t in roster_set)]
        if active_chips:
            chip_cols = st.columns(len(active_chips))
            for idx, ticker in enumerate(active_chips):
                is_active = symbol == ticker
                chip_cols[idx].button(
                    ticker,
                    key=f"paper_chip_{ticker}",
                    type="primary" if is_active else "secondary",
                    use_container_width=True,
                    on_click=_set_symbol_input,
                    args=(ticker,),
                )

        if roster_list:
            selector_options = roster_list
            if symbol and symbol not in roster_set and symbol in selected_book_state["positions"]:
                selector_options = [symbol] + roster_list
            symbol_text = str(
                st.selectbox(
                    f"Select stock ({len(roster_list)} selected roster)",
                    options=selector_options,
                    key="paper_symbol_input",
                    help="Filtered strictly to your selected 500-stock roster.",
                )
            )
        else:
            symbol_text = st.text_input(
                "Active NSE symbol",
                key="paper_symbol_input",
                help="Enter an NSE cash equity ticker (e.g. RELIANCE, SBIN).",
            )

        try:
            symbol = normalize_symbol(symbol_text)
            symbol_error = ""
        except ValueError as exc:
            symbol, symbol_error = "", str(exc)

        if symbol_error:
            st.error(symbol_error)
        elif snapshot.get("error"):
            st.warning(f"Market-data snapshot unavailable: {snapshot['error']}")

        # Live LTP Quote Banner Card
        fresh_badge = '<span class="pill pill-live">FRESH BAR</span>' if fresh else '<span class="pill pill-hold">QUOTE / STALE</span>'
        price_display = f"₹{price:,.2f}" if price is not None and price > 0 else "Unavailable"
        st.markdown(
            f"""
            <div class="terminal-card" style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:.75rem;">
              <div>
                <div class="terminal-label">NSE Cash Instrument · {html.escape(symbol or '—')}</div>
                <div class="terminal-value">{price_display} {fresh_badge}</div>
                <div class="terminal-sub">Feed: {html.escape(price_source)} · Last update: {html.escape(_format_timestamp(quote_timestamp))}</div>
              </div>
              <div style="text-align:right;">
                <div class="terminal-label">Active Strategy Book</div>
                <div style="font-weight:750;color:#0f172a;">{html.escape(segment)}</div>
                <div class="terminal-sub">{'5m Session-Close Model' if segment == 'INTRADAY' else '7-Session Daily OHLC Model'}</div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if price is not None and price > 0 and not fresh:
            if segment == "INTRADAY":
                st.warning(
                    "Latest quote is not verified as a fresh current-session 5-minute OHLC bar. "
                    + str(snapshot.get("price_freshness_reason") or "Fresh stock and benchmark inputs required for live Intraday gating.")
                )
            else:
                st.caption("Intraday quote is unverified/stale; Delivery forecasts use completed daily OHLC bars.")
        elif snapshot and (price is None or price <= 0):
            st.warning("No market quote currently available. Enter a manual limit/reference price in the Order Ticket.")

        # Model Forecast Panel + Interactive Price Chart
        if segment == "INTRADAY":
            signal = str(selected_prediction.get("signal") or "HOLD").upper()
            minutes_to_close = _finite_or_none(selected_prediction.get("minutes_to_close"))
            probability = _finite_or_none(selected_prediction.get("probability_up"))
            expected_return = _finite_or_none(selected_prediction.get("expected_return"))
            horizon_label = f"+{int(minutes_to_close)}m to 15:30 IST" if minutes_to_close is not None else "15:30 IST Close"
            target_px = (
                price * (1.0 + expected_return)
                if price is not None and price > 0 and expected_return is not None
                else None
            )
            st.markdown(
                f"""
                <div class="terminal-card {'terminal-card-pos' if signal == 'BUY' else ('terminal-card-neg' if signal == 'SELL' else 'terminal-card-info')}">
                  <div style="display:flex;justify-content:space-between;align-items:center;gap:.65rem;flex-wrap:wrap;margin-bottom:.45rem;">
                    <div>
                      <span class="terminal-label" style="margin:0;">Intraday 5m Model · {html.escape(horizon_label)}</span>
                      <div style="margin-top:.2rem;">{_signal_pill_html(signal)}</div>
                    </div>
                    <div style="min-width:200px;flex:1;max-width:260px;">
                      {render_probability_gauge_html(probability, "P(up to close)")}
                    </div>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            mc1, mc2, mc3, mc4 = st.columns(4)
            mc1.metric("Signal", signal)
            mc2.metric("P(up to close)", f"{probability:.1%}" if probability is not None else "—")
            mc3.metric("Exp. Move", f"{expected_return:+.2%}" if expected_return is not None else "—")
            mc4.metric("Target Close", f"₹{target_px:,.2f}" if target_px is not None else "—")

            if intraday_chart_loader is not None and symbol:
                try:
                    bars = intraday_chart_loader(f"{symbol}.NS", revision)
                except Exception:
                    bars = pd.DataFrame()
                intraday_fig = build_intraday_price_chart(bars, target_close=target_px, signal=signal)
                if intraday_fig is not None:
                    st.altair_chart(intraday_fig, width="stretch")

            if prediction_status != "READY" and prediction_unavailable_reason:
                st.caption(f"Model gate: {prediction_unavailable_reason}")
        else:
            forecasts = delivery_forecast.get("forecasts", []) or []
            target_dates = delivery_forecast.get("target_sessions", []) or []
            if prediction_status == "CALCULATED" and forecasts:
                if daily_history_loader is not None and symbol:
                    try:
                        daily_hist = daily_history_loader(f"{symbol}.NS", revision)
                    except Exception:
                        daily_hist = pd.DataFrame()
                    candle_fig = build_delivery_candlestick_forecast_chart(daily_hist, delivery_forecast)
                    if candle_fig is not None:
                        st.altair_chart(candle_fig, width="stretch")
                rows = []
                for index, item in enumerate(forecasts):
                    skill = _finite_or_none(item.get("mean_mae_skill_vs_median"))
                    rows.append({
                        "Horizon": f"+{int(item.get('horizon', index + 1))}d",
                        "Session": target_dates[index] if index < len(target_dates) else "—",
                        "Open": _finite_or_none(item.get("open")),
                        "High": _finite_or_none(item.get("high")),
                        "Low": _finite_or_none(item.get("low")),
                        "Close": _finite_or_none(item.get("close")),
                        "Skill (%)": float(skill) * 100.0 if skill is not None else None,
                    })
                st.dataframe(
                    pd.DataFrame(rows),
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "Open": st.column_config.NumberColumn(format="₹%.2f"),
                        "High": st.column_config.NumberColumn(format="₹%.2f"),
                        "Low": st.column_config.NumberColumn(format="₹%.2f"),
                        "Close": st.column_config.NumberColumn(format="₹%.2f"),
                        "Skill (%)": st.column_config.NumberColumn(format="%+.1f%%"),
                    },
                )
            else:
                st.warning(f"7-session outlook unavailable: {prediction_unavailable_reason}")

        # Open Position Strip for Selected Symbol (with 1-click Square Off / Reverse)
        sym_pos = selected_book_state["positions"].get(symbol) if symbol else None
        if sym_pos:
            pos_qty = int(sym_pos["quantity"])
            pos_side = str(sym_pos["side"])
            pos_pnl = float(sym_pos["unrealised_pnl"])
            pos_cls = _pnl_color_class(pos_pnl)
            st.markdown(
                f"""
                <div class="terminal-card">
                  <div class="terminal-label">Current {html.escape(symbol)} Position ({html.escape(segment)})</div>
                  <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:.5rem;">
                    <div>
                      <span class="pill {'pill-buy' if pos_side == 'LONG' else 'pill-sell'}">{pos_side}</span>
                      <strong style="margin-left:.45rem;">{abs(pos_qty):,} shares</strong>
                      <span class="text-muted"> @ Avg ₹{sym_pos['average_cost']:,.2f} · Mark ₹{sym_pos['mark_price']:,.2f}</span>
                    </div>
                    <div class="{pos_cls}" style="font-size:1.05rem;">Unrealised: ₹{pos_pnl:+,.2f}</div>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            sq = build_square_off_order(symbol, pos_qty)
            if sq is not None:
                act1, act2 = st.columns(2)
                act1.button(
                    f"Square off 100% ({sq['side']} {sq['quantity']})",
                    key="paper_btn_square_off_card",
                    use_container_width=True,
                    on_click=_prefill_order_ticket,
                    args=(symbol, str(sq["side"]), int(sq["quantity"])),
                )
                act2.button(
                    f"Reverse position ({sq['side']} {sq['quantity'] * 2})",
                    key="paper_btn_reverse_card",
                    use_container_width=True,
                    on_click=_prefill_order_ticket,
                    args=(symbol, str(sq["side"]), int(sq["quantity"]) * 2),
                )

    # ---- Right Column: Broker-Style Order Ticket ----
    with desk_right:
        with st.container(border=True):
            side = st.radio(
                "Order Side",
                ["BUY", "SELL"],
                horizontal=True,
                key="paper_order_side",
                label_visibility="collapsed",
            )
            strip_cls = "ticket-strip-buy" if side == "BUY" else "ticket-strip-sell"
            strip_action = "BUY · LONG / COVER" if side == "BUY" else "SELL · EXIT / SHORT"
            strip_leverage = f" · {active_leverage:g}x" if active_leverage > 1.0 else ""
            st.markdown(
                f'<div class="{strip_cls}"><span>{strip_action}</span><span>{html.escape(symbol or "SYMBOL")} · {html.escape(segment)}{strip_leverage}</span></div>',
                unsafe_allow_html=True,
            )

            manual_price = float(
                st.number_input(
                    "Limit / Manual Price (₹) — keep 0 for Market LTP",
                    min_value=0.0,
                    step=0.05,
                    key="paper_manual_price",
                )
            )
            execution_price = manual_price if manual_price > 0 else price
            current_pos_qty = int(selected_book_state["positions"].get(symbol, {}).get("quantity", 0)) if symbol else 0

            # Quick quantity & capital-sizing presets (broker style!)
            if active_leverage > 1.0:
                st.caption(
                    f"Quick size presets (% of {active_leverage:g}x buying power ₹{selected_book_state['buying_power']:,.0f})"
                )
            else:
                st.caption("Quick size presets (% of active book available cash)")
            q25 = estimate_max_affordable_quantity(
                side, selected_book_state["available_cash"], execution_price,
                segment, float(account["fee_bps"]), float(account["slippage_bps"]),
                current_qty=current_pos_qty, cash_fraction=0.25,
                margin_multiplier=active_leverage,
            )
            q50 = estimate_max_affordable_quantity(
                side, selected_book_state["available_cash"], execution_price,
                segment, float(account["fee_bps"]), float(account["slippage_bps"]),
                current_qty=current_pos_qty, cash_fraction=0.50,
                margin_multiplier=active_leverage,
            )
            qmax = estimate_max_affordable_quantity(
                side, selected_book_state["available_cash"], execution_price,
                segment, float(account["fee_bps"]), float(account["slippage_bps"]),
                current_qty=current_pos_qty, cash_fraction=1.0,
                margin_multiplier=active_leverage,
            )
            pbtn1, pbtn2, pbtn3, pbtn4 = st.columns(4)
            pbtn1.button("10 qty", key="preset_q_10", use_container_width=True, on_click=_set_order_qty, args=(10,))
            pbtn2.button(
                f"25% ({max(1, q25)})" if q25 > 0 else "25% (0)",
                key="preset_q_25",
                use_container_width=True,
                disabled=q25 <= 0,
                on_click=_set_order_qty,
                args=(max(1, q25),),
            )
            pbtn3.button(
                f"50% ({max(1, q50)})" if q50 > 0 else "50% (0)",
                key="preset_q_50",
                use_container_width=True,
                disabled=q50 <= 0,
                on_click=_set_order_qty,
                args=(max(1, q50),),
            )
            pbtn4.button(
                f"Max ({max(1, qmax)})" if qmax > 0 else "Max (0)",
                key="preset_q_max",
                use_container_width=True,
                disabled=qmax <= 0,
                on_click=_set_order_qty,
                args=(max(1, qmax),),
            )

            quantity = int(
                st.number_input(
                    "Quantity (shares)",
                    min_value=1,
                    max_value=1_000_000,
                    step=1,
                    key="paper_order_qty",
                )
            )

            estimated_fill = (
                round(
                    execution_price * (1 + float(account["slippage_bps"]) / 10_000)
                    if side == "BUY"
                    else execution_price * (1 - float(account["slippage_bps"]) / 10_000),
                    2,
                )
                if execution_price and execution_price > 0
                else 0.0
            )
            estimated_turnover = round(float(quantity) * estimated_fill, 2)
            estimated_costs = calculate_trade_charges(
                segment, side, estimated_turnover, float(account["fee_bps"])
            )
            estimated_charges = float(estimated_costs["total_charges"])
            estimated_cash_flow = (
                -(estimated_turnover + estimated_charges)
                if side == "BUY"
                else estimated_turnover - estimated_charges
            )
            exchange_sebi_ipft = (
                estimated_costs["exchange_charges"]
                + estimated_costs["sebi_charges"]
                + estimated_costs["ipft_charges"]
            )
            projected_cash = float(selected_book_state["cash"]) + estimated_cash_flow
            if active_leverage > 1.0:
                margin_required = _money(estimated_turnover / active_leverage)
                margin_row_label = f"Margin Required ({active_leverage:g}x)"
                margin_plus_charges = _money(margin_required + estimated_charges)
                summary_footer = (
                    f'<div style="display:flex;justify-content:space-between;"><span>{margin_row_label}</span><strong>₹{margin_required:,.2f}</strong></div>'
                    f'<div style="display:flex;justify-content:space-between;color:#475569;"><span>Est. Margin + Charges</span><span>₹{margin_plus_charges:,.2f}</span></div>'
                    f'<div style="display:flex;justify-content:space-between;color:#475569;"><span>Projected Book Cash</span><span>₹{projected_cash:,.2f}</span></div>'
                )
            else:
                summary_footer = (
                    f'<div style="display:flex;justify-content:space-between;"><span>{"Cash Required" if side == "BUY" else "Proceeds Credit"}</span><strong>₹{abs(estimated_cash_flow):,.2f}</strong></div>'
                    f'<div style="display:flex;justify-content:space-between;color:#475569;"><span>Projected Book Cash</span><span>₹{projected_cash:,.2f}</span></div>'
                )

            st.markdown(
                f"""
                <div style="background:#f8fafc;border:1px solid #e2e8f0;border-radius:10px;padding:.75rem .9rem;margin:.5rem 0;font-size:.86rem;">
                  <div style="display:flex;justify-content:space-between;"><span>Est. Fill Price (incl. slippage)</span><strong>₹{estimated_fill:,.2f}</strong></div>
                  <div style="display:flex;justify-content:space-between;"><span>Order Turnover</span><strong>₹{estimated_turnover:,.2f}</strong></div>
                  <hr style="margin:.45rem 0;border:none;border-top:1px dashed #cbd5e1;" />
                  <div style="display:flex;justify-content:space-between;color:#475569;"><span>Brokerage</span><span>₹{estimated_costs['brokerage']:,.2f}</span></div>
                  <div style="display:flex;justify-content:space-between;color:#475569;"><span>STT / Stamp</span><span>₹{estimated_costs['stt']:,.2f} / ₹{estimated_costs['stamp_duty']:,.2f}</span></div>
                  <div style="display:flex;justify-content:space-between;color:#475569;"><span>NSE + SEBI + IPFT / GST</span><span>₹{exchange_sebi_ipft:,.2f} / ₹{estimated_costs['gst']:,.2f}</span></div>
                  <div style="display:flex;justify-content:space-between;margin-top:.25rem;"><strong>Total Est. Charges</strong><strong>₹{estimated_charges:,.2f}</strong></div>
                  <hr style="margin:.45rem 0;border:none;border-top:1px solid #cbd5e1;" />
                  {summary_footer}
                </div>
                """,
                unsafe_allow_html=True,
            )

            allow_stale = st.checkbox(
                "Allow stale / after-hours LTP if live 5m bar is closed",
                key="paper_allow_stale",
            )
            confirm_order = st.checkbox(
                "Confirm simulated NSE paper fill (no real broker order)",
                key="paper_confirm_order",
            )
            submit_order = st.button(
                f"Execute {side} {quantity} {symbol or 'SYMBOL'}",
                type="primary",
                use_container_width=True,
                key="paper_submit_order_btn",
            )

            if submit_order:
                if not symbol or symbol_error:
                    st.error(symbol_error or "Enter a valid NSE symbol.")
                elif not confirm_order:
                    st.error("Tick the simulation confirmation box before executing.")
                else:
                    reference_price = manual_price if manual_price > 0 else price
                    if reference_price is None or reference_price <= 0:
                        st.error("No usable reference price. Provide a manual price above.")
                    elif manual_price <= 0 and not fresh and not allow_stale:
                        st.error("Market is stale/closed. Enable the stale-price override or enter a manual price.")
                    else:
                        try:
                            attached_prediction = selected_prediction if selected_prediction else {}
                            existing_fills = list_fills()
                            current_market_prices = _fetch_live_market_marks(
                                existing_fills, snapshot, snapshot_loader, revision
                            )
                            fill = place_order(
                                symbol,
                                side,
                                int(quantity),
                                reference_price,
                                account,
                                source="MANUAL_REFERENCE" if manual_price > 0 else str(snapshot.get("source") or ""),
                                quote_timestamp="USER_ENTERED" if manual_price > 0 else str(snapshot.get("quote_timestamp") or ""),
                                prediction=attached_prediction,
                                market_prices=current_market_prices,
                                segment=segment,
                                margin_multiplier=active_leverage,
                            )
                            st.success(
                                f"Simulated Fill: {fill['side']} {fill['quantity']} {fill['symbol']} @ "
                                f"₹{fill['fill_price']:,.2f} · Charges ₹{fill['charges']:,.2f}"
                            )
                            st.rerun()
                        except Exception as exc:
                            st.error(f"Paper order rejected: {type(exc).__name__}: {exc}")

    # ---- Bottom Broker Workspace Tabs ----
    st.divider()
    tab_positions, tab_ledger, tab_watchlist, tab_settings = st.tabs(
        [
            f"Positions ({len(selected_book_state['positions'])})",
            f"Order Book / Ledger ({len(fills)})",
            "Live Watchlist",
            "Allocations & Settings",
        ]
    )

    with tab_positions:
        selected_positions_df, _ = _open_positions_with_marks(
            selected_book_state, snapshot, snapshot_loader, revision
        )
        book_fills_only = [row for row in fills if str(row.get("segment") or "LEGACY").upper() == segment]
        if not selected_positions_df.empty:
            st.markdown(f"**{segment.title()} Open Positions**")
            st.dataframe(
                selected_positions_df,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Average entry": st.column_config.NumberColumn(format="₹%.2f"),
                    "Mark price": st.column_config.NumberColumn(format="₹%.2f"),
                    "Long market value": st.column_config.NumberColumn(format="₹%.2f"),
                    "Short liability": st.column_config.NumberColumn(format="₹%.2f"),
                    "Unrealised P&L": st.column_config.NumberColumn(format="₹%.2f"),
                    "Unrealised return %": st.column_config.NumberColumn(format="%.2f%%"),
                },
            )
            action_cols = st.columns(min(4, len(selected_positions_df)))
            for idx, (_, pos_row) in enumerate(selected_positions_df.iterrows()):
                psym = str(pos_row["Symbol"])
                pqty = int(pos_row["Quantity"])
                sq = build_square_off_order(psym, pqty)
                if sq is not None:
                    action_cols[idx % len(action_cols)].button(
                        f"Exit {psym} ({sq['side']} {sq['quantity']})",
                        key=f"pos_tab_exit_{segment}_{psym}",
                        use_container_width=True,
                        on_click=_prefill_order_ticket,
                        args=(psym, str(sq["side"]), int(sq["quantity"])),
                    )
        else:
            st.info(f"No open positions in the {segment.title()} track.")

        alloc_fig = build_portfolio_allocation_chart(selected_positions_df)
        turn_fig = build_realised_equity_curve_chart(book_fills_only, selected_book_capital)
        if alloc_fig is not None or turn_fig is not None:
            g1, g2 = st.columns(2, gap="large")
            with g1:
                if alloc_fig is not None:
                    st.markdown("**Portfolio Exposure Split**")
                    st.altair_chart(alloc_fig, width="stretch")
            with g2:
                if turn_fig is not None:
                    st.markdown("**Cumulative Execution Activity**")
                    st.altair_chart(turn_fig, width="stretch")

        with st.expander("Combined Account & Cross-Book Comparison", expanded=False):
            c1, c2, c3, c4, c5, c6 = st.columns(6)
            c1.metric("Combined Cash", f"₹{state['cash']:,.2f}")
            c2.metric("Combined Free Cash", f"₹{state['available_cash']:,.2f}")
            c3.metric("Long Value", f"₹{state['long_market_value']:,.2f}")
            c4.metric("Short Liability", f"₹{state['short_liability']:,.2f}")
            c5.metric("Net Equity", f"₹{state['equity']:,.2f}")
            c6.metric("Combined P&L", f"₹{combined_pnl:,.2f}", f"{combined_return:.2f}%")

            book_summary_rows = []
            for bname in TRADING_SEGMENTS:
                bs = state["segments"][bname]
                bpnl = _money(float(bs["realised_pnl"]) + float(bs["unrealised_pnl"]))
                book_summary_rows.append(
                    {
                        "Book": bname,
                        "Leverage": f"{float(segment_margins[bname]):g}x",
                        "Allocated (₹)": float(segment_capitals[bname]),
                        "Cash (₹)": float(bs["cash"]),
                        "Available Margin (₹)": float(bs["available_cash"]),
                        "Buying Power (₹)": float(bs["buying_power"]),
                        "Long Value (₹)": float(bs["long_market_value"]),
                        "Short Liability (₹)": float(bs["short_liability"]),
                        "Realised P&L (₹)": float(bs["realised_pnl"]),
                        "Unrealised P&L (₹)": float(bs["unrealised_pnl"]),
                        "Total P&L (₹)": float(bpnl),
                        "Equity (₹)": float(bs["equity"]),
                    }
                )
            st.dataframe(
                pd.DataFrame(book_summary_rows),
                use_container_width=True,
                hide_index=True,
                column_config={
                    col: st.column_config.NumberColumn(format="₹%.2f")
                    for col in book_summary_rows[0]
                    if "(₹)" in col
                },
            )

    with tab_ledger:
        filter_track = st.radio(
            "Filter ledger by book",
            ["ACTIVE", "ALL", "INTRADAY", "DELIVERY", "LEGACY"],
            horizontal=True,
            format_func=lambda v: f"Active ({segment})" if v == "ACTIVE" else ("All Books" if v == "ALL" else v.title()),
            key="paper_ledger_track_filter",
        )
        target_track = segment if filter_track == "ACTIVE" else filter_track
        filtered_fills = (
            fills
            if target_track == "ALL"
            else [row for row in fills if str(row.get("segment") or "LEGACY").upper() == target_track]
        )
        if filtered_fills:
            total_turnover = sum(float(row.get("gross") or 0.0) for row in filtered_fills)
            total_fees = sum(float(row.get("charges") or 0.0) for row in filtered_fills)
            l1, l2, l3 = st.columns(3)
            l1.metric("Executed Paper Fills", f"{len(filtered_fills):,}")
            l2.metric("Gross Turnover", f"₹{total_turnover:,.2f}")
            l3.metric("Total Simulated Charges", f"₹{total_fees:,.2f}")

            ledger = pd.DataFrame(filtered_fills)
            visible = {
                "timestamp_ist": "Timestamp (IST)", "segment": "Track", "symbol": "Symbol", "side": "Side",
                "quantity": "Qty", "reference_price": "Ref Price", "fill_price": "Fill Price",
                "gross": "Turnover", "brokerage": "Brokerage", "stt": "STT",
                "stamp_duty": "Stamp", "exchange_charges": "NSE",
                "sebi_charges": "SEBI", "ipft_charges": "IPFT",
                "gst": "GST", "charges": "Total Charges",
                "prediction_signal": "Model Signal", "prediction_probability_up": "P(up)",
                "prediction_expected_return": "Exp Return", "prediction_model_version": "Model Version",
                "source": "Price Source",
            }
            ledger_view = ledger[[column for column in visible if column in ledger.columns]].rename(columns=visible)
            st.dataframe(
                ledger_view,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Ref Price": st.column_config.NumberColumn(format="₹%.2f"),
                    "Fill Price": st.column_config.NumberColumn(format="₹%.2f"),
                    "Turnover": st.column_config.NumberColumn(format="₹%.2f"),
                    "Total Charges": st.column_config.NumberColumn(format="₹%.2f"),
                },
            )
            st.download_button(
                f"Download {target_track.lower()} trade ledger CSV",
                data=ledger_view.to_csv(index=False).encode("utf-8"),
                file_name=f"paper_trade_{target_track.lower()}.csv",
                mime="text/csv",
                key=f"paper_download_{target_track.lower()}",
            )
        else:
            st.caption("No fills recorded in the selected book filter.")

    with tab_watchlist:
        _render_live_market_overview(fills, snapshot, snapshot_loader, revision)
        candidate_watch = (
            {symbol}
            | {str(row.get("symbol") or "").upper() for row in fills}
            | set(POPULAR_NSE_CHIPS)
            - {""}
        )
        if roster_set:
            candidate_watch = {sym for sym in candidate_watch if sym in roster_set}
        watched_symbols = sorted(candidate_watch)
        if watched_symbols:
            st.caption("Click a symbol to load it directly into the Order Ticket:")
            wcols = st.columns(min(8, len(watched_symbols)))
            for idx, wsym in enumerate(watched_symbols[:16]):
                wcols[idx % len(wcols)].button(
                    wsym,
                    key=f"watch_jump_{wsym}",
                    use_container_width=True,
                    on_click=_set_symbol_input,
                    args=(wsym,),
                )

    with tab_settings:
        st.markdown("**Increase or Decrease Individual Book Cap Values**")
        st.caption(
            "Adjust Intraday or Delivery Book Cap independently without erasing trade history. "
            f"Combined starting capital is currently ₹{float(account['initial_cash']):,.2f}."
        )
        cap_set1, cap_set2 = st.columns(2)
        with cap_set1:
            with st.form("paper_update_intraday_cap"):
                new_intraday_cap = st.number_input(
                    "Intraday Book Cap (₹)",
                    min_value=0.0,
                    value=float(segment_capitals["INTRADAY"]),
                    step=1_000.0,
                )
                save_intraday_cap = st.form_submit_button("Update Intraday Book Cap", type="primary")
            if save_intraday_cap:
                try:
                    updated_caps = update_book_capital(
                        "INTRADAY", new_intraday_cap, market_prices=market_prices
                    )
                    st.session_state["paper_desk_feedback"] = (
                        "success",
                        f"Intraday Book Cap updated to ₹{updated_caps['INTRADAY']:,.2f}.",
                    )
                    st.rerun()
                except Exception as exc:
                    st.error(f"Could not update Intraday Book Cap: {type(exc).__name__}: {exc}")
        with cap_set2:
            with st.form("paper_update_delivery_cap"):
                new_delivery_cap = st.number_input(
                    "Delivery Book Cap (₹)",
                    min_value=0.0,
                    value=float(segment_capitals["DELIVERY"]),
                    step=5_000.0,
                )
                save_delivery_cap = st.form_submit_button("Update Delivery Book Cap", type="primary")
            if save_delivery_cap:
                try:
                    updated_caps = update_book_capital(
                        "DELIVERY", new_delivery_cap, market_prices=market_prices
                    )
                    st.session_state["paper_desk_feedback"] = (
                        "success",
                        f"Delivery Book Cap updated to ₹{updated_caps['DELIVERY']:,.2f}.",
                    )
                    st.rerun()
                except Exception as exc:
                    st.error(f"Could not update Delivery Book Cap: {type(exc).__name__}: {exc}")

        st.divider()
        st.markdown("**Rebalance Strategy Cash Allocations (Fixed Total)**")
        st.caption(
            f"Reallocate ₹{float(account['initial_cash']):,.2f} across Intraday, Delivery, and Legacy. "
            "Amounts must sum exactly to starting capital without erasing fill history."
        )
        with st.form("paper_capital_allocations"):
            alloc1, alloc2, alloc3 = st.columns(3)
            intraday_allocation = alloc1.number_input(
                "Intraday starting cash (₹)", min_value=0.0,
                value=float(segment_capitals["INTRADAY"]), step=500.0,
            )
            delivery_allocation = alloc2.number_input(
                "Delivery starting cash (₹)", min_value=0.0,
                value=float(segment_capitals["DELIVERY"]), step=1_000.0,
            )
            legacy_allocation = alloc3.number_input(
                "Legacy starting cash (₹)", min_value=0.0,
                value=float(segment_capitals["LEGACY"]), step=500.0,
            )
            save_allocations = st.form_submit_button("Save cash allocations")
        if save_allocations:
            try:
                update_segment_capital_allocations(
                    intraday_allocation, delivery_allocation, legacy_allocation
                )
                st.success("Strategy cash allocations saved.")
                st.rerun()
            except Exception as exc:
                st.error(f"Could not save cash allocations: {type(exc).__name__}: {exc}")

        st.divider()
        left_set, right_set = st.columns(2)
        with left_set:
            with st.form("paper_cost_settings"):
                st.markdown("**Brokerage & Slippage Parameters**")
                fee_value = st.number_input(
                    "Brokerage estimate (bps of turnover)", min_value=0.0, max_value=500.0,
                    value=float(account["fee_bps"]), step=1.0,
                )
                slippage_value = st.number_input(
                    "Simulated slippage (bps)", min_value=0.0, max_value=500.0,
                    value=float(account["slippage_bps"]), step=1.0,
                )
                save_costs = st.form_submit_button("Save cost settings")
            if save_costs:
                try:
                    update_cost_settings(fee_value, slippage_value)
                    st.success("Cost settings saved.")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Could not save settings: {type(exc).__name__}: {exc}")
        with right_set:
            with st.form("paper_reset_account"):
                st.markdown("**Reset Virtual Account**")
                reset_capital = st.number_input(
                    "New starting capital (₹)", min_value=1_000.0,
                    value=float(account["initial_cash"]), step=10_000.0,
                )
                confirm_reset = st.checkbox("Permanently clear Intraday, Delivery, and Legacy paper fills.")
                reset = st.form_submit_button("Reset paper account")
            if reset:
                if not confirm_reset:
                    st.error("Tick the confirmation box before resetting.")
                else:
                    try:
                        reset_account(reset_capital)
                        st.success("All paper-trading tracks reset.")
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Could not reset account: {type(exc).__name__}: {exc}")

    intraday_margin_note = (
        f"Intraday margin: {segment_margins['INTRADAY']:g}x ({100.0 / segment_margins['INTRADAY']:.0f}% initial / "
        f"{50.0 / segment_margins['INTRADAY']:.0f}% maintenance)"
        if segment_margins["INTRADAY"] > 1.0
        else f"Short margin: {INITIAL_SHORT_MARGIN_RATE:.0%} initial / {MAINTENANCE_SHORT_MARGIN_RATE:.0%} maintenance"
    )
    st.caption(
        f"Simulation only · NSE cash-equity long/short accounting ({intraday_margin_note}) · "
        f"Est. brokerage {float(account['fee_bps']):g} bps + slippage {float(account['slippage_bps']):g} bps + "
        "NSE statutory charges. No live broker orders are placed."
    )
