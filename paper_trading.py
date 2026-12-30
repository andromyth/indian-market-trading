"""Long/short NSE cash-equity paper trading, isolated from broker execution.

The ledger records simulated fills in SQLite. It never submits broker orders.
"""
from __future__ import annotations

import functools
import html
import json
import math
import os
import re
import sqlite3
import tempfile
from contextlib import contextmanager
from datetime import datetime
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import streamlit as st

from ui_charts import (
    SWING_ONLY_UI,
    build_daily_history_chart,
    build_delivery_basket_holdings_chart,
    build_delivery_candlestick_forecast_chart,
    build_delivery_vs_universe_chart,
    build_intraday_price_chart,
    build_portfolio_allocation_chart,
    build_realised_equity_curve_chart,
    render_probability_gauge_html,
    render_slot_predictions_table,
)

IST = ZoneInfo("Asia/Kolkata")
DEFAULT_CAPITAL = 100_000.0
DEFAULT_FEE_BPS = 10.0
DEFAULT_SLIPPAGE_BPS = 5.0
DEFAULT_INTRADAY_ALLOCATION = 5_000.0
GITHUB_REPO = os.getenv("GITHUB_REPO", "andromyth/indian-market-trading")
WIPE_MEMORY_WORKFLOW = "wipe_paper_trading_memory.yml"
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
DAILY_HISTORY_SEGMENTS = ("COMBINED", "INTRADAY", "DELIVERY", "LEGACY")
REMOTE_MEMORY_PATH = "production_data/paper_trading/paper_trading_memory.json"
MEMORY_SCHEMA_VERSION = "paper-account-memory-v1"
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


def _memory_snapshot_path() -> Path:
    configured = os.getenv("PAPER_TRADING_MEMORY_PATH", "").strip()
    if configured:
        path = Path(configured)
    else:
        db_path = _database_path()
        path = db_path.with_name(f"{db_path.stem}_memory.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _drive_sync_enabled(sync_drive: bool | None = None) -> bool:
    if sync_drive is False:
        return False
    if sync_drive is True:
        return True
    if os.getenv("PYTEST_CURRENT_TEST"):
        return False
    flag = os.getenv("PAPER_TRADING_DRIVE_SYNC", "").strip().lower()
    if flag in {"0", "false", "no", "off"}:
        return False
    try:
        from persistent_store import gdrive_config

        return bool(gdrive_config().get("configured"))
    except Exception:
        return False


def _atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True, default=str)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)


def _today_ist() -> str:
    """Return the IST date from the same clock used by ``_now_ist``.

    Keeping one clock source makes the daily-history consolidation honour the
    injected test clock instead of mixing a monkeypatched timestamp with the
    real wall clock.
    """
    return _extract_ist_date(_now_ist()) or datetime.now(IST).strftime("%Y-%m-%d")


def _extract_ist_date(value: object) -> str | None:
    raw = str(value or "").strip()
    if not raw:
        return None
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", raw):
        return raw
    try:
        parsed = datetime.fromisoformat(raw)
        if parsed.tzinfo is not None:
            parsed = parsed.astimezone(IST)
        return parsed.strftime("%Y-%m-%d")
    except Exception:
        pass
    try:
        ts = pd.Timestamp(raw)
        if pd.isna(ts):
            return None
        if ts.tzinfo is not None:
            ts = ts.tz_convert(IST)
        return ts.strftime("%Y-%m-%d")
    except Exception:
        return None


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


def estimate_round_trip_friction_bps(
    segment: str,
    turnover: float,
    brokerage_bps: float = DEFAULT_FEE_BPS,
    slippage_bps: float = DEFAULT_SLIPPAGE_BPS,
) -> dict[str, float]:
    """Estimate round-trip charges + two-sided slippage in bps and return units."""
    notional = float(turnover)
    if not math.isfinite(notional) or notional <= 0:
        raise ValueError("Turnover must be a positive finite amount.")
    slip = float(slippage_bps)
    if not math.isfinite(slip) or not 0 <= slip <= 500:
        raise ValueError("Slippage rate must be between 0 and 500 bps.")
    entry_charges = float(calculate_trade_charges(segment, "BUY", notional, brokerage_bps)["total_charges"])
    exit_charges = float(calculate_trade_charges(segment, "SELL", notional, brokerage_bps)["total_charges"])
    total_charges = _money(entry_charges + exit_charges)
    charges_bps = (total_charges / notional) * 10_000.0
    round_trip_slippage_bps = 2.0 * slip
    total_friction_bps = charges_bps + round_trip_slippage_bps
    return {
        "entry_charges": entry_charges,
        "exit_charges": exit_charges,
        "total_charges": total_charges,
        "charges_bps": round(charges_bps, 2),
        "round_trip_slippage_bps": round(round_trip_slippage_bps, 2),
        "total_friction_bps": round(total_friction_bps, 2),
        "break_even_return": total_friction_bps / 10_000.0,
    }


def evaluate_friction_entry_filter(
    expected_return: float | None,
    *,
    side: str = "BUY",
    segment: str = "INTRADAY",
    turnover: float = 20_000.0,
    brokerage_bps: float = DEFAULT_FEE_BPS,
    slippage_bps: float = DEFAULT_SLIPPAGE_BPS,
    min_edge_buffer_bps: float = 0.0,
    cost_multiplier: float = 1.0,
) -> dict:
    """Verify whether a model's directional expected return clears round-trip friction."""
    direction = str(side or "BUY").strip().upper()
    if direction not in {"BUY", "SELL"}:
        raise ValueError("Side must be BUY or SELL.")
    mult = max(1.0, float(cost_multiplier))
    friction = estimate_round_trip_friction_bps(
        segment, turnover, brokerage_bps=brokerage_bps, slippage_bps=slippage_bps
    )
    required_bps = friction["total_friction_bps"] * mult + max(0.0, float(min_edge_buffer_bps))
    required_return = required_bps / 10_000.0

    exp_val = _finite_or_none(expected_return)
    if exp_val is None:
        return {
            **friction,
            "passed": False,
            "directional_edge": None,
            "required_return": required_return,
            "net_expected_return": None,
            "reason": (
                f"Missing expected return; round-trip break-even is "
                f"{friction['total_friction_bps']:.1f} bps ({required_return:.2%})."
            ),
        }

    directional_edge = exp_val if direction == "BUY" else -exp_val
    net_expected = directional_edge - friction["break_even_return"]
    passed = directional_edge >= required_return
    reason = None if passed else (
        f"Expected {direction} edge {directional_edge:.2%} is below round-trip "
        f"break-even {required_return:.2%} ({required_bps:.1f} bps)."
    )
    return {
        **friction,
        "passed": bool(passed),
        "directional_edge": float(directional_edge),
        "required_return": float(required_return),
        "net_expected_return": float(net_expected),
        "reason": reason,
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
                bar_completed INTEGER NOT NULL DEFAULT 1,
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
        if "bar_completed" not in columns:
            connection.execute(
                "ALTER TABLE paper_fills ADD COLUMN bar_completed INTEGER NOT NULL DEFAULT 1"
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

        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS paper_daily_history (
                trading_date TEXT NOT NULL,
                segment TEXT NOT NULL CHECK (segment IN ('COMBINED', 'INTRADAY', 'DELIVERY', 'LEGACY')),
                starting_capital REAL NOT NULL,
                opening_equity REAL NOT NULL,
                ending_cash REAL NOT NULL,
                long_market_value REAL NOT NULL,
                short_liability REAL NOT NULL,
                ending_equity REAL NOT NULL,
                available_cash REAL NOT NULL,
                daily_realised_pnl REAL NOT NULL,
                cumulative_realised_pnl REAL NOT NULL,
                unrealised_pnl REAL NOT NULL,
                daily_pnl REAL NOT NULL,
                total_pnl REAL NOT NULL,
                day_turnover REAL NOT NULL,
                day_charges REAL NOT NULL,
                cumulative_charges REAL NOT NULL,
                trades_count INTEGER NOT NULL,
                buy_count INTEGER NOT NULL,
                sell_count INTEGER NOT NULL,
                open_positions_count INTEGER NOT NULL,
                valuation_source TEXT NOT NULL DEFAULT '',
                updated_at_ist TEXT NOT NULL,
                PRIMARY KEY (trading_date, segment)
            )
            """
        )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_paper_daily_history_seg_date ON paper_daily_history(segment, trading_date)"
        )
        has_account = connection.execute("SELECT 1 FROM paper_account WHERE id = 1").fetchone() is not None
        has_history = connection.execute("SELECT 1 FROM paper_daily_history LIMIT 1").fetchone() is not None
        if has_account and not has_history:
            _consolidate_daily_history_conn(connection)


_DAILY_HISTORY_UPSERT_SQL = """
INSERT INTO paper_daily_history (
    trading_date, segment, starting_capital, opening_equity,
    ending_cash, long_market_value, short_liability, ending_equity,
    available_cash, daily_realised_pnl, cumulative_realised_pnl,
    unrealised_pnl, daily_pnl, total_pnl, day_turnover, day_charges,
    cumulative_charges, trades_count, buy_count, sell_count,
    open_positions_count, valuation_source, updated_at_ist
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
ON CONFLICT(trading_date, segment) DO UPDATE SET
    starting_capital = excluded.starting_capital,
    opening_equity = excluded.opening_equity,
    ending_cash = excluded.ending_cash,
    long_market_value = excluded.long_market_value,
    short_liability = excluded.short_liability,
    ending_equity = excluded.ending_equity,
    available_cash = excluded.available_cash,
    daily_realised_pnl = excluded.daily_realised_pnl,
    cumulative_realised_pnl = excluded.cumulative_realised_pnl,
    unrealised_pnl = excluded.unrealised_pnl,
    daily_pnl = excluded.daily_pnl,
    total_pnl = excluded.total_pnl,
    day_turnover = excluded.day_turnover,
    day_charges = excluded.day_charges,
    cumulative_charges = excluded.cumulative_charges,
    trades_count = excluded.trades_count,
    buy_count = excluded.buy_count,
    sell_count = excluded.sell_count,
    open_positions_count = excluded.open_positions_count,
    valuation_source = excluded.valuation_source,
    updated_at_ist = excluded.updated_at_ist
"""


def _daily_history_row_params(row: dict) -> tuple:
    return (
        str(row["trading_date"]),
        str(row["segment"]),
        float(row["starting_capital"]),
        float(row["opening_equity"]),
        float(row["ending_cash"]),
        float(row["long_market_value"]),
        float(row["short_liability"]),
        float(row["ending_equity"]),
        float(row["available_cash"]),
        float(row["daily_realised_pnl"]),
        float(row["cumulative_realised_pnl"]),
        float(row["unrealised_pnl"]),
        float(row["daily_pnl"]),
        float(row["total_pnl"]),
        float(row["day_turnover"]),
        float(row["day_charges"]),
        float(row["cumulative_charges"]),
        int(row["trades_count"]),
        int(row["buy_count"]),
        int(row["sell_count"]),
        int(row["open_positions_count"]),
        str(row.get("valuation_source") or ""),
        str(row["updated_at_ist"]),
    )


def _consolidate_daily_history_conn(
    connection: sqlite3.Connection,
    market_prices: dict[str, float] | None = None,
    as_of_date: str | None = None,
) -> list[dict]:
    """Consolidate every IST trading day's ending balance, cash, and P&L into memory."""
    account_row = connection.execute("SELECT * FROM paper_account WHERE id = 1").fetchone()
    if not account_row:
        return []
    account = dict(account_row)
    initial_cash = float(account["initial_cash"])
    segment_capitals = _segment_capitals_from_account(account)
    segment_margins = _segment_margins_from_account(account)
    target_date = _extract_ist_date(as_of_date) if as_of_date else _today_ist()
    if not target_date:
        target_date = _today_ist()
    now_ist = _now_ist()

    all_fills = [
        dict(row)
        for row in connection.execute("SELECT * FROM paper_fills ORDER BY id").fetchall()
    ]
    fills_by_date: dict[str, list[dict]] = {}
    for fill in all_fills:
        fill_date = _extract_ist_date(fill.get("timestamp_ist")) or target_date
        if fill_date <= target_date:
            fills_by_date.setdefault(fill_date, []).append(fill)

    existing_rows = [
        dict(row)
        for row in connection.execute(
            "SELECT * FROM paper_daily_history ORDER BY trading_date, segment"
        ).fetchall()
    ]
    existing_by_key: dict[tuple[str, str], dict] = {
        (str(row["trading_date"]), str(row["segment"])): row
        for row in existing_rows
    }

    candidate_dates: set[str] = {target_date}
    candidate_dates.update(fills_by_date.keys())
    for day, _seg in existing_by_key:
        if day <= target_date:
            candidate_dates.add(day)
    created_date = _extract_ist_date(account.get("created_at"))
    if created_date and created_date <= target_date:
        candidate_dates.add(created_date)

    live_clean: dict[str, float] = {}
    if market_prices:
        for raw_sym, raw_px in market_prices.items():
            px = _finite_or_none(raw_px)
            if px is None or px <= 0:
                continue
            try:
                live_clean[normalize_symbol(raw_sym)] = float(px)
            except ValueError:
                continue

    cumulative_fills: list[dict] = []
    last_fill_prices: dict[str, float] = {}
    cum_charges: dict[str, float] = {seg: 0.0 for seg in DAILY_HISTORY_SEGMENTS}
    prev_by_seg: dict[str, dict] = {}
    combined_rows: list[dict] = []

    for date_str in sorted(candidate_dates):
        day_fills = fills_by_date.get(date_str, [])
        cumulative_fills.extend(day_fills)

        day_stats: dict[str, dict[str, float | int]] = {
            seg: {"trades": 0, "buys": 0, "sells": 0, "turnover": 0.0, "charges": 0.0}
            for seg in DAILY_HISTORY_SEGMENTS
        }
        for fill in day_fills:
            sym = normalize_symbol(fill["symbol"])
            px = _finite_or_none(fill.get("fill_price"))
            if px is not None and px > 0:
                last_fill_prices[sym] = float(px)
            seg = str(fill.get("segment") or "LEGACY").strip().upper()
            if seg not in TRADING_SEGMENTS:
                seg = "LEGACY"
            side = str(fill.get("side") or "").strip().upper()
            gross = float(fill.get("gross") or 0.0)
            charges = float(fill.get("charges") or 0.0)
            for bucket in (seg, "COMBINED"):
                day_stats[bucket]["trades"] += 1
                if side == "BUY":
                    day_stats[bucket]["buys"] += 1
                elif side == "SELL":
                    day_stats[bucket]["sells"] += 1
                day_stats[bucket]["turnover"] += gross
                day_stats[bucket]["charges"] += charges

        for seg in DAILY_HISTORY_SEGMENTS:
            cum_charges[seg] = _money(cum_charges[seg] + float(day_stats[seg]["charges"]))

        existing_complete = (
            date_str < target_date
            and all((date_str, seg) in existing_by_key for seg in DAILY_HISTORY_SEGMENTS)
        )
        if existing_complete:
            stored_combined = existing_by_key[(date_str, "COMBINED")]
            if (
                int(stored_combined["trades_count"]) == int(day_stats["COMBINED"]["trades"])
                and abs(float(stored_combined["cumulative_charges"]) - cum_charges["COMBINED"]) <= 0.01
            ):
                for seg in DAILY_HISTORY_SEGMENTS:
                    preserved = dict(existing_by_key[(date_str, seg)])
                    prev = prev_by_seg.get(seg)
                    expected_open = (
                        _money(float(prev["ending_equity"]))
                        if prev is not None
                        else _money(float(preserved["starting_capital"]))
                    )
                    expected_daily_realised = (
                        _money(float(preserved["cumulative_realised_pnl"]) - float(prev["cumulative_realised_pnl"]))
                        if prev is not None
                        else _money(float(preserved["cumulative_realised_pnl"]))
                    )
                    expected_daily_pnl = (
                        _money(float(preserved["total_pnl"]) - float(prev["total_pnl"]))
                        if prev is not None
                        else _money(float(preserved["total_pnl"]))
                    )
                    if (
                        abs(float(preserved["opening_equity"]) - expected_open) > 0.005
                        or abs(float(preserved["daily_realised_pnl"]) - expected_daily_realised) > 0.005
                        or abs(float(preserved["daily_pnl"]) - expected_daily_pnl) > 0.005
                    ):
                        preserved["opening_equity"] = expected_open
                        preserved["daily_realised_pnl"] = expected_daily_realised
                        preserved["daily_pnl"] = expected_daily_pnl
                        preserved["updated_at_ist"] = now_ist
                        connection.execute(_DAILY_HISTORY_UPSERT_SQL, _daily_history_row_params(preserved))
                    prev_by_seg[seg] = preserved
                    if seg == "COMBINED":
                        combined_rows.append(preserved)
                continue

        if date_str == target_date and market_prices is not None:
            marks = {**last_fill_prices, **live_clean}
        else:
            marks = dict(last_fill_prices)

        portfolio = calculate_segmented_portfolio(
            initial_cash,
            cumulative_fills,
            market_prices=marks,
            segment_capitals=segment_capitals,
            segment_margins=segment_margins,
        )
        open_symbols = {
            sym
            for seg in TRADING_SEGMENTS
            for sym in portfolio["segments"][seg]["positions"]
        }
        if date_str == target_date and market_prices is not None:
            if not open_symbols or open_symbols.issubset(live_clean.keys()):
                valuation_source = "LIVE_MARK"
            elif open_symbols.intersection(live_clean.keys()):
                valuation_source = "PARTIAL_LIVE_MARK"
            else:
                valuation_source = "FILL_PRICE_REPLAY"
        else:
            valuation_source = "FILL_PRICE_REPLAY"

        for seg in DAILY_HISTORY_SEGMENTS:
            if seg == "COMBINED":
                snap = portfolio
                start_cap = _money(initial_cash)
                open_pos_count = sum(
                    len(portfolio["segments"][book]["positions"])
                    for book in TRADING_SEGMENTS
                )
            else:
                snap = portfolio["segments"][seg]
                start_cap = _money(segment_capitals[seg])
                open_pos_count = len(snap["positions"])

            cum_realised = _money(float(snap["realised_pnl"]))
            unrealised = _money(float(snap["unrealised_pnl"]))
            total_pnl = _money(cum_realised + unrealised)
            prev = prev_by_seg.get(seg)
            opening_equity = _money(float(prev["ending_equity"])) if prev is not None else start_cap
            daily_realised = (
                _money(cum_realised - float(prev["cumulative_realised_pnl"]))
                if prev is not None
                else cum_realised
            )
            daily_pnl = (
                _money(total_pnl - float(prev["total_pnl"]))
                if prev is not None
                else total_pnl
            )
            stats = day_stats[seg]
            row_dict = {
                "trading_date": date_str,
                "segment": seg,
                "starting_capital": start_cap,
                "opening_equity": opening_equity,
                "ending_cash": _money(float(snap["cash"])),
                "long_market_value": _money(float(snap["long_market_value"])),
                "short_liability": _money(float(snap["short_liability"])),
                "ending_equity": _money(float(snap["equity"])),
                "available_cash": _money(float(snap["available_cash"])),
                "daily_realised_pnl": daily_realised,
                "cumulative_realised_pnl": cum_realised,
                "unrealised_pnl": unrealised,
                "daily_pnl": daily_pnl,
                "total_pnl": total_pnl,
                "day_turnover": _money(float(stats["turnover"])),
                "day_charges": _money(float(stats["charges"])),
                "cumulative_charges": cum_charges[seg],
                "trades_count": int(stats["trades"]),
                "buy_count": int(stats["buys"]),
                "sell_count": int(stats["sells"]),
                "open_positions_count": int(open_pos_count),
                "valuation_source": valuation_source,
                "updated_at_ist": now_ist,
            }
            connection.execute(_DAILY_HISTORY_UPSERT_SQL, _daily_history_row_params(row_dict))
            prev_by_seg[seg] = row_dict
            if seg == "COMBINED":
                combined_rows.append(row_dict)

    return combined_rows


def _export_account_memory_conn(connection: sqlite3.Connection) -> dict:
    account_row = connection.execute("SELECT * FROM paper_account WHERE id = 1").fetchone()
    fills = [
        dict(row)
        for row in connection.execute("SELECT * FROM paper_fills ORDER BY id").fetchall()
    ]
    daily_history = [
        dict(row)
        for row in connection.execute(
            "SELECT * FROM paper_daily_history ORDER BY trading_date, segment"
        ).fetchall()
    ]
    return {
        "schema_version": MEMORY_SCHEMA_VERSION,
        "exported_at_ist": _now_ist(),
        "account": dict(account_row) if account_row else None,
        "fills": fills,
        "daily_history": daily_history,
    }


def export_account_memory() -> dict:
    """Export the full paper-trading account, fills, and consolidated daily history."""
    init_db()
    with _connection() as connection:
        return _export_account_memory_conn(connection)


def _persist_account_memory_snapshot(sync_drive: bool | None = None) -> dict:
    """Persist local JSON memory and mirror to Google Drive when configured."""
    payload = export_account_memory()
    memory_path = _memory_snapshot_path()
    _atomic_write_json(memory_path, payload)
    result = {
        "local_path": str(memory_path),
        "local_saved": True,
        "drive_configured": False,
        "drive_synced": False,
        "drive_error": None,
        "exported_at_ist": payload["exported_at_ist"],
    }
    if not _drive_sync_enabled(sync_drive):
        return result
    result["drive_configured"] = True
    try:
        from persistent_store import GoogleDriveStore

        upload = GoogleDriveStore().upload_or_update(
            memory_path,
            REMOTE_MEMORY_PATH,
            mime_type="application/json",
        )
        result["drive_synced"] = upload.get("status") == "OK"
        if not result["drive_synced"]:
            result["drive_error"] = str(upload)
    except Exception as exc:
        result["drive_error"] = f"{type(exc).__name__}: {exc}"
    return result


def _download_drive_memory_payload() -> tuple[dict | None, str | None]:
    """Download paper-trading account memory from Google Drive when available."""
    try:
        from persistent_store import GoogleDriveStore, download_drive_file_with_retry
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"
    try:
        store = GoogleDriveStore()
        parent = store.root_id
        parts = REMOTE_MEMORY_PATH.strip("/").split("/")
        for part in parts[:-1]:
            hit = store._find_child(parent, part, "application/vnd.google-apps.folder")
            if not hit:
                return None, None
            parent = hit["id"]
        file_item = store._find_child(parent, parts[-1])
        if not file_item:
            return None, None
        with tempfile.TemporaryDirectory() as tmp_dir:
            dest = Path(tmp_dir) / parts[-1]
            download_drive_file_with_retry(
                store.service, file_item["id"], dest, "paper_trading_memory_download"
            )
            payload = json.loads(dest.read_text(encoding="utf-8"))
        return (payload if isinstance(payload, dict) else None), None
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"


def _is_drive_permission_error(exc: Exception) -> bool:
    detail = f"{type(exc).__name__}: {exc}".lower()
    return (
        "insufficientfilepermissions" in detail
        or "insufficient permissions" in detail
        or "cannotdelete" in detail
        or "http 403" in detail
        or "httperror 403" in detail
        or "<httperror 403" in detail
    )


def _delete_drive_memory_file(sync_drive: bool | None = None) -> dict:
    """Delete or tombstone-overwrite the durable paper-trading memory file on Google Drive."""
    result = {
        "drive_configured": False,
        "drive_deleted": False,
        "drive_wipe_method": None,
        "drive_error": None,
    }
    if not _drive_sync_enabled(sync_drive):
        return result
    result["drive_configured"] = True
    try:
        from persistent_store import GoogleDriveStore

        store = GoogleDriveStore()
        try:
            delete = store.delete_file(REMOTE_MEMORY_PATH)
            result["drive_deleted"] = delete.get("status") in {"OK", "MISSING"}
            if result["drive_deleted"]:
                result["drive_wipe_method"] = "deleted"
            else:
                result["drive_error"] = str(delete)
        except Exception as exc:
            if not _is_drive_permission_error(exc):
                raise
            # Service accounts with Editor access on a user-owned Drive folder
            # cannot hard-delete or trash owner-created files, but can overwrite
            # the existing file contents with an explicit wiped tombstone.
            tombstone = {
                "version": 1,
                "wiped": True,
                "wiped_at_ist": _now_ist(),
                "account": None,
                "fills": [],
                "daily_history": [],
            }
            with tempfile.TemporaryDirectory() as tmp_dir:
                tombstone_path = Path(tmp_dir) / _memory_snapshot_path().name
                tombstone_path.write_text(json.dumps(tombstone, indent=2), encoding="utf-8")
                upload = store.upload_or_update(
                    tombstone_path,
                    REMOTE_MEMORY_PATH,
                    mime_type="application/json",
                )
            if upload.get("status") == "OK":
                result["drive_deleted"] = True
                result["drive_wipe_method"] = "overwritten_tombstone"
            else:
                result["drive_error"] = f"{type(exc).__name__}: {exc} (fallback upload returned {upload})"
    except Exception as exc:
        result["drive_error"] = f"{type(exc).__name__}: {exc}"
    return result


_FILL_INSERT_COLUMNS = (
    "id", "timestamp_ist", "symbol", "segment", "side", "quantity",
    "reference_price", "fill_price", "gross", "charges", "brokerage",
    "stt", "stamp_duty", "exchange_charges", "sebi_charges", "ipft_charges",
    "gst", "charge_model_version", "source", "quote_timestamp",
    "prediction_signal", "prediction_probability_up",
    "prediction_expected_return", "prediction_model_version",
    "prediction_decision_timestamp", "prediction_horizon_min",
)


def import_account_memory(payload: dict, mode: str = "merge_if_newer") -> dict:
    """Restore or merge exported account memory into SQLite."""
    if mode not in {"merge_if_newer", "replace"}:
        raise ValueError("Import mode must be 'merge_if_newer' or 'replace'.")
    if not isinstance(payload, dict):
        return {"imported": False, "reason": "NO_ACCOUNT_IN_PAYLOAD"}
    if payload.get("wiped") or not isinstance(payload.get("account"), dict):
        return {
            "imported": False,
            "reason": "WIPED_ON_REMOTE" if payload.get("wiped") else "NO_ACCOUNT_IN_PAYLOAD",
        }

    remote_account = dict(payload["account"])
    remote_fills = [dict(row) for row in (payload.get("fills") or []) if isinstance(row, dict)]
    remote_history = [dict(row) for row in (payload.get("daily_history") or []) if isinstance(row, dict)]
    remote_created = str(remote_account.get("created_at") or "")
    init_db()

    imported_fills = 0
    imported_history = 0
    replaced = False

    with _connection() as connection:
        connection.execute("BEGIN IMMEDIATE")
        local_row = connection.execute("SELECT * FROM paper_account WHERE id = 1").fetchone()
        if local_row is None or mode == "replace" or remote_created > str(local_row["created_at"] or ""):
            connection.execute("DELETE FROM paper_daily_history")
            connection.execute("DELETE FROM paper_fills")
            connection.execute("DELETE FROM paper_account")
            capitals = _segment_capitals_from_account(remote_account)
            margins = _segment_margins_from_account(remote_account)
            connection.execute(
                """
                INSERT INTO paper_account(
                    id, initial_cash, fee_bps, slippage_bps, created_at,
                    intraday_initial_cash, delivery_initial_cash, legacy_initial_cash,
                    intraday_margin_multiplier
                ) VALUES (1, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    float(remote_account["initial_cash"]),
                    float(remote_account["fee_bps"]),
                    float(remote_account["slippage_bps"]),
                    remote_created or _now_ist(),
                    capitals["INTRADAY"],
                    capitals["DELIVERY"],
                    capitals["LEGACY"],
                    margins["INTRADAY"],
                ),
            )
            placeholders = ", ".join(["?"] * len(_FILL_INSERT_COLUMNS))
            col_list = ", ".join(_FILL_INSERT_COLUMNS)
            for fill in sorted(remote_fills, key=lambda item: int(item.get("id") or 0)):
                connection.execute(
                    f"INSERT INTO paper_fills({col_list}) VALUES ({placeholders})",
                    tuple(fill.get(col) for col in _FILL_INSERT_COLUMNS),
                )
                imported_fills += 1
            for hrow in remote_history:
                if str(hrow.get("segment") or "") in DAILY_HISTORY_SEGMENTS:
                    connection.execute(_DAILY_HISTORY_UPSERT_SQL, _daily_history_row_params(hrow))
                    imported_history += 1
            if not remote_history:
                _consolidate_daily_history_conn(connection)
            replaced = True
        elif remote_created < str(local_row["created_at"] or ""):
            return {"imported": False, "reason": "LOCAL_RESET_NEWER"}
        else:
            existing_ids = {
                int(row["id"])
                for row in connection.execute("SELECT id FROM paper_fills").fetchall()
            }
            placeholders = ", ".join(["?"] * len(_FILL_INSERT_COLUMNS))
            col_list = ", ".join(_FILL_INSERT_COLUMNS)
            for fill in sorted(remote_fills, key=lambda item: int(item.get("id") or 0)):
                fill_id = int(fill["id"])
                if fill_id not in existing_ids:
                    connection.execute(
                        f"INSERT INTO paper_fills({col_list}) VALUES ({placeholders})",
                        tuple(fill.get(col) for col in _FILL_INSERT_COLUMNS),
                    )
                    existing_ids.add(fill_id)
                    imported_fills += 1
            existing_hist = {
                (str(row["trading_date"]), str(row["segment"])): str(row["updated_at_ist"])
                for row in connection.execute(
                    "SELECT trading_date, segment, updated_at_ist FROM paper_daily_history"
                ).fetchall()
            }
            for hrow in remote_history:
                seg = str(hrow.get("segment") or "")
                day = str(hrow.get("trading_date") or "")
                if seg not in DAILY_HISTORY_SEGMENTS or not day:
                    continue
                key = (day, seg)
                if key not in existing_hist or str(hrow.get("updated_at_ist") or "") > existing_hist[key]:
                    connection.execute(_DAILY_HISTORY_UPSERT_SQL, _daily_history_row_params(hrow))
                    imported_history += 1
            if imported_fills > 0:
                _consolidate_daily_history_conn(connection)

    changed = replaced or imported_fills > 0 or imported_history > 0
    if changed:
        _atomic_write_json(_memory_snapshot_path(), export_account_memory())
    return {
        "imported": changed,
        "replaced": replaced,
        "imported_fills": imported_fills,
        "imported_history_rows": imported_history,
    }


def hydrate_account_memory(
    force: bool = False,
    sync_drive: bool | None = None,
) -> dict:
    """Restore paper account, fills, and daily history from Drive or local JSON backup."""
    init_db()
    with _connection() as connection:
        has_local_account = connection.execute(
            "SELECT 1 FROM paper_account WHERE id = 1"
        ).fetchone() is not None

    status = {
        "hydrated": False,
        "source": "sqlite" if has_local_account else "none",
        "drive_configured": _drive_sync_enabled(sync_drive),
        "drive_error": None,
    }
    if has_local_account and not force and not status["drive_configured"]:
        return status

    local_json = _memory_snapshot_path()
    if not has_local_account and local_json.exists():
        try:
            local_payload = json.loads(local_json.read_text(encoding="utf-8"))
            res = import_account_memory(local_payload, mode="merge_if_newer")
            if res.get("imported"):
                status["hydrated"] = True
                status["source"] = "local_json"
                has_local_account = True
        except Exception:
            pass

    if status["drive_configured"] and (not has_local_account or force):
        remote_payload, drive_error = _download_drive_memory_payload()
        if drive_error:
            status["drive_error"] = drive_error
        elif remote_payload is not None:
            res = import_account_memory(remote_payload, mode="merge_if_newer")
            if res.get("imported"):
                status["hydrated"] = True
                status["source"] = "drive"
    return status


def consolidate_daily_history(
    market_prices: dict[str, float] | None = None,
    as_of_date: str | None = None,
    sync_drive: bool | None = None,
) -> list[dict]:
    """Consolidate and persist daily paper-trading balance & P&L snapshots."""
    init_db()
    with _connection() as connection:
        connection.execute("BEGIN IMMEDIATE")
        rows = _consolidate_daily_history_conn(
            connection,
            market_prices=market_prices,
            as_of_date=as_of_date,
        )
    if rows:
        _persist_account_memory_snapshot(sync_drive=sync_drive)
    return rows


def get_daily_history(
    segment: str = "COMBINED",
    limit: int | None = None,
    consolidate: bool = True,
    market_prices: dict[str, float] | None = None,
    as_of_date: str | None = None,
    sync_drive: bool | None = None,
) -> list[dict]:
    """Fetch consolidated daily balance and P&L history for a track or COMBINED."""
    normalized = str(segment or "COMBINED").strip().upper()
    if normalized != "ALL" and normalized not in DAILY_HISTORY_SEGMENTS:
        raise ValueError("Segment must be COMBINED, INTRADAY, DELIVERY, LEGACY or ALL.")
    init_db()
    if consolidate:
        consolidate_daily_history(
            market_prices=market_prices,
            as_of_date=as_of_date,
            sync_drive=sync_drive,
        )
    query = "SELECT * FROM paper_daily_history"
    params: list = []
    if normalized != "ALL":
        query += " WHERE segment = ?"
        params.append(normalized)
    query += " ORDER BY trading_date DESC, segment ASC"
    if limit is not None:
        query += " LIMIT ?"
        params.append(max(1, int(limit)))
    with _connection() as connection:
        rows = connection.execute(query, tuple(params)).fetchall()
    return [dict(row) for row in rows]


def sync_account_memory(
    market_prices: dict[str, float] | None = None,
    force_pull: bool = True,
    sync_drive: bool | None = None,
) -> dict:
    """Pull newer remote memory, consolidate today's history, and push snapshot."""
    hydrate_res = hydrate_account_memory(force=force_pull, sync_drive=sync_drive)
    rows = consolidate_daily_history(market_prices=market_prices, sync_drive=False)
    persist_res = _persist_account_memory_snapshot(sync_drive=sync_drive)
    return {
        "hydrated": hydrate_res,
        "days_consolidated": len(rows),
        "persist": persist_res,
    }


def get_account_memory(
    market_prices: dict[str, float] | None = None,
    consolidate: bool = True,
    hydrate: bool = True,
    sync_drive: bool | None = None,
) -> dict:
    """Fetch full paper trading account memory: account, live portfolio, and daily history."""
    hydrate_info = (
        hydrate_account_memory(force=False, sync_drive=sync_drive)
        if hydrate
        else {"hydrated": False, "source": "skipped", "drive_configured": _drive_sync_enabled(sync_drive)}
    )
    account = get_account(hydrate=False)
    if account is None:
        return {
            "account": None,
            "portfolio": None,
            "daily_history": [],
            "daily_history_by_segment": {seg: [] for seg in DAILY_HISTORY_SEGMENTS},
            "fills_count": 0,
            "days_recorded": 0,
            "memory_path": str(_memory_snapshot_path()),
            "hydrate": hydrate_info,
        }

    if consolidate:
        consolidate_daily_history(market_prices=market_prices, sync_drive=sync_drive)

    fills = list_fills()
    portfolio = calculate_segmented_portfolio(
        float(account["initial_cash"]),
        fills,
        market_prices=market_prices,
        segment_capitals=_segment_capitals_from_account(account),
        segment_margins=_segment_margins_from_account(account),
    )
    all_rows = get_daily_history(segment="ALL", consolidate=False)
    by_segment: dict[str, list[dict]] = {seg: [] for seg in DAILY_HISTORY_SEGMENTS}
    for row in all_rows:
        seg = str(row.get("segment") or "")
        if seg in by_segment:
            by_segment[seg].append(row)
    return {
        "account": account,
        "portfolio": portfolio,
        "daily_history": by_segment["COMBINED"],
        "daily_history_by_segment": by_segment,
        "fills_count": len(fills),
        "days_recorded": len(by_segment["COMBINED"]),
        "memory_path": str(_memory_snapshot_path()),
        "hydrate": hydrate_info,
    }


def get_account(hydrate: bool = True) -> dict | None:
    init_db()
    with _connection() as connection:
        row = connection.execute("SELECT * FROM paper_account WHERE id = 1").fetchone()
    if row is None and hydrate:
        hydrate_account_memory(force=False)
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
        _consolidate_daily_history_conn(connection)
    _persist_account_memory_snapshot()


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
    _persist_account_memory_snapshot()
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
        _consolidate_daily_history_conn(connection, market_prices=market_prices)
    _persist_account_memory_snapshot()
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
        _consolidate_daily_history_conn(connection)
    _persist_account_memory_snapshot()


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
    _persist_account_memory_snapshot()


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
        connection.execute("DELETE FROM paper_daily_history")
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
        _consolidate_daily_history_conn(connection)
    _persist_account_memory_snapshot()


def delete_account_memory(
    create_fresh: bool = True,
    initial_cash: float = DEFAULT_CAPITAL,
    fee_bps: float = DEFAULT_FEE_BPS,
    slippage_bps: float = DEFAULT_SLIPPAGE_BPS,
    intraday_margin_multiplier: float = 1.0,
    sync_drive: bool | None = None,
) -> dict:
    """Permanently delete paper-trading memory locally and in Google Drive.

    Clears the SQLite account, fills and daily history, removes the local JSON
    snapshot, and deletes the Drive memory file. When ``create_fresh`` is true a
    clean default account is created afterwards so the desk is ready to use.
    """
    init_db()
    with _connection() as connection:
        connection.execute("BEGIN IMMEDIATE")
        connection.execute("DELETE FROM paper_daily_history")
        connection.execute("DELETE FROM paper_fills")
        connection.execute("DELETE FROM paper_account")

    memory_path = _memory_snapshot_path()
    local_deleted = False
    try:
        memory_path.unlink(missing_ok=True)
        local_deleted = not memory_path.exists()
    except OSError:
        local_deleted = False

    drive_result = _delete_drive_memory_file(sync_drive=sync_drive)

    created = False
    if create_fresh:
        create_account(
            initial_cash,
            fee_bps,
            slippage_bps,
            intraday_margin_multiplier=intraday_margin_multiplier,
        )
        # create_account persists locally; mirror the fresh snapshot explicitly
        # so the durable Drive copy reflects the deletion immediately.
        _persist_account_memory_snapshot(sync_drive=sync_drive)
        created = True

    return {
        "deleted": True,
        "created": created,
        "local_memory_path": str(memory_path),
        "local_deleted": local_deleted,
        **drive_result,
    }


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
    enforce_friction_filter: bool = False,
    bar_completed: bool | None = None,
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
        if enforce_friction_filter and (increased_long or increased_short):
            friction_check = evaluate_friction_entry_filter(
                model.get("expected_return"),
                side=direction,
                segment=selected_segment,
                turnover=gross,
                brokerage_bps=fee_bps,
                slippage_bps=slippage_bps,
            )
            if not friction_check["passed"]:
                raise ValueError(f"Entry blocked by friction filter: {friction_check['reason']}")

        cursor = connection.execute(
            """
            INSERT INTO paper_fills(
                timestamp_ist, symbol, segment, side, quantity, reference_price, fill_price,
                gross, charges, brokerage, stt, stamp_duty, exchange_charges,
                sebi_charges, ipft_charges, gst, charge_model_version,
                source, quote_timestamp, bar_completed, prediction_signal,
                prediction_probability_up, prediction_expected_return,
                prediction_model_version, prediction_decision_timestamp,
                prediction_horizon_min
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                1 if (True if bar_completed is None else bool(bar_completed)) else 0,
                str(model.get("signal") or ""),
                _finite_or_none(model.get("probability_up")),
                _finite_or_none(model.get("expected_return")),
                str(model.get("model_version") or ""),
                str(model.get("decision_timestamp") or ""),
                _int_or_none(model.get("horizon_min")),
            ),
        )
        row = connection.execute("SELECT * FROM paper_fills WHERE id = ?", (cursor.lastrowid,)).fetchone()
        _consolidate_daily_history_conn(connection, market_prices=mark_prices)
        connection.commit()
        fill_record = dict(row)
        fill_record["bar_completed"] = bool(fill_record.get("bar_completed", 1))
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()
    _persist_account_memory_snapshot()
    return fill_record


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


def build_delivery_forecast_rows(delivery_forecast: dict) -> list[dict]:
    """Build display rows for the Delivery 7-session OHLC forecast table."""
    forecast = delivery_forecast or {}
    forecasts = forecast.get("forecasts", []) or []
    target_dates = forecast.get("target_sessions", []) or []
    anchor_close = _finite_or_none(forecast.get("anchor_close"))

    rows = []
    for index, item in enumerate(forecasts):
        session = target_dates[index] if index < len(target_dates) else "—"
        if session not in (None, "", "—"):
            try:
                session = pd.Timestamp(session).strftime("%a, %d %b")
            except (TypeError, ValueError):
                session = "—"

        close = _finite_or_none(item.get("close"))
        move = (
            (close - anchor_close) / anchor_close * 100.0
            if close is not None and anchor_close and anchor_close > 0
            else None
        )
        p_up = _finite_or_none(item.get("probability_up"))
        skill = _finite_or_none(item.get("mean_mae_skill_vs_median"))
        horizon = _int_or_none(item.get("horizon")) or index + 1

        rows.append({
            "Horizon": f"+{horizon}d",
            "Session": session,
            "Open": _finite_or_none(item.get("open")),
            "High": _finite_or_none(item.get("high")),
            "Low": _finite_or_none(item.get("low")),
            "Close": close,
            "Move vs Spot": move,
            "P(up)": p_up * 100.0 if p_up is not None else None,
            "Skill": skill * 100.0 if skill is not None else None,
        })
    return rows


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
    seed_marks: dict[str, float] | None = None,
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
    seeded = dict(seed_marks or {})
    to_fetch: list[str] = []
    for symbol in symbols:
        quote = None
        if symbol == selected_symbol:
            quote = _finite_or_none((selected_snapshot or {}).get("price"))
        if (quote is None or quote <= 0) and symbol in seeded and float(seeded[symbol]) > 0:
            quote = float(seeded[symbol])
        if quote is not None and quote > 0:
            prices[symbol] = float(quote)
        else:
            to_fetch.append(symbol)

    if to_fetch and snapshot_loader is not None:
        from concurrent.futures import ThreadPoolExecutor

        def _fetch_one(sym: str) -> tuple[str, float | None]:
            try:
                other = snapshot_loader(f"{sym}.NS", refresh_revision, False) or {}
                return sym, _finite_or_none(other.get("price"))
            except Exception:
                return sym, None

        if len(to_fetch) == 1:
            sym, q = _fetch_one(to_fetch[0])
            if q is not None and q > 0:
                prices[sym] = float(q)
        else:
            with ThreadPoolExecutor(max_workers=min(8, len(to_fetch))) as pool:
                for sym, q in pool.map(_fetch_one, to_fetch):
                    if q is not None and q > 0:
                        prices[sym] = float(q)
    return prices


def _open_positions_with_marks(
    state: dict,
    snapshot: dict | None,
    snapshot_loader,
    refresh_revision: int,
    seed_marks: dict[str, float] | None = None,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Fetch best available marks; unpriced positions fall back to entry basis."""
    rows = []
    market_prices: dict[str, float] = {}
    selected_symbol = str((snapshot or {}).get("symbol") or "").upper()
    seeded = dict(seed_marks or {})
    for symbol, position in state["positions"].items():
        mark = None
        quote_time = ""
        mark_source = "LIVE_QUOTE"
        if symbol == selected_symbol:
            mark = _finite_or_none((snapshot or {}).get("price"))
            quote_time = str((snapshot or {}).get("quote_timestamp") or "")
        if (mark is None or mark <= 0) and symbol in seeded and float(seeded[symbol]) > 0:
            mark = float(seeded[symbol])
            quote_time = "EOD / cached mark"
            mark_source = "EOD_MARK"
        if (mark is None or mark <= 0) and snapshot_loader is not None:
            try:
                other = snapshot_loader(f"{symbol}.NS", refresh_revision, False) or {}
                mark = _finite_or_none(other.get("price"))
                quote_time = str(other.get("quote_timestamp") or "")
                mark_source = "LIVE_QUOTE"
            except Exception:
                mark = None
        if mark is None or mark <= 0:
            mark = float(position["average_cost"])
            quote_time = "Entry basis (no usable market mark)"
            mark_source = "ENTRY_BASIS_FALLBACK"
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
    watch_symbols: list[str] | None = None,
) -> None:
    """Show live/last available marks for held shares and a compact NSE watchlist."""
    symbols = list(dict.fromkeys(
        [str(row.get("symbol") or "").upper() for row in fills]
        + (watch_symbols if watch_symbols is not None else
           ["RELIANCE", "TCS", "INFY", "HDFCBANK", "ICICIBANK", "SBIN", "BHARTIARTL", "ITC", "IDEA"])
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


def execute_position_action(
    symbol: str,
    position_qty: int,
    *,
    action: str,
    account: dict,
    segment: str,
    snapshot: dict | None = None,
    snapshot_loader=None,
    revision: int = 0,
    manual_price: float = 0.0,
    allow_stale: bool = False,
    market_prices: dict[str, float] | None = None,
    prediction: dict | None = None,
    margin_multiplier: float | None = None,
) -> dict:
    """Execute a 1-click exit/square-off or reverse order when a usable price is available."""
    root = normalize_symbol(symbol)
    sq = build_square_off_order(root, position_qty)
    if sq is None:
        raise ValueError(f"No open position in {root} to {action}.")
    mode = str(action or "square_off").strip().lower()
    if mode not in {"square_off", "exit", "reverse"}:
        raise ValueError("Action must be square_off, exit, or reverse.")
    side = str(sq["side"])
    qty = int(sq["quantity"]) * (2 if mode == "reverse" else 1)

    target_snapshot = snapshot if str((snapshot or {}).get("symbol") or "").upper() == root else None
    if target_snapshot is None and snapshot_loader is not None:
        try:
            target_snapshot = snapshot_loader(f"{root}.NS", revision, segment == "INTRADAY") or {}
        except Exception:
            target_snapshot = {}
    target_snapshot = target_snapshot or {}

    live_price = _finite_or_none(target_snapshot.get("price"))
    live_fresh = bool(target_snapshot.get("price_fresh"))
    manual_px = float(manual_price or 0.0)

    if manual_px > 0:
        ref_price = manual_px
        price_src = "MANUAL_REFERENCE"
        q_ts = "USER_ENTERED"
    elif live_price is not None and live_price > 0 and (live_fresh or allow_stale):
        ref_price = float(live_price)
        price_src = str(target_snapshot.get("source") or "")
        q_ts = str(target_snapshot.get("quote_timestamp") or "")
    else:
        reason = (
            "No usable reference price. Enter a manual price in the Order Ticket."
            if (live_price is None or live_price <= 0)
            else "Market is stale/closed. Enable 'Allow stale / after-hours LTP' or enter a manual price."
        )
        return {
            "executed": False,
            "symbol": root,
            "side": side,
            "quantity": qty,
            "reason": reason,
        }

    fill = place_order(
        root,
        side,
        qty,
        ref_price,
        account,
        source=price_src,
        quote_timestamp=q_ts,
        prediction=prediction or {},
        market_prices=market_prices,
        segment=segment,
        margin_multiplier=margin_multiplier,
        bar_completed=bool(target_snapshot.get("price_fresh")),
    )
    return {
        "executed": True,
        "symbol": root,
        "side": side,
        "quantity": qty,
        "fill": fill,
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


def _st_fragment_with_direct_call(func):
    """Apply ``st.fragment`` in a Streamlit run, but stay callable in unit tests.

    ``st.fragment`` returns ``None`` when there is no script run context, which
    would silently skip the view in direct (non-Streamlit) calls such as those in
    tests/test_paper_trading.py. In a real Streamlit run this is exactly
    ``st.fragment``; outside one, the original function runs eagerly.
    """
    fragment_func = st.fragment(func)

    @functools.wraps(func)
    def _call(*args, **kwargs):
        from streamlit.runtime.scriptrunner import get_script_run_ctx

        if get_script_run_ctx() is None:
            return func(*args, **kwargs)
        return fragment_func(*args, **kwargs)

    return _call


# Paper Trading is one sectional view: widget changes and order/settings
# mutations rerun only this desk via ``st.rerun(scope="fragment")``. The
# compatibility wrapper applies st.fragment during real Streamlit runs.
@_st_fragment_with_direct_call
@st.cache_data(ttl=120, show_spinner=False)
def _cached_delivery_strategy_context(refresh_revision: int = 0) -> dict:
    """Load latest blend_ma10_mom60 targets, health summary, and state cleanly."""
    del refresh_revision
    try:
        from blend_ma10_mom60_paper_bridge import load_delivery_strategy_context

        return load_delivery_strategy_context()
    except Exception:
        return {"targets_df": pd.DataFrame(), "health": {}, "state": {}, "signal_date": "", "source": "Unavailable"}


def _github_token(override: str | None = None) -> str | None:
    """Return a GitHub PAT with repo + workflow scope from override, env, or Streamlit secrets."""
    cleaned_override = str(override or "").strip()
    if cleaned_override:
        return cleaned_override
    for env_key in ("GITHUB_PAT", "GH_TOKEN", "GITHUB_TOKEN"):
        val = str(os.getenv(env_key) or "").strip()
        if val:
            return val
    try:
        for secret_key in ("GITHUB_PAT", "GH_TOKEN", "GITHUB_TOKEN"):
            val = str(st.secrets.get(secret_key) or "").strip()  # type: ignore[attr-defined]
            if val:
                return val
    except Exception:
        pass
    return None


def dispatch_wipe_memory_workflow(
    *,
    restart_fresh: bool = True,
    delivery_capital_inr: float = 10_000_000.0,
    reset_basket_state: bool = False,
    github_token: str | None = None,
    repo: str | None = None,
    ref: str = "main",
) -> tuple[bool, str]:
    """Trigger the GitHub Actions 'Wipe Paper-Trading Memory & Restart Fresh' workflow."""
    target_repo = str(repo or os.getenv("GITHUB_REPO", GITHUB_REPO)).strip() or GITHUB_REPO
    token = _github_token(github_token)
    if not token:
        return (
            False,
            "GitHub PAT not configured. Set GITHUB_PAT / GH_TOKEN in Streamlit secrets or enter a PAT with repo + workflow scope below.",
        )
    import requests

    url = f"https://api.github.com/repos/{target_repo}/actions/workflows/{WIPE_MEMORY_WORKFLOW}/dispatches"
    headers = {
        "Accept": "application/vnd.github+json",
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
    }
    payload = {
        "ref": ref,
        "inputs": {
            "confirm_phrase": "WIPE",
            "restart_mode": "restart_fresh" if restart_fresh else "leave_uninitialized",
            "delivery_capital_inr": str(max(0, int(round(float(delivery_capital_inr))))),
            "reset_basket_state": "true" if reset_basket_state else "false",
        },
    }
    try:
        resp = requests.post(url, headers=headers, json=payload, timeout=30)
    except Exception as exc:
        return False, f"GitHub request failed: {type(exc).__name__}: {exc}"
    if resp.status_code == 204:
        return True, f"https://github.com/{target_repo}/actions/workflows/{WIPE_MEMORY_WORKFLOW}"
    return False, f"GitHub API HTTP {resp.status_code}: {resp.text[:300]}"


def _render_github_wipe_workflow_controls(
    *,
    key_prefix: str,
    delivery_capital_default: float = 10_000_000.0,
    restart_fresh_default: bool = True,
    feedback_key: str = "paper_desk_feedback",
    rerun_scope: str | None = "fragment",
) -> None:
    """Render Streamlit controls to trigger the GitHub Actions Drive wipe workflow."""
    target_repo = str(os.getenv("GITHUB_REPO", GITHUB_REPO)).strip() or GITHUB_REPO
    workflow_url = f"https://github.com/{target_repo}/actions/workflows/{WIPE_MEMORY_WORKFLOW}"
    st.markdown("**GitHub Actions · Wipe Drive Memory via Owner OAuth**")
    st.caption(
        "Dispatches the repository's `Wipe Paper-Trading Memory & Restart Fresh` workflow "
        f"([open on GitHub]({workflow_url})), which uses `GOOGLE_OAUTH_TOKEN_JSON` to erase "
        "Drive memory even when this runtime only has read/editor service-account access."
    )
    gh_c1, gh_c2 = st.columns(2)
    gh_mode = gh_c1.radio(
        "GitHub workflow restart mode",
        ["Restart fresh with Delivery capital", "Leave uninitialized"],
        index=0 if restart_fresh_default else 1,
        key=f"{key_prefix}_gh_mode",
    )
    gh_restart_fresh = gh_mode == "Restart fresh with Delivery capital"
    gh_delivery_cap = gh_c2.number_input(
        "Workflow Delivery capital (₹)",
        min_value=1_000.0,
        value=max(1_000.0, float(delivery_capital_default)),
        step=50_000.0,
        disabled=not gh_restart_fresh,
        key=f"{key_prefix}_gh_delivery_cap",
    )
    gh_reset_basket = False if SWING_ONLY_UI else st.checkbox(
        "Also reset `blend_ma10_mom60_portfolio_state.json` on Drive",
        value=False,
        key=f"{key_prefix}_gh_reset_basket",
    )
    has_configured_pat = _github_token() is not None
    pat_override = st.text_input(
        "GitHub PAT (optional — already configured in secrets/env)" if has_configured_pat else "GitHub PAT (`repo` + `workflow` scope)",
        value="",
        type="password",
        key=f"{key_prefix}_gh_pat",
    )
    gh_confirm_key = f"{key_prefix}_gh_confirm"
    gh_confirm = st.checkbox(
        "Confirm dispatching GitHub workflow with `WIPE`.",
        key=gh_confirm_key,
    )
    if st.button(
        "Run GitHub Wipe Workflow",
        key=f"{key_prefix}_gh_btn",
        disabled=not gh_confirm,
        use_container_width=True,
    ):
        ok, detail = dispatch_wipe_memory_workflow(
            restart_fresh=gh_restart_fresh,
            delivery_capital_inr=float(gh_delivery_cap),
            reset_basket_state=bool(gh_reset_basket),
            github_token=pat_override,
        )
        st.session_state.pop(gh_confirm_key, None)
        st.session_state.pop(f"{key_prefix}_gh_pat", None)
        if ok:
            st.session_state[feedback_key] = (
                "success",
                f"GitHub Wipe Workflow triggered on `{target_repo}`. Track progress at {detail} and click '↻ Refresh Quotes' once it finishes (~20s).",
            )
        else:
            st.session_state[feedback_key] = ("error", f"Could not trigger GitHub Wipe Workflow: {detail}")
        if rerun_scope:
            st.rerun(scope=rerun_scope)
        else:
            st.rerun()


def _render_paper_desk_feedback() -> None:
    """Display and clear any pending Paper Trading Desk feedback banner."""
    feedback = st.session_state.pop("paper_desk_feedback", None)
    if isinstance(feedback, tuple) and len(feedback) == 2:
        fb_level, fb_msg = feedback
        if fb_level == "success":
            st.success(fb_msg)
        elif fb_level == "warning":
            st.warning(fb_msg)
        elif fb_level == "error":
            st.error(fb_msg)
        else:
            st.info(fb_msg)


def _render_wipe_memory_controls(account: dict, *, key_prefix: str) -> None:
    """Render permanent wipe-and-restart-fresh controls with unique widget keys."""
    st.caption(
        "Permanently erases every paper fill, daily history row, the local "
        "SQLite/JSON memory, and the Google Drive copy so you can restart completely fresh."
    )
    wipe_col1, wipe_col2 = st.columns(2)
    wipe_mode = wipe_col1.radio(
        "After wiping memory",
        ["Restart fresh with new capital", "Leave uninitialized (setup wizard)"],
        key=f"{key_prefix}_mode",
    )
    restart_fresh = wipe_mode == "Restart fresh with new capital"
    wipe_capital = wipe_col2.number_input(
        "Fresh starting capital (₹)",
        min_value=1_000.0,
        value=float(account["initial_cash"]),
        step=10_000.0,
        disabled=not restart_fresh,
        key=f"{key_prefix}_capital",
    )
    confirm_key = f"{key_prefix}_confirm"
    confirm_delete_memory = st.checkbox(
        "I understand this permanently deletes paper-trading memory on this runtime and connected Drive.",
        key=confirm_key,
    )
    if st.button(
        "Wipe memory & restart fresh" if restart_fresh else "Wipe memory completely",
        key=f"{key_prefix}_btn",
        type="primary",
        disabled=not confirm_delete_memory,
    ):
        try:
            delete_res = delete_account_memory(
                create_fresh=restart_fresh,
                initial_cash=float(wipe_capital),
                fee_bps=float(account["fee_bps"]),
                slippage_bps=float(account["slippage_bps"]),
                intraday_margin_multiplier=float(account.get("intraday_margin_multiplier") or 1.0),
            )
            if delete_res.get("drive_error") and not restart_fresh:
                # Keep hydration marked complete for this session so an un-wiped
                # Drive file is not immediately re-imported into the wiped local desk.
                st.session_state["paper_memory_hydrated"] = True
            else:
                st.session_state.pop("paper_memory_hydrated", None)
            st.session_state.pop("paper_memory_last_sync_sig", None)
            st.session_state.pop(confirm_key, None)
            if delete_res.get("drive_error"):
                st.session_state["paper_desk_feedback"] = (
                    "warning",
                    "Local memory wiped, but Google Drive could not be cleared with the current runtime credentials. "
                    "Run the 'Wipe Paper-Trading Memory & Restart Fresh' GitHub workflow (uses owner OAuth) or grant Editor access to the Drive service account. "
                    f"Detail: {delete_res['drive_error']}",
                )
            elif not delete_res.get("drive_configured"):
                st.session_state["paper_desk_feedback"] = (
                    "warning",
                    "Local paper memory wiped. Google Drive is not configured in this runtime — run the 'Wipe Paper-Trading Memory & Restart Fresh' GitHub workflow to erase Drive memory.",
                )
            else:
                msg = (
                    f"Paper-trading memory wiped cleanly and restarted fresh with ₹{float(wipe_capital):,.0f}."
                    if restart_fresh
                    else "Paper-trading memory wiped completely. Create a new account below when ready."
                )
                st.session_state["paper_desk_feedback"] = ("success", msg)
            st.rerun(scope="fragment")
        except Exception as exc:
            st.error(f"Could not delete paper-trading memory: {type(exc).__name__}: {exc}")

    st.divider()
    _render_github_wipe_workflow_controls(
        key_prefix=key_prefix,
        delivery_capital_default=float(account.get("delivery_initial_cash") or max(1_000.0, float(account["initial_cash"]) - DEFAULT_INTRADAY_ALLOCATION)),
        restart_fresh_default=restart_fresh,
    )


def _swing_paper_forecast(swing: dict, symbol: str, horizon: int, entry_value=None) -> tuple[dict, dict]:
    """Reuse the dashboard estimates. Paper friction takes a gross return as a fraction."""
    info = (swing.get("by_symbol") or {}).get(symbol)
    if (swing.get("status") != "READY" or not info or info.get("eligible_rank") is None
            or info.get("ca_review")):
        return {}, {}
    from swing_v3_1_preopen_scoring import DEFAULT_TRADE_INR, swing_prediction_table

    model = {
        "signal": f"SWING #{info['eligible_rank']} · {horizon}D",
        "model_version": swing.get("selection_version") or swing.get("version") or "v3.1_xgb_gpu",
        "decision_timestamp": swing.get("decision_timestamp"),
    }
    universe = swing.get("universe")
    if not isinstance(universe, pd.DataFrame) or universe.empty:
        return {}, model
    selected = universe.loc[universe["symbol"].eq(symbol)]
    if selected.empty:
        return {}, model
    amount = entry_value or swing.get("dhan_entry_inr") or DEFAULT_TRADE_INR
    row = swing_prediction_table(selected, swing["session_date"], amount).iloc[0].to_dict()
    gross = _finite_or_none(row.get(f"gross_return_{horizon}d_pct"))
    target = _finite_or_none(row.get(f"price_p50_{horizon}d"))
    if gross is not None and target is not None:
        model.update(expected_return=gross / 100.0, predicted_price=target)
    return row, model


def render_paper_trading(
    snapshot_loader,
    delivery_prediction_loader=None,
    available_symbols: list[str] | None = None,
    intraday_chart_loader=None,
    daily_history_loader=None,
    intraday_slot_prediction_loader=None,
    delivery_only: bool = False,
    swing_loader=None,
) -> None:
    """Render a broker-style two-column NSE cash-equity paper trading terminal."""
    init_db()
    if not st.session_state.get("paper_memory_hydrated"):
        # Pull the durable Google Drive copy on every fresh browser session so
        # all devices converge on the same account, fills, and daily history.
        hydrate_account_memory(force=_drive_sync_enabled())
        st.session_state["paper_memory_hydrated"] = True
    swing_mode = delivery_only and swing_loader is not None
    subtitle = ("Delivery portfolio · Simulated fills" if delivery_only
                else "Real-time fallback quotes · Isolated Intraday &amp; Delivery books")
    st.markdown(
        f"""
        <div class="trading-hero">
          <div>
            <div class="trading-eyebrow">NSE Cash Equity · Simulated Terminal</div>
            <div class="trading-title">Paper Trading <span style="color:#5eead4">Desk</span></div>
            <div class="trading-subtitle">{subtitle}</div>
          </div>
          <div>
            <span class="hero-status-chip">SIMULATION ONLY · NO REAL ORDERS</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    _render_paper_desk_feedback()

    account = get_account()
    if account is None:
        st.info("Create a virtual trading account to start. No real money is involved.")
        with st.form("paper_create_account"):
            capital = st.number_input("Starting virtual capital (₹)", min_value=1_000.0, value=DEFAULT_CAPITAL, step=10_000.0)
            c1, c2, c3 = st.columns(3)
            fee = c1.number_input("Brokerage (bps)", min_value=0.0, max_value=500.0, value=DEFAULT_FEE_BPS, step=1.0)
            slippage = c2.number_input("Slippage (bps)", min_value=0.0, max_value=500.0, value=DEFAULT_SLIPPAGE_BPS, step=1.0)
            if delivery_only:
                initial_margin = DEFAULT_INTRADAY_MARGIN_MULTIPLIER
                c3.caption(f"Delivery capital · ₹{max(0, capital - DEFAULT_INTRADAY_ALLOCATION):,.0f} "
                           f"after a separate reserve of up to ₹{DEFAULT_INTRADAY_ALLOCATION:,.0f}.")
            else:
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
                st.rerun(scope="fragment")
            except Exception as exc:
                st.error(f"Could not create paper account: {type(exc).__name__}: {exc}")
        with st.expander("Wipe Google Drive paper-trading memory via GitHub Workflow", expanded=False):
            _render_github_wipe_workflow_controls(
                key_prefix="paper_uninit_wipe",
                delivery_capital_default=10_000_000.0,
                restart_fresh_default=True,
            )
        return

    # Top track switcher + refresh + wipe memory controls
    track_col, refresh_col, wipe_col = st.columns([2.9, 0.95, 0.95])
    with track_col:
        if delivery_only:
            segment = "DELIVERY"
            st.markdown("**Delivery portfolio**")
        else:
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
                    else "📦 Delivery · blend_ma10_mom60 Top-50"
                ),
            ) or "INTRADAY"
    with refresh_col:
        refresh_pressed = st.button("↻ Refresh Quotes", type="primary", use_container_width=True)
    with wipe_col:
        with st.popover("🗑️ Wipe Memory", use_container_width=True):
            _render_wipe_memory_controls(account, key_prefix="paper_top_wipe")
    if refresh_pressed:
        st.session_state["paper_refresh_revision"] = int(st.session_state.get("paper_refresh_revision", 0)) + 1
        if swing_mode:
            st.session_state["trading_refresh_revision"] = int(st.session_state.get("trading_refresh_revision", 0)) + 1
        hydrated_res = hydrate_account_memory(force=True)
        if hydrated_res.get("hydrated"):
            st.session_state.pop("paper_memory_last_sync_sig", None)
            st.rerun(scope="fragment")
    revision = int(st.session_state.get("paper_refresh_revision", 0))
    fills = list_fills()
    from swing_ui import swing_model_label, swing_decision_label, swing_publication_label, swing_stock_allocation
    swing = {}
    swing_by_symbol = {}
    swing_picks = []
    if swing_mode:
        try:
            swing = swing_loader(int(st.session_state.get("trading_refresh_revision", 0)))
        except Exception as exc:
            swing = {"status": "UNAVAILABLE", "reason": type(exc).__name__}
        if swing.get("status") == "READY":
            swing_by_symbol = swing.get("by_symbol") or {}
            picks = swing.get("top_picks")
            if isinstance(picks, pd.DataFrame) and not picks.empty:
                swing_picks = picks["symbol"].tolist()
        else:
            st.info(f"V3.1-I Guard · {swing.get('reason') or 'Awaiting publication.'}")
        # Keep existing holdings selectable even when today's rankings omit them.
        previous = {row["symbol"] for row in fills if row.get("segment") == "DELIVERY"}
        available_symbols = set(available_symbols or []) | set(swing_by_symbol) | previous

    roster_list = (
        sorted({normalize_symbol(s) for s in available_symbols if str(s).strip()})
        if available_symbols
        else []
    )
    if swing_picks:
        roster_list = list(dict.fromkeys(swing_picks + roster_list))
    roster_set = set(roster_list)

    pending_prefill = st.session_state.pop("paper_pending_prefill", None)
    if isinstance(pending_prefill, (tuple, list)) and len(pending_prefill) == 3:
        _prefill_order_ticket(pending_prefill[0], pending_prefill[1], pending_prefill[2])

    current_symbol = str(st.session_state.get("paper_symbol_input", "")).strip().upper().replace(".NS", "")
    if not current_symbol or (roster_set and current_symbol not in roster_set):
        default_symbol = "SBIN" if not roster_set or "SBIN" in roster_set else roster_list[0]
        st.session_state["paper_symbol_input"] = swing_picks[0] if swing_picks else default_symbol
    if "paper_order_side" not in st.session_state or st.session_state["paper_order_side"] not in {"BUY", "SELL"}:
        st.session_state["paper_order_side"] = "BUY"
    if "paper_order_qty" not in st.session_state:
        st.session_state["paper_order_qty"] = 1
    if "paper_manual_price" not in st.session_state:
        st.session_state["paper_manual_price"] = 0.0

    delivery_ctx = {} if swing_mode else _cached_delivery_strategy_context(revision)
    delivery_targets_df = delivery_ctx.get("targets_df")
    if not isinstance(delivery_targets_df, pd.DataFrame):
        delivery_targets_df = pd.DataFrame()
    delivery_health = delivery_ctx.get("health") or {}
    delivery_signal_date = str(delivery_ctx.get("signal_date") or "")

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
    elif swing_mode:
        selected_prediction = {}
    else:
        basket_row = None
        if not delivery_targets_df.empty and symbol and "symbol" in delivery_targets_df.columns:
            hit = delivery_targets_df[
                delivery_targets_df["symbol"].astype(str).str.strip().str.upper() == symbol
            ]
            if not hit.empty:
                basket_row = hit.iloc[0].to_dict()

        delivery_rows = delivery_forecast.get("forecasts", []) or []
        if basket_row is not None:
            selected_prediction = {
                "signal": f"TOP-50 RANK #{int(basket_row['rank'])}" if pd.notna(basket_row.get("rank")) else "TOP-50 BUY",
                "probability_up": _finite_or_none(basket_row.get("blend_ma10_mom60")),
                "expected_return": _finite_or_none(basket_row.get("ret_60")),
                "predicted_price": _finite_or_none(basket_row.get("close")),
                "model_version": "blend_ma10_mom60_top50_v1",
                "decision_timestamp": delivery_signal_date,
                "reason": "",
            }
            prediction_status = "BASKET_MEMBER"
            prediction_unavailable_reason = ""
        else:
            selected_prediction = {
                "signal": "7-SESSION OHLC" if delivery_forecast.get("status") == "CALCULATED" and delivery_rows else "OUTSIDE TOP-50",
                "probability_up": None,
                "expected_return": None,
                "predicted_price": _finite_or_none(delivery_rows[-1].get("close")) if delivery_rows else None,
                "model_version": delivery_forecast.get("model") or "blend_ma10_mom60_top50_v1",
                "decision_timestamp": delivery_signal_date or delivery_forecast.get("as_of_date") or "",
                "reason": delivery_forecast.get("reason") or "",
            }
            prediction_status = str(delivery_forecast.get("status") or "OUTSIDE_BASKET").upper()
            prediction_unavailable_reason = (
                delivery_forecast.get("reason")
                or f"{symbol or 'Symbol'} is not in the current blend_ma10_mom60 Top-50 Delivery basket."
            )

    # Mark the complete account before filtering the visible book.
    seed_basket_marks: dict[str, float] = {}
    if not delivery_targets_df.empty:
        from blend_ma10_mom60_paper_bridge import enrich_delivery_marks_from_targets

        seed_basket_marks = enrich_delivery_marks_from_targets({}, delivery_targets_df)
    market_prices = _fetch_live_market_marks(
        fills, snapshot, snapshot_loader, revision, seed_marks=seed_basket_marks or None
    )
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

    today_sync_sig = (
        _today_ist(),
        len(fills),
        round(float(state["equity"]), 2),
        round(float(account["initial_cash"]), 2),
    )
    should_sync_drive = st.session_state.get("paper_memory_last_sync_sig") != today_sync_sig
    combined_daily_history = consolidate_daily_history(
        market_prices=market_prices,
        sync_drive=None if should_sync_drive else False,
    )
    st.session_state["paper_memory_last_sync_sig"] = today_sync_sig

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
    equity_note = "" if delivery_only else f" · Combined ₹{state['equity']:,.2f}"
    exposure_note = "" if delivery_only else f" · All P&amp;L ₹{combined_pnl:+,.0f} ({combined_return:+.1f}%)"
    with kpi1:
        st.markdown(
            f"""
            <div class="terminal-card terminal-card-info">
              <div class="terminal-label">{html.escape(segment.title())} Net Equity {leverage_badge}</div>
              <div class="terminal-value">₹{selected_book_state['equity']:,.2f}</div>
              <div class="terminal-sub">Book Cap ₹{selected_book_capital:,.0f}{equity_note}</div>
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
              <div class="terminal-label">{'Open exposure' if delivery_only else 'Open Exposure &amp; Combined'}</div>
              <div class="terminal-value">₹{util['gross_exposure']:,.2f}</div>
              <div class="terminal-sub">Long ₹{selected_book_state['long_market_value']:,.0f} · Short ₹{selected_book_state['short_liability']:,.0f}{exposure_note}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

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
                        st.rerun(scope="fragment")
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
                        st.rerun(scope="fragment")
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
                        st.rerun(scope="fragment")
                    except Exception as exc:
                        st.error(f"Could not update margin: {exc}")
            else:
                st.caption("Delivery Margin")
                st.info("Delivery uses 1x cash." if delivery_only else
                        "Delivery uses 1x cash (5x Groww leverage applies to Intraday).")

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

    def _trigger_position_action(target_sym: str, signed_qty: int, action_name: str) -> None:
        try:
            manual_px = float(st.session_state.get("paper_manual_price") or 0.0) if target_sym == symbol else 0.0
            res = execute_position_action(
                target_sym,
                signed_qty,
                action=action_name,
                account=account,
                segment=segment,
                snapshot=snapshot,
                snapshot_loader=snapshot_loader,
                revision=revision,
                manual_price=manual_px,
                allow_stale=bool(st.session_state.get("paper_allow_stale")),
                market_prices=market_prices,
                prediction=selected_prediction if (target_sym == symbol and selected_prediction) else {},
                margin_multiplier=active_leverage,
            )
            if res["executed"]:
                fill = res["fill"]
                label = "Reversed" if action_name == "reverse" else "Squared off"
                st.session_state["paper_desk_feedback"] = (
                    "success",
                    f"{label} {fill['symbol']}: {fill['side']} {fill['quantity']} @ "
                    f"₹{fill['fill_price']:,.2f} · Charges ₹{fill['charges']:,.2f}",
                )
            else:
                st.session_state["paper_pending_prefill"] = (
                    res["symbol"],
                    res["side"],
                    res["quantity"],
                )
                st.session_state["paper_desk_feedback"] = (
                    "info",
                    f"Loaded {res['side']} {res['quantity']} {res['symbol']} into Order Ticket. {res['reason']}",
                )
            st.rerun(scope="fragment")
        except Exception as exc:
            st.error(f"Could not {action_name.replace('_', ' ')} {target_sym}: {exc}")

    # ---- Main Two-Column Broker Trading Desk (Market & Signal Left | Order Ticket Right) ----
    desk_left, desk_right = st.columns([1.42, 1.0], gap="large")

    with desk_left:
        # Quick watchlist chips filtered to the 500-stock roster
        active_chips = swing_picks[:5] if swing_mode else [t for t in POPULAR_NSE_CHIPS if (not roster_set or t in roster_set)]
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
                    "Select stock · Swing Top 20 first" if swing_mode else f"Select stock ({len(roster_list)} selected roster)",
                    options=selector_options,
                    key="paper_symbol_input",
                    help="Includes ranked stocks and previous delivery trades." if swing_mode else
                         "Filtered strictly to your selected 500-stock roster.",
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
                <div class="terminal-sub">{'5m Session-Close Model' if segment == 'INTRADAY' else html.escape(swing_model_label(swing)) if swing_mode else 'blend_ma10_mom60 Top-50 Delivery Momentum'}</div>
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
                st.caption("Quote stale or unverified. Delivery forecasts use completed daily OHLC bars."
                           if delivery_only else
                           "Intraday quote is unverified/stale; Delivery forecasts use completed daily OHLC bars.")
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

            if intraday_slot_prediction_loader is not None and symbol:
                try:
                    slot_predictions = intraday_slot_prediction_loader(symbol, revision) or {}
                except Exception as exc:
                    slot_predictions = {
                        "status": "ERROR",
                        "reason": f"{type(exc).__name__}: {str(exc)[:180]}",
                    }
                if slot_predictions:
                    render_slot_predictions_table(slot_predictions, symbol)
        elif swing_mode:
            horizon = st.radio("Forecast sessions", [5, 7, 10], horizontal=True, key="paper_swing_horizon")
            forecast, selected_prediction = _swing_paper_forecast(
                swing, symbol, horizon, st.session_state.get("swing_entry_value")
            )
            info = swing_by_symbol.get(symbol)
            if info is None:
                st.caption(f"No published swing rank for {symbol}.")
            elif info.get("eligible_rank") is None or info.get("ca_review"):
                reason = "Corporate action review" if info.get("ca_review") else (
                    f"Gap {info.get('gap_guard_status')} · News {info.get('news_guard_status')}"
                )
                st.warning(f"{symbol} excluded from swing rankings · {reason}")
            else:
                st.markdown(f"**Swing #{info['eligible_rank']} · {symbol}** · Data through {swing['session_date']}")
                st.caption(swing_publication_label(swing))
                if decision := swing_decision_label(swing):
                    st.caption(decision)
                    if allocation := swing_stock_allocation(forecast):
                        st.caption(allocation)
                if forecast:
                    st.caption(f"Gap {forecast['gap_guard_status']} · News {forecast['news_guard_status']} · "
                               f"Price bands {forecast['price_band_status']}")
                if selected_prediction.get("expected_return") is None:
                    st.info(f"{horizon}D estimate unavailable. The rank alone does not imply a return.")
                else:
                    c1, c2, c3 = st.columns(3)
                    c1.metric(f"{horizon}D median exit", f"₹{selected_prediction['predicted_price']:,.2f}")
                    c2.metric("Mean gross", f"{selected_prediction['expected_return']:+.2%}")
                    c3.metric("Mean net", f"{forecast[f'net_return_{horizon}d_pct']:+.2f}%")
                    st.caption(f"Dhan estimate on ₹{forecast['dhan_entry_inr']:,.0f} per stock. "
                               "The simulator applies paper account charges to the gross forecast.")
        else:
            health_status = str(delivery_health.get("status") or "UNKNOWN")
            p_live = (delivery_health.get("performance") or {}).get("since_inception") or {}
            ic_live = ((delivery_health.get("ic_10d_fwd") or {}).get("blend_ma10_mom60") or {}).get("since_inception") or {}
            deliv_state = delivery_ctx.get("state") or {}
            last_reb = str(deliv_state.get("last_rebalance_date") or delivery_signal_date or "N/A")

            # Live blend_ma10_mom60 Top-50 Delivery Momentum Status Card
            if delivery_targets_df.empty and not delivery_health:
                st.info("Latest `blend_ma10_mom60` Delivery basket & health files are not cached locally/in Drive yet.")
            else:
                st.markdown(
                    f"""
                    <div class="terminal-card {'terminal-card-pos' if health_status == 'HEALTHY' else 'terminal-card-info'}">
                      <div style="display:flex;justify-content:space-between;align-items:center;gap:.65rem;flex-wrap:wrap;">
                        <div>
                          <span class="terminal-label" style="margin:0;">Active Delivery Strategy · blend_ma10_mom60 Top-50 (10d Cadence)</span>
                          <div style="font-weight:750;color:#0f172a;margin-top:.2rem;">
                            Signal <code>{html.escape(delivery_signal_date or 'N/A')}</code> · Last Rebalance <code>{html.escape(last_reb)}</code>
                          </div>
                        </div>
                        <span class="pill {'pill-buy' if health_status == 'HEALTHY' else 'pill-hold'}">{html.escape(health_status)}</span>
                      </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                dc1, dc2, dc3, dc4 = st.columns(4)
                dc1.metric(
                    "Model Live Return",
                    f"{p_live.get('net_ret_pct', '—')}%" if p_live.get("net_ret_pct") is not None else "—",
                    f"{p_live.get('excess_ret_pct'):+}% vs Univ" if p_live.get("excess_ret_pct") is not None else None,
                )
                dc2.metric("Model Sharpe", f"{p_live.get('ann_sharpe', '—')}")
                dc3.metric("Current / Max DD", f"{p_live.get('current_dd_pct', '—')}% / {p_live.get('max_dd_pct', '—')}%")
                dc4.metric("Live 10d IC", f"{ic_live.get('mean_ic', '—')}", f"t={ic_live.get('t_stat', '—')}")

                if not delivery_targets_df.empty and symbol and "symbol" in delivery_targets_df.columns:
                    sym_hit = delivery_targets_df[
                        delivery_targets_df["symbol"].astype(str).str.strip().str.upper() == symbol
                    ]
                    if not sym_hit.empty:
                        sr = sym_hit.iloc[0]
                        st.success(
                            f"**{symbol}** is Rank **#{int(sr['rank'])}** in the Top-50 Delivery Basket · "
                            f"Target Wt **{float(sr['target_weight']) * 100:.2f}%** · "
                            f"10d Deliv MA **{float(sr['deliv_ma10']):.1f}%** · "
                            f"60d Return **{float(sr['ret_60']) * 100:+.1f}%** · "
                            f"Score **{float(sr['blend_ma10_mom60']):.4f}**"
                        )
                    else:
                        st.caption(f"`{symbol}` is outside the current Top-50 `blend_ma10_mom60` Delivery basket ({delivery_signal_date}).")

            forecasts = delivery_forecast.get("forecasts", []) or []
            st.markdown(f"#### 7-Day Forecast · {symbol or '—'}")
            if forecasts:
                if daily_history_loader is not None and symbol:
                    try:
                        daily_hist = daily_history_loader(f"{symbol}.NS", revision)
                    except Exception:
                        daily_hist = pd.DataFrame()
                    candle_fig = build_delivery_candlestick_forecast_chart(daily_hist, delivery_forecast)
                    if candle_fig is not None:
                        st.altair_chart(candle_fig, width="stretch")

                st.dataframe(
                    pd.DataFrame(build_delivery_forecast_rows(delivery_forecast)),
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "Open": st.column_config.NumberColumn(format="₹%.2f"),
                        "High": st.column_config.NumberColumn(format="₹%.2f"),
                        "Low": st.column_config.NumberColumn(format="₹%.2f"),
                        "Close": st.column_config.NumberColumn(format="₹%.2f"),
                        "Move vs Spot": st.column_config.NumberColumn(format="%+.2f%%"),
                        "P(up)": st.column_config.NumberColumn(format="%.1f%%"),
                        "Skill": st.column_config.NumberColumn(format="%+.1f%%"),
                    },
                )
                st.caption(
                    "Research-only 7-session OHLC outlook · "
                    f"{str(delivery_forecast.get('validation_status') or 'NOT_EVALUATED').replace('_', ' ').title()} · "
                    "not eligible for live orders."
                )
            else:
                reason = (
                    delivery_forecast.get("reason")
                    or prediction_unavailable_reason
                    or f"Seven-session OHLC forecast status: {delivery_forecast.get('status') or 'UNAVAILABLE'}."
                )
                st.caption(f"7-session outlook unavailable: {reason}")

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
                if act1.button(
                    f"Square off 100% ({sq['side']} {sq['quantity']})",
                    key="paper_btn_square_off_card",
                    use_container_width=True,
                ):
                    _trigger_position_action(symbol, pos_qty, "square_off")
                if act2.button(
                    f"Reverse position ({sq['side']} {sq['quantity'] * 2})",
                    key="paper_btn_reverse_card",
                    use_container_width=True,
                ):
                    _trigger_position_action(symbol, pos_qty, "reverse")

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
            friction_eval = (
                evaluate_friction_entry_filter(
                    selected_prediction.get("expected_return"),
                    side=side,
                    segment=segment,
                    turnover=max(estimated_turnover, 1.0),
                    brokerage_bps=float(account["fee_bps"]),
                    slippage_bps=float(account["slippage_bps"]),
                )
                if estimated_turnover > 0
                else None
            )
            friction_badge = (
                f"{friction_eval['total_friction_bps']:.1f} bps ({friction_eval['break_even_return']:.2%} break-even)"
                if friction_eval is not None
                else "—"
            )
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
                  <div style="display:flex;justify-content:space-between;color:#475569;"><span>Est. Round-Trip Friction</span><span>{friction_badge}</span></div>
                  <hr style="margin:.45rem 0;border:none;border-top:1px solid #cbd5e1;" />
                  {summary_footer}
                </div>
                """,
                unsafe_allow_html=True,
            )

            if (
                friction_eval is not None
                and selected_prediction.get("expected_return") is not None
                and not friction_eval["passed"]
            ):
                st.warning(f"Friction filter warning: {friction_eval['reason']}")

            enforce_friction = st.checkbox(
                "Enforce friction-aware entry filter (require exp. edge >= round-trip break-even)",
                key="paper_enforce_friction_filter",
            )
            allow_stale = st.checkbox(
                "Allow a stale or after-hours quote" if delivery_only else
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
                                enforce_friction_filter=bool(enforce_friction),
                                bar_completed=bool(fresh) if manual_price <= 0 else True,
                            )
                            st.success(
                                f"Simulated Fill: {fill['side']} {fill['quantity']} {fill['symbol']} @ "
                                f"₹{fill['fill_price']:,.2f} · Charges ₹{fill['charges']:,.2f}"
                            )
                            st.rerun(scope="fragment")
                        except Exception as exc:
                            st.error(f"Paper order rejected: {type(exc).__name__}: {exc}")

    # ---- Bottom Broker Workspace Tabs ----
    st.divider()
    delivery_book_state = state["segments"]["DELIVERY"]
    # Filter the view only after the full account has been valued and synced.
    if delivery_only:
        fills = [row for row in fills if row.get("segment") == "DELIVERY"]
    tabs = st.tabs(
        [
            f"Positions ({len(selected_book_state['positions'])})",
            *([] if swing_mode else [f"Delivery Strategy & Charts ({len(delivery_book_state['positions'])})"]),
            "Daily history" if delivery_only else f"Daily History ({len(combined_daily_history)}d)",
            f"Order Book / Ledger ({len(fills)})",
            "Live Watchlist",
            "Settings" if delivery_only else "Allocations & Settings",
        ]
    )

    if swing_mode:
        tab_positions, tab_history, tab_ledger, tab_watchlist, tab_settings = tabs
    else:
        tab_positions, tab_delivery, tab_history, tab_ledger, tab_watchlist, tab_settings = tabs

    with tab_positions:
        selected_positions_df, _ = _open_positions_with_marks(
            selected_book_state, snapshot, snapshot_loader, revision, seed_marks=market_prices
        )
        book_fills_only = [row for row in fills if str(row.get("segment") or "LEGACY").upper() == segment]
        if not selected_positions_df.empty:
            if swing_mode:
                ranks = {sym: item["eligible_rank"] for sym, item in swing_by_symbol.items()}
                selected_positions_df.insert(1, "Swing rank", selected_positions_df["Symbol"].map(ranks).astype("Int64"))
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
                signed_qty = int((selected_book_state["positions"].get(psym) or {}).get("quantity") or 0)
                sq = build_square_off_order(psym, signed_qty)
                if sq is not None:
                    if action_cols[idx % len(action_cols)].button(
                        f"Exit {psym} ({sq['side']} {sq['quantity']})",
                        key=f"pos_tab_exit_{segment}_{psym}",
                        use_container_width=True,
                    ):
                        _trigger_position_action(psym, signed_qty, "exit")
        else:
            st.info(f"No open positions in the {segment.title()} track.")

        alloc_fig = (
            build_delivery_basket_holdings_chart(selected_positions_df, targets_df=delivery_targets_df, top_n=20)
            if segment == "DELIVERY" and not swing_mode
            else build_portfolio_allocation_chart(selected_positions_df)
        )
        turn_fig = build_realised_equity_curve_chart(book_fills_only, selected_book_capital)
        if alloc_fig is not None or turn_fig is not None:
            g1, g2 = st.columns(2, gap="large")
            with g1:
                if alloc_fig is not None:
                    st.markdown(
                        "**Delivery Top-20 Exposure vs Target Weight**"
                        if segment == "DELIVERY" and not swing_mode
                        else "**Portfolio Exposure Split**"
                    )
                    st.altair_chart(alloc_fig, width="stretch")
            with g2:
                if turn_fig is not None:
                    st.markdown("**Cumulative Execution Activity**")
                    st.altair_chart(turn_fig, width="stretch")

        if not delivery_only:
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

    if not swing_mode:
        with tab_delivery:
            deliv_cap = float(segment_capitals["DELIVERY"])
            deliv_pnl = _money(float(delivery_book_state["realised_pnl"]) + float(delivery_book_state["unrealised_pnl"]))
            deliv_ret_pct = (deliv_pnl / deliv_cap * 100.0) if deliv_cap > 0 else 0.0
            deliv_only_history = get_daily_history(segment="DELIVERY", consolidate=False)
            deliv_health_status = str(delivery_health.get("status") or "N/A")

            d1, d2, d3, d4, d5 = st.columns(5)
            d1.metric("Delivery Equity", f"₹{float(delivery_book_state['equity']):,.2f}", f"{deliv_ret_pct:+.2f}%")
            d2.metric("Delivery Free Cash", f"₹{float(delivery_book_state['available_cash']):,.2f}")
            d3.metric("Long Market Value", f"₹{float(delivery_book_state['long_market_value']):,.2f}")
            d4.metric("Delivery Total P&L", f"₹{deliv_pnl:+,.2f}", f"Unrealised ₹{float(delivery_book_state['unrealised_pnl']):+,.2f}")
            d5.metric(
                "blend_ma10_mom60 Health",
                deliv_health_status,
                f"Signal {delivery_signal_date}" if delivery_signal_date else None,
            )

            # Build Delivery positions marked cleanly against official basket closes when live quotes are absent
            deliv_rows_ui = []
            deliv_total_val = max(float(delivery_book_state["long_market_value"]), 1.0)
            tgt_lookup = (
                delivery_targets_df.assign(_sym=delivery_targets_df["symbol"].astype(str).str.strip().str.upper())
                .drop_duplicates("_sym")
                .set_index("_sym")
                .to_dict("index")
                if not delivery_targets_df.empty and "symbol" in delivery_targets_df.columns
                else {}
            )
            for dsym, pos in sorted(delivery_book_state["positions"].items()):
                sqty = int(pos["quantity"])
                qty = abs(sqty)
                avg_c = float(pos["average_cost"])
                mark_px = float(market_prices.get(dsym) or pos.get("mark_price") or avg_c)
                mval = qty * mark_px
                upnl = (mark_px - avg_c) * qty if sqty > 0 else (avg_c - mark_px) * qty
                uret = (upnl / float(pos["cost_basis"]) * 100.0) if pos.get("cost_basis") else 0.0
                act_wt = (mval / float(delivery_book_state["equity"]) * 100.0) if float(delivery_book_state["equity"]) > 0 else 0.0
                tinfo = tgt_lookup.get(dsym.upper(), {})
                tgt_wt = float(tinfo["target_weight"]) * 100.0 if tinfo.get("target_weight") is not None else 0.0
                deliv_rows_ui.append(
                    {
                        "Symbol": dsym,
                        "Position": "LONG" if sqty > 0 else "SHORT",
                        "Quantity": qty,
                        "Average entry": round(avg_c, 2),
                        "Mark price": round(mark_px, 2),
                        "Long market value": round(mval, 2) if sqty > 0 else 0.0,
                        "Short liability": round(mval, 2) if sqty < 0 else 0.0,
                        "Actual Wt %": round(act_wt, 2),
                        "Target Wt %": round(tgt_wt, 2),
                        "Drift %": round(act_wt - tgt_wt, 2),
                        "Rank": int(tinfo["rank"]) if pd.notna(tinfo.get("rank")) else None,
                        "Deliv MA10": round(float(tinfo["deliv_ma10"]), 2) if pd.notna(tinfo.get("deliv_ma10")) else None,
                        "60d Ret %": round(float(tinfo["ret_60"]) * 100.0, 2) if pd.notna(tinfo.get("ret_60")) else None,
                        "Unrealised P&L": round(upnl, 2),
                        "Unrealised return %": round(uret, 2),
                    }
                )
            deliv_positions_df = pd.DataFrame(deliv_rows_ui)

            # Two separate Delivery-specific charts
            ch_left, ch_right = st.columns(2, gap="large")
            with ch_left:
                st.markdown("**Delivery Book Equity & Daily P&L (Isolated)**")
                deliv_eq_fig = build_daily_history_chart(deliv_only_history)
                if deliv_eq_fig is not None:
                    st.altair_chart(deliv_eq_fig, width="stretch")
                else:
                    st.info("No Delivery daily history consolidated yet.")
            with ch_right:
                st.markdown("**blend_ma10_mom60 Live Return vs Non-F&O Benchmark**")
                deliv_bench_fig = build_delivery_vs_universe_chart(delivery_health)
                if deliv_bench_fig is not None:
                    st.altair_chart(deliv_bench_fig, width="stretch")
                else:
                    st.info("Strategy benchmark comparison chart awaits `blend_ma10_mom60_health_latest.json`.")

            deliv_bar_fig = build_delivery_basket_holdings_chart(deliv_positions_df, targets_df=delivery_targets_df, top_n=25)
            if deliv_bar_fig is not None:
                st.markdown("**Delivery Top-25 Holdings Weight (%) vs Target (Diamond) & Unrealised Return**")
                st.altair_chart(deliv_bar_fig, width="stretch")

            if not deliv_positions_df.empty:
                st.markdown("**Delivery Book Holdings vs `blend_ma10_mom60` Target Portfolio**")
                st.dataframe(
                    deliv_positions_df.sort_values(["Actual Wt %", "Symbol"], ascending=[False, True]),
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
            else:
                st.info("No open Delivery positions yet. Use the **Delivery Momentum Basket** page to stage/book your Top-50 basket.")

    with tab_history:
        mem_col1, mem_col2 = st.columns([3.0, 1.0])
        with mem_col1:
            drive_active = _drive_sync_enabled()
            sync_label = (
                "Google Drive + Local SQLite/JSON Memory"
                if drive_active
                else "Local SQLite + JSON Memory"
            )
            st.caption(
                f"Persistent Account Memory ({sync_label}) · "
                f"{len(combined_daily_history):,} day(s) consolidated · "
                f"Snapshot `{_memory_snapshot_path().name}`"
            )
        with mem_col2:
            if st.button("Sync Account Memory", key="paper_sync_memory_btn", use_container_width=True):
                sync_res = sync_account_memory(market_prices=market_prices, force_pull=True)
                persist_info = sync_res.get("persist") or {}
                if persist_info.get("drive_error"):
                    st.warning(f"Saved locally; Drive sync issue: {persist_info['drive_error']}")
                else:
                    st.session_state["paper_desk_feedback"] = (
                        "success",
                        f"Account memory synced ({sync_res['days_consolidated']} day(s) consolidated).",
                    )
                    st.rerun(scope="fragment")

        with st.expander("Danger zone · Wipe paper-trading memory & restart fresh", expanded=False):
            _render_wipe_memory_controls(account, key_prefix="paper_delete_memory")

        if delivery_only:
            hist_filter = "DELIVERY"
        else:
            hist_filter = st.radio(
                "Daily history scope",
                ["COMBINED", "ACTIVE", "INTRADAY", "DELIVERY", "LEGACY"],
                horizontal=True,
                format_func=lambda v: (
                    "Combined Account"
                    if v == "COMBINED"
                    else (f"Active ({segment})" if v == "ACTIVE" else v.title())
                ),
                key="paper_daily_history_scope",
            )
        hist_segment = segment if hist_filter == "ACTIVE" else hist_filter
        history_rows = get_daily_history(segment=hist_segment, consolidate=False)
        if history_rows:
            latest_day = history_rows[0]
            best_day_pnl = max(float(row["daily_pnl"]) for row in history_rows)
            worst_day_pnl = min(float(row["daily_pnl"]) for row in history_rows)
            h1, h2, h3, h4, h5 = st.columns(5)
            h1.metric("Days Consolidated", f"{len(history_rows):,}")
            h2.metric("Latest Balance (Equity)", f"₹{float(latest_day['ending_equity']):,.2f}")
            h3.metric("Cum. Realised P&L", f"₹{float(latest_day['cumulative_realised_pnl']):+,.2f}")
            h4.metric("Cum. Total P&L", f"₹{float(latest_day['total_pnl']):+,.2f}")
            h5.metric(
                "Best / Worst Day",
                f"₹{best_day_pnl:+,.0f}",
                f"Worst ₹{worst_day_pnl:+,.0f}",
                delta_color="off",
            )

            hist_fig = build_daily_history_chart(history_rows)
            if hist_fig is not None:
                st.altair_chart(hist_fig, width="stretch")

            hist_df = pd.DataFrame(history_rows)
            hist_visible = {
                "trading_date": "Date (IST)",
                "starting_capital": "Starting Cap",
                "opening_equity": "Opening Balance",
                "ending_cash": "Ending Cash",
                "long_market_value": "Long Value",
                "short_liability": "Short Liability",
                "ending_equity": "Ending Balance",
                "daily_realised_pnl": "Daily Realised P&L",
                "daily_pnl": "Daily P&L",
                "unrealised_pnl": "Unrealised P&L",
                "cumulative_realised_pnl": "Cum. Realised P&L",
                "total_pnl": "Cum. Total P&L",
                "trades_count": "Trades",
                "buy_count": "Buys",
                "sell_count": "Sells",
                "day_turnover": "Turnover",
                "day_charges": "Charges",
                "open_positions_count": "Open Pos",
                "valuation_source": "Mark Source",
            }
            hist_view = hist_df[[c for c in hist_visible if c in hist_df.columns]].rename(columns=hist_visible)
            rupee_cols = (
                "Starting Cap", "Opening Balance", "Ending Cash", "Long Value",
                "Short Liability", "Ending Balance", "Daily Realised P&L",
                "Daily P&L", "Unrealised P&L", "Cum. Realised P&L",
                "Cum. Total P&L", "Turnover", "Charges",
            )
            st.dataframe(
                hist_view,
                use_container_width=True,
                hide_index=True,
                column_config={
                    col: st.column_config.NumberColumn(format="₹%.2f")
                    for col in rupee_cols
                    if col in hist_view.columns
                },
            )
            dl1, dl2 = st.columns(2)
            dl1.download_button(
                f"Download {hist_segment.lower()} daily history CSV",
                data=hist_view.to_csv(index=False).encode("utf-8"),
                file_name=f"paper_daily_history_{hist_segment.lower()}.csv",
                mime="text/csv",
                key=f"paper_download_daily_{hist_segment.lower()}",
                use_container_width=True,
            )
            dl2.download_button(
                "Download full account memory JSON",
                data=json.dumps(export_account_memory(), indent=2, default=str).encode("utf-8"),
                file_name="paper_trading_memory.json",
                mime="application/json",
                key="paper_download_memory_json",
                use_container_width=True,
            )
        else:
            st.info("No daily trading history consolidated yet.")

    with tab_ledger:
        if delivery_only:
            filter_track = "DELIVERY"
        else:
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
            # Keep old fill metadata intact in the CSV and database.
            ledger_display = ledger_view
            if swing_mode:
                ledger_display = ledger_view.copy()
                legacy = ledger_display["Model Version"].fillna("").str.startswith("blend_ma10_mom60")
                ledger_display.loc[legacy, ["Model Signal", "Model Version", "P(up)", "Exp Return"]] = None
                ledger_display["Price Source"] = ledger_display["Price Source"].replace(
                    "blend_ma10_mom60_basket", "Historical fill"
                )
                ledger_display = ledger_display.drop(columns=["P(up)", "Track"])
            st.dataframe(
                ledger_display,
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
        # This helper keeps its own ``st.rerun()`` (left untouched above line
        # 2375): "Refresh market watch" clears a cached loader shared with the
        # rest of the app, so it intentionally still requests a full refresh.
        _render_live_market_overview(fills, snapshot, snapshot_loader, revision,
                                     swing_picks[:5] if swing_mode else None)
        candidate_watch = (
            {symbol}
            | {str(row.get("symbol") or "").upper() for row in fills}
            | set(swing_picks[:5] if swing_mode else POPULAR_NSE_CHIPS)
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
        if delivery_only:
            cap_set2 = st.container()
        else:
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
                        st.rerun(scope="fragment")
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
                    st.rerun(scope="fragment")
                except Exception as exc:
                    st.error(f"Could not update Delivery Book Cap: {type(exc).__name__}: {exc}")

        st.divider()
        if not delivery_only:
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
                    st.rerun(scope="fragment")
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
                    st.rerun(scope="fragment")
                except Exception as exc:
                    st.error(f"Could not save settings: {type(exc).__name__}: {exc}")
        with right_set:
            with st.form("paper_reset_account"):
                st.markdown("**Reset Virtual Account**")
                reset_capital = st.number_input(
                    "New starting capital (₹)", min_value=1_000.0,
                    value=float(account["initial_cash"]), step=10_000.0,
                )
                confirm_reset = st.checkbox(
                    "Permanently clear all paper fills, including hidden books." if delivery_only else
                    "Permanently clear Intraday, Delivery, and Legacy paper fills."
                )
                reset = st.form_submit_button("Reset paper account")
            if reset:
                if not confirm_reset:
                    st.error("Tick the confirmation box before resetting.")
                else:
                    try:
                        reset_account(reset_capital)
                        st.success("All paper-trading tracks reset.")
                        st.rerun(scope="fragment")
                    except Exception as exc:
                        st.error(f"Could not reset account: {type(exc).__name__}: {exc}")

        st.divider()
        st.markdown("**Danger zone · Wipe paper-trading memory & restart fresh**")
        _render_wipe_memory_controls(account, key_prefix="paper_settings_wipe")

    if delivery_only:
        st.caption(f"Delivery simulation · Brokerage {float(account['fee_bps']):g} bps + "
                   f"slippage {float(account['slippage_bps']):g} bps + NSE statutory charges.")
        return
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
