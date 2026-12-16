#!/usr/bin/env python3
"""Secure, Drive-backed daily MTM & rebalance sync for paper-trading memory.

Security & public-repo guarantees:
- Enforces ``scripts/paper_trading_memory.py privacy`` before syncing so no
  SQLite/JSON account memory or credentials can ever be tracked in git.
- Never prints INR balances, individual fills, symbols, account timestamps, or
  Drive IDs to stdout (safe for public GitHub Actions logs).
- Hydrates existing memory from Google Drive first with fail-closed error
  handling so a transient Drive failure can never overwrite durable history.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from blend_ma10_mom60_paper_bridge import (
    execute_basket_paper_orders,
    plan_basket_paper_orders,
)
from generate_blend_ma10_mom60_targets import (
    ADJ_FULL_PATH,
    DEFAULT_STATE_PATH,
)
from nse_corporate_actions_layer import DEFAULT_CACHE_DIR
import paper_trading
from scripts.paper_trading_memory import check_privacy

LATEST_TARGETS_CSV = DEFAULT_CACHE_DIR / "targets_blend_ma10_mom60_latest.csv"


def _load_latest_eod_marks(
    adj_path: Path = ADJ_FULL_PATH,
    targets_df: pd.DataFrame | None = None,
) -> tuple[dict[str, float], str | None]:
    """Build {SYMBOL: latest_close} mark map from local adjusted EOD parquet + targets."""
    marks: dict[str, float] = {}
    mark_date: str | None = None

    if adj_path.exists() and adj_path.stat().st_size > 0:
        con = duckdb.connect()
        p_sql = str(adj_path).replace("'", "''")
        row_max = con.execute(f"SELECT MAX(date) FROM read_parquet('{p_sql}')").fetchone()[0]
        if row_max is not None:
            mark_ts = pd.Timestamp(row_max).date()
            mark_date = mark_ts.isoformat()
            df = con.execute(
                f"""
                SELECT UPPER(TRIM(CAST(symbol AS VARCHAR))) AS symbol, close
                FROM read_parquet('{p_sql}')
                WHERE date = DATE '{mark_date}' AND close > 0
                QUALIFY ROW_NUMBER() OVER (PARTITION BY UPPER(TRIM(CAST(symbol AS VARCHAR))) ORDER BY volume DESC NULLS LAST) = 1
                """
            ).df()
            for sym, px in zip(df["symbol"], df["close"]):
                if sym and pd.notna(px) and float(px) > 0:
                    marks[paper_trading.normalize_symbol(str(sym))] = float(px)
        con.close()

    if targets_df is not None and not targets_df.empty and {"symbol", "close"}.issubset(targets_df.columns):
        for sym, px in zip(targets_df["symbol"], targets_df["close"]):
            norm = paper_trading.normalize_symbol(str(sym))
            if norm and norm not in marks and pd.notna(px) and float(px) > 0:
                marks[norm] = float(px)
        if mark_date is None and "date" in targets_df.columns:
            mark_date = str(pd.to_datetime(targets_df["date"]).max().date())

    return marks, mark_date


def _assert_privacy_gate() -> None:
    problems = check_privacy()
    if problems:
        raise RuntimeError(f"Paper-trading privacy check failed: {'; '.join(problems)}")


def sync_paper_memory_cycle(
    *,
    targets_csv: Path = LATEST_TARGETS_CSV,
    state_path: Path = DEFAULT_STATE_PATH,
    adj_path: Path = ADJ_FULL_PATH,
    init_if_missing: bool = False,
    delivery_capital_inr: float = 10_000_000.0,
    book_rebalance_if_due: bool = True,
    sync_drive: bool | None = None,
) -> dict[str, Any]:
    """Hydrate paper memory from Drive, book due basket rebalance, MTM, and persist back."""
    _assert_privacy_gate()

    paper_trading.init_db()
    hydrate_res = paper_trading.hydrate_account_memory(force=True, sync_drive=sync_drive)
    if hydrate_res.get("drive_error"):
        raise RuntimeError(f"Failed to hydrate durable memory from Drive: {hydrate_res['drive_error']}")

    account = paper_trading.get_account(hydrate=False)
    initialized_now = False
    if account is None:
        if not init_if_missing:
            return {
                "privacy_gate": "PASS",
                "drive_configured": bool(hydrate_res.get("drive_configured")),
                "hydrated_source": hydrate_res.get("source", "none"),
                "action": "SKIPPED_NO_ACCOUNT",
                "marks_loaded": 0,
                "mark_date": None,
                "fills_executed_now": 0,
                "drive_synced": False,
            }
        paper_trading.create_account(
            initial_cash=float(delivery_capital_inr) + float(paper_trading.DEFAULT_INTRADAY_ALLOCATION),
            fee_bps=paper_trading.DEFAULT_FEE_BPS,
            slippage_bps=paper_trading.DEFAULT_SLIPPAGE_BPS,
        )
        account = paper_trading.get_account(hydrate=False)
        initialized_now = True

    targets_df = pd.read_csv(targets_csv) if targets_csv.exists() and targets_csv.stat().st_size > 0 else pd.DataFrame()
    marks, mark_date = _load_latest_eod_marks(adj_path=adj_path, targets_df=targets_df)

    state: dict[str, Any] = {}
    if state_path.exists() and state_path.stat().st_size > 0:
        state = json.loads(state_path.read_text(encoding="utf-8"))

    signal_date = ""
    if not targets_df.empty and "date" in targets_df.columns:
        signal_date = str(pd.to_datetime(targets_df["date"]).max().date())
    elif state.get("last_rebalance_date"):
        signal_date = str(state["last_rebalance_date"])

    fills_executed_now = 0
    action = "INITIALIZED_MTM" if initialized_now else "MTM_CONSOLIDATED"

    if book_rebalance_if_due and not targets_df.empty and signal_date:
        existing_deliv = paper_trading.list_fills(segment="DELIVERY")
        basket_fills = [f for f in existing_deliv if f.get("source") == "blend_ma10_mom60_basket"]
        already_booked = any(
            str(f.get("prediction_decision_timestamp") or "") == signal_date for f in basket_fills
        )
        rebalance_due_date = str(state.get("last_rebalance_date") or "") == signal_date
        needs_initial_seed = len(basket_fills) == 0

        if not already_booked and (rebalance_due_date or needs_initial_seed):
            orders_df, _ = plan_basket_paper_orders(targets_df, reserve_pct=0.015, skip_circuit_locked=True)
            if not orders_df.empty:
                exec_res = execute_basket_paper_orders(orders_df, targets_df, signal_date=signal_date)
                if exec_res["failed_count"] > 0:
                    raise RuntimeError(
                        f"Paper basket execution had {exec_res['failed_count']} failed order(s)."
                    )
                fills_executed_now = int(exec_res["filled_count"])
                if fills_executed_now > 0:
                    action = "INITIALIZED_AND_BOOKED" if initialized_now else "REBALANCE_BOOKED"

    sync_res = paper_trading.sync_account_memory(
        market_prices=marks,
        force_pull=False,
        sync_drive=sync_drive,
    )
    persist = sync_res.get("persist", {})
    if sync_drive is True and not persist.get("drive_synced"):
        raise RuntimeError(f"Drive sync failed: {persist.get('drive_error') or 'unknown error'}")

    return {
        "privacy_gate": "PASS",
        "drive_configured": bool(persist.get("drive_configured")),
        "hydrated_source": "initialized" if initialized_now else hydrate_res.get("source", "sqlite"),
        "action": action,
        "mark_date": mark_date,
        "marks_loaded": len(marks),
        "days_consolidated": int(sync_res.get("days_consolidated", 0)),
        "fills_executed_now": fills_executed_now,
        "drive_synced": bool(persist.get("drive_synced")),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-if-missing", action="store_true", help="Create Drive paper account if absent")
    ap.add_argument("--capital", type=float, default=10_000_000.0, help="Initial Delivery capital INR when initializing")
    ap.add_argument("--book-rebalance-if-due", action="store_true", help="Execute SELL->BUY rebalance if due or unbooked")
    ap.add_argument("--local-only", action="store_true", help="Skip Google Drive sync (offline test/dev)")
    args = ap.parse_args()

    summary = sync_paper_memory_cycle(
        init_if_missing=args.init_if_missing,
        delivery_capital_inr=args.capital,
        book_rebalance_if_due=args.book_rebalance_if_due,
        sync_drive=False if args.local_only else True,
    )
    # Only sanitized metadata is printed; private balances/fills/IDs stay strictly in Drive.
    print(json.dumps(summary, indent=2), flush=True)

    step_summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if step_summary:
        with open(step_summary, "a", encoding="utf-8") as fh:
            fh.write(
                f"\n### Paper-Trading Permanent Memory Sync\n"
                f"- **Privacy gate:** `{summary['privacy_gate']}`\n"
                f"- **Action:** `{summary['action']}` (`fills_executed_now={summary['fills_executed_now']}`)\n"
                f"- **Mark date:** `{summary['mark_date']}` (`marks_loaded={summary['marks_loaded']}`)\n"
                f"- **Drive synced:** `{summary['drive_synced']}` (contents remain private in Drive)\n"
            )


if __name__ == "__main__":
    main()
