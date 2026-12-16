"""Bridge between blend_ma10_mom60 target baskets and the paper_trading DELIVERY book."""
from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from nse_corporate_actions_layer import DEFAULT_CACHE_DIR
import paper_trading

REMOTE_NSE_OFFICIAL = "production_data/nse_official"
FOLDER_MIME = "application/vnd.google-apps.folder"


def _read_drive_bytes(filename: str) -> bytes | None:
    try:
        from persistent_store import GoogleDriveStore, gdrive_config

        if not gdrive_config().get("configured"):
            return None
        store = GoogleDriveStore()
        parent = store.root_id
        for part in REMOTE_NSE_OFFICIAL.split("/"):
            hit = store._find_child(parent, part, FOLDER_MIME)
            if not hit:
                return None
            parent = hit["id"]
        item = store._find_child(parent, filename)
        if not item:
            return None
        raw = store.service.files().get_media(fileId=item["id"]).execute()
        return raw.read() if hasattr(raw, "read") else bytes(raw)
    except Exception:
        return None


def load_delivery_strategy_context(cache_dir: Path = DEFAULT_CACHE_DIR) -> dict[str, Any]:
    """Load latest blend_ma10_mom60 targets, health report, and portfolio state."""
    targets_name = "targets_blend_ma10_mom60_latest.csv"
    health_name = "blend_ma10_mom60_health_latest.json"
    state_name = "blend_ma10_mom60_portfolio_state.json"

    sources: list[str] = []
    targets_df = pd.DataFrame()
    t_local = cache_dir / targets_name
    if t_local.exists() and t_local.stat().st_size > 0:
        targets_df = pd.read_csv(t_local)
        sources.append("Local cache")
    else:
        raw = _read_drive_bytes(targets_name)
        if raw:
            targets_df = pd.read_csv(io.BytesIO(raw))
            sources.append("Google Drive")

    def _load_json(name: str) -> dict[str, Any]:
        p = cache_dir / name
        if p.exists() and p.stat().st_size > 0:
            return json.loads(p.read_text(encoding="utf-8"))
        raw = _read_drive_bytes(name)
        if raw:
            return json.loads(raw.decode("utf-8"))
        return {}

    health = _load_json(health_name)
    state = _load_json(state_name)
    signal_date = ""
    if not targets_df.empty and "date" in targets_df.columns:
        signal_date = str(pd.to_datetime(targets_df["date"]).max().date())
    elif health.get("as_of_date"):
        signal_date = str(health["as_of_date"])
    elif state.get("last_rebalance_date"):
        signal_date = str(state["last_rebalance_date"])

    return {
        "targets_df": targets_df,
        "health": health,
        "state": state,
        "signal_date": signal_date,
        "source": sources[0] if sources else ("Google Drive" if health or state else "Unavailable"),
    }


def enrich_delivery_marks_from_targets(
    market_prices: dict[str, float],
    targets_df: pd.DataFrame | None,
) -> dict[str, float]:
    """Fill missing mark prices using latest blend_ma10_mom60 target closes without overwriting live marks."""
    enriched = dict(market_prices or {})
    if not isinstance(targets_df, pd.DataFrame) or targets_df.empty:
        return enriched
    if not {"symbol", "close"}.issubset(targets_df.columns):
        return enriched
    for sym, px in zip(targets_df["symbol"], targets_df["close"]):
        norm = paper_trading.normalize_symbol(str(sym))
        if norm and norm not in enriched and pd.notna(px) and float(px) > 0:
            enriched[norm] = float(px)
    return enriched


def _extract_book_inputs(account: dict, market_prices: dict[str, float]) -> dict[str, Any]:
    fills = paper_trading.list_fills()
    seg_caps = paper_trading._segment_capitals_from_account(account)
    seg_margins = paper_trading._segment_margins_from_account(account)

    # Carry forward average cost fallback for held DELIVERY symbols missing from current targets
    temp_seg = paper_trading.calculate_segmented_portfolio(
        float(account["initial_cash"]),
        fills,
        market_prices=market_prices,
        segment_capitals=seg_caps,
        segment_margins=seg_margins,
    )
    deliv_positions = temp_seg["segments"]["DELIVERY"]["positions"]
    full_marks = dict(market_prices)
    for sym, pos in deliv_positions.items():
        if sym not in full_marks and float(pos.get("avg_cost", 0.0)) > 0:
            full_marks[sym] = float(pos["avg_cost"])

    portfolio = paper_trading.calculate_segmented_portfolio(
        float(account["initial_cash"]),
        fills,
        market_prices=full_marks,
        segment_capitals=seg_caps,
        segment_margins=seg_margins,
    )
    return {
        "portfolio": portfolio,
        "delivery": portfolio["segments"]["DELIVERY"],
        "market_prices": full_marks,
    }


def plan_basket_paper_orders(
    targets_df: pd.DataFrame,
    *,
    reserve_pct: float = 0.015,
    skip_circuit_locked: bool = True,
    min_trade_notional_inr: float = 100.0,
    min_trade_delta_wt: float = 0.0025,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compute SELL-first whole-share orders to align paper DELIVERY book with `targets_df`."""
    paper_trading.init_db()
    account = paper_trading.get_account()
    if account is None:
        raise RuntimeError("Paper trading account is not initialized.")
    if targets_df.empty:
        return pd.DataFrame(), {"error": "Target DataFrame is empty."}

    t_work = targets_df.copy()
    t_work["symbol"] = t_work["symbol"].astype(str).map(paper_trading.normalize_symbol)
    t_work["close"] = pd.to_numeric(t_work["close"], errors="coerce")
    t_work["target_weight"] = pd.to_numeric(t_work["target_weight"], errors="coerce").fillna(0.0)
    t_work = t_work[t_work["close"].gt(0) & t_work["symbol"].ne("")].drop_duplicates("symbol", keep="first")

    target_prices = dict(zip(t_work["symbol"], t_work["close"]))
    book_info = _extract_book_inputs(account, target_prices)
    deliv_book = book_info["delivery"]
    full_marks = book_info["market_prices"]
    held_pos = deliv_book["positions"]

    fee_bps = float(account["fee_bps"])
    slippage_bps = float(account["slippage_bps"])
    impact = slippage_bps / 10_000.0
    deployable_equity = max(0.0, float(deliv_book["equity"]) * (1.0 - max(0.0, min(reserve_pct, 0.25))))

    target_map = t_work.set_index("symbol").to_dict("index")
    all_syms = sorted(set(held_pos.keys()) | set(target_map.keys()))

    raw_orders: list[dict[str, Any]] = []
    for sym in all_syms:
        cur_qty = int(held_pos.get(sym, {}).get("quantity", 0))
        tgt = target_map.get(sym)
        ref_px = float(tgt["close"]) if tgt is not None else float(full_marks.get(sym, 0.0))
        if not np.isfinite(ref_px) or ref_px <= 0:
            continue

        tgt_wt = float(tgt["target_weight"]) if tgt is not None else 0.0
        tgt_qty = int(np.floor((tgt_wt * deployable_equity) / ref_px)) if tgt is not None else 0
        delta_qty = tgt_qty - cur_qty
        if delta_qty == 0:
            continue

        side = "BUY" if delta_qty > 0 else "SELL"
        qty = abs(delta_qty)
        is_full_exit = tgt is None and cur_qty > 0
        is_reweight = cur_qty > 0 and tgt is not None
        cur_wt = (cur_qty * ref_px) / deployable_equity if deployable_equity > 0 else 0.0
        if not is_full_exit and (
            qty * ref_px < min_trade_notional_inr
            or (is_reweight and abs(tgt_wt - cur_wt) < min_trade_delta_wt)
        ):
            continue

        circuit_locked = bool(tgt.get("is_circuit_locked", False)) if tgt is not None else False
        skip_reason = "CIRCUIT_LOCK_RISK" if (skip_circuit_locked and circuit_locked) else ""
        est_fill_px = ref_px * (1.0 + impact if side == "BUY" else 1.0 - impact)
        est_turnover = qty * est_fill_px
        charges = paper_trading.calculate_trade_charges("DELIVERY", side, est_turnover, fee_bps)
        score_val = float(tgt["blend_ma10_mom60"]) if (tgt is not None and pd.notna(tgt.get("blend_ma10_mom60"))) else None

        raw_orders.append(
            {
                "symbol": sym,
                "side": side,
                "exec_order": 0 if side == "SELL" else 1,
                "current_qty": cur_qty,
                "target_qty": tgt_qty,
                "quantity": qty,
                "reference_price": round(ref_px, 2),
                "est_fill_price": round(est_fill_px, 2),
                "est_notional_inr": round(est_turnover, 2),
                "est_charges_inr": float(charges["total_charges"]),
                "score": score_val,
                "skip_reason": skip_reason,
            }
        )

    if not raw_orders:
        return pd.DataFrame(), {
            "delivery_cash_before": round(float(deliv_book["available_cash"]), 2),
            "delivery_equity_before": round(float(deliv_book["equity"]), 2),
            "deployable_equity": round(deployable_equity, 2),
            "sell_count": 0,
            "buy_count": 0,
            "est_sell_proceeds_inr": 0.0,
            "est_buy_outlay_inr": 0.0,
            "est_total_charges_inr": 0.0,
            "projected_cash_after": round(float(deliv_book["available_cash"]), 2),
            "skipped_count": 0,
        }

    orders_df = pd.DataFrame(raw_orders).sort_values(
        ["exec_order", "est_notional_inr", "symbol"], ascending=[True, False, True]
    ).reset_index(drop=True)

    # Simulate SELL cash inflow first, and guard aggregate BUY cash + charges against available cash
    active_sells = orders_df[(orders_df["side"] == "SELL") & (orders_df["skip_reason"] == "")]
    sell_inflow = float((active_sells["est_notional_inr"] - active_sells["est_charges_inr"]).sum())
    cash_budget = float(deliv_book["available_cash"]) + sell_inflow

    buy_mask = (orders_df["side"] == "BUY") & (orders_df["skip_reason"] == "")
    buy_outlay = float((orders_df.loc[buy_mask, "est_notional_inr"] + orders_df.loc[buy_mask, "est_charges_inr"]).sum())
    if buy_outlay > cash_budget > 0 and buy_outlay > 0:
        scale = max(0.0, (cash_budget * 0.995) / buy_outlay)
        for idx in orders_df.index[buy_mask]:
            new_qty = int(np.floor(orders_df.at[idx, "quantity"] * scale))
            if new_qty <= 0:
                orders_df.at[idx, "quantity"] = 0
                orders_df.at[idx, "est_notional_inr"] = 0.0
                orders_df.at[idx, "est_charges_inr"] = 0.0
                orders_df.at[idx, "skip_reason"] = "INSUFFICIENT_DELIVERY_CASH"
            else:
                orders_df.at[idx, "quantity"] = new_qty
                est_t = new_qty * float(orders_df.at[idx, "est_fill_price"])
                chg = paper_trading.calculate_trade_charges("DELIVERY", "BUY", est_t, fee_bps)
                orders_df.at[idx, "est_notional_inr"] = round(est_t, 2)
                orders_df.at[idx, "est_charges_inr"] = float(chg["total_charges"])

    active = orders_df[orders_df["skip_reason"] == ""]
    s_act = active[active["side"] == "SELL"]
    b_act = active[active["side"] == "BUY"]
    sell_net = float((s_act["est_notional_inr"] - s_act["est_charges_inr"]).sum())
    buy_gross = float((b_act["est_notional_inr"] + b_act["est_charges_inr"]).sum())

    summary = {
        "delivery_cash_before": round(float(deliv_book["available_cash"]), 2),
        "delivery_equity_before": round(float(deliv_book["equity"]), 2),
        "deployable_equity": round(deployable_equity, 2),
        "sell_count": int(len(s_act)),
        "buy_count": int(len(b_act)),
        "est_sell_proceeds_inr": round(sell_net, 2),
        "est_buy_outlay_inr": round(buy_gross, 2),
        "est_total_charges_inr": round(float(active["est_charges_inr"].sum()), 2),
        "projected_cash_after": round(float(deliv_book["available_cash"]) + sell_net - buy_gross, 2),
        "skipped_count": int((orders_df["skip_reason"] != "").sum()),
    }
    return orders_df, summary


def execute_basket_paper_orders(
    orders_df: pd.DataFrame,
    targets_df: pd.DataFrame,
    *,
    signal_date: str = "",
) -> dict[str, Any]:
    """Execute planned SELL-first orders into the DELIVERY paper-trading book."""
    if orders_df.empty:
        return {"filled_count": 0, "failed_count": 0, "total_charges_inr": 0.0, "fills": [], "errors": []}

    account = paper_trading.get_account()
    if account is None:
        raise RuntimeError("Paper trading account is not initialized.")
    t_work = targets_df.copy()
    t_work["symbol"] = t_work["symbol"].astype(str).map(paper_trading.normalize_symbol)
    t_work["close"] = pd.to_numeric(t_work["close"], errors="coerce")
    market_prices = dict(zip(t_work["symbol"], t_work["close"]))
    book_info = _extract_book_inputs(account, market_prices)
    full_marks = book_info["market_prices"]

    executable = orders_df[(orders_df["skip_reason"] == "") & (orders_df["quantity"] > 0)].sort_values("exec_order")
    fills: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    total_charges = 0.0

    for _, row in executable.iterrows():
        sym = str(row["symbol"])
        side = str(row["side"])
        qty = int(row["quantity"])
        ref_px = float(row["reference_price"])
        score = row.get("score")
        try:
            rec = paper_trading.place_order(
                symbol=sym,
                side=side,
                quantity=qty,
                reference_price=ref_px,
                account=account,
                source="blend_ma10_mom60_basket",
                quote_timestamp=signal_date,
                prediction={
                    "signal": side,
                    "probability_up": float(score) if pd.notna(score) else None,
                    "model_version": "blend_ma10_mom60_top50_v1",
                    "decision_timestamp": signal_date,
                    "horizon_min": 14400,
                },
                market_prices=full_marks,
                segment="DELIVERY",
                enforce_friction_filter=False,
            )
            fills.append(rec)
            total_charges += float(rec.get("charges", 0.0))
        except Exception as exc:
            errors.append({"symbol": sym, "side": side, "error": str(exc)})

    updated_account = paper_trading.get_account()
    updated_info = _extract_book_inputs(updated_account, full_marks)
    return {
        "filled_count": len(fills),
        "failed_count": len(errors),
        "total_charges_inr": round(total_charges, 2),
        "fills": fills,
        "errors": errors,
        "delivery_cash_after": round(float(updated_info["delivery"]["available_cash"]), 2),
        "delivery_equity_after": round(float(updated_info["delivery"]["equity"]), 2),
    }
