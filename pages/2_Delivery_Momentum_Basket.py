"""Streamlit page: Non-F&O Delivery + 60d Momentum (`blend_ma10_mom60`) Top-50 Basket.

Open with ``streamlit run app.py`` (auto-discovered under pages/) or
``streamlit run pages/2_Delivery_Momentum_Basket.py``.
"""
from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from blend_ma10_mom60_paper_bridge import (
    execute_basket_paper_orders,
    plan_basket_paper_orders,
)
import paper_trading
from generate_blend_ma10_mom60_targets import (
    DEFAULT_STATE_PATH,
    REMOTE_NSE_OFFICIAL,
    build_trade_blotter,
)
from monitor_blend_ma10_mom60_health import (
    _parse_iso_epoch,
    pick_fresher_csv,
    pick_fresher_json,
)
from nse_corporate_actions_layer import DEFAULT_CACHE_DIR
from persistent_store import GoogleDriveStore
from ui_charts import INTRADAY_UI_PAUSED, SWING_ONLY_UI

if SWING_ONLY_UI:
    st.stop()

LOCAL_TARGETS_LATEST = DEFAULT_CACHE_DIR / "targets_blend_ma10_mom60_latest.csv"
LOCAL_TRADES_LATEST = DEFAULT_CACHE_DIR / "trades_blend_ma10_mom60_latest.csv"
LOCAL_HEALTH_LATEST = DEFAULT_CACHE_DIR / "blend_ma10_mom60_health_latest.json"
FOLDER_MIME = "application/vnd.google-apps.folder"

st.set_page_config(page_title="Delivery + Momentum Top-50 Basket", layout="wide")


@st.cache_resource(ttl=300, show_spinner=False)
def _drive_store() -> GoogleDriveStore | None:
    try:
        return GoogleDriveStore()
    except Exception:
        return None


@st.cache_data(ttl=300, show_spinner=False)
def _read_drive_file_with_meta(filename: str) -> tuple[bytes | None, float | None]:
    store = _drive_store()
    if store is None:
        return None, None
    try:
        parent = store.root_id
        for part in REMOTE_NSE_OFFICIAL.split("/"):
            hit = store._find_child(parent, part, FOLDER_MIME)
            if not hit:
                return None, None
            parent = hit["id"]
        item = store._find_child(parent, filename)
        if not item:
            return None, None
        mod_epoch = _parse_iso_epoch(item.get("modifiedTime"))
        if mod_epoch is None:
            try:
                meta = (
                    store.service.files()
                    .get(fileId=item["id"], fields="modifiedTime")
                    .execute()
                )
                mod_epoch = _parse_iso_epoch(meta.get("modifiedTime"))
            except Exception:
                mod_epoch = None
        raw = store.service.files().get_media(fileId=item["id"]).execute()
        data = raw.read() if hasattr(raw, "read") else bytes(raw)
        return data, mod_epoch
    except Exception:
        return None, None


def _load_csv_local_or_drive(local_path: Path, filename: str) -> tuple[pd.DataFrame, str]:
    local_df: pd.DataFrame | None = None
    local_label = "Local cache"
    local_mtime: float | None = None
    if local_path.exists() and local_path.stat().st_size > 0:
        local_df = pd.read_csv(local_path)
        local_mtime = local_path.stat().st_mtime
    else:
        dated = sorted(DEFAULT_CACHE_DIR.glob(filename.replace("_latest", "_20*")))
        if dated:
            local_df = pd.read_csv(dated[-1])
            local_label = f"Local cache ({dated[-1].name})"
            local_mtime = dated[-1].stat().st_mtime

    raw, drive_mtime = _read_drive_file_with_meta(filename)
    drive_df = pd.read_csv(io.BytesIO(raw)) if raw else None
    return pick_fresher_csv(local_df, local_label, local_mtime, drive_df, drive_mtime)


def _load_json_local_or_drive(local_path: Path, filename: str) -> tuple[dict[str, Any], str]:
    local_payload: dict[str, Any] | None = None
    local_mtime: float | None = None
    if local_path.exists() and local_path.stat().st_size > 0:
        try:
            local_payload = json.loads(local_path.read_text(encoding="utf-8"))
            local_mtime = local_path.stat().st_mtime
        except Exception:
            local_payload = None

    raw, drive_mtime = _read_drive_file_with_meta(filename)
    drive_payload: dict[str, Any] | None = None
    if raw:
        try:
            drive_payload = json.loads(raw.decode("utf-8"))
        except Exception:
            drive_payload = None
    return pick_fresher_json(local_payload, local_mtime, drive_payload, drive_mtime)


def _load_state_local_or_drive() -> tuple[dict[str, Any], str]:
    return _load_json_local_or_drive(DEFAULT_STATE_PATH, DEFAULT_STATE_PATH.name)


st.title("Non-F&O Delivery + Momentum Top-50 Basket (`blend_ma10_mom60`)")
st.caption(
    "Frozen contract: NSE cash EQ (`INE%01%`), Non-F&O PIT, Close >= ₹20, 20d ADV >= ₹2 Cr | "
    "`0.70 * rank(deliv_ma10) + 0.30 * rank(ret_60)` | Top-50 with 150-rank hysteresis | "
    "Inverse-20d-vol weights (5% max cap) | Execute at `t+1` open or VWAP."
)

targets_df, targets_src = _load_csv_local_or_drive(LOCAL_TARGETS_LATEST, "targets_blend_ma10_mom60_latest.csv")
trades_df, trades_src = _load_csv_local_or_drive(LOCAL_TRADES_LATEST, "trades_blend_ma10_mom60_latest.csv")
state, state_src = _load_state_local_or_drive()
health, health_src = _load_json_local_or_drive(LOCAL_HEALTH_LATEST, LOCAL_HEALTH_LATEST.name)

with st.sidebar:
    st.subheader("Portfolio Sizing")
    capital_lakhs = st.number_input(
        "Capital (₹ Lakhs)",
        min_value=1.0,
        max_value=50000.0,
        value=100.0,
        step=10.0,
    )
    capital_inr = float(capital_lakhs) * 100_000.0
    action_filter = st.multiselect(
        "Blotter actions",
        ["SELL", "BUY", "REWEIGHT", "HOLD"],
        default=["SELL", "BUY", "REWEIGHT"],
    )
    st.divider()
    if st.button("Refresh from Drive", use_container_width=True):
        _read_drive_file_with_meta.clear()
        st.rerun()
    st.caption(f"Targets source: {targets_src}")
    st.caption(f"State source: {state_src}")
    st.caption(f"Health source: {health_src} (as of {health.get('as_of_date', 'N/A')})")
    st.caption(f"Last rebalance: {state.get('last_rebalance_date', 'N/A')} (10d cadence)")

if targets_df.empty:
    st.warning(
        "No `targets_blend_ma10_mom60_latest.csv` found locally or in Drive. "
        "Run `python generate_blend_ma10_mom60_targets.py --seed-continuous-state --commit-state` first."
    )
    st.stop()

# Dynamically rescale blotter notional & shares to chosen capital_inr
if not targets_df.empty and state.get("holdings"):
    # Recompute blotter against prior state if available, otherwise display stored trades scaled
    pass

scaled_trades = trades_df.copy()
if not scaled_trades.empty and "delta_wt_%" in scaled_trades.columns:
    scaled_trades["notional_inr"] = (scaled_trades["delta_wt_%"] / 100.0 * capital_inr).round(0)
    scaled_trades["est_shares"] = np.where(
        pd.to_numeric(scaled_trades["close"], errors="coerce") > 0,
        (scaled_trades["notional_inr"] / pd.to_numeric(scaled_trades["close"], errors="coerce")).round(0),
        0,
    ).astype(int)
    scaled_trades["pct_of_adv"] = np.where(
        pd.to_numeric(scaled_trades["adv_cr"], errors="coerce") > 0,
        (scaled_trades["notional_inr"].abs() / (pd.to_numeric(scaled_trades["adv_cr"], errors="coerce") * 1e7) * 100.0).round(2),
        np.nan,
    )

# Top summary KPIs
sig_date_str = (
    str(pd.to_datetime(targets_df["date"]).max().date())
    if "date" in targets_df.columns
    else str(state.get("last_rebalance_date", "Latest"))
)
one_way_to = 0.5 * float(scaled_trades["delta_wt_%"].abs().sum()) if not scaled_trades.empty else 0.0
buys = int((scaled_trades["action"] == "BUY").sum()) if not scaled_trades.empty else 0
sells = int((scaled_trades["action"] == "SELL").sum()) if not scaled_trades.empty else 0
rews = int((scaled_trades["action"] == "REWEIGHT").sum()) if not scaled_trades.empty else 0

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Signal Date", sig_date_str)
c2.metric("Target Positions", f"{len(targets_df)}")
c3.metric("Max Target Wt", f"{targets_df['target_weight'].max() * 100:.2f}%")
c4.metric("1-Way Turnover", f"{one_way_to:.1f}%")
c5.metric("Orders (S / B / R)", f"{sells} / {buys} / {rews}")

tab_blotter, tab_targets, tab_paper, tab_health, tab_bench = st.tabs(
    [
        "Rebalance Blotter",
        "Top-50 Target Holdings",
        "Paper Trading Execution",
        "Live Health & Drawdown",
        "Validated Backtest & Holdout",
    ]
)

with tab_blotter:
    if scaled_trades.empty:
        st.info("Trade blotter not available.")
    else:
        view = scaled_trades[scaled_trades["action"].isin(action_filter)].copy()
        if "pre_trade_flag" in view.columns:
            flagged = view[view["pre_trade_flag"] != "OK"]
            if not flagged.empty:
                st.warning(f"{len(flagged)} order(s) have pre-trade execution flags (circuit / ADV / upcoming CA). Review `pre_trade_flag` before routing.")
        st.dataframe(view, use_container_width=True, hide_index=True)
        st.download_button(
            "Download Rebalance Blotter CSV",
            data=view.to_csv(index=False).encode("utf-8"),
            file_name=f"trades_blend_ma10_mom60_{sig_date_str.replace('-', '')}.csv",
            mime="text/csv",
        )

with tab_targets:
    tview = targets_df.copy()
    tview["target_wt_%"] = (tview["target_weight"] * 100.0).round(2)
    tview["target_inr"] = (tview["target_weight"] * capital_inr).round(0)
    tview["adv_cr"] = (tview["adv_20d_inr"] / 1e7).round(2)
    tview["ret_60_%"] = (tview["ret_60"] * 100.0).round(2)
    tview["deliv_ma10"] = tview["deliv_ma10"].round(2)
    tview["score"] = tview["blend_ma10_mom60"].round(4)
    cols = [
        c for c in ("rank", "symbol", "was_held", "close", "target_wt_%", "target_inr", "adv_cr", "deliv_ma10", "ret_60_%", "score", "is_circuit_locked")
        if c in tview.columns
    ]
    st.dataframe(tview[cols], use_container_width=True, hide_index=True)
    st.download_button(
        "Download Target Basket CSV",
        data=tview[cols].to_csv(index=False).encode("utf-8"),
        file_name=f"targets_blend_ma10_mom60_{sig_date_str.replace('-', '')}.csv",
        mime="text/csv",
    )

with tab_paper:
    basket_wipe_fb = st.session_state.pop("basket_wipe_feedback", None)
    if isinstance(basket_wipe_fb, tuple) and len(basket_wipe_fb) == 2:
        fb_kind, fb_text = basket_wipe_fb
        if fb_kind == "success":
            st.success(fb_text)
        elif fb_kind == "warning":
            st.warning(fb_text)
        elif fb_kind == "error":
            st.error(fb_text)
        else:
            st.info(fb_text)
    st.caption("Stages SELL -> BUY orders against your live **DELIVERY** paper-trading book with 2026 NSE delivery statutory charges (`0.1%` STT, `0.015%` stamp, GST & exchange fees).")
    p_col1, p_col2 = st.columns(2)
    reserve_pct = p_col1.slider("Cash Fee Reserve (%)", min_value=0.5, max_value=5.0, value=1.5, step=0.25) / 100.0
    skip_circuit = p_col2.checkbox("Skip circuit-locked symbols (`high <= low`)", value=True)
    paper_trading.init_db()
    paper_account = paper_trading.get_account()
    if paper_account is None:
        st.info(
            f"Create a paper account with ₹{capital_inr:,.0f} for delivery and ₹5,000 held separately."
            if INTRADAY_UI_PAUSED else
            "No local/Drive paper-trading account exists yet. Initialize one below using your chosen sidebar capital "
            f"(₹{capital_inr:,.0f} Delivery + ₹5,000 Intraday reserve), or open the **Paper Trading** page."
        )
        if st.button(f"Initialize Paper Trading Account (₹{capital_inr:,.0f} Delivery)"):
            paper_trading.create_account(initial_cash=capital_inr + 5_000.0)
            st.rerun()
    else:
        try:
            planned_df, plan_summary = plan_basket_paper_orders(
                targets_df,
                reserve_pct=reserve_pct,
                skip_circuit_locked=skip_circuit,
            )
            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Delivery Equity", f"₹{plan_summary.get('delivery_equity_before', 0.0):,.0f}")
            m2.metric("Cash Before", f"₹{plan_summary.get('delivery_cash_before', 0.0):,.0f}")
            m3.metric("Planned Orders (S/B)", f"{plan_summary.get('sell_count', 0)} / {plan_summary.get('buy_count', 0)}")
            m4.metric("Est. Statutory Fees", f"₹{plan_summary.get('est_total_charges_inr', 0.0):,.2f}")
            m5.metric("Projected Cash After", f"₹{plan_summary.get('projected_cash_after', 0.0):,.0f}")

            if planned_df.empty:
                st.success("Delivery paper book is already aligned with the latest Top-50 target weights (or book equity is too small for whole shares).")
            else:
                st.dataframe(planned_df, use_container_width=True, hide_index=True)
                confirm_exec = st.checkbox(
                    f"Confirm booking {plan_summary.get('sell_count', 0)} SELL + {plan_summary.get('buy_count', 0)} BUY orders into the DELIVERY paper ledger",
                    value=False,
                )
                if st.button("Execute SELL -> BUY Basket in Delivery Paper Book", disabled=not confirm_exec, type="primary"):
                    exec_res = execute_basket_paper_orders(planned_df, targets_df, signal_date=sig_date_str)
                    if exec_res["failed_count"] == 0:
                        st.success(
                            f"Booked {exec_res['filled_count']} fills in DELIVERY book "
                            f"(charges ₹{exec_res['total_charges_inr']:,.2f} | ending cash ₹{exec_res['delivery_cash_after']:,.2f})."
                        )
                    else:
                        st.warning(
                            f"Booked {exec_res['filled_count']} fills, {exec_res['failed_count']} failed: {exec_res['errors'][:3]}"
                        )
        except Exception as exc:
            st.error(f"Unable to load Delivery paper book: {exc}")

        with st.expander("Danger zone · Wipe paper-trading memory & restart fresh", expanded=False):
            st.caption(
                "Permanently clears all paper-trading fills, daily P&L history, local SQLite/JSON, and connected Google Drive memory."
            )
            wipe_choice = st.radio(
                "Restart mode after wipe",
                [
                    f"Restart fresh (₹{capital_inr:,.0f} delivery + ₹5,000 held separately)"
                    if INTRADAY_UI_PAUSED else f"Restart fresh (₹{capital_inr:,.0f} Delivery + ₹5,000 Intraday)",
                    "Leave uninitialized",
                ],
                key="basket_wipe_mode",
            )
            confirm_wipe = st.checkbox(
                "I confirm permanently wiping paper-trading memory to restart fresh.",
                key="basket_wipe_confirm",
            )
            if st.button(
                "Wipe Paper Memory & Restart Fresh",
                key="basket_wipe_btn",
                disabled=not confirm_wipe,
            ):
                create_fresh_acct = wipe_choice.startswith("Restart fresh")
                del_res = paper_trading.delete_account_memory(
                    create_fresh=create_fresh_acct,
                    initial_cash=float(capital_inr) + 5_000.0,
                )
                if del_res.get("drive_error") and not create_fresh_acct:
                    st.session_state["paper_memory_hydrated"] = True
                else:
                    st.session_state.pop("paper_memory_hydrated", None)
                st.session_state.pop("paper_memory_last_sync_sig", None)
                st.session_state.pop("basket_wipe_confirm", None)
                if del_res.get("drive_error"):
                    st.session_state["basket_wipe_feedback"] = (
                        "warning",
                        "Local memory wiped, but Google Drive could not be cleared with the current runtime credentials. "
                        "Run the 'Wipe Paper-Trading Memory & Restart Fresh' GitHub workflow (uses owner OAuth). "
                        f"Detail: {del_res['drive_error']}",
                    )
                elif not del_res.get("drive_configured"):
                    st.session_state["basket_wipe_feedback"] = (
                        "warning",
                        "Local memory wiped. Google Drive is not configured here — trigger the 'Wipe Paper-Trading Memory & Restart Fresh' GitHub workflow if Drive also holds memory.",
                    )
                else:
                    st.session_state["basket_wipe_feedback"] = (
                        "success",
                        "Paper-trading memory wiped locally and on Google Drive.",
                    )
                st.rerun()

            st.divider()
            paper_trading._render_github_wipe_workflow_controls(
                key_prefix="basket_wipe",
                delivery_capital_default=float(capital_inr),
                restart_fresh_default=wipe_choice.startswith("Restart fresh"),
                feedback_key="basket_wipe_feedback",
                rerun_scope=None,
            )

with tab_health:
    if not health:
        st.info(
            "No `blend_ma10_mom60_health_latest.json` found locally or in Drive. "
            "Run `python monitor_blend_ma10_mom60_health.py` to generate it."
        )
    else:
        status = health.get("status", "UNKNOWN")
        reasons = "; ".join(health.get("reasons", []))
        if status == "HEALTHY":
            st.success(f"Status: **{status}** (as of `{health.get('as_of_date')}`, source: {health_src}) — {reasons}")
        elif status == "WATCH":
            st.warning(f"Status: **{status}** (as of `{health.get('as_of_date')}`, source: {health_src}) — {reasons}")
        else:
            st.error(f"Status: **{status}** (as of `{health.get('as_of_date')}`, source: {health_src}) — {reasons}")

        p_live = health.get("performance", {}).get("since_inception", {})
        ic_live = health.get("ic_10d_fwd", {}).get("blend_ma10_mom60", {}).get("since_inception", {})
        h1, h2, h3, h4, h5 = st.columns(5)
        h1.metric("Live Net Return", f"{p_live.get('net_ret_pct', 'N/A')}%", f"{p_live.get('excess_ret_pct', 'N/A')}% vs Univ")
        h2.metric("Live Sharpe", f"{p_live.get('ann_sharpe', 'N/A')}")
        h3.metric("Current DD", f"{p_live.get('current_dd_pct', 'N/A')}%")
        h4.metric("Max Daily DD", f"{p_live.get('max_dd_pct', 'N/A')}%")
        h5.metric("Live 10d Rank IC", f"{ic_live.get('mean_ic', 'N/A')}", f"t={ic_live.get('t_stat', 'N/A')}")

        perf_rows = []
        for lbl, k in (
            ("1M (21d)", "trailing_1m_21d"),
            ("3M (63d)", "trailing_3m_63d"),
            (f"Since {health.get('inception_date', '2026-05-07')}", "since_inception"),
        ):
            w = health.get("performance", {}).get(k, {})
            ic_w = health.get("ic_10d_fwd", {}).get("blend_ma10_mom60", {}).get(k, {})
            perf_rows.append(
                {
                    "Window": lbl,
                    "Net Ret %": w.get("net_ret_pct"),
                    "Univ Ret %": w.get("univ_ret_pct"),
                    "Excess %": w.get("excess_ret_pct"),
                    "Sharpe": w.get("ann_sharpe"),
                    "Max DD %": w.get("max_dd_pct"),
                    "Mean 10d IC": ic_w.get("mean_ic"),
                    "IC Pos %": ic_w.get("pos_pct"),
                }
            )
        st.dataframe(pd.DataFrame(perf_rows), use_container_width=True, hide_index=True)

with tab_bench:
    st.subheader("Live / Rolling OOS Telemetry (auto-updated daily)")
    st.caption(
        "Refreshed every weekday at ~20:00 IST by `Blend MA10 Mom60 Delivery Rebalance` "
        "(`monitor_blend_ma10_mom60_health.py --sync-drive`). "
        "Strategy parameters stay frozen (`70/30` weights, Top-50 / 150 hysteresis, `inv-vol`, `10d` cadence) — "
        "`weights_mutated: false`."
    )
    if not health:
        st.info(
            "No `blend_ma10_mom60_health_latest.json` found locally or in Google Drive. "
            "Run `python monitor_blend_ma10_mom60_health.py` to generate it."
        )
    else:
        as_of_str = str(health.get("as_of_date", "N/A"))
        inception_str = str(health.get("inception_date", "2026-05-07"))
        last_reb_str = (
            health.get("data_quality", {}).get("last_rebalance_date")
            or state.get("last_rebalance_date")
            or "N/A"
        )
        h_status = str(health.get("status", "UNKNOWN"))
        banner_fn = st.success if h_status == "HEALTHY" else (st.warning if h_status == "WATCH" else st.error)
        banner_fn(
            f"Rolling OOS as of **`{as_of_str}`** (source: **{health_src}**) | "
            f"Status: **{h_status}** | Last rebalance: `{last_reb_str}` (`10d` cadence) | "
            f"Frozen params (`weights_mutated={health.get('weights_mutated', False)}`)"
        )

        p10_live = health.get("performance", {}).get("since_inception", {})
        p20_live = health.get("performance_h20", {}).get("since_inception", {})
        ic10_live = health.get("ic_10d_fwd", {}).get("blend_ma10_mom60", {}).get("since_inception", {})
        ic20_live = health.get("ic_20d_fwd", {}).get("blend_ma10_mom60", {}).get("since_inception", {})

        b1, b2, b3, b4, b5 = st.columns(5)
        b1.metric("As-Of Date", as_of_str)
        b2.metric(
            "h=10d Live Net",
            f"{p10_live.get('net_ret_pct', 'N/A')}%",
            f"{p10_live.get('excess_ret_pct', 'N/A')}% vs Univ" if p10_live.get("excess_ret_pct") is not None else None,
        )
        b3.metric(
            "h=20d Live Net",
            f"{p20_live.get('net_ret_pct', 'N/A')}%" if p20_live else "Pending next run",
            f"{p20_live.get('excess_ret_pct', 'N/A')}% vs Univ" if p20_live.get("excess_ret_pct") is not None else None,
        )
        b4.metric(
            "10d Rank IC (Live)",
            f"{ic10_live.get('mean_ic', 'N/A')}",
            f"t={ic10_live.get('t_stat', 'N/A')} | {ic10_live.get('pos_pct', 'N/A')}% pos",
        )
        b5.metric(
            "20d Rank IC (Live)",
            f"{ic20_live.get('mean_ic', 'N/A')}" if ic20_live else "Pending next run",
            f"t={ic20_live.get('t_stat', 'N/A')} | {ic20_live.get('pos_pct', 'N/A')}% pos" if ic20_live else None,
        )

        rolling_rows = []
        for horizon_label, perf_key, ic_key in (
            ("h=10d", "performance", "ic_10d_fwd"),
            ("h=20d", "performance_h20", "ic_20d_fwd"),
        ):
            perf_grp = health.get(perf_key, {})
            ic_grp = health.get(ic_key, {}).get("blend_ma10_mom60", {})
            if not perf_grp and not ic_grp:
                continue
            for win_label, win_key in (
                ("1M (21d)", "trailing_1m_21d"),
                ("3M (63d)", "trailing_3m_63d"),
                (f"Since {inception_str}", "since_inception"),
            ):
                pw = perf_grp.get(win_key, {})
                iw = ic_grp.get(win_key, {})
                rolling_rows.append(
                    {
                        "Horizon": horizon_label,
                        "Window": win_label,
                        "End Date": pw.get("end_date") or iw.get("end_date"),
                        "Net Ret %": pw.get("net_ret_pct"),
                        "Univ Ret %": pw.get("univ_ret_pct"),
                        "Excess %": pw.get("excess_ret_pct"),
                        "Sharpe": pw.get("ann_sharpe"),
                        "Max DD %": pw.get("max_dd_pct"),
                        "Mean IC": iw.get("mean_ic"),
                        "IC t-stat": iw.get("t_stat"),
                        "IC Pos %": iw.get("pos_pct"),
                    }
                )
        if rolling_rows:
            st.dataframe(pd.DataFrame(rolling_rows), use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("Frozen Validation Baselines (static reference)")
    st.markdown(
        r"""
        These numbers are intentionally frozen from the pre-deployment validation study (`2026-12-15` cutoff) and are kept for comparison against the auto-updated live telemetry above.

        **Research Sample (`2016-01-01` .. `2026-05-06`, net of 35 bps RT, `open_t1 -> open_{t+1+h}`):**
        - `h=10d`: **37.66% CAGR** (Univ `18.39%`, Nifty `12.36%`), **Sharpe 1.51**, **Sortino 2.50**, **MaxDD -32.3%**, **$\text{IR}_{\text{Nifty}}$ 1.22**
        - `h=20d`: **34.97% CAGR** (Univ `17.95%`, Nifty `12.58%`), **Sharpe 1.34**, **Sortino 2.27**, **MaxDD -31.7%**, **$\text{IR}_{\text{Nifty}}$ 1.21**

        **Single-Shot OOS Holdout (`2026-05-07` .. `2026-12-15`, net of 35 bps RT):**
        - 20d Rank IC: **+0.0860** ($t=9.93$, positive on **96.2%** of sessions)
        - `h=10d` continuous: **+10.59%** vs Univ `+4.36%` / Nifty `+8.48%` (**Sharpe 2.04**, MaxDD `-4.9%`)
        - `h=20d` continuous: **+8.42%** vs Univ `+3.70%` / Nifty `+5.30%` (**Sharpe 1.58**, MaxDD `-2.6%`)

        **Execution Stress (`2016-01-01` .. `2026-12-15`, 35 bps RT):**
        - `h=10d`: `37.10%` (`open[t+1]`) / `36.63%` (`vwap[t+1]`, SR `1.55`) / `36.40%` (`close[t+1]`, SR `1.56`)
        - Survives up to `100 bps` RT (`29.91%` CAGR at `10d`, `30.26%` at `20d`).
        """
    )
