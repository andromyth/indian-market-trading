"""Unified Stock Finder combining Intraday and Delivery discovery signals in one view.

Consolidates:
- Intraday 5-minute NSE / Champion snapshot signals (authoritative 500 roster)
- Intraday Selection conditional watchlist (`next_profile` from latest audit report)
- Non-F&O Delivery + Momentum Top-50 basket (`blend_ma10_mom60` targets & trades)
- One-click jumps to Intraday 5m chart or 7-session Delivery OHLC outlook in Live Desk
"""
from __future__ import annotations

import html
import io
import json
from typing import Any, Callable

import numpy as np
import pandas as pd
import streamlit as st

from generate_blend_ma10_mom60_targets import REMOTE_NSE_OFFICIAL
from intraday_selection_audit import LATEST as SELECTION_LATEST_PATH
from nse_corporate_actions_layer import DEFAULT_CACHE_DIR
from prediction_readiness import stored_prediction_is_ready
from prediction_universe import _download_bytes
from ui_charts import render_probability_gauge_html, signal_pill_html

FOLDER_MIME = "application/vnd.google-apps.folder"
LOCAL_TARGETS_LATEST = DEFAULT_CACHE_DIR / "targets_blend_ma10_mom60_latest.csv"
LOCAL_TRADES_LATEST = DEFAULT_CACHE_DIR / "trades_blend_ma10_mom60_latest.csv"
_BEST_FIT_ORDER = {"Both": 0, "Intraday": 1, "Delivery": 2, "Watch": 3}

UNIFIED_COLUMNS = [
    "Symbol",
    "Best Fit",
    "LTP (₹)",
    "Intraday Signal",
    "Intraday P(up) %",
    "Intraday Exp %",
    "Intraday Ready",
    "Selection Watch",
    "Delivery Rank",
    "Delivery Action",
    "Delivery Wt %",
    "Deliv MA10",
    "60d Ret %",
    "Delivery Score",
    "ADV (₹ Cr)",
    "Circuit Locked",
]


def normalize_symbol(raw: Any) -> str:
    """Normalize NSE ticker strings to uppercase canonical symbol roots."""
    text = str(raw or "").strip().upper()
    if text.endswith(".NS") or text.endswith(".BO"):
        text = text[:-3]
    return text


def _pick_first_numeric(row: dict[str, Any], *keys: str) -> float:
    for key in keys:
        if key in row and row[key] is not None:
            val = pd.to_numeric(row[key], errors="coerce")
            if pd.notna(val) and np.isfinite(float(val)):
                return float(val)
    return float("nan")


def _format_selection_note(picks: list[dict[str, Any]]) -> str:
    if not picks:
        return "—"
    parts: list[str] = []
    for pick in sorted(
        picks,
        key=lambda p: (
            -float(p.get("score", 0.0) or 0.0),
            int(p.get("minutes", 0) or 0),
        ),
    )[:2]:
        side = str(pick.get("side") or "").strip().upper() or "—"
        mins = pick.get("minutes")
        score = pd.to_numeric(pick.get("score"), errors="coerce")
        period = str(pick.get("period") or "").strip()
        clock_str = f"{period[:2]}:{period[2:]}" if len(period) == 4 and period.isdigit() else period
        score_str = f" ({float(score):+.1f} bps)" if pd.notna(score) else ""
        prefix = f"{clock_str} " if clock_str else ""
        hold_str = f" · {int(mins)}m" if mins is not None and pd.notna(pd.to_numeric(mins, errors="coerce")) else ""
        parts.append(f"{prefix}{side}{hold_str}{score_str}".strip())
    extra = f" +{len(picks) - 2}" if len(picks) > 2 else ""
    return " | ".join(parts) + extra


def build_unified_stock_table(
    intraday_df: pd.DataFrame | None = None,
    selection_picks: list[dict[str, Any]] | None = None,
    delivery_targets_df: pd.DataFrame | None = None,
    delivery_trades_df: pd.DataFrame | None = None,
    roster: set[str] | None = None,
) -> pd.DataFrame:
    """Merge Intraday, Selection, and Delivery signals into one row per symbol."""
    records: dict[str, dict[str, Any]] = {}

    def ensure_row(sym: str) -> dict[str, Any]:
        if sym not in records:
            records[sym] = {
                "Symbol": sym,
                "Best Fit": "Watch",
                "LTP (₹)": float("nan"),
                "Intraday Signal": "",
                "Intraday P(up) %": float("nan"),
                "Intraday Exp %": float("nan"),
                "Intraday Ready": False,
                "Selection Watch": "—",
                "_has_selection": False,
                "Delivery Rank": float("nan"),
                "Delivery Action": "",
                "Delivery Wt %": float("nan"),
                "Deliv MA10": float("nan"),
                "60d Ret %": float("nan"),
                "Delivery Score": float("nan"),
                "ADV (₹ Cr)": float("nan"),
                "Circuit Locked": False,
            }
        return records[sym]

    # 1. Intraday 5-minute / Champion snapshot rows
    if intraday_df is not None and not intraday_df.empty and "symbol" in intraday_df.columns:
        for raw in intraday_df.to_dict(orient="records"):
            sym = normalize_symbol(raw.get("symbol"))
            if not sym or (roster and sym not in roster):
                continue
            entry = ensure_row(sym)
            ltp = _pick_first_numeric(raw, "actual_market_value", "actual_observed_price", "reference_price")
            if np.isfinite(ltp):
                entry["LTP (₹)"] = ltp
            sig = str(raw.get("signal") or "").strip().upper()
            if sig and sig != "NAN":
                entry["Intraday Signal"] = sig
            prob = _pick_first_numeric(raw, "probability_up_session_close", "probability_up_30m")
            if np.isfinite(prob):
                entry["Intraday P(up) %"] = round(prob * 100.0, 2)
            exp_ret = _pick_first_numeric(raw, "expected_return_session_close", "expected_return_30m")
            if np.isfinite(exp_ret):
                entry["Intraday Exp %"] = round(exp_ret * 100.0, 3)
            try:
                entry["Intraday Ready"] = bool(stored_prediction_is_ready(pd.Series(raw)))
            except Exception:
                entry["Intraday Ready"] = False

    # 2. Intraday Selection conditional watchlist picks
    if selection_picks:
        by_sym: dict[str, list[dict[str, Any]]] = {}
        for pick in selection_picks:
            if not isinstance(pick, dict):
                continue
            sym = normalize_symbol(pick.get("symbol"))
            if not sym or (roster and sym not in roster):
                continue
            by_sym.setdefault(sym, []).append(pick)
        for sym, sym_picks in by_sym.items():
            entry = ensure_row(sym)
            entry["Selection Watch"] = _format_selection_note(sym_picks)
            entry["_has_selection"] = True

    # 3. Delivery + Momentum Top-50 target basket
    if delivery_targets_df is not None and not delivery_targets_df.empty and "symbol" in delivery_targets_df.columns:
        for raw in delivery_targets_df.to_dict(orient="records"):
            sym = normalize_symbol(raw.get("symbol"))
            if not sym:
                continue
            entry = ensure_row(sym)
            rank_val = _pick_first_numeric(raw, "rank")
            if np.isfinite(rank_val):
                entry["Delivery Rank"] = int(rank_val)
            close_val = _pick_first_numeric(raw, "close")
            if not np.isfinite(entry["LTP (₹)"]) and np.isfinite(close_val):
                entry["LTP (₹)"] = close_val
            wt = _pick_first_numeric(raw, "target_weight")
            if np.isfinite(wt):
                entry["Delivery Wt %"] = round(wt * 100.0, 2)
            deliv = _pick_first_numeric(raw, "deliv_ma10")
            if np.isfinite(deliv):
                entry["Deliv MA10"] = round(deliv, 2)
            ret60 = _pick_first_numeric(raw, "ret_60")
            if np.isfinite(ret60):
                entry["60d Ret %"] = round(ret60 * 100.0, 2)
            score = _pick_first_numeric(raw, "blend_ma10_mom60")
            if np.isfinite(score):
                entry["Delivery Score"] = round(score, 4)
            adv_inr = _pick_first_numeric(raw, "adv_20d_inr")
            if np.isfinite(adv_inr):
                entry["ADV (₹ Cr)"] = round(adv_inr / 1e7, 2)
            entry["Circuit Locked"] = bool(raw.get("is_circuit_locked", False))

    # 4. Delivery rebalance trades (action BUY/REWEIGHT/HOLD/SELL)
    if delivery_trades_df is not None and not delivery_trades_df.empty and "symbol" in delivery_trades_df.columns:
        for raw in delivery_trades_df.to_dict(orient="records"):
            sym = normalize_symbol(raw.get("symbol"))
            if not sym or sym not in records:
                continue
            action = str(raw.get("action") or "").strip().upper()
            if action and action != "NAN":
                records[sym]["Delivery Action"] = action

    if not records:
        return pd.DataFrame(columns=UNIFIED_COLUMNS)

    rows = list(records.values())
    for row in rows:
        has_intraday_pick = row["Intraday Signal"] in {"BUY", "SELL"} or row["_has_selection"]
        has_delivery_pick = np.isfinite(row["Delivery Rank"])
        if has_intraday_pick and has_delivery_pick:
            row["Best Fit"] = "Both"
        elif has_intraday_pick:
            row["Best Fit"] = "Intraday"
        elif has_delivery_pick:
            row["Best Fit"] = "Delivery"
        else:
            row["Best Fit"] = "Watch"

    df = pd.DataFrame(rows)
    df["_fit_order"] = df["Best Fit"].map(_BEST_FIT_ORDER).fillna(99)
    df["_ready_order"] = (~df["Intraday Ready"].astype(bool)).astype(int)
    df["_exp_sort"] = pd.to_numeric(df["Intraday Exp %"], errors="coerce")
    df["_rank_sort"] = pd.to_numeric(df["Delivery Rank"], errors="coerce")
    df = df.sort_values(
        ["_fit_order", "_ready_order", "_exp_sort", "_rank_sort", "Symbol"],
        ascending=[True, True, False, True, True],
        na_position="last",
    )
    return df[UNIFIED_COLUMNS].reset_index(drop=True)


def filter_unified_stocks(
    df: pd.DataFrame,
    mode: str = "All",
    signal_filter: str = "All",
    query: str = "",
    actionable_only: bool = False,
) -> pd.DataFrame:
    """Filter the unified stock finder table without mutating the source frame."""
    if df is None or df.empty:
        return pd.DataFrame(columns=UNIFIED_COLUMNS)

    out = df.copy()
    if mode == "Both":
        out = out.loc[out["Best Fit"] == "Both"]
    elif mode == "Intraday":
        out = out.loc[out["Best Fit"].isin({"Both", "Intraday"}) | out["Intraday Signal"].ne("")]
    elif mode == "Delivery":
        out = out.loc[out["Delivery Rank"].notna()]

    if actionable_only:
        is_intraday_ready = out["Intraday Ready"].astype(bool) & out["Intraday Signal"].isin({"BUY", "SELL"})
        is_selection = out["Selection Watch"].astype(str) != "—"
        is_delivery = out["Delivery Rank"].notna()
        if mode == "Intraday":
            out = out.loc[is_intraday_ready | is_selection]
        elif mode == "Delivery":
            out = out.loc[is_delivery]
        else:
            out = out.loc[is_intraday_ready | is_selection | is_delivery]

    sig = str(signal_filter or "All").strip().upper()
    if sig in {"BUY", "SELL", "HOLD"}:
        if mode == "Delivery":
            out = out.loc[out["Delivery Action"].astype(str).str.upper() == sig]
        elif mode == "Intraday":
            out = out.loc[out["Intraday Signal"].astype(str).str.upper() == sig]
        else:
            out = out.loc[
                (out["Intraday Signal"].astype(str).str.upper() == sig)
                | (out["Delivery Action"].astype(str).str.upper() == sig)
            ]

    clean_q = normalize_symbol(query)
    if clean_q:
        out = out.loc[out["Symbol"].astype(str).str.upper().str.contains(clean_q, regex=False)]

    return out.reset_index(drop=True)


def _read_drive_official_file(store: Any, filename: str) -> bytes | None:
    if store is None:
        return None
    try:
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


def _load_delivery_csv(store: Any, local_path: Any, filename: str) -> tuple[pd.DataFrame, str]:
    try:
        if local_path.exists() and local_path.stat().st_size > 0:
            return pd.read_csv(local_path), "Local cache"
        dated = sorted(DEFAULT_CACHE_DIR.glob(filename.replace("_latest", "_20*")))
        if dated:
            return pd.read_csv(dated[-1]), f"Local cache ({dated[-1].name})"
    except Exception:
        pass
    raw = _read_drive_official_file(store, filename)
    if raw:
        try:
            return pd.read_csv(io.BytesIO(raw)), "Google Drive"
        except Exception:
            pass
    return pd.DataFrame(), "Unavailable"


@st.cache_data(ttl=120, show_spinner=False)
def _load_selection_watchlist(_store: Any, refresh_revision: int = 0) -> tuple[list[dict[str, Any]], str]:
    del refresh_revision
    if _store is None:
        return [], "Drive unavailable"
    try:
        payload = _download_bytes(_store, SELECTION_LATEST_PATH)
        if not payload:
            return [], "No report"
        report = json.loads(payload)
        picks = report.get("timing", {}).get("next_profile", []) or []
        target = str(report.get("target") or report.get("session") or "")
        label = f"{len(picks)} qualified ({target})" if target else f"{len(picks)} qualified"
        return picks, label
    except Exception:
        return [], "Unavailable"


@st.cache_data(ttl=180, show_spinner=False)
def _load_delivery_basket(_store: Any, refresh_revision: int = 0) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    del refresh_revision
    targets_df, targets_src = _load_delivery_csv(
        _store, LOCAL_TARGETS_LATEST, "targets_blend_ma10_mom60_latest.csv"
    )
    trades_df, _ = _load_delivery_csv(
        _store, LOCAL_TRADES_LATEST, "trades_blend_ma10_mom60_latest.csv"
    )
    if targets_df.empty:
        return pd.DataFrame(), pd.DataFrame(), targets_src
    sig_date = ""
    if "date" in targets_df.columns:
        parsed = pd.to_datetime(targets_df["date"], errors="coerce").max()
        if pd.notna(parsed):
            sig_date = f" · {parsed.date()}"
    return targets_df, trades_df, f"{len(targets_df)} names ({targets_src}{sig_date})"


def _safe_drive_store(get_drive_store: Callable[[], Any] | None) -> Any:
    if get_drive_store is None:
        return None
    try:
        return get_drive_store()
    except Exception:
        return None


def _source_chip(label: str, detail: str, ok: bool) -> str:
    dot = "status-dot-live" if ok else "status-dot-closed"
    return (
        f'<span class="hero-status-chip"><span class="{dot}"></span>'
        f'{html.escape(label)}: {html.escape(detail)}</span>'
    )


def render_swing_finder(swing_loader: Callable, refresh_revision: int) -> None:
    """Search the published Swing universe without recomputing ranks after filtering."""
    search, scope, refresh = st.columns([2, 1, 1], vertical_alignment="bottom")
    query = normalize_symbol(search.text_input("Find a stock", placeholder="NSE symbol", key="swing_find"))
    group = scope.selectbox("Show", ["Top 20", "All eligible"])
    if refresh.button("Refresh rankings", width="stretch"):
        refresh_revision += 1
        st.session_state["trading_refresh_revision"] = refresh_revision
    try:
        result = swing_loader(refresh_revision)
    except Exception as exc:
        st.info(f"Swing rankings unavailable ({type(exc).__name__}).")
        return
    data = result.get("top_picks" if group == "Top 20" else "universe")
    if result.get("status") != "READY" or not isinstance(data, pd.DataFrame) or data.empty:
        st.info(result.get("reason") or "No eligible swing predictions are available yet.")
        return
    from swing_ui import swing_model_label, swing_decision_label, swing_publication_label
    st.caption(f"{swing_model_label(result)} · Data through {result['session_date']} · {swing_publication_label(result)}")
    if decision := swing_decision_label(result):
        st.caption(decision)
    rows = data.loc[data["eligible_rank"].notna()].sort_values("eligible_rank")
    if query:
        rows = rows.loc[rows["symbol"].str.contains(query, regex=False, na=False)]
    if rows.empty:
        st.info("No stocks match these filters.")
        return
    columns = {"eligible_rank": "Rank", "symbol": "Symbol", "close": "Prev close (₹)",
               "live_open_price": "Open (₹)", "live_gap_pct": "Gap %",
               "gap_guard_status": "Gap check", "news_guard_status": "News check"}
    from swing_v3_1_i import VERSION
    if result.get("selection_version") == VERSION:
        columns.update({"i_sector": "Sector", "i_weight_pct": "Model weight %"})
    view = rows.reindex(columns=columns).rename(columns=columns)
    if "Model weight %" in view:
        view["Model weight %"] = view["Model weight %"].round(2)
    for col in ("Prev close (₹)", "Open (₹)", "Gap %"):
        view[col] = pd.to_numeric(view[col], errors="coerce").round(2)
    st.dataframe(view, width="stretch", hide_index=True)
    _finder_actions(view, f"swing_stocks_{result['session_date']}.csv", workspace="Open forecast")


def render_delivery_finder(get_drive_store: Callable, refresh_revision: int) -> None:
    """Use only the delivery basket for the table, filters and download."""
    search, action, refresh = st.columns([2, 1, 1], vertical_alignment="bottom")
    query = search.text_input("Find a stock", placeholder="NSE symbol", key="delivery_find")
    signal = action.selectbox("Basket action", ["All", "BUY", "SELL", "HOLD", "REWEIGHT"])
    if refresh.button("Refresh basket", width="stretch"):
        _load_delivery_basket.clear()
    targets, trades, source = _load_delivery_basket(_safe_drive_store(get_drive_store), refresh_revision)
    if targets.empty:
        st.info("No delivery basket is available yet. Refresh after the next publication.")
        return
    stocks = build_unified_stock_table(delivery_targets_df=targets, delivery_trades_df=trades)
    stocks = filter_unified_stocks(stocks, mode="Delivery", query=query)
    if signal != "All":
        stocks = stocks.loc[stocks["Delivery Action"].eq(signal)]
    st.caption(f"Momentum basket · {source}")
    if stocks.empty:
        st.info("No stocks match these filters.")
        return
    view = stocks[["Delivery Rank", "Symbol", "LTP (₹)", "Delivery Action", "Delivery Wt %",
                   "Deliv MA10", "60d Ret %", "Delivery Score", "ADV (₹ Cr)", "Circuit Locked"]]
    view = view.rename(columns={"LTP (₹)": "Close (₹)"})
    st.dataframe(view, width="stretch", hide_index=True)
    _finder_actions(view, "delivery_stocks.csv")


def _finder_actions(view: pd.DataFrame, filename: str, *, workspace: str = "Delivery · 7 sessions") -> None:
    def open_forecast():
        st.session_state["trading_selected_root"] = st.session_state["delivery_finder_pick"]
        st.session_state.pop("trading_stock_selector", None)
        st.session_state["trading_workspace"] = workspace

    pick, jump, download = st.columns([2, 1, 1], vertical_alignment="bottom")
    pick.selectbox("Stock", view["Symbol"].tolist(), key="delivery_finder_pick")
    jump.button("Open forecast", on_click=open_forecast, width="stretch")
    download.download_button("Download CSV", view.to_csv(index=False).encode("utf-8"),
                             file_name=filename, mime="text/csv", width="stretch")


def render_stock_finder(
    *,
    get_intraday_snapshot: Callable[..., dict[str, Any]],
    get_drive_store: Callable[[], Any] | None,
    pinned_roster: list[str] | None,
    refresh_revision: int = 0,
    on_refresh: Callable[[], None] | None = None,
    on_open_in_live_desk: Callable[[str, str], None] | None = None,
) -> None:
    """Render the unified Intraday + Delivery Stock Finder view."""
    store = _safe_drive_store(get_drive_store)
    roster_set = {normalize_symbol(s) for s in (pinned_roster or []) if normalize_symbol(s)} or None

    with st.spinner("Combining Intraday and Delivery signals..."):
        intraday_snap = get_intraday_snapshot(refresh_revision, prefer_ready_cycles=True)
        intraday_ok = intraday_snap.get("status") == "OK"
        intraday_df = intraday_snap.get("rows", pd.DataFrame()) if intraday_ok else pd.DataFrame()
        intraday_label = (
            str(intraday_snap.get("cycle_minute_ist") or intraday_snap.get("session_date") or "Loaded")
            if intraday_ok
            else str(intraday_snap.get("reason") or intraday_snap.get("status") or "Unavailable")
        )

        selection_picks, selection_label = _load_selection_watchlist(store, refresh_revision)
        delivery_targets_df, delivery_trades_df, delivery_label = _load_delivery_basket(store, refresh_revision)

    unified = build_unified_stock_table(
        intraday_df=intraday_df,
        selection_picks=selection_picks,
        delivery_targets_df=delivery_targets_df,
        delivery_trades_df=delivery_trades_df,
        roster=roster_set,
    )

    chips = "".join(
        [
            _source_chip("Intraday 5m", intraday_label[:40], intraday_ok),
            _source_chip("Selection", selection_label[:40], bool(selection_picks)),
            _source_chip("Delivery Top-50", delivery_label[:40], not delivery_targets_df.empty),
        ]
    )
    st.markdown(
        f"""
        <div class="trading-hero">
          <div>
            <div class="trading-eyebrow">NSE · Unified Screener</div>
            <div class="trading-title">Stock <span style="color:#5eead4">Finder</span></div>
            <div class="trading-subtitle">Intraday 5-minute signals, Selection watchlist, and Delivery Top-50 basket in one tab</div>
          </div>
          <div style="display:flex;gap:.5rem;align-items:center;flex-wrap:wrap;">{chips}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if unified.empty:
        st.info(
            "No live Intraday or Delivery signal files are reachable right now. "
            "Connect Google Drive or populate local cache files (`targets_blend_ma10_mom60_latest.csv`), then click Refresh."
        )
        if on_refresh and st.button("↻ Retry loading signals", key="stock_finder_retry"):
            _load_selection_watchlist.clear()
            _load_delivery_basket.clear()
            on_refresh()
        return

    # Filter toolbar
    f_mode, f_sig, f_search, f_ready, f_ref = st.columns([1.85, 1.45, 1.15, 0.9, 0.65], vertical_alignment="bottom")
    with f_mode:
        mode = st.segmented_control(
            "Investment type",
            ["All", "Both", "Intraday", "Delivery"],
            default="All",
            key="stock_finder_mode",
            width="stretch",
        ) or "All"
    with f_sig:
        signal_filter = st.segmented_control(
            "Action",
            ["All", "BUY", "SELL", "HOLD"],
            default="All",
            key="stock_finder_signal",
            width="stretch",
        ) or "All"
    with f_search:
        query = st.text_input(
            "Ticker",
            key="stock_finder_query",
            placeholder="e.g. RELIANCE",
        )
    with f_ready:
        actionable_only = st.toggle(
            "Actionable only",
            value=False,
            key="stock_finder_actionable_only",
            help="Hide HOLD / warming rows and keep only ready intraday BUY/SELL, Selection picks, and Delivery Top-50 names.",
        )
    with f_ref:
        if st.button("↻ Refresh", key="stock_finder_refresh", type="primary", use_container_width=True):
            _load_selection_watchlist.clear()
            _load_delivery_basket.clear()
            if on_refresh is not None:
                on_refresh()

    filtered = filter_unified_stocks(
        unified,
        mode=mode,
        signal_filter=signal_filter,
        query=query,
        actionable_only=actionable_only,
    )

    both_count = int((filtered["Best Fit"] == "Both").sum())
    intraday_buy = int((filtered["Intraday Signal"] == "BUY").sum())
    intraday_sell = int((filtered["Intraday Signal"] == "SELL").sum())
    delivery_count = int(filtered["Delivery Rank"].notna().sum())

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Stocks Shown", f"{len(filtered):,}")
    k2.metric("Both (Intraday + Delivery)", f"{both_count:,}")
    k3.metric("Intraday BUY / SELL", f"{intraday_buy:,} / {intraday_sell:,}")
    k4.metric("Delivery Top-50", f"{delivery_count:,}")

    st.dataframe(
        filtered,
        width="stretch",
        hide_index=True,
        height=460,
        column_config={
            "LTP (₹)": st.column_config.NumberColumn(format="₹%.2f"),
            "Intraday P(up) %": st.column_config.ProgressColumn(
                "Intraday P(up)", format="%.1f%%", min_value=0, max_value=100
            ),
            "Intraday Exp %": st.column_config.NumberColumn(format="%+.2f%%"),
            "Intraday Ready": st.column_config.CheckboxColumn("Ready"),
            "Delivery Rank": st.column_config.NumberColumn(format="#%.0f"),
            "Delivery Wt %": st.column_config.NumberColumn(format="%.2f%%"),
            "60d Ret %": st.column_config.NumberColumn(format="%+.1f%%"),
            "ADV (₹ Cr)": st.column_config.NumberColumn(format="₹%.1f Cr"),
            "Circuit Locked": st.column_config.CheckboxColumn("Circuit"),
        },
    )

    dl_col, hint_col = st.columns([1.2, 3.8])
    with dl_col:
        st.download_button(
            "Download CSV",
            data=filtered.to_csv(index=False).encode("utf-8"),
            file_name="stock_finder_unified.csv",
            mime="text/csv",
            key="stock_finder_download",
        )
    with hint_col:
        st.caption(
            "Sorted by fit (`Both` → `Intraday` → `Delivery` → `Watch`), then ready intraday signals by expected move, "
            "then Delivery Top-50 rank. Missing or unavailable sources are left blank, never estimated."
        )

    if filtered.empty:
        return

    # Inline side-by-side stock inspector so users stay in one tab
    st.divider()
    symbols = filtered["Symbol"].tolist()
    pick_col, btn_i_col, btn_d_col = st.columns([2.2, 1.15, 1.15], vertical_alignment="bottom")
    with pick_col:
        picked = st.selectbox(
            "Inspect one stock side-by-side (Intraday + Delivery)",
            symbols,
            key="stock_finder_inspect_symbol",
        )
    with btn_i_col:
        if on_open_in_live_desk and st.button(
            f"{picked} · Intraday chart",
            key="stock_finder_open_live_intraday",
            use_container_width=True,
        ):
            on_open_in_live_desk(picked, "Intraday · 5 minute")
    with btn_d_col:
        if on_open_in_live_desk and st.button(
            f"{picked} · 7-day forecast",
            key="stock_finder_open_live_delivery",
            use_container_width=True,
        ):
            on_open_in_live_desk(picked, "Delivery · 7 sessions")

    row = filtered.loc[filtered["Symbol"] == picked].iloc[0]
    left, right = st.columns(2, gap="medium")
    with left:
        sig_html = signal_pill_html(row["Intraday Signal"] or "UNAVAILABLE")
        ltp_str = f"₹{float(row['LTP (₹)']):,.2f}" if pd.notna(row["LTP (₹)"]) else "—"
        exp_str = f"{float(row['Intraday Exp %']):+.2f}%" if pd.notna(row["Intraday Exp %"]) else "—"
        prob_val = float(row["Intraday P(up) %"]) / 100.0 if pd.notna(row["Intraday P(up) %"]) else None
        ready_txt = "READY" if bool(row["Intraday Ready"]) else "Not ready / warming"
        st.markdown(
            f"""
            <div class="terminal-card terminal-card-info">
              <div class="terminal-label">Intraday · 5-minute & Selection</div>
              <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:.35rem;">
                <span class="terminal-value">{html.escape(picked)} · {ltp_str}</span>
                {sig_html}
              </div>
              {render_probability_gauge_html(prob_val, "P(up) to close")}
              <div class="terminal-sub" style="margin-top:.45rem;">
                Exp. move: <strong>{exp_str}</strong> · Status: <strong>{ready_txt}</strong><br/>
                Selection watchlist: <strong>{html.escape(str(row["Selection Watch"]))}</strong>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with right:
        in_basket = pd.notna(row["Delivery Rank"])
        rank_str = f"#{int(row['Delivery Rank'])}" if in_basket else "Not in Top-50"
        action_html = signal_pill_html(row["Delivery Action"] or ("BASKET" if in_basket else "NONE"))
        wt_str = f"{float(row['Delivery Wt %']):.2f}%" if pd.notna(row["Delivery Wt %"]) else "—"
        ret60_str = f"{float(row['60d Ret %']):+.1f}%" if pd.notna(row["60d Ret %"]) else "—"
        adv_str = f"₹{float(row['ADV (₹ Cr)']):.1f} Cr" if pd.notna(row["ADV (₹ Cr)"]) else "—"
        st.markdown(
            f"""
            <div class="terminal-card terminal-card-info">
              <div class="terminal-label">Delivery · Momentum Top-50 Basket</div>
              <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:.35rem;">
                <span class="terminal-value">{rank_str}</span>
                {action_html}
              </div>
              <div class="terminal-sub">
                Target wt: <strong>{wt_str}</strong> · 60d return: <strong>{ret60_str}</strong><br/>
                Deliv MA10: <strong>{row["Deliv MA10"] if pd.notna(row["Deliv MA10"]) else "—"}</strong> ·
                ADV: <strong>{adv_str}</strong>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with st.expander("Where are the full deep-dive tools?", expanded=False):
        st.caption(
            "Use **Live Desk** for interactive 5-minute charts, **Paper Trading** for orders/positions, "
            "**Selection** for walk-forward calibration replays, and the sidebar **Champion Predictions** / "
            "**Delivery Momentum Basket** pages for full audit & rebalance execution."
        )
