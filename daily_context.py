"""Daily context table for the to-close model: global cues, scored news, delivery share, extra F&O columns.

One parquet, one row per ``date`` (global columns) or per ``date`` and ``symbol`` (stock columns), numeric columns only.
``date`` is the FIRST SESSION ON WHICH THE ROW MAY BE USED (see features_5m_v2.prepare_ctx). The same table feeds
training (``pretrain_pipeline.py --context-parquet``) and serving (``latest_completed_context``), so a factor can never be
available in one and missing in the other.

Global cues are built with the existing point-in-time code in selfdriving/sd_global_cues.py: each series carries an
``available_at`` time (exchange close plus publication lag), and the row for session D is evaluated at D 09:15 IST, so
the US close of D-1 is in and anything published after 09:15 is out.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

IST = "Asia/Kolkata"
CONTEXT_REMOTE = "production_data/nse_official/context/daily_context.parquet"
MAX_AGE_DAYS = 7


def global_context_from_long(long: pd.DataFrame, sessions: list[pd.Timestamp], max_age_days: float = 5.0) -> pd.DataFrame:
    """Global cue columns (g_*) evaluated at 09:15 IST of each session. ``long`` = sd_global_cues.fetch_global_daily output."""
    from selfdriving.sd_global_cues import attach_global_features
    days = pd.DatetimeIndex(pd.to_datetime(list(sessions))).tz_localize(None).normalize()
    decision = (days + pd.Timedelta(hours=9, minutes=15)).tz_localize(IST).tz_convert("UTC")
    panel = pd.DataFrame({"date": days, "decision_timestamp": decision})
    out = attach_global_features(panel, long, max_age_days=max_age_days)
    keep = [c for c in out.columns if c.startswith("g_") and not c.endswith("_age_h")]
    res = out[["date", *keep]].copy()
    for c in keep:
        res[c] = pd.to_numeric(res[c], errors="coerce")
    return res.reset_index(drop=True)


def _session_cutoffs(sessions: list[pd.Timestamp], now_ist: Any = None) -> tuple[pd.DatetimeIndex, pd.DatetimeIndex]:
    """Return (session_dates_naive, utc_cutoff_timestamps) for each session.

    Completed sessions use 09:15 IST of that session (zero intra-session leakage). If ``now_ist`` falls
    during today's active cash session (09:15..15:30 IST), today's cutoff is ``now_ist`` so hourly live
    news refreshes reach live serving while historical sessions remain strictly pre-open."""
    days = pd.DatetimeIndex(pd.to_datetime(list(sessions))).tz_localize(None).normalize()
    days = days.drop_duplicates().sort_values()
    cutoffs = (days + pd.Timedelta(hours=9, minutes=15)).tz_localize(IST).tz_convert("UTC")
    if now_ist is not None and len(days):
        now_ts = pd.Timestamp(now_ist)
        now_ts = now_ts.tz_localize(IST) if now_ts.tzinfo is None else now_ts.tz_convert(IST)
        today_naive = now_ts.tz_localize(None).normalize()
        if pd.Timestamp("09:15").time() <= now_ts.time() < pd.Timestamp("15:30").time():
            mask = days == today_naive
            if mask.any():
                arr = cutoffs.to_numpy().copy()
                arr[mask] = now_ts.tz_convert("UTC").to_datetime64()
                cutoffs = pd.DatetimeIndex(arr, tz="UTC")
    return days, cutoffs


def _bin_pit_events(
    df: pd.DataFrame,
    ts_col: str,
    days: pd.DatetimeIndex,
    cutoffs: pd.DatetimeIndex,
) -> tuple[pd.DataFrame, int]:
    """Assign each PIT event to the first session whose cutoff >= timestamp."""
    if df is None or len(df) == 0 or len(days) == 0:
        return pd.DataFrame(), len(days)
    z = df.copy()
    z["_ts"] = pd.to_datetime(z[ts_col], errors="coerce", utc=True)
    z = z.dropna(subset=["_ts"])
    if z.empty:
        return pd.DataFrame(), len(days)
    t_min = z["_ts"].min()
    start_bin = int(cutoffs.searchsorted(t_min, side="left"))
    if start_bin >= len(days):
        return pd.DataFrame(), len(days)
    z = z.loc[z["_ts"] <= cutoffs[-1]].copy()
    if z.empty:
        return pd.DataFrame(), len(days)
    z["_bin"] = cutoffs.searchsorted(pd.DatetimeIndex(z["_ts"]), side="left")
    z = z.loc[(z["_bin"] >= start_bin) & (z["_bin"] < len(days))].copy()
    return z, start_bin


def _ewm_panel(
    binned: pd.DataFrame,
    days: pd.DatetimeIndex,
    start_bin: int,
    symbols: list[str],
    agg_spec: dict[str, tuple[str, str]],
    ewm_cols: tuple[str, ...],
    halflife: float = 3.0,
) -> pd.DataFrame:
    """Aggregate binned PIT items onto a full (date, symbol) grid with EWM decay."""
    if binned.empty or start_bin >= len(days) or not symbols:
        return pd.DataFrame()
    g = binned.groupby(["_bin", "_sym"], as_index=False).agg(**agg_spec)
    bins = np.arange(start_bin, len(days))
    grid = pd.MultiIndex.from_product([symbols, bins], names=["_sym", "_bin"])
    full = g.set_index(["_sym", "_bin"]).reindex(grid).fillna(0.0).sort_index()
    for src_col in ewm_cols:
        full[f"{src_col}_ewm"] = (
            full[src_col].groupby(level=0, sort=False).transform(lambda s: s.ewm(halflife=halflife, adjust=False).mean())
        )
    full = full.reset_index()
    full["date"] = days[full["_bin"].to_numpy()]
    full = full.rename(columns={"_sym": "symbol"}).drop(columns="_bin")
    return full


def news_context_from_pit(
    news_pit: pd.DataFrame | None,
    sessions: list[pd.Timestamp],
    symbols: list[str],
    *,
    now_ist: Any = None,
    halflife_sessions: float = 3.0,
) -> pd.DataFrame:
    """Daily + live-today stock and market-wide news features from ``website_news_pit_2026.parquet``."""
    if news_pit is None or len(news_pit) == 0:
        return pd.DataFrame()
    z = news_pit.copy()
    ts_col = "decision_timestamp" if "decision_timestamp" in z.columns else ("published_at_utc" if "published_at_utc" in z.columns else None)
    if ts_col is None or "symbol" not in z.columns:
        return pd.DataFrame()
    z["_sym"] = z["symbol"].astype(str).str.strip().str.upper().str.replace(".NS", "", regex=False)
    sent = pd.to_numeric(z["news_direction_score"], errors="coerce") if "news_direction_score" in z.columns else pd.Series(np.nan, index=z.index)
    if "news_sentiment" in z.columns:
        sent = sent.fillna(pd.to_numeric(z["news_sentiment"], errors="coerce"))
    z["_sent"] = sent.fillna(0.0)
    z["_imp"] = pd.to_numeric(z.get("event_impact_score", np.nan), errors="coerce").fillna(0.0)
    z["_str"] = pd.to_numeric(z.get("news_signal_strength", np.nan), errors="coerce").fillna(0.0)
    z["_cnt"] = pd.to_numeric(z.get("news_article_count", np.nan), errors="coerce").fillna(1.0)
    z["_ssum"] = z["_sent"] * z["_cnt"]

    days, cutoffs = _session_cutoffs(sessions, now_ist=now_ist)
    binned, start_bin = _bin_pit_events(z, ts_col, days, cutoffs)
    if binned.empty:
        return pd.DataFrame()

    frames = []
    stock_binned = binned.loc[binned["_sym"] != "MARKET"]
    sym_list = sorted(set(str(s).strip().upper() for s in symbols if s) | set(stock_binned["_sym"].unique()) - {"", "MARKET", "*"})
    if not stock_binned.empty and sym_list:
        st = _ewm_panel(
            stock_binned,
            days,
            start_bin,
            sym_list,
            agg_spec={
                "news_cnt_1d": ("_cnt", "sum"),
                "_ssum": ("_ssum", "sum"),
                "_imp_sum": ("_imp", "sum"),
                "news_strength_1d": ("_str", "max"),
            },
            ewm_cols=("news_cnt_1d", "_ssum", "_imp_sum"),
            halflife=halflife_sessions,
        )
        st["news_sent_1d"] = np.where(st["news_cnt_1d"] > 0, st["_ssum"] / st["news_cnt_1d"].replace(0.0, np.nan), 0.0)
        st["news_sent_ewm"] = np.where(st["news_cnt_1d_ewm"] > 0, st["_ssum_ewm"] / st["news_cnt_1d_ewm"].replace(0.0, np.nan), 0.0)
        st["news_cnt_ewm"] = st["news_cnt_1d_ewm"]
        st["news_impact_ewm"] = st["_imp_sum_ewm"]
        recent = st.groupby("symbol", sort=False)["news_cnt_1d"].transform(lambda s: s.rolling(5, min_periods=1).sum())
        st["news_available"] = (recent > 0).astype(float)
        keep = ["date", "symbol", "news_cnt_1d", "news_sent_1d", "news_sent_ewm", "news_cnt_ewm",
                "news_impact_ewm", "news_strength_1d", "news_available"]
        frames.append(st[keep])

    mkt_binned = binned.loc[binned["_sym"] == "MARKET"]
    if not mkt_binned.empty:
        mk = _ewm_panel(
            mkt_binned,
            days,
            start_bin,
            ["MARKET"],
            agg_spec={"_mkt_cnt": ("_cnt", "sum"), "_mkt_ssum": ("_ssum", "sum")},
            ewm_cols=("_mkt_cnt", "_mkt_ssum"),
            halflife=halflife_sessions,
        )
        mk["symbol"] = "*"
        mk["mkt_news_sent_1d"] = np.where(mk["_mkt_cnt"] > 0, mk["_mkt_ssum"] / mk["_mkt_cnt"].replace(0.0, np.nan), 0.0)
        mk["mkt_news_sent_ewm"] = np.where(mk["_mkt_cnt_ewm"] > 0, mk["_mkt_ssum_ewm"] / mk["_mkt_cnt_ewm"].replace(0.0, np.nan), 0.0)
        mk["mkt_news_cnt_ewm"] = mk["_mkt_cnt_ewm"]
        frames.append(mk[["date", "symbol", "mkt_news_sent_1d", "mkt_news_sent_ewm", "mkt_news_cnt_ewm"]])

    return merge_context(*frames) if frames else pd.DataFrame()


def nse_announcements_context_from_pit(
    nse_news: pd.DataFrame | None,
    nse_events: pd.DataFrame | None,
    sessions: list[pd.Timestamp],
    symbols: list[str],
    *,
    now_ist: Any = None,
    halflife_sessions: float = 3.0,
) -> pd.DataFrame:
    """Daily + live-today NSE corporate announcements/actions features from PIT replay tables."""
    days, cutoffs = _session_cutoffs(sessions, now_ist=now_ist)
    frames = []

    if nse_news is not None and len(nse_news) and {"symbol", "decision_timestamp"}.issubset(nse_news.columns):
        z = nse_news.copy()
        z["_sym"] = z["symbol"].astype(str).str.strip().str.upper().str.replace(".NS", "", regex=False)
        z["_ann"] = pd.to_numeric(z.get("news_available", 1.0), errors="coerce").fillna(1.0)
        binned, start_bin = _bin_pit_events(z, "decision_timestamp", days, cutoffs)
        sym_list = sorted(set(str(s).strip().upper() for s in symbols if s) | set(binned["_sym"].unique()) - {"", "*"})
        if not binned.empty and sym_list:
            ann = _ewm_panel(
                binned,
                days,
                start_bin,
                sym_list,
                agg_spec={"nse_ann_cnt_1d": ("_ann", "sum")},
                ewm_cols=("nse_ann_cnt_1d",),
                halflife=halflife_sessions,
            ).rename(columns={"nse_ann_cnt_1d_ewm": "nse_ann_ewm"})
            frames.append(ann[["date", "symbol", "nse_ann_cnt_1d", "nse_ann_ewm"]])

    if nse_events is not None and len(nse_events) and {"symbol", "decision_timestamp"}.issubset(nse_events.columns):
        z = nse_events.copy()
        z["_sym"] = z["symbol"].astype(str).str.strip().str.upper().str.replace(".NS", "", regex=False)
        z["_ev"] = pd.to_numeric(z.get("event_available", 1.0), errors="coerce").fillna(1.0)
        z["_hi"] = pd.to_numeric(z.get("event_high_impact", 0.0), errors="coerce").fillna(0.0)
        binned, start_bin = _bin_pit_events(z, "decision_timestamp", days, cutoffs)
        sym_list = sorted(set(str(s).strip().upper() for s in symbols if s) | set(binned["_sym"].unique()) - {"", "*"})
        if not binned.empty and sym_list:
            ev = _ewm_panel(
                binned,
                days,
                start_bin,
                sym_list,
                agg_spec={"nse_event_1d": ("_ev", "max"), "nse_high_impact_1d": ("_hi", "max")},
                ewm_cols=("nse_event_1d",),
                halflife=halflife_sessions,
            ).rename(columns={"nse_event_1d_ewm": "nse_event_ewm"})
            frames.append(ev[["date", "symbol", "nse_event_1d", "nse_high_impact_1d", "nse_event_ewm"]])

    return merge_context(*frames) if frames else pd.DataFrame()


def merge_context(*frames: pd.DataFrame) -> pd.DataFrame:
    """Outer-join context frames on (date[, symbol]). Frames must already use the valid-from date convention."""
    out = None
    for f in frames:
        if f is None or len(f) == 0:
            continue
        z = f.copy()
        z["date"] = pd.to_datetime(z["date"]).dt.tz_localize(None).dt.normalize()
        if "symbol" not in z.columns:
            z["symbol"] = "*"
        z["symbol"] = z["symbol"].astype(str).str.upper().str.replace(".NS", "", regex=False)
        out = z if out is None else out.merge(z, on=["date", "symbol"], how="outer")
    if out is None:
        return pd.DataFrame(columns=["date", "symbol"])
    return out.sort_values(["symbol", "date"]).reset_index(drop=True)


def latest_completed_context(frame: pd.DataFrame | None, decision_date: Any,
                             max_age_days: int = MAX_AGE_DAYS) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """(global values, {symbol: stock values}) usable for a decision on ``decision_date``.

    Rows dated after the decision date are never visible; a row older than ``max_age_days`` is omitted instead of carried."""
    if frame is None or len(frame) == 0:
        return {}, {}
    x = frame.copy()
    x.columns = [str(c).strip() for c in x.columns]
    if "date" not in x.columns:
        return {}, {}
    x["date"] = pd.to_datetime(x["date"], errors="coerce").dt.tz_localize(None).dt.normalize()
    d = pd.Timestamp(decision_date).tz_localize(None).normalize() if pd.Timestamp(decision_date).tzinfo else pd.Timestamp(decision_date).normalize()
    x = x[(x["date"] <= d) & (x["date"] >= d - pd.Timedelta(days=max_age_days))]
    if x.empty:
        return {}, {}
    sym = x["symbol"].astype(str).str.upper().str.replace(".NS", "", regex=False) if "symbol" in x.columns else pd.Series("*", index=x.index)
    cols = [c for c in x.columns if c not in ("date", "symbol")]

    def last_row(g: pd.DataFrame) -> dict[str, Any]:
        g = g.sort_values("date")
        out = {}
        for c in cols:                       # latest non-null value per column, each still inside the age window
            v = pd.to_numeric(g[c], errors="coerce").dropna()
            if len(v):
                out[f"ctx_{c}" if not c.startswith("ctx_") else c] = float(v.iloc[-1])
        return out

    is_global = sym.isin(["*", "", "ALL", "NAN", "NONE"])
    glob = last_row(x[is_global]) if is_global.any() else {}
    per = {s: last_row(g) for s, g in x[~is_global].groupby(sym[~is_global])}
    return glob, per
