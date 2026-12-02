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
            out[f"ctx_{c}" if not c.startswith("ctx_") else c] = float(v.iloc[-1]) if len(v) else np.nan
        return out

    is_global = sym.isin(["*", "", "ALL", "NAN", "NONE"])
    glob = last_row(x[is_global]) if is_global.any() else {}
    per = {s: last_row(g) for s, g in x[~is_global].groupby(sym[~is_global])}
    return glob, per
