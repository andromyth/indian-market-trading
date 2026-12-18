"""Native 5-minute features and the single to-close label.

Import this SAME module from training and from the serving adapter, so a
feature can never be computed two different ways.

Conventions
  * input: one symbol, DatetimeIndex (IST, one row per 5-minute bar, stamped at bar CLOSE:
    first bar 09:20, last bar 15:30), columns Open High Low Close Volume
  * windows are counted in 5-minute BARS (ret_3b = 15 minutes, ret_12b = 60 minutes)
  * no feature crosses a session boundary: a row is valid only if the previous 12 bars are
    in the same session and exactly 5 minutes apart (a missing bar invalidates rows, it is never bridged),
    and the session's first bar is on time
  * default (strict) warm-up: first decision bar is the 13th of the session (10:20). With warmup=k < 12 the first
    decision is bar k+1 and long-window features are NaN until they are computable (the models take NaN natively)
  * last decision bar is 15:25
  * label: fr_close = Close[15:30] / Close[t] - 1, same session only; NaN if the 15:30 bar is missing.
    Causality: features at stamp t use only bars stamped <= t (closed at t); the label uses the bar
    stamped 15:30. This holds ONLY if stamps are bar-close times (unify_bars enforces this).
  * minutes_to_close and the six F&O features are part of FEATURES_5M (42 features)
  * F&O values are point-in-time: the latest daily row strictly BEFORE the session date,
    at most 7 days old. Serving must call the same function.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

WIN = 12
DEFAULT_WARMUP = 12      # strict: first decision is the 13th bar. warmup=3 allows NaN long-window features earlier.
# window class and first bar index at which each windowed feature is computable inside a session
WINDOWED = {
    "ret_1b": (1, 1), "ret_3b": (3, 3), "ret_6b": (6, 6), "ret_12b": (12, 12),
    "rsi6b": (6, 6), "rsi12b": (12, 12), "atr12b_pct": (12, 12),
    "ma6_ratio": (6, 5), "ma12_ratio": (12, 11), "vol_6b": (6, 6), "vol_12b": (12, 12),
    "volume_ratio_12": (12, 11), "volume_z12": (12, 11), "volume_trend": (12, 11), "ret_accel": (6, 6),
    "mkt_ret_1b": (1, 1), "mkt_ret_3b": (3, 3), "mkt_ret_6b": (6, 6), "mkt_ret_12b": (12, 12), "mkt_vol_12b": (12, 12),
    "rel_ret_1b": (1, 1), "rel_ret_3b": (3, 3), "rel_ret_6b": (6, 6), "rel_ret_12b": (12, 12),
}
CLOSE_MIN = 15 * 60 + 30            # 930: 15:30 IST
OPEN_MIN = 9 * 60 + 15              # 555: 09:15 IST
FNO_COLS = ["fno_pcr", "fno_oi_change", "fno_fut_return", "fno_fut_oi", "fno_basis"]
FNO_ALIASES = {
    "fno_pcr": ("fno_pcr", "pcr"),
    "fno_oi_change": ("fno_oi_change", "oi_change"),
    "fno_fut_return": ("fno_fut_return", "fut_return"),
    "fno_fut_oi": ("fno_fut_oi", "fut_oi"),
    "fno_basis": ("fno_basis", "fut_basis", "fno_fut_basis"),
}
FEATURES_5M = [
    "ret_1b", "ret_3b", "ret_6b", "ret_12b", "rsi6b", "rsi12b", "atr12b_pct",
    "ma6_ratio", "ma12_ratio", "vol_6b", "vol_12b",
    "session_return", "day_high_ratio", "day_low_ratio", "vwap_ratio",
    "range_pct", "body_pct", "volume_ratio_12", "volume_z12", "volume_trend", "ret_accel",
    "tod_sin", "tod_cos", "gap_pct", "prev_day_ret", "log_price",
    "mkt_ret_1b", "mkt_ret_3b", "mkt_ret_6b", "mkt_ret_12b", "mkt_vol_12b",
    "rel_ret_1b", "rel_ret_3b", "rel_ret_6b", "rel_ret_12b",
    "minutes_to_close", *FNO_COLS, "fno_available",
]


def _rsi(c: pd.Series, n: int) -> pd.Series:
    d = c.diff()
    up = d.clip(lower=0).rolling(n).mean()
    dn = (-d.clip(upper=0)).rolling(n).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def _session_info(idx: pd.DatetimeIndex, warmup: int = DEFAULT_WARMUP):
    """Returns session keys, bar position in session, row validity, and per-window contiguity flags."""
    sess = np.asarray(idx.floor("D"))
    pos = pd.Series(0, index=idx).groupby(sess).cumcount().to_numpy()
    ts = pd.Series(idx, index=idx)
    contig = {w: (ts.diff(w) == pd.Timedelta(minutes=5 * w)).to_numpy() for w in (1, 3, 6, 12)}
    first_ts = ts.groupby(sess).transform("first")
    on_time = (first_ts.dt.hour * 60 + first_ts.dt.minute <= 9 * 60 + 20).to_numpy()
    wclass = max([w for w in (1, 3, 6, 12) if w <= max(warmup, 1)])
    # warmup=0 lets the session's FIRST bar (09:20 stamp) be a decision row. It has no 5-minute predecessor in the
    # same session, so contiguity is waived for pos==0 only; every windowed feature is still NaN-masked there.
    valid = (pos >= warmup) & (contig[wclass] | (pos == 0)) & on_time
    return sess, pos, valid, contig


def _mask_windows(f: pd.DataFrame, pos: np.ndarray, contig: dict) -> pd.DataFrame:
    """NaN every windowed feature that would reach back across a session start or over a missing bar."""
    for col, (w, min_pos) in WINDOWED.items():
        if col in f.columns:
            f.loc[~((pos >= min_pos) & contig[w]), col] = np.nan
    return f


def index_fno(fno: pd.DataFrame | None) -> dict[str, pd.DataFrame]:
    """Pre-index the daily F&O table by normalized symbol once before per-symbol loops."""
    if fno is None or len(fno) == 0:
        return {}
    lower = {str(c).strip().lower(): c for c in fno.columns}
    dc = next((lower[k] for k in ("date", "trade_date", "timestamp") if k in lower), None)
    sc = next((lower[k] for k in ("symbol", "ticker", "underlying") if k in lower), None)
    if dc is None or sc is None:
        return {}
    out = pd.DataFrame(
        {
            "_sym": fno[sc].astype(str).str.upper().str.replace(".NS", "", regex=False),
            "_date": pd.to_datetime(fno[dc], errors="coerce").dt.normalize().dt.tz_localize(None),
        }
    )
    for name, aliases in FNO_ALIASES.items():
        src = next((lower[a] for a in aliases if a in lower), None)
        out[name] = pd.to_numeric(fno[src], errors="coerce").to_numpy() if src else np.nan
    out = out.dropna(subset=["_date"])
    if out.empty:
        return {}
    out = out.sort_values("_date", kind="mergesort")
    by_sym: dict[str, pd.DataFrame] = {}
    for sym, grp in out.groupby("_sym", sort=False):
        if sym:
            by_sym[sym] = grp.drop(columns="_sym").drop_duplicates("_date", keep="last").reset_index(drop=True)
    return by_sym


def prepare_fno(fno: pd.DataFrame | None, symbol: str) -> pd.DataFrame | None:
    """Filter the daily F&O table to one symbol and rename columns to FNO_COLS."""
    if fno is None or len(fno) == 0:
        return None
    z = fno.copy()
    lower = {str(c).strip().lower(): c for c in z.columns}
    dc = next((lower[k] for k in ("date", "trade_date", "timestamp") if k in lower), None)
    sc = next((lower[k] for k in ("symbol", "ticker", "underlying") if k in lower), None)
    if dc is None or sc is None:
        return None
    z = z[z[sc].astype(str).str.upper().str.replace(".NS", "", regex=False) == symbol.upper()]
    if z.empty:
        return None
    out = pd.DataFrame({"_date": pd.to_datetime(z[dc], errors="coerce").dt.normalize().dt.tz_localize(None)})
    for name, aliases in FNO_ALIASES.items():
        src = next((lower[a] for a in aliases if a in lower), None)
        out[name] = pd.to_numeric(z[src], errors="coerce").to_numpy() if src else np.nan
    out = out.dropna(subset=["_date"]).drop_duplicates("_date", keep="last").sort_values("_date")
    return out if len(out) else None


def _fno_asof(idx: pd.DatetimeIndex, fno_sym: pd.DataFrame | None) -> pd.DataFrame:
    out = pd.DataFrame(np.nan, index=range(len(idx)), columns=FNO_COLS)
    out["fno_available"] = 0.0
    if fno_sym is None:
        return out.set_index(idx)
    # Normalize both join keys to nanosecond resolution: parquet round-trips can
    # store datetimes as micro/millisecond units and pandas rejects mixed-unit
    # merge_asof keys.
    dtype = "datetime64[ns]"
    left = pd.DataFrame(
        {
            "d": pd.to_datetime(idx.floor("D")).tz_localize(None).astype(dtype),
            "i": np.arange(len(idx)),
        }
    ).sort_values("d")
    right = fno_sym.copy()
    right["_date"] = pd.to_datetime(right["_date"]).astype(dtype)
    m = pd.merge_asof(left, right, left_on="d", right_on="_date", direction="backward",
                      allow_exact_matches=False, tolerance=pd.Timedelta(days=7)).sort_values("i")
    vals = m[FNO_COLS].to_numpy()
    out = pd.DataFrame(vals, columns=FNO_COLS, index=idx)
    # Match serving (champion_model_api._latest_features): availability means at
    # least one FNO value is finite, not merely that a dated row exists.
    out["fno_available"] = np.isfinite(vals).any(axis=1).astype(float)
    return out


def market_features_5m(m: pd.DataFrame) -> pd.DataFrame:
    """Features of the benchmark (NIFTY 50) on its own 5-minute bars (close-stamped)."""
    m = m.sort_index()
    c = m["Close"].astype(float)
    sess, pos, valid, contig = _session_info(m.index, warmup=1)
    out = pd.DataFrame(index=m.index)
    for n in (1, 3, 6, 12):
        out[f"mkt_ret_{n}b"] = c.pct_change(n, fill_method=None)
    out["mkt_vol_12b"] = c.pct_change(fill_method=None).rolling(WIN).std()
    return _mask_windows(out, pos, contig)


def make_features_5m(x: pd.DataFrame, mkt: pd.DataFrame | None = None,
                     fno_sym: pd.DataFrame | None = None, warmup: int = DEFAULT_WARMUP) -> pd.DataFrame:
    """Return FEATURES_5M for every valid decision bar (stamp <= 15:25) of one symbol.

    `fno_sym` is the output of prepare_fno for this symbol (or None)."""
    x = x.sort_index()
    idx = x.index
    c, h, l, o = (x[k].astype(float) for k in ("Close", "High", "Low", "Open"))
    v = x["Volume"].astype(float)
    sess, pos, valid, contig = _session_info(idx, warmup)
    g = lambda s: s.groupby(sess)  # noqa: E731

    cols: dict[str, Any] = {}
    for n in (1, 3, 6, 12):
        cols[f"ret_{n}b"] = c.pct_change(n, fill_method=None)
    cols["rsi6b"], cols["rsi12b"] = _rsi(c, 6), _rsi(c, 12)
    pc = c.shift(1)
    tr = np.fmax(np.fmax(h.to_numpy() - l.to_numpy(), np.abs(h.to_numpy() - pc.to_numpy())), np.abs(l.to_numpy() - pc.to_numpy()))
    cols["atr12b_pct"] = pd.Series(tr, index=idx).rolling(WIN).mean().to_numpy() / c.to_numpy()
    for n in (6, 12):
        cols[f"ma{n}_ratio"] = c / c.rolling(n).mean() - 1
    r1 = c.pct_change(fill_method=None)
    cols["vol_6b"], cols["vol_12b"] = r1.rolling(6).std(), r1.rolling(WIN).std()
    cols["session_return"] = c / g(o).transform("first") - 1
    cols["day_high_ratio"] = c / g(h).cummax() - 1
    cols["day_low_ratio"] = c / g(l).cummin() - 1
    pv = (h + l + c) / 3.0 * v
    cols["vwap_ratio"] = c / (g(pv).cumsum() / g(v).cumsum()) - 1
    cols["range_pct"], cols["body_pct"] = (h - l) / c, (c - o) / o
    vm = v.rolling(WIN).mean()
    cols["volume_ratio_12"] = v / vm
    cols["volume_z12"] = (v - vm) / v.rolling(WIN).std()
    cols["volume_trend"] = v.rolling(3).mean() / vm - 1
    cols["ret_accel"] = cols["ret_1b"] - cols["ret_6b"] / 6.0
    clock = idx.hour * 60 + idx.minute
    ang = 2 * np.pi * np.clip(clock - OPEN_MIN, 0, 375) / 375.0
    cols["tod_sin"], cols["tod_cos"] = np.sin(ang), np.cos(ang)
    cols["minutes_to_close"] = np.clip(CLOSE_MIN - clock, 0, None).astype(float)

    # Daily context known at the open: overnight gap and the previous session's return.
    day_open = o.groupby(sess).first()
    day_close = c.groupby(sess).last()
    stale = pd.Series(day_open.index, index=day_open.index).diff().dt.days > 5
    gap = (day_open / day_close.shift(1) - 1).mask(stale)
    prev_ret = day_close.pct_change(fill_method=None).shift(1).mask(stale)
    key = pd.Series(sess, index=idx)
    cols["gap_pct"] = key.map(gap).to_numpy()
    cols["prev_day_ret"] = key.map(prev_ret).to_numpy()
    cols["log_price"] = np.log1p(c.clip(lower=0))

    if mkt is not None and len(mkt):
        mf = mkt.reindex(idx)
    else:
        mf = pd.DataFrame(np.nan, index=idx, columns=["mkt_ret_1b", "mkt_ret_3b", "mkt_ret_6b", "mkt_ret_12b", "mkt_vol_12b"])
    for col in mf.columns:
        cols[col] = mf[col].to_numpy()
    for n in (1, 3, 6, 12):
        cols[f"rel_ret_{n}b"] = cols[f"ret_{n}b"] - cols[f"mkt_ret_{n}b"]

    fn = _fno_asof(idx, fno_sym)
    for col in FNO_COLS + ["fno_available"]:
        cols[col] = fn[col].to_numpy()

    f = _mask_windows(pd.DataFrame({col: cols[col] for col in FEATURES_5M}, index=idx), pos, contig)
    f = f.loc[valid & (clock <= CLOSE_MIN - 5)]
    return f.replace([np.inf, -np.inf], np.nan)


def make_label_close(x: pd.DataFrame) -> pd.Series:
    """fr_close = Close[15:30 bar of the same session] / Close[t] - 1; NaN if that bar is missing."""
    x = x.sort_index()
    idx = x.index
    c = x["Close"].astype(float)
    clock = idx.hour * 60 + idx.minute
    day = np.asarray(idx.floor("D"))
    end = c.where(clock == CLOSE_MIN).groupby(day).transform("max")
    fr = end / c - 1.0
    return fr.where(clock < CLOSE_MIN).rename("fr_close")


EXEC_COLUMNS = [
    "exec_price", "exec_entry_ratio", "exec_prev_session_turnover",
    "exec_symbol_sessions", "exec_zero_volume", "exec_flat_bar",
]


def execution_metadata(x: pd.DataFrame, index: pd.DatetimeIndex | None = None) -> pd.DataFrame:
    """Causal execution/tradability fields for every decision timestamp of one symbol.

    exec_price                 decision price (bar Close; first-bar Open for the 09:15 prior row)
    exec_entry_ratio           decision price / next bar Open (multiply the label return by it to enter next-open)
    exec_prev_session_turnover previous session's rupee turnover (Close * Volume), the causal liquidity rank input
    exec_symbol_sessions       sessions of this symbol observed up to and including the decision session
    exec_zero_volume           decision bar Volume <= 0
    exec_flat_bar              decision bar High <= Low (zero intra-bar range)
    """
    x = x.sort_index()
    idx = x.index
    c = x["Close"].astype(float)
    o = x["Open"].astype(float)
    h = x["High"].astype(float)
    l = x["Low"].astype(float)
    v = x["Volume"].astype(float)
    sess = np.asarray(idx.floor("D"))
    nxt_open = o.groupby(sess).shift(-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = c / nxt_open
    turn = c * v
    sess_df = pd.DataFrame({"s": sess, "ts": idx.to_numpy(), "turn": turn.to_numpy(float)})
    agg = sess_df.groupby("s", sort=True).agg(ts=("ts", "first"), turn=("turn", "sum"))
    prev = agg["turn"].shift(1).reindex(sess).to_numpy(float)
    age = pd.Series(np.arange(1, len(agg) + 1, dtype=float), index=agg.index).reindex(sess).to_numpy(float)
    out = pd.DataFrame(
        {
            "exec_price": c.to_numpy(float),
            "exec_entry_ratio": ratio.to_numpy(float),
            "exec_prev_session_turnover": prev,
            "exec_symbol_sessions": age,
            "exec_zero_volume": (v.to_numpy(float) <= 0).astype(float),
            "exec_flat_bar": (h.to_numpy(float) <= l.to_numpy(float)).astype(float),
        },
        index=idx,
    )
    first = pd.DataFrame(
        {"s": sess, "ts": idx.to_numpy(), "o": o.to_numpy(float), "h": h.to_numpy(float),
         "l": l.to_numpy(float), "c": c.to_numpy(float), "v": v.to_numpy(float)}
    ).groupby("s", sort=True).first()
    if len(first):
        open_idx = pd.DatetimeIndex(first["ts"]) - pd.Timedelta(minutes=5)
        op = pd.DataFrame(
            {
                "exec_price": first["o"].to_numpy(float),
                "exec_entry_ratio": np.ones(len(first)),
                "exec_prev_session_turnover": agg["turn"].shift(1).to_numpy(float),
                "exec_symbol_sessions": np.arange(1, len(first) + 1, dtype=float),
                "exec_zero_volume": (first["v"].to_numpy(float) <= 0).astype(float),
                "exec_flat_bar": (first["h"].to_numpy(float) <= first["l"].to_numpy(float)).astype(float),
            },
            index=open_idx,
        )
        out = pd.concat([out, op]).sort_index()
    if index is not None:
        out = out.reindex(index)
    return out[EXEC_COLUMNS]


def build_training_table_5m(bars: pd.DataFrame, market: pd.DataFrame | None, fno: pd.DataFrame | None = None,
                            stride: int = 3, warmup: int = DEFAULT_WARMUP) -> pd.DataFrame:
    """Wide table: symbol, decision_ts, FEATURES_5M (float32), execution metadata, fr_close.

    `stride` keeps every k-th decision bar. All rows of a session share the same label endpoint,
    so rows are heavily overlapping: the independent unit is the SESSION, not the row.
    """
    mkt = market_features_5m(market) if market is not None and len(market) else None
    fno_by_sym = index_fno(fno)
    parts = []
    for sym, g in bars.groupby("symbol", sort=True):
        x = g.set_index("Timestamp")[["Open", "High", "Low", "Close", "Volume"]].sort_index()
        feats = make_features_5m(x, mkt, fno_by_sym.get(str(sym).upper()), warmup)
        if feats.empty:
            continue
        lab = make_label_close(x).reindex(feats.index)
        ex = execution_metadata(x, feats.index)
        t = pd.concat([feats.astype("float32"), ex.astype("float32"), lab.astype("float32")], axis=1)
        pos = pd.Series(0, index=x.index).groupby(np.asarray(x.index.floor("D"))).cumcount().reindex(t.index)
        t = t.loc[(pos.to_numpy() % max(1, stride)) == 0]
        t.insert(0, "symbol", sym)
        t.insert(1, "decision_ts", t.index)
        parts.append(t.reset_index(drop=True))
    if not parts:
        raise RuntimeError("No rows produced: check bar frequency (must be 5 minutes) and session completeness")
    return pd.concat(parts, ignore_index=True)
