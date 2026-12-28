"""Feature set v2 for the single to-close target (does NOT change the v1 contract).

v1 (features_5m.FEATURES_5M, 42 columns) is untouched so the live champion keeps loading. v2 adds
factors that v1 never looked at, all strictly causal and computed by the SAME code in training and serving.

Added price-structure factors (from the stock's own bars, no new data feed):
  ret_first6b       first-30-minute return (open -> 6th bar close). Known intraday-momentum predictor of the
                    rest of the session; v1 only had the rolling 60-minute window, which forgets it by 10:30.
  or_pos            position inside the opening range (first 3 bars), unbounded above/below on breakouts
  prev_close_ratio  price / previous session close - 1 (gap and day move combined)
  prev_hi_ratio     price / previous session high - 1     prev_lo_ratio  price / previous session low - 1
  prev_range_pct    previous session (high - low) / close
  range_so_far_pct  today's (high - low) / open           range_vs_prev  that divided by prev_range_pct
  cum_vol_ratio     cumulative volume today / mean cumulative volume at the same bar of the last 3 sessions
  dow_sin, dow_cos  weekday (lets the model learn expiry-day behaviour instead of hard-coding a calendar)
  exp_move_to_close one-sigma move expected between now and 15:30 (realised vol blended with the prior-day range).
                    It is also the scale of the z-score target and the multiplier that turns z back into a return.
  mkt_pc_ret        NIFTY move since its previous close     rel_pc_ret  the stock's move minus that

Added daily context (any numeric daily table, joined point-in-time): columns are exposed as ``ctx_<name>``.
This is how global cues (US/Asia closes, VIX, Brent, USDINR), scored news, delivery share and the F&O columns that
v1 dropped (ATM IV, IV change) enter. See ``prepare_ctx`` for the availability rule.

Open slot: a row stamped 09:15 that uses only information known before the first bar closes (daily factors, gap,
F&O, context). Its label is Close[15:30] / first-bar Open - 1. It exists so the 09:15 to 09:30 slots are not blank.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import features_5m as F1
from features_5m import (CLOSE_MIN, FEATURES_5M, FNO_COLS, OPEN_MIN, _fno_asof, _mask_windows, _session_info,
                         make_features_5m, market_features_5m, prepare_fno)

EXTRA_V2 = [
    "ret_first6b", "or_pos", "prev_close_ratio", "prev_hi_ratio", "prev_lo_ratio", "prev_range_pct",
    "range_so_far_pct", "range_vs_prev", "cum_vol_ratio", "dow_sin", "dow_cos",
    "exp_move_to_close", "mkt_pc_ret", "rel_pc_ret",
]
FEATURES_5M_V2 = [*FEATURES_5M, *EXTRA_V2]
BARS_PER_SESSION = 75
RANGE_TO_SIGMA = 1.6          # E[high-low] of a driftless Brownian path is about 1.6 sigma
SIGMA_FLOOR = 5e-5            # per-5-minute-bar sigma floor (a 0.05 tick on a Rs 1000 stock is 5 bps)
OPEN_STAMP_MIN = OPEN_MIN     # 09:15
IST_TZ = "Asia/Kolkata"

# v1 columns that are knowable before the first bar closes
_OPEN_KEEP_V1 = {"gap_pct", "prev_day_ret", "fno_pcr", "fno_oi_change", "fno_fut_return", "fno_fut_oi", "fno_basis",
                 "fno_available"}


# ----------------------------------------------------------------------------------------------------------
# daily context (global cues, news, delivery, extra F&O columns)
# ----------------------------------------------------------------------------------------------------------
def _finalize_ctx_columns(out: pd.DataFrame, columns: list[str] | None) -> pd.DataFrame | None:
    if columns is not None:
        for name in columns:
            if name not in out.columns:
                out[name] = np.nan
        out = out[["_date", *columns]]
    return out if len(out) else None


class _CtxIndex:
    """Pre-indexed daily context lookup so 500-symbol loops avoid copying the full context table."""

    def __init__(
        self,
        per_frame: list[tuple[pd.DataFrame | None, dict[str, pd.DataFrame]]],
        columns: list[str] | None = None,
    ) -> None:
        self._per_frame = per_frame
        self._columns = columns

    def for_symbol(self, symbol: str) -> pd.DataFrame | None:
        if not self._per_frame:
            return None
        sym_u = str(symbol).upper()
        parts: list[pd.DataFrame] = []
        for global_df, by_sym in self._per_frame:
            stock_df = by_sym.get(sym_u)
            if global_df is not None and stock_df is not None:
                combined = pd.concat(
                    [global_df.assign(_spec=0), stock_df.assign(_spec=1)],
                    ignore_index=True,
                )
                combined = (
                    combined.sort_values(["_date", "_spec"], kind="mergesort")
                    .drop(columns="_spec")
                    .groupby("_date", sort=True)
                    .last()
                    .reset_index()
                )
                parts.append(combined)
            elif stock_df is not None:
                parts.append(stock_df)
            elif global_df is not None:
                parts.append(global_df)
        if not parts:
            return None
        out = parts[0].copy() if len(parts) == 1 else parts[0]
        for p in parts[1:]:
            dup = [c for c in p.columns if c in out.columns and c != "_date"]
            out = out.merge(p.drop(columns=dup), on="_date", how="outer")
        out = out.sort_values("_date")
        return _finalize_ctx_columns(out, self._columns)


def index_ctx_frames(frames, columns: list[str] | None = None) -> _CtxIndex:
    """Parse and partition context DataFrames once by (global, symbol) before per-symbol feature building."""
    if frames is None:
        return _CtxIndex([], columns)
    if isinstance(frames, pd.DataFrame):
        frames = [frames]
    per_frame: list[tuple[pd.DataFrame | None, dict[str, pd.DataFrame]]] = []
    for f in frames:
        if f is None or len(f) == 0:
            continue
        lower = {str(c).strip().lower(): c for c in f.columns}
        dc = next((lower[k] for k in ("date", "valid_from", "trade_date") if k in lower), None)
        if dc is None:
            continue
        sc = lower.get("symbol")
        skip = {dc, sc} - {None}
        src_cols = [c for c in f.columns if c not in skip]
        parsed = pd.DataFrame(
            {"_date": pd.to_datetime(f[dc], errors="coerce").dt.tz_localize(None).dt.normalize()}
        )
        for c in src_cols:
            name = c if str(c).startswith("ctx_") else f"ctx_{c}"
            parsed[name] = pd.to_numeric(f[c], errors="coerce").to_numpy()
        if sc is not None:
            parsed["_sym"] = f[sc].astype(str).str.upper().str.replace(".NS", "", regex=False).str.strip()
        parsed = parsed.dropna(subset=["_date"])
        if parsed.empty:
            continue
        if sc is None:
            glob = parsed.sort_values("_date", kind="mergesort").groupby("_date", sort=True).last().reset_index()
            per_frame.append((glob if len(glob) else None, {}))
            continue
        is_glob = parsed["_sym"].isin(["", "*", "NAN", "NONE", "ALL"])
        glob_raw = parsed.loc[is_glob].drop(columns="_sym")
        glob = (
            glob_raw.sort_values("_date", kind="mergesort").groupby("_date", sort=True).last().reset_index()
            if len(glob_raw)
            else None
        )
        by_sym: dict[str, pd.DataFrame] = {}
        stock_raw = parsed.loc[~is_glob]
        if len(stock_raw):
            stock_raw = stock_raw.sort_values("_date", kind="mergesort")
            for sym, grp in stock_raw.groupby("_sym", sort=False):
                collapsed = grp.drop(columns="_sym").groupby("_date", sort=True).last().reset_index()
                if len(collapsed):
                    by_sym[sym] = collapsed
        per_frame.append((glob if (glob is not None and len(glob)) else None, by_sym))
    return _CtxIndex(per_frame, columns)


def prepare_ctx(ctx: pd.DataFrame | None, symbol: str, columns: list[str] | None = None) -> pd.DataFrame | None:
    """Filter a daily context table to one symbol and prefix its numeric columns with ``ctx_``.

    Input: ``date`` plus optional ``symbol`` (blank, ``*`` or missing = applies to every symbol) plus numeric columns.
    Availability rule: the ``date`` column is the FIRST SESSION ON WHICH THE ROW MAY BE USED. The builder of the table is
    responsible for it (US close of D-1 is usable on D, so its date is D; an NSE EOD value of D is usable on D+1, so its
    date is D+1; ``shift_trade_date_to_valid_from`` does that shift for tables keyed by trade date).
    ``columns``: wanted names, with or without the ``ctx_`` prefix; missing ones come back as NaN."""
    if ctx is None or len(ctx) == 0:
        return None
    z = ctx.copy()
    lower = {str(c).strip().lower(): c for c in z.columns}
    dc = next((lower[k] for k in ("date", "valid_from", "trade_date") if k in lower), None)
    if dc is None:
        return None
    sc = lower.get("symbol")
    spec = pd.Series(0, index=z.index)
    if sc is not None:
        sym = z[sc].astype(str).str.upper().str.replace(".NS", "", regex=False).str.strip()
        keep = sym.isin([symbol.upper(), "", "*", "NAN", "NONE", "ALL"])
        spec = sym.eq(symbol.upper()).astype(int)[keep]
        z = z[keep]
    if z.empty:
        return None
    skip = {dc, sc} - {None}
    src_cols = [c for c in z.columns if c not in skip]
    out = pd.DataFrame({"_date": pd.to_datetime(z[dc], errors="coerce").dt.tz_localize(None).dt.normalize(), "_spec": spec.to_numpy()})
    for c in src_cols:
        name = c if str(c).startswith("ctx_") else f"ctx_{c}"
        out[name] = pd.to_numeric(z[c], errors="coerce").to_numpy()
    # one row per date: global and stock-specific rows are combined column by column (latest non-null wins; the stock's own
    # value is ordered last so it beats a global value for the same column)
    out = out.dropna(subset=["_date"]).sort_values(["_date", "_spec"], kind="mergesort").drop(columns="_spec")
    out = out.groupby("_date", sort=True).last().reset_index()
    if columns is not None:
        for name in columns:
            if name not in out.columns:
                out[name] = np.nan
        out = out[["_date", *columns]]
    return out if len(out) else None


def prepare_ctx_multi(frames, symbol: str, columns: list[str] | None = None) -> pd.DataFrame | None:
    """Same as prepare_ctx for one frame or a list of frames (outer-joined on date)."""
    if frames is None:
        return None
    if isinstance(frames, pd.DataFrame):
        frames = [frames]
    parts = [prepare_ctx(f, symbol, None) for f in frames]
    parts = [p for p in parts if p is not None]
    if not parts:
        return None
    out = parts[0]
    for p in parts[1:]:
        dup = [c for c in p.columns if c in out.columns and c != "_date"]
        out = out.merge(p.drop(columns=dup), on="_date", how="outer")
    out = out.sort_values("_date")
    if columns is not None:
        for name in columns:
            if name not in out.columns:
                out[name] = np.nan
        out = out[["_date", *columns]]
    return out


def shift_trade_date_to_valid_from(ctx: pd.DataFrame) -> pd.DataFrame:
    """For tables keyed by NSE trade date (EOD data): usable from the NEXT weekday's open. A holiday is harmless because
    the as-of join takes the latest row on or before the session date."""
    z = ctx.copy()
    lower = {str(c).strip().lower(): c for c in z.columns}
    dc = next((lower[k] for k in ("date", "valid_from", "trade_date") if k in lower), None)
    if dc is None:
        raise ValueError("context table needs a date column")
    z[dc] = pd.to_datetime(z[dc], errors="coerce").dt.tz_localize(None).dt.normalize() + pd.offsets.BDay(1)
    return z


def discover_ctx_columns(frames, min_share: float = 0.2, include: list[str] | None = None) -> list[str]:
    """Prefixed numeric context columns with at least ``min_share`` non-null rows in their active scope.

    Global columns (on ``symbol == '*'`` rows) and stock columns (on per-symbol rows) are evaluated against their own
    row subsets so global cues are not diluted by 500x per-symbol rows. When ``include`` explicitly lists columns,
    ``min_share`` is checked over that column's active window (from its first non-null row onward) so recently-started
    live news archives are preserved alongside multi-year cues.
    """
    if frames is None:
        return []
    if isinstance(frames, pd.DataFrame):
        frames = [frames]
    want = {i if i.startswith("ctx_") else f"ctx_{i}" for i in (x.strip() for x in include) if i} if include else None
    names: list[str] = []
    for f in frames:
        if f is None or len(f) == 0:
            continue
        lower = {str(c).strip().lower(): c for c in f.columns}
        skip = {lower.get(k) for k in ("date", "valid_from", "trade_date", "symbol")} - {None}
        sc = lower.get("symbol")
        if sc is not None:
            sym = f[sc].astype(str).str.upper().str.strip()
            is_glob = sym.isin(["*", "", "ALL", "NAN", "NONE"])
        else:
            is_glob = pd.Series(True, index=f.index)
        for c in f.columns:
            if c in skip:
                continue
            n = c if str(c).startswith("ctx_") else f"ctx_{c}"
            if want is not None and n not in want:
                continue
            v = pd.to_numeric(f[c], errors="coerce")
            shares = [float(v.notna().mean())]
            if is_glob.any():
                shares.append(float(v[is_glob].notna().mean()))
            if (~is_glob).any():
                shares.append(float(v[~is_glob].notna().mean()))
            if want is not None and v.notna().any():
                sub = v.loc[v.first_valid_index():]
                shares.append(float(sub.notna().mean()))
                if is_glob.any() and v[is_glob].notna().any():
                    sg = v[is_glob]
                    shares.append(float(sg.loc[sg.first_valid_index():].notna().mean()))
                if (~is_glob).any() and v[~is_glob].notna().any():
                    ss = v[~is_glob]
                    shares.append(float(ss.loc[ss.first_valid_index():].notna().mean()))
            if max(shares) >= min_share and n not in names:
                names.append(n)
    return names


def ctx_asof(idx: pd.DatetimeIndex, ctx_sym: pd.DataFrame | None, columns: list[str], exact: bool = True,
             max_age_days: int = 7) -> pd.DataFrame:
    """Point-in-time join of daily context onto decision timestamps. ``exact=True`` allows same-date rows."""
    out = pd.DataFrame(np.nan, index=idx, columns=columns)
    if ctx_sym is None or not columns:
        return out
    dtype = "datetime64[ns]"
    left = pd.DataFrame({"d": pd.to_datetime(idx.floor("D")).tz_localize(None).astype(dtype),
                         "i": np.arange(len(idx))}).sort_values("d")
    right = ctx_sym.copy()
    right["_date"] = pd.to_datetime(right["_date"]).astype(dtype)
    keep = [c for c in columns if c in right.columns]
    if not keep:
        return out
    m = pd.merge_asof(left, right[["_date", *keep]], left_on="d", right_on="_date", direction="backward",
                      allow_exact_matches=exact, tolerance=pd.Timedelta(days=max_age_days)).sort_values("i")
    for c in keep:
        out[c] = m[c].to_numpy()
    return out


# ----------------------------------------------------------------------------------------------------------
# market (NIFTY) extras
# ----------------------------------------------------------------------------------------------------------
def market_features_5m_v2(m: pd.DataFrame) -> pd.DataFrame:
    """v1 market features plus the move since NIFTY's previous session close (close-only frames are fine)."""
    out = market_features_5m(m)
    m = m.sort_index()
    c = m["Close"].astype(float)
    sess = np.asarray(m.index.floor("D"))
    prev_close = c.groupby(sess).last().shift(1)
    stale = pd.Series(prev_close.index, index=prev_close.index).diff().dt.days > 5
    prev_close = prev_close.mask(stale)
    key = pd.Series(sess, index=m.index)
    out["mkt_pc_ret"] = (c / key.map(prev_close).to_numpy() - 1.0).to_numpy()
    return out


# ----------------------------------------------------------------------------------------------------------
# session aggregates and the shared "daily block"
# ----------------------------------------------------------------------------------------------------------
def _prev_session_table(x: pd.DataFrame) -> pd.DataFrame:
    """One row per session: open, high, low, close of that FULL session, shifted so row s describes session s-1."""
    sess = np.asarray(x.index.floor("D"))
    g = lambda s: s.groupby(sess)  # noqa: E731
    t = pd.DataFrame({"o": g(x["Open"]).first(), "h": g(x["High"]).max(), "l": g(x["Low"]).min(),
                      "c": g(x["Close"]).last()})
    stale = pd.Series(t.index, index=t.index).diff().dt.days > 5
    prev = t.shift(1).mask(stale, np.nan)
    prev.columns = ["p_open", "p_high", "p_low", "p_close"]
    return prev


def _sigma_bar(vol12: np.ndarray, prev_range_pct: np.ndarray) -> np.ndarray:
    """Per-5-minute sigma: root-mean-square of whichever of (realised 12-bar vol, prior-day-range vol) exist."""
    vol12 = np.asarray(vol12, float)
    prior = np.asarray(prev_range_pct, float) / RANGE_TO_SIGMA / np.sqrt(BARS_PER_SESSION)
    fa, fb = np.isfinite(vol12), np.isfinite(prior)
    n = fa.astype(float) + fb.astype(float)
    tot = np.where(fa, vol12 ** 2, 0.0) + np.where(fb, prior ** 2, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        msq = np.where(n > 0, tot / np.where(n > 0, n, 1.0), np.nan)
    return np.maximum(np.sqrt(msq), SIGMA_FLOOR)


def exp_move(sigma_bar: np.ndarray, minutes_to_close: np.ndarray) -> np.ndarray:
    return sigma_bar * np.sqrt(np.maximum(np.asarray(minutes_to_close, float) / 5.0, 1.0))


def _daily_block(c_ref: np.ndarray, p_high: np.ndarray, p_low: np.ndarray, p_close: np.ndarray) -> dict:
    with np.errstate(divide="ignore", invalid="ignore"):
        return {
            "prev_close_ratio": c_ref / p_close - 1.0,
            "prev_hi_ratio": c_ref / p_high - 1.0,
            "prev_lo_ratio": c_ref / p_low - 1.0,
            "prev_range_pct": (p_high - p_low) / p_close,
        }


def _dow(idx: pd.DatetimeIndex) -> tuple[np.ndarray, np.ndarray]:
    ang = 2 * np.pi * np.asarray(idx.day_of_week, float) / 5.0
    return np.sin(ang), np.cos(ang)


# ----------------------------------------------------------------------------------------------------------
# feature builder
# ----------------------------------------------------------------------------------------------------------
def make_features_5m_v2(x: pd.DataFrame, mkt: pd.DataFrame | None = None, fno_sym: pd.DataFrame | None = None,
                        warmup: int = 0, ctx_sym: pd.DataFrame | None = None, ctx_columns: list[str] | None = None,
                        ctx_exact: bool = True, include_open: bool = True) -> pd.DataFrame:
    """FEATURES_5M_V2 (+ ctx columns) for every valid decision bar of one symbol, plus 09:15 open rows.

    ``mkt`` must come from ``market_features_5m_v2`` (a v1 frame still works; mkt_pc_ret/rel_pc_ret are then NaN)."""
    x = x.sort_index()
    base = make_features_5m(x, mkt, fno_sym, warmup)           # v1 columns, identical code to the live champion
    if base.empty:
        return base
    ctx_columns = list(ctx_columns or [])
    idx = base.index
    sess_all = np.asarray(x.index.floor("D"))
    c = x["Close"].astype(float)
    pos_all = pd.Series(0, index=x.index).groupby(sess_all).cumcount().to_numpy()
    clock_all = x.index.hour * 60 + x.index.minute
    gapless_all = ((clock_all - (OPEN_MIN + 5)) // 5) == pos_all           # bar k is stamped 09:20 + 5k: no missing bar so far
    pos = pd.Series(pos_all, index=x.index).reindex(idx).to_numpy()
    gapless = pd.Series(gapless_all, index=x.index).reindex(idx).to_numpy()
    key_all = pd.Series(sess_all, index=x.index)
    key = key_all.reindex(idx)

    ex_cols: dict[str, Any] = {}
    # first-30-minute return and opening range: only readable once those bars have closed
    day_open = x["Open"].astype(float).groupby(sess_all).transform("first")
    c6 = c.where(pos_all == 5).groupby(sess_all).transform("max")
    ret6 = (c6 / day_open - 1.0).reindex(idx).to_numpy()
    ex_cols["ret_first6b"] = np.where((pos >= 5) & gapless, ret6, np.nan)
    or_hi = x["High"].astype(float).where(pos_all < 3).groupby(sess_all).transform("max").reindex(idx).to_numpy()
    or_lo = x["Low"].astype(float).where(pos_all < 3).groupby(sess_all).transform("min").reindex(idx).to_numpy()
    cc = c.reindex(idx).to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        orp = (cc - or_lo) / (or_hi - or_lo)
    ex_cols["or_pos"] = np.where((pos >= 2) & gapless & np.isfinite(orp) & ((or_hi - or_lo) > 0), np.clip(orp, -3, 4), np.nan)

    prev = _prev_session_table(x)
    pv = prev.reindex(key.to_numpy())
    blk = _daily_block(cc, pv["p_high"].to_numpy(), pv["p_low"].to_numpy(), pv["p_close"].to_numpy())
    ex_cols.update(blk)
    hi_run = x["High"].astype(float).groupby(sess_all).cummax().reindex(idx).to_numpy()
    lo_run = x["Low"].astype(float).groupby(sess_all).cummin().reindex(idx).to_numpy()
    do = day_open.reindex(idx).to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        range_so_far = (hi_run - lo_run) / do
        range_vs_prev = range_so_far / ex_cols["prev_range_pct"]
    range_vs_prev = np.where(np.isinf(range_vs_prev), np.nan, np.clip(range_vs_prev, None, 10.0))
    ex_cols["range_so_far_pct"] = range_so_far
    ex_cols["range_vs_prev"] = range_vs_prev

    # cumulative volume vs the last 3 sessions at the same bar (min 2 sessions)
    v = x["Volume"].astype(float)
    cum = v.groupby(sess_all).cumsum()
    uniq_sess, sess_codes = np.unique(sess_all, return_inverse=True)
    n_sess = len(uniq_sess)
    max_pos = int(pos_all.max()) if len(pos_all) else 0
    piv_arr = np.full((n_sess, max_pos + 1), np.nan, dtype=float)
    piv_arr[sess_codes, pos_all] = cum.to_numpy(dtype=float)
    ref_arr = np.full((n_sess, max_pos + 1), np.nan, dtype=float)
    for s_idx in range(2, n_sess):
        window = piv_arr[max(0, s_idx - 3):s_idx]
        cnt = np.sum(np.isfinite(window), axis=0)
        tot = np.nansum(window, axis=0)
        valid_p = cnt >= 2
        ref_arr[s_idx, valid_p] = tot[valid_p] / cnt[valid_p]
    sess_idx_map = {s: i for i, s in enumerate(uniq_sess)}
    key_codes = np.fromiter((sess_idx_map[s] for s in key.to_numpy()), dtype=int, count=len(key))
    pos_int = pos.astype(int)
    refx = np.where(pos_int <= max_pos, ref_arr[key_codes, np.clip(pos_int, 0, max_pos)], np.nan)
    cvx = cum.reindex(idx).to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        cvr = cvx / refx
    ex_cols["cum_vol_ratio"] = np.where(gapless & np.isfinite(cvr) & (refx > 0), np.clip(cvr, 0, 10), np.nan)

    ex_cols["dow_sin"], ex_cols["dow_cos"] = _dow(idx)
    vol12 = base["vol_12b"].to_numpy(float)
    sig = _sigma_bar(vol12, np.asarray(ex_cols["prev_range_pct"], float))
    ex_cols["exp_move_to_close"] = exp_move(sig, base["minutes_to_close"].to_numpy(float))

    if mkt is not None and "mkt_pc_ret" in getattr(mkt, "columns", []):
        mpc = mkt["mkt_pc_ret"].reindex(idx).to_numpy()
    else:
        mpc = np.full(len(idx), np.nan)
    ex_cols["mkt_pc_ret"] = mpc
    ex_cols["rel_pc_ret"] = ex_cols["prev_close_ratio"] - mpc
    ex = pd.DataFrame({col: ex_cols[col] for col in EXTRA_V2}, index=idx)

    out = pd.concat([base, ex], axis=1)
    if ctx_columns:
        out = pd.concat([out, ctx_asof(idx, ctx_sym, ctx_columns, exact=ctx_exact)], axis=1)

    if include_open:
        orows = _open_rows(x, prev, fno_sym, ctx_sym, ctx_columns, ctx_exact)
        if len(orows):
            out = pd.concat([orows, out]).sort_index(kind="mergesort")
    return out.replace([np.inf, -np.inf], np.nan)


def _open_rows(x: pd.DataFrame, prev: pd.DataFrame, fno_sym: pd.DataFrame | None, ctx_sym: pd.DataFrame | None,
               ctx_columns: list[str], ctx_exact: bool) -> pd.DataFrame:
    """One 09:15 row per session, built only from prior sessions, the opening print, F&O and context.

    Same formulas as v1 for gap_pct / prev_day_ret so the open row and the 09:20 row agree on shared columns."""
    sess = np.asarray(x.index.floor("D"))
    g = lambda s: s.groupby(sess)  # noqa: E731
    day_open = g(x["Open"].astype(float)).first()
    day_close = g(x["Close"].astype(float)).last()
    first_ts = pd.Series(x.index, index=x.index).groupby(sess).first()
    on_time = (first_ts.dt.hour * 60 + first_ts.dt.minute) <= OPEN_MIN + 5
    days = day_open.index[on_time.to_numpy()]
    if len(days) == 0:
        return pd.DataFrame(columns=[*FEATURES_5M_V2, *ctx_columns])
    stale = pd.Series(day_open.index, index=day_open.index).diff().dt.days > 5
    gap = (day_open / day_close.shift(1) - 1).mask(stale)
    prev_ret = day_close.pct_change(fill_method=None).shift(1).mask(stale)
    pv = prev.reindex(days)
    open_px = day_open.reindex(days).to_numpy(float)
    stamps = pd.DatetimeIndex([pd.Timestamp(d).normalize() + pd.Timedelta(minutes=OPEN_STAMP_MIN) for d in days])
    if x.index.tz is not None and stamps.tz is None:
        stamps = stamps.tz_localize(x.index.tz) if getattr(days, "tz", None) is None else stamps
    rows = pd.DataFrame(np.nan, index=stamps, columns=[*FEATURES_5M_V2, *ctx_columns])
    rows["gap_pct"] = gap.reindex(days).to_numpy(float)
    rows["prev_day_ret"] = prev_ret.reindex(days).to_numpy(float)
    rows["tod_sin"], rows["tod_cos"] = 0.0, 1.0
    rows["minutes_to_close"] = float(CLOSE_MIN - OPEN_STAMP_MIN)
    rows["log_price"] = np.log1p(np.clip(open_px, 0, None))
    blk = _daily_block(open_px, pv["p_high"].to_numpy(float), pv["p_low"].to_numpy(float), pv["p_close"].to_numpy(float))
    for k, v in blk.items():
        rows[k] = v
    rows["dow_sin"], rows["dow_cos"] = _dow(stamps)
    sig = _sigma_bar(np.full(len(rows), np.nan), rows["prev_range_pct"].to_numpy(float))
    rows["exp_move_to_close"] = exp_move(sig, rows["minutes_to_close"].to_numpy(float))
    fn = _fno_asof(stamps, fno_sym)
    for col in [*FNO_COLS, "fno_available"]:
        rows[col] = fn[col].to_numpy()
    if ctx_columns:
        cx = ctx_asof(stamps, ctx_sym, ctx_columns, exact=ctx_exact)
        for col in ctx_columns:
            rows[col] = cx[col].to_numpy()
    return rows


def open_features_from_history(prior_bars: pd.DataFrame, session_date: pd.Timestamp, open_price: float,
                               fno: dict | None = None, ctx: dict | None = None, ctx_columns: list[str] | None = None,
                               feature_names: list[str] | None = None) -> dict[str, float]:
    """Serving-side 09:15 row. Same arithmetic as ``_open_rows`` using only prior sessions and the opening print."""
    ctx_columns = list(ctx_columns or [])
    names = list(feature_names) if feature_names else [*FEATURES_5M_V2, *ctx_columns]
    row = {n: np.nan for n in names}
    xb = prior_bars.sort_index()
    sd = pd.Timestamp(session_date)
    sd_naive = (sd.tz_convert(IST_TZ) if sd.tzinfo is not None else sd).tz_localize(None).normalize()
    if xb.index.tz is not None:
        sd_cmp = sd_naive.tz_localize(xb.index.tz)
    else:
        sd_cmp = sd_naive
    xb = xb.loc[xb.index.floor("D") < sd_cmp]
    day_keys = np.asarray(xb.index.floor("D"))
    sess_days = sorted(set(day_keys)) if len(xb) else []
    if sess_days:
        g = xb.loc[day_keys == sess_days[-1]]
        p_high, p_low, p_close = float(g["High"].max()), float(g["Low"].min()), float(g["Close"].iloc[-1])
        last_naive = pd.Timestamp(sess_days[-1]).tz_localize(None) if pd.Timestamp(sess_days[-1]).tzinfo is not None else pd.Timestamp(sess_days[-1])
        stale = (sd_naive - last_naive.normalize()).days > 5
        if stale:
            p_high = p_low = p_close = np.nan
        if len(sess_days) >= 2 and not stale:
            p2 = float(xb.loc[day_keys == sess_days[-2]]["Close"].iloc[-1])
            row["prev_day_ret"] = p_close / p2 - 1.0
        blk = _daily_block(np.array([open_price]), np.array([p_high]), np.array([p_low]), np.array([p_close]))
        for k, v in blk.items():
            row[k] = float(v[0])
        row["gap_pct"] = open_price / p_close - 1.0 if np.isfinite(p_close) else np.nan
    row["tod_sin"], row["tod_cos"] = 0.0, 1.0
    row["minutes_to_close"] = float(CLOSE_MIN - OPEN_STAMP_MIN)
    row["log_price"] = float(np.log1p(max(open_price, 0.0)))
    row["dow_sin"], row["dow_cos"] = (float(v[0]) for v in _dow(pd.DatetimeIndex([sd_naive])))
    sig = _sigma_bar(np.array([np.nan]), np.array([row.get("prev_range_pct", np.nan)], float))
    row["exp_move_to_close"] = float(exp_move(sig, np.array([row["minutes_to_close"]]))[0])
    fno = fno or {}
    for name, keys in (("fno_pcr", ("pcr", "fno_pcr")), ("fno_oi_change", ("oi_change", "fno_oi_change")),
                       ("fno_fut_return", ("fut_return", "fno_fut_return")), ("fno_fut_oi", ("fut_oi", "fno_fut_oi")),
                       ("fno_basis", ("basis", "fno_basis", "fno_fut_basis"))):
        v = next((fno[k] for k in keys if k in fno and fno[k] is not None), np.nan)
        row[name] = float(pd.to_numeric(v, errors="coerce")) if v is not None else np.nan
    row["fno_available"] = float(any(np.isfinite(row[c]) for c in FNO_COLS))
    for c in ctx_columns:
        v = (ctx or {}).get(c, np.nan)
        row[c] = float(pd.to_numeric(v, errors="coerce")) if v is not None else np.nan
    return {n: float(row.get(n, np.nan)) for n in names}


# ----------------------------------------------------------------------------------------------------------
# labels and the training table
# ----------------------------------------------------------------------------------------------------------
def make_label_close_v2(x: pd.DataFrame, index: pd.DatetimeIndex) -> pd.Series:
    """fr_close for bar rows (v1 definition) and for 09:15 open rows: Close[15:30] / first-bar Open - 1."""
    x = x.sort_index()
    lab = F1.make_label_close(x)
    sess = np.asarray(x.index.floor("D"))
    clock = x.index.hour * 60 + x.index.minute
    end = x["Close"].astype(float).where(clock == CLOSE_MIN).groupby(sess).transform("max")
    o1 = x["Open"].astype(float).groupby(sess).transform("first")
    open_lab = (end / o1 - 1.0)
    first_stamp = pd.Series(x.index, index=x.index).groupby(sess).transform("first")
    day_key = pd.Series(sess, index=x.index)
    per_day = pd.Series(open_lab.to_numpy(), index=day_key.to_numpy()).groupby(level=0).first()
    out = lab.reindex(index)
    is_open = (index.hour * 60 + index.minute) == OPEN_STAMP_MIN
    if is_open.any():
        d = pd.DatetimeIndex(index[is_open]).floor("D")
        out.loc[index[is_open]] = per_day.reindex(np.asarray(d)).to_numpy()
    return out.rename("fr_close")


def build_training_table_5m_v2(bars: pd.DataFrame, market: pd.DataFrame | None, fno: pd.DataFrame | None = None,
                               ctx: pd.DataFrame | None = None, ctx_columns: list[str] | None = None,
                               ctx_exact: bool = True, stride: int = 3, warmup: int = 0,
                               include_open: bool = True) -> pd.DataFrame:
    mkt = market_features_5m_v2(market) if market is not None and len(market) else None
    fno_by_sym = F1.index_fno(fno)
    ctx_index = index_ctx_frames(ctx, ctx_columns or None)
    parts = []
    for sym, g in bars.groupby("symbol", sort=True):
        x = g.set_index("Timestamp")[["Open", "High", "Low", "Close", "Volume"]].sort_index()
        feats = make_features_5m_v2(x, mkt, fno_by_sym.get(str(sym).upper()), warmup,
                                    ctx_index.for_symbol(sym), ctx_columns, ctx_exact, include_open)
        if feats.empty:
            continue
        lab = make_label_close_v2(x, feats.index)
        ex = F1.execution_metadata(x, feats.index)
        t = pd.concat([feats.astype("float32"), ex.astype("float32"), lab.astype("float32")], axis=1)
        posr = pd.Series(0, index=x.index).groupby(np.asarray(x.index.floor("D"))).cumcount().reindex(t.index)
        is_open = (t.index.hour * 60 + t.index.minute) == OPEN_STAMP_MIN
        keep = is_open | ((posr.fillna(0).to_numpy() % max(1, stride)) == 0)
        t = t.loc[keep]
        t.insert(0, "symbol", sym)
        t.insert(1, "decision_ts", t.index)
        parts.append(t.reset_index(drop=True))
    if not parts:
        raise RuntimeError("No rows produced: check bar frequency (must be 5 minutes) and session completeness")
    return pd.concat(parts, ignore_index=True)


# ----------------------------------------------------------------------------------------------------------
# multi-horizon (one forecast per future slot)
# ----------------------------------------------------------------------------------------------------------
GRID_LAST = 75                      # grid index of 15:30; index 0 is the 09:15 open, index g is the close of the bar stamped 09:15 + 5g
HORIZON_FEATURES = ["k_steps", "sqrt_k", "slot_minutes_to_close", "slot_tod_sin", "slot_tod_cos", "is_close_slot", "exp_move_h"]


def horizon_columns(base: pd.DataFrame, k: np.ndarray) -> pd.DataFrame:
    """Horizon features for forecasting the price ``k`` 5-minute steps after each decision row.

    exp_move_h is the one-sigma move over those k steps (sigma_bar * sqrt(k)); it is the scale of the z-score target, so the
    same model can serve every horizon with comparable probabilities."""
    mtc = base["minutes_to_close"].to_numpy(float)
    left = np.maximum(np.round(mtc / 5.0), 0.0)
    k = np.asarray(k, float)
    j = (GRID_LAST - left) + k                                  # grid index of the target slot
    em = base["exp_move_to_close"].to_numpy(float) * np.sqrt(k / np.maximum(left, 1.0))
    ang = 2.0 * np.pi * (5.0 * j) / 375.0
    return pd.DataFrame({"k_steps": k, "sqrt_k": np.sqrt(k), "slot_minutes_to_close": (GRID_LAST - j) * 5.0,
                         "slot_tod_sin": np.sin(ang), "slot_tod_cos": np.cos(ang),
                         "is_close_slot": (k == left).astype(float), "exp_move_h": em}, index=base.index)


def session_price_grid(x: pd.DataFrame) -> pd.DataFrame:
    """Price at every grid slot per session: column 0 = first Open, column g = Close of the bar stamped 09:15 + 5g."""
    x = x.sort_index()
    sess = np.asarray(x.index.floor("D"))
    clock = x.index.hour * 60 + x.index.minute
    g = ((clock - OPEN_MIN) // 5).astype(int)
    ok = ((clock - OPEN_MIN) % 5 == 0) & (g >= 1) & (g <= GRID_LAST)
    body = pd.DataFrame({"s": sess[ok], "g": g[ok], "c": x["Close"].astype(float).to_numpy()[ok]})
    piv = body.pivot_table(index="s", columns="g", values="c", aggfunc="last")
    piv = piv.reindex(columns=range(1, GRID_LAST + 1))
    first_open = x["Open"].astype(float).groupby(sess).first()
    piv.insert(0, 0, first_open.reindex(piv.index))
    return piv


def sample_horizons(left: np.ndarray, m: int, rng: np.random.Generator) -> np.ndarray:
    """(n, m) steps ahead per row: column 0 is always the close (k = steps left); the rest are log-uniform on [1, left]."""
    left = np.maximum(np.asarray(left, int), 1)
    out = np.empty((len(left), m), dtype=int)
    out[:, 0] = left
    if m > 1:
        u = rng.random((len(left), m - 1))
        out[:, 1:] = np.clip(np.floor(np.exp(u * np.log(left[:, None] + 1.0))), 1, left[:, None]).astype(int)
    return out


def build_horizon_table_5m_v2(bars: pd.DataFrame, market: pd.DataFrame | None, fno: pd.DataFrame | None = None,
                              ctx=None, ctx_columns: list[str] | None = None, ctx_exact: bool = True, stride: int = 3,
                              warmup: int = 0, include_open: bool = True, horizons_per_row: int = 3,
                              max_rows: int = 2_500_000, seed: int = 20261201) -> pd.DataFrame:
    """Rows of (decision time, target slot): features at the decision, horizon features, and ``fr_slot`` = price at the slot /
    price at the decision - 1. Label column is ``fr_slot``; ``horizon_min`` = 5 * steps ahead."""
    mkt = market_features_5m_v2(market) if market is not None and len(market) else None
    fno_by_sym = F1.index_fno(fno)
    ctx_index = index_ctx_frames(ctx, ctx_columns or None)
    syms = sorted(bars["symbol"].unique())
    cap = max(1, int(max_rows * 1.1 / max(1, len(syms))))
    rng = np.random.default_rng(seed)
    parts = []
    for sym, g in bars.groupby("symbol", sort=True):
        x = g.set_index("Timestamp")[["Open", "High", "Low", "Close", "Volume"]].sort_index()
        feats = make_features_5m_v2(x, mkt, fno_by_sym.get(str(sym).upper()), warmup, ctx_index.for_symbol(sym),
                                    ctx_columns, ctx_exact, include_open)
        if feats.empty:
            continue
        grid = session_price_grid(x)
        px = grid.to_numpy(float)
        row_pos = grid.index.get_indexer(feats.index.floor("D"))
        ex = F1.execution_metadata(x, feats.index)
        left = np.round(feats["minutes_to_close"].to_numpy(float) / 5.0).astype(int)
        d = GRID_LAST - left
        posr = pd.Series(0, index=x.index).groupby(np.asarray(x.index.floor("D"))).cumcount().reindex(feats.index).fillna(0).to_numpy()
        is_open = (feats.index.hour * 60 + feats.index.minute) == OPEN_STAMP_MIN
        keep = (row_pos >= 0) & (left >= 1) & (is_open | ((posr % max(1, stride)) == 0))
        idx = np.flatnonzero(keep)
        if len(idx) == 0:
            continue
        ks = sample_horizons(left[idx], horizons_per_row, rng)
        rep = np.repeat(idx, ks.shape[1])
        kk = ks.reshape(-1)
        p0 = px[row_pos[rep], d[rep]]
        p1 = px[row_pos[rep], d[rep] + kk]
        with np.errstate(divide="ignore", invalid="ignore"):
            fr = p1 / p0 - 1.0
        ok = np.isfinite(fr)
        rep, kk, fr = rep[ok], kk[ok], fr[ok]
        if len(rep) > cap:
            sel = rng.choice(len(rep), cap, replace=False)
            rep, kk, fr = rep[sel], kk[sel], fr[sel]
        base = feats.iloc[rep]
        hz = horizon_columns(base, kk)
        base_ex = ex.iloc[rep].astype("float32").reset_index(drop=True)
        t = pd.concat([base.astype("float32").reset_index(drop=True), hz.astype("float32").reset_index(drop=True),
                       base_ex], axis=1)
        t["horizon_min"] = (5.0 * kk).astype("float32")
        t["fr_slot"] = fr.astype("float32")
        t.insert(0, "decision_ts", base.index.to_numpy())
        t.insert(0, "symbol", sym)
        parts.append(t)
    if not parts:
        raise RuntimeError("No horizon rows produced: check bar frequency (must be 5 minutes) and session completeness")
    return pd.concat(parts, ignore_index=True)
