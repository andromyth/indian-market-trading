"""Hybrid 7-session Delivery OHLC prediction algorithm.

Synthesizes techniques from the repository's two model families strictly for
Delivery (multi-day swing) forecasting without modifying or affecting any
intraday prediction module, worker, or live 5-minute intraday pipeline:

1. From the Intraday v2 / multi-horizon pipeline (``features_5m_v2.py``,
   ``pretrain_pipeline.py``, ``slot_curve.py``):
   - Volatility-standardized z-score targets (``exp_move_h = sigma_daily * sqrt(h)``)
     plus horizon conditioning (``h``, ``sqrt(h)``, ``log(h)``)
   - Dual-head ensembles (``HistGradientBoosting`` + ``Ridge`` / ``LogisticRegression``)
   - Purged out-of-fold per-horizon return shrinkage (interpolated in ``log(h)``)
   - Out-of-fold logistic stacker tying ``P(up)`` to the expected close return,
     followed by bounded Platt calibration (``[0.02, 0.98]``)
   - Strictly causal completed-session 5-minute microstructure features
     (computed only from 5-minute bars pumped into the system, never 1-minute)
   - Point-in-time daily context (``daily_context.py``) and F&O features

2. From the ALL-NSE 59-feature Delivery model (``all_nse_delivery_model.py``,
   ``multifactor_data_layer_v2.py``):
   - Multi-lag momentum & mean-reversion (``ret_1..48``, ``rsi14``, ``atr14_pct``,
     ``ma20_ratio``, ``ma50_ratio``)
   - Institutional NSE delivery participation (``delivery_pct``,
     ``delivery_pct_change_1``, ``delivery_pct_ratio20``, ``delivery_pct_z20``,
     ``delivery_qty_ratio20``, ``delivery_qty_z20``)
   - Benchmark market context & relative strength (``market_ret_*``,
     ``market_rsi14``, ``market_mood_proxy``, ``market_stress_proxy``,
     ``relative_ret_*``, ``beta_20``)
   - Optional D+1 Delivery model provenance alignment (read-only metadata)

3. Structural OHLC candle decomposition for each day h in 1..7:
   - Close path: standardized cumulative close log-return from anchor close C_t
   - Open path: standardized overnight gap from prior predicted session close
     C_{t+h-1} (or C_t for h=1)
   - Upper & lower wicks: standardized non-negative extensions above
     max(Open, Close) and below min(Open, Close), guaranteeing coherent OHLC
     candles by construction alongside ``_cohere_log_return_predictions``.

Never places orders and never authorizes live trading on a single holdout.
"""
from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from daily_ohlc_forecast import (
    HORIZONS,
    TARGETS,
    _cohere_log_return_predictions,
)

IST = "Asia/Kolkata"
STRUCTURAL_TARGETS = ("z_close", "z_gap", "z_wick_up", "z_wick_dn")
SHRINK_KNOTS = (1.0, 2.0, 4.0, 7.0)
P_FLOOR = 0.02
P_CEIL = 0.98
SIGMA_DAILY_FLOOR = 1e-4
SIGMA_GAP_FLOOR = 1e-4
SIGMA_RANGE_FLOOR = 5e-4
DEFAULT_MAX_CONTEXT_AGE_DAYS = 7

DELIVERY_7D_BASE_FEATURES: tuple[str, ...] = (
    # Price momentum & trend (Delivery contract + daily OHLC)
    "ret_1", "ret_2", "ret_3", "ret_5", "ret_6", "ret_10", "ret_12", "ret_20", "ret_24", "ret_48",
    "rsi14", "atr14_pct", "ma20_ratio", "ma50_ratio",
    # Candle & volume structure
    "overnight_gap", "intraday_body", "range_pct", "body_pct", "up_bar", "close_location",
    "volume_ratio", "volume_z20", "volume_change_1",
    # Volatility & range regime
    "volatility_5", "volatility_10", "volatility_20", "volatility_50",
    "mean_range_5", "mean_range_10", "mean_range_20", "mean_range_50",
    "parkinson_vol_20", "sigma_daily", "sigma_gap", "sigma_range",
    # Institutional NSE delivery participation (NaN-safe when unavailable)
    "delivery_pct", "delivery_pct_change_1", "delivery_pct_ratio20",
    "delivery_pct_z20", "delivery_qty_ratio20", "delivery_qty_z20",
    # Benchmark market context & relative strength (NaN-safe when unavailable)
    "market_ret_1", "market_ret_3", "market_ret_6", "market_ret_12",
    "market_rsi14", "market_mood_proxy", "market_stress_proxy",
    "relative_ret_1", "relative_ret_6", "relative_ret_12", "beta_20",
    # Completed-session 5-minute microstructure (strictly 5m bars, NaN-safe)
    "intraday5m_first30_ret", "intraday5m_or_pos", "intraday5m_last60_ret",
    "intraday5m_close_vwap_ratio", "intraday5m_rv", "intraday5m_close_vol_share",
    # Calendar
    "weekday_sin", "weekday_cos",
)

HORIZON_CONDITIONING_FEATURES: tuple[str, ...] = (
    "forecast_horizon",
    "sqrt_horizon",
    "log_horizon",
    "exp_move_h",
)

FNO_DAILY_FEATURES: tuple[str, ...] = (
    "fno_pcr",
    "fno_oi_change",
    "fno_iv_change",
    "fno_fut_return",
    "fno_fut_oi",
    "fno_basis",
    "fno_available",
)


def _flatten_columns(frame: pd.DataFrame) -> pd.DataFrame:
    x = frame.copy()
    if isinstance(x.columns, pd.MultiIndex):
        chosen = None
        for level in range(x.columns.nlevels):
            labels = {str(v).strip().lower() for v in x.columns.get_level_values(level)}
            if {"open", "high", "low", "close"}.issubset(labels):
                chosen = level
                break
        if chosen is not None:
            x.columns = x.columns.get_level_values(chosen)
        else:
            x.columns = [
                "_".join(str(v) for v in col if str(v) and str(v).lower() != "nan")
                for col in x.columns
            ]
    return x


def normalize_delivery_daily(frame: pd.DataFrame | None) -> pd.DataFrame:
    """Normalize daily OHLCV plus optional NSE delivery columns into a date-indexed frame."""
    if frame is None or getattr(frame, "empty", True):
        return pd.DataFrame()

    x = _flatten_columns(frame)
    aliases = {
        "o": "open", "open": "open",
        "h": "high", "high": "high",
        "l": "low", "low": "low",
        "c": "close", "close": "close", "adj close": "close", "adj_close": "close",
        "v": "volume", "vol": "volume", "volume": "volume",
        "delivery_qty": "delivery_qty", "delivery qty": "delivery_qty", "cop_deliv_qty": "delivery_qty",
        "delivery_pct": "delivery_pct", "delivery pct": "delivery_pct", "delivery %": "delivery_pct",
        "cop_deliv_perc": "delivery_pct",
        "vwap": "vwap",
        "date": "date", "datetime": "date", "timestamp": "date",
    }
    rename = {}
    for col in x.columns:
        key = str(col).strip().lower().replace("_", " ")
        key_us = str(col).strip().lower()
        mapped = aliases.get(key_us) or aliases.get(key)
        if mapped:
            rename[col] = mapped
    x = x.rename(columns=rename)
    x = x.loc[:, ~x.columns.duplicated(keep="first")]

    if "date" in x.columns:
        dates = pd.to_datetime(x.pop("date"), errors="coerce")
    else:
        dates = pd.Series(pd.to_datetime(x.index, errors="coerce"), index=x.index)

    try:
        if getattr(dates.dt, "tz", None) is not None:
            dates = dates.dt.tz_localize(None)
    except (AttributeError, TypeError):
        pass

    x.index = pd.DatetimeIndex(dates).normalize()
    x.index.name = "date"
    cols = [*TARGETS, "volume", "delivery_qty", "delivery_pct", "vwap"]
    for col in cols:
        if col not in x.columns:
            x[col] = np.nan
        x[col] = pd.to_numeric(x[col], errors="coerce")

    x = x.loc[~x.index.isna()].sort_index()
    x = x.loc[~x.index.duplicated(keep="last")]
    x = x.dropna(subset=list(TARGETS))
    x = x.loc[(x[list(TARGETS)] > 0).all(axis=1) & (x["high"] >= x["low"])]
    if not x.empty:
        x["volume"] = x["volume"].where(x["volume"] >= 0)
        x["delivery_qty"] = x["delivery_qty"].where(x["delivery_qty"] >= 0)
        x["delivery_pct"] = x["delivery_pct"].where((x["delivery_pct"] >= 0) & (x["delivery_pct"] <= 100.0))
    return x[cols]


def _normalize_5m_bars(bars_5m: pd.DataFrame | None) -> pd.DataFrame:
    """Normalize strictly 5-minute OHLCV bars to close-stamped IST (09:20..15:30)."""
    if bars_5m is None or getattr(bars_5m, "empty", True):
        return pd.DataFrame()
    x = _flatten_columns(bars_5m)
    aliases = {
        "open": "open", "high": "high", "low": "low", "close": "close",
        "adj close": "close", "ltp": "close", "volume": "volume", "vol": "volume",
        "timestamp": "timestamp", "datetime": "timestamp", "date": "timestamp", "time": "timestamp",
    }
    x = x.rename(columns={c: aliases.get(str(c).strip().lower(), str(c).strip().lower()) for c in x.columns})
    x = x.loc[:, ~x.columns.duplicated(keep="first")]

    raw_idx = x.pop("timestamp") if "timestamp" in x.columns else x.index
    idx = pd.DatetimeIndex(pd.to_datetime(raw_idx, errors="coerce"))
    idx = idx.tz_localize(IST) if idx.tz is None else idx.tz_convert(IST)

    out = pd.DataFrame(index=idx)
    for col in ("open", "high", "low", "close", "volume"):
        out[col] = pd.to_numeric(x[col], errors="coerce").to_numpy() if col in x.columns else np.nan
    out = out.loc[~out.index.isna() & (out["close"] > 0)].sort_index()
    out = out.loc[~out.index.duplicated(keep="last")]
    if out.empty:
        return out

    # Enforce 5-minute grid alignment; shift OPEN-stamped (09:15) sessions to CLOSE-stamped (09:20).
    on_5m_grid = (out.index.minute % 5 == 0) & (out.index.second == 0)
    out = out.loc[on_5m_grid]
    if out.empty:
        return out

    sess = out.index.normalize()
    clock = out.index.hour * 60 + out.index.minute
    first_min = pd.Series(clock, index=out.index).groupby(sess).transform("min")
    open_stamped = first_min == (9 * 60 + 15)
    if open_stamped.any():
        shifted = out.index + pd.Timedelta(minutes=5)
        out = out.copy()
        out.index = out.index.where(~open_stamped, shifted)
        out = out.sort_index()
        out = out.loc[~out.index.duplicated(keep="last")]

    clock = out.index.hour * 60 + out.index.minute
    out = out.loc[(clock >= 9 * 60 + 20) & (clock <= 15 * 60 + 30)]
    return out


def aggregate_5m_session_features(bars_5m: pd.DataFrame | None) -> pd.DataFrame:
    """Compute strictly causal completed-session microstructure from 5-minute OHLCV bars."""
    cols = [
        "intraday5m_first30_ret",
        "intraday5m_or_pos",
        "intraday5m_last60_ret",
        "intraday5m_close_vwap_ratio",
        "intraday5m_rv",
        "intraday5m_close_vol_share",
    ]
    bars = _normalize_5m_bars(bars_5m)
    if bars.empty:
        return pd.DataFrame(columns=cols)

    records: list[dict[str, Any]] = []
    session_dates = bars.index.tz_convert(IST).tz_localize(None).normalize()
    for day, grp in bars.groupby(session_dates, sort=True):
        if len(grp) < 12:
            continue
        clock = grp.index.hour * 60 + grp.index.minute
        # Require a completed regular session ending at/near 15:30 IST.
        if int(clock.max()) < (15 * 60 + 20):
            continue
        o = grp["open"].to_numpy(dtype=float)
        h = grp["high"].to_numpy(dtype=float)
        lo = grp["low"].to_numpy(dtype=float)
        c = grp["close"].to_numpy(dtype=float)
        v = np.nan_to_num(grp["volume"].to_numpy(dtype=float), nan=0.0)
        if not np.isfinite(o[0]) or o[0] <= 0 or not np.isfinite(c[-1]) or c[-1] <= 0:
            continue

        # First 30m: bars up to 09:45 (6 close-stamped 5m bars from 09:20..09:45)
        m30 = clock <= (9 * 60 + 45)
        first30_ret = (float(c[m30][-1]) / float(o[0]) - 1.0) if m30.any() else np.nan
        if m30.any():
            or_hi = float(np.nanmax(h[m30]))
            or_lo = float(np.nanmin(lo[m30]))
            or_span = or_hi - or_lo
            or_pos = float(np.clip((c[-1] - or_lo) / or_span, -3.0, 4.0)) if or_span > 0 else np.nan
        else:
            or_pos = np.nan

        # Final hour: 14:30 -> 15:30
        pre_last60 = clock <= (14 * 60 + 30)
        last60_ret = (float(c[-1]) / float(c[pre_last60][-1]) - 1.0) if pre_last60.any() and c[pre_last60][-1] > 0 else np.nan

        tot_vol = float(np.sum(np.maximum(v, 0.0)))
        if tot_vol > 0:
            vwap = float(np.sum(c * np.maximum(v, 0.0)) / tot_vol)
            close_vwap_ratio = (float(c[-1]) / vwap - 1.0) if vwap > 0 else np.nan
            m_last60 = clock > (14 * 60 + 30)
            close_vol_share = float(np.sum(np.maximum(v[m_last60], 0.0)) / tot_vol)
        else:
            close_vwap_ratio = np.nan
            close_vol_share = np.nan

        log_c = np.log(c[np.isfinite(c) & (c > 0)])
        rv = float(np.sqrt(np.sum(np.square(np.diff(log_c))))) if len(log_c) >= 6 else np.nan

        records.append({
            "date": pd.Timestamp(day),
            "intraday5m_first30_ret": first30_ret,
            "intraday5m_or_pos": or_pos,
            "intraday5m_last60_ret": last60_ret,
            "intraday5m_close_vwap_ratio": close_vwap_ratio,
            "intraday5m_rv": rv,
            "intraday5m_close_vol_share": close_vol_share,
        })

    if not records:
        return pd.DataFrame(columns=cols)
    out = pd.DataFrame(records).set_index("date").sort_index()
    return out[cols].replace([np.inf, -np.inf], np.nan)


def build_market_daily_features(market_frame: pd.DataFrame | None) -> pd.DataFrame:
    """Compute causal daily benchmark market-context features matching the Delivery contract."""
    cols = [
        "market_ret_1", "market_ret_3", "market_ret_6", "market_ret_12",
        "market_rsi14", "market_mood_proxy", "market_stress_proxy", "market_logret_1",
    ]
    mkt = normalize_delivery_daily(market_frame)
    if mkt.empty:
        return pd.DataFrame(columns=cols)

    c = mkt["close"].astype(float)
    d = c.diff()
    gain = d.clip(lower=0.0).rolling(14, min_periods=14).mean()
    loss = (-d.clip(upper=0.0)).rolling(14, min_periods=14).mean()
    rsi = 100.0 - 100.0 / (1.0 + gain / loss.replace(0.0, np.nan))
    rsi = rsi.where(loss != 0.0, 100.0)
    ret1 = c.pct_change(1)

    out = pd.DataFrame(index=mkt.index)
    out["market_ret_1"] = ret1
    out["market_ret_3"] = c.pct_change(3)
    out["market_ret_6"] = c.pct_change(6)
    out["market_ret_12"] = c.pct_change(12)
    out["market_rsi14"] = rsi
    out["market_mood_proxy"] = ret1
    out["market_stress_proxy"] = ret1.rolling(20, min_periods=10).std()
    out["market_logret_1"] = np.log(c / c.shift(1))
    return out[cols].replace([np.inf, -np.inf], np.nan)


def _join_pit_daily_table(
    target_index: pd.DatetimeIndex,
    table: pd.DataFrame | None,
    *,
    symbol: str | None = None,
    prefix: str = "",
    columns: list[str] | None = None,
    max_age_days: int = DEFAULT_MAX_CONTEXT_AGE_DAYS,
    strictly_prior: bool = False,
) -> pd.DataFrame:
    """Point-in-time as-of join onto normalized daily dates without forward leakage."""
    if table is None or getattr(table, "empty", True) or len(target_index) == 0:
        return pd.DataFrame(index=target_index)

    t = table.copy()
    lower = {str(c).strip().lower(): c for c in t.columns}
    date_col = next((lower[k] for k in ("date", "valid_from", "trade_date", "timestamp") if k in lower), None)
    if date_col is not None:
        raw_dates = t.pop(date_col)
    else:
        raw_dates = t.index
    d_idx = pd.DatetimeIndex(pd.to_datetime(raw_dates, errors="coerce"))
    if d_idx.tz is not None:
        d_idx = d_idx.tz_localize(None)
    t["_date"] = d_idx.normalize()

    sym_col = next((lower[k] for k in ("symbol", "ticker", "underlying") if k in lower), None)
    if sym_col is not None and symbol is not None:
        sym_clean = str(symbol).strip().upper().replace(".NS", "").replace(".BO", "")
        t["_sym"] = t[sym_col].astype(str).str.strip().str.upper().str.replace(".NS", "", regex=False)
        t = t.loc[t["_sym"].isin([sym_clean, "*", "ALL", ""])].copy()
        t["_spec"] = np.where(t["_sym"] == sym_clean, 1, 0)
        t = t.sort_values(["_date", "_spec"]).drop_duplicates("_date", keep="last")
        t = t.drop(columns=[sym_col, "_sym", "_spec"], errors="ignore")
    else:
        if sym_col is not None:
            t = t.drop(columns=[sym_col], errors="ignore")
        t = t.sort_values("_date").drop_duplicates("_date", keep="last")

    t = t.dropna(subset=["_date"]).sort_values("_date")
    if t.empty:
        return pd.DataFrame(index=target_index)

    numeric_cols = [c for c in t.columns if c != "_date"]
    renamed = {}
    for c in numeric_cols:
        name = c if (not prefix or str(c).startswith(prefix)) else f"{prefix}{c}"
        renamed[c] = name
        t[c] = pd.to_numeric(t[c], errors="coerce")
    t = t.rename(columns=renamed)
    if columns is not None:
        normalized_requested = [
            c if (not prefix or str(c).startswith(prefix)) else f"{prefix}{c}"
            for c in columns
        ]
        keep = [c for c in normalized_requested if c in t.columns]
    else:
        keep = [c for c in t.columns if c != "_date"]
    if not keep:
        return pd.DataFrame(index=target_index)

    left = pd.DataFrame({"_date": target_index}).sort_values("_date")
    right = t[["_date", *keep]].sort_values("_date")
    if strictly_prior:
        right["_date"] = right["_date"] + pd.Timedelta(days=1)

    merged = pd.merge_asof(
        left,
        right,
        on="_date",
        direction="backward",
        tolerance=pd.Timedelta(days=int(max_age_days)),
    ).set_index("_date")
    return merged.reindex(target_index)[keep]


def _rsi_series(close: pd.Series, n: int = 14) -> pd.Series:
    d = close.diff()
    gain = d.clip(lower=0.0).rolling(n, min_periods=n).mean()
    loss = (-d.clip(upper=0.0)).rolling(n, min_periods=n).mean()
    rsi = 100.0 - 100.0 / (1.0 + gain / loss.replace(0.0, np.nan))
    return rsi.where(loss != 0.0, 100.0)


def _atr_pct_series(daily: pd.DataFrame, n: int = 14) -> pd.Series:
    h = daily["high"].astype(float)
    lo = daily["low"].astype(float)
    c = daily["close"].astype(float)
    prev = c.shift(1)
    tr = pd.concat([(h - lo), (h - prev).abs(), (lo - prev).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()
    return atr / c.replace(0.0, np.nan)


def build_delivery_feature_panel(
    daily: pd.DataFrame,
    *,
    symbol: str | None = None,
    market_frame: pd.DataFrame | None = None,
    bars_5m: pd.DataFrame | None = None,
    context_frame: pd.DataFrame | None = None,
    fno_frame: pd.DataFrame | None = None,
    context_columns: list[str] | None = None,
) -> pd.DataFrame:
    """Build the causal Delivery + 5m-intraday-microstructure feature matrix."""
    if daily is None or getattr(daily, "empty", True):
        return pd.DataFrame()
    if not {"open", "high", "low", "close"}.issubset(daily.columns):
        daily = normalize_delivery_daily(daily)
        if daily.empty:
            return pd.DataFrame()

    o = daily["open"].astype(float)
    h = daily["high"].astype(float)
    lo = daily["low"].astype(float)
    c = daily["close"].astype(float)
    v = daily["volume"].astype(float)
    dq = daily["delivery_qty"].astype(float) if "delivery_qty" in daily.columns else pd.Series(np.nan, index=daily.index)
    dp = daily["delivery_pct"].astype(float) if "delivery_pct" in daily.columns else pd.Series(np.nan, index=daily.index)

    prev_close = c.shift(1)
    logret_1 = np.log(c / prev_close)
    range_pct = (h - lo) / c.replace(0.0, np.nan)

    f = pd.DataFrame(index=daily.index)
    for lag in (1, 2, 3, 5, 6, 10, 12, 20, 24, 48):
        f[f"ret_{lag}"] = c / c.shift(lag) - 1.0

    f["rsi14"] = _rsi_series(c, 14)
    f["atr14_pct"] = _atr_pct_series(daily, 14)
    f["ma20_ratio"] = c / c.rolling(20, min_periods=20).mean() - 1.0
    f["ma50_ratio"] = c / c.rolling(50, min_periods=50).mean() - 1.0

    f["overnight_gap"] = np.log(o / prev_close)
    f["intraday_body"] = np.log(c / o)
    f["range_pct"] = range_pct
    f["body_pct"] = (c - o) / o.replace(0.0, np.nan)
    f["up_bar"] = np.where(np.isfinite(c) & np.isfinite(o), (c > o).astype(float), np.nan)
    f["close_location"] = (c - lo) / (h - lo).replace(0.0, np.nan)

    vma20 = v.rolling(20, min_periods=10).mean()
    vstd20 = v.rolling(20, min_periods=10).std()
    f["volume_ratio"] = v / vma20.replace(0.0, np.nan)
    f["volume_z20"] = (v - vma20) / vstd20.replace(0.0, np.nan)
    f["volume_change_1"] = np.log1p(v.where(v >= 0.0)).diff()

    for window in (5, 10, 20, 50):
        f[f"volatility_{window}"] = logret_1.rolling(window, min_periods=max(3, window // 2)).std()
        f[f"mean_range_{window}"] = range_pct.rolling(window, min_periods=max(3, window // 2)).mean()

    log_hl_sq = np.square(np.log(h / lo.replace(0.0, np.nan)))
    parkinson = np.sqrt(log_hl_sq.rolling(20, min_periods=10).mean() / (4.0 * np.log(2.0)))
    f["parkinson_vol_20"] = parkinson

    # RMS blend of realized 20d volatility and Parkinson range volatility (from features_5m_v2._sigma_bar)
    v20 = f["volatility_20"].to_numpy(dtype=float)
    pv = parkinson.to_numpy(dtype=float)
    fa, fb = np.isfinite(v20), np.isfinite(pv)
    cnt = fa.astype(float) + fb.astype(float)
    msq = np.where(cnt > 0, (np.where(fa, v20 ** 2, 0.0) + np.where(fb, pv ** 2, 0.0)) / np.maximum(cnt, 1.0), np.nan)
    sigma_daily = np.maximum(np.sqrt(msq), SIGMA_DAILY_FLOOR)
    f["sigma_daily"] = sigma_daily

    gap_rms = np.sqrt(np.square(f["overnight_gap"]).rolling(20, min_periods=10).mean()).to_numpy(dtype=float)
    f["sigma_gap"] = np.maximum(np.where(np.isfinite(gap_rms), gap_rms, 0.4 * sigma_daily), SIGMA_GAP_FLOOR)

    mr20 = f["mean_range_20"].to_numpy(dtype=float)
    f["sigma_range"] = np.maximum(np.where(np.isfinite(mr20), mr20, 1.2 * sigma_daily), SIGMA_RANGE_FLOOR)

    # Institutional Delivery features (explicit NaN when unavailable)
    dp_ma20 = dp.rolling(20, min_periods=10).mean()
    dp_std20 = dp.rolling(20, min_periods=10).std()
    dq_ma20 = dq.rolling(20, min_periods=10).mean()
    dq_std20 = dq.rolling(20, min_periods=10).std()
    f["delivery_pct"] = dp
    f["delivery_pct_change_1"] = dp.diff()
    f["delivery_pct_ratio20"] = dp / dp_ma20.replace(0.0, np.nan)
    f["delivery_pct_z20"] = (dp - dp_ma20) / dp_std20.replace(0.0, np.nan)
    f["delivery_qty_ratio20"] = dq / dq_ma20.replace(0.0, np.nan)
    f["delivery_qty_z20"] = (dq - dq_ma20) / dq_std20.replace(0.0, np.nan)

    # Benchmark market context & relative strength
    mkt = build_market_daily_features(market_frame)
    mkt_cols = [
        "market_ret_1", "market_ret_3", "market_ret_6", "market_ret_12",
        "market_rsi14", "market_mood_proxy", "market_stress_proxy",
    ]
    if not mkt.empty:
        aligned_mkt = mkt.reindex(daily.index)
        for col in mkt_cols:
            f[col] = aligned_mkt[col]
        for lag in (1, 6, 12):
            f[f"relative_ret_{lag}"] = f[f"ret_{lag}"] - f[f"market_ret_{lag}"]
        mlr = aligned_mkt["market_logret_1"]
        cov = logret_1.rolling(20, min_periods=10).cov(mlr)
        var = mlr.rolling(20, min_periods=10).var().replace(0.0, np.nan)
        f["beta_20"] = (cov / var).clip(-3.0, 5.0)
    else:
        for col in [*mkt_cols, "relative_ret_1", "relative_ret_6", "relative_ret_12", "beta_20"]:
            f[col] = np.nan

    # Completed-session 5m microstructure (strictly 5m bars, matched by session date <= t)
    s5m = aggregate_5m_session_features(bars_5m)
    s5m_cols = [
        "intraday5m_first30_ret", "intraday5m_or_pos", "intraday5m_last60_ret",
        "intraday5m_close_vwap_ratio", "intraday5m_rv", "intraday5m_close_vol_share",
    ]
    if not s5m.empty:
        aligned_5m = s5m.reindex(daily.index)
        for col in s5m_cols:
            f[col] = aligned_5m[col]
    else:
        for col in s5m_cols:
            f[col] = np.nan

    weekday = pd.Series(f.index.day_of_week, index=f.index, dtype=float)
    f["weekday_sin"] = np.sin(2.0 * np.pi * weekday / 5.0)
    f["weekday_cos"] = np.cos(2.0 * np.pi * weekday / 5.0)

    # Optional F&O and daily context tables (strictly prior/point-in-time)
    if fno_frame is not None and not getattr(fno_frame, "empty", True):
        fno_joined = _join_pit_daily_table(
            daily.index, fno_frame, symbol=symbol,
            columns=[c for c in FNO_DAILY_FEATURES if c != "fno_available"],
            strictly_prior=True,
        )
        for col in [c for c in FNO_DAILY_FEATURES if c != "fno_available"]:
            f[col] = fno_joined[col] if col in fno_joined.columns else np.nan
        fno_cols_present = [c for c in FNO_DAILY_FEATURES if c != "fno_available" and c in f.columns]
        f["fno_available"] = f[fno_cols_present].notna().any(axis=1).astype(float) if fno_cols_present else 0.0

    if context_frame is not None and not getattr(context_frame, "empty", True):
        ctx_joined = _join_pit_daily_table(
            daily.index, context_frame, symbol=symbol, prefix="ctx_",
            columns=context_columns, strictly_prior=False,
        )
        for col in ctx_joined.columns:
            f[col] = ctx_joined[col]

    return f.replace([np.inf, -np.inf], np.nan)


def add_horizon_columns(base: pd.DataFrame, horizon: np.ndarray | int | float) -> pd.DataFrame:
    """Attach horizon conditioning columns and volatility-scaled expected move."""
    h = np.asarray(horizon, dtype=float)
    if h.ndim == 0:
        h = np.full(len(base), float(h), dtype=float)
    sigma_daily = np.maximum(pd.to_numeric(base["sigma_daily"], errors="coerce").to_numpy(dtype=float), SIGMA_DAILY_FLOOR)
    sqrt_h = np.sqrt(np.maximum(h, 1.0))
    return pd.DataFrame(
        {
            "forecast_horizon": h,
            "sqrt_horizon": sqrt_h,
            "log_horizon": np.log(np.maximum(h, 1.0)),
            "exp_move_h": sigma_daily * sqrt_h,
        },
        index=base.index,
    )


def _prepare_symbol_horizon_rows(
    frame: pd.DataFrame,
    *,
    symbol: str = "SYMBOL",
    n_sessions: int = 7,
    market_frame: pd.DataFrame | None = None,
    bars_5m: pd.DataFrame | None = None,
    context_frame: pd.DataFrame | None = None,
    fno_frame: pd.DataFrame | None = None,
    context_columns: list[str] | None = None,
    session_calendar: pd.DatetimeIndex | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return (daily_aligned, features_eligible, stacked_labeled_rows) for one symbol."""
    daily = normalize_delivery_daily(frame)
    if daily.empty:
        return daily, pd.DataFrame(), pd.DataFrame()

    if session_calendar is not None:
        cal = pd.DatetimeIndex(pd.to_datetime(session_calendar, errors="coerce")).normalize()
        cal = cal[~cal.isna()].unique().sort_values()
        cal = cal[(cal >= daily.index.min()) & (cal <= daily.index.max())]
        aligned = daily.reindex(cal)
    else:
        aligned = daily

    feats = build_delivery_feature_panel(
        aligned,
        symbol=symbol,
        market_frame=market_frame,
        bars_5m=bars_5m,
        context_frame=context_frame,
        fno_frame=fno_frame,
        context_columns=context_columns,
    )
    close_arr = pd.to_numeric(aligned["close"], errors="coerce").to_numpy(dtype=float)
    eligible_mask = (
        feats["ma50_ratio"].notna().to_numpy()
        & feats["sigma_daily"].notna().to_numpy()
        & np.isfinite(close_arr)
        & (close_arr > 0)
    )
    eligible_feats = feats.loc[eligible_mask].copy()
    if eligible_feats.empty:
        return aligned, eligible_feats, pd.DataFrame()

    positions = np.arange(len(aligned), dtype=int)[eligible_mask]
    anchor_close = close_arr[eligible_mask]
    sigma_daily = eligible_feats["sigma_daily"].to_numpy(dtype=float)
    sigma_gap = eligible_feats["sigma_gap"].to_numpy(dtype=float)
    sigma_range = eligible_feats["sigma_range"].to_numpy(dtype=float)

    blocks: list[pd.DataFrame] = []
    for h in range(1, int(n_sessions) + 1):
        fut_o = pd.to_numeric(aligned["open"], errors="coerce").shift(-h).to_numpy(dtype=float)[eligible_mask]
        fut_h = pd.to_numeric(aligned["high"], errors="coerce").shift(-h).to_numpy(dtype=float)[eligible_mask]
        fut_l = pd.to_numeric(aligned["low"], errors="coerce").shift(-h).to_numpy(dtype=float)[eligible_mask]
        fut_c = pd.to_numeric(aligned["close"], errors="coerce").shift(-h).to_numpy(dtype=float)[eligible_mask]
        prev_c = pd.to_numeric(aligned["close"], errors="coerce").shift(-(h - 1)).to_numpy(dtype=float)[eligible_mask]

        with np.errstate(divide="ignore", invalid="ignore"):
            r_open = np.log(fut_o / anchor_close)
            r_high = np.log(fut_h / anchor_close)
            r_low = np.log(fut_l / anchor_close)
            r_close = np.log(fut_c / anchor_close)
            g_open = np.log(fut_o / prev_c)
            body_hi = np.maximum(fut_o, fut_c)
            body_lo = np.minimum(fut_o, fut_c)
            u_wick = np.maximum(0.0, np.log(fut_h / body_hi))
            d_wick = np.maximum(0.0, np.log(body_lo / fut_l))

            exp_move = sigma_daily * np.sqrt(float(h))
            z_close = np.clip(r_close / exp_move, -4.0, 4.0)
            z_gap = np.clip(g_open / sigma_gap, -4.0, 4.0)
            z_wick_up = np.clip(u_wick / sigma_range, 0.0, 4.0)
            z_wick_dn = np.clip(d_wick / sigma_range, 0.0, 4.0)

        blk = eligible_feats.copy()
        hz = add_horizon_columns(blk, h)
        blk = pd.concat([blk, hz], axis=1)
        blk["symbol"] = str(symbol).strip().upper()
        blk["origin_position"] = positions
        blk["origin_date"] = aligned.index[positions]
        blk["anchor_close"] = anchor_close
        blk["target_open"] = r_open
        blk["target_high"] = r_high
        blk["target_low"] = r_low
        blk["target_close"] = r_close
        blk["z_close"] = z_close
        blk["z_gap"] = z_gap
        blk["z_wick_up"] = z_wick_up
        blk["z_wick_dn"] = z_wick_dn
        blk["y_up"] = np.where(np.isfinite(r_close), (r_close > 0.0).astype(float), np.nan)
        blk = blk.replace([np.inf, -np.inf], np.nan)
        blk = blk.dropna(subset=["anchor_close", "target_open", "target_high", "target_low", "target_close", *STRUCTURAL_TARGETS, "y_up"])
        if not blk.empty:
            blocks.append(blk)

    if not blocks:
        return aligned, eligible_feats, pd.DataFrame()
    stacked = pd.concat(blocks, axis=0).sort_values(["origin_position", "forecast_horizon"]).reset_index(drop=True)
    return aligned, eligible_feats, stacked


def _linear_imputer() -> SimpleImputer:
    return SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)


def _new_hgb_regressor(n_rows: int, seed: int = 41) -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(
        loss="squared_error",
        learning_rate=0.04 if n_rows < 5_000 else 0.035,
        max_iter=90 if n_rows < 5_000 else (120 if n_rows < 25_000 else 180),
        max_leaf_nodes=15,
        min_samples_leaf=max(10, min(200, int(n_rows) // 80)),
        l2_regularization=8.0,
        early_stopping=False,
        random_state=seed,
    )


def _new_hgb_classifier(n_rows: int, seed: int = 41) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        learning_rate=0.04 if n_rows < 5_000 else 0.035,
        max_iter=90 if n_rows < 5_000 else (120 if n_rows < 25_000 else 180),
        max_leaf_nodes=15,
        min_samples_leaf=max(10, min(200, int(n_rows) // 80)),
        l2_regularization=8.0,
        early_stopping=False,
        random_state=seed,
    )


def _classification_weights(r_close: np.ndarray, sigma_daily: np.ndarray, horizon: np.ndarray) -> np.ndarray:
    """Standardized move-magnitude weighting from ``pretrain_pipeline.train_weights``."""
    scale = np.maximum(sigma_daily * np.sqrt(np.maximum(horizon, 1.0)), SIGMA_DAILY_FLOOR)
    z_mag = np.abs(r_close) / scale
    finite = z_mag[np.isfinite(z_mag)]
    med = float(np.median(finite)) if len(finite) else 1.0
    w = np.clip(z_mag / max(med, 1e-6), 0.2, 5.0)
    return np.where(np.isfinite(w), w, 1.0)


def _fit_dual_regressor(X: pd.DataFrame, y: np.ndarray, *, seed: int = 41) -> dict[str, Any]:
    hgb = _new_hgb_regressor(len(X), seed=seed)
    hgb.fit(X, y)
    linear = Pipeline([
        ("imputer", _linear_imputer()),
        ("scale", StandardScaler(copy=False)),
        ("model", Ridge(alpha=15.0)),
    ])
    linear.fit(X, y)
    return {"hgb": hgb, "linear": linear, "hgb_weight": 0.6}


def _predict_dual_regressor(head: Mapping[str, Any], X: pd.DataFrame) -> np.ndarray:
    w = float(head.get("hgb_weight", 0.6))
    return w * head["hgb"].predict(X) + (1.0 - w) * head["linear"].predict(X)


def _fit_dual_classifier(X: pd.DataFrame, y: np.ndarray, weights: np.ndarray, *, seed: int = 41) -> dict[str, Any]:
    uniq = np.unique(y.astype(int))
    if len(uniq) < 2:
        return {"constant": float(uniq[0]) if len(uniq) else 0.5}
    hgb = _new_hgb_classifier(len(X), seed=seed)
    hgb.fit(X, y.astype(int), sample_weight=weights)
    linear = Pipeline([
        ("imputer", _linear_imputer()),
        ("scale", StandardScaler(copy=False)),
        ("model", LogisticRegression(max_iter=2000, C=0.5, class_weight="balanced", random_state=seed)),
    ])
    linear.fit(X, y.astype(int), model__sample_weight=weights)
    return {"hgb": hgb, "linear": linear, "hgb_weight": 0.55}


def _predict_dual_classifier(head: Mapping[str, Any], X: pd.DataFrame) -> np.ndarray:
    if "constant" in head:
        return np.full(len(X), float(head["constant"]), dtype=float)
    w = float(head.get("hgb_weight", 0.55))
    p = w * head["hgb"].predict_proba(X)[:, 1] + (1.0 - w) * head["linear"].predict_proba(X)[:, 1]
    return np.clip(p, 1e-6, 1.0 - 1e-6)


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), 1e-4, 1.0 - 1e-4)
    return np.log(p / (1.0 - p))


def fit_horizon_shrinkage(
    z_hat: np.ndarray,
    z_true: np.ndarray,
    horizons: np.ndarray,
    *,
    min_rows_knot: int = 30,
    min_rows_global: int = 60,
) -> dict[str, list[float]] | None:
    """Out-of-fold per-horizon slope shrinkage interpolated smoothly in ``log(h)``."""
    ok = np.isfinite(z_hat) & np.isfinite(z_true) & np.isfinite(horizons)
    if int(ok.sum()) < min_rows_global:
        return None
    zh, zt, hs = z_hat[ok], np.clip(z_true[ok], -4.0, 4.0), horizons[ok]
    glob = float(np.clip(np.sum(zh * zt) / max(float(np.sum(zh * zh)), 1e-12), 0.0, 1.5))
    betas = []
    for knot in SHRINK_KNOTS:
        m = (hs >= knot / 1.5) & (hs <= knot * 1.5)
        if int(m.sum()) >= min_rows_knot:
            b = float(np.clip(np.sum(zh[m] * zt[m]) / max(float(np.sum(zh[m] ** 2)), 1e-12), 0.0, 1.5))
        else:
            b = glob
        betas.append(b)
    return {"log_h": [float(np.log(k)) for k in SHRINK_KNOTS], "beta": betas}


def apply_horizon_shrinkage(
    spec: Mapping[str, list[float]] | None,
    z_hat: np.ndarray,
    horizons: np.ndarray | None,
) -> np.ndarray:
    if not spec or horizons is None:
        return np.asarray(z_hat, dtype=float)
    h = np.clip(np.asarray(horizons, dtype=float), 1.0, None)
    factors = np.interp(np.log(h), spec["log_h"], spec["beta"])
    return np.asarray(z_hat, dtype=float) * factors


def fit_direction_stacker(
    p_cls: np.ndarray,
    z_close_hat: np.ndarray,
    y_up: np.ndarray,
    *,
    min_rows: int = 80,
) -> dict[str, float] | None:
    """Two-input OOF logistic stacker tying ``P(up)`` to ``z_close_hat``."""
    ok = np.isfinite(p_cls) & np.isfinite(z_close_hat) & np.isfinite(y_up)
    if int(ok.sum()) < min_rows or len(np.unique(y_up[ok].astype(int))) < 2:
        return None
    X_s = np.column_stack([_logit(p_cls[ok]), np.clip(z_close_hat[ok], -4.0, 4.0)])
    lr = LogisticRegression(C=1.0, max_iter=1000)
    lr.fit(X_s, y_up[ok].astype(int))
    return {
        "w_logit": float(lr.coef_[0][0]),
        "w_z": float(lr.coef_[0][1]),
        "intercept": float(lr.intercept_[0]),
    }


def apply_direction_stacker(
    stacker: Mapping[str, float] | None,
    p_cls: np.ndarray,
    z_close_hat: np.ndarray,
) -> np.ndarray:
    if not stacker:
        return np.clip(np.asarray(p_cls, dtype=float), 1e-6, 1.0 - 1e-6)
    z = np.clip(np.where(np.isfinite(z_close_hat), z_close_hat, 0.0), -4.0, 4.0)
    logits = stacker["intercept"] + stacker["w_logit"] * _logit(p_cls) + stacker["w_z"] * z
    return np.clip(1.0 / (1.0 + np.exp(-logits)), 1e-6, 1.0 - 1e-6)


def fit_platt_calibration(
    p_raw: np.ndarray,
    y_up: np.ndarray,
    *,
    min_rows: int = 80,
) -> dict[str, Any]:
    """Bounded smooth Platt calibration table matching ``pretrain_pipeline.fit_calibration``."""
    ok = np.isfinite(p_raw) & np.isfinite(y_up)
    if int(ok.sum()) < min_rows or len(np.unique(y_up[ok].astype(int))) < 2:
        base = float(np.clip(np.nanmean(y_up[ok]) if ok.any() else 0.5, P_FLOOR, P_CEIL))
        return {"method": "isotonic", "x": [0.001, 0.999], "y": [base, base], "fit": "base_rate"}
    p = np.clip(p_raw[ok], 1e-6, 1.0 - 1e-6)
    y = y_up[ok].astype(int)
    lr = LogisticRegression(C=1e6, max_iter=1000).fit(_logit(p).reshape(-1, 1), y)
    slope, icpt = float(lr.coef_[0][0]), float(lr.intercept_[0])
    xs = np.unique(np.concatenate([np.linspace(0.001, 0.999, 199), np.quantile(p, np.linspace(0.005, 0.995, 100))]))
    ys = 1.0 / (1.0 + np.exp(-(icpt + slope * _logit(xs)))) if slope > 0 else np.full(len(xs), float(y.mean()))
    ys = np.maximum.accumulate(np.clip(ys, P_FLOOR, P_CEIL))
    return {"method": "isotonic", "x": xs.tolist(), "y": ys.tolist(), "fit": "platt", "slope": slope, "intercept": icpt}


def apply_calibration(p: np.ndarray, spec: Mapping[str, Any] | None) -> np.ndarray:
    if not spec or spec.get("method") != "isotonic":
        return np.clip(np.asarray(p, dtype=float), P_FLOOR, P_CEIL)
    return np.interp(np.clip(np.asarray(p, dtype=float), 1e-6, 1.0 - 1e-6), spec["x"], spec["y"])


def _reconstruct_ohlc_log_returns(
    rows: pd.DataFrame,
    z_close_hat: np.ndarray,
    z_gap_hat: np.ndarray,
    z_wick_up_hat: np.ndarray,
    z_wick_dn_hat: np.ndarray,
) -> np.ndarray:
    """Reconstruct coherent (open, high, low, close) log-returns from structural forecasts.

    Group rows by ``(symbol, origin_position)`` so Day h's Open chains cleanly
    onto Day h-1's predicted Close via the predicted overnight gap.
    """
    n = len(rows)
    horizons = rows["forecast_horizon"].to_numpy(dtype=int)
    sigma_daily = np.maximum(rows["sigma_daily"].to_numpy(dtype=float), SIGMA_DAILY_FLOOR)
    sigma_gap = np.maximum(rows["sigma_gap"].to_numpy(dtype=float), SIGMA_GAP_FLOOR)
    sigma_range = np.maximum(rows["sigma_range"].to_numpy(dtype=float), SIGMA_RANGE_FLOOR)
    anchors = rows["anchor_close"].to_numpy(dtype=float)

    r_close = z_close_hat * sigma_daily * np.sqrt(np.maximum(horizons.astype(float), 1.0))
    g_open = z_gap_hat * sigma_gap
    u_wick = np.maximum(0.0, z_wick_up_hat) * sigma_range
    d_wick = np.maximum(0.0, z_wick_dn_hat) * sigma_range

    sym_vals = rows["symbol"].astype(str).to_numpy() if "symbol" in rows.columns else np.full(n, "SYM")
    pos_vals = rows["origin_position"].to_numpy(dtype=int) if "origin_position" in rows.columns else np.zeros(n, dtype=int)

    key_df = pd.DataFrame({"sym": sym_vals, "pos": pos_vals, "h": horizons, "idx": np.arange(n)})
    r_open = np.empty(n, dtype=float)
    for _, grp in key_df.groupby(["sym", "pos"], sort=False):
        grp_sorted = grp.sort_values("h")
        idxs = grp_sorted["idx"].to_numpy(dtype=int)
        hs = grp_sorted["h"].to_numpy(dtype=int)
        close_by_h = {int(h_val): float(r_close[i_val]) for i_val, h_val in zip(idxs, hs)}
        for i_val, h_val in zip(idxs, hs):
            prev_r_close = 0.0 if h_val <= 1 else close_by_h.get(h_val - 1, float(r_close[i_val]))
            r_open[i_val] = prev_r_close + float(g_open[i_val])

    r_high = np.maximum(r_open, r_close) + u_wick
    r_low = np.minimum(r_open, r_close) - d_wick
    raw_matrix = np.column_stack([r_open, r_high, r_low, r_close])
    return _cohere_log_return_predictions(raw_matrix, anchors)


def _fit_structural_models(
    train_df: pd.DataFrame,
    feature_names: list[str],
    *,
    targets: tuple[str, ...] = STRUCTURAL_TARGETS,
    seed: int = 41,
) -> dict[str, Any]:
    X = train_df[feature_names]
    reg_heads = {
        tgt: _fit_dual_regressor(X, train_df[tgt].to_numpy(dtype=float), seed=seed + idx)
        for idx, tgt in enumerate(targets)
    }
    weights = _classification_weights(
        train_df["target_close"].to_numpy(dtype=float),
        train_df["sigma_daily"].to_numpy(dtype=float),
        train_df["forecast_horizon"].to_numpy(dtype=float),
    )
    clf_head = _fit_dual_classifier(X, train_df["y_up"].to_numpy(dtype=float), weights, seed=seed)
    return {"reg_heads": reg_heads, "clf_head": clf_head, "feature_names": list(feature_names)}


def _fit_calibration_from_oof(oof: Mapping[str, list[np.ndarray]] | None) -> dict[str, Any]:
    if not oof or not oof.get("z_close_hat"):
        return {"close_shrink": None, "gap_shrink": None, "stacker": None, "calibration": None}
    zc_hat = np.concatenate(oof["z_close_hat"])
    zc_true = np.concatenate(oof["z_close_true"])
    zg_hat = np.concatenate(oof["z_gap_hat"])
    zg_true = np.concatenate(oof["z_gap_true"])
    hs = np.concatenate(oof["horizon"])
    p_cls_all = np.concatenate(oof["p_cls"])
    y_all = np.concatenate(oof["y_up"])

    close_shrink = fit_horizon_shrinkage(zc_hat, zc_true, hs)
    gap_shrink = fit_horizon_shrinkage(zg_hat, zg_true, hs)
    zc_shrunk = apply_horizon_shrinkage(close_shrink, zc_hat, hs)
    stacker = fit_direction_stacker(p_cls_all, zc_shrunk, y_all)
    p_stacked = apply_direction_stacker(stacker, p_cls_all, zc_shrunk)
    calibration = fit_platt_calibration(p_stacked, y_all)
    return {
        "close_shrink": close_shrink,
        "gap_shrink": gap_shrink,
        "stacker": stacker,
        "calibration": calibration,
    }


def _purged_oof_calibration(
    df: pd.DataFrame,
    feature_names: list[str],
    *,
    n_sessions: int,
    n_folds: int = 2,
    seed: int = 41,
) -> tuple[dict[str, Any], dict[str, list[np.ndarray]]]:
    """Generate expanding-window purged OOF predictions to fit shrinkage, stacker, and calibration."""
    oof: dict[str, list[np.ndarray]] = {
        "z_close_hat": [], "z_close_true": [],
        "z_gap_hat": [], "z_gap_true": [],
        "horizon": [], "p_cls": [], "y_up": [],
    }
    purge = int(n_sessions) + 1
    unique_dates = np.sort(df["origin_date"].unique())
    if len(unique_dates) < 40:
        return _fit_calibration_from_oof(oof), oof

    cutoffs = np.linspace(0.45, 0.85, n_folds + 1)
    for fold_idx in range(n_folds):
        train_end_date = unique_dates[max(1, int(len(unique_dates) * cutoffs[fold_idx]))]
        val_start_idx = min(len(unique_dates) - 1, int(len(unique_dates) * cutoffs[fold_idx]) + purge)
        val_end_idx = int(len(unique_dates) * cutoffs[fold_idx + 1])
        if val_start_idx >= val_end_idx:
            continue
        val_start_date = unique_dates[val_start_idx]
        val_end_date = unique_dates[min(len(unique_dates) - 1, val_end_idx)]

        tr = df.loc[df["origin_date"] <= train_end_date]
        va = df.loc[(df["origin_date"] >= val_start_date) & (df["origin_date"] <= val_end_date)]
        if len(tr) < 120 or len(va) < 20:
            continue

        fitted = _fit_structural_models(
            tr,
            feature_names,
            targets=("z_close", "z_gap"),
            seed=seed + fold_idx * 17,
        )
        X_va = va[feature_names]
        oof["z_close_hat"].append(_predict_dual_regressor(fitted["reg_heads"]["z_close"], X_va))
        oof["z_close_true"].append(va["z_close"].to_numpy(dtype=float))
        oof["z_gap_hat"].append(_predict_dual_regressor(fitted["reg_heads"]["z_gap"], X_va))
        oof["z_gap_true"].append(va["z_gap"].to_numpy(dtype=float))
        oof["horizon"].append(va["forecast_horizon"].to_numpy(dtype=float))
        oof["p_cls"].append(_predict_dual_classifier(fitted["clf_head"], X_va))
        oof["y_up"].append(va["y_up"].to_numpy(dtype=float))

    return _fit_calibration_from_oof(oof), oof


def _append_holdout_oof(
    oof: dict[str, list[np.ndarray]],
    holdout_bundle: Mapping[str, Any],
    valid: pd.DataFrame,
    feature_names: list[str],
) -> dict[str, list[np.ndarray]]:
    X_val = valid[feature_names]
    merged = {k: list(v) for k, v in oof.items()}
    merged["z_close_hat"].append(np.clip(_predict_dual_regressor(holdout_bundle["reg_heads"]["z_close"], X_val), -5.0, 5.0))
    merged["z_close_true"].append(valid["z_close"].to_numpy(dtype=float))
    merged["z_gap_hat"].append(np.clip(_predict_dual_regressor(holdout_bundle["reg_heads"]["z_gap"], X_val), -5.0, 5.0))
    merged["z_gap_true"].append(valid["z_gap"].to_numpy(dtype=float))
    merged["horizon"].append(valid["forecast_horizon"].to_numpy(dtype=float))
    merged["p_cls"].append(_predict_dual_classifier(holdout_bundle["clf_head"], X_val))
    merged["y_up"].append(valid["y_up"].to_numpy(dtype=float))
    return merged


def _score_bundle_rows(
    bundle: Mapping[str, Any],
    rows: pd.DataFrame,
) -> dict[str, np.ndarray]:
    feature_names = list(bundle["feature_names"])
    X = rows.reindex(columns=feature_names).apply(pd.to_numeric, errors="coerce")
    horizons = rows["forecast_horizon"].to_numpy(dtype=float)

    zc_raw = np.clip(_predict_dual_regressor(bundle["reg_heads"]["z_close"], X), -5.0, 5.0)
    zg_raw = np.clip(_predict_dual_regressor(bundle["reg_heads"]["z_gap"], X), -5.0, 5.0)
    zw_up = np.clip(_predict_dual_regressor(bundle["reg_heads"]["z_wick_up"], X), 0.0, 5.0)
    zw_dn = np.clip(_predict_dual_regressor(bundle["reg_heads"]["z_wick_dn"], X), 0.0, 5.0)

    zc_hat = apply_horizon_shrinkage(bundle.get("close_shrink"), zc_raw, horizons)
    zg_hat = apply_horizon_shrinkage(bundle.get("gap_shrink"), zg_raw, horizons)
    ohlc_log_returns = _reconstruct_ohlc_log_returns(rows, zc_hat, zg_hat, zw_up, zw_dn)

    p_cls = _predict_dual_classifier(bundle["clf_head"], X)
    p_stacked = apply_direction_stacker(bundle.get("stacker"), p_cls, zc_hat)
    p_cal = apply_calibration(p_stacked, bundle.get("calibration"))

    return {
        "ohlc_log_returns": ohlc_log_returns,
        "z_close_hat": zc_hat,
        "z_gap_hat": zg_hat,
        "p_up": p_cal,
    }


def _rank_ic(x: np.ndarray, y: np.ndarray) -> float | None:
    ok = np.isfinite(x) & np.isfinite(y)
    if int(ok.sum()) < 10 or float(np.std(x[ok])) == 0.0 or float(np.std(y[ok])) == 0.0:
        return None
    rx = pd.Series(x[ok]).rank().to_numpy(dtype=float)
    ry = pd.Series(y[ok]).rank().to_numpy(dtype=float)
    corr = float(np.corrcoef(rx, ry)[0, 1])
    return corr if np.isfinite(corr) else None


def _binary_auc(y_true: np.ndarray, p_score: np.ndarray) -> float | None:
    ok = np.isfinite(y_true) & np.isfinite(p_score)
    if int(ok.sum()) < 10:
        return None
    yt = y_true[ok].astype(int)
    ps = p_score[ok]
    if len(np.unique(yt)) < 2:
        return None
    try:
        from sklearn.metrics import roc_auc_score
        val = float(roc_auc_score(yt, ps))
        return val if np.isfinite(val) else None
    except Exception:
        return None


def _evaluate_holdout(
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame,
    model_bundle: Mapping[str, Any],
    n_sessions: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]] | None:
    scored = _score_bundle_rows(model_bundle, valid_df)
    model_scored = scored["ohlc_log_returns"]
    anchors = valid_df["anchor_close"].to_numpy(dtype=float)
    horizon_values = valid_df["forecast_horizon"].to_numpy(dtype=int)

    baseline_matrix = np.full_like(model_scored, np.nan, dtype=float)
    for row_idx, h in enumerate(horizon_values):
        h_train = train_df.loc[train_df["forecast_horizon"].eq(float(h))]
        for t_idx, tgt in enumerate(TARGETS):
            vals = h_train[f"target_{tgt}"].to_numpy(dtype=float)
            vals = vals[np.isfinite(vals)]
            if len(vals):
                baseline_matrix[row_idx, t_idx] = float(np.median(vals))

    baseline_scored = _cohere_log_return_predictions(baseline_matrix, anchors)
    prev_close_scored = _cohere_log_return_predictions(np.zeros_like(model_scored), anchors)
    actual_matrix = valid_df[[f"target_{tgt}" for tgt in TARGETS]].to_numpy(dtype=float)

    if not all(np.isfinite(arr).all() for arr in (model_scored, baseline_scored, prev_close_scored, actual_matrix)):
        return None

    validation: list[dict[str, Any]] = []
    for h in range(1, int(n_sessions) + 1):
        mask = horizon_values == h
        if not mask.any():
            validation.append({
                "horizon": h,
                "mean_mae_skill_vs_median": None,
                "mean_mae_skill_vs_previous_close": None,
                "targets_beating_baseline": 0,
                "targets_evaluated": 0,
                "close_auc": None,
                "close_ic": None,
                "status": "LOW_VALIDATION_SKILL",
                "target_metrics": {},
            })
            continue

        skills_med: list[float] = []
        skills_prev: list[float] = []
        target_metrics: dict[str, Any] = {}
        beats = 0
        for t_idx, tgt in enumerate(TARGETS):
            act = actual_matrix[mask, t_idx]
            pred = model_scored[mask, t_idx]
            med = baseline_scored[mask, t_idx]
            prv = prev_close_scored[mask, t_idx]
            m_mae = float(np.mean(np.abs(act - pred)))
            b_mae = float(np.mean(np.abs(act - med)))
            p_mae = float(np.mean(np.abs(act - prv)))
            sk_med = float(1.0 - m_mae / b_mae) if np.isfinite(b_mae) and b_mae > 0 else None
            sk_prv = float(1.0 - m_mae / p_mae) if np.isfinite(p_mae) and p_mae > 0 else None
            if sk_med is not None and np.isfinite(sk_med):
                skills_med.append(sk_med)
                if sk_med > 0:
                    beats += 1
            if sk_prv is not None and np.isfinite(sk_prv):
                skills_prev.append(sk_prv)
            target_metrics[tgt] = {
                "model_mae_log_return_after_ohlc_coherence": m_mae,
                "median_baseline_mae_log_return_after_ohlc_coherence": b_mae,
                "previous_close_mae_log_return_after_ohlc_coherence": p_mae,
                "mae_skill_vs_median": sk_med,
                "mae_skill_vs_previous_close": sk_prv,
                "validation_rows": int(mask.sum()),
            }

        mean_med = float(np.mean(skills_med)) if skills_med else None
        mean_prv = float(np.mean(skills_prev)) if skills_prev else None
        close_auc = _binary_auc(valid_df["y_up"].to_numpy(dtype=float)[mask], scored["p_up"][mask])
        close_ic = _rank_ic(model_scored[mask, 3], actual_matrix[mask, 3])
        status = (
            "BEATS_MEDIAN_BASELINE"
            if mean_med is not None and mean_med > 0 and beats >= 3 and len(skills_med) == len(TARGETS)
            else "LOW_VALIDATION_SKILL"
        )
        validation.append({
            "horizon": h,
            "mean_mae_skill_vs_median": mean_med,
            "mean_mae_skill_vs_previous_close": mean_prv,
            "targets_beating_baseline": int(beats),
            "targets_evaluated": int(len(skills_med)),
            "close_auc": close_auc,
            "close_ic": close_ic,
            "status": status,
            "target_metrics": target_metrics,
        })

    all_med = [row["mean_mae_skill_vs_median"] for row in validation if row["mean_mae_skill_vs_median"] is not None]
    all_prv = [row["mean_mae_skill_vs_previous_close"] for row in validation if row["mean_mae_skill_vs_previous_close"] is not None]
    summary = {
        "overall_mean_mae_skill_vs_median": float(np.mean(all_med)) if all_med else None,
        "overall_mean_mae_skill_vs_previous_close": float(np.mean(all_prv)) if all_prv else None,
        "overall_close_auc": _binary_auc(valid_df["y_up"].to_numpy(dtype=float), scored["p_up"]),
        "overall_close_ic": _rank_ic(model_scored[:, 3], actual_matrix[:, 3]),
    }
    return validation, summary


def _select_feature_names(stacked: pd.DataFrame, include_optional: bool = True) -> list[str]:
    base = [c for c in DELIVERY_7D_BASE_FEATURES if c in stacked.columns]
    if include_optional:
        extra = [
            c for c in stacked.columns
            if c in FNO_DAILY_FEATURES or str(c).startswith("ctx_")
        ]
    else:
        extra = []
    horizon = [c for c in HORIZON_CONDITIONING_FEATURES if c in stacked.columns]
    return [*base, *extra, *horizon]


def _feature_group_availability(latest_row: pd.Series) -> dict[str, bool]:
    delivery_cols = ("delivery_pct", "delivery_pct_ratio20", "delivery_qty_ratio20")
    market_cols = ("market_ret_1", "market_rsi14", "relative_ret_1")
    intraday5m_cols = ("intraday5m_first30_ret", "intraday5m_last60_ret", "intraday5m_rv")
    fno_cols = ("fno_pcr", "fno_fut_return", "fno_available")
    ctx_cols = [str(c) for c in latest_row.index if str(c).startswith("ctx_")]
    return {
        "price_momentum": True,
        "delivery_participation": any(pd.notna(latest_row.get(c)) for c in delivery_cols),
        "market_context": any(pd.notna(latest_row.get(c)) for c in market_cols),
        "intraday_5m_microstructure": any(pd.notna(latest_row.get(c)) for c in intraday5m_cols),
        "fno_context": any(pd.notna(latest_row.get(c)) for c in fno_cols),
        "daily_context": any(pd.notna(latest_row.get(c)) for c in ctx_cols),
    }


def _d1_delivery_alignment(delivery_prediction: Mapping[str, Any] | None) -> dict[str, Any]:
    if not isinstance(delivery_prediction, Mapping) or not delivery_prediction:
        return {"status": "NOT_PROVIDED"}
    p_raw = delivery_prediction.get(
        "probability_up_next_session",
        delivery_prediction.get("prior_close_probability_up", delivery_prediction.get("p")),
    )
    er_raw = delivery_prediction.get("predicted_return_next_session", delivery_prediction.get("expected_return"))
    return {
        "status": str(delivery_prediction.get("prediction_status") or "AVAILABLE"),
        "signal": str(delivery_prediction.get("prior_close_forecast_signal") or delivery_prediction.get("signal") or "UNAVAILABLE"),
        "probability_up_next_session": float(p_raw) if p_raw is not None and np.isfinite(pd.to_numeric(p_raw, errors="coerce")) else None,
        "predicted_return_next_session": float(er_raw) if er_raw is not None and np.isfinite(pd.to_numeric(er_raw, errors="coerce")) else None,
        "model_version": delivery_prediction.get("model_version") or delivery_prediction.get("engine_version"),
    }


def _build_forecast_output(
    *,
    latest_features: pd.DataFrame,
    latest_close: float,
    as_of_date: str,
    symbol: str,
    n_sessions: int,
    history_rows: int,
    train_rows: int,
    valid_rows: int,
    validation: list[dict[str, Any]],
    summary: Mapping[str, Any],
    validation_start: str,
    validation_end: str,
    validation_outcome_end: str,
    deploy_bundle: Mapping[str, Any],
    delivery_prediction: Mapping[str, Any] | None,
    pooled_bundle_used: bool,
) -> dict[str, Any]:
    latest_row = latest_features.iloc[-1]
    query_rows = []
    for h in range(1, int(n_sessions) + 1):
        row = latest_features.iloc[[-1]].copy()
        hz = add_horizon_columns(row, h)
        row = pd.concat([row, hz], axis=1)
        row["symbol"] = str(symbol).strip().upper()
        row["origin_position"] = 0
        row["anchor_close"] = float(latest_close)
        query_rows.append(row)
    query_df = pd.concat(query_rows, axis=0, ignore_index=True)

    scored = _score_bundle_rows(deploy_bundle, query_df)
    coherent_returns = scored["ohlc_log_returns"]
    if not np.isfinite(coherent_returns).all():
        return {
            "status": "INVALID_FORECAST",
            "calculation_status": "NOT_CALCULATED",
            "data_status": "INVALID",
            "forecast_status": "WITHHELD",
            "validation_status": "NOT_EVALUATED",
            "trade_eligibility": "NOT_ELIGIBLE",
            "reason": "Non-finite coherent OHLC estimates returned by 7-day model.",
            "history_rows": int(history_rows),
            "forecasts": [],
        }

    forecasts: list[dict[str, Any]] = []
    close_shrink = deploy_bundle.get("close_shrink")
    for idx, h in enumerate(range(1, int(n_sessions) + 1)):
        prices = {
            tgt: float(latest_close * np.exp(coherent_returns[idx, t_idx]))
            for t_idx, tgt in enumerate(TARGETS)
        }
        metric = validation[idx]
        shrink_beta = (
            float(np.interp(np.log(float(h)), close_shrink["log_h"], close_shrink["beta"]))
            if close_shrink else 1.0
        )
        p_up = float(scored["p_up"][idx])
        exp_close_ret = float(np.exp(coherent_returns[idx, 3]) - 1.0)
        exp_gap_ret = float(scored["z_gap_hat"][idx] * float(latest_row["sigma_gap"]))
        exp_range_pct = float((prices["high"] - prices["low"]) / prices["close"]) if prices["close"] > 0 else np.nan
        forecasts.append({
            "horizon": h,
            **prices,
            "probability_up": p_up,
            "expected_close_return": exp_close_ret,
            "expected_open_gap_return": exp_gap_ret,
            "expected_range_pct": exp_range_pct,
            "z_close_hat": float(scored["z_close_hat"][idx]),
            "shrink_beta": shrink_beta,
            "mean_mae_skill_vs_median": metric["mean_mae_skill_vs_median"],
            "mean_mae_skill_vs_previous_close": metric["mean_mae_skill_vs_previous_close"],
            "targets_beating_baseline": metric["targets_beating_baseline"],
            "targets_evaluated": metric["targets_evaluated"],
            "validation_status": metric["status"],
        })

    overall_skill = summary.get("overall_mean_mae_skill_vs_median")
    all_beat = bool(validation) and all(row["status"] == "BEATS_MEDIAN_BASELINE" for row in validation)
    global_validation_status = (
        "BASELINE_EDGE_ON_CHRONOLOGICAL_HOLDOUT"
        if all_beat and overall_skill is not None and overall_skill > 0
        else "LOW_VALIDATION_SKILL"
    )
    groups = _feature_group_availability(latest_row)

    return {
        "status": "CALCULATED",
        "calculation_status": "CALCULATED",
        "data_status": "PASS",
        "forecast_status": "CALCULATED",
        "validation_status": global_validation_status,
        "trade_eligibility": "NOT_ELIGIBLE_PAPER_TRIAL_REQUIRED",
        "validation_gate": (
            "PASS_ON_SINGLE_CHRONOLOGICAL_HOLDOUT_ONLY"
            if global_validation_status == "BASELINE_EDGE_ON_CHRONOLOGICAL_HOLDOUT"
            else "FAIL_BASELINE_COMPARISON"
        ),
        "model": (
            "Hybrid Delivery+5m Multi-Horizon Structural OHLC (Pooled)"
            if pooled_bundle_used
            else "Hybrid Delivery+5m Multi-Horizon Structural OHLC (HGB+Ridge/Logistic)"
        ),
        "model_family": "delivery_7day_hybrid_structural_v1",
        "pooled_bundle_used": bool(pooled_bundle_used),
        "history_rows": int(history_rows),
        "training_samples": int(train_rows),
        "validation_samples": int(valid_rows),
        "purge_sessions": int(n_sessions) + 1,
        "as_of_date": as_of_date,
        "anchor_close": float(latest_close),
        "overall_mean_mae_skill_vs_median": overall_skill,
        "overall_mean_mae_skill_vs_previous_close": summary.get("overall_mean_mae_skill_vs_previous_close"),
        "overall_close_auc": summary.get("overall_close_auc"),
        "overall_close_ic": summary.get("overall_close_ic"),
        "validation_start": validation_start,
        "validation_end": validation_end,
        "validation_outcome_end": validation_outcome_end,
        "validation": validation,
        "forecasts": forecasts,
        "feature_groups_used": groups,
        "delivery_features_available": groups["delivery_participation"],
        "market_context_available": groups["market_context"],
        "intraday_5m_features_available": groups["intraday_5m_microstructure"],
        "d1_delivery_model_alignment": _d1_delivery_alignment(delivery_prediction),
        "reason": None if global_validation_status == "BASELINE_EDGE_ON_CHRONOLOGICAL_HOLDOUT" else (
            "Validation did not beat the baseline at every forecast horizon. "
            "Forecasts may be reviewed for research but are not qualified for trading."
        ),
        "note": (
            "Delivery-only 7-session structural OHLC forecast combining Delivery participation, "
            "benchmark relative strength, volatility-standardized z-score targets, OOF horizon "
            "shrinkage, Platt-calibrated P(up), and optional completed-session 5m microstructure. "
            "Intraday pipelines are untouched."
        ),
    }


def forecast_7day_ohlc(
    frame: pd.DataFrame | None,
    *,
    n_sessions: int = 7,
    symbol: str = "STOCK",
    market_frame: pd.DataFrame | None = None,
    bars_5m: pd.DataFrame | None = None,
    context_frame: pd.DataFrame | None = None,
    fno_frame: pd.DataFrame | None = None,
    delivery_prediction: Mapping[str, Any] | None = None,
    session_calendar: pd.DatetimeIndex | None = None,
) -> dict[str, Any]:
    """Fit and validate the hybrid 7-day Delivery OHLC forecast for one symbol."""
    n_sessions = max(1, min(7, int(n_sessions)))
    aligned, eligible_feats, stacked = _prepare_symbol_horizon_rows(
        frame,
        symbol=symbol,
        n_sessions=n_sessions,
        market_frame=market_frame,
        bars_5m=bars_5m,
        context_frame=context_frame,
        fno_frame=fno_frame,
        session_calendar=session_calendar,
    )
    history_rows = int(aligned["close"].notna().sum()) if not aligned.empty else 0
    if history_rows < 160 or len(eligible_feats) < 100 or len(stacked) < 300:
        return {
            "status": "INSUFFICIENT_HISTORY",
            "calculation_status": "NOT_CALCULATED",
            "data_status": "INSUFFICIENT_HISTORY",
            "forecast_status": "WITHHELD",
            "validation_status": "NOT_EVALUATED",
            "trade_eligibility": "NOT_ELIGIBLE",
            "reason": f"Need at least 160 valid daily OHLC rows and 100 post-warmup sessions; received {history_rows}.",
            "history_rows": history_rows,
            "forecasts": [],
        }

    feature_names = _select_feature_names(stacked, include_optional=True)
    val_start_feat = max(1, min(len(eligible_feats) - 20, int(len(eligible_feats) * 0.80)))
    val_start_pos = int(aligned.index.get_loc(eligible_feats.index[val_start_feat]))
    train_cutoff = val_start_pos - n_sessions - 1

    train = stacked.loc[stacked["origin_position"] < train_cutoff]
    valid = stacked.loc[stacked["origin_position"] >= val_start_pos]
    if len(train) < 200 or len(valid) < 60:
        return {
            "status": "VALIDATION_UNAVAILABLE",
            "calculation_status": "NOT_CALCULATED",
            "data_status": "PASS",
            "forecast_status": "WITHHELD",
            "validation_status": "NOT_EVALUATED",
            "trade_eligibility": "NOT_ELIGIBLE",
            "reason": f"Chronological split too small after purge: train={len(train)}, validation={len(valid)}.",
            "history_rows": history_rows,
            "forecasts": [],
        }

    holdout_cal, train_oof = _purged_oof_calibration(train, feature_names, n_sessions=n_sessions, n_folds=2)
    holdout_bundle = {**_fit_structural_models(train, feature_names), **holdout_cal}
    eval_out = _evaluate_holdout(train, valid, holdout_bundle, n_sessions)
    if eval_out is None:
        return {
            "status": "INVALID_VALIDATION_VALUES",
            "calculation_status": "NOT_CALCULATED",
            "data_status": "INVALID",
            "forecast_status": "WITHHELD",
            "validation_status": "NOT_EVALUATED",
            "trade_eligibility": "NOT_ELIGIBLE",
            "reason": "Non-finite OHLC values appeared in the coherent validation comparison.",
            "history_rows": history_rows,
            "forecasts": [],
        }
    validation, summary = eval_out

    # Refit on all labelled rows after holdout evaluation is recorded, reusing purged train+holdout OOF.
    full_cal = _fit_calibration_from_oof(_append_holdout_oof(train_oof, holdout_bundle, valid, feature_names))
    deploy_bundle = {**_fit_structural_models(stacked, feature_names), **full_cal}

    valid_close = aligned["close"].dropna()
    latest_date = valid_close.index[-1]
    latest_close = float(valid_close.iloc[-1])
    latest_feats = build_delivery_feature_panel(
        aligned.loc[:latest_date],
        symbol=symbol,
        market_frame=market_frame,
        bars_5m=bars_5m,
        context_frame=context_frame,
        fno_frame=fno_frame,
    ).iloc[[-1]]
    if latest_feats["sigma_daily"].isna().any():
        return {
            "status": "INSUFFICIENT_HISTORY",
            "calculation_status": "NOT_CALCULATED",
            "data_status": "INSUFFICIENT_HISTORY",
            "forecast_status": "WITHHELD",
            "validation_status": "NOT_EVALUATED",
            "trade_eligibility": "NOT_ELIGIBLE",
            "reason": "Latest feature row lacks volatility warm-up.",
            "history_rows": history_rows,
            "forecasts": [],
        }

    return _build_forecast_output(
        latest_features=latest_feats,
        latest_close=latest_close,
        as_of_date=latest_date.date().isoformat(),
        symbol=symbol,
        n_sessions=n_sessions,
        history_rows=history_rows,
        train_rows=len(train),
        valid_rows=len(valid),
        validation=validation,
        summary=summary,
        validation_start=eligible_feats.index[val_start_feat].date().isoformat(),
        validation_end=pd.Timestamp(valid["origin_date"].max()).date().isoformat(),
        validation_outcome_end=latest_date.date().isoformat(),
        deploy_bundle=deploy_bundle,
        delivery_prediction=delivery_prediction,
        pooled_bundle_used=False,
    )


def train_pooled_7day_ohlc_bundle(
    symbol_frames: Mapping[str, pd.DataFrame],
    *,
    n_sessions: int = 7,
    market_frame: pd.DataFrame | None = None,
    bars_5m_by_symbol: Mapping[str, pd.DataFrame] | None = None,
    context_frame: pd.DataFrame | None = None,
    fno_frame: pd.DataFrame | None = None,
    context_columns: list[str] | None = None,
    session_calendar: pd.DatetimeIndex | None = None,
    holdout_fraction: float = 0.20,
) -> dict[str, Any]:
    """Train a pooled cross-sectional 7-day Delivery OHLC bundle across symbols."""
    n_sessions = max(1, min(7, int(n_sessions)))
    bars_5m_by_symbol = bars_5m_by_symbol or {}
    parts: list[pd.DataFrame] = []
    for raw_sym, df in (symbol_frames or {}).items():
        sym = str(raw_sym).strip().upper().replace(".NS", "").replace(".BO", "")
        _, _, stacked = _prepare_symbol_horizon_rows(
            df,
            symbol=sym,
            n_sessions=n_sessions,
            market_frame=market_frame,
            bars_5m=bars_5m_by_symbol.get(sym) or bars_5m_by_symbol.get(raw_sym),
            context_frame=context_frame,
            fno_frame=fno_frame,
            context_columns=context_columns,
            session_calendar=session_calendar,
        )
        if not stacked.empty:
            parts.append(stacked)

    if not parts:
        raise ValueError("No valid symbol horizon rows available for pooled 7-day training.")

    pooled = pd.concat(parts, axis=0, ignore_index=True)
    pooled = pooled.sort_values(["origin_date", "symbol", "forecast_horizon"]).reset_index(drop=True)
    feature_names = _select_feature_names(pooled, include_optional=True)

    unique_dates = np.sort(pooled["origin_date"].unique())
    if len(unique_dates) < 40:
        raise ValueError(f"Need at least 40 shared origin dates for pooled training; got {len(unique_dates)}.")

    split_idx = max(1, min(len(unique_dates) - 10, int(len(unique_dates) * (1.0 - float(holdout_fraction)))))
    purge_idx = split_idx - (n_sessions + 1)
    if purge_idx < 10:
        raise ValueError("Insufficient dates before holdout after applying seven-session purge.")

    train_cutoff_date = unique_dates[purge_idx]
    val_start_date = unique_dates[split_idx]
    train = pooled.loc[pooled["origin_date"] <= train_cutoff_date]
    valid = pooled.loc[pooled["origin_date"] >= val_start_date]

    holdout_cal, train_oof = _purged_oof_calibration(train, feature_names, n_sessions=n_sessions, n_folds=2)
    holdout_bundle = {**_fit_structural_models(train, feature_names), **holdout_cal}
    eval_out = _evaluate_holdout(train, valid, holdout_bundle, n_sessions)
    if eval_out is None:
        raise RuntimeError("Pooled holdout evaluation produced non-finite OHLC estimates.")
    validation, summary = eval_out

    full_cal = _fit_calibration_from_oof(_append_holdout_oof(train_oof, holdout_bundle, valid, feature_names))
    deploy_bundle = {**_fit_structural_models(pooled, feature_names), **full_cal}
    deploy_bundle.update({
        "model_family": "delivery_7day_hybrid_pooled_v1",
        "n_sessions": int(n_sessions),
        "symbols_trained": sorted(pooled["symbol"].unique().tolist()),
        "training_rows": int(len(train)),
        "validation_rows": int(len(valid)),
        "validation_start": pd.Timestamp(val_start_date).date().isoformat(),
        "validation_end": pd.Timestamp(valid["origin_date"].max()).date().isoformat(),
        "validation_outcome_end": pd.Timestamp(pooled["origin_date"].max()).date().isoformat(),
        "validation": validation,
        "summary": summary,
    })
    return deploy_bundle


def forecast_with_pooled_7day_bundle(
    bundle: Mapping[str, Any],
    frame: pd.DataFrame | None,
    *,
    symbol: str = "STOCK",
    n_sessions: int | None = None,
    market_frame: pd.DataFrame | None = None,
    bars_5m: pd.DataFrame | None = None,
    context_frame: pd.DataFrame | None = None,
    fno_frame: pd.DataFrame | None = None,
    delivery_prediction: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Score one symbol's 7-day OHLC outlook using a pre-trained pooled bundle."""
    n_horizons = max(1, min(7, int(n_sessions or bundle.get("n_sessions", 7))))
    daily = normalize_delivery_daily(frame)
    if len(daily) < 60:
        return {
            "status": "INSUFFICIENT_HISTORY",
            "calculation_status": "NOT_CALCULATED",
            "data_status": "INSUFFICIENT_HISTORY",
            "forecast_status": "WITHHELD",
            "validation_status": "NOT_EVALUATED",
            "trade_eligibility": "NOT_ELIGIBLE",
            "reason": f"Need at least 60 daily OHLC rows for pooled scoring; received {len(daily)}.",
            "history_rows": int(len(daily)),
            "forecasts": [],
        }

    feats = build_delivery_feature_panel(
        daily,
        symbol=symbol,
        market_frame=market_frame,
        bars_5m=bars_5m,
        context_frame=context_frame,
        fno_frame=fno_frame,
    )
    latest_feats = feats.iloc[[-1]]
    if latest_feats["sigma_daily"].isna().any():
        return {
            "status": "INSUFFICIENT_HISTORY",
            "calculation_status": "NOT_CALCULATED",
            "data_status": "INSUFFICIENT_HISTORY",
            "forecast_status": "WITHHELD",
            "validation_status": "NOT_EVALUATED",
            "trade_eligibility": "NOT_ELIGIBLE",
            "reason": "Latest feature row lacks volatility warm-up.",
            "history_rows": int(len(daily)),
            "forecasts": [],
        }

    return _build_forecast_output(
        latest_features=latest_feats,
        latest_close=float(daily["close"].iloc[-1]),
        as_of_date=daily.index[-1].date().isoformat(),
        symbol=symbol,
        n_sessions=n_horizons,
        history_rows=int(len(daily)),
        train_rows=int(bundle.get("training_rows", 0)),
        valid_rows=int(bundle.get("validation_rows", 0)),
        validation=list(bundle.get("validation", [])),
        summary=dict(bundle.get("summary", {})),
        validation_start=str(bundle.get("validation_start", "")),
        validation_end=str(bundle.get("validation_end", "")),
        validation_outcome_end=str(bundle.get("validation_outcome_end", "")),
        deploy_bundle=bundle,
        delivery_prediction=delivery_prediction,
        pooled_bundle_used=True,
    )
