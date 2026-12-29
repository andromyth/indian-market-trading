"""Unified Delivery Swing-Trading Signal, Modeling & Walk-Forward Engine.

Implements P0/P1/P2 upgrades for Indian cash-equity delivery swing trading:
- P0: Causal open-to-open multi-day (5d/10d) & triple-barrier targets with
      Indian CNC round-trip transaction costs (~30 bps default) and
      volatility-standardized regression targets.
- P0: Dual-head ensembles (HistGradientBoosting + regularized linear) with
      move-magnitude weighting, purged OOF return shrinkage, 2-input direction
      stacker, and bounded Platt probability calibration.
- P1: Scale-free ratios (atr14_pct), trailing-smoothed delivery % (EMA5/EMA10),
      delivery-pullback & F&O interactions, per-date cross-sectional ranks,
      market breadth, and liquidity / circuit-locked bar hygiene filters.
- P1: Cost-aware Top-K cross-sectional selection with hysteresis buffering and
      asymmetric cash-equity signals (BUY / HOLD / EXIT_OR_AVOID).
- P2: Multi-fold purged & embargoed walk-forward CV with Spearman Rank IC,
      Newey-West t-stats, Brier Skill Score, net-of-cost expectancy/Sharpe,
      and market-regime breakdown.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import gc
import shutil
import subprocess
from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import balanced_accuracy_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from probability_calibration import apply_probability_calibration, fit_platt, logit, sigmoid

DEFAULT_CNC_ROUND_TRIP_COST_BPS = 30.0  # ~20 bps STT + ~10 bps brokerage/stamp/DP/slippage
SIGMA_DAILY_FLOOR = 0.005
MIN_ADV20_INR_DEFAULT = 5_000_000.0  # Rs 50 lakh daily average traded value
MIN_PRICE_INR_DEFAULT = 20.0


# ---------------------------------------------------------------------------
# P1: Scale-Free, Cross-Sectional, Smoothed-Delivery & Liquidity Hygiene
# ---------------------------------------------------------------------------

def _safe_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan)


def _date_key(frame: pd.DataFrame) -> pd.Series:
    if "date" in frame.columns:
        return pd.to_datetime(frame["date"], errors="coerce").dt.normalize()
    if "decision_timestamp" in frame.columns:
        ts = pd.to_datetime(frame["decision_timestamp"], errors="coerce", utc=True)
        return ts.dt.tz_convert("Asia/Kolkata").dt.normalize()
    raise ValueError("Panel must contain either 'date' or 'decision_timestamp'.")


def apply_liquidity_and_circuit_filter(
    panel: pd.DataFrame,
    *,
    min_adv20_inr: float = MIN_ADV20_INR_DEFAULT,
    min_price: float = MIN_PRICE_INR_DEFAULT,
    max_zero_range_streak: int = 1,
) -> pd.DataFrame:
    """Flag un-tradable microcaps and circuit-locked bars without mutating prices."""
    out = panel.copy()
    n = len(out)
    if n == 0:
        out["adv20_inr"] = pd.Series(dtype=float)
        out["ret_1d_pct"] = pd.Series(dtype=float)
        out["is_lower_circuit"] = pd.Series(dtype=bool)
        out["is_upper_circuit"] = pd.Series(dtype=bool)
        out["is_circuit_locked"] = pd.Series(dtype=bool)
        out["is_tradable_swing"] = pd.Series(dtype=bool)
        out["swing_filter_reason"] = pd.Series(dtype=object)
        return out

    # Sort before both rolling ADV and the lag. Restore even duplicate input indices.
    original_index = out.index
    out = out.reset_index(drop=True)
    if "date" in out or "decision_timestamp" in out:
        out = out.loc[_date_key(out).sort_values(kind="stable").index]

    h = _safe_numeric(out["high"]) if "high" in out.columns else pd.Series(np.nan, index=out.index)
    l = _safe_numeric(out["low"]) if "low" in out.columns else pd.Series(np.nan, index=out.index)
    c = _safe_numeric(out["close"]) if "close" in out.columns else pd.Series(np.nan, index=out.index)
    v = _safe_numeric(out["volume"]) if "volume" in out.columns else pd.Series(np.nan, index=out.index)

    # Compute 20-day average traded value in INR if not already provided
    if "adv_20d_inr" in out.columns:
        adv20 = _safe_numeric(out["adv_20d_inr"])
    elif "adv20_inr" in out.columns:
        adv20 = _safe_numeric(out["adv20_inr"])
    else:
        traded_val = c * v
        if "symbol" in out.columns:
            adv20 = traded_val.groupby(out["symbol"], sort=False, observed=True).transform(
                lambda s: s.rolling(20, min_periods=5).mean()
            )
        else:
            adv20 = traded_val.rolling(20, min_periods=5).mean()
    out["adv20_inr"] = adv20

    # Retain the legacy streak argument for callers. Every flat bar is unsafe.
    flat_bar = h.le(l).fillna(False)
    basis = _safe_numeric(out["adj_close"]) if "adj_close" in out else c
    prev = basis.groupby(out["symbol"], sort=False, observed=True).shift() if "symbol" in out else basis.shift()
    ret = (basis / prev.where(prev.gt(0)) - 1).round(10)
    out["ret_1d_pct"] = 100 * ret
    band = np.logical_or.reduce([(ret.abs() - v).abs().le(.0060000001).fillna(False).to_numpy(bool)
                                 for v in (.05, .10, .15, .20)])
    pinned_low = ((c - l) / c.where(c.gt(0))).round(10).between(0, .0025)
    pinned_high = ((h - c) / c.where(c.gt(0))).round(10).between(0, .0025)
    lower = (flat_bar & ret.le(-.045)) | (pinned_low & band & ret.lt(0)) | ret.le(-.12)
    upper = (flat_bar & ret.ge(.045)) | (pinned_high & ((band & ret.gt(0)) | ret.ge(.14))) | ret.ge(.15)
    out["is_lower_circuit"] = lower.fillna(False).astype(bool)
    out["is_upper_circuit"] = upper.fillna(False).astype(bool)
    out["is_circuit_locked"] = flat_bar | out["is_lower_circuit"] | out["is_upper_circuit"]

    low_price = c.isna() | (c < float(min_price))
    low_liq = adv20.notna() & (adv20 < float(min_adv20_inr))
    zero_vol = v.notna() & (v <= 0)

    tradable = (~out["is_circuit_locked"]) & (~low_price) & (~low_liq) & (~zero_vol)
    out["is_tradable_swing"] = tradable.astype(bool)

    reasons: list[str] = []
    for cl, down, up, lp, ll, zv in zip(
        out["is_circuit_locked"].to_numpy(),
        out["is_lower_circuit"].to_numpy(),
        out["is_upper_circuit"].to_numpy(),
        low_price.to_numpy(),
        low_liq.to_numpy(),
        zero_vol.to_numpy(),
    ):
        parts = []
        if cl:
            parts.append("CIRCUIT_LOCKED")
        if down:
            parts.append("LOWER_CIRCUIT")
        if up:
            parts.append("UPPER_CIRCUIT")
        if lp:
            parts.append("BELOW_MIN_PRICE")
        if ll:
            parts.append("BELOW_MIN_ADV20")
        if zv:
            parts.append("ZERO_VOLUME")
        reasons.append("PASS" if not parts else "|".join(parts))
    out["swing_filter_reason"] = reasons
    return out.sort_index().set_axis(original_index)


SWING_DERIVED_FEATURES: list[str] = [
    "atr14_pct",
    "sigma_daily",
    "delivery_pct_ema5",
    "delivery_pct_ema10",
    "delivery_pct_ema5_z20",
    "delivery_pullback_score",
    "fno_delivery_interaction",
    "log_adv20",
    "market_breadth_above_ma20",
    "market_breadth_above_ma50",
    "cs_rank_ret_6",
    "cs_rank_ret_24",
    "cs_rank_ret_48",
    "cs_rank_atr14_pct",
    "cs_rank_delivery_pct_ema5",
    "cs_rank_volume_ratio",
    "cs_rank_log_adv20",
]

SWING_V5_DERIVED_FEATURES: list[str] = [
    "downside_vol_ratio_20d",
    "dist_from_high_60d",
    "delivery_absorption_5d",
    "cs_rank_downside_vol_ratio",
    "cs_rank_dist_from_high_60d",
    "cs_rank_delivery_absorption_5d",
    "sector_rel_ret_6",
    "sector_rel_delivery_ema5",
]


def augment_swing_features(
    panel: pd.DataFrame, *, corporate_actions: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Add strictly causal, scale-free, smoothed-delivery & cross-sectional swing features."""
    if panel.empty:
        out = panel.copy()
        for col in SWING_DERIVED_FEATURES:
            out[col] = pd.Series(dtype=float)
        return out

    if corporate_actions is not None:
        from nse_corporate_actions_layer import adjust_swing_history
        panel = adjust_swing_history(panel, corporate_actions)
    out = panel.copy()
    out["_swing_date"] = _date_key(out)
    sort_cols = ["symbol", "_swing_date"] if "symbol" in out.columns else ["_swing_date"]
    orig_index = out.index
    out = out.sort_values(sort_cols)

    close = _safe_numeric(out["close"]) if "close" in out.columns else pd.Series(np.nan, index=out.index)
    atr14 = _safe_numeric(out["atr14"]) if "atr14" in out.columns else pd.Series(np.nan, index=out.index)
    if "atr14_pct" not in out.columns:
        out["atr14_pct"] = (atr14 / close.replace(0, np.nan)).replace([np.inf, -np.inf], np.nan)
    else:
        out["atr14_pct"] = _safe_numeric(out["atr14_pct"])

    # Volatility and drawdown use a continuous series. The price/liquidity
    # filters below still use the original quotes and traded value.
    if "adj_close" in out:
        close = _safe_numeric(out["adj_close"])

    # Volatility estimate sigma_daily (20d realized vol blended with ATR proxy, floored)
    if "sigma_daily" not in out.columns:
        if "symbol" in out.columns:
            r1 = close.groupby(out["symbol"], sort=False, observed=True).pct_change()
            rv20 = r1.groupby(out["symbol"], sort=False, observed=True).transform(
                lambda s: s.rolling(20, min_periods=5).std()
            )
        else:
            rv20 = close.pct_change().rolling(20, min_periods=5).std()
        atr_proxy = out["atr14_pct"] / np.sqrt(2.0)
        sigma = np.sqrt(0.5 * rv20.pow(2).fillna(atr_proxy.pow(2)) + 0.5 * atr_proxy.pow(2).fillna(rv20.pow(2)))
        out["sigma_daily"] = sigma.clip(lower=SIGMA_DAILY_FLOOR).fillna(0.02)
    else:
        out["sigma_daily"] = _safe_numeric(out["sigma_daily"]).clip(lower=SIGMA_DAILY_FLOOR).fillna(0.02)

    # Trailing-smoothed delivery % (EMA5, EMA10) and z-score
    deliv = _safe_numeric(out["delivery_pct"]) if "delivery_pct" in out.columns else pd.Series(np.nan, index=out.index)
    if "symbol" in out.columns:
        ema5 = deliv.groupby(out["symbol"], sort=False, observed=True).transform(lambda s: s.ewm(span=5, min_periods=2, adjust=False).mean())
        ema10 = deliv.groupby(out["symbol"], sort=False, observed=True).transform(lambda s: s.ewm(span=10, min_periods=3, adjust=False).mean())
        dp_mean20 = deliv.groupby(out["symbol"], sort=False, observed=True).transform(lambda s: s.rolling(20, min_periods=5).mean())
        dp_std20 = deliv.groupby(out["symbol"], sort=False, observed=True).transform(lambda s: s.rolling(20, min_periods=5).std())
    else:
        ema5 = deliv.ewm(span=5, min_periods=2, adjust=False).mean()
        ema10 = deliv.ewm(span=10, min_periods=3, adjust=False).mean()
        dp_mean20 = deliv.rolling(20, min_periods=5).mean()
        dp_std20 = deliv.rolling(20, min_periods=5).std()

    out["delivery_pct_ema5"] = ema5
    out["delivery_pct_ema10"] = ema10
    out["delivery_pct_ema5_z20"] = ((ema5 - dp_mean20) / dp_std20.replace(0, np.nan)).clip(-5.0, 5.0)

    # Delivery-pullback interaction (high delivery accumulation during short-term dip)
    ret6 = _safe_numeric(out["ret_6"]) if "ret_6" in out.columns else pd.Series(0.0, index=out.index)
    out["delivery_pullback_score"] = (
        out["delivery_pct_ema5_z20"].clip(-4.0, 4.0) - 0.5 * ret6.clip(-0.30, 0.30) * 10.0
    )

    # F&O vs Non-F&O delivery interaction
    fno_avail = _safe_numeric(out["fno_available"]).fillna(0.0) if "fno_available" in out.columns else pd.Series(0.0, index=out.index)
    out["fno_delivery_interaction"] = fno_avail * out["delivery_pct_ema5_z20"]

    # Log 20-day ADV
    out = apply_liquidity_and_circuit_filter(out)
    if "ca_review" in out:
        out.loc[out.ca_review, "is_tradable_swing"] = False
        reasons = out.loc[out.ca_review, "swing_filter_reason"]
        out.loc[out.ca_review, "swing_filter_reason"] = (reasons + "|CORPORATE_ACTION_REVIEW").str.removeprefix("PASS|")
    out["log_adv20"] = np.log(out["adv20_inr"].clip(lower=1.0))

    # Cross-sectional market breadth (% of universe above 20DMA / 50DMA per date)
    if "ma20_ratio" in out.columns:
        above_ma20 = (_safe_numeric(out["ma20_ratio"]) > 0).astype(float)
        above_ma20[out["ma20_ratio"].isna()] = np.nan
        out["market_breadth_above_ma20"] = above_ma20.groupby(out["_swing_date"]).transform("mean")
    else:
        out["market_breadth_above_ma20"] = np.nan

    if "ma50_ratio" in out.columns:
        above_ma50 = (_safe_numeric(out["ma50_ratio"]) > 0).astype(float)
        above_ma50[out["ma50_ratio"].isna()] = np.nan
        out["market_breadth_above_ma50"] = above_ma50.groupby(out["_swing_date"]).transform("mean")
    else:
        out["market_breadth_above_ma50"] = np.nan

    # Cross-sectional per-date percentile ranks in [0, 1]
    rank_sources = {
        "cs_rank_ret_6": "ret_6",
        "cs_rank_ret_24": "ret_24",
        "cs_rank_ret_48": "ret_48",
        "cs_rank_atr14_pct": "atr14_pct",
        "cs_rank_delivery_pct_ema5": "delivery_pct_ema5",
        "cs_rank_volume_ratio": "volume_ratio",
        "cs_rank_log_adv20": "log_adv20",
    }
    for target_col, src_col in rank_sources.items():
        if src_col in out.columns:
            vals = _safe_numeric(out[src_col])
            out[target_col] = vals.groupby(out["_swing_date"]).rank(pct=True)
        else:
            out[target_col] = np.nan

    # v5 strictly causal NSE swing features (downside semivol, 60d drawdown, delivery absorption, sector-relative)
    if "symbol" in out.columns:
        r1_v5 = close.groupby(out["symbol"], sort=False, observed=True).pct_change()
        neg_series = pd.Series(np.where(r1_v5 < 0, r1_v5.pow(2), 0.0), index=out.index)
        down_var20 = neg_series.groupby(out["symbol"], sort=False, observed=True).transform(
            lambda s: s.rolling(20, min_periods=5).mean()
        )
        high60 = close.groupby(out["symbol"], sort=False, observed=True).transform(
            lambda s: s.rolling(60, min_periods=10).max()
        )
    else:
        r1_v5 = close.pct_change()
        neg_series = pd.Series(np.where(r1_v5 < 0, r1_v5.pow(2), 0.0), index=out.index)
        down_var20 = neg_series.rolling(20, min_periods=5).mean()
        high60 = close.rolling(60, min_periods=10).max()

    down_vol20 = np.sqrt(down_var20.clip(lower=0.0))
    out["downside_vol_ratio_20d"] = (
        down_vol20 / out["sigma_daily"].clip(lower=SIGMA_DAILY_FLOOR)
    ).replace([np.inf, -np.inf], np.nan).clip(0.0, 3.0)
    out["dist_from_high_60d"] = (
        (close / high60.replace(0, np.nan)) - 1.0
    ).replace([np.inf, -np.inf], np.nan).clip(-0.80, 0.0)
    out["delivery_absorption_5d"] = (
        out["delivery_pct_ema5_z20"] / (out["atr14_pct"].clip(lower=0.005) * 20.0)
    ).replace([np.inf, -np.inf], np.nan).clip(-5.0, 5.0)

    for target_col, src_col in {
        "cs_rank_downside_vol_ratio": "downside_vol_ratio_20d",
        "cs_rank_dist_from_high_60d": "dist_from_high_60d",
        "cs_rank_delivery_absorption_5d": "delivery_absorption_5d",
    }.items():
        vals = _safe_numeric(out[src_col])
        out[target_col] = vals.groupby(out["_swing_date"]).rank(pct=True)

    sec_col = next((c for c in ("sector", "industry", "macro_sector") if c in out.columns), None)
    if sec_col is not None:
        sec_key = out[sec_col].astype(str).fillna("UNKNOWN")
        grp_keys = [out["_swing_date"], sec_key]
        out["sector_rel_ret_6"] = (ret6 - ret6.groupby(grp_keys, observed=True).transform("median")).clip(-0.50, 0.50)
        out["sector_rel_delivery_ema5"] = (
            out["delivery_pct_ema5"] - out["delivery_pct_ema5"].groupby(grp_keys, observed=True).transform("median")
        ).clip(-60.0, 60.0)
    else:
        out["sector_rel_ret_6"] = (ret6 - ret6.groupby(out["_swing_date"]).transform("median")).clip(-0.50, 0.50)
        out["sector_rel_delivery_ema5"] = (
            out["delivery_pct_ema5"] - out["delivery_pct_ema5"].groupby(out["_swing_date"]).transform("median")
        ).clip(-60.0, 60.0)

    out = out.drop(columns=["_swing_date"], errors="ignore").reindex(orig_index)
    return out


# ---------------------------------------------------------------------------
# P0: Causal Open-to-Open Multi-Day & Triple-Barrier Targets
# ---------------------------------------------------------------------------

def build_swing_targets(
    panel: pd.DataFrame,
    *,
    horizon: int = 5,
    name: str | None = None,
    round_trip_cost_bps: float = DEFAULT_CNC_ROUND_TRIP_COST_BPS,
    use_triple_barrier: bool = False,
    cross_sectional_excess: bool = True,
    pt_atr_mult: float = 2.0,
    sl_atr_mult: float = 1.5,
    max_gap_days: int = 21,
) -> pd.DataFrame:
    """Build causal open[t+1] -> open[t+1+h] swing targets net of CNC costs.

    Decision occurs after session t closes (using EOD NSE Bhavcopy/delivery).
    Entry is strictly at open[t+1]; exit is at open[t+1+h] (or intraday high/low
    barrier touch on sessions t+1 .. t+h when triple-barrier mode is enabled).
    """
    if horizon < 1:
        raise ValueError("horizon must be >= 1")
    tag = name or f"swing_{horizon}d"
    out = panel.copy()
    out["_swing_date"] = _date_key(out)
    sort_cols = ["symbol", "_swing_date"] if "symbol" in out.columns else ["_swing_date"]
    out = out.sort_values(sort_cols).reset_index(drop=True)

    open_col = "adj_open" if "adj_open" in out.columns else "open"
    high_col = "adj_high" if "adj_high" in out.columns else "high"
    low_col = "adj_low" if "adj_low" in out.columns else "low"
    close_col = "adj_close" if "adj_close" in out.columns else "close"

    cost = float(round_trip_cost_bps) / 10000.0
    n = len(out)
    fwd_o2o = np.full(n, np.nan, dtype=float)
    fwd_net = np.full(n, np.nan, dtype=float)
    target_ts = pd.Series(pd.NaT, index=out.index, dtype="datetime64[ns, UTC]")
    tb_label = np.full(n, np.nan, dtype=float)
    session_number = pd.factorize(out["_swing_date"], sort=True)[0]
    review = out["ca_review"].to_numpy(dtype=bool) if "ca_review" in out else None

    groups = out.groupby("symbol", sort=False, observed=True).indices if "symbol" in out.columns else {"_all": np.arange(n)}
    has_ts = "decision_timestamp" in out.columns
    ts_all = pd.to_datetime(out["decision_timestamp"], errors="coerce", utc=True) if has_ts else None

    for _, idxs in groups.items():
        idxs = np.asarray(idxs, dtype=int)
        m = len(idxs)
        if m <= horizon + 1:
            continue
        opens = _safe_numeric(out[open_col].iloc[idxs]).to_numpy(dtype=float)
        highs = _safe_numeric(out[high_col].iloc[idxs]).to_numpy(dtype=float) if high_col in out.columns else opens
        lows = _safe_numeric(out[low_col].iloc[idxs]).to_numpy(dtype=float) if low_col in out.columns else opens
        closes = _safe_numeric(out[close_col].iloc[idxs]).to_numpy(dtype=float) if close_col in out.columns else opens
        dates = out["_swing_date"].iloc[idxs].to_numpy()
        atr_pct = (
            _safe_numeric(out["atr14_pct"].iloc[idxs]).to_numpy(dtype=float)
            if "atr14_pct" in out.columns
            else np.full(m, 0.02, dtype=float)
        )

        # Max calendar gap across holding window to reject stale / suspended gaps
        day_gaps = np.diff(dates).astype("timedelta64[D]").astype(float)
        for i in range(0, m - horizon - 1):
            entry_idx = i + 1
            exit_idx = i + 1 + horizon
            # Missing symbol rows must not extend a five-session label, and an
            # unresolved share change cannot count as a realized price move.
            if session_number[idxs[exit_idx]] - session_number[idxs[i]] != horizon + 1:
                continue
            if review is not None and review[idxs[i:exit_idx + 1]].any():
                continue
            if np.any(day_gaps[i:exit_idx] > max_gap_days):
                continue
            entry_px = opens[entry_idx]
            exit_px = opens[exit_idx]
            if not (np.isfinite(entry_px) and np.isfinite(exit_px) and entry_px > 0 and exit_px > 0):
                continue
            gross_ret = exit_px / entry_px - 1.0
            if not np.isfinite(gross_ret) or gross_ret <= -0.99:
                continue
            row_id = idxs[i]
            fwd_o2o[row_id] = gross_ret
            fwd_net[row_id] = gross_ret - cost
            if has_ts:
                target_ts.iloc[row_id] = ts_all.iloc[idxs[exit_idx]]

            if use_triple_barrier:
                vol = atr_pct[i] if (np.isfinite(atr_pct[i]) and atr_pct[i] > 0.002) else 0.02
                pt_px = entry_px * (1.0 + pt_atr_mult * vol + cost)
                sl_px = entry_px * (1.0 - sl_atr_mult * vol)
                hit = np.nan
                for step in range(entry_idx, exit_idx):
                    hit_sl = np.isfinite(lows[step]) and lows[step] <= sl_px
                    hit_pt = np.isfinite(highs[step]) and highs[step] >= pt_px
                    # Conservative tie-break: if both hit in same bar, assume stop hit first
                    if hit_sl:
                        hit = 0.0
                        break
                    if hit_pt:
                        hit = 1.0
                        break
                if np.isnan(hit):
                    hit = 1.0 if (gross_ret - cost) > 0.0 else 0.0
                tb_label[row_id] = hit

    out[f"target_return_{tag}"] = fwd_o2o
    out[f"target_net_return_{tag}"] = fwd_net
    if "sigma_daily" in out.columns:
        sigma = _safe_numeric(out["sigma_daily"]).clip(lower=SIGMA_DAILY_FLOOR).fillna(0.02).to_numpy(dtype=float)
    else:
        sigma = np.full(n, 0.02, dtype=float)

    # Cross-sectional excess return isolates stock-selection alpha from broad market beta
    use_cs = bool(cross_sectional_excess) and ("symbol" in out.columns) and (out["symbol"].nunique() >= 3)
    if use_cs:
        cs_med = out.groupby("_swing_date")[f"target_return_{tag}"].transform("median").to_numpy(dtype=float)
        excess = np.where(np.isfinite(fwd_o2o) & np.isfinite(cs_med), fwd_o2o - cs_med, np.nan)
        out[f"target_excess_return_{tag}"] = excess
        model_ret = excess
    else:
        out[f"target_excess_return_{tag}"] = fwd_net
        model_ret = fwd_net

    out[f"target_z_return_{tag}"] = np.clip(model_ret / (sigma * np.sqrt(float(horizon))), -5.0, 5.0)
    if use_triple_barrier:
        out[f"target_up_{tag}"] = np.where(np.isfinite(tb_label), tb_label, np.nan)
    else:
        out[f"target_up_{tag}"] = np.where(np.isfinite(model_ret), (model_ret > 0.0).astype(float), np.nan)
    if has_ts:
        out["_target_timestamp"] = target_ts

    out = out.drop(columns=["_swing_date"], errors="ignore")
    return out.dropna(subset=[f"target_return_{tag}", f"target_up_{tag}"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# P0: Dual-Head Swing Estimators + OOF Stacker + Platt Calibration
# ---------------------------------------------------------------------------

def _sanitize_feature_frame(X: pd.DataFrame | np.ndarray, columns: list[str] | None = None) -> pd.DataFrame:
    if isinstance(X, pd.DataFrame):
        df = X.reindex(columns=columns) if columns is not None else X.copy()
    else:
        arr = np.asarray(X, dtype=np.float32)
        cols = columns if columns is not None else [f"f_{i}" for i in range(arr.shape[1])]
        df = pd.DataFrame(arr, columns=cols)
    out_cols: dict[str, np.ndarray] = {}
    for c in df.columns:
        s = pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=np.float32, copy=False)
        if not np.isfinite(s).all():
            s = np.where(np.isfinite(s), s, np.nan).astype(np.float32, copy=False)
        out_cols[c] = s
    return pd.DataFrame(out_cols, index=df.index)


def _compute_move_weights(z_returns: np.ndarray | None, n_rows: int) -> np.ndarray:
    if z_returns is None:
        return np.ones(n_rows, dtype=float)
    z_abs = np.abs(np.asarray(z_returns, dtype=float).reshape(-1))
    finite = z_abs[np.isfinite(z_abs)]
    if finite.size == 0:
        return np.ones(n_rows, dtype=float)
    med = max(float(np.median(finite)), 1e-4)
    w = np.clip(z_abs / med, 0.25, 4.0)
    return np.where(np.isfinite(w), w, 1.0)


def _compute_recency_decay_weights(dates: pd.Series | np.ndarray | None, half_life_days: float | None) -> np.ndarray | None:
    if dates is None or half_life_days is None or float(half_life_days) <= 0:
        return None
    d_ser = pd.to_datetime(pd.Series(dates).reset_index(drop=True), errors="coerce").dt.normalize()
    max_dt = d_ser.max()
    if pd.isna(max_dt):
        return np.ones(len(d_ser), dtype=float)
    age_days = (max_dt - d_ser).dt.days.fillna(0).clip(lower=0).to_numpy(dtype=float)
    w = np.power(0.5, age_days / float(half_life_days))
    mean_w = float(np.mean(w))
    return (w / mean_w) if mean_w > 0 else np.ones(len(d_ser), dtype=float)


def _clip_5(X: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(X, dtype=np.float32), -5.0, 5.0)


def _hgb_safe_matrix(X_df: pd.DataFrame, fill_medians: pd.Series) -> pd.DataFrame:
    """Ensure no column is 100% NaN (prevents sklearn>=1.8 binning crash on empty columns)."""
    filled = X_df.copy()
    for col in filled.columns:
        if filled[col].isna().all():
            med = fill_medians.get(col, 0.0)
            filled[col] = 0.0 if not np.isfinite(med) else float(med)
    return filled


@lru_cache(maxsize=1)
def _cuda_available() -> bool:
    """Return True when an NVIDIA CUDA GPU is accessible on this host."""
    nvidia_smi = shutil.which("nvidia-smi")
    if not nvidia_smi:
        return False
    try:
        res = subprocess.run(
            [nvidia_smi, "-L"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=3,
            check=False,
        )
        return res.returncode == 0
    except Exception:
        return False


def _xgboost_available() -> bool:
    try:
        import xgboost  # noqa: F401
        return True
    except Exception:
        return False


def _resolve_tree_backend(tree_backend: str = "auto") -> str:
    """Resolve requested tree backend ('auto', 'xgb_gpu', 'xgb_cpu', 'hgb') with safe fallback."""
    mode = str(tree_backend or "auto").strip().lower()
    if mode not in {"auto", "xgb_gpu", "xgb_cpu", "hgb"}:
        raise ValueError(f"Unsupported tree_backend={tree_backend!r}; expected one of auto, xgb_gpu, xgb_cpu, hgb.")
    if mode == "hgb":
        return "hgb"
    has_xgb = _xgboost_available()
    has_cuda = _cuda_available() if has_xgb else False
    if mode == "auto":
        return "xgb_gpu" if (has_xgb and has_cuda) else "hgb"
    if mode == "xgb_gpu":
        if has_xgb and has_cuda:
            return "xgb_gpu"
        return "xgb_cpu" if has_xgb else "hgb"
    return "xgb_cpu" if has_xgb else "hgb"


def _build_xgb_tree(task: str, *, n_rows: int, device: str, random_state: int):
    import xgboost as xgb

    common = dict(
        tree_method="hist",
        device=device,
        max_bin=256,
        n_estimators=220 if n_rows >= 2000 else 120,
        learning_rate=0.035,
        max_depth=5,
        max_leaves=15,
        grow_policy="lossguide",
        min_child_weight=max(10, min(150, n_rows // 60)),
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=6.0,
        random_state=random_state,
        verbosity=0,
    )
    if task == "cls":
        return xgb.XGBClassifier(objective="binary:logistic", eval_metric="logloss", **common)
    return xgb.XGBRegressor(objective="reg:squarederror", **common)


class DualHeadSwingClassifier(BaseEstimator, ClassifierMixin):
    """Blends GBDT (XGBoost GPU/CPU or HistGradientBoosting) + scaled LogisticRegression."""

    def __init__(self, hgb_weight: float = 0.60, random_state: int = 42, tree_backend: str = "auto"):
        self.hgb_weight = float(hgb_weight)
        self.random_state = int(random_state)
        self.tree_backend = str(tree_backend)

    def _make_hgb(self, n: int) -> HistGradientBoostingClassifier:
        return HistGradientBoostingClassifier(
            learning_rate=0.035,
            max_iter=140 if n >= 2000 else 90,
            max_leaf_nodes=15,
            min_samples_leaf=max(10, min(150, n // 60)),
            l2_regularization=6.0,
            early_stopping=False,
            random_state=self.random_state,
        )

    def fit(self, X: pd.DataFrame | np.ndarray, y: Iterable[int], sample_weight: np.ndarray | None = None):
        X_df = _sanitize_feature_frame(X)
        y_arr = np.asarray(list(y), dtype=int).reshape(-1)
        self.feature_names_in_ = np.asarray(list(X_df.columns), dtype=object)
        self.n_features_in_ = int(X_df.shape[1])
        self.classes_ = np.array([0, 1], dtype=int)
        self.medians_ = X_df.median(numeric_only=True).fillna(0.0)

        n = len(X_df)
        sw = np.asarray(sample_weight, dtype=float).reshape(-1) if sample_weight is not None else None
        resolved = _resolve_tree_backend(self.tree_backend)

        self.linear_ = Pipeline([
            ("imputer", SimpleImputer(strategy="median", add_indicator=False, keep_empty_features=True)),
            ("scale", StandardScaler()),
            ("clip", FunctionTransformer(_clip_5)),
            ("model", LogisticRegression(C=0.3, solver="lbfgs", max_iter=2000, random_state=self.random_state)),
        ])
        if sw is not None:
            self.linear_.fit(X_df, y_arr, model__sample_weight=sw)
        else:
            self.linear_.fit(X_df, y_arr)

        fitted_tree = False
        if resolved in {"xgb_gpu", "xgb_cpu"}:
            try:
                device = "cuda" if resolved == "xgb_gpu" else "cpu"
                self.hgb_ = _build_xgb_tree("cls", n_rows=n, device=device, random_state=self.random_state)
                X_xgb = X_df.to_numpy(dtype=np.float32, copy=False)
                if sw is not None:
                    self.hgb_.fit(X_xgb, y_arr, sample_weight=sw)
                else:
                    self.hgb_.fit(X_xgb, y_arr)
                self.active_tree_backend_ = resolved
                fitted_tree = True
            except Exception:
                fitted_tree = False

        if not fitted_tree:
            self.hgb_ = self._make_hgb(n)
            X_hgb = _hgb_safe_matrix(X_df, self.medians_)
            if sw is not None:
                self.hgb_.fit(X_hgb, y_arr, sample_weight=sw)
            else:
                self.hgb_.fit(X_hgb, y_arr)
            self.active_tree_backend_ = "hgb"
        return self

    def predict_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        X_df = _sanitize_feature_frame(X, columns=list(self.feature_names_in_))
        if getattr(self, "active_tree_backend_", "hgb").startswith("xgb"):
            p_hgb = self.hgb_.predict_proba(X_df.to_numpy(dtype=np.float32, copy=False))[:, 1]
        else:
            X_hgb = _hgb_safe_matrix(X_df, self.medians_)
            p_hgb = self.hgb_.predict_proba(X_hgb)[:, 1]
        p_lin = self.linear_.predict_proba(X_df)[:, 1]
        p = np.clip(self.hgb_weight * p_hgb + (1.0 - self.hgb_weight) * p_lin, 1e-6, 1.0 - 1e-6)
        return np.column_stack([1.0 - p, p])

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


class DualHeadSwingRegressor(BaseEstimator, RegressorMixin):
    """Blends GBDT (XGBoost GPU/CPU or HistGradientBoosting) + scaled Ridge on volatility-scaled returns."""

    def __init__(self, hgb_weight: float = 0.60, random_state: int = 42, tree_backend: str = "auto"):
        self.hgb_weight = float(hgb_weight)
        self.random_state = int(random_state)
        self.tree_backend = str(tree_backend)

    def _make_hgb(self, n: int) -> HistGradientBoostingRegressor:
        return HistGradientBoostingRegressor(
            loss="squared_error",
            learning_rate=0.035,
            max_iter=150 if n >= 2000 else 90,
            max_leaf_nodes=15,
            min_samples_leaf=max(10, min(150, n // 60)),
            l2_regularization=6.0,
            early_stopping=False,
            random_state=self.random_state,
        )

    def fit(self, X: pd.DataFrame | np.ndarray, y: Iterable[float], sample_weight: np.ndarray | None = None):
        X_df = _sanitize_feature_frame(X)
        y_arr = np.asarray(list(y), dtype=float).reshape(-1)
        self.feature_names_in_ = np.asarray(list(X_df.columns), dtype=object)
        self.n_features_in_ = int(X_df.shape[1])
        self.medians_ = X_df.median(numeric_only=True).fillna(0.0)

        n = len(X_df)
        sw = np.asarray(sample_weight, dtype=float).reshape(-1) if sample_weight is not None else None
        resolved = _resolve_tree_backend(self.tree_backend)

        self.linear_ = Pipeline([
            ("imputer", SimpleImputer(strategy="median", add_indicator=False, keep_empty_features=True)),
            ("scale", StandardScaler()),
            ("clip", FunctionTransformer(_clip_5)),
            ("model", Ridge(alpha=50.0, solver="lsqr")),
        ])
        if sw is not None:
            self.linear_.fit(X_df, y_arr, model__sample_weight=sw)
        else:
            self.linear_.fit(X_df, y_arr)

        fitted_tree = False
        if resolved in {"xgb_gpu", "xgb_cpu"}:
            try:
                device = "cuda" if resolved == "xgb_gpu" else "cpu"
                self.hgb_ = _build_xgb_tree("reg", n_rows=n, device=device, random_state=self.random_state)
                X_xgb = X_df.to_numpy(dtype=np.float32, copy=False)
                if sw is not None:
                    self.hgb_.fit(X_xgb, y_arr, sample_weight=sw)
                else:
                    self.hgb_.fit(X_xgb, y_arr)
                self.active_tree_backend_ = resolved
                fitted_tree = True
            except Exception:
                fitted_tree = False

        if not fitted_tree:
            self.hgb_ = self._make_hgb(n)
            X_hgb = _hgb_safe_matrix(X_df, self.medians_)
            if sw is not None:
                self.hgb_.fit(X_hgb, y_arr, sample_weight=sw)
            else:
                self.hgb_.fit(X_hgb, y_arr)
            self.active_tree_backend_ = "hgb"
        return self

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        X_df = _sanitize_feature_frame(X, columns=list(self.feature_names_in_))
        if getattr(self, "active_tree_backend_", "hgb").startswith("xgb"):
            pred_tree = self.hgb_.predict(X_df.to_numpy(dtype=np.float32, copy=False))
        else:
            X_hgb = _hgb_safe_matrix(X_df, self.medians_)
            pred_tree = self.hgb_.predict(X_hgb)
        return self.hgb_weight * pred_tree + (1.0 - self.hgb_weight) * self.linear_.predict(X_df)


class SwingDateRanker(BaseEstimator):
    """Date-grouped learning-to-rank head (XGBRanker NDCG on GPU/CPU with HGB fallback)."""

    def __init__(self, random_state: int = 42, tree_backend: str = "auto"):
        self.random_state = int(random_state)
        self.tree_backend = str(tree_backend)

    def fit(
        self,
        X: pd.DataFrame | np.ndarray,
        y_z: Iterable[float],
        dates: pd.Series | np.ndarray,
        sample_weight: np.ndarray | None = None,
    ):
        X_df = _sanitize_feature_frame(X)
        y_arr = np.nan_to_num(np.asarray(list(y_z), dtype=float), nan=0.0, posinf=4.0, neginf=-4.0)
        d_ser = pd.to_datetime(pd.Series(dates).reset_index(drop=True), errors="coerce").dt.normalize()
        self.feature_names_in_ = np.asarray(list(X_df.columns), dtype=object)
        self.n_features_in_ = int(X_df.shape[1])
        self.fill_medians_ = X_df.median(numeric_only=True).fillna(0.0)
        X_hgb = _hgb_safe_matrix(X_df, self.fill_medians_)

        # Per-date integer quintile relevance labels (0..4) for stable NDCG across XGBoost versions
        pct_rank = pd.Series(y_arr).groupby(d_ser, sort=False).rank(pct=True).fillna(0.5).to_numpy(dtype=float)
        rel_labels = np.clip(np.floor(pct_rank * 5.0), 0, 4).astype(np.int32)

        backend = _resolve_tree_backend(self.tree_backend)
        self.active_tree_backend_ = backend
        n = len(X_df)

        if backend in ("xgb_gpu", "xgb_cpu"):
            import xgboost as xgb

            order = np.argsort(d_ser.astype("int64").to_numpy(), kind="mergesort")
            X_ord = X_hgb.iloc[order]
            rel_ord = rel_labels[order]
            d_ord = d_ser.iloc[order]
            _, group_counts = np.unique(d_ord.astype("int64").to_numpy(), return_counts=True)
            grp_weights = None
            if sample_weight is not None:
                sw_ord = np.asarray(sample_weight, dtype=float)[order]
                sw_s = pd.Series(sw_ord)
                grp_weights = sw_s.groupby(d_ord.values, sort=False).mean().to_numpy(dtype=float)

            self.ranker_ = xgb.XGBRanker(
                objective="rank:ndcg",
                tree_method="hist",
                device="cuda" if backend == "xgb_gpu" else "cpu",
                max_bin=256,
                n_estimators=200 if n >= 2000 else 100,
                learning_rate=0.04,
                max_depth=5,
                max_leaves=15,
                grow_policy="lossguide",
                min_child_weight=max(10, min(120, n // 80)),
                subsample=0.8,
                colsample_bytree=0.8,
                reg_lambda=6.0,
                random_state=self.random_state,
                verbosity=0,
            )
            fit_kw: dict[str, Any] = {"group": group_counts}
            if grp_weights is not None and len(grp_weights) == len(group_counts):
                fit_kw["sample_weight"] = grp_weights
            self.ranker_.fit(X_ord, rel_ord, **fit_kw)
        else:
            self.ranker_ = HistGradientBoostingRegressor(
                max_iter=180 if n >= 2000 else 90,
                learning_rate=0.04,
                max_depth=5,
                max_leaf_nodes=15,
                min_samples_leaf=max(10, min(120, n // 80)),
                l2_regularization=6.0,
                random_state=self.random_state,
            )
            self.ranker_.fit(X_hgb, rel_labels.astype(float), sample_weight=sample_weight)

        tr_preds = np.asarray(self.ranker_.predict(X_hgb), dtype=float)
        self.pred_mean_ = float(np.nanmean(tr_preds)) if tr_preds.size else 0.0
        std_v = float(np.nanstd(tr_preds)) if tr_preds.size else 1.0
        self.pred_std_ = std_v if std_v > 1e-9 else 1.0
        return self

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        X_df = _sanitize_feature_frame(X, columns=list(self.feature_names_in_))
        X_hgb = _hgb_safe_matrix(X_df, self.fill_medians_)
        raw = np.asarray(self.ranker_.predict(X_hgb), dtype=float)
        return np.clip((raw - self.pred_mean_) / self.pred_std_, -4.0, 4.0)


class CalibratedStackedSwingEnsemble(BaseEstimator):
    """Dual-head classifier + regressor coupled via OOF shrinkage, 2-input stacker & Platt calibration."""

    def __init__(
        self,
        *,
        horizon: int = 5,
        hgb_weight: float = 0.60,
        oof_folds: int = 3,
        random_state: int = 42,
        tree_backend: str = "auto",
        use_ranker: bool = False,
        ranker_weight: float = 0.35,
        recency_half_life_days: float | None = None,
    ):
        self.horizon = int(horizon)
        self.hgb_weight = float(hgb_weight)
        self.oof_folds = int(oof_folds)
        self.random_state = int(random_state)
        self.tree_backend = str(tree_backend)
        self.use_ranker = bool(use_ranker)
        self.ranker_weight = float(np.clip(ranker_weight, 0.0, 0.85))
        self.recency_half_life_days = recency_half_life_days

    def fit(
        self,
        X: pd.DataFrame,
        y_up: np.ndarray,
        y_z: np.ndarray,
        *,
        dates: pd.Series | np.ndarray,
    ):
        X_df = _sanitize_feature_frame(X)
        y_cls = np.asarray(y_up, dtype=int).reshape(-1)
        y_reg = np.asarray(y_z, dtype=float).reshape(-1)
        d_series = pd.to_datetime(pd.Series(dates).reset_index(drop=True), errors="coerce").dt.normalize()
        unique_dates = np.sort(d_series.dropna().unique())

        self.feature_names_in_ = np.asarray(list(X_df.columns), dtype=object)
        self.n_features_in_ = int(X_df.shape[1])

        # Purged expanding OOF predictions for shrinkage + stacker + Platt calibration
        oof_p: list[np.ndarray] = []
        oof_z: list[np.ndarray] = []
        oof_y: list[np.ndarray] = []
        oof_zt: list[np.ndarray] = []

        embargo = self.horizon + 1
        n_dates = len(unique_dates)
        if n_dates >= max(20, embargo * 2 + 10) and self.oof_folds >= 2:
            val_span = max(5, int((n_dates * 0.45) // self.oof_folds))
            start_val = n_dates - val_span * self.oof_folds
            for fold in range(self.oof_folds):
                v_start_idx = start_val + fold * val_span
                v_end_idx = min(n_dates, v_start_idx + val_span)
                t_end_idx = v_start_idx - embargo
                if t_end_idx < 10 or v_end_idx <= v_start_idx:
                    continue
                tr_dates = set(unique_dates[:t_end_idx])
                va_dates = set(unique_dates[v_start_idx:v_end_idx])
                tr_mask = d_series.isin(tr_dates).to_numpy()
                va_mask = d_series.isin(va_dates).to_numpy()
                if tr_mask.sum() < 40 or va_mask.sum() < 10 or np.unique(y_cls[tr_mask]).size < 2:
                    continue
                sw_tr = _compute_move_weights(y_reg[tr_mask], int(tr_mask.sum()))
                rw_tr = _compute_recency_decay_weights(d_series.iloc[tr_mask], self.recency_half_life_days)
                if rw_tr is not None:
                    sw_tr = sw_tr * rw_tr
                    sw_tr = sw_tr / max(float(np.mean(sw_tr)), 1e-9)
                c_fold = DualHeadSwingClassifier(
                    hgb_weight=self.hgb_weight, random_state=self.random_state + fold, tree_backend=self.tree_backend
                )
                r_fold = DualHeadSwingRegressor(
                    hgb_weight=self.hgb_weight, random_state=self.random_state + fold, tree_backend=self.tree_backend
                )
                c_fold.fit(X_df.iloc[tr_mask], y_cls[tr_mask], sample_weight=sw_tr)
                r_fold.fit(X_df.iloc[tr_mask], y_reg[tr_mask], sample_weight=rw_tr)
                oof_p.append(c_fold.predict_proba(X_df.iloc[va_mask])[:, 1])
                oof_z.append(r_fold.predict(X_df.iloc[va_mask]))
                oof_y.append(y_cls[va_mask])
                oof_zt.append(y_reg[va_mask])
                del c_fold, r_fold
                gc.collect()

        self.z_shrinkage_ = 1.0
        self.stacker_: dict[str, float] | None = None
        self.platt_spec_: dict[str, Any] | None = None
        self.oof_rows_ = 0

        if oof_p:
            p_all = np.concatenate(oof_p)
            z_all = np.concatenate(oof_z)
            y_all = np.concatenate(oof_y)
            zt_all = np.concatenate(oof_zt)
            self.oof_rows_ = int(p_all.size)

            # 1. Scalar OOF slope shrinkage on predicted z-return
            denom = float(np.sum(z_all ** 2))
            if denom > 1e-12:
                self.z_shrinkage_ = float(np.clip(np.sum(z_all * np.clip(zt_all, -4.0, 4.0)) / denom, 0.10, 1.25))
            z_shrunk = z_all * self.z_shrinkage_

            # 2. Two-input OOF logistic stacker tying logit(p_cls) + z_shrunk
            if p_all.size >= 60 and np.unique(y_all).size == 2:
                X_stack = np.column_stack([logit(p_all), np.clip(z_shrunk, -4.0, 4.0)])
                lr_stack = LogisticRegression(C=1.0, max_iter=1000)
                lr_stack.fit(X_stack, y_all)
                self.stacker_ = {
                    "w_logit": float(lr_stack.coef_[0, 0]),
                    "w_z": float(lr_stack.coef_[0, 1]),
                    "intercept": float(lr_stack.intercept_[0]),
                }
                p_stacked = sigmoid(
                    self.stacker_["intercept"]
                    + self.stacker_["w_logit"] * logit(p_all)
                    + self.stacker_["w_z"] * np.clip(z_shrunk, -4.0, 4.0)
                )
            else:
                p_stacked = p_all

            # 3. Bounded OOF Platt calibration
            self.platt_spec_ = fit_platt(p_stacked, y_all, min_rows=50)

        # Final fit on full training set (+ optional v5 date ranker & recency decay)
        sw_full = _compute_move_weights(y_reg, len(X_df))
        rw_full = _compute_recency_decay_weights(d_series, self.recency_half_life_days)
        if rw_full is not None:
            sw_full = sw_full * rw_full
            sw_full = sw_full / max(float(np.mean(sw_full)), 1e-9)
        self.classifier_ = DualHeadSwingClassifier(
            hgb_weight=self.hgb_weight, random_state=self.random_state, tree_backend=self.tree_backend
        )
        self.regressor_ = DualHeadSwingRegressor(
            hgb_weight=self.hgb_weight, random_state=self.random_state, tree_backend=self.tree_backend
        )
        self.classifier_.fit(X_df, y_cls, sample_weight=sw_full)
        self.regressor_.fit(X_df, y_reg, sample_weight=rw_full)
        self.ranker_ = None
        if self.use_ranker:
            self.ranker_ = SwingDateRanker(random_state=self.random_state, tree_backend=self.tree_backend)
            self.ranker_.fit(X_df, y_reg, dates=d_series, sample_weight=rw_full)
        self.active_tree_backend_ = self.classifier_.active_tree_backend_
        return self

    def predict_rank_score(self, X: pd.DataFrame | np.ndarray) -> np.ndarray | None:
        if getattr(self, "ranker_", None) is None:
            return None
        return self.ranker_.predict(X)

    def predict_z(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        X_df = _sanitize_feature_frame(X, columns=list(self.feature_names_in_))
        return self.regressor_.predict(X_df) * self.z_shrinkage_

    def predict_return(self, X: pd.DataFrame | np.ndarray, sigma_daily: np.ndarray | float = 0.02) -> np.ndarray:
        z_hat = self.predict_z(X)
        sig = np.clip(np.asarray(sigma_daily, dtype=float), SIGMA_DAILY_FLOOR, 0.20)
        return z_hat * sig * np.sqrt(float(self.horizon))

    def predict_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        X_df = _sanitize_feature_frame(X, columns=list(self.feature_names_in_))
        p_raw = self.classifier_.predict_proba(X_df)[:, 1]
        z_hat = self.predict_z(X_df)
        if self.stacker_ is not None:
            p_stacked = sigmoid(
                self.stacker_["intercept"]
                + self.stacker_["w_logit"] * logit(p_raw)
                + self.stacker_["w_z"] * np.clip(z_hat, -4.0, 4.0)
            )
        else:
            p_stacked = p_raw
        p_cal = apply_probability_calibration(p_stacked, self.platt_spec_) if self.platt_spec_ else p_stacked
        p_cal = np.clip(p_cal, 0.02, 0.98)
        return np.column_stack([1.0 - p_cal, p_cal])


# ---------------------------------------------------------------------------
# P1: Cost-Aware Top-K + Hysteresis & Asymmetric Cash-Delivery Signals
# ---------------------------------------------------------------------------

def select_swing_signals_with_hysteresis(
    scores: pd.DataFrame,
    *,
    score_col: str = "swing_score",
    prob_col: str = "probability_up",
    expected_return_col: str = "predicted_return",
    symbol_col: str = "symbol",
    fno_col: str = "fno_available",
    tradable_col: str = "is_tradable_swing",
    current_holdings: Iterable[str] = (),
    entry_top_quantile: float = 0.10,
    exit_top_quantile: float = 0.30,
    min_buy_prob: float = 0.55,
    max_sell_prob: float = 0.42,
    min_expected_return: float = 0.015,
    allow_fno_short: bool = False,
) -> pd.DataFrame:
    """Assign asymmetric Indian cash-delivery swing signals with Top-K hysteresis.

    - Non-tradable (circuit-locked / low ADV) rows -> DATA_INSUFFICIENT.
    - Existing holdings stay HOLD while rank stays inside exit_top_quantile and
      probability/return remain healthy; otherwise EXIT_OR_AVOID.
    - New entries require rank inside entry_top_quantile, calibrated prob >= min_buy_prob,
      and expected return > min_expected_return (net of CNC costs).
    - Non-F&O bearish names emit EXIT_OR_AVOID (never overnight CNC short SELL).
    """
    out = scores.copy()
    if out.empty:
        out["cs_score_rank_pct"] = pd.Series(dtype=float)
        out["swing_signal"] = pd.Series(dtype=object)
        return out

    held_set = {str(s).strip().upper() for s in current_holdings}
    s_vals = _safe_numeric(out[score_col]) if score_col in out.columns else _safe_numeric(out[prob_col])
    p_vals = _safe_numeric(out[prob_col])
    r_vals = _safe_numeric(out[expected_return_col])
    tradable = (
        out[tradable_col].astype(bool).to_numpy()
        if tradable_col in out.columns
        else np.ones(len(out), dtype=bool)
    )
    is_fno = (
        (_safe_numeric(out[fno_col]).fillna(0.0) >= 1.0).to_numpy()
        if fno_col in out.columns
        else np.zeros(len(out), dtype=bool)
    )

    # Rank only tradable rows in descending score order (rank_pct in (0, 1], smaller = better)
    rank_pct = pd.Series(np.nan, index=out.index, dtype=float)
    valid_mask = tradable & s_vals.notna().to_numpy()
    if valid_mask.any():
        rank_pct.loc[valid_mask] = s_vals.loc[valid_mask].rank(ascending=False, pct=True)
    out["cs_score_rank_pct"] = rank_pct

    signals: list[str] = []
    symbols = out[symbol_col].astype(str).str.strip().str.upper().to_numpy() if symbol_col in out.columns else np.array([""] * len(out))
    for i in range(len(out)):
        if not tradable[i] or not np.isfinite(p_vals.iloc[i]) or not np.isfinite(r_vals.iloc[i]):
            signals.append("DATA_INSUFFICIENT")
            continue
        sym = symbols[i]
        rp = float(rank_pct.iloc[i]) if np.isfinite(rank_pct.iloc[i]) else 1.0
        p = float(p_vals.iloc[i])
        r = float(r_vals.iloc[i])
        in_book = sym in held_set

        if in_book:
            if rp <= float(exit_top_quantile) and p >= 0.48 and r >= 0.0:
                signals.append("HOLD")
            else:
                signals.append("EXIT_OR_AVOID")
        else:
            if rp <= float(entry_top_quantile) and p >= float(min_buy_prob) and r > float(min_expected_return):
                signals.append("BUY")
            elif p <= float(max_sell_prob) and r < -float(min_expected_return):
                signals.append("SELL" if (allow_fno_short and is_fno[i]) else "EXIT_OR_AVOID")
            else:
                signals.append("HOLD")

    out["swing_signal"] = signals
    return out


# ---------------------------------------------------------------------------
# P2: Multi-Fold Purged Walk-Forward CV with Regime Breakdown & Newey-West IC
# ---------------------------------------------------------------------------

def newey_west_tstat(series: Iterable[float], max_lag: int) -> float | None:
    arr = np.asarray(list(series), dtype=float)
    arr = arr[np.isfinite(arr)]
    n = arr.size
    if n < 5:
        return None
    mean = float(np.mean(arr))
    centered = arr - mean
    gamma0 = float(np.dot(centered, centered) / n)
    var = gamma0
    lag_cap = min(max(1, int(max_lag)), n - 1)
    for lag in range(1, lag_cap + 1):
        weight = 1.0 - lag / (lag_cap + 1.0)
        cov = float(np.dot(centered[lag:], centered[:-lag]) / n)
        var += 2.0 * weight * cov
    if var <= 1e-18:
        return None
    return float(mean / np.sqrt(var / n))


def _daily_spearman_ic(df: pd.DataFrame, score_col: str, ret_col: str, date_col: str = "_wf_date") -> pd.Series:
    ics = []
    dates = []
    for dt, grp in df.groupby(date_col, sort=True):
        sub = grp[[score_col, ret_col]].dropna()
        if len(sub) < 5 or sub[score_col].nunique() < 2 or sub[ret_col].nunique() < 2:
            continue
        ic = sub[score_col].rank().corr(sub[ret_col].rank())
        if np.isfinite(ic):
            ics.append(float(ic))
            dates.append(dt)
    return pd.Series(ics, index=dates, dtype=float)


def _classify_market_regime(frame: pd.DataFrame) -> pd.Series:
    """Tag each row as STRESS, BULL, or NEUTRAL from strictly PIT market context."""
    stress = _safe_numeric(frame["market_stress_proxy"]) if "market_stress_proxy" in frame.columns else pd.Series(0.0, index=frame.index)
    mret = _safe_numeric(frame["market_ret_6"]) if "market_ret_6" in frame.columns else pd.Series(0.0, index=frame.index)
    regime = np.where(
        (stress >= 1.5) | (mret <= -0.025),
        "STRESS",
        np.where(mret >= 0.015, "BULL", "NEUTRAL"),
    )
    return pd.Series(regime, index=frame.index, dtype=object)


def simulate_topk_hysteresis_portfolio(
    oos: pd.DataFrame,
    *,
    ret_col: str,
    horizon: int,
    round_trip_cost_bps: float = DEFAULT_CNC_ROUND_TRIP_COST_BPS,
    entry_top_quantile: float = 0.05,
    exit_top_quantile: float = 0.25,
    max_positions: int | None = None,
    weighting: str = "inv_vol",
    date_col: str = "_wf_date",
    score_col: str = "swing_score",
    score_ema_span: int | None = None,
    sector_col: str | None = None,
    max_per_sector: int | None = None,
    breadth_regime_scaling: bool = False,
) -> dict[str, Any]:
    """Simulate a non-overlapping Top-K hysteresis portfolio with optional cap, smoothing, sector cap & regime scaling."""
    cost_rate = float(round_trip_cost_bps) / 10000.0
    sim_df = oos
    eff_score_col = score_col
    if score_ema_span is not None and int(score_ema_span) >= 2 and "symbol" in oos.columns:
        sim_df = oos.sort_values(["symbol", date_col]).copy()
        eff_score_col = "_sim_smooth_score"
        sim_df[eff_score_col] = sim_df.groupby("symbol", sort=False, observed=True)[score_col].transform(
            lambda s: s.ewm(span=int(score_ema_span), min_periods=1, adjust=False).mean()
        )

    eff_sec_col = sector_col if (sector_col and sector_col in sim_df.columns) else next(
        (c for c in ("sector", "industry", "macro_sector") if c in sim_df.columns), None
    )
    reb_dates = np.sort(sim_df[date_col].unique())[::max(1, int(horizon))]
    held: set[str] = set()
    period_net_returns: list[float] = []
    period_alpha_returns: list[float] = []
    turnovers: list[float] = []
    pos_counts: list[int] = []
    exposures: list[float] = []

    use_inv_vol = str(weighting).strip().lower() == "inv_vol" and ("sigma_daily" in sim_df.columns)

    for dt in reb_dates:
        day = sim_df[sim_df[date_col] == dt]
        if day.empty or "symbol" not in day.columns:
            continue
        day = day.sort_values(eff_score_col, ascending=False).reset_index(drop=True)
        n_day = len(day)
        k_enter = max(1, int(np.ceil(n_day * float(entry_top_quantile))))
        if max_positions is not None:
            k_enter = min(k_enter, max(1, int(max_positions)))
        k_exit = max(k_enter, int(np.ceil(n_day * float(exit_top_quantile))))
        if max_positions is not None:
            k_exit = min(k_exit, max(k_enter, int(max_positions) * 3))

        syms = day["symbol"].astype(str).tolist()
        sym_to_sec: dict[str, str] = {}
        if eff_sec_col is not None and max_per_sector is not None and int(max_per_sector) > 0:
            sym_to_sec = dict(zip(syms, day[eff_sec_col].astype(str).fillna("UNKNOWN").tolist()))

        top_exit_syms = set(syms[:k_exit])
        kept = [s for s in held if s in top_exit_syms]
        new_book: list[str] = []
        sec_counts: dict[str, int] = {}
        for s in kept:
            if sym_to_sec:
                sec = sym_to_sec.get(s, "UNKNOWN")
                if sec_counts.get(sec, 0) >= int(max_per_sector):
                    continue
                sec_counts[sec] = sec_counts.get(sec, 0) + 1
            new_book.append(s)
        for s in syms:
            if len(new_book) >= k_enter:
                break
            if s in new_book:
                continue
            if sym_to_sec:
                sec = sym_to_sec.get(s, "UNKNOWN")
                if sec_counts.get(sec, 0) >= int(max_per_sector):
                    continue
                sec_counts[sec] = sec_counts.get(sec, 0) + 1
            new_book.append(s)
        new_set = set(new_book)
        if not new_set:
            continue

        exposure = 1.0
        if breadth_regime_scaling:
            b_vals = []
            for bcol in ("market_breadth_above_ma20", "market_breadth_above_ma50"):
                if bcol in day.columns:
                    bv = float(pd.to_numeric(day[bcol], errors="coerce").dropna().mean()) if day[bcol].notna().any() else np.nan
                    if np.isfinite(bv):
                        b_vals.append(bv)
            if b_vals:
                breadth = float(np.mean(b_vals))
                if breadth < 0.25:
                    exposure = 0.30
                elif breadth < 0.45:
                    exposure = 0.60

        turnover = 1.0 if not held else float(len(new_set - held)) / max(1, len(new_set))
        sub = day[day["symbol"].astype(str).isin(new_set)]
        rets = sub[ret_col].to_numpy(dtype=float)
        if use_inv_vol:
            sig = np.clip(sub["sigma_daily"].to_numpy(dtype=float), SIGMA_DAILY_FLOOR, 0.15)
            w = 1.0 / np.where(np.isfinite(sig) & (sig > 0), sig, 0.02)
            w = w / np.sum(w)
            gross = float(np.dot(w, rets))
        else:
            gross = float(np.mean(rets))

        univ_ret = float(day[ret_col].mean())
        net = exposure * gross - exposure * turnover * cost_rate
        period_net_returns.append(net)
        period_alpha_returns.append(net - univ_ret)
        turnovers.append(turnover)
        pos_counts.append(len(new_set))
        exposures.append(exposure)
        held = new_set

    ann_factor = 252.0 / float(max(1, int(horizon)))
    if len(period_net_returns) >= 2:
        pr_arr = np.asarray(period_net_returns, dtype=float)
        al_arr = np.asarray(period_alpha_returns, dtype=float)
        sharpe = float(np.mean(pr_arr) / max(float(np.std(pr_arr, ddof=1)), 1e-9) * np.sqrt(ann_factor))
        alpha_sharpe = float(np.mean(al_arr) / max(float(np.std(al_arr, ddof=1)), 1e-9) * np.sqrt(ann_factor))
        mean_net = float(np.mean(pr_arr))
        mean_alpha = float(np.mean(al_arr))
        eq = np.cumprod(1.0 + np.clip(pr_arr, -0.95, 5.0))
        peak = np.maximum.accumulate(eq)
        max_dd = float(np.min(eq / np.maximum(peak, 1e-12) - 1.0))
        win_rate = float(np.mean(pr_arr > 0.0))
    else:
        sharpe = None
        alpha_sharpe = None
        mean_net = float(period_net_returns[0]) if period_net_returns else None
        mean_alpha = float(period_alpha_returns[0]) if period_alpha_returns else None
        max_dd = None
        win_rate = float(period_net_returns[0] > 0.0) if period_net_returns else None

    return {
        "periods": len(period_net_returns),
        "mean_positions": float(np.mean(pos_counts)) if pos_counts else None,
        "weighting": "inv_vol" if use_inv_vol else "equal",
        "mean_net_return_pct": mean_net * 100.0 if mean_net is not None else None,
        "annualized_sharpe": sharpe,
        "mean_alpha_net_return_pct": mean_alpha * 100.0 if mean_alpha is not None else None,
        "alpha_annualized_sharpe": alpha_sharpe,
        "max_drawdown_pct": max_dd * 100.0 if max_dd is not None else None,
        "win_rate": win_rate,
        "mean_turnover": float(np.mean(turnovers)) if turnovers else None,
        "mean_exposure": float(np.mean(exposures)) if exposures else None,
    }


def run_purged_walkforward_cv(
    panel: pd.DataFrame,
    features: list[str],
    *,
    horizon: int = 5,
    target_tag: str | None = None,
    n_folds: int = 5,
    round_trip_cost_bps: float = DEFAULT_CNC_ROUND_TRIP_COST_BPS,
    entry_top_quantile: float = 0.05,
    exit_top_quantile: float = 0.25,
    max_positions: int | None = 30,
    portfolio_weighting: str = "inv_vol",
    min_train_dates: int | None = None,
    random_state: int = 42,
    tree_backend: str = "auto",
    use_ranker: bool = False,
    ranker_weight: float = 0.35,
    recency_half_life_days: float | None = None,
) -> dict[str, Any]:
    """Run expanding purged & embargoed walk-forward CV with regime breakdown & net-of-cost Top-K."""
    tag = target_tag or f"swing_{horizon}d"
    ret_col = f"target_return_{tag}"
    net_col = f"target_net_return_{tag}"
    z_col = f"target_z_return_{tag}"
    up_col = f"target_up_{tag}"

    keep_cols = list(dict.fromkeys([
        c for c in (
            list(features)
            + ["symbol", "date", "decision_timestamp", "sigma_daily", "market_stress_proxy", "market_ret_6", "market_breadth_above_ma20", "market_breadth_above_ma50", "sector", "industry", "macro_sector", ret_col, net_col, z_col, up_col]
        )
        if c in panel.columns
    ]))
    work = panel[keep_cols].copy()
    work["_wf_date"] = _date_key(work)
    work = work.dropna(subset=["_wf_date", ret_col, up_col]).sort_values(["_wf_date", "symbol"] if "symbol" in work.columns else ["_wf_date"]).reset_index(drop=True)
    if z_col not in work.columns:
        sig = _safe_numeric(work["sigma_daily"]).clip(lower=SIGMA_DAILY_FLOOR).fillna(0.02) if "sigma_daily" in work.columns else 0.02
        work[z_col] = np.clip((work[ret_col] - round_trip_cost_bps / 10000.0) / (sig * np.sqrt(float(horizon))), -5.0, 5.0)
    if net_col not in work.columns:
        work[net_col] = work[ret_col] - float(round_trip_cost_bps) / 10000.0

    dates = np.sort(work["_wf_date"].dropna().unique())
    embargo = int(horizon) + 1
    if min_train_dates is None:
        min_train_dates = min(250, max(25, int(len(dates) * 0.30)))
    if len(dates) < min_train_dates + embargo + max(5, n_folds * 3):
        raise ValueError(
            f"Insufficient unique dates ({len(dates)}) for {n_folds}-fold purged CV with embargo={embargo}."
        )

    eval_pool = len(dates) - min_train_dates - embargo
    fold_span = max(3, eval_pool // int(n_folds))
    fold_reports: list[dict[str, Any]] = []
    oos_frames: list[pd.DataFrame] = []

    for fold in range(int(n_folds)):
        val_start = min_train_dates + embargo + fold * fold_span
        val_end = len(dates) if fold == int(n_folds) - 1 else min(len(dates), val_start + fold_span)
        train_end = val_start - embargo
        if train_end < min_train_dates or val_end <= val_start:
            continue

        tr_dates = set(dates[:train_end])
        va_dates = set(dates[val_start:val_end])
        assert max(tr_dates) < min(va_dates)

        tr = work[work["_wf_date"].isin(tr_dates)].copy()
        va = work[work["_wf_date"].isin(va_dates)].copy()
        if len(tr) < 50 or len(va) < 10 or tr[up_col].nunique() < 2:
            continue

        model = CalibratedStackedSwingEnsemble(
            horizon=horizon,
            oof_folds=2,
            random_state=random_state + fold,
            tree_backend=tree_backend,
            use_ranker=use_ranker,
            ranker_weight=ranker_weight,
            recency_half_life_days=recency_half_life_days,
        )
        model.fit(
            tr[features],
            tr[up_col].to_numpy(dtype=int),
            tr[z_col].to_numpy(dtype=float),
            dates=tr["_wf_date"],
        )

        p_va = model.predict_proba(va[features])[:, 1]
        sig_va = (
            _safe_numeric(va["sigma_daily"]).clip(lower=SIGMA_DAILY_FLOOR).fillna(0.02).to_numpy(dtype=float)
            if "sigma_daily" in va.columns
            else np.full(len(va), 0.02, dtype=float)
        )
        r_hat = model.predict_return(va[features], sigma_daily=sig_va)
        z_hat = model.predict_z(va[features])

        va_eval = va[["_wf_date", ret_col, net_col, up_col]].copy()
        for extra_col in ("symbol", "market_breadth_above_ma20", "market_breadth_above_ma50", "sector", "industry", "macro_sector"):
            if extra_col in va.columns:
                va_eval[extra_col] = va[extra_col].values
        va_eval["prob_up"] = p_va
        va_eval["pred_return"] = r_hat
        va_eval["pred_z"] = z_hat
        va_eval["sigma_daily"] = sig_va
        base_score = 0.5 * logit(p_va) + 0.5 * np.clip(z_hat, -4.0, 4.0)
        rank_hat = model.predict_rank_score(va[features])
        if rank_hat is not None:
            w_r = float(model.ranker_weight)
            va_eval["pred_rank_score"] = rank_hat
            va_eval["swing_score"] = (1.0 - w_r) * base_score + w_r * np.clip(rank_hat, -4.0, 4.0)
        else:
            va_eval["swing_score"] = base_score
        va_eval["regime"] = _classify_market_regime(va).values
        va_eval["fold"] = fold + 1
        oos_frames.append(va_eval)

        y_va = va_eval[up_col].to_numpy(dtype=int)
        brier = float(brier_score_loss(y_va, p_va))
        base_rate = float(np.mean(y_va))
        brier_clim = float(base_rate * (1.0 - base_rate))
        bss = float(1.0 - brier / brier_clim) if brier_clim > 1e-12 else 0.0
        auc = float(roc_auc_score(y_va, p_va)) if np.unique(y_va).size == 2 else None
        bal_acc = float(balanced_accuracy_score(y_va, (p_va >= 0.5).astype(int))) if np.unique(y_va).size == 2 else None

        ic_series = _daily_spearman_ic(va_eval, "swing_score", ret_col)
        fold_reports.append({
            "fold": fold + 1,
            "train_dates": int(len(tr_dates)),
            "val_dates": int(len(va_dates)),
            "train_max_date": str(pd.Timestamp(max(tr_dates)).date()),
            "val_min_date": str(pd.Timestamp(min(va_dates)).date()),
            "val_max_date": str(pd.Timestamp(max(va_dates)).date()),
            "embargo_sessions": embargo,
            "val_rows": int(len(va_eval)),
            "roc_auc": auc,
            "balanced_accuracy": bal_acc,
            "brier": brier,
            "brier_skill_score": bss,
            "mean_spearman_ic": float(ic_series.mean()) if len(ic_series) else None,
            "ic_nw_tstat": newey_west_tstat(ic_series, max_lag=horizon),
            "z_shrinkage": float(model.z_shrinkage_),
            "platt_calibrated": model.platt_spec_ is not None,
            "tree_backend": model.active_tree_backend_,
        })
        del tr, va, model
        gc.collect()

    if not oos_frames:
        raise RuntimeError("No valid walk-forward folds completed.")

    oos = pd.concat(oos_frames, ignore_index=True)
    y_all = oos[up_col].to_numpy(dtype=int)
    p_all = oos["prob_up"].to_numpy(dtype=float)
    brier_all = float(brier_score_loss(y_all, p_all))
    base_all = float(np.mean(y_all))
    brier_clim_all = float(base_all * (1.0 - base_all))
    bss_all = float(1.0 - brier_all / brier_clim_all) if brier_clim_all > 1e-12 else 0.0
    ic_all = _daily_spearman_ic(oos, "swing_score", ret_col)

    # Simulate primary Top-K hysteresis portfolio + standard concentration tiers on OOS predictions
    primary_port = simulate_topk_hysteresis_portfolio(
        oos,
        ret_col=ret_col,
        horizon=horizon,
        round_trip_cost_bps=round_trip_cost_bps,
        entry_top_quantile=entry_top_quantile,
        exit_top_quantile=exit_top_quantile,
        max_positions=max_positions,
        weighting=portfolio_weighting,
    )
    portfolio_tiers = {
        "top_20_inv_vol": simulate_topk_hysteresis_portfolio(
            oos, ret_col=ret_col, horizon=horizon, round_trip_cost_bps=round_trip_cost_bps,
            entry_top_quantile=0.05, exit_top_quantile=0.20, max_positions=20, weighting="inv_vol",
        ),
        "top_30_inv_vol": simulate_topk_hysteresis_portfolio(
            oos, ret_col=ret_col, horizon=horizon, round_trip_cost_bps=round_trip_cost_bps,
            entry_top_quantile=0.05, exit_top_quantile=0.25, max_positions=30, weighting="inv_vol",
        ),
        "top_5pct_inv_vol": simulate_topk_hysteresis_portfolio(
            oos, ret_col=ret_col, horizon=horizon, round_trip_cost_bps=round_trip_cost_bps,
            entry_top_quantile=0.05, exit_top_quantile=0.25, max_positions=None, weighting="inv_vol",
        ),
        "top_15pct_equal": simulate_topk_hysteresis_portfolio(
            oos, ret_col=ret_col, horizon=horizon, round_trip_cost_bps=round_trip_cost_bps,
            entry_top_quantile=0.15, exit_top_quantile=0.35, max_positions=None, weighting="equal",
        ),
        "top_20_v5_smooth_only": simulate_topk_hysteresis_portfolio(
            oos, ret_col=ret_col, horizon=horizon, round_trip_cost_bps=round_trip_cost_bps,
            entry_top_quantile=0.05, exit_top_quantile=0.20, max_positions=20, weighting="inv_vol",
            score_ema_span=2, max_per_sector=4, breadth_regime_scaling=False,
        ),
        "top_20_v5_smooth_regime": simulate_topk_hysteresis_portfolio(
            oos, ret_col=ret_col, horizon=horizon, round_trip_cost_bps=round_trip_cost_bps,
            entry_top_quantile=0.05, exit_top_quantile=0.20, max_positions=20, weighting="inv_vol",
            score_ema_span=2, max_per_sector=4, breadth_regime_scaling=True,
        ),
    }

    # Regime breakdown
    regime_summary: dict[str, dict[str, Any]] = {}
    for reg_name, grp in oos.groupby("regime"):
        yr = grp[up_col].to_numpy(dtype=int)
        pr = grp["prob_up"].to_numpy(dtype=float)
        ic_r = _daily_spearman_ic(grp, "swing_score", ret_col)
        regime_summary[str(reg_name)] = {
            "rows": int(len(grp)),
            "roc_auc": float(roc_auc_score(yr, pr)) if np.unique(yr).size == 2 else None,
            "brier": float(brier_score_loss(yr, pr)),
            "mean_spearman_ic": float(ic_r.mean()) if len(ic_r) else None,
            "mean_net_return_pct": float(grp[net_col].mean() * 100.0),
        }

    return {
        "horizon_sessions": int(horizon),
        "tree_backend": fold_reports[-1]["tree_backend"],
        "embargo_sessions": embargo,
        "round_trip_cost_bps": float(round_trip_cost_bps),
        "folds_completed": len(fold_reports),
        "oos_rows": int(len(oos)),
        "oos_roc_auc": float(roc_auc_score(y_all, p_all)) if np.unique(y_all).size == 2 else None,
        "oos_brier": brier_all,
        "oos_brier_skill_score": bss_all,
        "oos_mean_spearman_ic": float(ic_all.mean()) if len(ic_all) else None,
        "oos_ic_nw_tstat": newey_west_tstat(ic_all, max_lag=horizon),
        "topk_hysteresis_periods": primary_port["periods"],
        "topk_hysteresis_mean_positions": primary_port["mean_positions"],
        "topk_hysteresis_weighting": primary_port["weighting"],
        "topk_hysteresis_mean_net_return_pct": primary_port["mean_net_return_pct"],
        "topk_hysteresis_annualized_sharpe": primary_port["annualized_sharpe"],
        "topk_hysteresis_mean_alpha_net_return_pct": primary_port["mean_alpha_net_return_pct"],
        "topk_hysteresis_alpha_annualized_sharpe": primary_port["alpha_annualized_sharpe"],
        "topk_hysteresis_max_drawdown_pct": primary_port["max_drawdown_pct"],
        "topk_hysteresis_win_rate": primary_port["win_rate"],
        "topk_hysteresis_mean_turnover": primary_port["mean_turnover"],
        "portfolio_tiers": portfolio_tiers,
        "regime_breakdown": regime_summary,
        "folds": fold_reports,
    }
