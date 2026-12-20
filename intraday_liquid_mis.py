"""Point-in-time features and execution accounting for offline MIS candidates.

Input OHLCV is indexed by the completed bar's IST timestamp. Its Open occurred
five minutes earlier. Decisions use completed bars only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import features_5m as F
from pretrain_pipeline import tcrit
from nse_trading_calendar import is_nse_trading_day

BAR = pd.Timedelta(minutes=5)
RANK_INPUTS = ["ret_1b", "ret_6b", "vwap_ratio", "volume_z12", "rel_ret_6b", "bar_pressure"]
RANKS = ["cs_rank_" + name for name in RANK_INPUTS]
FEATURES = [f for f in F.FEATURES_5M if f != "log_price"] + ["tick_to_price_bps", "log_adtv_20d", *RANKS, "minutes_to_mis_exit"]
HORIZONS = {"session_exit": None, "k3": 3, "k6": 6, "k1": 1}
COST_GRID = [15.0, 20.0, 30.0, 35.0, 40.0]
SURVEILLANCE = ["is_asm", "is_gsm", "is_t2t"]
FIELDS = ["Open", "High", "Low", "Close"]


def daily_history(x, market_close):
    """Require all 20 prior session observations. Never pad a missing day."""
    day = x.index.normalize()
    price = x.Close.where(np.isfinite(x.Close) & x.Close.gt(0))
    volume = x.Volume.where(np.isfinite(x.Volume) & x.Volume.ge(0))
    observed = price.notna() & volume.notna()
    complete = observed.groupby(day).all()
    turnover = (price * volume).groupby(day).sum().where(complete)
    daily = pd.DataFrame({"turnover": turnover, "close": price.groupby(day).last(),
                          "zero": volume.eq(0).groupby(day).sum().where(complete),
                          "bars": volume.groupby(day).size().where(complete)})
    calendar = daily.index.union(market_close.index).sort_values()
    if market_close.empty and len(calendar):
        # With no index archive, missing stock sessions must still break the window.
        scheduled = pd.date_range(calendar.min(), calendar.max())
        calendar = calendar.union(scheduled[[is_nse_trading_day(d.date()) for d in scheduled]])
    daily = daily.reindex(calendar)
    trailing = daily.rolling(20)
    r = daily.close.pct_change(fill_method=None)
    market = market_close.reindex(calendar).pct_change(fill_method=None)
    prior = pd.DataFrame({"adtv_20d_inr": trailing.turnover.mean(), "prev_close": daily.close,
                          "zero_vol_bar_share_20d": trailing.zero.sum() / trailing.bars.sum(),
                          "beta_20d": r.rolling(20).cov(market) / market.rolling(20).var().replace(0, np.nan)})
    return prior.shift(1)


def symbol_features(x, market_features, market_close, fno, metadata, *, has_roster, min_adtv_cr, min_price):
    daily = daily_history(x, market_close)
    valid = (np.isfinite(x[FIELDS]).all(axis=1) & x[FIELDS].gt(0).all(axis=1)
             & x.High.ge(x.Low) & np.isfinite(x.Volume) & x.Volume.ge(0))
    clean = x.loc[valid]
    if clean.empty:
        return pd.DataFrame()
    out = F.make_features_5m(clean, market_features, fno, warmup=0)
    day = out.index.normalize()
    history = daily.reindex(day)
    history.index = out.index
    out = out.join(history)
    meta = metadata.reindex(day)
    member = meta["is_mis_eligible"].eq(True).fillna(False).to_numpy(bool) if has_roster else out.fno_available.eq(1)
    excluded = meta.reindex(columns=SURVEILLANCE).eq(True).any(axis=1).to_numpy()
    out["liquid_mis_ok"] = (out.adtv_20d_inr.ge(min_adtv_cr * 1e7) & out.prev_close.ge(min_price)
                           & out.zero_vol_bar_share_20d.le(0.02) & member & ~excluded)
    bars = clean.loc[out.index]
    close = bars.Close
    tick = np.select([close <= upper for upper in (250, 1000, 5000, 10000, 20000)],
                     [0.01, 0.05, 0.10, 0.50, 1.00], default=5.00)
    out["tick_to_price_bps"] = tick / close * 1e4
    out["bar_pressure"] = (close - bars.Open) / np.maximum(bars.High - bars.Low, tick)
    out["log_adtv_20d"] = np.log1p(out.adtv_20d_inr).clip(0, 32)
    out["log_rupee_vol"] = np.log1p(close * bars.Volume)
    return out


def add_ranks(table):
    eligible = table.loc[table.liquid_mis_ok]
    groups = eligible.groupby("decision_ts", sort=False, observed=True)[RANK_INPUTS]
    ranks = groups.rank(pct=True).where(groups.transform("count") >= 5)
    table[RANKS] = ranks.set_axis(RANKS, axis=1).astype("float32")


def observed(series, timestamps):
    values = series.reindex(timestamps).to_numpy(dtype=float)
    return np.where(np.isfinite(values) & (values > 0), values, np.nan)


def execution_labels(x, decisions, benchmark, beta, exit_min=910, last_entry_min=885):
    """Use exact Open timestamps. The exclusive decision cutoff also bounds fills."""
    opens = x.Open.copy()
    opens.index = opens.index - BAR
    # Open of the next contiguous candle is at the completed decision's wall time.
    entry = observed(opens, decisions)
    days = decisions.normalize()
    stop = days + pd.to_timedelta(exit_min, unit="min")
    allowed = decisions < days + pd.to_timedelta(last_entry_min, unit="min")
    entry = np.where(allowed, entry, np.nan)
    earlier = observed(opens, stop - BAR)
    fallback = ~stop.isin(opens.index) & np.isfinite(earlier)
    actual_stop = stop.where(~fallback, stop - BAR)
    out = pd.DataFrame({"entry_open": entry, "exit_fallback": fallback, "session_exit_ts": actual_stop},
                       index=decisions)
    m_entry = observed(benchmark, decisions)
    for horizon, k in HORIZONS.items():
        end = actual_stop if k is None else decisions + k * BAR
        # A fixed-horizon trade must fit inside the configured MIS session.
        valid = (decisions < end) & (end <= stop) & (end.normalize() == days)
        ret = np.where(valid, observed(opens, end) / entry - 1, np.nan)
        out["raw_" + horizon] = ret
        market_return = observed(benchmark, end) / m_entry - 1
        out["excess_" + horizon] = ret - beta * market_return
        if k is None:
            out["market_return"] = market_return
            out["unit_excess"] = ret - market_return
    return out


def hurdle_labels(returns, hurdle_bps):
    hurdle = hurdle_bps / 1e4
    return returns > hurdle, returns < -hurdle


def sample_weights(train, raw, session_id):
    median = float(train.log_rupee_vol.median())
    if not np.isfinite(median) or median <= 0:
        raise ValueError("training median log rupee volume must be positive")
    strength = (np.abs(raw) / train.atr12b_pct.clip(lower=0.0015)).clip(0.25, 3.0)
    weights = np.where(np.abs(raw) <= 0.001, 0.25, 1.) * strength * train.log_rupee_vol / median
    decay = np.exp2((session_id - session_id.max()) / 120.)
    return weights.clip(0.2, 5.).to_numpy() * decay, median


def signals(p_buy, p_sell, buy_threshold, sell_threshold, min_margin=0.0):
    diff = p_buy - p_sell
    buy_ok = diff >= min_margin if min_margin > 0 else diff > 0
    sell_ok = (-diff) >= min_margin if min_margin > 0 else (-diff) > 0
    return np.select([(p_buy >= buy_threshold) & buy_ok,
                      (p_sell >= sell_threshold) & sell_ok], [1, -1], default=0)


def allocate(scored, k, exit_min, slots, sorted_candidates=False):
    """Select with only probabilities and scheduled exit times; mark outcomes afterwards."""
    candidates = scored.loc[scored.side.ne(0)]
    if not sorted_candidates:
        candidates = candidates.sort_values(["decision_ts", "edge", "symbol"], ascending=[True, False, True])
    if candidates.empty:
        return candidates.copy()
    ts = pd.DatetimeIndex(candidates["decision_ts"]).as_unit("ns")
    now_ns = ts.asi8
    stop_ns = ts.normalize().asi8 + int(exit_min) * 60_000_000_000
    end_ns = stop_ns if k is None else now_ns + int(k) * 300_000_000_000
    syms = candidates["symbol"].to_numpy()
    entries = candidates["entry_open"].to_numpy(dtype=float)
    active = {}
    chosen = []
    last_now = -1
    for i in range(len(candidates)):
        now = now_ns[i]
        if now != last_now:
            last_now = now
            if active:
                active = {s: until for s, until in active.items() if until > now}
        end = end_ns[i]
        if end > stop_ns[i] or len(active) >= slots:
            continue
        sym = syms[i]
        if sym in active or not np.isfinite(entries[i]):
            continue
        active[sym] = end
        chosen.append(i)
    return candidates.iloc[chosen].copy()


def trade_metrics(trades):
    gross = 1e4 * trades.side * trades.realized
    valid = gross.dropna()
    net = valid - 35.0
    # Cluster-robust SE of the trade-weighted mean, allowing unequal daily counts.
    days = trades.loc[valid.index, "decision_ts"].dt.normalize()
    scores = (net - net.mean()).groupby(days).sum()
    n = len(scores)
    se = np.sqrt(n / (n - 1) * scores.pow(2).sum()) / len(net) if n >= 2 else np.nan
    sides = {}
    for name, sign in (("BUY", 1), ("SELL", -1)):
        subset = net.loc[trades.loc[net.index, "side"].eq(sign)]
        sides[name] = {"trades": len(subset), "net_bps_35": subset.mean()}
    shares = trades.symbol.value_counts(normalize=True)
    return {"trades": len(trades), "missing_outcomes": int(gross.isna().sum()),
            "cost_bps_grid": COST_GRID, "net_bps_by_cost": {str(int(c)): valid.mean() - c for c in COST_GRID},
            "net_bps_35": net.mean(), "session_clustered_t_stat": net.mean() / se if se > 0 else np.nan,
            "lower_99_bps": net.mean() - tcrit(n) * se if n >= 2 else np.nan,
            "by_side": sides, "top_10_symbols_share": shares.head(10).sum() if len(shares) else np.nan}


def liquid_verdict(metrics, coverage, leakage, universe_mode):
    if universe_mode != "liquid_mis":
        return {"verdict": "FAIL", "universe_mode": universe_mode, "checks": {},
                "reason": "Only a liquid_mis holdout can qualify; all is an ablation."}

    def finite(value):
        return float(value) if value is not None and np.isfinite(value) else np.nan

    sides = metrics.get("by_side", {})
    total = coverage.get("total_rows", 0)
    checks = {
        "liquid_net_positive_after_35bps": finite(metrics.get("net_bps_35")) > 15,
        "liquid_t_stat_ok": finite(metrics.get("session_clustered_t_stat")) >= 2.5 and finite(metrics.get("lower_99_bps")) > 0,
        "both_sides_net_positive": all(sides.get(s, {}).get("trades", 0) >= 100
                                       and finite(sides.get(s, {}).get("net_bps_35")) > 0 for s in ("BUY", "SELL")),
        "concentration_ok": finite(metrics.get("top_10_symbols_share")) < .25,
        "exit_label_coverage_ok": total > 0 and
            finite(coverage.get("valid_exit_rows")) / total >= .98 and coverage.get("zero_coverage_session_count") == 0,
        "no_lookahead": leakage.get("ok") is True,
    }
    passed = metrics.get("missing_outcomes") == 0 and all(checks.values())
    return {"verdict": "PASS" if passed else "FAIL", "checks": checks, "universe_mode": universe_mode,
            "execution": "entry_lag_1bar", "horizon": "session_exit", "missing_outcomes": metrics.get("missing_outcomes")}
