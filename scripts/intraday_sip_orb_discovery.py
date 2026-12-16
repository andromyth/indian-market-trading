#!/usr/bin/env python3
"""Deterministic, model-free SIP + ORB discovery harness (strictly pre-cutoff).

Evaluates event-driven "Stocks in Play" (09:20 IST high RVOL_5m) + Opening
Range Breakout (09:25..10:15 IST entry window) on 2025-01-02..2026-05-06
across separated universes:
  - fno_archive_5m_long_short: olo_5m_archive F&O overlap (Long & Short)
  - fno_expanded_long_short:   olo_5m_archive + olo_minute_archive resampled F&O (Long & Short)
  - liquid_archive_long_only:  all liquid olo_5m_archive equities (Long-only)
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import features_5m as F  # noqa: E402
import intraday_costs as C  # noqa: E402
from assemble_native_5m_bars import _frame  # noqa: E402
from scripts.intraday_signal_discovery import (  # noqa: E402
    CUTOFF,
    CUTOFF_STR,
    archive_symbol_names,
    load_fno_tables,
    load_raw_context_csv,
    local_archive_paths,
    write_json,
)

IST = ZoneInfo("Asia/Kolkata")
EVAL_START = pd.Timestamp("2025-01-02", tz=IST)
BAR = pd.Timedelta(minutes=5)
QUARTERS = ("2025Q1", "2025Q2", "2025Q3", "2025Q4", "2026Q1", "2026Q2")

OPEN_BAR_MIN = 9 * 60 + 20      # 09:20 IST (close of 09:15-09:20 bar)
ENTRY_END_MIN = 10 * 60 + 15    # 10:15 IST (last entry bar close)
EXIT_BAR_MIN = 15 * 60 + 15     # 15:15 IST close-stamped bar -> Open at 15:10 IST
FALLBACK_EXIT_MIN = 15 * 60 + 10

MIN_ADTV_INR = 25.0 * 1e7
MIN_PRICE = 100.0
MAX_ZERO_VOL_SHARE = 0.02
MIN_BODY_CONVICTION = 0.30
RVOL_LOOKBACK_SESSIONS = 14

RVOL_GRID = (1.5, 2.0, 3.0)
GAP_GRID = ("unrestricted", "abs_0.5_to_6.0pct")
TOP_K_GRID = (3, 5)
ATR_FILTER_GRID = (False, True)
VWAP_FILTER_GRID = (False, True)
ATR_MULT_GRID = (0.25, 0.50)
EXIT_MODE_GRID = ("hold_to_1510", "be_1R_then_1510", "vwap_trail_1510")

GATE_MIN_TRADES = 150
GATE_MIN_NET_BPS = 15.0
GATE_MIN_NET_R = 0.08
GATE_MIN_POS_QUARTERS = 4
GATE_MIN_SIDE_TRADES = 20


def resample_1m_to_5m_pre_cutoff(df_1m: pd.DataFrame) -> pd.DataFrame:
    """Resample 1-minute archive rows strictly < CUTOFF into close-stamped 5m OHLCV."""
    empty = pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])
    if df_1m is None or df_1m.empty:
        return empty
    x = df_1m.copy()
    if not isinstance(x.index, pd.DatetimeIndex):
        tcol = next((c for c in x.columns if str(c).strip().lower() in ("timestamp", "datetime", "date")), None)
        idx = pd.DatetimeIndex(pd.to_datetime(x[tcol] if tcol else x.index, errors="coerce"))
        x.index = idx
    x.index = x.index.tz_localize(IST) if x.index.tz is None else x.index.tz_convert(IST)
    x = x.loc[~x.index.isna() & (x.index < CUTOFF)].sort_index()
    if x.empty:
        return empty
    mins = x.index.hour * 60 + x.index.minute
    # Regular session 1m bars span 09:15:00..15:29:59 IST
    x = x.loc[(mins >= 9 * 60 + 15) & (mins <= 15 * 60 + 29)]
    if x.empty:
        return empty
    for col in ("Open", "High", "Low", "Close", "Volume"):
        x[col] = pd.to_numeric(x[col], errors="coerce")
    px = x[["Open", "High", "Low", "Close"]]
    valid = np.isfinite(px).all(axis=1) & px.gt(0).all(axis=1) & x["High"].ge(x["Low"])
    valid &= np.isfinite(x["Volume"]) & x["Volume"].ge(0)
    x = x.loc[valid]
    if x.empty:
        return empty
    # Drop duplicate 1m timestamps conservatively
    x = x.loc[~x.index.duplicated(keep="last")]
    bar_close = x.index.floor("5min") + BAR
    out = x.groupby(bar_close, sort=True).agg(
        Open=("Open", "first"),
        High=("High", "max"),
        Low=("Low", "min"),
        Close=("Close", "last"),
        Volume=("Volume", "sum"),
    )
    out.index = pd.DatetimeIndex(out.index, tz=IST, name="Datetime")
    m = out.index.hour * 60 + out.index.minute
    out = out.loc[(m >= 9 * 60 + 20) & (m <= 15 * 60 + 30)]
    return out


def compute_session_table(
    df_5m: pd.DataFrame,
    market_close: pd.Series,
    fno_sym: pd.DataFrame | None,
) -> tuple[pd.DataFrame, dict[pd.Timestamp, pd.DataFrame]]:
    """Compute causal daily eligibility, 09:20 RVOL_5m, and split clean session bars."""
    if df_5m is None or df_5m.empty:
        return pd.DataFrame(), {}
    x = df_5m.loc[df_5m.index < CUTOFF].sort_index()
    if x.empty:
        return pd.DataFrame(), {}
    mins = x.index.hour * 60 + x.index.minute
    x = x.loc[(mins >= 9 * 60 + 20) & (mins <= 15 * 60 + 30)]
    if x.empty:
        return pd.DataFrame(), {}

    fields = ["Open", "High", "Low", "Close"]
    price_ok = np.isfinite(x[fields]).all(axis=1) & x[fields].gt(0).all(axis=1) & x["High"].ge(x["Low"])
    vol_ok = np.isfinite(x["Volume"]) & x["Volume"].ge(0)
    observed = price_ok & vol_ok

    day = x.index.normalize()
    complete = observed.groupby(day).all()

    close = x["Close"].where(observed)
    high = x["High"].where(observed)
    low = x["Low"].where(observed)
    vol = x["Volume"].where(observed)
    turnover = (close * vol).groupby(day).sum().where(complete)

    daily = pd.DataFrame(
        {
            "turnover": turnover,
            "high": high.groupby(day).max().where(complete),
            "low": low.groupby(day).min().where(complete),
            "close": close.groupby(day).last().where(complete),
            "zero": vol.eq(0).groupby(day).sum().where(complete),
            "bars": vol.groupby(day).size().where(complete),
        }
    )
    calendar = daily.index.union(market_close.index).sort_values()
    daily = daily.reindex(calendar)

    trailing20 = daily.rolling(20, min_periods=20)
    prev_c = daily["close"].shift(1)
    tr = pd.concat(
        [
            daily["high"] - daily["low"],
            (daily["high"] - prev_c).abs(),
            (daily["low"] - prev_c).abs(),
        ],
        axis=1,
    ).max(axis=1)
    tr = tr.where(daily["high"].notna() & daily["low"].notna() & prev_c.notna())
    atr14 = tr.rolling(14, min_periods=14).mean()

    prior = pd.DataFrame(
        {
            "adtv_20d_inr": trailing20["turnover"].mean().shift(1),
            "prev_close": daily["close"].shift(1),
            "zero_vol_bar_share_20d": (trailing20["zero"].sum() / trailing20["bars"].sum()).shift(1),
            "atr_14d": atr14.shift(1),
            "atr_14d_pct": (atr14 / daily["close"]).shift(1),
        },
        index=calendar,
    )

    # First 5m bar (09:20 close stamp) per observed session for causal 14-session RVOL
    clean = x.loc[observed].copy()
    if clean.empty:
        return pd.DataFrame(), {}
    c_mins = clean.index.hour * 60 + clean.index.minute
    open_bars = clean.loc[c_mins == OPEN_BAR_MIN].copy()
    if open_bars.empty:
        return pd.DataFrame(), {}
    open_bars["session"] = open_bars.index.normalize()
    open_bars = open_bars.drop_duplicates("session", keep="first").set_index("session").sort_index()
    # Strictly causal 14 prior sessions' 09:20 bar volume mean
    vol_0920 = open_bars["Volume"].where(open_bars["Volume"] > 0)
    mean_prior_14 = vol_0920.rolling(RVOL_LOOKBACK_SESSIONS, min_periods=RVOL_LOOKBACK_SESSIONS).mean().shift(1)
    open_bars["rvol_5m"] = vol_0920 / mean_prior_14.replace(0.0, np.nan)

    # Join prior-day EOD eligibility onto observed 09:20 sessions
    sess_df = open_bars.join(prior, how="left")
    sess_df = sess_df.loc[(sess_df.index >= EVAL_START) & (sess_df.index < CUTOFF)].copy()
    if sess_df.empty:
        return pd.DataFrame(), {}

    # Causal FNO availability (strictly prior date within 7d)
    if fno_sym is not None:
        fno_res = F._fno_asof(pd.DatetimeIndex(sess_df.index), fno_sym)
        sess_df["fno_available"] = fno_res["fno_available"].to_numpy() == 1.0
    else:
        sess_df["fno_available"] = False

    sess_df["gap_pct"] = sess_df["Open"] / sess_df["prev_close"] - 1.0
    rng0 = sess_df["High"] - sess_df["Low"]
    sess_df["body_conviction"] = np.where(
        rng0 > 0.0,
        (sess_df["Close"] - sess_df["Open"]).abs() / rng0,
        0.0,
    )
    sess_df["vwap_0920"] = (sess_df["High"] + sess_df["Low"] + sess_df["Close"]) / 3.0
    sess_df["base_liq_ok"] = (
        sess_df["adtv_20d_inr"].ge(MIN_ADTV_INR)
        & sess_df["prev_close"].ge(MIN_PRICE)
        & sess_df["zero_vol_bar_share_20d"].le(MAX_ZERO_VOL_SHARE)
        & sess_df["atr_14d"].gt(0.0)
        & np.isfinite(sess_df["rvol_5m"])
    )

    # Split clean session frames only for evaluation days that pass base_liq_ok & body & min rvol
    cand_sessions = set(
        sess_df.index[
            sess_df["base_liq_ok"]
            & (sess_df["body_conviction"] >= MIN_BODY_CONVICTION)
            & (sess_df["rvol_5m"] >= min(RVOL_GRID))
        ]
    )
    bars_by_day: dict[pd.Timestamp, pd.DataFrame] = {}
    if cand_sessions:
        eval_clean = clean.loc[clean.index.normalize().isin(cand_sessions)]
        for d, grp in eval_clean.groupby(eval_clean.index.normalize(), sort=True):
            bars_by_day[pd.Timestamp(d)] = grp
    return sess_df, bars_by_day


def simulate_orb_trade(
    session_bars: pd.DataFrame,
    *,
    atr_14d: float,
    atr_mult: float,
    exit_mode: str,
    allow_short: bool = True,
) -> dict[str, Any] | None:
    """Simulate a single deterministic SIP+ORB trade on one session's 5m bars.

    Pessimistic execution rules:
      - Opening bar is 09:20 IST close stamp.
      - Entry window is 09:25..10:15 IST inclusive; unfilled after 10:15 -> None.
      - Gap-through entry fill: max(H0, bar_open) for Long; min(L0, bar_open) for Short.
      - Stop-loss: tighter of opposite end of 09:20 bar or atr_mult * atr_14d from entry.
      - Ambiguous intra-bar ordering: if bar hits both entry & stop (or target & stop),
        ALWAYS fill stop-loss first.
      - Hard flat exit at 15:10 IST bar Open (= Open of 15:15 close-stamped bar, fallback
        to Open of 15:10 bar if 15:15 missing).
    """
    if session_bars is None or session_bars.empty or not np.isfinite(atr_14d) or atr_14d <= 0.0:
        return None
    sb = session_bars.sort_index()
    mins = sb.index.hour * 60 + sb.index.minute
    o_arr = sb["Open"].to_numpy(dtype=float)
    h_arr = sb["High"].to_numpy(dtype=float)
    l_arr = sb["Low"].to_numpy(dtype=float)
    c_arr = sb["Close"].to_numpy(dtype=float)
    v_arr = sb["Volume"].to_numpy(dtype=float)
    m_arr = mins.to_numpy(dtype=int)
    ts_arr = sb.index

    idx0_hits = np.flatnonzero(m_arr == OPEN_BAR_MIN)
    if len(idx0_hits) == 0:
        return None
    i0 = int(idx0_hits[0])
    o0, h0, l0, c0 = o_arr[i0], h_arr[i0], l_arr[i0], c_arr[i0]
    rng0 = h0 - l0
    if rng0 <= 0.0 or abs(c0 - o0) / rng0 < MIN_BODY_CONVICTION:
        return None
    if c0 > o0:
        side = 1
    elif c0 < o0:
        side = -1
        if not allow_short:
            return None
    else:
        return None

    # Precompute cumulative intraday VWAP across all bars of the session
    tp = (h_arr + l_arr + c_arr) / 3.0
    cum_pv = np.cumsum(tp * v_arr)
    cum_v = np.cumsum(v_arr)
    vwap_arr = np.where(cum_v > 0.0, cum_pv / cum_v, c_arr)

    # Identify hard exit bar: Open of 15:15 close-stamped bar (= 15:10 IST wall open),
    # fallback to Open of 15:10 close-stamped bar (= 15:05 IST wall open) only if 15:15 absent.
    idx_1515 = np.flatnonzero(m_arr == EXIT_BAR_MIN)
    idx_1510 = np.flatnonzero(m_arr == FALLBACK_EXIT_MIN)
    if len(idx_1515) > 0:
        hard_exit_idx = int(idx_1515[0])
    elif len(idx_1510) > 0:
        hard_exit_idx = int(idx_1510[0])
    else:
        return None

    # Scan 09:25..10:15 entry window (strictly before hard_exit_idx)
    entry_idx = -1
    entry_price = math.nan
    for j in range(i0 + 1, min(len(m_arr), hard_exit_idx)):
        if m_arr[j] > ENTRY_END_MIN:
            break
        if side == 1 and h_arr[j] > h0:
            entry_idx = j
            entry_price = max(h0, o_arr[j])
            break
        if side == -1 and l_arr[j] < l0:
            entry_idx = j
            entry_price = min(l0, o_arr[j])
            break

    if entry_idx < 0 or not np.isfinite(entry_price) or entry_price <= 0.0:
        return None

    if side == 1:
        init_stop = max(l0, entry_price - atr_mult * atr_14d)
        risk = entry_price - init_stop
    else:
        init_stop = min(h0, entry_price + atr_mult * atr_14d)
        risk = init_stop - entry_price

    if not np.isfinite(risk) or risk <= 0.0:
        return None

    active_stop = init_stop
    exit_idx = -1
    exit_price = math.nan
    exit_reason = ""
    be_armed = False

    # Entry bar itself: pessimistic ordering -> stop-loss checked FIRST!
    if side == 1:
        if l_arr[entry_idx] <= active_stop:
            exit_idx = entry_idx
            # On entry bar, fill happened at entry_price > active_stop, so stop exits at active_stop
            exit_price = active_stop
            exit_reason = "stop_entry_bar"
        elif exit_mode == "be_1R_then_1510" and h_arr[entry_idx] >= entry_price + risk:
            be_armed = True
            active_stop = entry_price
    else:
        if h_arr[entry_idx] >= active_stop:
            exit_idx = entry_idx
            exit_price = active_stop
            exit_reason = "stop_entry_bar"
        elif exit_mode == "be_1R_then_1510" and l_arr[entry_idx] <= entry_price - risk:
            be_armed = True
            active_stop = entry_price

    # Subsequent bars strictly before hard_exit_idx (up to 15:10 close stamp when 15:15 exists)
    if exit_idx < 0:
        vwap_exit_next_open = False
        for k in range(entry_idx + 1, hard_exit_idx):
            if vwap_exit_next_open:
                exit_idx = k
                exit_price = o_arr[k]
                exit_reason = "vwap_cross"
                break

            # 1. Check stop-loss FIRST on bar k (with gap-through Open slippage)
            if side == 1:
                if l_arr[k] <= active_stop:
                    exit_idx = k
                    exit_price = min(o_arr[k], active_stop)
                    exit_reason = "be_stop" if be_armed and active_stop == entry_price else "stop_loss"
                    break
                # 2. If not stopped on bar k, apply completed-bar management rules
                if exit_mode == "be_1R_then_1510" and not be_armed and h_arr[k] >= entry_price + risk:
                    be_armed = True
                    active_stop = entry_price
                elif exit_mode == "vwap_trail_1510" and c_arr[k] < vwap_arr[k]:
                    # Exit at Open of next bar (15:10 wall open if k is 15:10 bar -> hard_exit_idx)
                    vwap_exit_next_open = True
            else:
                if h_arr[k] >= active_stop:
                    exit_idx = k
                    exit_price = max(o_arr[k], active_stop)
                    exit_reason = "be_stop" if be_armed and active_stop == entry_price else "stop_loss"
                    break
                if exit_mode == "be_1R_then_1510" and not be_armed and l_arr[k] <= entry_price - risk:
                    be_armed = True
                    active_stop = entry_price
                elif exit_mode == "vwap_trail_1510" and c_arr[k] > vwap_arr[k]:
                    vwap_exit_next_open = True

    if exit_idx < 0:
        exit_idx = hard_exit_idx
        exit_price = o_arr[hard_exit_idx]
        exit_reason = "vwap_cross_1510" if (exit_mode == "vwap_trail_1510" and "vwap_exit_next_open" in locals() and vwap_exit_next_open) else "hard_1510"

    gross_ret = side * (exit_price / entry_price - 1.0)
    gross_r = side * (exit_price - entry_price) / risk
    return {
        "side": side,
        "entry_ts": ts_arr[entry_idx],
        "exit_ts": ts_arr[exit_idx],
        "entry_price": float(entry_price),
        "stop_price": float(init_stop),
        "exit_price": float(exit_price),
        "risk_price": float(risk),
        "risk_bps": float(risk / entry_price * 1e4),
        "gross_ret": float(gross_ret),
        "gross_bps": float(gross_ret * 1e4),
        "gross_r": float(gross_r),
        "exit_reason": exit_reason,
    }


def precompute_candidate_trades(
    sessions_df: pd.DataFrame,
    bars_by_sym_day: dict[tuple[str, pd.Timestamp], pd.DataFrame],
) -> pd.DataFrame:
    """Simulate the 6 (atr_mult, exit_mode) execution paths once per candidate."""
    if sessions_df.empty:
        return pd.DataFrame()
    rows: list[dict[str, Any]] = []
    for rec in sessions_df.itertuples(index=False):
        sb = bars_by_sym_day.get((rec.symbol, rec.session))
        if sb is None or sb.empty:
            continue
        for atr_mult in ATR_MULT_GRID:
            for exit_mode in EXIT_MODE_GRID:
                res = simulate_orb_trade(
                    sb,
                    atr_14d=float(rec.atr_14d),
                    atr_mult=atr_mult,
                    exit_mode=exit_mode,
                    allow_short=True,
                )
                if res is None:
                    continue
                rows.append(
                    {
                        "symbol": rec.symbol,
                        "session": rec.session,
                        "quarter": f"{rec.session.year}Q{(rec.session.month - 1) // 3 + 1}",
                        "fno_available": bool(rec.fno_available),
                        "in_olo_5m": bool(rec.in_olo_5m),
                        "atr_14d_pct": float(rec.atr_14d_pct),
                        "rvol_5m": float(rec.rvol_5m),
                        "gap_pct": float(rec.gap_pct),
                        "body_conviction": float(rec.body_conviction),
                        "vwap_aligned": bool(
                            (res["side"] == 1 and rec.Close > rec.vwap_0920)
                            or (res["side"] == -1 and rec.Close < rec.vwap_0920)
                        ),
                        "atr_mult": atr_mult,
                        "exit_mode": exit_mode,
                        **res,
                    }
                )
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows)


def evaluate_config_trades(
    universe_name: str,
    sessions_df: pd.DataFrame,
    exec_df: pd.DataFrame,
    *,
    allow_short: bool,
    require_fno: bool,
    require_olo_5m: bool,
    atr_filter: bool,
    rvol_min: float,
    gap_filter: str,
    top_k: int,
    vwap_filter: bool,
    atr_mult: float,
    exit_mode: str,
) -> tuple[dict[str, Any], pd.DataFrame, list[dict[str, Any]]]:
    """Select Top-K SIP candidates per session at 09:20 IST and score executed trades."""
    s = sessions_df
    mask = s["base_liq_ok"] & (s["body_conviction"] >= MIN_BODY_CONVICTION) & (s["rvol_5m"] >= rvol_min)
    if require_fno:
        mask &= s["fno_available"]
    if require_olo_5m:
        mask &= s["in_olo_5m"]
    if atr_filter:
        mask &= s["atr_14d_pct"] >= 0.02
    if gap_filter == "abs_0.5_to_6.0pct":
        abs_gap = s["gap_pct"].abs()
        mask &= (abs_gap >= 0.005) & (abs_gap <= 0.06)
    if allow_short:
        mask &= s["Close"] != s["Open"]
    else:
        mask &= s["Close"] > s["Open"]
    if vwap_filter:
        mask &= np.where(s["Close"] > s["Open"], s["Close"] > s["vwap_0920"], s["Close"] < s["vwap_0920"])

    qual = s.loc[mask, ["symbol", "session", "rvol_5m"]]
    if qual.empty:
        selected = qual
    else:
        selected = (
            qual.sort_values(["session", "rvol_5m", "symbol"], ascending=[True, False, True])
            .groupby("session", sort=False)
            .head(top_k)
        )

    sub_exec = exec_df.loc[(exec_df["atr_mult"] == atr_mult) & (exec_df["exit_mode"] == exit_mode)]
    if not allow_short and not sub_exec.empty:
        sub_exec = sub_exec.loc[sub_exec["side"] == 1]

    if selected.empty or sub_exec.empty:
        trades = sub_exec.iloc[0:0].copy()
    else:
        trades = sub_exec.merge(selected[["symbol", "session"]], on=["symbol", "session"], how="inner")

    n_trades = int(len(trades))
    n_selected = int(len(selected))
    config_id = (
        f"{universe_name}|atr2={int(atr_filter)}|rvol={rvol_min:.1f}|"
        f"gap={gap_filter}|k={top_k}|vwap={int(vwap_filter)}|"
        f"sl={atr_mult:.2f}atr|{exit_mode}"
    )

    if n_trades == 0:
        metrics = _empty_metrics(config_id, universe_name, allow_short, atr_filter, rvol_min, gap_filter, top_k, vwap_filter, atr_mult, exit_mode, n_selected)
        q_rows = [
            {"config_id": config_id, "universe": universe_name, "quarter": q, "trades": 0, "gross_bps": 0.0, "net_bps_50k_15": 0.0, "net_pnl_inr_50k_15": 0.0}
            for q in QUARTERS
        ]
        return metrics, trades, q_rows

    rets = trades["gross_ret"].to_numpy(dtype=float)
    sides = trades["side"].to_numpy(dtype=int)
    risk_frac = (trades["risk_price"] / trades["entry_price"]).to_numpy(dtype=float)
    gross_bps = rets * 1e4
    gross_r = trades["gross_r"].to_numpy(dtype=float)

    net_50k = {
        slp: C.net_return_bps(rets, sides, notional_inr=50_000.0, brokerage_mode="capped_3bps_20inr", slippage_bps=slp)
        for slp in C.SLIPPAGE_TIERS_BPS
    }
    net_50k_flat20 = C.net_return_bps(rets, sides, notional_inr=50_000.0, brokerage_mode="flat_20inr", slippage_bps=15.0)
    net_200k = {
        slp: C.net_return_bps(rets, sides, notional_inr=200_000.0, brokerage_mode="capped_3bps_20inr", slippage_bps=slp)
        for slp in C.SLIPPAGE_TIERS_BPS
    }

    primary_net = net_50k[15.0]
    primary_net_r = (primary_net / 1e4) / risk_frac
    trades = trades.copy()
    trades["net_bps_50k_15"] = primary_net
    trades["net_r_50k_15"] = primary_net_r

    wins = primary_net > 0.0
    losses = primary_net < 0.0
    pos_sum = float(primary_net[wins].sum()) if wins.any() else 0.0
    neg_sum = float(-primary_net[losses].sum()) if losses.any() else 0.0
    pf = (pos_sum / neg_sum) if neg_sum > 0.0 else (math.inf if pos_sum > 0.0 else 0.0)

    # Quarterly breakdown (strictly 2025Q1..2026Q2)
    q_rows = []
    pos_quarters = 0
    for q in QUARTERS:
        qm = trades["quarter"].to_numpy() == q
        qn = int(qm.sum())
        if qn == 0:
            q_rows.append({"config_id": config_id, "universe": universe_name, "quarter": q, "trades": 0, "gross_bps": 0.0, "net_bps_50k_15": 0.0, "net_pnl_inr_50k_15": 0.0})
        else:
            q_net_sum_bps = float(primary_net[qm].sum())
            q_pnl_inr = q_net_sum_bps / 1e4 * 50_000.0
            if q_net_sum_bps > 0.0:
                pos_quarters += 1
            q_rows.append(
                {
                    "config_id": config_id,
                    "universe": universe_name,
                    "quarter": q,
                    "trades": qn,
                    "gross_bps": round(float(gross_bps[qm].mean()), 3),
                    "net_bps_50k_15": round(float(primary_net[qm].mean()), 3),
                    "net_pnl_inr_50k_15": round(q_pnl_inr, 2),
                }
            )

    # Long vs Short split
    l_mask = sides == 1
    s_mask = sides == -1
    long_trades = int(l_mask.sum())
    short_trades = int(s_mask.sum())
    long_net_bps = float(primary_net[l_mask].mean()) if long_trades > 0 else math.nan
    short_net_bps = float(primary_net[s_mask].mean()) if short_trades > 0 else math.nan

    if allow_short:
        side_ok = (
            long_trades >= GATE_MIN_SIDE_TRADES
            and short_trades >= GATE_MIN_SIDE_TRADES
            and np.isfinite(long_net_bps)
            and np.isfinite(short_net_bps)
            and long_net_bps >= 0.0
            and short_net_bps >= 0.0
        )
    else:
        side_ok = long_trades >= GATE_MIN_TRADES and np.isfinite(long_net_bps) and long_net_bps >= GATE_MIN_NET_BPS

    mean_net_50k_15 = float(primary_net.mean())
    mean_net_r_50k_15 = float(primary_net_r.mean())
    gate_pass = bool(
        n_trades >= GATE_MIN_TRADES
        and mean_net_50k_15 >= GATE_MIN_NET_BPS
        and mean_net_r_50k_15 >= GATE_MIN_NET_R
        and pos_quarters >= GATE_MIN_POS_QUARTERS
        and side_ok
    )

    metrics = {
        "config_id": config_id,
        "universe": universe_name,
        "allow_short": allow_short,
        "atr_filter_2pct": atr_filter,
        "rvol_min": rvol_min,
        "gap_filter": gap_filter,
        "top_k": top_k,
        "vwap_filter": vwap_filter,
        "atr_mult": atr_mult,
        "exit_mode": exit_mode,
        "sip_candidates": n_selected,
        "trades": n_trades,
        "fill_rate": round(n_trades / max(1, n_selected), 4),
        "active_sessions": int(trades["session"].nunique()),
        "win_rate_net_15": round(float(wins.mean()), 4),
        "profit_factor_15": round(float(pf), 4) if math.isfinite(pf) else None,
        "avg_win_r_15": round(float(primary_net_r[wins].mean()), 4) if wins.any() else 0.0,
        "avg_loss_r_15": round(float(primary_net_r[losses].mean()), 4) if losses.any() else 0.0,
        "gross_bps": round(float(gross_bps.mean()), 3),
        "gross_r": round(float(gross_r.mean()), 4),
        "net_bps_50k_0": round(float(net_50k[0.0].mean()), 3),
        "net_bps_50k_10": round(float(net_50k[10.0].mean()), 3),
        "net_bps_50k_15": round(mean_net_50k_15, 3),
        "net_bps_50k_25": round(float(net_50k[25.0].mean()), 3),
        "net_bps_50k_flat20_15": round(float(net_50k_flat20.mean()), 3),
        "net_bps_200k_0": round(float(net_200k[0.0].mean()), 3),
        "net_bps_200k_10": round(float(net_200k[10.0].mean()), 3),
        "net_bps_200k_15": round(float(net_200k[15.0].mean()), 3),
        "net_bps_200k_25": round(float(net_200k[25.0].mean()), 3),
        "net_r_50k_15": round(mean_net_r_50k_15, 4),
        "pos_quarters": int(pos_quarters),
        "long_trades": long_trades,
        "long_net_bps_15": round(long_net_bps, 3) if np.isfinite(long_net_bps) else None,
        "short_trades": short_trades,
        "short_net_bps_15": round(short_net_bps, 3) if np.isfinite(short_net_bps) else None,
        "side_ok": bool(side_ok),
        "gate_pass": gate_pass,
    }
    return metrics, trades, q_rows


def _empty_metrics(
    config_id: str,
    universe_name: str,
    allow_short: bool,
    atr_filter: bool,
    rvol_min: float,
    gap_filter: str,
    top_k: int,
    vwap_filter: bool,
    atr_mult: float,
    exit_mode: str,
    n_selected: int,
) -> dict[str, Any]:
    return {
        "config_id": config_id,
        "universe": universe_name,
        "allow_short": allow_short,
        "atr_filter_2pct": atr_filter,
        "rvol_min": rvol_min,
        "gap_filter": gap_filter,
        "top_k": top_k,
        "vwap_filter": vwap_filter,
        "atr_mult": atr_mult,
        "exit_mode": exit_mode,
        "sip_candidates": n_selected,
        "trades": 0,
        "fill_rate": 0.0,
        "active_sessions": 0,
        "win_rate_net_15": 0.0,
        "profit_factor_15": 0.0,
        "avg_win_r_15": 0.0,
        "avg_loss_r_15": 0.0,
        "gross_bps": 0.0,
        "gross_r": 0.0,
        "net_bps_50k_0": 0.0,
        "net_bps_50k_10": 0.0,
        "net_bps_50k_15": 0.0,
        "net_bps_50k_25": 0.0,
        "net_bps_50k_flat20_15": 0.0,
        "net_bps_200k_0": 0.0,
        "net_bps_200k_10": 0.0,
        "net_bps_200k_15": 0.0,
        "net_bps_200k_25": 0.0,
        "net_r_50k_15": 0.0,
        "pos_quarters": 0,
        "long_trades": 0,
        "long_net_bps_15": None,
        "short_trades": 0,
        "short_net_bps_15": None,
        "side_ok": False,
        "gate_pass": False,
    }


def load_minute_archive_paths(root: Path) -> dict[str, Path]:
    base = root / "production_data/nse_official/intraday_seed/olo_minute_archive/symbols"
    out: dict[str, Path] = {}
    if not base.is_dir():
        return out
    for d in sorted(base.glob("symbol=*")):
        if not d.is_dir():
            continue
        sym = d.name.split("=", 1)[1].strip().upper()
        p = d / f"{sym}.parquet"
        if p.is_file():
            out[sym] = p
        else:
            pqs = sorted(d.glob("*.parquet"))
            if pqs:
                out[sym] = pqs[0]
    return out


def run_discovery(drive_root: Path, output_dir: Path, run_id: str) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    nifty_csv = drive_root / "Kaggle_5m_Equity_Source" / "NIFTY 50_5minute.csv"
    if nifty_csv.is_file():
        nifty_df = load_raw_context_csv(nifty_csv, cutoff=True)
        nifty_src = "Kaggle_5m_Equity_Source/NIFTY 50_5minute.csv"
    else:
        nifty_pq = drive_root / "production_data/nse_official/intraday_seed/olo_5m_archive/symbols/symbol=__NIFTY50__/nifty50_5m_merged_close_only.parquet"
        nifty_df = _frame(nifty_pq)
        nifty_df = nifty_df.loc[nifty_df.index < CUTOFF]
        nifty_src = "nifty50_5m_merged_close_only.parquet"
    market_close = nifty_df["Close"].groupby(nifty_df.index.normalize()).last().dropna()
    market_close = market_close.loc[market_close.index < CUTOFF]

    fno_indexed, fno_raw, fno_sources, _ = load_fno_tables(drive_root)
    paths_5m = local_archive_paths(drive_root)
    paths_1m = load_minute_archive_paths(drive_root)
    archive_names = archive_symbol_names(drive_root)

    fno_union = set(fno_raw["_sym_norm"].dropna().unique().tolist()) if not fno_raw.empty else set()
    all_symbols = sorted(set(paths_5m.keys()) | (set(paths_1m.keys()) & fno_union))
    print(f"SIP_ORB_DISCOVERY start run_id={run_id} 5m_syms={len(paths_5m)} 1m_fno_syms={len(set(paths_1m) & fno_union)} total={len(all_symbols)}", flush=True)

    session_frames: list[pd.DataFrame] = []
    bars_by_sym_day: dict[tuple[str, pd.Timestamp], pd.DataFrame] = {}
    resamp_checks: list[dict[str, Any]] = []

    for sym in all_symbols:
        in_5m = sym in paths_5m
        if in_5m:
            df_5m = _frame(paths_5m[sym])
            df_5m = df_5m.loc[df_5m.index < CUTOFF]
            if sym in paths_1m and len(resamp_checks) < 3 and sym in fno_union:
                r5 = resample_1m_to_5m_pre_cutoff(pd.read_parquet(paths_1m[sym]))
                common = df_5m.index.intersection(r5.index)
                if len(common):
                    diff = (df_5m.loc[common, "Close"] - r5.loc[common, "Close"]).abs().median()
                    resamp_checks.append({"symbol": sym, "overlap_bars": int(len(common)), "median_close_abs_diff": float(diff)})
        else:
            df_5m = resample_1m_to_5m_pre_cutoff(pd.read_parquet(paths_1m[sym]))

        if df_5m.empty:
            continue
        sess_df, day_bars = compute_session_table(df_5m, market_close, fno_indexed.get(sym))
        if sess_df.empty:
            continue
        sess_df = sess_df.copy()
        sess_df["symbol"] = sym
        sess_df["session"] = sess_df.index
        sess_df["in_olo_5m"] = in_5m
        session_frames.append(sess_df.reset_index(drop=True))
        for d, grp in day_bars.items():
            bars_by_sym_day[(sym, d)] = grp

    sessions_all = pd.concat(session_frames, ignore_index=True) if session_frames else pd.DataFrame()
    print(f"SESSIONS_BUILT rows={len(sessions_all)} cand_day_frames={len(bars_by_sym_day)}", flush=True)

    exec_all = precompute_candidate_trades(sessions_all, bars_by_sym_day)
    print(f"EXEC_PATHS_SIMULATED rows={len(exec_all)}", flush=True)

    universes = [
        ("fno_archive_5m_long_short", True, True, True),
        ("fno_expanded_long_short", True, True, False),
        ("liquid_archive_long_only", False, False, True),
    ]

    grid_rows: list[dict[str, Any]] = []
    q_rows_all: list[dict[str, Any]] = []
    best_trades_frames: list[pd.DataFrame] = []

    for u_name, allow_short, req_fno, req_5m in universes:
        u_grid: list[dict[str, Any]] = []
        best_score = -1e18
        best_trades = pd.DataFrame()
        for atr_f in ATR_FILTER_GRID:
            for rvol_m in RVOL_GRID:
                for gap_f in GAP_GRID:
                    for top_k in TOP_K_GRID:
                        for vwap_f in VWAP_FILTER_GRID:
                            for atr_m in ATR_MULT_GRID:
                                for ex_m in EXIT_MODE_GRID:
                                    m, tr, q_rows = evaluate_config_trades(
                                        u_name,
                                        sessions_all,
                                        exec_all,
                                        allow_short=allow_short,
                                        require_fno=req_fno,
                                        require_olo_5m=req_5m,
                                        atr_filter=atr_f,
                                        rvol_min=rvol_m,
                                        gap_filter=gap_f,
                                        top_k=top_k,
                                        vwap_filter=vwap_f,
                                        atr_mult=atr_m,
                                        exit_mode=ex_m,
                                    )
                                    u_grid.append(m)
                                    grid_rows.append(m)
                                    q_rows_all.extend(q_rows)
                                    if m["trades"] >= 50 and m["net_bps_50k_15"] > best_score:
                                        best_score = m["net_bps_50k_15"]
                                        best_trades = tr.assign(config_id=m["config_id"], universe=u_name)
        if not best_trades.empty:
            best_trades_frames.append(best_trades)
        n_pass = sum(1 for r in u_grid if r["gate_pass"])
        print(f"UNIVERSE {u_name}: configs={len(u_grid)} passing={n_pass} best_net_50k_15={best_score:.2f} bps", flush=True)

    grid_df = pd.DataFrame(grid_rows)
    if not grid_df.empty:
        grid_df = grid_df.sort_values(["gate_pass", "net_bps_50k_15", "trades"], ascending=[False, False, False])
    q_df = pd.DataFrame(q_rows_all)

    grid_df.to_csv(output_dir / "sip_orb_grid.csv", index=False)
    q_df.to_csv(output_dir / "sip_orb_quarterly.csv", index=False)
    if best_trades_frames:
        pd.concat(best_trades_frames, ignore_index=True).to_parquet(output_dir / "sip_orb_trade_log.parquet", index=False)
    else:
        pd.DataFrame().to_parquet(output_dir / "sip_orb_trade_log.parquet", index=False)

    passing = grid_df.loc[grid_df["gate_pass"]].to_dict(orient="records") if not grid_df.empty else []
    verdict = "PASS_TO_1M_AUDIT" if len(passing) > 0 else "RETIRE_INTRADAY_PIVOT_TO_SWING"

    best_by_universe: dict[str, Any] = {}
    for u_name, _, _, _ in universes:
        sub = grid_df.loc[(grid_df["universe"] == u_name) & (grid_df["trades"] >= GATE_MIN_TRADES)] if not grid_df.empty else pd.DataFrame()
        if sub.empty and not grid_df.empty:
            sub = grid_df.loc[grid_df["universe"] == u_name]
        if not sub.empty:
            top = sub.iloc[0].to_dict()
            top["quarterly"] = q_df.loc[q_df["config_id"] == top["config_id"]].to_dict(orient="records")
            best_by_universe[u_name] = top

    summary = {
        "run_id": run_id,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "cutoff": CUTOFF_STR,
        "eval_window": ["2025-01-02", "2026-05-06"],
        "nifty_source": nifty_src,
        "archive_5m_symbols": len(archive_names),
        "minute_archive_fno_symbols_loaded": len(set(paths_1m) & fno_union),
        "resampling_cross_check": resamp_checks,
        "fno_sources": fno_sources,
        "total_configs_tested": int(len(grid_df)),
        "passing_configs_count": int(len(passing)),
        "verdict": verdict,
        "passing_configs": passing[:20],
        "best_by_universe": best_by_universe,
    }
    write_json(output_dir / "sip_orb_summary.json", summary)
    _write_report(output_dir / "SIP_ORB_DISCOVERY_REPORT.md", summary, grid_df, q_df)
    return summary


def _write_report(path: Path, summary: dict[str, Any], grid_df: pd.DataFrame, q_df: pd.DataFrame) -> None:
    lines = [
        "# Intraday SIP + ORB Discovery Report (Pre-Cutoff `2025-01-02`..`2026-05-06`)",
        "",
        f"- **Run ID:** `{summary['run_id']}`",
        f"- **Cutoff / Holdout Quarantine:** Strictly `< {summary['cutoff']} IST` (zero holdout rows read)",
        f"- **Benchmark:** `{summary['nifty_source']}`",
        f"- **Total Configs Evaluated:** `{summary['total_configs_tested']}` across 3 universes",
        f"- **Passing Configs (Hard Gate):** `{summary['passing_configs_count']}`",
        f"- **Explicit Verdict:** **`{summary['verdict']}`**",
        "",
        "## Hard Pass Gate Criteria (at Rs 50,000 notional, `capped_3bps_20inr`, 15 bps slippage = ~25.63 bps all-in)",
        "- Executed trades `>= 150`",
        "- Net expectancy `>= +15.0 bps/trade` AND `>= +0.08R` net",
        "- Positive net P&L in `>= 4 of 6` calendar quarters (`2025Q1`..`2026Q2`)",
        "- Long & Short sides both `>= 20` trades and `>= 0.0 bps` net in Universe A (`fno_*`)",
        "",
        "## Best Configuration per Universe (`trades >= 150` prioritized)",
        "",
    ]
    for u_name, top in summary.get("best_by_universe", {}).items():
        lines.extend([
            f"### `{u_name}`",
            f"- **Config:** `{top['config_id']}`",
            f"- **Gate Pass:** `{top['gate_pass']}` | **Trades:** `{top['trades']}` (`Long={top['long_trades']}`, `Short={top['short_trades']}`) | **Win Rate:** `{top['win_rate_net_15']*100:.1f}%` | **Profit Factor:** `{top['profit_factor_15']}`",
            f"- **Gross:** `{top['gross_bps']} bps` (`{top['gross_r']} R`) | **Net @50k (15 bps slip):** `{top['net_bps_50k_15']} bps` (`{top['net_r_50k_15']} R`) | **Avg Win/Loss R:** `{top['avg_win_r_15']} / {top['avg_loss_r_15']}`",
            f"- **Slippage Sensitivity @50k (0 / 10 / 15 / 25 bps):** `{top['net_bps_50k_0']}` / `{top['net_bps_50k_10']}` / `{top['net_bps_50k_15']}` / `{top['net_bps_50k_25']}` bps (flat Rs 20 @15bps: `{top['net_bps_50k_flat20_15']}` bps)",
            f"- **Slippage Sensitivity @2L (0 / 10 / 15 / 25 bps):** `{top['net_bps_200k_0']}` / `{top['net_bps_200k_10']}` / `{top['net_bps_200k_15']}` / `{top['net_bps_200k_25']}` bps",
            f"- **Long vs Short @50k (15 bps slip):** Long `{top['long_net_bps_15']}` bps (`n={top['long_trades']}`), Short `{top['short_net_bps_15']}` bps (`n={top['short_trades']}`)",
            f"- **Positive Quarters:** `{top['pos_quarters']} / 6`",
            "",
            "| Quarter | Trades | Gross bps | Net bps (50k, 15bps slip) | Net P&L INR |",
            "|---|---:|---:|---:|---:|",
        ])
        for q in top.get("quarterly", []):
            lines.append(f"| {q['quarter']} | {q['trades']} | {q['gross_bps']} | {q['net_bps_50k_15']} | {q['net_pnl_inr_50k_15']} |")
        lines.append("")

    if not grid_df.empty:
        lines.extend(["## Top 15 Configs Overall (by Net bps @50k, 15 bps slip, `trades >= 150`)", ""])
        sub = grid_df.loc[grid_df["trades"] >= GATE_MIN_TRADES].head(15)
        if sub.empty:
            sub = grid_df.head(15)
        lines.append("| Config | Trades | Gross bps | Net@50k(15) | Net R | Win% | PF | PosQ | Gate |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---|")
        for r in sub.itertuples(index=False):
            lines.append(
                f"| `{r.config_id}` | {r.trades} | {r.gross_bps} | {r.net_bps_50k_15} | {r.net_r_50k_15} | {r.win_rate_net_15*100:.1f}% | {r.profit_factor_15} | {r.pos_quarters}/6 | {r.gate_pass} |"
            )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--drive-root", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--run-id", default="local")
    args = ap.parse_args()
    summary = run_discovery(Path(args.drive_root), Path(args.output_dir), args.run_id)
    print(f"SIP_ORB_VERDICT={summary['verdict']} passing={summary['passing_configs_count']}/{summary['total_configs_tested']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
