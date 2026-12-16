#!/usr/bin/env python3
"""Phase 0 inventory and universe-eligibility audit (strictly pre-cutoff < 2026-05-07)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import features_5m as F  # noqa: E402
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
FIELDS = ["Open", "High", "Low", "Close"]


def compute_daily_eligibility(
    df: pd.DataFrame,
    market_close: pd.Series,
) -> pd.DataFrame:
    """Compute strictly causal (shifted 1 session) daily liquidity and ATR14% eligibility."""
    if df.empty:
        return pd.DataFrame()
    x = df.loc[df.index < CUTOFF].sort_index()
    if x.empty:
        return pd.DataFrame()
    mins = x.index.hour * 60 + x.index.minute
    x = x.loc[(mins >= 9 * 60 + 20) & (mins <= 15 * 60 + 30)]
    if x.empty:
        return pd.DataFrame()

    day = x.index.normalize()
    price_ok = np.isfinite(x[FIELDS]).all(axis=1) & x[FIELDS].gt(0).all(axis=1) & x["High"].ge(x["Low"])
    vol_ok = np.isfinite(x["Volume"]) & x["Volume"].ge(0)
    observed = price_ok & vol_ok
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
    # Require valid daily OHLC and prior close to form TR
    tr = tr.where(daily["high"].notna() & daily["low"].notna() & prev_c.notna())
    atr14_sma = tr.rolling(14, min_periods=14).mean()
    atr14_ema = tr.ewm(alpha=1.0 / 14.0, adjust=False, min_periods=14).mean()

    prior = pd.DataFrame(
        {
            "adtv_20d_inr": trailing20["turnover"].mean().shift(1),
            "prev_close": daily["close"].shift(1),
            "zero_vol_bar_share_20d": (trailing20["zero"].sum() / trailing20["bars"].sum()).shift(1),
            "atr_14d": atr14_sma.shift(1),
            "atr_14d_pct": (atr14_sma / daily["close"]).shift(1),
            "atr_14d_ema_pct": (atr14_ema / daily["close"]).shift(1),
        },
        index=calendar,
    )
    eval_mask = (prior.index >= EVAL_START) & (prior.index < CUTOFF)
    out = prior.loc[eval_mask].copy()
    # Keep only sessions where the symbol actually has bars in the session
    eval_days = daily.index[daily["bars"].notna() & (daily.index >= EVAL_START) & (daily.index < CUTOFF)]
    return out.reindex(eval_days)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--drive-root", required=True)
    ap.add_argument("--output-dir", required=True)
    args = ap.parse_args()

    root = Path(args.drive_root)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load NIFTY50 5m from Kaggle CSV if available, else close-only parquet
    nifty_csv = root / "Kaggle_5m_Equity_Source" / "NIFTY 50_5minute.csv"
    if nifty_csv.is_file():
        nifty_df = load_raw_context_csv(nifty_csv, cutoff=True)
        nifty_source = "Kaggle_5m_Equity_Source/NIFTY 50_5minute.csv"
    else:
        nifty_pq = root / "production_data/nse_official/intraday_seed/olo_5m_archive/symbols/symbol=__NIFTY50__/nifty50_5m_merged_close_only.parquet"
        nifty_df = _frame(nifty_pq)
        nifty_df = nifty_df.loc[nifty_df.index < CUTOFF]
        nifty_source = "nifty50_5m_merged_close_only.parquet"

    market_close = nifty_df["Close"].groupby(nifty_df.index.normalize()).last().dropna()
    market_close = market_close.loc[market_close.index < CUTOFF]

    fno_indexed, fno_raw, fno_sources, fno_audit = load_fno_tables(root)
    archive_names = archive_symbol_names(root)
    paths = local_archive_paths(root)

    fno_union_pre = set(fno_raw["_sym_norm"].dropna().unique().tolist()) if not fno_raw.empty else set()
    archive_set = set(archive_names)
    missing_fno = sorted(fno_union_pre - archive_set)
    overlap_fno = sorted(fno_union_pre & archive_set)

    # Evaluate eligibility across all downloaded archive symbols
    stats_rows: list[dict[str, Any]] = []
    daily_records: list[pd.DataFrame] = []

    for sym, path in sorted(paths.items()):
        try:
            df = _frame(path)
            df = df.loc[df.index < CUTOFF]
        except Exception as exc:
            stats_rows.append({"symbol": sym, "error": f"{type(exc).__name__}: {exc}"})
            continue
        if df.empty:
            continue
        elig = compute_daily_eligibility(df, market_close)
        if elig.empty:
            continue
        elig = elig.copy()
        elig["symbol"] = sym
        elig["session"] = elig.index
        # Causal FNO membership check (strictly prior session within 7d)
        fno_sym = fno_indexed.get(sym)
        if fno_sym is not None:
            fno_res = F._fno_asof(pd.DatetimeIndex(elig.index), fno_sym)
            elig["fno_available"] = (fno_res["fno_available"].to_numpy() == 1.0)
        else:
            elig["fno_available"] = False
        daily_records.append(elig.reset_index(drop=True))

    panel = pd.concat(daily_records, ignore_index=True) if daily_records else pd.DataFrame()

    def summarize_mask(mask: pd.Series) -> dict[str, Any]:
        if panel.empty:
            return {"unique_symbols": 0, "symbol_sessions": 0, "sessions": 0}
        sub = panel.loc[mask]
        if sub.empty:
            return {"unique_symbols": 0, "symbol_sessions": 0, "sessions": 0}
        per_day = sub.groupby("session")["symbol"].nunique()
        return {
            "unique_symbols": int(sub["symbol"].nunique()),
            "symbol_sessions": int(len(sub)),
            "sessions_with_eligible": int(len(per_day)),
            "per_session_min": int(per_day.min()),
            "per_session_median": float(per_day.median()),
            "per_session_mean": round(float(per_day.mean()), 2),
            "per_session_max": int(per_day.max()),
        }

    base_liq = (
        panel["adtv_20d_inr"].ge(25.0 * 1e7)
        & panel["prev_close"].ge(100.0)
        & panel["zero_vol_bar_share_20d"].le(0.02)
    ) if not panel.empty else pd.Series(dtype=bool)
    atr20 = panel["atr_14d_pct"].ge(0.02) if not panel.empty else pd.Series(dtype=bool)
    atr20_ema = panel["atr_14d_ema_pct"].ge(0.02) if not panel.empty else pd.Series(dtype=bool)
    fno_ok = panel["fno_available"].eq(True) if not panel.empty else pd.Series(dtype=bool)

    audit = {
        "cutoff": CUTOFF_STR,
        "eval_start": "2025-01-02",
        "nifty_source": nifty_source,
        "archive_symbols_total": len(archive_names),
        "archive_parquets_loaded": len(paths),
        "fno_sources": fno_sources,
        "fno_pre_cutoff_symbols_total": len(fno_union_pre),
        "archive_fno_overlap_count": len(overlap_fno),
        "missing_fno_symbols_count": len(missing_fno),
        "missing_fno_symbols_sample": missing_fno[:30],
        "eligibility_summary": {
            "universe_A_fno_liq_no_atr": summarize_mask(fno_ok & base_liq),
            "universe_A_fno_liq_atr2pct_sma": summarize_mask(fno_ok & base_liq & atr20),
            "universe_A_fno_liq_atr2pct_ema": summarize_mask(fno_ok & base_liq & atr20_ema),
            "universe_B_archive_liq_no_atr": summarize_mask(base_liq),
            "universe_B_archive_liq_atr2pct_sma": summarize_mask(base_liq & atr20),
            "universe_B_archive_liq_atr2pct_ema": summarize_mask(base_liq & atr20_ema),
        },
        "load_errors": stats_rows[:20],
    }

    # Include Drive inventory JSON if workflow generated it
    drive_inv_path = root / "research_meta" / "phase0_drive_inventory.json"
    if drive_inv_path.is_file():
        audit["drive_inventory"] = json.loads(drive_inv_path.read_text())

    write_json(out_dir / "phase0_inventory.json", audit)
    print("PHASE0_AUDIT_SUMMARY=" + json.dumps(audit["eligibility_summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
