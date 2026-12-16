#!/usr/bin/env python3
"""Multi-week NSE delivery signal backtest using corporate-action-adjusted cash history.

1. Downloads official NSE MTO daily delivery files (2016-01-01 .. 2026-05-06)
   for canonical trading sessions in ALL_NSE_CASH_EQUITY_ADJUSTED_2016_20260506.parquet.
2. Consolidates them to a single deterministic research-series delivery parquet.
3. Joins delivery onto CA-adjusted cash equity, adjusts `delivery_qty` by `adj_factor`,
   computes 5d/10d/20d compounded forward returns (masked across demergers, rights,
   and >21-day trading gaps), and evaluates cross-sectional Rank IC + quintile spreads.
"""
from __future__ import annotations

import argparse
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import requests

from nse_corporate_actions_layer import (
    DEFAULT_ADJUSTED_OUT,
    DEFAULT_CACHE_DIR,
    compute_multiweek_forward_returns,
)
from nse_delivery_data_layer import (
    RESEARCH_SERIES,
    SERIES_PRIORITY,
    fetch_mto_delivery_day,
)

DELIVERY_DIR = DEFAULT_CACHE_DIR / "delivery_full"
DELIVERY_MASTER = DEFAULT_CACHE_DIR / "nse_delivery_2016_20260506.parquet"
OUT_REPORT = DEFAULT_CACHE_DIR / "multiweek_delivery_signal_results.json"

_THREAD_LOCAL = threading.local()


def _thread_session() -> requests.Session:
    s = getattr(_THREAD_LOCAL, "session", None)
    if s is None:
        s = requests.Session()
        _THREAD_LOCAL.session = s
    return s


def canonical_dates_from_adjusted(
    adjusted_path: Path = DEFAULT_ADJUSTED_OUT,
    max_date: date = date(2026, 5, 6),
) -> list[date]:
    con = duckdb.connect()
    p_sql = str(adjusted_path).replace("'", "''")
    df = con.execute(
        f"""
        SELECT DISTINCT CAST(date AS DATE) AS d
        FROM read_parquet('{p_sql}')
        WHERE date <= DATE '{max_date.isoformat()}'
        ORDER BY d
        """
    ).df()
    con.close()
    return [pd.Timestamp(x).date() for x in df["d"]]


def _fetch_one_day(d: date) -> tuple[date, str, int, str]:
    out_path = DELIVERY_DIR / f"delivery_{d:%Y%m%d}.parquet"
    if out_path.exists() and out_path.stat().st_size > 0:
        return d, "SKIP", 0, "exists"
    frame, status, msg = fetch_mto_delivery_day(
        d, session=_thread_session(), retries=3, timeout=25
    )
    if status == "OK" and not frame.empty:
        tmp = out_path.with_suffix(".tmp.parquet")
        frame.to_parquet(tmp, index=False)
        tmp.replace(out_path)
        return d, "OK", len(frame), msg
    return d, status, 0, msg


def sync_delivery_archive(
    adjusted_path: Path = DEFAULT_ADJUSTED_OUT,
    max_date: date = date(2026, 5, 6),
    workers: int = 8,
) -> None:
    DELIVERY_DIR.mkdir(parents=True, exist_ok=True)
    dates = canonical_dates_from_adjusted(adjusted_path, max_date)
    pending = [
        d for d in dates if not (DELIVERY_DIR / f"delivery_{d:%Y%m%d}.parquet").exists()
    ]
    print(
        f"Delivery sync: total_dates={len(dates):,} already_cached={len(dates)-len(pending):,} pending={len(pending):,}",
        flush=True,
    )
    if not pending:
        return

    ok = missing = empty = err = 0
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_fetch_one_day, d): d for d in pending}
        for i, fut in enumerate(as_completed(futs), 1):
            d, st, n_rows, msg = fut.result()
            if st == "OK":
                ok += 1
            elif st == "MISSING":
                missing += 1
            elif st == "EMPTY":
                empty += 1
            else:
                err += 1
                print(f"ERROR {d}: {msg}", flush=True)
            if i % 200 == 0 or i == len(pending):
                elapsed = time.time() - t0
                print(
                    f"[{i}/{len(pending)}] elapsed={elapsed:.1f}s ok={ok} missing={missing} empty={empty} err={err}",
                    flush=True,
                )


def consolidate_delivery_archive(
    max_date: date = date(2026, 5, 6),
    out_path: Path = DELIVERY_MASTER,
) -> Path:
    pattern = str(DELIVERY_DIR / "delivery_*.parquet").replace("'", "''")
    con = duckdb.connect()
    con.execute("PRAGMA threads=8")
    out_sql = str(out_path).replace("'", "''")
    con.execute(
        f"""
        COPY (
            WITH raw AS (
                SELECT
                    UPPER(TRIM(CAST(symbol AS VARCHAR))) AS symbol,
                    CAST(TRY_CAST(date AS DATE) AS DATE) AS date,
                    UPPER(TRIM(CAST(series AS VARCHAR))) AS series,
                    CAST(traded_qty AS DOUBLE) AS traded_qty,
                    CAST(delivery_qty AS DOUBLE) AS delivery_qty,
                    CAST(delivery_pct AS DOUBLE) AS delivery_pct,
                    CASE UPPER(TRIM(CAST(series AS VARCHAR)))
                        WHEN 'EQ' THEN 0
                        WHEN 'BE' THEN 1
                        WHEN 'BZ' THEN 2
                        WHEN 'SM' THEN 3
                        WHEN 'ST' THEN 4
                        WHEN 'SZ' THEN 5
                        ELSE 99
                    END AS sp
                FROM read_parquet('{pattern}', union_by_name=True)
                WHERE TRY_CAST(date AS DATE) <= DATE '{max_date.isoformat()}'
                  AND UPPER(TRIM(CAST(series AS VARCHAR))) IN ('EQ','BE','BZ','SM','ST','SZ')
                  AND symbol IS NOT NULL
            )
            SELECT symbol, date, series, traded_qty, delivery_qty, delivery_pct
            FROM raw
            QUALIFY ROW_NUMBER() OVER (
                PARTITION BY symbol, date
                ORDER BY sp ASC, series ASC
            ) = 1
            ORDER BY date, symbol
        ) TO '{out_sql}' (FORMAT PARQUET, COMPRESSION ZSTD)
        """
    )
    cnt = con.execute(f"SELECT COUNT(*), COUNT(DISTINCT date) FROM read_parquet('{out_sql}')").fetchone()
    con.close()
    print(f"Consolidated delivery master: {out_path} rows={cnt[0]:,} dates={cnt[1]:,}", flush=True)
    return out_path


def _newey_west_tstat(series: pd.Series, max_lag: int) -> float:
    x = pd.to_numeric(series, errors="coerce").dropna().to_numpy(dtype=float)
    n = len(x)
    if n < 10:
        return np.nan
    mu = float(np.mean(x))
    e = x - mu
    gamma0 = float(np.dot(e, e) / n)
    var = gamma0
    for lag in range(1, min(max_lag, n - 1) + 1):
        w = 1.0 - lag / (max_lag + 1.0)
        cov = float(np.dot(e[lag:], e[:-lag]) / n)
        var += 2.0 * w * cov
    se = np.sqrt(max(var, 1e-18) / n)
    return float(mu / se) if se > 0 else np.nan


def run_multiweek_signal_test(
    adjusted_path: Path = DEFAULT_ADJUSTED_OUT,
    delivery_path: Path = DELIVERY_MASTER,
    min_price: float = 10.0,
    min_adv_inr: float = 5_000_000.0,
) -> dict:
    print("Loading adjusted cash equity & delivery master via DuckDB...", flush=True)
    con = duckdb.connect()
    con.execute("PRAGMA threads=8")
    adj_sql = str(adjusted_path).replace("'", "''")
    del_sql = str(delivery_path).replace("'", "''")
    df = con.execute(
        f"""
        SELECT
            a.security_uid,
            a.symbol,
            a.date,
            a.series,
            a.close,
            a.adj_close,
            a.adj_factor,
            a.adj_volume,
            a.traded_value,
            a.adv_20d_inr,
            a.prev_trade_gap_days,
            a.is_demerger_ex,
            a.is_rights_ex,
            a.is_return_clean,
            a.ret_total,
            d.delivery_qty,
            d.delivery_pct
        FROM read_parquet('{adj_sql}') a
        LEFT JOIN read_parquet('{del_sql}') d
          ON a.symbol = d.symbol
         AND a.date = d.date
        ORDER BY a.security_uid, a.date
        """
    ).df()
    con.close()

    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    print(
        f"Joined rows={len(df):,} delivery_coverage={df['delivery_pct'].notna().mean()*100:.2f}%",
        flush=True,
    )

    # Compute forward total returns masked across demergers, rights, and >21-day gaps.
    df = compute_multiweek_forward_returns(df, horizons=(5, 10, 20), max_gap_days=21)

    # Adjust raw delivery_qty by adj_factor so splits do not create false quantity spikes.
    df["adj_delivery_qty"] = df["delivery_qty"] / df["adj_factor"]
    df["delivery_value"] = (df["delivery_pct"] / 100.0) * df["traded_value"]

    g = df.groupby("security_uid", sort=False)
    dp_ma20 = g["delivery_pct"].transform(lambda s: s.rolling(20, min_periods=10).mean())
    dp_std20 = g["delivery_pct"].transform(lambda s: s.rolling(20, min_periods=10).std())
    dq_ma20 = g["adj_delivery_qty"].transform(lambda s: s.rolling(20, min_periods=10).mean())
    dv_ma20 = g["delivery_value"].transform(lambda s: s.rolling(20, min_periods=10).mean())
    vol_ma20 = g["adj_volume"].transform(lambda s: s.rolling(20, min_periods=10).mean())

    df["delivery_pct_z20"] = (df["delivery_pct"] - dp_ma20) / dp_std20.replace(0, np.nan)
    df["adj_delivery_qty_ratio20"] = df["adj_delivery_qty"] / dq_ma20.replace(0, np.nan)
    df["delivery_val_ratio20"] = df["delivery_value"] / dv_ma20.replace(0, np.nan)
    df["vol_ratio20"] = df["adj_volume"] / vol_ma20.replace(0, np.nan)
    df["ret_5d_past"] = g["adj_close"].transform(lambda s: s / s.shift(5) - 1.0)
    df["ret_20d_past"] = g["adj_close"].transform(lambda s: s / s.shift(20) - 1.0)

    # Composite signals:
    # 1) delivery_accumulation: high delivery% surprise + high delivery turnover surge
    df["sig_deliv_pct"] = df["delivery_pct"]
    df["sig_deliv_z20"] = df["delivery_pct_z20"]
    df["sig_deliv_val_surge"] = np.log1p(df["delivery_val_ratio20"].clip(lower=0, upper=20))
    df["sig_deliv_combo"] = (
        0.5 * df["delivery_pct_z20"].clip(-4, 4)
        + 0.5 * np.log1p(df["adj_delivery_qty_ratio20"].clip(lower=0, upper=20))
    )
    # 2) delivery_up_day: delivery surge conditional on positive day return
    df["sig_deliv_up"] = df["delivery_pct_z20"].clip(-4, 4) * np.sign(df["ret_total"].fillna(0.0))
    # 3) contrarian / pullback delivery: high delivery% z20 on down-5d pullback
    df["sig_deliv_pullback"] = df["delivery_pct_z20"].clip(-4, 4) - 0.5 * df["ret_5d_past"].clip(-0.3, 0.3) * 10.0

    # Liquid & clean point-in-time filter
    elig = df[
        df["is_return_clean"]
        & (df["close"] >= min_price)
        & (df["adv_20d_inr"] >= min_adv_inr)
        & df["delivery_pct"].notna()
    ].copy()
    print(
        f"Eligible liquid clean panel: rows={len(elig):,} syms={elig['security_uid'].nunique():,} "
        f"dates={elig['date'].nunique():,}",
        flush=True,
    )

    signals = [
        "sig_deliv_pct",
        "sig_deliv_z20",
        "sig_deliv_val_surge",
        "sig_deliv_combo",
        "sig_deliv_up",
        "sig_deliv_pullback",
    ]
    horizons = (5, 10, 20)

    print("\n=== 1. CROSS-SECTIONAL SPEARMAN RANK IC (LIQUID CLEAN UNIVERSE) ===")
    ic_rows = []
    for sig in signals:
        for h in horizons:
            col = f"fwd_ret_{h}d"
            sub = elig[["date", sig, col]].dropna()
            # Rank within each date then Pearson correlation = fast vectorized Spearman IC
            sub["rs"] = sub.groupby("date")[sig].rank(pct=True)
            sub["ry"] = sub.groupby("date")[col].rank(pct=True)
            cnt = sub.groupby("date").size()
            valid_dates = cnt[cnt >= 30].index
            sub = sub[sub["date"].isin(valid_dates)]
            sub["rs_c"] = sub["rs"] - sub.groupby("date")["rs"].transform("mean")
            sub["ry_c"] = sub["ry"] - sub.groupby("date")["ry"].transform("mean")
            num = (sub["rs_c"] * sub["ry_c"]).groupby(sub["date"]).sum()
            den = np.sqrt(
                (sub["rs_c"] ** 2).groupby(sub["date"]).sum()
                * (sub["ry_c"] ** 2).groupby(sub["date"]).sum()
            )
            ic_s = (num / den.replace(0, np.nan)).dropna()
            mean_ic = float(ic_s.mean())
            std_ic = float(ic_s.std())
            nw_t = _newey_west_tstat(ic_s, max_lag=h)
            pct_pos = float((ic_s > 0).mean() * 100.0)
            ic_rows.append(
                {
                    "signal": sig,
                    "horizon_d": h,
                    "n_dates": len(ic_s),
                    "mean_ic": round(mean_ic, 5),
                    "ic_ir": round(mean_ic / std_ic, 3) if std_ic > 0 else np.nan,
                    "nw_tstat": round(nw_t, 2),
                    "pct_pos": round(pct_pos, 1),
                }
            )
    ic_df = pd.DataFrame(ic_rows)
    print(ic_df.to_string(index=False))

    # Non-overlapping rebalance quintile portfolio test (every h sessions)
    print("\n=== 2. NON-OVERLAPPING QUINTILE SPREADS (Q5 - Q1, EQUAL-WEIGHT) ===")
    all_dates = sorted(elig["date"].unique())
    q_rows = []
    for sig in signals:
        for h in horizons:
            col = f"fwd_ret_{h}d"
            reb_dates = set(all_dates[::h])
            sub = elig[elig["date"].isin(reb_dates)][["date", sig, col]].dropna().copy()
            sub["q"] = sub.groupby("date")[sig].transform(
                lambda s: pd.qcut(s.rank(method="first"), 5, labels=[1, 2, 3, 4, 5])
                if len(s) >= 50
                else np.nan
            )
            sub = sub.dropna(subset=["q"])
            qret = sub.groupby(["date", "q"], observed=True)[col].mean().unstack("q")
            if 1 not in qret.columns or 5 not in qret.columns:
                continue
            spread = (qret[5] - qret[1]).dropna()
            q5_ex = (qret[5] - sub.groupby("date")[col].mean()).dropna()
            ann_factor = 252.0 / h
            sr_spread = float(spread.mean() / spread.std() * np.sqrt(ann_factor)) if spread.std() > 0 else np.nan
            t_spread = float(spread.mean() / (spread.std() / np.sqrt(len(spread)))) if spread.std() > 0 else np.nan
            q_rows.append(
                {
                    "signal": sig,
                    "horizon_d": h,
                    "periods": len(spread),
                    "q1_mean_%": round(float(qret[1].mean() * 100), 3),
                    "q5_mean_%": round(float(qret[5].mean() * 100), 3),
                    "q5_ex_univ_%": round(float(q5_ex.mean() * 100), 3),
                    "spread_%": round(float(spread.mean() * 100), 3),
                    "spread_sharpe": round(sr_spread, 2),
                    "spread_t": round(t_spread, 2),
                    "win_%": round(float((spread > 0).mean() * 100), 1),
                }
            )
    q_df = pd.DataFrame(q_rows)
    print(q_df.to_string(index=False))

    # Year-by-year breakdown for top IC signal at 20d
    best_20 = ic_df[ic_df["horizon_d"] == 20].sort_values("nw_tstat", key=lambda s: s.abs(), ascending=False).iloc[0]["signal"]
    print(f"\n=== 3. YEAR-BY-YEAR BREAKDOWN FOR TOP 20D SIGNAL: {best_20} ===")
    sub20 = elig[elig["date"].isin(set(all_dates[::20]))][["date", best_20, "fwd_ret_20d"]].dropna().copy()
    sub20["q"] = sub20.groupby("date")[best_20].transform(
        lambda s: pd.qcut(s.rank(method="first"), 5, labels=[1, 2, 3, 4, 5]) if len(s) >= 50 else np.nan
    )
    sub20 = sub20.dropna(subset=["q"])
    qret20 = sub20.groupby(["date", "q"], observed=True)["fwd_ret_20d"].mean().unstack("q")
    qret20["univ"] = sub20.groupby("date")["fwd_ret_20d"].mean()
    qret20["spread"] = qret20[5] - qret20[1]
    qret20["q5_ex"] = qret20[5] - qret20["univ"]
    qret20["year"] = qret20.index.year
    yr = qret20.groupby("year").agg(
        periods=("spread", "count"),
        q1_pct=("1", lambda s: round(float(s.mean() * 100), 2)) if "1" in qret20.columns else (1, lambda s: round(float(s.mean() * 100), 2)),
        q5_pct=(5, lambda s: round(float(s.mean() * 100), 2)),
        q5_ex_pct=("q5_ex", lambda s: round(float(s.mean() * 100), 2)),
        spread_pct=("spread", lambda s: round(float(s.mean() * 100), 2)),
        win_pct=("spread", lambda s: round(float((s > 0).mean() * 100), 1)),
    )
    print(yr.to_string())

    return {"ic": ic_rows, "quintiles": q_rows, "best_20d_signal": best_20}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fetch-delivery", action="store_true")
    ap.add_argument("--consolidate", action="store_true")
    ap.add_argument("--run-test", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--min-price", type=float, default=10.0)
    ap.add_argument("--min-adv-inr", type=float, default=5_000_000.0)
    args = ap.parse_args()

    if args.fetch_delivery:
        sync_delivery_archive(workers=args.workers)
    if args.consolidate or (args.fetch_delivery and not DELIVERY_MASTER.exists()):
        consolidate_delivery_archive()
    if args.run_test:
        run_multiweek_signal_test(
            min_price=args.min_price,
            min_adv_inr=args.min_adv_inr,
        )


if __name__ == "__main__":
    main()
