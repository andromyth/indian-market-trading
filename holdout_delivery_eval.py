#!/usr/bin/env python3
"""Single-shot true out-of-sample holdout evaluation (2026-05-07 .. 2026-12-15)
for frozen Non-F&O smoothed delivery candidates (blend_ma10_mom60, deliv_ma10, deliv_ma20).
"""
from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from delivery_alpha_net_and_neutral_test import (
    fast_spearman_ic,
    load_panel,
    prepare_features_and_open_returns,
)
from multiweek_delivery_signal_test import (
    consolidate_delivery_archive,
    sync_delivery_archive,
)
from nse_corporate_actions_layer import (
    DEFAULT_CA_RAW_PATH,
    DEFAULT_CACHE_DIR,
    DEFAULT_CASH_MASTER,
    apply_corporate_actions,
    build_continuity_table,
    fetch_all_nse_corporate_actions,
    map_ca_to_security_uid,
)
from nse_data_layer import fetch_index_history
from walkforward_multifactor_delivery_test import build_multifactor_features

HOLDOUT_END = date(2026, 12, 15)
HOLDOUT_START = date(2026, 5, 7)

CA_FULL_PATH = DEFAULT_CACHE_DIR / "nse_corporate_actions_2016_20261215.parquet"
ADJ_FULL_PATH = DEFAULT_CACHE_DIR / "ALL_NSE_CASH_EQUITY_ADJUSTED_2016_20261215.parquet"
DELIV_FULL_PATH = DEFAULT_CACHE_DIR / "nse_delivery_2016_20261215.parquet"
FNO_HIST_PATH = DEFAULT_CACHE_DIR / "fno_daily_features_history_2016_2026.parquet"
FNO_2026_PATH = DEFAULT_CACHE_DIR / "fno_daily_features_2026.parquet"


def prepare_holdout_data(workers: int = 10) -> None:
    if not CA_FULL_PATH.exists():
        ca_pre = pd.read_parquet(DEFAULT_CA_RAW_PATH)
        ca_post = fetch_all_nse_corporate_actions(HOLDOUT_START, HOLDOUT_END)
        ca_all = (
            pd.concat([ca_pre, ca_post], ignore_index=True)
            .drop_duplicates(subset=["symbol", "series", "isin", "ex_date", "subject"])
            .reset_index(drop=True)
        )
        ca_all.to_parquet(CA_FULL_PATH, index=False)
        print(f"Saved CA full archive: {CA_FULL_PATH} rows={len(ca_all):,} (post={len(ca_post):,})", flush=True)

    ca_all = pd.read_parquet(CA_FULL_PATH)
    cash, uid_pairs = build_continuity_table(DEFAULT_CASH_MASTER, HOLDOUT_END)
    ca_mapped = map_ca_to_security_uid(ca_all, uid_pairs)
    adj = apply_corporate_actions(cash, ca_mapped)
    adj.to_parquet(ADJ_FULL_PATH, index=False)
    print(f"Saved adjusted full cash equity: {ADJ_FULL_PATH} rows={len(adj):,}", flush=True)

    sync_delivery_archive(adjusted_path=ADJ_FULL_PATH, max_date=HOLDOUT_END, workers=workers)
    consolidate_delivery_archive(max_date=HOLDOUT_END, out_path=DELIV_FULL_PATH)


def audit_holdout_residuals() -> None:
    con = duckdb.connect()
    p_sql = str(ADJ_FULL_PATH).replace("'", "''")
    print("\n=== HOLDOUT CA & RESIDUAL AUDIT (2026-05-07 .. 2026-12-15) ===")
    print(
        con.execute(
            f"""
            SELECT
                COUNT(*) AS rows,
                COUNT(DISTINCT date) AS sessions,
                SUM(CASE WHEN ca_split_bonus_factor != 1.0 THEN 1 ELSE 0 END) AS sb_events,
                SUM(CASE WHEN ca_dividend_cash > 0 THEN 1 ELSE 0 END) AS div_events,
                SUM(CASE WHEN is_demerger_ex THEN 1 ELSE 0 END) AS demerger_events,
                SUM(CASE WHEN ret_raw < -0.30 THEN 1 ELSE 0 END) AS raw_drops_gt30,
                SUM(CASE WHEN is_return_clean AND ret_total < -0.30 AND close >= 10.0 AND adv_20d_inr >= 20e6 THEN 1 ELSE 0 END) AS liq_clean_drops_gt30,
                SUM(CASE WHEN is_return_clean AND ret_total > 0.50 AND close >= 10.0 AND adv_20d_inr >= 20e6 THEN 1 ELSE 0 END) AS liq_clean_jumps_gt50
            FROM read_parquet('{p_sql}')
            WHERE date >= DATE '2026-05-07'
            """
        )
        .df()
        .to_string(index=False)
    )
    outliers = con.execute(
        f"""
        SELECT symbol, isin, date, round(close, 2) AS close, round(adv_20d_inr/1e6, 1) AS adv_m,
               ca_split_bonus_factor AS sb, round(ca_dividend_cash, 2) AS div,
               round(ret_raw, 4) AS ret_raw, round(ret_total, 4) AS ret_total
        FROM read_parquet('{p_sql}')
        WHERE date >= DATE '2026-05-07'
          AND is_return_clean AND close >= 10.0 AND adv_20d_inr >= 20e6
          AND (ret_total < -0.30 OR ret_total > 0.50)
        ORDER BY ret_total ASC
        """
    ).df()
    con.close()
    print(f"Holdout liquid clean outliers (drop>30% or jump>50%): {len(outliers)}")
    if len(outliers):
        print(outliers.to_string(index=False))


def attach_full_pit_fno(df: pd.DataFrame) -> pd.DataFrame:
    con = duckdb.connect()
    h_sql = str(FNO_HIST_PATH).replace("'", "''")
    c_sql = str(FNO_2026_PATH).replace("'", "''")
    fno = con.execute(
        f"""
        SELECT DISTINCT
            UPPER(TRIM(CAST(symbol AS VARCHAR))) AS symbol,
            CAST(TRY_CAST(date AS DATE) AS DATE) AS date,
            1 AS is_fno_pit
        FROM read_parquet('{h_sql}')
        WHERE TRY_CAST(date AS DATE) < DATE '2026-01-01'
          AND COALESCE(fno_available, 0) > 0
        UNION
        SELECT DISTINCT
            UPPER(TRIM(CAST(symbol AS VARCHAR))) AS symbol,
            CAST(TRY_CAST(date AS DATE) AS DATE) AS date,
            1 AS is_fno_pit
        FROM read_parquet('{c_sql}')
        WHERE TRY_CAST(date AS DATE) BETWEEN DATE '2026-01-01' AND DATE '2026-12-15'
          AND COALESCE(fno_available, 0) > 0
        """
    ).df()
    con.close()
    fno["date"] = pd.to_datetime(fno["date"]).dt.normalize()
    out = df.merge(fno, on=["symbol", "date"], how="left")
    out["is_fno_pit"] = out["is_fno_pit"].fillna(0).astype(bool)
    return out


def eval_holdout_segment(
    elig: pd.DataFrame,
    sig: str,
    horizon: int,
    *,
    continuous_from_start: bool = True,
    cost_bps: float = 35.0,
) -> tuple[dict, pd.DataFrame]:
    """Run top50_buf(50/150) inv_vol (5% cap), either continuously from 2016 or fresh on 2026-05-07."""
    ret_col = f"fwd_o2o_{horizon}d"
    sub_all = elig if continuous_from_start else elig[elig["date"] >= pd.Timestamp(HOLDOUT_START)]
    dates = sorted(sub_all["date"].unique())
    reb_dates = dates[::horizon]

    idx = fetch_index_history("^NSEI", date(2016, 1, 1), HOLDOUT_END, allow_latest_missing_end=True)
    idx["date"] = pd.to_datetime(idx["date"]).dt.normalize()
    idx = idx.sort_values("date").drop_duplicates("date").reset_index(drop=True)
    idx["nifty_fwd"] = idx["open"].shift(-(1 + horizon)) / idx["open"].shift(-1) - 1.0
    nifty_map = idx.set_index("date")["nifty_fwd"].to_dict()

    cols = ["date", "security_uid", "symbol", sig, ret_col, "vol_20d", "adv_20d_inr"]
    by_date = {
        d: g.dropna(subset=[sig, ret_col])
        for d, g in sub_all[sub_all["date"].isin(reb_dates)][cols].groupby("date")
    }

    held_weights: dict[str, float] = {}
    rows = []
    for d in reb_dates:
        g = by_date.get(d)
        if g is None or len(g) < 50:
            continue
        g = g.sort_values(sig, ascending=False).reset_index(drop=True)
        g["rank"] = np.arange(1, len(g) + 1)
        rank_map = dict(zip(g["security_uid"], g["rank"]))
        kept = [s for s in held_weights if rank_map.get(s, 10**9) <= 150]
        kept_set = set(kept)
        target_syms = list(kept)
        for s in g["security_uid"]:
            if len(target_syms) >= 50:
                break
            if s not in kept_set:
                target_syms.append(s)
                kept_set.add(s)

        sub = g[g["security_uid"].isin(target_syms)].copy()
        med_vol = sub["vol_20d"].median()
        fb_vol = float(med_vol) if pd.notna(med_vol) and med_vol > 0 else 0.02
        inv = (1.0 / sub["vol_20d"].fillna(fb_vol).clip(lower=0.005)).to_numpy(dtype=float)
        raw_w = inv / inv.sum()
        for _ in range(5):
            over = raw_w > 0.05
            if not over.any():
                break
            excess = (raw_w[over] - 0.05).sum()
            raw_w[over] = 0.05
            under = ~over
            if under.any() and raw_w[under].sum() > 0:
                raw_w[under] += excess * (raw_w[under] / raw_w[under].sum())

        w_new = dict(zip(sub["security_uid"], raw_w))
        all_s = set(held_weights) | set(w_new)
        to = 0.5 * sum(abs(w_new.get(s, 0.0) - held_weights.get(s, 0.0)) for s in all_s)
        if not held_weights:
            to = 0.5

        ret_map = dict(zip(sub["security_uid"], sub[ret_col]))
        gross_ret = sum(w * ret_map[s] for s, w in w_new.items())
        net_ret = gross_ret - (cost_bps / 10000.0) * to
        denom = 1.0 + gross_ret
        held_weights = {s: w * (1.0 + ret_map[s]) / denom for s, w in w_new.items()} if denom > 0 else w_new

        rows.append(
            {
                "date": d,
                "to_1way": to,
                "gross_ret": gross_ret,
                "net_ret": net_ret,
                "univ_ret": float(g[ret_col].mean()),
                "nifty_ret": float(nifty_map.get(d, np.nan)),
            }
        )

    res = pd.DataFrame(rows)
    ho = res[res["date"] >= pd.Timestamp(HOLDOUT_START)].copy()
    nr = ho["net_ret"].to_numpy()
    gr = ho["gross_ret"].to_numpy()
    ur = ho["univ_ret"].to_numpy()
    nf = ho["nifty_ret"].to_numpy()
    valid_nf = np.isfinite(nf)
    ann = 252.0 / horizon

    eq_n = np.cumprod(1.0 + nr)
    eq_g = np.cumprod(1.0 + gr)
    eq_u = np.cumprod(1.0 + ur)
    eq_nf = np.cumprod(1.0 + np.where(valid_nf, nf, 0.0))

    mdd_n = float((eq_n / np.maximum.accumulate(eq_n) - 1.0).min() * 100.0)
    mdd_nf = float((eq_nf / np.maximum.accumulate(eq_nf) - 1.0).min() * 100.0)
    sr_n = float(nr.mean() / nr.std() * np.sqrt(ann)) if nr.std() > 0 else np.nan
    diff_u = nr - ur
    diff_nf = nr[valid_nf] - nf[valid_nf]

    return {
        "signal": sig,
        "h": horizon,
        "state": "continuous" if continuous_from_start else "fresh_may7",
        "periods": len(ho),
        "start": ho["date"].min().date().isoformat(),
        "end": ho["date"].max().date().isoformat(),
        "avg_to_%": round(float(ho["to_1way"].mean() * 100), 1),
        "gross_%": round(float((eq_g[-1] - 1) * 100), 2),
        "net35_%": round(float((eq_n[-1] - 1) * 100), 2),
        "univ_%": round(float((eq_u[-1] - 1) * 100), 2),
        "nifty_%": round(float((eq_nf[-1] - 1) * 100), 2),
        "ex_univ_%": round(float(((eq_n[-1] - eq_u[-1])) * 100), 2),
        "ex_nifty_%": round(float(((eq_n[-1] - eq_nf[-1])) * 100), 2),
        "sr": round(sr_n, 2),
        "mdd_%": round(mdd_n, 1),
        "nifty_mdd_%": round(mdd_nf, 1),
        "win_univ_%": round(float((diff_u > 0).mean() * 100), 1),
        "win_nifty_%": round(float((diff_nf > 0).mean() * 100), 1),
    }, ho


def run_holdout_eval() -> None:
    print("Loading full 2016..2026-12-15 panel + PIT F&O...", flush=True)
    df = load_panel(ADJ_FULL_PATH, DELIV_FULL_PATH)
    df = attach_full_pit_fno(df)
    df = df[(df["series"] == "EQ") & (~df["is_fno_pit"])].copy()
    df = prepare_features_and_open_returns(df, horizons=(10, 20), max_gap_days=21)
    df = build_multifactor_features(df)

    elig = df[
        df["is_return_clean"]
        & (df["close"] >= 20.0)
        & (df["adv_20d_inr"] >= 20_000_000.0)
        & df["delivery_pct"].notna()
    ].copy()
    elig["blend_ma10_mom60"] = (
        0.70 * elig.groupby("date")["deliv_ma10"].rank(pct=True)
        + 0.30 * elig.groupby("date")["ret_60"].rank(pct=True)
    )

    ho_only = elig[elig["date"] >= pd.Timestamp(HOLDOUT_START)].copy()
    print(
        f"Holdout (2026-05-07..2026-12-15) NON_FNO_ADV20M rows={len(ho_only):,} "
        f"syms={ho_only['security_uid'].nunique():,} dates={ho_only['date'].nunique():,}",
        flush=True,
    )

    print("\n=== 1. HOLDOUT OOS SPEARMAN RANK IC (2026-05-07 .. 2026-12-15) ===")
    ic_rows = []
    for sig in ["blend_ma10_mom60", "deliv_ma10", "deliv_ma20", "ret_60"]:
        for h in (10, 20):
            ic_rows.append(fast_spearman_ic(ho_only, sig, f"fwd_o2o_{h}d", h))
    print(pd.DataFrame(ic_rows).to_string(index=False))

    print("\n=== 2. HOLDOUT OOS PORTFOLIO PERFORMANCE (top50_buf, inv_vol 5% cap, 35 bps RT) ===")
    p_rows = []
    for sig in ["blend_ma10_mom60", "deliv_ma10", "deliv_ma20"]:
        for h in (10, 20):
            for cont in (True, False):
                s, ts = eval_holdout_segment(elig, sig, h, continuous_from_start=cont, cost_bps=35.0)
                p_rows.append(s)
                if sig == "blend_ma10_mom60" and cont:
                    print(f"\n--- Period-by-period holdout log: {sig} h={h}d (continuous) ---")
                    log_df = ts.copy()
                    for c in ("to_1way", "gross_ret", "net_ret", "univ_ret", "nifty_ret"):
                        log_df[c] = (log_df[c] * 100).round(2)
                    print(log_df.to_string(index=False))
    print("\n=== SUMMARY TABLE ===")
    print(pd.DataFrame(p_rows).to_string(index=False))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepare", action="store_true")
    ap.add_argument("--audit", action="store_true")
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()

    if args.prepare:
        prepare_holdout_data(workers=args.workers)
    if args.audit:
        audit_holdout_residuals()
    if args.eval:
        run_holdout_eval()


if __name__ == "__main__":
    main()
