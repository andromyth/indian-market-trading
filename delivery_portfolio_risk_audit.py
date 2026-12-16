#!/usr/bin/env python3
"""Risk, weighting, capacity, Nifty 50 beta/IR, and year-by-year stability audit
for Non-F&O smoothed NSE delivery candidates (<= 2026-05-06, holdout untouched).
"""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from delivery_alpha_net_and_neutral_test import (
    load_panel,
    orthogonalize_signals_by_date,
    prepare_features_and_open_returns,
)
from delivery_smoothed_and_fno_test import attach_pit_fno_flag
from nse_data_layer import fetch_index_history


def load_nifty50_open_returns(
    rebalance_dates: list[pd.Timestamp],
    horizon: int,
) -> pd.Series:
    idx = fetch_index_history("^NSEI", date(2016, 1, 1), date(2026, 5, 6))
    idx["date"] = pd.to_datetime(idx["date"]).dt.normalize()
    idx = idx.sort_values("date").drop_duplicates("date").reset_index(drop=True)
    # Match open[t+1] -> open[t+1+h] aligned to equity trading dates
    idx["next_open"] = idx["open"].shift(-1)
    idx["exit_open"] = idx["open"].shift(-(1 + horizon))
    idx["nifty_fwd"] = idx["exit_open"] / idx["next_open"] - 1.0
    m = idx.set_index("date")["nifty_fwd"]
    return pd.Series([m.get(d, np.nan) for d in rebalance_dates], index=rebalance_dates)


def run_portfolio_audit(
    elig: pd.DataFrame,
    sig: str,
    horizon: int,
    *,
    mode: str,  # 'topQ_buf' or 'topN_buf'
    top_n: int = 50,
    exit_n: int = 150,
    enter_pct: float = 0.20,
    exit_pct: float = 0.40,
    weighting: str = "ew",  # 'ew' or 'inv_vol'
    max_weight: float = 0.05,
    cost_bps: float = 35.0,
) -> tuple[dict, pd.DataFrame]:
    ret_col = f"fwd_o2o_{horizon}d"
    dates = sorted(elig["date"].unique())
    reb_dates = dates[::horizon]
    nifty_s = load_nifty50_open_returns(reb_dates, horizon)

    cols = ["date", "security_uid", sig, ret_col, "vol_20d", "adv_20d_inr"]
    by_date = {
        d: g.dropna(subset=[sig, ret_col])
        for d, g in elig[elig["date"].isin(reb_dates)][cols].groupby("date")
    }

    held_weights: dict[str, float] = {}
    records: list[dict] = []

    for d in reb_dates:
        g = by_date.get(d)
        if g is None or len(g) < 50:
            continue
        g = g.sort_values(sig, ascending=False).reset_index(drop=True)
        n = len(g)
        g["rank"] = np.arange(1, n + 1)
        g["pct_rank"] = g["rank"] / n

        if mode == "topQ_buf":
            k_target = max(1, int(round(n * enter_pct)))
            pct_map = dict(zip(g["security_uid"], g["pct_rank"]))
            kept = [s for s in held_weights if pct_map.get(s, 9.9) <= exit_pct]
            kept_set = set(kept)
            target_syms = list(kept)
            for s in g["security_uid"]:
                if len(target_syms) >= k_target:
                    break
                if s not in kept_set:
                    target_syms.append(s)
                    kept_set.add(s)
        elif mode == "topN_buf":
            rank_map = dict(zip(g["security_uid"], g["rank"]))
            kept = [s for s in held_weights if rank_map.get(s, 10**9) <= exit_n]
            kept_set = set(kept)
            target_syms = list(kept)
            for s in g["security_uid"]:
                if len(target_syms) >= top_n:
                    break
                if s not in kept_set:
                    target_syms.append(s)
                    kept_set.add(s)
        else:
            raise ValueError(mode)

        sub = g[g["security_uid"].isin(target_syms)].copy()
        if weighting == "ew":
            raw_w = np.ones(len(sub), dtype=float) / len(sub)
        elif weighting == "inv_vol":
            med_vol = sub["vol_20d"].median()
            fallback_vol = float(med_vol) if pd.notna(med_vol) and med_vol > 0 else 0.02
            v = sub["vol_20d"].fillna(fallback_vol).clip(lower=0.005)
            inv = (1.0 / v).to_numpy(dtype=float)
            raw_w = inv / inv.sum()
            # Cap single-stock weight iteratively
            for _ in range(5):
                over = raw_w > max_weight
                if not over.any():
                    break
                excess = (raw_w[over] - max_weight).sum()
                raw_w[over] = max_weight
                under = ~over
                if under.any() and raw_w[under].sum() > 0:
                    raw_w[under] += excess * (raw_w[under] / raw_w[under].sum())
        else:
            raise ValueError(weighting)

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

        eff_n = float(1.0 / np.sum(raw_w ** 2))
        adv_cr = sub["adv_20d_inr"] / 1e7
        records.append(
            {
                "date": d,
                "n_held": len(sub),
                "eff_n": eff_n,
                "max_w": float(raw_w.max()),
                "med_adv_cr": float(adv_cr.median()),
                "p10_adv_cr": float(adv_cr.quantile(0.10)),
                "to_1way": to,
                "gross_ret": gross_ret,
                "net_ret": net_ret,
                "univ_ret": float(g[ret_col].mean()),
                "nifty_ret": float(nifty_s.get(d, np.nan)),
            }
        )

    res = pd.DataFrame(records)
    ann = 252.0 / horizon
    years = len(res) / ann
    nr = res["net_ret"].to_numpy()
    ur = res["univ_ret"].to_numpy()
    nf = res["nifty_ret"].to_numpy()
    valid_nf = np.isfinite(nf)

    eq_n = np.cumprod(1.0 + nr)
    eq_u = np.cumprod(1.0 + ur)
    eq_nf = np.cumprod(1.0 + np.where(valid_nf, nf, 0.0))

    cagr_n = (eq_n[-1] ** (1.0 / years) - 1.0) * 100.0
    cagr_u = (eq_u[-1] ** (1.0 / years) - 1.0) * 100.0
    cagr_nf = (eq_nf[-1] ** (1.0 / years) - 1.0) * 100.0

    sr_n = float(nr.mean() / nr.std() * np.sqrt(ann))
    down = np.minimum(nr, 0.0)
    down_std = float(np.sqrt(np.mean(down ** 2)))
    sortino_n = float(nr.mean() / down_std * np.sqrt(ann)) if down_std > 0 else np.nan
    mdd_n = float((eq_n / np.maximum.accumulate(eq_n) - 1.0).min() * 100.0)
    mdd_nf = float((eq_nf / np.maximum.accumulate(eq_nf) - 1.0).min() * 100.0)
    calmar_n = cagr_n / abs(mdd_n) if mdd_n < 0 else np.nan

    # Beta & IR vs Nifty 50
    cov = np.cov(nr[valid_nf], nf[valid_nf])
    beta_nf = float(cov[0, 1] / cov[1, 1]) if cov[1, 1] > 0 else np.nan
    diff_nf = nr[valid_nf] - nf[valid_nf]
    ir_nf = float(diff_nf.mean() / diff_nf.std() * np.sqrt(ann)) if diff_nf.std() > 0 else np.nan
    diff_u = nr - ur
    ir_u = float(diff_u.mean() / diff_u.std() * np.sqrt(ann)) if diff_u.std() > 0 else np.nan

    summary = {
        "sig": sig,
        "h": horizon,
        "mode": mode if mode == "topQ_buf" else f"top{top_n}_buf",
        "wt": weighting,
        "n_held": round(float(res["n_held"].mean()), 0),
        "eff_n": round(float(res["eff_n"].mean()), 0),
        "p10_adv_cr": round(float(res["p10_adv_cr"].median()), 2),
        "ann_to_x": round(float(res["to_1way"].mean() * ann), 2),
        "net35_cagr_%": round(cagr_n, 2),
        "univ_cagr_%": round(cagr_u, 2),
        "nifty_cagr_%": round(cagr_nf, 2),
        "sr": round(sr_n, 2),
        "sortino": round(sortino_n, 2),
        "mdd_%": round(mdd_n, 1),
        "nifty_mdd_%": round(mdd_nf, 1),
        "calmar": round(calmar_n, 2),
        "beta_nifty": round(beta_nf, 2),
        "ir_nifty": round(ir_nf, 2),
        "ir_univ": round(ir_u, 2),
    }
    return summary, res


def main() -> None:
    df = load_panel()
    df = attach_pit_fno_flag(df)
    df = prepare_features_and_open_returns(df, horizons=(10, 20), max_gap_days=21)

    g = df.groupby("security_uid", sort=False)
    df["deliv_ma10"] = g["delivery_pct"].transform(lambda s: s.rolling(10, min_periods=5).mean())
    df["deliv_ma20"] = g["delivery_pct"].transform(lambda s: s.rolling(20, min_periods=10).mean())

    elig_5m = df[
        df["is_return_clean"]
        & (df["series"] == "EQ")
        & (~df["is_fno_pit"])
        & (df["close"] >= 10.0)
        & (df["adv_20d_inr"] >= 5_000_000.0)
        & df["delivery_pct"].notna()
    ].copy()
    elig_5m = orthogonalize_signals_by_date(elig_5m, ["deliv_ma10", "deliv_ma20"])
    elig_20m = elig_5m[(elig_5m["adv_20d_inr"] >= 20_000_000.0) & (elig_5m["close"] >= 20.0)].copy()

    print(
        f"Non-F&O ADV>=5M rows={len(elig_5m):,} syms={elig_5m['security_uid'].nunique():,} | "
        f"Non-F&O ADV>=20M rows={len(elig_20m):,} syms={elig_20m['security_uid'].nunique():,}",
        flush=True,
    )

    configs = [
        ("ADV>=20M", elig_20m, "deliv_ma10", 10, "topN_buf", "ew"),
        ("ADV>=20M", elig_20m, "deliv_ma10", 10, "topN_buf", "inv_vol"),
        ("ADV>=20M", elig_20m, "deliv_ma20", 20, "topN_buf", "ew"),
        ("ADV>=20M", elig_20m, "deliv_ma20", 20, "topN_buf", "inv_vol"),
        ("ADV>=20M", elig_20m, "deliv_ma20", 20, "topQ_buf", "ew"),
        ("ADV>=20M", elig_20m, "deliv_ma20", 20, "topQ_buf", "inv_vol"),
        ("ADV>=20M", elig_20m, "resid_deliv_ma20", 20, "topQ_buf", "inv_vol"),
        ("ADV>=5M", elig_5m, "deliv_ma10", 10, "topN_buf", "inv_vol"),
        ("ADV>=5M", elig_5m, "deliv_ma20", 20, "topQ_buf", "inv_vol"),
        ("ADV>=5M", elig_5m, "resid_deliv_ma20", 20, "topQ_buf", "inv_vol"),
    ]

    rows = []
    saved_series: dict[str, pd.DataFrame] = {}
    for univ_lbl, sub, sig, h, mode, wt in configs:
        s, ts = run_portfolio_audit(sub, sig, h, mode=mode, top_n=50, exit_n=150, weighting=wt, cost_bps=35.0)
        s["univ"] = univ_lbl
        rows.append(s)
        saved_series[f"{univ_lbl}_{sig}_{h}_{mode}_{wt}"] = ts

    res_df = pd.DataFrame(rows)
    cols_order = [
        "univ", "sig", "h", "mode", "wt", "n_held", "eff_n", "p10_adv_cr", "ann_to_x",
        "net35_cagr_%", "univ_cagr_%", "nifty_cagr_%", "sr", "sortino", "mdd_%", "nifty_mdd_%", "calmar",
        "beta_nifty", "ir_nifty", "ir_univ",
    ]
    print("\n=== 1. PORTFOLIO RISK, WEIGHTING & NIFTY 50 BENCHMARK AUDIT (35 BPS RT) ===")
    print(res_df[cols_order].to_string(index=False))

    # Year-by-year net return for top two ADV>=20M inv_vol candidates
    for key in ["ADV>=20M_deliv_ma10_10_topN_buf_inv_vol", "ADV>=20M_deliv_ma20_20_topQ_buf_inv_vol"]:
        ts = saved_series[key].copy()
        ts["year"] = ts["date"].dt.year
        yr = ts.groupby("year").apply(
            lambda g: pd.Series({
                "periods": len(g),
                "net35_%": round(((1 + g["net_ret"]).prod() - 1) * 100, 1),
                "univ_%": round(((1 + g["univ_ret"]).prod() - 1) * 100, 1),
                "nifty_%": round(((1 + g["nifty_ret"].fillna(0)).prod() - 1) * 100, 1),
                "ex_nifty_%": round((((1 + g["net_ret"]).prod() - (1 + g["nifty_ret"].fillna(0)).prod()) * 100), 1),
            }),
            include_groups=False,
        )
        print(f"\n=== 2. YEAR-BY-YEAR NET COMPOUNDED RETURN: {key} ===")
        print(yr.to_string())


if __name__ == "__main__":
    main()
