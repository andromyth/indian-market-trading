#!/usr/bin/env python3
"""Purged expanding walk-forward test comparing:
  1. Pure univariate smoothed delivery baseline (deliv_ma10 / deliv_ma20)
  2. Existing repo price+volume+1d-delivery features (Ridge & HGBR)
  3. Expanded multi-factor + smoothed delivery features (Ridge & HGBR)
  4. Interpretable linear blend (smoothed delivery + 60d momentum)

Evaluated strictly OOS across 2019..2026-05-06 (21-session purge before each test year)
on NON_FNO EQ ADV>=20M with t+1 open execution, top50_buf(50/150), inv_vol (5% cap),
and 35 bps round-trip NSE delivery transaction costs. Holdout >2026-05-06 untouched.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from delivery_alpha_net_and_neutral_test import (
    fast_spearman_ic,
    load_panel,
    prepare_features_and_open_returns,
)
from delivery_portfolio_risk_audit import run_portfolio_audit
from delivery_smoothed_and_fno_test import attach_pit_fno_flag


def build_multifactor_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute split-adjusted repo + smoothed delivery features strictly PIT."""
    out = df.sort_values(["security_uid", "date"]).reset_index(drop=True).copy()
    g = out.groupby("security_uid", sort=False)

    # Split-adjusted OHLCV ratios & returns
    c = out["adj_close"]
    v = out["adj_volume"]
    dp = out["delivery_pct"]
    dq = out["delivery_qty"] / out["adj_factor"]

    for n in (1, 3, 6, 12, 24, 48, 60):
        out[f"ret_{n}"] = g["adj_close"].transform(lambda s: s / s.shift(n) - 1.0)

    # Clean RSI14 & ATR14%
    diff_c = g["adj_close"].diff()
    gain = diff_c.clip(lower=0.0).groupby(out["security_uid"], sort=False).transform(lambda s: s.rolling(14, min_periods=14).mean())
    loss = (-diff_c.clip(upper=0.0)).groupby(out["security_uid"], sort=False).transform(lambda s: s.rolling(14, min_periods=14).mean())
    rs = gain / loss.replace(0.0, np.nan)
    out["rsi14"] = np.where(loss == 0, 100.0, 100.0 - 100.0 / (1.0 + rs))

    prev_c = g["adj_close"].shift(1)
    tr = pd.concat(
        [
            out["adj_high"] - out["adj_low"],
            (out["adj_high"] - prev_c).abs(),
            (out["adj_low"] - prev_c).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.groupby(out["security_uid"], sort=False).transform(
        lambda s: s.ewm(alpha=1.0 / 14.0, adjust=False, min_periods=14).mean()
    )
    out["atr_pct14"] = atr14 / c.replace(0.0, np.nan)

    ma20 = g["adj_close"].transform(lambda s: s.rolling(20, min_periods=20).mean())
    ma50 = g["adj_close"].transform(lambda s: s.rolling(50, min_periods=50).mean())
    vma20 = g["adj_volume"].transform(lambda s: s.rolling(20, min_periods=20).mean())
    vstd20 = g["adj_volume"].transform(lambda s: s.rolling(20, min_periods=20).std())

    out["ma20_ratio"] = c / ma20.replace(0.0, np.nan) - 1.0
    out["ma50_ratio"] = c / ma50.replace(0.0, np.nan) - 1.0
    out["volume_ratio"] = v / vma20.replace(0.0, np.nan)
    out["volume_z20"] = (v - vma20) / vstd20.replace(0.0, np.nan)
    out["range_pct"] = (out["adj_high"] - out["adj_low"]) / c.replace(0.0, np.nan)
    out["body_pct"] = (c - out["adj_open"]) / out["adj_open"].replace(0.0, np.nan)

    # Repo 1d delivery features (with split-adjusted delivery_qty)
    dp_prev = g["delivery_pct"].shift(1)
    dp_ma20 = g["delivery_pct"].transform(lambda s: s.rolling(20, min_periods=10).mean())
    dp_std20 = g["delivery_pct"].transform(lambda s: s.rolling(20, min_periods=10).std())
    dq_ma20 = dq.groupby(out["security_uid"], sort=False).transform(lambda s: s.rolling(20, min_periods=10).mean())
    dq_std20 = dq.groupby(out["security_uid"], sort=False).transform(lambda s: s.rolling(20, min_periods=10).std())

    out["delivery_pct_change_1"] = dp - dp_prev
    out["delivery_pct_ratio20"] = dp / dp_ma20.replace(0.0, np.nan)
    out["delivery_pct_z20"] = (dp - dp_ma20) / dp_std20.replace(0.0, np.nan)
    out["delivery_qty_ratio20"] = dq / dq_ma20.replace(0.0, np.nan)
    out["delivery_qty_z20"] = (dq - dq_ma20) / dq_std20.replace(0.0, np.nan)

    # New smoothed delivery features
    out["deliv_ma5"] = g["delivery_pct"].transform(lambda s: s.rolling(5, min_periods=3).mean())
    out["deliv_ma10"] = g["delivery_pct"].transform(lambda s: s.rolling(10, min_periods=5).mean())
    out["deliv_ma20"] = dp_ma20
    out["deliv_ema10"] = g["delivery_pct"].transform(lambda s: s.ewm(span=10, min_periods=5).mean())
    return out


def walkforward_predict(
    elig: pd.DataFrame,
    features: list[str],
    target_col: str,
    model_kind: str,
    *,
    oos_years: tuple[int, ...] = (2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026),
    purge_days: int = 21,
) -> pd.Series:
    """Expanding walk-forward ranker with 21-session purge gap before each test year."""
    work = elig[["date", target_col] + features].copy()
    # Cross-sectional percentile target (0..1) so market regime shifts do not dominate MSE
    work["_y_rank"] = work.groupby("date")[target_col].rank(pct=True) - 0.5
    preds = pd.Series(np.nan, index=elig.index, dtype=float)

    all_dates = sorted(work["date"].unique())
    date_to_idx = {d: i for i, d in enumerate(all_dates)}

    for yr in oos_years:
        test_mask = work["date"].dt.year == yr
        if not test_mask.any():
            continue
        first_test_date = work.loc[test_mask, "date"].min()
        cutoff_idx = max(0, date_to_idx[first_test_date] - purge_days)
        if cutoff_idx == 0:
            continue
        purge_cutoff_date = all_dates[cutoff_idx]

        train_mask = (work["date"] < purge_cutoff_date) & work["_y_rank"].notna()
        tr_df = work.loc[train_mask]
        te_df = work.loc[test_mask]

        # Downsample training rows to every 5th session for fast, non-redundant fitting
        tr_dates = sorted(tr_df["date"].unique())[::5]
        tr_sub = tr_df[tr_df["date"].isin(set(tr_dates))]

        X_tr = tr_sub[features].to_numpy(dtype=float)
        y_tr = tr_sub["_y_rank"].to_numpy(dtype=float)
        X_te = te_df[features].to_numpy(dtype=float)

        if model_kind == "ridge":
            # Clip extreme feature outliers at 1%/99% from training distribution
            lo, hi = np.nanpercentile(X_tr, [1, 99], axis=0)
            X_tr = np.clip(X_tr, lo, hi)
            X_te = np.clip(X_te, lo, hi)
            mdl = Pipeline(
                [
                    ("imp", SimpleImputer(strategy="median")),
                    ("sc", StandardScaler()),
                    ("reg", Ridge(alpha=500.0)),
                ]
            )
        elif model_kind == "hgbr":
            mdl = HistGradientBoostingRegressor(
                max_iter=150,
                max_depth=4,
                min_samples_leaf=200,
                learning_rate=0.05,
                l2_regularization=10.0,
                random_state=42,
            )
        else:
            raise ValueError(model_kind)

        mdl.fit(X_tr, y_tr)
        preds.loc[test_mask] = mdl.predict(X_te)

    return preds


def main() -> None:
    print("Loading panel + PIT F&O + building multi-factor features...", flush=True)
    df = load_panel()
    df = attach_pit_fno_flag(df)
    df = df[(df["series"] == "EQ") & (~df["is_fno_pit"])].copy()
    df = prepare_features_and_open_returns(df, horizons=(10, 20), max_gap_days=21)
    df = build_multifactor_features(df)

    elig = df[
        df["is_return_clean"]
        & (df["series"] == "EQ")
        & (~df["is_fno_pit"])
        & (df["close"] >= 20.0)
        & (df["adv_20d_inr"] >= 20_000_000.0)
        & df["delivery_pct"].notna()
    ].copy()
    print(f"NON_FNO_ADV20M clean rows={len(elig):,} syms={elig['security_uid'].nunique():,}", flush=True)

    repo_features = [
        "ret_1", "ret_3", "ret_6", "ret_12", "ret_24", "ret_48",
        "rsi14", "atr_pct14", "ma20_ratio", "ma50_ratio",
        "volume_ratio", "volume_z20", "range_pct", "body_pct",
        "delivery_pct", "delivery_pct_change_1", "delivery_pct_ratio20",
        "delivery_pct_z20", "delivery_qty_ratio20", "delivery_qty_z20",
    ]
    full_features = repo_features + [
        "ret_60", "vol_20d", "log_adv20",
        "deliv_ma5", "deliv_ma10", "deliv_ma20", "deliv_ema10",
    ]

    # Simple 2-factor rule: 0.70 rank(deliv_ma10) + 0.30 rank(ret_60)
    elig["blend_ma10_mom60"] = (
        0.70 * elig.groupby("date")["deliv_ma10"].rank(pct=True)
        + 0.30 * elig.groupby("date")["ret_60"].rank(pct=True)
    )
    elig["blend_ma20_lowvol"] = (
        0.70 * elig.groupby("date")["deliv_ma20"].rank(pct=True)
        + 0.30 * (1.0 - elig.groupby("date")["vol_20d"].rank(pct=True))
    )

    for h in (10, 20):
        print(f"\nFitting walk-forward models for horizon h={h}d (2019..2026-05-06 OOS)...", flush=True)
        tgt = f"fwd_o2o_{h}d"
        elig[f"repo_ridge_{h}d"] = walkforward_predict(elig, repo_features, tgt, "ridge")
        elig[f"repo_hgbr_{h}d"] = walkforward_predict(elig, repo_features, tgt, "hgbr")
        elig[f"full_ridge_{h}d"] = walkforward_predict(elig, full_features, tgt, "ridge")
        elig[f"full_hgbr_{h}d"] = walkforward_predict(elig, full_features, tgt, "hgbr")

    # Compare strictly on the identical OOS window 2019-01-01 .. 2026-05-06
    oos = elig[elig["date"] >= pd.Timestamp("2019-01-01")].copy()
    print(f"\nOOS window (2019-01-01..2026-05-06): rows={len(oos):,} dates={oos['date'].nunique():,}", flush=True)

    for h in (10, 20):
        sigs = [
            "deliv_ma10",
            "deliv_ma20",
            "blend_ma10_mom60",
            "blend_ma20_lowvol",
            f"repo_ridge_{h}d",
            f"repo_hgbr_{h}d",
            f"full_ridge_{h}d",
            f"full_hgbr_{h}d",
        ]
        print(f"\n=== 1. OOS SPEARMAN IC COMPARISON (2019..2026-05-06, h={h}d) ===")
        ic_rows = [fast_spearman_ic(oos, s, f"fwd_o2o_{h}d", h) for s in sigs]
        print(pd.DataFrame(ic_rows).to_string(index=False))

        print(f"\n=== 2. OOS PORTFOLIO COMPARISON (top50_buf, inv_vol 5% cap, 35 bps RT, h={h}d) ===")
        p_rows = []
        for s in sigs:
            summary, _ = run_portfolio_audit(
                oos, s, h, mode="topN_buf", top_n=50, exit_n=150, weighting="inv_vol", cost_bps=35.0
            )
            p_rows.append(summary)
        cols = [
            "sig", "h", "ann_to_x", "net35_cagr_%", "univ_cagr_%", "nifty_cagr_%",
            "sr", "sortino", "mdd_%", "calmar", "beta_nifty", "ir_nifty", "ir_univ",
        ]
        print(pd.DataFrame(p_rows)[cols].to_string(index=False))


if __name__ == "__main__":
    main()
