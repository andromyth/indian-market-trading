#!/usr/bin/env python3
"""Factor-neutralization and net-of-cost long-only evaluation of NSE delivery signals.

Tests strictly <= 2026-05-06 (holdout untouched) on EQ-series cash equities with
realistic t+1 open execution, cross-sectional orthogonalization against size,
volatility, and past returns, hysteresis buffering, and NSE delivery transaction costs.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from multiweek_delivery_signal_test import DELIVERY_MASTER, _newey_west_tstat
from nse_corporate_actions_layer import DEFAULT_ADJUSTED_OUT


def load_panel(
    adjusted_path: Path = DEFAULT_ADJUSTED_OUT,
    delivery_path: Path = DELIVERY_MASTER,
) -> pd.DataFrame:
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
            a.open,
            a.close,
            a.adj_open,
            a.adj_high,
            a.adj_low,
            a.adj_close,
            a.adj_factor,
            a.adj_volume,
            a.traded_value,
            a.adv_20d_inr,
            a.prev_trade_gap_days,
            a.ca_dividend_cash,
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
    return df


def prepare_features_and_open_returns(
    df: pd.DataFrame,
    *,
    horizons: tuple[int, ...] = (5, 10, 20),
    max_gap_days: int = 21,
) -> pd.DataFrame:
    out = df.sort_values(["security_uid", "date"]).reset_index(drop=True).copy()
    g = out.groupby("security_uid", sort=False)

    # Clean single-session open-to-next-open total return:
    # From open[t] -> close[t] -> open[t+1] (accounting for any dividend on t+1).
    # We index it at day t (return earned from open[t] to open[t+1]), and shift(-1)
    # when forming forward returns starting at open[t+1].
    step_clean = (
        out["prev_trade_gap_days"].le(max_gap_days).fillna(False).to_numpy(dtype=bool)
        & (~out["is_demerger_ex"].astype(bool))
        & (~out["is_rights_ex"].astype(bool))
        & out["ret_total"].notna().to_numpy(dtype=bool)
    )
    next_clean = g["is_return_clean"].shift(-1).astype("boolean").fillna(False).to_numpy(dtype=bool)
    next_open = g["adj_open"].shift(-1)
    next_div_adj = g["ca_dividend_cash"].shift(-1).fillna(0.0) * g["adj_factor"].shift(-1).fillna(1.0)
    # Return from open[u] to open[u+1]
    open_step_ret = (next_open + next_div_adj) / out["adj_open"].replace(0, np.nan) - 1.0
    valid_open_step = (
        next_clean
        & (out["adj_open"] > 0)
        & (next_open > 0)
        & open_step_ret.gt(-0.99).fillna(False)
    )
    out["_open_step_log"] = np.where(valid_open_step, np.log1p(open_step_ret.clip(lower=-0.999999)), np.nan)

    # For decision at close[t], holding period starts at open[t+1] and ends at open[t+1+h].
    # That is the sum of _open_step_log over [t+1 .. t+h], i.e. reversed rolling sum of length h shifted by -1!
    for h in horizons:
        rev_sum = (
            out.iloc[::-1]
            .groupby("security_uid", sort=False)["_open_step_log"]
            .rolling(h, min_periods=h)
            .sum()
            .reset_index(level=0, drop=True)
            .reindex(out.index)
        )
        fwd_log = rev_sum.groupby(out["security_uid"], sort=False).shift(-1)
        out[f"fwd_o2o_{h}d"] = np.expm1(fwd_log)

    # Control variables strictly PIT at close[t]
    clean_ret = np.where(step_clean, out["ret_total"], np.nan)
    out["_clean_ret"] = clean_ret
    out["vol_20d"] = out.groupby("security_uid", sort=False)["_clean_ret"].transform(
        lambda s: s.rolling(20, min_periods=10).std()
    )
    out["log_adv20"] = np.log(out["adv_20d_inr"].clip(lower=1.0))

    # Past 5d / 20d compounded clean returns
    out["_clean_log_ret"] = np.where(step_clean, np.log1p(out["ret_total"].clip(lower=-0.999999)), np.nan)
    out["ret_5d_past"] = np.expm1(
        out.groupby("security_uid", sort=False)["_clean_log_ret"].transform(
            lambda s: s.rolling(5, min_periods=5).sum()
        )
    )
    out["ret_20d_past"] = np.expm1(
        out.groupby("security_uid", sort=False)["_clean_log_ret"].transform(
            lambda s: s.rolling(20, min_periods=15).sum()
        )
    )

    # Delivery signals
    dp_ma20 = g["delivery_pct"].transform(lambda s: s.rolling(20, min_periods=10).mean())
    dp_std20 = g["delivery_pct"].transform(lambda s: s.rolling(20, min_periods=10).std())
    out["sig_deliv_pct"] = out["delivery_pct"]
    out["sig_deliv_z20"] = (out["delivery_pct"] - dp_ma20) / dp_std20.replace(0, np.nan)
    out["sig_deliv_pullback"] = (
        out["sig_deliv_z20"].clip(-4, 4) - 0.5 * out["ret_5d_past"].clip(-0.3, 0.3) * 10.0
    )

    out = out.drop(columns=["_open_step_log", "_clean_ret", "_clean_log_ret"])
    return out


def orthogonalize_signals_by_date(
    elig: pd.DataFrame,
    signals: list[str],
    controls: list[str] = ["log_adv20", "vol_20d", "ret_5d_past", "ret_20d_past"],
) -> pd.DataFrame:
    """Cross-sectionally OLS-neutralize signals against controls per date."""
    work = elig.copy()
    for s in signals:
        work[f"resid_{s}"] = np.nan

    req = controls + signals
    valid_mask = work[req].notna().all(axis=1)
    sub = work.loc[valid_mask, ["date"] + req].copy()

    # Vectorize per-date z-score + OLS via numpy on grouped slices
    resid_arrays = {s: np.full(len(work), np.nan, dtype=float) for s in signals}
    work_pos = np.flatnonzero(valid_mask.to_numpy())

    # Sort indices by date for fast slice iteration
    dates_np = sub["date"].to_numpy()
    order = np.argsort(dates_np, kind="mergesort")
    dates_sorted = dates_np[order]
    pos_sorted = work_pos[order]
    X_all = sub[controls].to_numpy(dtype=float)[order]
    Y_all = sub[signals].to_numpy(dtype=float)[order]

    # Find date boundaries
    uniq_dates, start_idx = np.unique(dates_sorted, return_index=True)
    end_idx = np.append(start_idx[1:], len(dates_sorted))

    for a, b in zip(start_idx, end_idx):
        if b - a < 40:
            continue
        X = X_all[a:b]
        Y = Y_all[a:b]
        # Winsorize 1%/99% cross-sectionally then z-score
        lo_x, hi_x = np.percentile(X, [1, 99], axis=0)
        X = np.clip(X, lo_x, hi_x)
        mu_x = X.mean(axis=0)
        sd_x = np.where(X.std(axis=0) > 1e-12, X.std(axis=0), 1.0)
        Xz = np.column_stack([np.ones(b - a), (X - mu_x) / sd_x])

        lo_y, hi_y = np.percentile(Y, [1, 99], axis=0)
        Y = np.clip(Y, lo_y, hi_y)
        mu_y = Y.mean(axis=0)
        sd_y = np.where(Y.std(axis=0) > 1e-12, Y.std(axis=0), 1.0)
        Yz = (Y - mu_y) / sd_y

        coef, *_ = np.linalg.lstsq(Xz, Yz, rcond=None)
        res = Yz - Xz @ coef
        idx_target = pos_sorted[a:b]
        for j, s in enumerate(signals):
            resid_arrays[s][idx_target] = res[:, j]

    for s in signals:
        work[f"resid_{s}"] = resid_arrays[s]

    # Blend of orthogonalized level + z-score (z-scored per date first) when both are present
    if "resid_sig_deliv_pct" in work.columns and "resid_sig_deliv_z20" in work.columns:
        for col in ("resid_sig_deliv_pct", "resid_sig_deliv_z20"):
            work[f"_z_{col}"] = work.groupby("date")[col].transform(
                lambda s: (s - s.mean()) / s.std() if s.std() > 1e-12 else np.nan
            )
        work["resid_combo"] = 0.5 * work["_z_resid_sig_deliv_pct"] + 0.5 * work["_z_resid_sig_deliv_z20"]
        work = work.drop(columns=["_z_resid_sig_deliv_pct", "_z_resid_sig_deliv_z20"])
    return work


def fast_spearman_ic(elig: pd.DataFrame, sig: str, ret_col: str, horizon: int) -> dict:
    sub = elig[["date", sig, ret_col]].dropna().copy()
    cnt = sub.groupby("date").size()
    sub = sub[sub["date"].isin(cnt[cnt >= 30].index)]
    sub["rs"] = sub.groupby("date")[sig].rank(pct=True)
    sub["ry"] = sub.groupby("date")[ret_col].rank(pct=True)
    sub["rs_c"] = sub["rs"] - sub.groupby("date")["rs"].transform("mean")
    sub["ry_c"] = sub["ry"] - sub.groupby("date")["ry"].transform("mean")
    num = (sub["rs_c"] * sub["ry_c"]).groupby(sub["date"]).sum()
    den = np.sqrt(
        (sub["rs_c"] ** 2).groupby(sub["date"]).sum()
        * (sub["ry_c"] ** 2).groupby(sub["date"]).sum()
    )
    ic = (num / den.replace(0, np.nan)).dropna()
    return {
        "signal": sig,
        "h": horizon,
        "n_dates": len(ic),
        "mean_ic": round(float(ic.mean()), 4),
        "ic_ir": round(float(ic.mean() / ic.std()), 3) if ic.std() > 0 else np.nan,
        "nw_t": round(_newey_west_tstat(ic, horizon), 2),
        "pos_%": round(float((ic > 0).mean() * 100), 1),
    }


def simulate_long_only_portfolio(
    elig: pd.DataFrame,
    sig: str,
    horizon: int,
    *,
    mode: str = "top_q",  # 'top_q', 'top_n', 'top_n_buffer'
    top_n: int = 30,
    exit_rank: int = 90,
    cost_bps_list: tuple[float, ...] = (0.0, 25.0, 35.0, 50.0),
) -> dict:
    ret_col = f"fwd_o2o_{horizon}d"
    dates = sorted(elig["date"].unique())
    reb_dates = dates[::horizon]

    # Pre-index by date for fast lookup
    by_date = {
        d: g.dropna(subset=[sig, ret_col])
        for d, g in elig[elig["date"].isin(reb_dates)][["date", "security_uid", sig, ret_col]].groupby("date")
    }

    held_weights: dict[str, float] = {}
    gross_rets: list[float] = []
    univ_rets: list[float] = []
    turnovers: list[float] = []
    period_dates: list[pd.Timestamp] = []

    for d in reb_dates:
        g = by_date.get(d)
        if g is None or len(g) < max(50, top_n):
            continue
        g = g.sort_values(sig, ascending=False).reset_index(drop=True)
        g["rank"] = np.arange(1, len(g) + 1)
        univ_mean = float(g[ret_col].mean())

        if mode == "top_q":
            k = max(1, len(g) // 5)
            target_syms = list(g.loc[: k - 1, "security_uid"])
        elif mode == "top_n":
            target_syms = list(g.loc[: top_n - 1, "security_uid"])
        elif mode == "top_n_buffer":
            rank_map = dict(zip(g["security_uid"], g["rank"]))
            kept = [s for s in held_weights if rank_map.get(s, 10**9) <= exit_rank]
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

        w_new = {s: 1.0 / len(target_syms) for s in target_syms}

        # One-way turnover = 0.5 * sum |w_new - w_old|
        all_s = set(held_weights) | set(w_new)
        to = 0.5 * sum(abs(w_new.get(s, 0.0) - held_weights.get(s, 0.0)) for s in all_s)
        if not held_weights:
            to = 0.5  # initial entry

        ret_map = dict(zip(g["security_uid"], g[ret_col]))
        port_ret = sum(w * ret_map[s] for s, w in w_new.items())

        # Drifted weights at end of period for next rebalance turnover calculation
        denom = 1.0 + port_ret
        if denom > 0:
            held_weights = {s: w * (1.0 + ret_map[s]) / denom for s, w in w_new.items()}
        else:
            held_weights = w_new

        gross_rets.append(port_ret)
        univ_rets.append(univ_mean)
        turnovers.append(to)
        period_dates.append(d)

    gr = np.array(gross_rets, dtype=float)
    ur = np.array(univ_rets, dtype=float)
    to_arr = np.array(turnovers, dtype=float)
    ann_factor = 252.0 / horizon
    years = len(gr) / ann_factor if len(gr) else 1.0

    def _stats(r: np.ndarray) -> tuple[float, float, float]:
        if len(r) == 0:
            return np.nan, np.nan, np.nan
        eq = np.cumprod(1.0 + np.clip(r, -0.99, None))
        cagr = float(eq[-1] ** (1.0 / max(years, 0.1)) - 1.0)
        sr = float(r.mean() / r.std() * np.sqrt(ann_factor)) if r.std() > 0 else np.nan
        peak = np.maximum.accumulate(eq)
        mdd = float((eq / peak - 1.0).min())
        return cagr * 100.0, sr, mdd * 100.0

    u_cagr, u_sr, u_mdd = _stats(ur)
    g_cagr, g_sr, g_mdd = _stats(gr)
    row = {
        "signal": sig,
        "h": horizon,
        "mode": mode if mode != "top_n" else f"top{top_n}",
        "periods": len(gr),
        "avg_1way_to_%": round(float(to_arr.mean() * 100), 1),
        "ann_to_x": round(float(to_arr.mean() * ann_factor), 2),
        "univ_cagr_%": round(u_cagr, 2),
        "gross_cagr_%": round(g_cagr, 2),
        "gross_sr": round(g_sr, 2),
        "gross_mdd_%": round(g_mdd, 1),
    }
    for bps in cost_bps_list:
        if bps == 0:
            continue
        # Round-trip bps applied to 1-way turnover: cost = (bps / 10000) * to_arr
        net_r = gr - (bps / 10000.0) * to_arr
        n_cagr, n_sr, _ = _stats(net_r)
        ex_ann = n_cagr - u_cagr
        row[f"net_{int(bps)}bp_cagr_%"] = round(n_cagr, 2)
        row[f"net_{int(bps)}bp_sr"] = round(n_sr, 2)
        row[f"ex_{int(bps)}bp_%"] = round(ex_ann, 2)
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-price", type=float, default=10.0)
    ap.add_argument("--min-adv-inr", type=float, default=5_000_000.0)
    args = ap.parse_args()

    print("Loading adjusted cash + delivery master...", flush=True)
    df = load_panel()
    print("Preparing o2o returns and control factors...", flush=True)
    df = prepare_features_and_open_returns(df, horizons=(5, 10, 20), max_gap_days=21)

    signals = ["sig_deliv_pct", "sig_deliv_z20", "sig_deliv_pullback"]
    base_mask = (
        df["is_return_clean"]
        & (df["series"] == "EQ")
        & (df["close"] >= args.min_price)
        & (df["adv_20d_inr"] >= args.min_adv_inr)
        & df["delivery_pct"].notna()
    )
    elig = df[base_mask].copy()
    print(f"EQ ADV>={args.min_adv_inr/1e6:.0f}M clean rows={len(elig):,} syms={elig['security_uid'].nunique():,}", flush=True)

    print("Orthogonalizing against [log_adv20, vol_20d, ret_5d_past, ret_20d_past]...", flush=True)
    elig = orthogonalize_signals_by_date(elig, signals)

    all_sigs = [
        "sig_deliv_pct",
        "resid_sig_deliv_pct",
        "sig_deliv_z20",
        "resid_sig_deliv_z20",
        "sig_deliv_pullback",
        "resid_sig_deliv_pullback",
        "resid_combo",
    ]

    print("\n=== 1. RAW vs FACTOR-NEUTRALIZED SPEARMAN IC (t+1 OPEN TO t+1+h OPEN) ===")
    ic_rows = []
    for s in all_sigs:
        for h in (5, 10, 20):
            ic_rows.append(fast_spearman_ic(elig, s, f"fwd_o2o_{h}d", h))
    print(pd.DataFrame(ic_rows).to_string(index=False))

    print("\n=== 2. LONG-ONLY PORTFOLIOS NET OF NSE DELIVERY COSTS (EQ, ADV >= 5M) ===")
    port_rows = []
    for s in ["sig_deliv_pct", "resid_sig_deliv_pct", "sig_deliv_z20", "resid_sig_deliv_z20", "resid_combo"]:
        for h in (5, 10, 20):
            port_rows.append(simulate_long_only_portfolio(elig, s, h, mode="top_q"))
            port_rows.append(simulate_long_only_portfolio(elig, s, h, mode="top_n", top_n=30))
            port_rows.append(simulate_long_only_portfolio(elig, s, h, mode="top_n_buffer", top_n=30, exit_rank=90))
    print(pd.DataFrame(port_rows).to_string(index=False))

    print("\n=== 3. TIME-SPLIT (2016-2020 vs 2021-2026) & ADV TIERS (20D TOP-Q & 5D TOP-Q, 35 BPS RT) ===")
    split_rows = []
    for label, sub in [
        ("2016-2020", elig[elig["date"] < pd.Timestamp("2021-01-01")]),
        ("2021-2026", elig[elig["date"] >= pd.Timestamp("2021-01-01")]),
        ("ADV_5M_20M", elig[(elig["adv_20d_inr"] >= 5e6) & (elig["adv_20d_inr"] < 20e6)]),
        ("ADV_20M_100M", elig[(elig["adv_20d_inr"] >= 20e6) & (elig["adv_20d_inr"] < 100e6)]),
        ("ADV_GE_100M", elig[elig["adv_20d_inr"] >= 100e6]),
    ]:
        for s in ["sig_deliv_pct", "resid_sig_deliv_pct", "resid_sig_deliv_z20", "resid_combo"]:
            for h in (5, 20):
                ic_r = fast_spearman_ic(sub, s, f"fwd_o2o_{h}d", h)
                p_r = simulate_long_only_portfolio(sub, s, h, mode="top_q", cost_bps_list=(35.0,))
                split_rows.append(
                    {
                        "slice": label,
                        "signal": s,
                        "h": h,
                        "ic": ic_r["mean_ic"],
                        "nw_t": ic_r["nw_t"],
                        "univ_cagr_%": p_r["univ_cagr_%"],
                        "net35_cagr_%": p_r["net_35bp_cagr_%"],
                        "ex35_%": p_r["ex_35bp_%"],
                        "net35_sr": p_r["net_35bp_sr"],
                    }
                )
    print(pd.DataFrame(split_rows).to_string(index=False))


if __name__ == "__main__":
    main()
