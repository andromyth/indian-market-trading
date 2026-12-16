#!/usr/bin/env python3
"""Test trailing-smoothed delivery % (5d/10d/20d MA & EMA10), hysteresis buffering,
and PIT F&O vs Non-F&O decomposition on EQ cash equities (<= 2026-05-06).
"""
from __future__ import annotations

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from delivery_alpha_net_and_neutral_test import (
    fast_spearman_ic,
    load_panel,
    orthogonalize_signals_by_date,
    prepare_features_and_open_returns,
    simulate_long_only_portfolio,
)
from nse_corporate_actions_layer import DEFAULT_CACHE_DIR

FNO_HIST_PATH = DEFAULT_CACHE_DIR / "fno_daily_features_history_2016_2026.parquet"


def attach_pit_fno_flag(df: pd.DataFrame, fno_path: Path = FNO_HIST_PATH) -> pd.DataFrame:
    con = duckdb.connect()
    fno_sql = str(fno_path).replace("'", "''")
    fno = con.execute(
        f"""
        SELECT DISTINCT
            UPPER(TRIM(CAST(symbol AS VARCHAR))) AS symbol,
            CAST(TRY_CAST(date AS DATE) AS DATE) AS date,
            1 AS is_fno_pit
        FROM read_parquet('{fno_sql}')
        WHERE TRY_CAST(date AS DATE) <= DATE '2026-05-06'
          AND COALESCE(fno_available, 0) > 0
        """
    ).df()
    con.close()
    fno["date"] = pd.to_datetime(fno["date"]).dt.normalize()
    out = df.merge(fno, on=["symbol", "date"], how="left")
    out["is_fno_pit"] = out["is_fno_pit"].fillna(0).astype(bool)
    return out


def simulate_top_q_buffer(
    elig: pd.DataFrame,
    sig: str,
    horizon: int,
    *,
    enter_pct: float = 0.20,
    exit_pct: float = 0.40,
    cost_bps_list: tuple[float, ...] = (25.0, 35.0, 50.0),
) -> dict:
    """Equal-weight top-quintile portfolio with percentile hysteresis buffer."""
    ret_col = f"fwd_o2o_{horizon}d"
    dates = sorted(elig["date"].unique())
    reb_dates = dates[::horizon]

    by_date = {
        d: g.dropna(subset=[sig, ret_col])
        for d, g in elig[elig["date"].isin(reb_dates)][["date", "security_uid", sig, ret_col]].groupby("date")
    }

    held_weights: dict[str, float] = {}
    gross_rets: list[float] = []
    univ_rets: list[float] = []
    turnovers: list[float] = []

    for d in reb_dates:
        g = by_date.get(d)
        if g is None or len(g) < 50:
            continue
        g = g.sort_values(sig, ascending=False).reset_index(drop=True)
        n = len(g)
        g["pct_rank"] = (np.arange(1, n + 1)) / n
        univ_mean = float(g[ret_col].mean())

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
        # If kept alone exceeds k_target slightly, cap or keep all kept <= exit_pct:
        # keeping all within exit_pct avoids unnecessary churn; re-equal-weight.
        w_new = {s: 1.0 / len(target_syms) for s in target_syms}

        all_s = set(held_weights) | set(w_new)
        to = 0.5 * sum(abs(w_new.get(s, 0.0) - held_weights.get(s, 0.0)) for s in all_s)
        if not held_weights:
            to = 0.5

        ret_map = dict(zip(g["security_uid"], g[ret_col]))
        port_ret = sum(w * ret_map[s] for s, w in w_new.items())
        denom = 1.0 + port_ret
        held_weights = {s: w * (1.0 + ret_map[s]) / denom for s, w in w_new.items()} if denom > 0 else w_new

        gross_rets.append(port_ret)
        univ_rets.append(univ_mean)
        turnovers.append(to)

    gr = np.array(gross_rets, dtype=float)
    ur = np.array(univ_rets, dtype=float)
    to_arr = np.array(turnovers, dtype=float)
    ann_factor = 252.0 / horizon
    years = len(gr) / ann_factor if len(gr) else 1.0

    def _stats(r: np.ndarray) -> tuple[float, float, float]:
        eq = np.cumprod(1.0 + np.clip(r, -0.99, None))
        cagr = float(eq[-1] ** (1.0 / max(years, 0.1)) - 1.0)
        sr = float(r.mean() / r.std() * np.sqrt(ann_factor)) if r.std() > 0 else np.nan
        peak = np.maximum.accumulate(eq)
        mdd = float((eq / peak - 1.0).min())
        return cagr * 100.0, sr, mdd * 100.0

    u_cagr, _, _ = _stats(ur)
    g_cagr, g_sr, g_mdd = _stats(gr)
    row = {
        "signal": sig,
        "h": horizon,
        "mode": f"topQ_buf({int(enter_pct*100)}/{int(exit_pct*100)})",
        "periods": len(gr),
        "avg_1way_to_%": round(float(to_arr.mean() * 100), 1),
        "ann_to_x": round(float(to_arr.mean() * ann_factor), 2),
        "univ_cagr_%": round(u_cagr, 2),
        "gross_cagr_%": round(g_cagr, 2),
        "gross_sr": round(g_sr, 2),
        "gross_mdd_%": round(g_mdd, 1),
    }
    for bps in cost_bps_list:
        net_r = gr - (bps / 10000.0) * to_arr
        n_cagr, n_sr, _ = _stats(net_r)
        row[f"net_{int(bps)}bp_cagr_%"] = round(n_cagr, 2)
        row[f"net_{int(bps)}bp_sr"] = round(n_sr, 2)
        row[f"ex_{int(bps)}bp_%"] = round(n_cagr - u_cagr, 2)
    return row


def main() -> None:
    print("Loading panel + PIT F&O history...", flush=True)
    df = load_panel()
    df = attach_pit_fno_flag(df)
    df = prepare_features_and_open_returns(df, horizons=(10, 20), max_gap_days=21)

    g = df.groupby("security_uid", sort=False)
    df["deliv_1d"] = df["delivery_pct"]
    df["deliv_ma5"] = g["delivery_pct"].transform(lambda s: s.rolling(5, min_periods=3).mean())
    df["deliv_ma10"] = g["delivery_pct"].transform(lambda s: s.rolling(10, min_periods=5).mean())
    df["deliv_ma20"] = g["delivery_pct"].transform(lambda s: s.rolling(20, min_periods=10).mean())
    df["deliv_ema10"] = g["delivery_pct"].transform(lambda s: s.ewm(span=10, min_periods=5).mean())

    sigs = ["deliv_1d", "deliv_ma5", "deliv_ma10", "deliv_ma20", "deliv_ema10"]
    elig = df[
        df["is_return_clean"]
        & (df["series"] == "EQ")
        & (df["close"] >= 10.0)
        & (df["adv_20d_inr"] >= 5_000_000.0)
        & df["delivery_pct"].notna()
    ].copy()
    print(
        f"EQ ADV>=5M clean rows={len(elig):,} | F&O rows={int(elig['is_fno_pit'].sum()):,} "
        f"| Non-F&O rows={int((~elig['is_fno_pit']).sum()):,}",
        flush=True,
    )

    print("Orthogonalizing smoothed signals...", flush=True)
    elig = orthogonalize_signals_by_date(elig, sigs)

    print("\n=== 1. SMOOTHED DELIVERY IC (RAW & FACTOR-NEUTRAL, t+1 OPEN TO t+1+h OPEN) ===")
    ic_rows = []
    for s in sigs + [f"resid_{s}" for s in sigs]:
        for h in (10, 20):
            ic_rows.append(fast_spearman_ic(elig, s, f"fwd_o2o_{h}d", h))
    print(pd.DataFrame(ic_rows).to_string(index=False))

    print("\n=== 2. SMOOTHED LONG-ONLY PORTFOLIOS & HYSTERESIS TURNOVER REDUCTION ===")
    p_rows = []
    for s in ["deliv_1d", "deliv_ma10", "deliv_ma20", "resid_deliv_1d", "resid_deliv_ma10", "resid_deliv_ma20"]:
        for h in (10, 20):
            p_rows.append(simulate_long_only_portfolio(elig, s, h, mode="top_q", cost_bps_list=(25.0, 35.0, 50.0)))
            p_rows.append(simulate_top_q_buffer(elig, s, h, enter_pct=0.20, exit_pct=0.40))
            p_rows.append(simulate_long_only_portfolio(elig, s, h, mode="top_n_buffer", top_n=50, exit_rank=150, cost_bps_list=(25.0, 35.0, 50.0)))
    print(pd.DataFrame(p_rows).to_string(index=False))

    print("\n=== 3. PIT F&O vs NON-F&O SPLIT (EQ, ADV >= 5M AND ADV >= 20M, h=20d) ===")
    fno_rows = []
    subsets = [
        ("ALL_EQ_ADV5M", elig),
        ("NON_FNO_ADV5M", elig[~elig["is_fno_pit"]]),
        ("FNO_ONLY_ADV5M", elig[elig["is_fno_pit"]]),
        ("NON_FNO_ADV20M", elig[(~elig["is_fno_pit"]) & (elig["adv_20d_inr"] >= 20e6)]),
        ("FNO_ONLY_ADV20M", elig[(elig["is_fno_pit"]) & (elig["adv_20d_inr"] >= 20e6)]),
    ]
    for label, sub in subsets:
        for s in ["deliv_ma20", "resid_deliv_ma20"]:
            ic_r = fast_spearman_ic(sub, s, "fwd_o2o_20d", 20)
            pq = simulate_long_only_portfolio(sub, s, 20, mode="top_q", cost_bps_list=(35.0,))
            pb = simulate_top_q_buffer(sub, s, 20, enter_pct=0.20, exit_pct=0.40, cost_bps_list=(35.0,))
            for tag, pr in [("top_q", pq), ("topQ_buf", pb)]:
                fno_rows.append(
                    {
                        "universe": label,
                        "syms": sub["security_uid"].nunique(),
                        "signal": s,
                        "mode": tag,
                        "ic_20d": ic_r["mean_ic"],
                        "nw_t": ic_r["nw_t"],
                        "ann_to_x": pr["ann_to_x"],
                        "univ_cagr_%": pr["univ_cagr_%"],
                        "net35_cagr_%": pr["net_35bp_cagr_%"],
                        "ex35_%": pr["ex_35bp_%"],
                        "net35_sr": pr["net_35bp_sr"],
                    }
                )
    print(pd.DataFrame(fno_rows).to_string(index=False))


if __name__ == "__main__":
    main()
