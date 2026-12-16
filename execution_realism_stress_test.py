#!/usr/bin/env python3
"""Execution & fill-realism stress test for blend_ma10_mom60 (2016-01-01 .. 2026-12-15).

Tests:
1. Execution price sensitivity: open[t+1] vs vwap[t+1] vs close[t+1]
2. Circuit-lock frequency & entry-skipping simulation (high[t+1] == low[t+1])
3. Transaction-cost stress: 25, 35, 50, 75, 100 bps round-trip
4. Return attribution (check dependence on top outliers) & latest 2026-12-15 basket
"""
from __future__ import annotations

from datetime import date

import duckdb
import numpy as np
import pandas as pd

from holdout_delivery_eval import (
    ADJ_FULL_PATH,
    DELIV_FULL_PATH,
    HOLDOUT_START,
    attach_full_pit_fno,
)
from nse_data_layer import fetch_index_history
from walkforward_multifactor_delivery_test import build_multifactor_features


def load_full_exec_panel() -> pd.DataFrame:
    con = duckdb.connect()
    con.execute("PRAGMA threads=8")
    adj_sql = str(ADJ_FULL_PATH).replace("'", "''")
    del_sql = str(DELIV_FULL_PATH).replace("'", "''")
    df = con.execute(
        f"""
        SELECT
            a.security_uid,
            a.symbol,
            a.date,
            a.series,
            a.open,
            a.high,
            a.low,
            a.close,
            a.adj_open,
            a.adj_high,
            a.adj_low,
            a.adj_close,
            a.adj_factor,
            a.volume,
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


def add_exec_forward_returns(df: pd.DataFrame, horizons: tuple[int, ...] = (10, 20), max_gap_days: int = 21) -> pd.DataFrame:
    out = df.sort_values(["security_uid", "date"]).reset_index(drop=True).copy()
    g = out.groupby("security_uid", sort=False)

    # VWAP adjusted = (traded_value / volume) * adj_factor, fallback to adj_close if volume <= 0
    raw_vwap = np.where(out["volume"] > 0, out["traded_value"] / out["volume"], out["close"])
    out["adj_vwap"] = raw_vwap * out["adj_factor"]
    out["next_locked"] = g.apply(lambda x: (x["high"] == x["low"]).shift(-1), include_groups=False).reset_index(level=0, drop=True)
    # Wait: simpler vectorized group shift for locked and gap
    out["next_locked"] = (out["high"] == out["low"]).groupby(out["security_uid"], sort=False).shift(-1).astype("boolean").fillna(False).to_numpy(dtype=bool)
    out["next_gap_pct"] = (
        (g["adj_open"].shift(-1) / out["adj_close"] - 1.0).abs()
    )

    step_clean = (
        out["prev_trade_gap_days"].le(max_gap_days).fillna(False).to_numpy(dtype=bool)
        & (~out["is_demerger_ex"].astype(bool))
        & (~out["is_rights_ex"].astype(bool))
        & out["ret_total"].notna().to_numpy(dtype=bool)
    )
    out["_clean_ret"] = np.where(step_clean, out["ret_total"], np.nan)
    out["vol_20d"] = out.groupby("security_uid", sort=False)["_clean_ret"].transform(
        lambda s: s.rolling(20, min_periods=10).std()
    )
    out["log_adv20"] = np.log(out["adv_20d_inr"].clip(lower=1.0))

    next_clean = g["is_return_clean"].shift(-1).astype("boolean").fillna(False).to_numpy(dtype=bool)
    next_div_adj = g["ca_dividend_cash"].shift(-1).fillna(0.0) * g["adj_factor"].shift(-1).fillna(1.0)

    for px_col, tag in [("adj_open", "o2o"), ("adj_vwap", "v2v"), ("adj_close", "c2c")]:
        next_px = g[px_col].shift(-1)
        step_r = (next_px + next_div_adj) / out[px_col].replace(0, np.nan) - 1.0
        ok = next_clean & (out[px_col] > 0) & (next_px > 0) & step_r.gt(-0.99).fillna(False)
        out["_step_log"] = np.where(ok, np.log1p(step_r.clip(lower=-0.999999)), np.nan)
        for h in horizons:
            rev_sum = (
                out.iloc[::-1]
                .groupby("security_uid", sort=False)["_step_log"]
                .rolling(h, min_periods=h)
                .sum()
                .reset_index(level=0, drop=True)
                .reindex(out.index)
            )
            fwd_log = rev_sum.groupby(out["security_uid"], sort=False).shift(-1)
            out[f"fwd_{tag}_{h}d"] = np.expm1(fwd_log)

    out = out.drop(columns=["_clean_ret", "_step_log"])
    return out


def sim_stress(
    elig: pd.DataFrame,
    sig: str,
    horizon: int,
    ret_col: str,
    *,
    skip_locked_entry: bool = False,
    cost_bps_list: tuple[float, ...] = (25.0, 35.0, 50.0, 75.0, 100.0),
) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    dates = sorted(elig["date"].unique())
    reb_dates = dates[::horizon]

    cols = ["date", "security_uid", "symbol", sig, ret_col, "vol_20d", "next_locked", "next_gap_pct"]
    by_date = {
        d: g.dropna(subset=[sig, ret_col])
        for d, g in elig[elig["date"].isin(reb_dates)][cols].groupby("date")
    }

    held_weights: dict[str, float] = {}
    rows = []
    stock_contribs: list[tuple[pd.Timestamp, str, float, float]] = []
    locked_entries = 0
    total_entries = 0
    locked_exits = 0
    total_exits = 0

    for d in reb_dates:
        g = by_date.get(d)
        if g is None or len(g) < 50:
            continue
        g = g.sort_values(sig, ascending=False).reset_index(drop=True)
        g["rank"] = np.arange(1, len(g) + 1)
        rank_map = dict(zip(g["security_uid"], g["rank"]))
        locked_map = dict(zip(g["security_uid"], g["next_locked"]))

        kept = [s for s in held_weights if rank_map.get(s, 10**9) <= 150]
        kept_set = set(kept)
        target_syms = list(kept)
        for s in g["security_uid"]:
            if len(target_syms) >= 50:
                break
            if s in kept_set:
                continue
            if skip_locked_entry and locked_map.get(s, False):
                continue
            target_syms.append(s)
            kept_set.add(s)

        new_buys = set(target_syms) - set(held_weights)
        exits = set(held_weights) - set(target_syms)
        total_entries += len(new_buys)
        total_exits += len(exits)
        locked_entries += sum(1 for s in new_buys if locked_map.get(s, False))
        locked_exits += sum(1 for s in exits if locked_map.get(s, False))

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
        sym_map = dict(zip(sub["security_uid"], sub["symbol"]))
        gross_ret = sum(w * ret_map[s] for s, w in w_new.items())
        for s, w in w_new.items():
            stock_contribs.append((d, sym_map[s], w, w * ret_map[s]))

        denom = 1.0 + gross_ret
        held_weights = {s: w * (1.0 + ret_map[s]) / denom for s, w in w_new.items()} if denom > 0 else w_new

        rows.append(
            {
                "date": d,
                "to_1way": to,
                "gross_ret": gross_ret,
                "univ_ret": float(g[ret_col].mean()),
            }
        )

    res = pd.DataFrame(rows)
    ann = 252.0 / horizon
    years = len(res) / ann
    gr = res["gross_ret"].to_numpy()
    ur = res["univ_ret"].to_numpy()
    to_arr = res["to_1way"].to_numpy()

    def _stats(r: np.ndarray) -> tuple[float, float, float]:
        eq = np.cumprod(1.0 + r)
        cagr = (eq[-1] ** (1.0 / years) - 1.0) * 100.0
        sr = float(r.mean() / r.std() * np.sqrt(ann)) if r.std() > 0 else np.nan
        mdd = float((eq / np.maximum.accumulate(eq) - 1.0).min() * 100.0)
        return cagr, sr, mdd

    u_cagr, _, _ = _stats(ur)
    g_cagr, g_sr, g_mdd = _stats(gr)
    row = {
        "ret_col": ret_col,
        "h": horizon,
        "skip_lock": skip_locked_entry,
        "locked_entry_%": round(locked_entries / max(1, total_entries) * 100, 2),
        "locked_exit_%": round(locked_exits / max(1, total_exits) * 100, 2),
        "ann_to_x": round(float(to_arr.mean() * ann), 2),
        "univ_cagr_%": round(u_cagr, 2),
        "gross_cagr_%": round(g_cagr, 2),
        "gross_sr": round(g_sr, 2),
        "gross_mdd_%": round(g_mdd, 1),
    }
    for bps in cost_bps_list:
        net_r = gr - (bps / 10000.0) * to_arr
        nc, ns, _ = _stats(net_r)
        row[f"net_{int(bps)}bp"] = round(nc, 2)
        row[f"sr_{int(bps)}bp"] = round(ns, 2)

    contrib_df = pd.DataFrame(stock_contribs, columns=["date", "symbol", "weight", "contrib"])
    return row, res, contrib_df


def main() -> None:
    print("Loading 2016..2026-12-15 full panel...", flush=True)
    df = load_full_exec_panel()
    df = attach_full_pit_fno(df)
    df = df[(df["series"] == "EQ") & (~df["is_fno_pit"])].copy()
    df = add_exec_forward_returns(df, horizons=(10, 20), max_gap_days=21)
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

    print(f"Full NON_FNO_ADV20M clean rows={len(elig):,} dates={elig['date'].nunique():,}", flush=True)

    print("\n=== 1. EXECUTION PRICE (open_t1 vs vwap_t1 vs close_t1), CIRCUIT-LOCK & COST STRESS (2016..2026-12-15) ===")
    stress_rows = []
    for h in (10, 20):
        for ret_col in (f"fwd_o2o_{h}d", f"fwd_v2v_{h}d", f"fwd_c2c_{h}d"):
            r, _, _ = sim_stress(elig, "blend_ma10_mom60", h, ret_col, skip_locked_entry=False)
            stress_rows.append(r)
        r_skip, _, c_df = sim_stress(elig, "blend_ma10_mom60", h, f"fwd_o2o_{h}d", skip_locked_entry=True)
        stress_rows.append(r_skip)
        if h == 10:
            contrib_10 = c_df
    print(pd.DataFrame(stress_rows).to_string(index=False))

    print("\n=== 2. HOLDOUT-ONLY (2026-05-07..2026-12-15) EXECUTION PRICE STRESS ===")
    ho = elig[elig["date"] >= pd.Timestamp(HOLDOUT_START)].copy()
    ho_rows = []
    for h in (10, 20):
        for ret_col in (f"fwd_o2o_{h}d", f"fwd_v2v_{h}d", f"fwd_c2c_{h}d"):
            r, _, _ = sim_stress(ho, "blend_ma10_mom60", h, ret_col, skip_locked_entry=True, cost_bps_list=(35.0, 50.0, 75.0))
            ho_rows.append(r)
    print(pd.DataFrame(ho_rows).to_string(index=False))

    print("\n=== 3. TOP-15 STOCK ATTRIBUTION CHECK (h=10d, 2016..2026-12-15) ===")
    top_syms = contrib_10.groupby("symbol").agg(
        periods_held=("date", "count"),
        avg_w_pct=("weight", lambda s: round(float(s.mean() * 100), 2)),
        sum_contrib_pct=("contrib", lambda s: round(float(s.sum() * 100), 2)),
    ).sort_values("sum_contrib_pct", ascending=False)
    total_sum_contrib = float(contrib_10["contrib"].sum() * 100)
    print(f"Distinct stocks ever held: {len(top_syms)} | Total additive period contrib: {total_sum_contrib:.1f}%")
    print(f"Top-10 stocks share of total additive contrib: {top_syms.head(10)['sum_contrib_pct'].sum() / total_sum_contrib * 100:.1f}%")
    print(top_syms.head(15).to_string())

    print("\n=== 4. LATEST TARGET BASKET AS OF 2026-12-15 (TOP-20 OF TOP-50 RANKED BY blend_ma10_mom60) ===")
    last_d = elig["date"].max()
    latest = elig[elig["date"] == last_d].sort_values("blend_ma10_mom60", ascending=False).head(50).copy()
    fb_vol = float(latest["vol_20d"].median())
    inv = (1.0 / latest["vol_20d"].fillna(fb_vol).clip(lower=0.005)).to_numpy(dtype=float)
    w = inv / inv.sum()
    for _ in range(5):
        over = w > 0.05
        if not over.any():
            break
        ex = (w[over] - 0.05).sum()
        w[over] = 0.05
        w[~over] += ex * (w[~over] / w[~over].sum())
    latest["target_wt_%"] = (w * 100).round(2)
    latest["adv_cr"] = (latest["adv_20d_inr"] / 1e7).round(2)
    latest["ret_60_%"] = (latest["ret_60"] * 100).round(1)
    latest["deliv_ma10"] = latest["deliv_ma10"].round(1)
    print(f"Signal date: {last_d.date()} | Basket size: {len(latest)} | Sum wt: {latest['target_wt_%'].sum():.2f}%")
    print(latest[["symbol", "close", "adv_cr", "deliv_ma10", "ret_60_%", "blend_ma10_mom60", "target_wt_%"]].head(20).to_string(index=False))


if __name__ == "__main__":
    main()
