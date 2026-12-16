#!/usr/bin/env python3
"""Production target-portfolio and rebalance blotter generator for blend_ma10_mom60.

Frozen Strategy Contract (validated across 2016-01-01..2026-05-06 & 2026-05-07..2026-12-15):
- Universe : NSE cash equities (series == 'EQ', isin LIKE 'INE%01%'), Non-F&O PIT,
             is_return_clean == True, close >= INR 20, 20d ADV >= INR 2 Cr.
- Signal   : blend_ma10_mom60 = 0.70 * pct_rank(deliv_ma10) + 0.30 * pct_rank(ret_60)
- Selection: Top-50 with hysteresis (keep existing holdings ranked <= 150, fill to 50)
- Weights  : Inverse 20d realized volatility, capped at 5.0% per stock
- Execution: Next session (t+1) open or VWAP/close
"""
from __future__ import annotations

import argparse
import json
from datetime import date, datetime, timezone
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from nse_corporate_actions_layer import DEFAULT_CACHE_DIR

ADJ_FULL_PATH = DEFAULT_CACHE_DIR / "ALL_NSE_CASH_EQUITY_ADJUSTED_2016_20261215.parquet"
DELIV_FULL_PATH = DEFAULT_CACHE_DIR / "nse_delivery_2016_20261215.parquet"
FNO_HIST_PATH = DEFAULT_CACHE_DIR / "fno_daily_features_history_2016_2026.parquet"
FNO_2026_PATH = DEFAULT_CACHE_DIR / "fno_daily_features_2026.parquet"
DEFAULT_STATE_PATH = DEFAULT_CACHE_DIR / "blend_ma10_mom60_portfolio_state.json"

ENTER_TOP_N = 50
EXIT_RANK = 150
MAX_WEIGHT = 0.05
MIN_PRICE = 20.0
MIN_ADV_INR = 20_000_000.0


def compute_inv_vol_weights(
    vols: pd.Series | np.ndarray,
    *,
    max_weight: float = MAX_WEIGHT,
    fallback_vol: float = 0.02,
) -> np.ndarray:
    """Compute inverse-volatility weights capped iteratively at `max_weight`."""
    s = pd.to_numeric(pd.Series(vols), errors="coerce")
    med = s.median()
    fb = float(med) if pd.notna(med) and med > 0 else fallback_vol
    inv = (1.0 / s.fillna(fb).clip(lower=0.005)).to_numpy(dtype=float)
    if len(inv) == 0:
        return inv
    w = inv / inv.sum()
    if len(w) * max_weight < 1.0 - 1e-9:
        # Mathematically cannot sum to 1.0 if fewer than ceil(1 / max_weight) names exist.
        return np.ones(len(w), dtype=float) / len(w)
    for _ in range(10):
        over = w > max_weight
        if not over.any():
            break
        excess = float((w[over] - max_weight).sum())
        w[over] = max_weight
        under = ~over
        if under.any() and w[under].sum() > 0:
            w[under] += excess * (w[under] / w[under].sum())
    return w / w.sum()


def select_top_n_with_hysteresis(
    ranked_df: pd.DataFrame,
    held_uids: set[str] | list[str],
    *,
    enter_n: int = ENTER_TOP_N,
    exit_rank: int = EXIT_RANK,
) -> pd.DataFrame:
    """Select target holdings from a score-sorted DataFrame using rank hysteresis."""
    work = ranked_df.sort_values("blend_ma10_mom60", ascending=False).reset_index(drop=True).copy()
    work["rank"] = np.arange(1, len(work) + 1)
    rank_map = dict(zip(work["security_uid"], work["rank"]))

    kept = [uid for uid in held_uids if rank_map.get(uid, 10**9) <= exit_rank]
    kept_set = set(kept)
    selected = list(kept)
    for uid in work["security_uid"]:
        if len(selected) >= enter_n:
            break
        if uid not in kept_set:
            selected.append(uid)
            kept_set.add(uid)

    out = work[work["security_uid"].isin(kept_set)].copy()
    out["was_held"] = out["security_uid"].isin(set(held_uids))
    return out.sort_values("rank").reset_index(drop=True)


def build_trade_blotter(
    target_df: pd.DataFrame,
    current_weights: dict[str, dict],
    *,
    capital_inr: float,
    min_trade_delta_wt: float = 0.0025,
) -> pd.DataFrame:
    """Compute BUY/SELL/REWEIGHT/HOLD orders from current_weights to target_df."""
    target_map = target_df.set_index("security_uid").to_dict("index")
    all_uids = sorted(set(current_weights.keys()) | set(target_map.keys()))

    rows = []
    for uid in all_uids:
        cur_info = current_weights.get(uid, {})
        cur_w = float(cur_info.get("weight", 0.0))
        tgt_info = target_map.get(uid)
        tgt_w = float(tgt_info["target_weight"]) if tgt_info else 0.0
        delta_w = tgt_w - cur_w

        if cur_w == 0.0 and tgt_w > 0.0:
            action = "BUY"
        elif cur_w > 0.0 and tgt_w == 0.0:
            action = "SELL"
        elif abs(delta_w) >= min_trade_delta_wt:
            action = "REWEIGHT"
        else:
            action = "HOLD"

        ref = tgt_info if tgt_info is not None else cur_info
        symbol = str(ref.get("symbol", uid.split("_", 1)[-1]))
        close_px = float(ref.get("close", np.nan))
        adv_inr = float(ref.get("adv_20d_inr", np.nan))
        notional_inr = delta_w * capital_inr
        est_shares = int(round(notional_inr / close_px)) if np.isfinite(close_px) and close_px > 0 else 0
        pct_of_adv = (
            abs(notional_inr) / adv_inr * 100.0
            if np.isfinite(adv_inr) and adv_inr > 0
            else np.nan
        )

        rows.append(
            {
                "security_uid": uid,
                "symbol": symbol,
                "action": action,
                "rank": int(tgt_info["rank"]) if tgt_info is not None else np.nan,
                "current_wt_%": round(cur_w * 100.0, 2),
                "target_wt_%": round(tgt_w * 100.0, 2),
                "delta_wt_%": round(delta_w * 100.0, 2),
                "close": round(close_px, 2) if np.isfinite(close_px) else np.nan,
                "notional_inr": round(notional_inr, 0),
                "est_shares": est_shares,
                "adv_cr": round(adv_inr / 1e7, 2) if np.isfinite(adv_inr) else np.nan,
                "pct_of_adv": round(pct_of_adv, 2) if np.isfinite(pct_of_adv) else np.nan,
                "deliv_ma10": round(float(tgt_info["deliv_ma10"]), 2) if tgt_info else np.nan,
                "ret_60_%": round(float(tgt_info["ret_60"]) * 100.0, 2) if tgt_info else np.nan,
                "score": round(float(tgt_info["blend_ma10_mom60"]), 4) if tgt_info else np.nan,
            }
        )

    blotter = pd.DataFrame(rows)
    order_priority = {"SELL": 0, "BUY": 1, "REWEIGHT": 2, "HOLD": 3}
    blotter["_ord"] = blotter["action"].map(order_priority)
    blotter = blotter.sort_values(["_ord", "rank", "symbol"]).drop(columns=["_ord"]).reset_index(drop=True)
    return blotter


def load_eligible_signal_panel(
    *,
    as_of: date | None = None,
    lookback_days: int = 160,
    adj_path: Path = ADJ_FULL_PATH,
    deliv_path: Path = DELIV_FULL_PATH,
    fno_hist_path: Path = FNO_HIST_PATH,
    fno_2026_path: Path = FNO_2026_PATH,
) -> pd.DataFrame:
    """Load recent window (or full history when seeding) and compute blend_ma10_mom60."""
    con = duckdb.connect()
    con.execute("PRAGMA threads=8")
    adj_sql = str(adj_path).replace("'", "''")
    del_sql = str(deliv_path).replace("'", "''")
    h_sql = str(fno_hist_path).replace("'", "''")
    c_sql = str(fno_2026_path).replace("'", "''")

    max_d_clause = f"AND a.date <= DATE '{as_of.isoformat()}'" if as_of else ""
    min_d_clause = ""
    if lookback_days > 0:
        ref_date = as_of or pd.Timestamp(
            con.execute(f"SELECT MAX(date) FROM read_parquet('{adj_sql}')").fetchone()[0]
        ).date()
        start_d = pd.Timestamp(ref_date) - pd.Timedelta(days=lookback_days)
        min_d_clause = f"AND a.date >= DATE '{start_d.date().isoformat()}'"

    df = con.execute(
        f"""
        WITH fno AS (
            SELECT DISTINCT UPPER(TRIM(CAST(symbol AS VARCHAR))) AS symbol,
                   CAST(TRY_CAST(date AS DATE) AS DATE) AS date
            FROM read_parquet('{h_sql}')
            WHERE TRY_CAST(date AS DATE) < DATE '2026-01-01' AND COALESCE(fno_available, 0) > 0
            UNION
            SELECT DISTINCT UPPER(TRIM(CAST(symbol AS VARCHAR))) AS symbol,
                   CAST(TRY_CAST(date AS DATE) AS DATE) AS date
            FROM read_parquet('{c_sql}')
            WHERE TRY_CAST(date AS DATE) >= DATE '2026-01-01' AND COALESCE(fno_available, 0) > 0
        )
        SELECT
            a.security_uid,
            a.symbol,
            a.date,
            a.close,
            a.adj_close,
            a.adv_20d_inr,
            a.prev_trade_gap_days,
            a.is_demerger_ex,
            a.is_rights_ex,
            a.is_return_clean,
            a.ret_total,
            d.delivery_pct
        FROM read_parquet('{adj_sql}') a
        LEFT JOIN read_parquet('{del_sql}') d
          ON a.symbol = d.symbol AND a.date = d.date
        LEFT JOIN fno f
          ON a.symbol = f.symbol AND a.date = f.date
        WHERE a.series = 'EQ'
          AND f.symbol IS NULL
          {min_d_clause}
          {max_d_clause}
        ORDER BY a.security_uid, a.date
        """
    ).df()
    con.close()

    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    g = df.groupby("security_uid", sort=False)

    step_clean = (
        df["prev_trade_gap_days"].le(21).fillna(False).to_numpy(dtype=bool)
        & (~df["is_demerger_ex"].astype(bool))
        & (~df["is_rights_ex"].astype(bool))
        & df["ret_total"].notna().to_numpy(dtype=bool)
    )
    df["_clean_ret"] = np.where(step_clean, df["ret_total"], np.nan)
    df["vol_20d"] = df.groupby("security_uid", sort=False)["_clean_ret"].transform(
        lambda s: s.rolling(20, min_periods=10).std()
    )
    df["deliv_ma10"] = g["delivery_pct"].transform(lambda s: s.rolling(10, min_periods=5).mean())
    df["ret_60"] = g["adj_close"].transform(lambda s: s / s.shift(60) - 1.0)
    df = df.drop(columns=["_clean_ret"])

    elig = df[
        df["is_return_clean"]
        & (df["close"] >= MIN_PRICE)
        & (df["adv_20d_inr"] >= MIN_ADV_INR)
        & df["deliv_ma10"].notna()
        & df["ret_60"].notna()
    ].copy()
    elig["blend_ma10_mom60"] = (
        0.70 * elig.groupby("date")["deliv_ma10"].rank(pct=True)
        + 0.30 * elig.groupby("date")["ret_60"].rank(pct=True)
    )
    return elig


def load_portfolio_state(state_path: Path) -> dict:
    if not state_path.exists():
        return {"last_rebalance_date": None, "holdings": {}}
    return json.loads(state_path.read_text(encoding="utf-8"))


def save_portfolio_state(state_path: Path, signal_date: pd.Timestamp, target_df: pd.DataFrame) -> None:
    holdings = {}
    for _, r in target_df.iterrows():
        holdings[str(r["security_uid"])] = {
            "symbol": str(r["symbol"]),
            "weight": float(r["target_weight"]),
            "close": float(r["close"]),
            "adv_20d_inr": float(r["adv_20d_inr"]),
            "rank": int(r["rank"]),
        }
    payload = {
        "strategy": "blend_ma10_mom60_top50_buf_inv_vol",
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "last_rebalance_date": signal_date.date().isoformat(),
        "holdings": holdings,
    }
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--as-of", default=None, help="Signal date YYYY-MM-DD (default: latest available)")
    ap.add_argument("--capital", type=float, default=10_000_000.0, help="Portfolio capital in INR (default: 1 Cr)")
    ap.add_argument("--horizon", type=int, default=10, help="Rebalance cadence in trading days (10 or 20)")
    ap.add_argument("--state-path", type=Path, default=DEFAULT_STATE_PATH)
    ap.add_argument("--seed-continuous-state", action="store_true", help="Replay full history to seed state before last date")
    ap.add_argument("--commit-state", action="store_true", help="Persist new portfolio state after generating targets")
    args = ap.parse_args()

    as_of_d = date.fromisoformat(args.as_of) if args.as_of else None
    lookback = 0 if args.seed_continuous_state else 180
    elig = load_eligible_signal_panel(as_of=as_of_d, lookback_days=lookback)
    if elig.empty:
        raise RuntimeError("No eligible rows found.")

    signal_date = pd.Timestamp(elig["date"].max()).normalize()
    state = load_portfolio_state(args.state_path)

    if args.seed_continuous_state:
        dates = sorted(elig["date"].unique())
        prior_dates = [d for d in dates[:-1]]
        reb_prior = prior_dates[:: args.horizon]
        held: set[str] = set()
        last_target = pd.DataFrame()
        last_reb_d = None
        for d in reb_prior:
            sub = elig[elig["date"] == d]
            if len(sub) < ENTER_TOP_N:
                continue
            last_target = select_top_n_with_hysteresis(sub, held)
            last_target["target_weight"] = compute_inv_vol_weights(last_target["vol_20d"])
            held = set(last_target["security_uid"])
            last_reb_d = d
        current_holdings = {
            str(r["security_uid"]): {
                "symbol": str(r["symbol"]),
                "weight": float(r["target_weight"]),
                "close": float(r["close"]),
                "adv_20d_inr": float(r["adv_20d_inr"]),
                "rank": int(r["rank"]),
            }
            for _, r in last_target.iterrows()
        }
        print(f"Seeded continuous state from prior rebalance {last_reb_d.date() if last_reb_d else None} (n={len(current_holdings)})", flush=True)
    else:
        current_holdings = state.get("holdings", {})

    day_df = elig[elig["date"] == signal_date].copy()
    target_df = select_top_n_with_hysteresis(day_df, list(current_holdings.keys()))
    target_df["target_weight"] = compute_inv_vol_weights(target_df["vol_20d"])

    blotter = build_trade_blotter(target_df, current_holdings, capital_inr=args.capital)
    one_way_to = 0.5 * (blotter["delta_wt_%"].abs().sum() / 100.0)

    tag = signal_date.strftime("%Y%m%d")
    targets_csv = DEFAULT_CACHE_DIR / f"targets_blend_ma10_mom60_{tag}.csv"
    trades_csv = DEFAULT_CACHE_DIR / f"trades_blend_ma10_mom60_{tag}.csv"
    target_df.to_csv(targets_csv, index=False)
    blotter.to_csv(trades_csv, index=False)

    print("=" * 95)
    print(f"BLEND_MA10_MOM60 TARGET PORTFOLIO & REBALANCE BLOTTER | Signal Date: {signal_date.date()}")
    print("=" * 95)
    print(f"Eligible universe : {len(day_df)} Non-F&O EQ stocks (ADV>=2Cr, close>=20)")
    print(f"Target holdings   : {len(target_df)} stocks | Max wt: {target_df['target_weight'].max()*100:.2f}% | One-way TO: {one_way_to*100:.1f}%")
    print(f"Action counts     : {blotter['action'].value_counts().to_dict()}")
    print(f"Saved targets CSV : {targets_csv}")
    print(f"Saved blotter CSV : {trades_csv}")
    print("\n--- TOP-20 ACTIONABLE ORDERS (BY PRIORITY: SELL / BUY / REWEIGHT) ---")
    print(blotter[blotter["action"] != "HOLD"].head(20).to_string(index=False))

    if args.commit_state:
        save_portfolio_state(args.state_path, signal_date, target_df)
        print(f"\nCommitted live state to: {args.state_path}")


if __name__ == "__main__":
    main()
