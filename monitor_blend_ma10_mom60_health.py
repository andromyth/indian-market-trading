#!/usr/bin/env python3
"""Live IC, daily mark-to-market drawdown, and data-integrity monitor for blend_ma10_mom60.

Strictly read-only with respect to strategy parameters: never alters the frozen
70/30 weights, 50/150 hysteresis, or 10-day rebalance rule. Designed to run both
after every rebalance cycle (continuous daily MTM & data gate) and as a formal
monthly health audit.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from generate_blend_ma10_mom60_targets import (
    ADJ_FULL_PATH,
    DEFAULT_STATE_PATH,
    DELIV_FULL_PATH,
    ENTER_TOP_N,
    EXIT_RANK,
    FNO_2026_PATH,
    FNO_CUR_PATH,
    FNO_HIST_PATH,
    MAX_WEIGHT,
    REMOTE_NSE_OFFICIAL,
    _drive_store_if_ready,
    _ensure_local_from_drive,
    compute_inv_vol_weights,
    load_eligible_signal_panel,
    select_top_n_with_hysteresis,
    sync_outputs_to_drive,
)
from nse_corporate_actions_layer import DEFAULT_CACHE_DIR

LIVE_INCEPTION_DATE = date(2026, 5, 7)
DEFAULT_HEALTH_JSON = DEFAULT_CACHE_DIR / "blend_ma10_mom60_health_latest.json"
DEFAULT_HEALTH_HISTORY_CSV = DEFAULT_CACHE_DIR / "blend_ma10_mom60_health_history.csv"
DEFAULT_COST_BPS = 35.0
DEFAULT_HORIZON = 10


def _spearman_ic_daily(
    elig_with_fwd: pd.DataFrame,
    signal_col: str,
    ret_col: str,
    *,
    min_names: int = 50,
) -> pd.DataFrame:
    """Compute per-session cross-sectional Spearman rank IC without look-ahead."""
    rows: list[dict[str, Any]] = []
    valid = elig_with_fwd.dropna(subset=[signal_col, ret_col])
    for dt, grp in valid.groupby("date", sort=True):
        if len(grp) < min_names:
            continue
        r_sig = grp[signal_col].rank(method="average").to_numpy(dtype=float)
        r_ret = grp[ret_col].rank(method="average").to_numpy(dtype=float)
        s_std = r_sig.std()
        r_std = r_ret.std()
        if s_std <= 0 or r_std <= 0:
            continue
        ic = float(np.corrcoef(r_sig, r_ret)[0, 1])
        if np.isfinite(ic):
            rows.append({"date": pd.Timestamp(dt).normalize(), "ic": ic, "n": int(len(grp))})
    return pd.DataFrame(rows)


def _summarize_ic_window(ic_df: pd.DataFrame, tail_days: int | None = None) -> dict[str, Any]:
    if ic_df.empty:
        return {"days": 0, "mean_ic": None, "t_stat": None, "pos_pct": None, "start_date": None, "end_date": None}
    sub = ic_df.tail(tail_days) if tail_days is not None else ic_df
    vals = sub["ic"].to_numpy(dtype=float)
    n = int(len(vals))
    if n == 0:
        return {"days": 0, "mean_ic": None, "t_stat": None, "pos_pct": None, "start_date": None, "end_date": None}
    mean = float(vals.mean())
    std = float(vals.std(ddof=1)) if n > 1 else float("nan")
    t_stat = float(mean / (std / np.sqrt(n))) if n > 1 and np.isfinite(std) and std > 0 else None
    pos_pct = float((vals > 0).mean() * 100.0)
    return {
        "days": n,
        "mean_ic": round(mean, 5),
        "t_stat": round(t_stat, 2) if t_stat is not None else None,
        "pos_pct": round(pos_pct, 1),
        "start_date": pd.Timestamp(sub["date"].min()).date().isoformat(),
        "end_date": pd.Timestamp(sub["date"].max()).date().isoformat(),
    }


def _parse_iso_epoch(value: Any) -> float | None:
    if not value:
        return None
    try:
        ts = pd.Timestamp(value)
        if pd.isna(ts):
            return None
        if ts.tzinfo is None:
            ts = ts.tz_localize("UTC")
        return float(ts.timestamp())
    except Exception:
        return None


def _extract_json_freshness(payload: dict[str, Any] | None) -> tuple[str, float]:
    """Return comparable (logical_date_iso, timestamp_epoch) for health/state JSON."""
    if not isinstance(payload, dict) or not payload:
        return "", 0.0
    logical_date = str(payload.get("as_of_date") or payload.get("last_rebalance_date") or "")
    ts_epoch = (
        _parse_iso_epoch(payload.get("generated_at_utc"))
        or _parse_iso_epoch(payload.get("updated_at_utc"))
        or 0.0
    )
    return logical_date, ts_epoch


def _extract_csv_freshness(df: pd.DataFrame | None) -> str:
    """Return max normalized ISO date string from a CSV DataFrame's `date` column."""
    if df is None or df.empty or "date" not in df.columns:
        return ""
    dts = pd.to_datetime(df["date"], errors="coerce").dropna()
    if dts.empty:
        return ""
    return dts.max().date().isoformat()


def pick_fresher_json(
    local_payload: dict[str, Any] | None,
    local_mtime: float | None,
    drive_payload: dict[str, Any] | None,
    drive_mtime: float | None,
) -> tuple[dict[str, Any], str]:
    """Choose the fresher JSON payload between local cache and Google Drive."""
    has_local = bool(local_payload)
    has_drive = bool(drive_payload)
    if has_local and not has_drive:
        return local_payload or {}, "Local cache"
    if has_drive and not has_local:
        return drive_payload or {}, "Google Drive"
    if not has_local and not has_drive:
        return {}, "Unavailable"

    l_date, l_ts = _extract_json_freshness(local_payload)
    d_date, d_ts = _extract_json_freshness(drive_payload)
    if d_date > l_date:
        return drive_payload or {}, "Google Drive"
    if l_date > d_date:
        return local_payload or {}, "Local cache"
    if d_ts > l_ts:
        return drive_payload or {}, "Google Drive"
    if l_ts > d_ts:
        return local_payload or {}, "Local cache"
    if (drive_mtime or 0.0) > (local_mtime or 0.0):
        return drive_payload or {}, "Google Drive"
    return local_payload or {}, "Local cache"


def pick_fresher_csv(
    local_df: pd.DataFrame | None,
    local_label: str,
    local_mtime: float | None,
    drive_df: pd.DataFrame | None,
    drive_mtime: float | None,
) -> tuple[pd.DataFrame, str]:
    """Choose the fresher CSV DataFrame between local cache and Google Drive."""
    has_local = local_df is not None and not local_df.empty
    has_drive = drive_df is not None and not drive_df.empty
    if has_local and not has_drive:
        return local_df, local_label
    if has_drive and not has_local:
        return drive_df, "Google Drive"
    if not has_local and not has_drive:
        return pd.DataFrame(), "Unavailable"

    l_date = _extract_csv_freshness(local_df)
    d_date = _extract_csv_freshness(drive_df)
    if d_date > l_date:
        return drive_df, "Google Drive"
    if l_date > d_date:
        return local_df, local_label
    if (drive_mtime or 0.0) > (local_mtime or 0.0):
        return drive_df, "Google Drive"
    return local_df, local_label


def _load_daily_return_and_fwd_frame(
    *,
    adj_path: Path,
    min_date: date,
    max_date: date | None,
    horizon: int = DEFAULT_HORIZON,
    horizons: tuple[int, ...] = (10, 20),
) -> pd.DataFrame:
    """Load clean daily return + forward open-to-open returns for portfolio MTM and IC."""
    con = duckdb.connect()
    adj_sql = str(adj_path).replace("'", "''")
    max_clause = f"AND date <= DATE '{max_date.isoformat()}'" if max_date else ""
    df = con.execute(
        f"""
        SELECT
            security_uid,
            symbol,
            date,
            adj_open,
            adj_close,
            ret_total,
            prev_trade_gap_days,
            is_demerger_ex,
            is_rights_ex,
            is_return_clean
        FROM read_parquet('{adj_sql}')
        WHERE series = 'EQ'
          AND date >= DATE '{min_date.isoformat()}'
          {max_clause}
        ORDER BY security_uid, date
        """
    ).df()
    con.close()
    if df.empty:
        return df

    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    g = df.groupby("security_uid", sort=False)
    o_entry = g["adj_open"].shift(-1)

    # Mask forward windows that cross an exchange demerger/rights event or >21d gap
    step_bad = (
        ~df["is_return_clean"].fillna(False).to_numpy(dtype=bool)
        | df["is_demerger_ex"].fillna(False).to_numpy(dtype=bool)
        | df["is_rights_ex"].fillna(False).to_numpy(dtype=bool)
        | df["prev_trade_gap_days"].gt(21).fillna(True).to_numpy(dtype=bool)
    )
    df["_bad"] = step_bad.astype(float)
    bad_grp = df.groupby("security_uid", sort=False)["_bad"]
    for h in sorted({int(horizon), *(int(x) for x in horizons)}):
        o_exit = g["adj_open"].shift(-(1 + h))
        fwd = np.where((o_entry > 0) & (o_exit > 0), o_exit / o_entry - 1.0, np.nan)
        bad_forward = (
            bad_grp.transform(lambda s, _h=h: s.shift(-1).rolling(_h + 1, min_periods=1).max().shift(-_h))
            .fillna(1.0)
            > 0
        )
        df[f"fwd_o2o_{h}d"] = np.where(bad_forward | (fwd < -0.95) | (fwd > 5.0), np.nan, fwd)
    df["daily_mtm_ret"] = np.where(
        step_bad | df["ret_total"].isna(),
        0.0,
        np.clip(df["ret_total"].fillna(0.0).to_numpy(dtype=float), -0.50, 1.0),
    )
    return df.drop(columns=["_bad"])


def simulate_daily_mtm_portfolio(
    elig: pd.DataFrame,
    daily_returns: pd.DataFrame,
    *,
    start_date: date = LIVE_INCEPTION_DATE,
    horizon: int = DEFAULT_HORIZON,
    cost_bps: float = DEFAULT_COST_BPS,
    enter_n: int = ENTER_TOP_N,
    exit_rank: int = EXIT_RANK,
    max_weight: float = MAX_WEIGHT,
) -> pd.DataFrame:
    """Replay continuous Top-50 hysteresis strategy with daily mark-to-market equity."""
    all_dates = sorted(elig["date"].unique())
    if not all_dates:
        return pd.DataFrame()

    # Seed from earliest available eligible dates so hysteresis state matches continuous live portfolio
    reb_set = set(all_dates[::horizon])
    elig_by_date = {d: grp for d, grp in elig.groupby("date", sort=False)}
    ret_by_date = {
        d: dict(zip(grp["security_uid"], grp["daily_mtm_ret"]))
        for d, grp in daily_returns.groupby("date", sort=False)
    }

    held_weights: dict[str, float] = {}
    pending_target: dict[str, float] | None = None
    pending_turnover: float = 0.0
    nav_port = 1.0
    nav_univ = 1.0
    rows: list[dict[str, Any]] = []

    for d in all_dates:
        d_ts = pd.Timestamp(d).normalize()
        univ_grp = elig_by_date.get(d)
        r_map = ret_by_date.get(d, {})

        # Realize daily MTM return at date d using holdings active at end of d-1 (rebalanced at open if pending)
        cost_drag = 0.0
        if pending_target is not None:
            held_weights = pending_target
            cost_drag = (cost_bps / 10000.0) * pending_turnover
            pending_target = None
            pending_turnover = 0.0

        if held_weights:
            port_gross = sum(w * float(r_map.get(uid, 0.0)) for uid, w in held_weights.items())
            port_net = (1.0 + port_gross) * (1.0 - cost_drag) - 1.0
            denom = 1.0 + port_gross
            if denom > 0:
                held_weights = {
                    uid: w * (1.0 + float(r_map.get(uid, 0.0))) / denom
                    for uid, w in held_weights.items()
                }
        else:
            port_gross = 0.0
            port_net = 0.0

        if univ_grp is not None and not univ_grp.empty:
            u_rets = [float(r_map.get(uid, 0.0)) for uid in univ_grp["security_uid"]]
            univ_ret = float(np.mean(u_rets)) if u_rets else 0.0
        else:
            univ_ret = 0.0

        if d_ts.date() >= start_date:
            nav_port *= 1.0 + port_net
            nav_univ *= 1.0 + univ_ret
            rows.append(
                {
                    "date": d_ts,
                    "port_ret": port_net,
                    "univ_ret": univ_ret,
                    "nav_port": nav_port,
                    "nav_univ": nav_univ,
                    "n_held": len(held_weights),
                    "rebalance_cost_bps": round(cost_drag * 10000.0, 2),
                }
            )

        # If d is a signal rebalance date, compute target weights effective next session (t+1)
        if d in reb_set and univ_grp is not None and len(univ_grp) >= enter_n:
            tgt = select_top_n_with_hysteresis(
                univ_grp, list(held_weights.keys()), enter_n=enter_n, exit_rank=exit_rank
            )
            tgt["target_weight"] = compute_inv_vol_weights(tgt["vol_20d"], max_weight=max_weight)
            w_new = dict(zip(tgt["security_uid"], tgt["target_weight"]))
            all_uids = set(held_weights) | set(w_new)
            to = 0.5 * sum(abs(w_new.get(u, 0.0) - held_weights.get(u, 0.0)) for u in all_uids)
            if not held_weights:
                to = 0.5
            pending_target = w_new
            pending_turnover = float(to)

    out = pd.DataFrame(rows)
    if not out.empty:
        out["peak_port"] = out["nav_port"].cummax()
        out["dd_port_pct"] = (out["nav_port"] / out["peak_port"] - 1.0) * 100.0
        out["peak_univ"] = out["nav_univ"].cummax()
        out["dd_univ_pct"] = (out["nav_univ"] / out["peak_univ"] - 1.0) * 100.0
    return out


def _window_perf(mtm_df: pd.DataFrame, tail_days: int | None = None) -> dict[str, Any]:
    if mtm_df.empty:
        return {
            "days": 0,
            "net_ret_pct": None,
            "univ_ret_pct": None,
            "excess_ret_pct": None,
            "ann_sharpe": None,
            "max_dd_pct": None,
            "current_dd_pct": None,
        }
    sub = mtm_df.tail(tail_days).copy() if tail_days is not None else mtm_df.copy()
    pr = sub["port_ret"].to_numpy(dtype=float)
    ur = sub["univ_ret"].to_numpy(dtype=float)
    eq_p = np.cumprod(1.0 + pr)
    eq_u = np.cumprod(1.0 + ur)
    mdd_win = float((eq_p / np.maximum.accumulate(eq_p) - 1.0).min() * 100.0)
    cur_dd = float(sub["dd_port_pct"].iloc[-1])
    std = float(pr.std(ddof=1)) if len(pr) > 1 else float("nan")
    sharpe = float(pr.mean() / std * np.sqrt(252.0)) if len(pr) > 5 and np.isfinite(std) and std > 0 else None
    net_pct = float((eq_p[-1] - 1.0) * 100.0)
    univ_pct = float((eq_u[-1] - 1.0) * 100.0)
    return {
        "days": int(len(sub)),
        "start_date": pd.Timestamp(sub["date"].min()).date().isoformat(),
        "end_date": pd.Timestamp(sub["date"].max()).date().isoformat(),
        "net_ret_pct": round(net_pct, 2),
        "univ_ret_pct": round(univ_pct, 2),
        "excess_ret_pct": round(net_pct - univ_pct, 2),
        "ann_sharpe": round(sharpe, 2) if sharpe is not None else None,
        "max_dd_pct": round(mdd_win, 2),
        "current_dd_pct": round(cur_dd, 2),
    }


def classify_health(report: dict[str, Any]) -> tuple[str, list[str]]:
    """Classify overall strategy health into HEALTHY / WATCH / ALERT with explicit triggers."""
    alerts: list[str] = []
    watches: list[str] = []

    dq = report.get("data_quality", {})
    if int(dq.get("eligible_count", 0) or 0) < 500:
        alerts.append(f"eligible_count={dq.get('eligible_count')} < 500")
    if float(dq.get("delivery_coverage_pct", 0.0) or 0.0) < 95.0:
        alerts.append(f"delivery_coverage_pct={dq.get('delivery_coverage_pct')}% < 95%")
    if int(dq.get("fno_overlap_count", 0) or 0) > 0:
        alerts.append(f"fno_overlap_count={dq.get('fno_overlap_count')} > 0")
    if float(dq.get("max_target_weight_pct", 0.0) or 0.0) > 5.05:
        alerts.append(f"max_target_weight_pct={dq.get('max_target_weight_pct')}% > 5.05%")

    perf_live = report.get("performance", {}).get("since_inception", {})
    perf_1m = report.get("performance", {}).get("trailing_1m_21d", {})
    perf_3m = report.get("performance", {}).get("trailing_3m_63d", {})
    ic_1m = report.get("ic_10d_fwd", {}).get("blend_ma10_mom60", {}).get("trailing_1m_21d", {})
    ic_3m = report.get("ic_10d_fwd", {}).get("blend_ma10_mom60", {}).get("trailing_3m_63d", {})

    cur_dd = perf_live.get("current_dd_pct")
    if cur_dd is not None:
        if cur_dd <= -20.0:
            alerts.append(f"current_drawdown={cur_dd:.2f}% <= -20%")
        elif cur_dd <= -12.0:
            watches.append(f"current_drawdown={cur_dd:.2f}% <= -12%")

    ic3 = ic_3m.get("mean_ic")
    ex3 = perf_3m.get("excess_ret_pct")
    if ic3 is not None and ic3 < 0.0 and ex3 is not None and ex3 < -5.0:
        alerts.append(f"3m_ic={ic3:.4f} < 0 and 3m_excess={ex3:.2f}% < -5%")
    elif ic3 is not None and ic3 < 0.015:
        watches.append(f"3m_ic={ic3:.4f} < 0.015")

    ic1 = ic_1m.get("mean_ic")
    if ic1 is not None and ic1 < -0.02:
        watches.append(f"1m_ic={ic1:.4f} < -0.02")

    ret1 = perf_1m.get("net_ret_pct")
    if ret1 is not None and ret1 <= -10.0:
        watches.append(f"1m_net_ret={ret1:.2f}% <= -10%")

    if alerts:
        return "ALERT", alerts + watches
    if watches:
        return "WATCH", watches
    return "HEALTHY", ["All data-quality, drawdown, and multi-horizon IC checks within normal bounds."]


def run_health_check(
    *,
    as_of: date | None = None,
    inception_date: date = LIVE_INCEPTION_DATE,
    lookback_days: int = 420,
    horizon: int = DEFAULT_HORIZON,
    cost_bps: float = DEFAULT_COST_BPS,
    adj_path: Path = ADJ_FULL_PATH,
    deliv_path: Path = DELIV_FULL_PATH,
    fno_hist_path: Path = FNO_HIST_PATH,
    fno_2026_path: Path = FNO_2026_PATH,
    state_path: Path = DEFAULT_STATE_PATH,
    pull_from_drive: bool = False,
) -> dict[str, Any]:
    """Compute full live IC, drawdown, and data-integrity health report."""
    if pull_from_drive:
        store = _drive_store_if_ready(require_write=False)
        DEFAULT_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        _ensure_local_from_drive(store, adj_path, f"{REMOTE_NSE_OFFICIAL}/{adj_path.name}")
        _ensure_local_from_drive(store, deliv_path, f"{REMOTE_NSE_OFFICIAL}/{deliv_path.name}")
        _ensure_local_from_drive(store, fno_hist_path, f"{REMOTE_NSE_OFFICIAL}/fno/{fno_hist_path.name}")
        _ensure_local_from_drive(store, fno_2026_path, f"{REMOTE_NSE_OFFICIAL}/fno/{fno_2026_path.name}")
        _ensure_local_from_drive(store, FNO_CUR_PATH, f"{REMOTE_NSE_OFFICIAL}/fno/{FNO_CUR_PATH.name}")
        _ensure_local_from_drive(store, state_path, f"{REMOTE_NSE_OFFICIAL}/{state_path.name}")

    ref_end = as_of or date.today()
    min_required_lookback = max(int(lookback_days), max(0, (ref_end - inception_date).days) + 140)
    elig = load_eligible_signal_panel(
        as_of=as_of,
        lookback_days=min_required_lookback,
        adj_path=adj_path,
        deliv_path=deliv_path,
        fno_hist_path=fno_hist_path,
        fno_2026_path=fno_2026_path,
    )
    if elig.empty:
        raise RuntimeError("No eligible rows available for health check.")

    min_d = pd.Timestamp(elig["date"].min()).date()
    max_d = pd.Timestamp(elig["date"].max()).date()

    all_horizons = tuple(sorted({int(horizon), 20}))
    daily_ret = _load_daily_return_and_fwd_frame(
        adj_path=adj_path, min_date=min_d, max_date=max_d, horizon=horizon, horizons=all_horizons
    )
    fwd_cols = [f"fwd_o2o_{h}d" for h in all_horizons]
    merged_ic = elig.merge(
        daily_ret[["security_uid", "date", *fwd_cols]],
        on=["security_uid", "date"],
        how="left",
    )
    merged_live_ic = merged_ic[merged_ic["date"] >= pd.Timestamp(inception_date)]

    def _compute_ic_summary(fwd_col: str) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for sig in ("blend_ma10_mom60", "deliv_ma10", "ret_60"):
            ic_df = _spearman_ic_daily(merged_live_ic, sig, fwd_col)
            out[sig] = {
                "trailing_1m_21d": _summarize_ic_window(ic_df, 21),
                "trailing_3m_63d": _summarize_ic_window(ic_df, 63),
                "since_inception": _summarize_ic_window(ic_df, None),
            }
        return out

    ic_summary = _compute_ic_summary(f"fwd_o2o_{horizon}d")
    ic_20d_summary = _compute_ic_summary("fwd_o2o_20d")

    mtm_df = simulate_daily_mtm_portfolio(
        elig, daily_ret, start_date=inception_date, horizon=horizon, cost_bps=cost_bps
    )
    mtm_h20_df = simulate_daily_mtm_portfolio(
        elig, daily_ret, start_date=inception_date, horizon=20, cost_bps=cost_bps
    )

    latest_elig = elig[elig["date"] == pd.Timestamp(max_d)]
    deliv_cov = (
        float(latest_elig["delivery_pct"].notna().mean() * 100.0)
        if not latest_elig.empty and "delivery_pct" in latest_elig.columns
        else 0.0
    )

    # Verify latest target portfolio (from state or simulated day targets) has zero F&O leakage
    state_payload: dict[str, Any] = {}
    if state_path.exists() and state_path.stat().st_size > 0:
        state_payload = json.loads(state_path.read_text(encoding="utf-8"))
    state_holdings: dict[str, Any] = state_payload.get("holdings", {})
    last_rebalance_date = state_payload.get("last_rebalance_date")
    held_syms = {str(v.get("symbol", "")).upper() for v in state_holdings.values()} if state_holdings else set()
    fno_syms: set[str] = set()
    if fno_2026_path.exists():
        con = duckdb.connect()
        c_sql = str(fno_2026_path).replace("'", "''")
        fno_rows = con.execute(
            f"""
            SELECT DISTINCT UPPER(TRIM(CAST(symbol AS VARCHAR)))
            FROM read_parquet('{c_sql}')
            WHERE TRY_CAST(date AS DATE) = (SELECT MAX(TRY_CAST(date AS DATE)) FROM read_parquet('{c_sql}'))
              AND COALESCE(fno_available, 0) > 0
            """
        ).fetchall()
        con.close()
        fno_syms = {str(r[0]) for r in fno_rows if r and r[0]}
    fno_overlap = sorted(held_syms & fno_syms)
    max_state_wt = (
        max(float(v.get("weight", 0.0)) * 100.0 for v in state_holdings.values())
        if state_holdings
        else 0.0
    )

    report: dict[str, Any] = {
        "strategy": "blend_ma10_mom60_top50_buf_inv_vol",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "as_of_date": max_d.isoformat(),
        "inception_date": inception_date.isoformat(),
        "weights_mutated": False,
        "performance": {
            "trailing_1m_21d": _window_perf(mtm_df, 21),
            "trailing_3m_63d": _window_perf(mtm_df, 63),
            "since_inception": _window_perf(mtm_df, None),
        },
        "performance_h20": {
            "trailing_1m_21d": _window_perf(mtm_h20_df, 21),
            "trailing_3m_63d": _window_perf(mtm_h20_df, 63),
            "since_inception": _window_perf(mtm_h20_df, None),
        },
        "ic_10d_fwd": ic_summary,
        "ic_20d_fwd": ic_20d_summary,
        "data_quality": {
            "eligible_count": int(len(latest_elig)),
            "delivery_coverage_pct": round(deliv_cov, 2),
            "state_holdings_count": int(len(state_holdings)),
            "max_target_weight_pct": round(max_state_wt, 2),
            "fno_overlap_count": int(len(fno_overlap)),
            "fno_overlap_symbols": fno_overlap,
            "last_rebalance_date": last_rebalance_date,
        },
    }
    status, reasons = classify_health(report)
    report["status"] = status
    report["reasons"] = reasons
    return report


def _append_history_csv(history_csv: Path, report: dict[str, Any]) -> None:
    history_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "as_of_date",
        "generated_at_utc",
        "status",
        "ret_1m_pct",
        "excess_1m_pct",
        "ret_3m_pct",
        "excess_3m_pct",
        "ret_live_pct",
        "excess_live_pct",
        "sharpe_live",
        "max_dd_live_pct",
        "current_dd_pct",
        "ic_1m",
        "ic_3m",
        "ic_live",
        "eligible_count",
        "delivery_coverage_pct",
        "reasons",
    ]
    perf = report["performance"]
    ic = report["ic_10d_fwd"]["blend_ma10_mom60"]
    dq = report["data_quality"]
    new_row = {
        "as_of_date": report["as_of_date"],
        "generated_at_utc": report["generated_at_utc"],
        "status": report["status"],
        "ret_1m_pct": perf["trailing_1m_21d"]["net_ret_pct"],
        "excess_1m_pct": perf["trailing_1m_21d"]["excess_ret_pct"],
        "ret_3m_pct": perf["trailing_3m_63d"]["net_ret_pct"],
        "excess_3m_pct": perf["trailing_3m_63d"]["excess_ret_pct"],
        "ret_live_pct": perf["since_inception"]["net_ret_pct"],
        "excess_live_pct": perf["since_inception"]["excess_ret_pct"],
        "sharpe_live": perf["since_inception"]["ann_sharpe"],
        "max_dd_live_pct": perf["since_inception"]["max_dd_pct"],
        "current_dd_pct": perf["since_inception"]["current_dd_pct"],
        "ic_1m": ic["trailing_1m_21d"]["mean_ic"],
        "ic_3m": ic["trailing_3m_63d"]["mean_ic"],
        "ic_live": ic["since_inception"]["mean_ic"],
        "eligible_count": dq["eligible_count"],
        "delivery_coverage_pct": dq["delivery_coverage_pct"],
        "reasons": "; ".join(report["reasons"]),
    }

    existing: list[dict[str, Any]] = []
    if history_csv.exists() and history_csv.stat().st_size > 0:
        with history_csv.open("r", encoding="utf-8", newline="") as fh:
            for r in csv.DictReader(fh):
                if r.get("as_of_date") != new_row["as_of_date"]:
                    existing.append(r)
    existing.append(new_row)
    existing.sort(key=lambda r: str(r.get("as_of_date", "")))
    with history_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(existing)


def _format_markdown_summary(report: dict[str, Any]) -> str:
    p = report["performance"]
    ic = report["ic_10d_fwd"]
    dq = report["data_quality"]
    lines = [
        f"## `blend_ma10_mom60` Live Health Check — **{report['status']}** (`{report['as_of_date']}`)",
        "",
        f"- **Verdict reasons:** {'; '.join(report['reasons'])}",
        f"- **Data quality:** `eligible={dq['eligible_count']}`, `delivery_cov={dq['delivery_coverage_pct']}%`, `fno_overlap={dq['fno_overlap_count']}`, `max_wt={dq['max_target_weight_pct']}%`",
        "",
        "| Window | Net Return | Equal-Wt Univ | Excess | Sharpe | Max DD | Current DD |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for label, key in (
        ("1M (21d)", "trailing_1m_21d"),
        ("3M (63d)", "trailing_3m_63d"),
        (f"Live (>= {report['inception_date']})", "since_inception"),
    ):
        w = p[key]
        lines.append(
            f"| {label} | {w['net_ret_pct']}% | {w['univ_ret_pct']}% | {w['excess_ret_pct']}% | "
            f"{w['ann_sharpe']} | {w['max_dd_pct']}% | {w['current_dd_pct']}% |"
        )
    lines.extend(
        [
            "",
            "| Signal (10d `t+1` Open IC) | 1M (21d) Mean IC (Pos%) | 3M (63d) Mean IC (Pos%) | Live Mean IC (t-stat, Pos%) |",
            "|---|---:|---:|---:|",
        ]
    )
    for sig in ("blend_ma10_mom60", "deliv_ma10", "ret_60"):
        s1 = ic[sig]["trailing_1m_21d"]
        s3 = ic[sig]["trailing_3m_63d"]
        sl = ic[sig]["since_inception"]
        lines.append(
            f"| `{sig}` | {s1['mean_ic']} ({s1['pos_pct']}%) | {s3['mean_ic']} ({s3['pos_pct']}%) | "
            f"{sl['mean_ic']} (t={sl['t_stat']}, {sl['pos_pct']}%) |"
        )
    p20 = report.get("performance_h20", {}).get("since_inception")
    ic20 = report.get("ic_20d_fwd", {}).get("blend_ma10_mom60", {}).get("since_inception")
    if p20 or ic20:
        lines.append("")
        parts: list[str] = []
        if p20 and p20.get("days", 0) > 0:
            parts.append(
                f"`h=20d` live continuous: **{p20['net_ret_pct']}%** vs Univ `{p20['univ_ret_pct']}%` "
                f"(Sharpe `{p20['ann_sharpe']}`, Max DD `{p20['max_dd_pct']}%`)"
            )
        if ic20 and ic20.get("days", 0) > 0:
            parts.append(
                f"`20d` fwd Rank IC: **{ic20['mean_ic']}** (t=`{ic20['t_stat']}`, positive on `{ic20['pos_pct']}%` of `{ic20['days']}` sessions)"
            )
        lines.append("- **Rolling OOS `20d` check:** " + " | ".join(parts))
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--as-of", default=None, help="Evaluation date YYYY-MM-DD (default: latest)")
    ap.add_argument("--pull-drive", action="store_true", help="Pull latest archives/history from Drive first")
    ap.add_argument("--sync-drive", action="store_true", help="Upload health JSON & history CSV to Drive")
    ap.add_argument("--fail-on-alert", action="store_true", help="Exit non-zero if status == ALERT")
    ap.add_argument("--json-out", type=Path, default=DEFAULT_HEALTH_JSON)
    ap.add_argument("--history-csv", type=Path, default=DEFAULT_HEALTH_HISTORY_CSV)
    args = ap.parse_args()

    as_of_d = date.fromisoformat(args.as_of) if args.as_of else None
    if args.pull_drive:
        _ensure_local_from_drive(
            _drive_store_if_ready(require_write=False),
            args.history_csv,
            f"{REMOTE_NSE_OFFICIAL}/{args.history_csv.name}",
        )

    report = run_health_check(as_of=as_of_d, pull_from_drive=args.pull_drive)
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    _append_history_csv(args.history_csv, report)

    md = _format_markdown_summary(report)
    print(md, flush=True)
    print(json.dumps(report, indent=2), flush=True)

    summary_file = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_file:
        with open(summary_file, "a", encoding="utf-8") as fh:
            fh.write(md)

    if args.sync_drive:
        sync_outputs_to_drive([args.json_out, args.history_csv])

    if args.fail_on_alert and report["status"] == "ALERT":
        raise SystemExit(f"blend_ma10_mom60 health status ALERT: {report['reasons']}")


if __name__ == "__main__":
    main()
