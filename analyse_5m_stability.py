#!/usr/bin/env python3
"""Stage 3 of the Drive-only 5-minute backtest: stability, accuracy and net P&L.

Reads the Stage 2 ledger (``ledger/symbol=<SYM>.parquet``) one symbol at a time and
streams the aggregates, so 500 symbols x 500 sessions x 4 horizons never has to fit in
memory at once.

Labels are joined here, never stored in the ledger: the realised price is the archive
``Close`` at ``target_ts`` (the bar is close-stamped, so that *is* the price at the
horizon), and the realised return is ``realised / reference_close - 1``.

Outputs (under ``--out-dir``, default ``<work>/analysis``):

* ``summary.json``   - per-horizon accuracy, calibration, churn and net P&L
* ``verdict.json``   - explicit PASS/FAIL checks
* ``calibration.parquet``, ``flip_matrix.parquet``, ``lead_time.parquet``, ``equity.parquet``

P&L convention: every fired signal is an independent decision->horizon trade entered at
the decision bar's close and exited at ``target_ts``. Gross return is
``direction * realised_return``; a flat round-trip cost (default 30 bps, sensitivity
20/40) is charged per trade. This measures signal quality, not a capital-constrained
portfolio, so overlapping symbols are intentionally not netted.

The advisory robustness block evaluates each signal horizon separately against the
same 15:30 IST exit. It reports both independent entries and the first fired entry
per symbol and session, using only holdout trades with valid prices. The close-only
stress test uses the next bar's Open (Close fallback). With close-stamped bars,
the next Open can coincide with the decision boundary.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

import retrain_to_close_job as R
from assemble_native_5m_bars import _frame
from pretrain_pipeline import _finite_report

IST = "Asia/Kolkata"
ANALYSIS_DIR = "analysis"
AUC_BINS = 100
CALIB_BINS = 10
COST_BPS = (20.0, 30.0, 40.0)
SIGN_FLIP_SEED = 42
SIGN_FLIP_PERMUTATIONS = 10_000
FLIP_LIMIT = 0.35
COVERAGE_FLOOR = 0.85
AUC_FLOOR = 0.52
MIN_HOLDOUT_ROWS = 5_000


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


# --------------------------------------------------------------------------------------
# small, testable math
# --------------------------------------------------------------------------------------
def horizon_label(k_steps: pd.Series, is_close: pd.Series) -> pd.Series:
    """``close`` for the 15:30 horizon, ``k1``/``k3``/``k6`` for the fixed-step ones."""
    k = k_steps.astype("int64").astype(str)
    return pd.Series(np.where(is_close.astype(bool), "close", "k" + k), index=k_steps.index)


def position_of(signal: pd.Series) -> np.ndarray:
    s = signal.astype(str).str.upper().to_numpy()
    return np.where(s == "BUY", 1.0, np.where(s == "SELL", -1.0, 0.0))


def binned_auc(n_pos: np.ndarray, n_neg: np.ndarray) -> float:
    """AUC of a score from per-bin positive/negative counts (bins in increasing score order)."""
    n_pos = np.asarray(n_pos, float)
    n_neg = np.asarray(n_neg, float)
    total_pos, total_neg = n_pos.sum(), n_neg.sum()
    if total_pos <= 0 or total_neg <= 0:
        return float("nan")
    below = np.concatenate([[0.0], np.cumsum(n_neg)])[:-1]
    return float(np.sum(n_pos * (below + 0.5 * n_neg)) / (total_pos * total_neg))


def stable_lead_minutes(close_signals: pd.Series, minutes_to_close: pd.Series) -> float:
    """Minutes before 15:30 at which the close-horizon signal stopped changing for good."""
    s = close_signals.astype(str).to_numpy()
    if len(s) == 0:
        return float("nan")
    changes = np.flatnonzero(s[1:] != s[:-1])
    first = int(changes[-1] + 1) if len(changes) else 0
    return float(minutes_to_close.to_numpy(float)[first])


def _lead_bucket(minutes: float) -> str:
    if not np.isfinite(minutes):
        return "unknown"
    if minutes >= 180:
        return "3h+"
    if minutes >= 120:
        return "2-3h"
    if minutes >= 60:
        return "1-2h"
    if minutes >= 30:
        return "30-60m"
    return "<30m"


# --------------------------------------------------------------------------------------
# per-symbol streaming
# --------------------------------------------------------------------------------------
def _empty_stats(horizon: str, split: str) -> dict[str, Any]:
    return {
        "horizon": horizon,
        "split": split,
        "n": 0,
        "n_up": 0,
        "sum_p": 0.0,
        "sum_er": 0.0,
        "sum_fr": 0.0,
        "sum_er_fr": 0.0,
        "sum_er2": 0.0,
        "sum_fr2": 0.0,
        "sum_abs_er_minus_fr": 0.0,
        "sum_brier": 0.0,
        "sum_abs_fr": 0.0,
    }


def _add_stats(acc: dict[str, Any], p: np.ndarray, er: np.ndarray, fr: np.ndarray, y: np.ndarray) -> None:
    acc["n"] += int(len(p))
    acc["n_up"] += int(y.sum())
    acc["sum_p"] += float(p.sum())
    acc["sum_er"] += float(er.sum())
    acc["sum_fr"] += float(fr.sum())
    acc["sum_er_fr"] += float((er * fr).sum())
    acc["sum_er2"] += float((er * er).sum())
    acc["sum_fr2"] += float((fr * fr).sum())
    acc["sum_abs_er_minus_fr"] += float(np.abs(er - fr).sum())
    acc["sum_brier"] += float(((p - y) ** 2).sum())
    acc["sum_abs_fr"] += float(np.abs(fr).sum())


def _score_hist(p: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    idx = np.clip((p * AUC_BINS).astype(int), 0, AUC_BINS - 1)
    return (
        np.bincount(idx[y == 1], minlength=AUC_BINS),
        np.bincount(idx[y == 0], minlength=AUC_BINS),
    )


def _calibration_rows(horizon: str, p: np.ndarray, er: np.ndarray, fr: np.ndarray, y: np.ndarray) -> pd.DataFrame:
    idx = np.clip((p * CALIB_BINS).astype(int), 0, CALIB_BINS - 1)
    frame = pd.DataFrame({"bin": idx, "p": p, "er": er, "fr": fr, "y": y})
    grouped = frame.groupby("bin", sort=True).agg(
        n=("p", "size"), sum_p=("p", "sum"), sum_y=("y", "sum"),
        sum_er=("er", "sum"), sum_fr=("fr", "sum"),
    )
    grouped["horizon"] = horizon
    return grouped.reset_index()


def _flip_rows(frame: pd.DataFrame) -> pd.DataFrame:
    """Adjacent-slot transitions inside one symbol, per horizon and signal variant."""
    rows: list[pd.DataFrame] = []
    ordered = frame.sort_values(["horizon", "decision_ts"])
    for horizon, group in ordered.groupby("horizon", sort=True):
        gap = group["decision_ts"].diff().eq(pd.Timedelta(minutes=5))
        p = pd.to_numeric(group["p_up"], errors="coerce")
        delta_p = p.diff().abs()
        dir_from = np.sign(p.shift(1) - 0.5)
        dir_to = np.sign(p - 0.5)
        for variant, column in (("gated", "signal"), ("raw", "signal_raw")):
            pair = pd.DataFrame(
                {
                    "from": group[column].shift(1),
                    "to": group[column],
                    "gap": gap,
                    "delta_p": delta_p,
                    "dir_from": dir_from,
                    "dir_to": dir_to,
                }
            )
            pair = pair[pair["gap"] & pair["from"].notna() & pair["to"].notna()]
            if pair.empty:
                continue
            counts = pair.groupby(["from", "to"], sort=True).size().rename("count").reset_index()
            counts["horizon"], counts["variant"] = horizon, variant
            # Keep weighted counters, not per-symbol means: the report sums these across
            # symbols, and averaging a per-symbol rate would weight a 3-slot symbol the
            # same as a 75-slot one.
            counts["dir_flips"] = int((pair["dir_from"] != pair["dir_to"]).sum())
            counts["delta_p_sum"] = float(pair["delta_p"].sum())
            counts["delta_p_n"] = int(pair["delta_p"].notna().sum())
            counts["transitions"] = int(len(pair))
            rows.append(counts)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(
        columns=["from", "to", "count", "horizon", "variant", "dir_flips", "delta_p_sum", "delta_p_n", "transitions"]
    )


def _equity_rows(frame: pd.DataFrame) -> pd.DataFrame:
    """Per-session gross/net sums for each horizon and signal variant."""
    session = frame["decision_ts"].dt.strftime("%Y-%m-%d")
    symbol = str(frame["symbol"].iloc[0]) if len(frame) and "symbol" in frame else ""
    stable = bool(frame["stable"].iloc[0]) if len(frame) and "stable" in frame else True
    out: list[pd.DataFrame] = []
    for variant, column in (("gated", "signal"), ("raw", "signal_raw")):
        direction = position_of(frame[column])
        gross = direction * frame["fr"].to_numpy(float)
        traded = (direction != 0) & np.isfinite(gross)
        piece = pd.DataFrame(
            {"session": session, "horizon": frame["horizon"], "variant": variant,
             "gross": gross, "traded": traded, "win": traded & (gross > 0),
             "symbol": symbol, "stable": stable}
        )
        piece = piece[piece["traded"]]
        if piece.empty:
            continue
        out.append(
            piece.groupby(["session", "horizon", "variant", "symbol", "stable"], sort=True).agg(
                trades=("gross", "size"), gross=("gross", "sum"), wins=("win", "sum")
            ).reset_index()
        )
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(
        columns=["session", "horizon", "variant", "symbol", "stable", "trades", "gross", "wins"]
    )


def _next_bar_returns(
    closes: pd.Series, opens: pd.Series | None, decision: pd.Series, exit_ts: pd.Series,
    price: np.ndarray, eligible: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Select the next archive timestamp before inspecting its prices. Never skip a bad fill."""
    lag_bps = np.full(len(decision), np.nan)
    used_open = np.zeros(len(decision), dtype=bool)
    closes = closes.sort_index()
    closes = closes.loc[closes.index == closes.index.floor("5min")]
    rows = np.flatnonzero(eligible)
    pos = closes.index.searchsorted(decision.iloc[rows], side="right")
    found = pos < len(closes)
    rows, pos = rows[found], pos[found]
    # A strictly later stamp before the decision day's 15:30 is necessarily same-session.
    before_close = closes.index[pos] < pd.DatetimeIndex(exit_ts.iloc[rows])
    rows, pos = rows[before_close], pos[before_close]
    entry = closes.iloc[pos].to_numpy(float, copy=True)
    if opens is not None:
        opening = opens.reindex(closes.index[pos]).to_numpy(float, na_value=np.nan)
        valid = np.isfinite(opening) & (opening > 0)
        entry[valid] = opening[valid]
        used_open[rows] = valid
    valid = np.isfinite(entry) & (entry > 0)
    with np.errstate(over="ignore"):
        lag_bps[rows[valid]] = (price[rows[valid]] / entry[valid] - 1.0) * 1e4
    return lag_bps, used_open


def _robustness_partials(
    frame: pd.DataFrame, closes: pd.Series, holdout_mask: pd.Series, bars: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Retain session aggregates plus the first gated close trade per symbol-session."""
    decision = frame["decision_ts"].dt
    decision = decision.tz_localize(IST) if decision.tz is None else decision.tz_convert(IST)
    exit_ts = decision.dt.normalize() + pd.Timedelta(hours=15, minutes=30)
    if isinstance(closes.index, pd.DatetimeIndex) and str(closes.index.tz) != IST:
        closes = closes.tz_localize(IST) if closes.index.tz is None else closes.tz_convert(IST)
    if bars is not None and str(bars.index.tz) != IST:
        bars = bars.tz_localize(IST) if bars.index.tz is None else bars.tz_convert(IST)
    price = closes.reindex(pd.DatetimeIndex(exit_ts)).to_numpy(float)
    valid_price = np.isfinite(price) & (price > 0)
    coverage = pd.DataFrame({"session": frame["session"], "valid_close_rows": valid_price, "holdout": holdout_mask})
    coverage = coverage.loc[frame["horizon"] == "close"].groupby(["holdout", "session"], sort=True).agg(
        close_rows=("valid_close_rows", "size"), valid_close_rows=("valid_close_rows", "sum"),
    ).reset_index()

    ref = frame["reference_close"].to_numpy(float)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        return_bps = (price / ref - 1.0) * 1e4
    valid_trade = valid_price & np.isfinite(ref) & (ref > 0) & np.isfinite(return_bps)
    eligible = (holdout_mask & (decision < exit_ts)).to_numpy()
    lag_bps, used_open = _next_bar_returns(
        closes, bars.get("Open") if bars is not None else None, decision, exit_ts, price,
        eligible & valid_trade & frame["horizon"].eq("close").to_numpy(),
    )
    parts = []
    lag_parts = []
    symbol = str(frame["symbol"].iloc[0]) if "symbol" in frame and len(frame) else ""
    coverage["symbol"] = symbol
    coverage["prior_volume"] = np.nan
    if bars is not None and "Volume" in bars:
        # The current session's full volume is unknown at decision time.
        volume = bars["Volume"]
        medians = volume.where(np.isfinite(volume) & (volume >= 0)).groupby(bars.index.normalize()).median()
        medians.index = medians.index.strftime("%Y-%m-%d")
        coverage["prior_volume"] = coverage["session"].map(medians.shift(1))
    keys = ["horizon", "symbol", "session"]
    for variant, column in (("gated", "signal"), ("raw", "signal_raw")):
        direction = position_of(frame[column])
        fired = eligible & (direction != 0)
        trades = frame.loc[fired, ["horizon", "session", "decision_ts"]].assign(
            symbol=symbol, gross_bps=direction[fired] * return_bps[fired],
            valid=valid_trade[fired], variant=variant,
            lag_bps=direction[fired] * lag_bps[fired], used_open=used_open[fired],
            side=np.where(direction[fired] > 0, "BUY", "SELL"), reference_close=ref[fired],
        )
        # Pick the entry before checking labels so missing data cannot move the entry later.
        first = trades.sort_values("decision_ts", kind="stable").drop_duplicates(keys)
        if variant == "gated":
            splits = first.loc[first["valid"] & first["horizon"].eq("close"),
                               ["symbol", "session", "side", "reference_close", "gross_bps", "lag_bps"]]
        for accounting, selected in (("pooled", trades), ("non_overlapping", first)):
            grouped = selected.loc[selected["valid"]].groupby([*keys, "variant"], sort=True).agg(
                trades=("gross_bps", "size"), gross_bps=("gross_bps", "sum"),
            ).reset_index()
            parts.append(grouped.assign(accounting=accounting))
            lagged = selected.loc[np.isfinite(selected["lag_bps"])].groupby(["symbol", "session"]).agg(
                trades=("lag_bps", "size"), gross_bps=("lag_bps", "sum"), open_fills=("used_open", "sum"),
            ).reset_index()
            lag_parts.append(lagged.assign(variant=variant, accounting=accounting))
    return coverage, pd.concat(parts, ignore_index=True), pd.concat(lag_parts, ignore_index=True), splits


def symbol_partials(
    ledger: pd.DataFrame,
    closes: pd.Series,
    *,
    holdout_sessions: Iterable[str],
    stable: bool = True,
    bars: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Every partial aggregate for one symbol ledger frame.

    ``closes`` is the archive Close series (tz-aware IST) for this symbol; ``target_ts``
    is reindexed against it to obtain the realised label.

    ``stable`` marks a symbol whose replay window starts with the earliest session of the
    union (it existed for the whole window). Symbols listed later get a ``holdout_stable``
    split and a ``stable`` column on ``equity`` so the report can show survivorship
    sensitivity; the archive itself cannot contain names that were delisted, so this is a
    disclosure, not a fix.
    """
    frame = ledger.copy()
    frame["horizon"] = horizon_label(frame["k_steps"], frame["is_close"])
    frame["session"] = frame["decision_ts"].dt.strftime("%Y-%m-%d")
    closes = closes.tz_localize(IST) if closes.index.tz is None else closes.tz_convert(IST)
    frame["realised"] = closes.reindex(pd.DatetimeIndex(frame["target_ts"])).to_numpy(float)
    ref = frame["reference_close"].to_numpy(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        frame["fr"] = (frame["realised"] / ref - 1.0).where((frame["realised"] > 0) & (ref > 0))
    frame = frame.replace([np.inf, -np.inf], np.nan)

    frame["p_up"] = pd.to_numeric(frame["p_up"], errors="coerce")
    frame["exp_return"] = pd.to_numeric(frame["exp_return"], errors="coerce")
    frame["fr"] = pd.to_numeric(frame["fr"], errors="coerce")

    holdout = set(holdout_sessions)
    holdout_mask = frame["session"].isin(holdout)
    frame["stable"] = bool(stable)

    # Flips, P&L and lead time are decision-level aggregates, so they are evaluated on the
    # holdout only. The frozen bundle was trained through ``trained_through``; including the
    # earlier sessions would make the verdict's net-P&L check partly in-sample.
    holdout_frame = frame.loc[holdout_mask]

    quality = {
        "rows": int(len(frame)),
        "labelled": int(frame["fr"].notna().sum()),
        "holdout": int((frame["fr"].notna() & holdout_mask).sum()),
        "close_rows": int((frame["horizon"] == "close").sum()),
        "coverage_sum": float(pd.to_numeric(frame["feature_coverage"], errors="coerce").sum()),
        "coverage_n": int(pd.to_numeric(frame["feature_coverage"], errors="coerce").notna().sum()),
        "below_70_sum": int((pd.to_numeric(frame["feature_coverage"], errors="coerce") < 0.70).sum()),
    }

    stats: dict[tuple[str, str], dict[str, Any]] = {}
    hists: list[dict[str, Any]] = []
    calib: list[pd.DataFrame] = []
    base_ok = frame["fr"].notna() & frame["p_up"].notna() & frame["exp_return"].notna()
    for horizon, group in frame.groupby("horizon", sort=True):
        ok = base_ok.loc[group.index]
        splits = [("all", pd.Series(True, index=group.index)),
                  ("holdout", holdout_mask.loc[group.index])]
        if stable:
            splits.append(("holdout_stable", holdout_mask.loc[group.index]))
        for split, mask in splits:
            sel = ok & mask
            if not sel.any():
                continue
            sub = group.loc[sel]
            p = sub["p_up"].to_numpy(float)
            er = sub["exp_return"].to_numpy(float)
            fr = sub["fr"].to_numpy(float)
            y = (fr > 0).astype(float)
            acc = stats.setdefault((horizon, split), _empty_stats(horizon, split))
            _add_stats(acc, p, er, fr, y)
            n_pos, n_neg = _score_hist(p, y)
            hists.append({"horizon": horizon, "split": split, "n_pos": n_pos, "n_neg": n_neg})
        if ok.any():
            sub = group.loc[ok & holdout_mask.loc[group.index]]
            if len(sub):
                calib.append(
                    _calibration_rows(
                        horizon,
                        sub["p_up"].to_numpy(float),
                        sub["exp_return"].to_numpy(float),
                        sub["fr"].to_numpy(float),
                        (sub["fr"].to_numpy(float) > 0).astype(float),
                    )
                )

    lead = (
        holdout_frame.loc[holdout_frame["horizon"] == "close"]
        .groupby("session", sort=True)
        .apply(lambda g: pd.Series({
            "final_signal": str(g["signal"].iloc[-1]),
            "lead_minutes": stable_lead_minutes(g["signal"], g["minutes_to_close"]),
        }), include_groups=False)
        .reset_index()
    )
    if lead.empty:
        lead = pd.DataFrame(columns=["session", "final_signal", "lead_minutes"])
    lead["bucket"] = lead["lead_minutes"].map(_lead_bucket)
    lead["symbol"] = str(frame["symbol"].iloc[0]) if len(frame) else ""
    close_coverage, robustness_trades, lagged, splits = _robustness_partials(frame, closes, holdout_mask, bars)

    return {
        "symbol": str(frame["symbol"].iloc[0]) if len(frame) and "symbol" in frame else "",
        "stable": bool(stable),
        "roster": {
            "symbol": str(frame["symbol"].iloc[0]) if len(frame) and "symbol" in frame else "",
            "sessions": int(frame["session"].nunique()),
            "first_session": str(frame["session"].min()),
            "last_session": str(frame["session"].max()),
            "stable": bool(stable),
        },
        "stats": list(stats.values()),
        "hists": hists,
        "calibration": pd.concat(calib, ignore_index=True) if calib else pd.DataFrame(),
        "flips": _flip_rows(holdout_frame),
        "equity": _equity_rows(holdout_frame),
        "close_coverage": close_coverage,
        "robustness_trades": robustness_trades,
        "lagged": lagged,
        "splits": splits,
        "robustness_horizons": set(frame["horizon"]),
        "lead": lead,
        "quality": quality,
    }


# --------------------------------------------------------------------------------------
# aggregation / report
# --------------------------------------------------------------------------------------
def combine(partials: list[dict[str, Any]]) -> dict[str, Any]:
    stats: dict[tuple[str, str], dict[str, Any]] = {}
    for part in partials:
        for row in part["stats"]:
            key = (row["horizon"], row["split"])
            acc = stats.setdefault(key, _empty_stats(*key))
            for field, value in row.items():
                if field in ("horizon", "split"):
                    continue
                acc[field] += value
    hists: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
    for part in partials:
        for row in part["hists"]:
            key = (row["horizon"], row["split"])
            n_pos, n_neg = hists.get(key, (np.zeros(AUC_BINS), np.zeros(AUC_BINS)))
            hists[key] = (n_pos + row["n_pos"], n_neg + row["n_neg"])
    frames = {name: [p[name] for p in partials if len(p[name])] for name in
              ("calibration", "flips", "equity", "lead")}
    merged = {name: (pd.concat(parts, ignore_index=True) if parts else pd.DataFrame())
              for name, parts in frames.items()}
    quality = {
        "rows": sum(p["quality"]["rows"] for p in partials),
        "labelled": sum(p["quality"]["labelled"] for p in partials),
        "holdout": sum(p["quality"]["holdout"] for p in partials),
        "close_rows": sum(p["quality"]["close_rows"] for p in partials),
        "symbols": len(partials),
        "stable_symbols": sum(1 for p in partials if p.get("stable")),
    }
    coverage_sum = sum(p["quality"]["coverage_sum"] for p in partials)
    coverage_n = sum(p["quality"]["coverage_n"] for p in partials)
    below = sum(p["quality"]["below_70_sum"] for p in partials)
    rows = max(quality["rows"], 1)
    quality["mean_coverage"] = float(coverage_sum / coverage_n) if coverage_n else float("nan")
    quality["share_coverage_below_70"] = float(below / rows)
    roster = [p["roster"] for p in partials if p.get("roster")]
    for name in ("close_coverage", "robustness_trades", "lagged", "splits"):
        merged[name] = pd.concat([p[name] for p in partials], ignore_index=True) if partials else pd.DataFrame()
    horizons = sorted({h for p in partials for h in p["robustness_horizons"]})
    return {"stats": stats, "hists": hists, **merged, "quality": quality, "roster": roster,
            "robustness_horizons": horizons}


def _pnl_block(equity: pd.DataFrame, *, cost_bps: float) -> dict[str, Any]:
    pnl: dict[str, Any] = {}
    if not len(equity):
        return pnl
    daily = equity.groupby(["session", "horizon", "variant"], sort=True).agg(
        trades=("trades", "sum"), gross=("gross", "sum"), wins=("wins", "sum")
    ).reset_index()
    for variant in sorted(daily["variant"].unique()):
        pnl[variant] = {}
        for horizon, group in daily[daily["variant"] == variant].groupby("horizon", sort=True):
            trades = int(group["trades"].sum())
            if trades == 0:
                continue
            gross = float(group["gross"].sum())
            pnl[variant][horizon] = {
                "trades": trades,
                "hit_rate": float(group["wins"].sum()) / trades,
                "gross_bps": gross / trades * 1e4,
                **{f"net_bps_{int(c)}": (gross - c / 1e4 * trades) / trades * 1e4 for c in COST_BPS},
                "sessions_traded": int(group["session"].nunique()),
            }
            net = group.assign(net=group["gross"] - cost_bps / 1e4 * group["trades"])
            pnl[variant][horizon]["daily_net_bps"] = [float(v) * 1e4 for v in net["net"].to_numpy()]
    return pnl


def _close_coverage_summary(coverage: pd.DataFrame, *, holdout: bool = False) -> dict[str, Any]:
    daily = coverage.groupby("session", sort=True)[["close_rows", "valid_close_rows"]].sum() if len(coverage) else coverage
    rows = int(daily["close_rows"].sum()) if len(daily) else 0
    valid = int(daily["valid_close_rows"].sum()) if len(daily) else 0
    pct = 100.0 * daily["valid_close_rows"] / daily["close_rows"] if rows else pd.Series(dtype=float)
    result = {
        "close_rows": rows,
        "valid_close_rows": valid,
        "overall_pct": 100.0 * valid / rows if rows else None,
        "session_min_pct": float(pct.min()) if rows else None,
        "session_median_pct": float(pct.median()) if rows else None,
        "session_max_pct": float(pct.max()) if rows else None,
    }
    if holdout:
        zero = sorted(pct.index[pct.eq(0)].astype(str))
        result.update(zero_coverage_sessions=zero, zero_coverage_session_count=len(zero))
    return result


def _finite_number(value: float) -> float | None:
    return float(value) if np.isfinite(value) else None


def _session_ci(means: np.ndarray) -> dict[str, Any]:
    """Each traded session contributes one equally weighted mean net return."""
    n = len(means)
    mean = _finite_number(means.mean()) if n else None
    se = _finite_number(means.std(ddof=1) / np.sqrt(n)) if n >= 2 and np.any(means != means[0]) else None
    return {
        "n_sessions": n,
        "mean_net_bps": mean,
        "session_clustered_se": se or None,
        "t_statistic": _finite_number(mean / se) if mean is not None and se else None,
        "lower_99_bps": _finite_number(mean - student_t.ppf(0.99, n - 1) * se) if mean is not None and se else None,
        "fraction_positive": float(np.mean(means > 0)) if n else None,
        "median_net_bps": _finite_number(np.median(means)) if n else None,
    }


def _sign_flip_p_value(means: np.ndarray) -> float | None:
    """One-sided randomization test against zero, with a Monte Carlo plus-one correction."""
    if len(means) < 2 or not np.isfinite(means).all():
        return None
    rng = np.random.default_rng(SIGN_FLIP_SEED)
    flipped = rng.integers(0, 2, size=(SIGN_FLIP_PERMUTATIONS, len(means)), dtype=np.int8)
    # A flipped mean is at least as high as observed when the flipped subset sums to <= 0.
    extreme = np.count_nonzero(np.einsum("ij,j->i", flipped, means) <= 0.0)
    return (int(extreme) + 1) / (SIGN_FLIP_PERMUTATIONS + 1)


def _robustness_trade_summary(group: pd.DataFrame) -> dict[str, Any]:
    n = int(group["trades"].sum())
    gross = float(group["gross_bps"].sum())
    by_symbol = group.groupby("symbol", sort=True)[["gross_bps", "trades"]].sum()
    top_symbols = by_symbol.nlargest(10, "gross_bps")
    by_symbol_session = group.groupby(["symbol", "session"], sort=True)["gross_bps"].sum()
    top_sessions_n = (len(by_symbol_session) + 99) // 100
    remaining = by_symbol.drop(top_symbols.index)
    remaining_n = int(remaining["trades"].sum())
    remaining_gross = float(remaining["gross_bps"].sum())
    daily = group.groupby("session", sort=True)[["gross_bps", "trades"]].sum()
    daily_gross = (daily["gross_bps"] / daily["trades"]).to_numpy(float)

    return {
        "trades": n,
        "gross_concentration": {
            "top_10_symbols_share": _finite_number(top_symbols["gross_bps"].sum() / gross) if gross > 0 else None,
            "top_1_pct_symbol_sessions_share": (
                _finite_number(by_symbol_session.nlargest(top_sessions_n).sum() / gross) if gross > 0 else None
            ),
        },
        "by_cost_bps": {
            str(int(cost)): {
                "net_bps_per_trade": _finite_number(gross / n - cost) if n else None,
                "h1": _session_ci(daily_gross - cost),
                "h2": {
                    "net_bps_excluding_top_10_symbols": (
                        _finite_number(remaining_gross / remaining_n - cost) if remaining_n else None
                    ),
                    "sign_flip_p_value": _sign_flip_p_value(daily_gross - cost),
                },
            }
            for cost in COST_BPS
        },
    }


def _entry_lag_summary(lagged: pd.DataFrame, empty: dict[str, Any]) -> dict[str, Any]:
    groups = {}
    sources = set()
    empty = {**empty, "entry_price_source_counts": {"Open": 0, "Close": 0}}
    for key, group in lagged.groupby(["variant", "accounting"], sort=True):
        block = _robustness_trade_summary(group)
        opens = int(group["open_fills"].sum())
        block["entry_price_source_counts"] = {"Open": opens, "Close": block["trades"] - opens}
        sources.update(k for k, count in block["entry_price_source_counts"].items() if count)
        groups[key] = block
    return {
        "entry_price_source": "mixed" if len(sources) > 1 else next(iter(sources), "MISSING"),
        "by_horizon": {"close": {
            variant: {
                accounting: groups.get((variant, accounting), empty)
                for accounting in ("pooled", "non_overlapping")
            }
            for variant in ("gated", "raw")
        }},
    }


def _split_metrics(group: pd.DataFrame, column: str) -> dict[str, Any]:
    gross = group[column]
    daily = gross.groupby(group["session"]).mean().to_numpy(float)
    return {
        "trades": len(group),
        "by_cost_bps": {
            str(cost): {
                "net_bps_per_trade": _finite_number(gross.mean() - cost) if len(group) else None,
                "h1": _session_ci(daily - cost),
            }
            for cost in (30, 40)
        },
    }


def _tradability_summary(splits: pd.DataFrame, coverage: pd.DataFrame) -> dict[str, Any]:
    """Use identical decision-time buckets for both fills, including untraded peers in volume ranks."""
    peers = coverage.loc[coverage["holdout"], ["session", "symbol", "prior_volume"]].copy()
    median = peers.groupby("session")["prior_volume"].transform("median")
    peers["liquidity"] = np.where(peers["prior_volume"] >= median, "top_half", "bottom_half")
    peers.loc[peers["prior_volume"].isna(), "liquidity"] = "MISSING"
    splits = splits.merge(peers, on=["session", "symbol"], how="left")
    tiers = ("lt_50", "50_to_250", "gte_250")
    splits["tier"] = pd.cut(splits["reference_close"], [0, 50, 250, np.inf], right=False, labels=tiers)
    result = {}
    for name, column in (("baseline", "gross_bps"), ("entry_lag_1bar", "lag_bps")):
        trades = splits.loc[np.isfinite(splits[column])]
        result[name] = {
            "by_side": {s: _split_metrics(trades.loc[trades["side"] == s], column) for s in ("BUY", "SELL")},
            "by_price_tier": {t: _split_metrics(trades.loc[trades["tier"] == t], column) for t in tiers},
            "by_liquidity": {
                half: _split_metrics(trades.loc[trades["liquidity"] == half], column)
                for half in ("bottom_half", "top_half", "MISSING")
            } if peers["prior_volume"].notna().any() else "MISSING",
        }
    return result


def _robustness_summary(combined: dict[str, Any]) -> dict[str, Any]:
    coverage = combined["close_coverage"]
    trades = combined["robustness_trades"]
    groups = {}
    if len(trades):
        for key, group in trades.groupby(["horizon", "variant", "accounting"], sort=True):
            groups[key] = _robustness_trade_summary(group)
    horizons = combined["robustness_horizons"]
    empty = _robustness_trade_summary(trades.iloc[:0]) if horizons else {}
    return {
        "advisory": True,
        "evaluated": "holdout",
        "exit_time_ist": "15:30",
        "sign_flip": {"seed": SIGN_FLIP_SEED, "permutations": SIGN_FLIP_PERMUTATIONS, "alternative": "greater"},
        "close_label_coverage": {
            "all": _close_coverage_summary(coverage),
            "holdout": _close_coverage_summary(
                coverage.loc[coverage["holdout"]] if len(coverage) else coverage, holdout=True,
            ),
        },
        "entry_lag_1bar": _entry_lag_summary(combined["lagged"], empty) if horizons else {},
        "by_side_and_price_tier": _tradability_summary(combined["splits"], coverage) if horizons else {},
        "by_horizon": {
            horizon: {
                variant: {
                    accounting: groups.get((horizon, variant, accounting), empty)
                    for accounting in ("pooled", "non_overlapping")
                }
                for variant in ("gated", "raw")
            }
            for horizon in horizons
        },
    }


def summarise(combined: dict[str, Any], *, holdout: int, cost_bps: float,
              window_first: str | None = None) -> dict[str, Any]:
    by_horizon: dict[str, Any] = {}
    for (horizon, split), acc in sorted(combined["stats"].items()):
        if split != "all":
            continue
        hold = combined["stats"].get((horizon, "holdout"))
        n_pos, n_neg = combined["hists"].get((horizon, "all"), (None, None))
        n_pos_h, n_neg_h = combined["hists"].get((horizon, "holdout"), (None, None))
        n = max(acc["n"], 1)
        mean_p = acc["sum_p"] / n
        er, fr = acc["sum_er"] / n, acc["sum_fr"] / n
        cov_er = max(acc["sum_er2"] / n - er * er, 0.0)
        cov_fr = max(acc["sum_fr2"] / n - fr * fr, 0.0)
        denom = math_sqrt(cov_er * cov_fr)
        ic = (acc["sum_er_fr"] / n - er * fr) / denom if denom > 0 else float("nan")
        entry = {
            "rows": int(acc["n"]),
            "up_rate": acc["n_up"] / n,
            "mean_p": mean_p,
            "auc_all": binned_auc(*combined["hists"].get((horizon, "all"), (np.zeros(AUC_BINS),) * 2)),
            "brier_all": acc["sum_brier"] / n,
            "brier_baseline_all": (acc["n_up"] / n) * (1 - acc["n_up"] / n),
            "mean_er_bps": er * 1e4,
            "mean_fr_bps": fr * 1e4,
            "mean_abs_fr_bps": acc["sum_abs_fr"] / n * 1e4,
            "mae_er_bps": acc["sum_abs_er_minus_fr"] / n * 1e4,
            "return_ic": ic,
        }
        if hold and hold["n"]:
            nh = hold["n"]
            entry.update(
                {
                    "holdout_rows": int(nh),
                    "holdout_auc": binned_auc(*combined["hists"].get((horizon, "holdout"), (np.zeros(AUC_BINS),) * 2)),
                    "holdout_brier": hold["sum_brier"] / nh,
                    "holdout_brier_baseline": (hold["n_up"] / nh) * (1 - hold["n_up"] / nh),
                    "holdout_up_rate": hold["n_up"] / nh,
                    "holdout_mean_er_bps": hold["sum_er"] / nh * 1e4,
                    "holdout_mean_fr_bps": hold["sum_fr"] / nh * 1e4,
                    "holdout_mae_er_bps": hold["sum_abs_er_minus_fr"] / nh * 1e4,
                }
            )
            stable = combined["stats"].get((horizon, "holdout_stable"))
            if stable and stable["n"]:
                ns = stable["n"]
                entry.update(
                    {
                        "holdout_stable_rows": int(ns),
                        "holdout_stable_auc": binned_auc(
                            *combined["hists"].get((horizon, "holdout_stable"), (np.zeros(AUC_BINS),) * 2)),
                        "holdout_stable_brier": stable["sum_brier"] / ns,
                    }
                )
        by_horizon[horizon] = entry

    flips = combined["flips"]
    flip_summary: dict[str, Any] = {}
    if len(flips):
        for (horizon, variant), group in flips.groupby(["horizon", "variant"], sort=True):
            # Every adjacent pair lands in exactly one (from, to) cell, so the cell counts
            # sum to the transition total even after concatenating symbols.
            transitions = int(group["count"].sum())
            same = float(group.loc[group["from"] == group["to"], "count"].sum())
            deltas = int(group["delta_p_n"].sum())
            flip_summary.setdefault(horizon, {})[variant] = {
                "transitions": transitions,
                "flip_rate": 1.0 - same / transitions if transitions else float("nan"),
                "direction_flip_rate": float(group["dir_flips"].sum()) / transitions if transitions else float("nan"),
                "mean_abs_delta_p": float(group["delta_p_sum"].sum()) / deltas if deltas else float("nan"),
            }

    equity = combined["equity"]
    pnl = _pnl_block(equity, cost_bps=cost_bps)
    stable_equity = equity[equity["stable"].astype(bool)] if len(equity) else equity
    pnl_stable = _pnl_block(stable_equity, cost_bps=cost_bps)

    lead = combined["lead"]
    lead_summary: dict[str, Any] = {}
    if len(lead):
        buckets = lead["bucket"].value_counts(normalize=True, sort=False)
        lead_summary = {
            "mean_lead_minutes": float(lead["lead_minutes"].mean()),
            "median_lead_minutes": float(lead["lead_minutes"].median()),
            "share": {str(k): float(v) for k, v in buckets.items()},
            "by_final_signal": {
                str(sig): {
                    "n": int(len(group)),
                    "median_lead_minutes": float(group["lead_minutes"].median()),
                }
                for sig, group in lead.groupby("final_signal", sort=True)
            },
        }

    roster = pd.DataFrame(combined.get("roster") or [])
    universe: dict[str, Any] = {}
    if len(roster):
        late = sorted(roster.loc[~roster["stable"].astype(bool), "symbol"].astype(str).tolist())
        close_hold = combined["stats"].get(("close", "holdout")) or {}
        close_stable = combined["stats"].get(("close", "holdout_stable")) or {}
        universe = {
            "symbols": int(len(roster)),
            "stable_symbols": int(roster["stable"].astype(bool).sum()),
            "late_listed_symbols": late,
            "late_listed_share": float(len(late) / len(roster)),
            "window_first": window_first or str(roster["first_session"].min()),
            "window_last": str(roster["last_session"].max()),
            "holdout_close_rows_stable_share": (
                float(close_stable.get("n", 0)) / float(close_hold.get("n", 1))
                if close_hold.get("n") else None
            ),
            "note": (
                "stable = the symbol's replayed window starts at the union's first session. "
                "The archive cannot contain names delisted before it was built, so this only "
                "bounds the survivorship bias; it does not remove it."
            ),
        }

    return {
        "generated_at": _now(),
        "settings": {
            "holdout_sessions": int(holdout),
            "cost_bps": float(cost_bps),
            "cost_bps_grid": list(COST_BPS),
            "evaluated": "holdout",
        },
        "quality": combined["quality"],
        "by_horizon": by_horizon,
        "flip": flip_summary,
        "pnl": pnl,
        "pnl_stable": pnl_stable,
        "universe": universe,
        "lead_time": lead_summary,
        "robustness": _robustness_summary(combined),
    }


def math_sqrt(value: float) -> float:
    return float(np.sqrt(value)) if value > 0 else 0.0


def verdict_report(summary: dict[str, Any], *, policy_active: bool) -> dict[str, Any]:
    """Explicit PASS/FAIL checks. The gated series is judged when the gate is active."""
    variant = "gated" if policy_active else "raw"
    close = summary["by_horizon"].get("close", {})
    pnl = (summary.get("pnl", {}).get(variant) or {}).get("close", {})
    flip = (summary.get("flip", {}).get("close") or {}).get(variant, {})
    quality = summary.get("quality", {})
    checks = {
        "holdout_rows_sufficient": bool(close.get("holdout_rows", 0) >= MIN_HOLDOUT_ROWS),
        "auc_close_above_chance": bool(close.get("holdout_auc", float("nan")) >= AUC_FLOOR),
        "net_positive_after_40bps": bool(pnl.get("net_bps_40", float("-inf")) > 0),
        "flip_rate_close_within_budget": bool(flip.get("flip_rate", float("nan")) <= FLIP_LIMIT),
        "coverage_ok": bool(quality.get("mean_coverage", 0.0) >= COVERAGE_FLOOR),
    }
    failed = [name for name, ok in checks.items() if not ok]
    return {
        "generated_at": _now(),
        "verdict": "PASS" if not failed else "FAIL",
        "variant_judged": variant,
        "checks": checks,
        "failed": failed,
        "thresholds": {
            "min_holdout_rows": MIN_HOLDOUT_ROWS,
            "auc_floor": AUC_FLOOR,
            "flip_limit": FLIP_LIMIT,
            "coverage_floor": COVERAGE_FLOOR,
            "net_cost_bps": 40.0,
        },
    }


# --------------------------------------------------------------------------------------
# driver
# --------------------------------------------------------------------------------------
def analyse(
    work_root: str | Path,
    *,
    out_dir: str | Path | None = None,
    holdout_sessions: int = 150,
    cost_bps: float = 30.0,
    symbols: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Stream the ledger, join realised labels from the archive, and write the report."""
    work = Path(work_root).resolve()
    ledger_doc = json.loads((work / "ledger.json").read_text(encoding="utf-8"))
    hydration = json.loads((work / "hydration.json").read_text(encoding="utf-8"))
    archive_root = Path(hydration["archive_root"])
    ledger_dir = Path(ledger_doc.get("ledger_dir") or work / "ledger")
    target = Path(out_dir).resolve() if out_dir else work / ANALYSIS_DIR
    target.mkdir(parents=True, exist_ok=True)

    sessions = sorted({str(d) for d in (hydration.get("session_dates") or [])})
    holdout = max(1, min(int(holdout_sessions), len(sessions))) if sessions else int(holdout_sessions)
    holdout_set = set(sessions[-holdout:]) if sessions else set()

    # Survivorship: a symbol is "stable" when its own replay window starts with the
    # union's earliest session, i.e. it existed for the whole window. Late-listed names
    # are still reported, but not used for the stable sensitivity split.
    per_symbol = ledger_doc.get("per_symbol") or {}
    firsts = [str(r["first_session"]) for r in per_symbol.values() if r.get("first_session")]
    window_first = min(firsts) if firsts else None
    stable_symbols = {
        str(sym) for sym, rec in per_symbol.items()
        if rec.get("first_session") and window_first and str(rec["first_session"]) <= window_first
    }

    allow = {str(s).strip().upper() for s in (symbols or {}) if str(s).strip()}
    paths = sorted(ledger_dir.glob("symbol=*.parquet"))
    if allow:
        paths = [p for p in paths if R._norm_symbol(p.stem.split("=", 1)[1]) in allow]
    if not paths:
        raise RuntimeError(f"no ledger parquet under {ledger_dir}")

    partials: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []
    for index, path in enumerate(paths, 1):
        symbol = R._norm_symbol(path.stem.split("=", 1)[1])
        archive = archive_root / f"symbol={symbol}" / f"{symbol}.parquet"
        if not archive.is_file():
            candidates = sorted((archive_root / f"symbol={symbol}").glob("*.parquet"))
            if not candidates:
                skipped.append({"symbol": symbol, "reason": "archive_missing"})
                continue
            archive = candidates[0]
        try:
            ledger = pd.read_parquet(path)
            if ledger.empty:
                skipped.append({"symbol": symbol, "reason": "empty_ledger"})
                continue
            bars = _frame(archive)
            closes = bars["Close"].astype(float).sort_index()
            closes = closes[~closes.index.duplicated(keep="last")]
            partials.append(symbol_partials(
                ledger, closes, holdout_sessions=holdout_set, bars=bars,
                stable=(symbol in stable_symbols) if stable_symbols else True,
            ))
        except Exception as exc:  # noqa: BLE001 - isolate one symbol
            skipped.append({"symbol": symbol, "reason": f"{type(exc).__name__}: {exc}"})
        if index % 25 == 0:
            print(f"BACKTEST_ANALYSIS_PROGRESS symbols={index}/{len(paths)}", flush=True)

    if not partials:
        raise RuntimeError("no symbol ledger produced analysable rows")

    combined = combine(partials)
    summary = summarise(combined, holdout=holdout, cost_bps=cost_bps, window_first=window_first)
    # A market-wide missing close leaves no ledger rows. Keep it visible
    # from the holdout start onward without inventing trades or prices.
    if holdout_set:
        excluded = sorted(day for day in set(hydration.get("partial_sessions_excluded") or []) - set(sessions)
                          if day >= min(holdout_set))
        coverage = summary["robustness"]["close_label_coverage"]["holdout"]
        coverage["excluded_missing_close_sessions"] = excluded
        zero = sorted(set(coverage["zero_coverage_sessions"]).union(excluded))
        coverage.update(zero_coverage_sessions=zero, zero_coverage_session_count=len(zero))
    summary.update(
        {
            "ledger": {
                "bundle_sha256": ledger_doc.get("bundle_sha256"),
                "bundle_version": ledger_doc.get("bundle_version"),
                "bundle_gate": ledger_doc.get("bundle_gate"),
                "policy_active": ledger_doc.get("policy_active"),
                "policy_note": ledger_doc.get("policy_note"),
                "horizons": ledger_doc.get("horizons"),
                "feature_count": ledger_doc.get("feature_count"),
                "feature_warmup": ledger_doc.get("feature_warmup"),
            },
            "sessions": {
                "first": sessions[0] if sessions else None,
                "last": sessions[-1] if sessions else None,
                "count": len(sessions),
                "holdout_first": sessions[-holdout] if sessions else None,
                "holdout_count": holdout,
            },
            "symbols": {
                "analysed": len(partials),
                "skipped": skipped,
            },
        }
    )
    verdict = verdict_report(summary, policy_active=bool(ledger_doc.get("policy_active")))

    summary = _finite_report(summary)
    (target / "summary.json").write_text(json.dumps(summary, indent=2, default=_json_default, allow_nan=False), encoding="utf-8")
    (target / "verdict.json").write_text(json.dumps(verdict, indent=2, sort_keys=True), encoding="utf-8")
    _write_tables(combined, target)

    print(
        "BACKTEST_ANALYSIS="
        + json.dumps(
            {
                "symbols": len(partials),
                "rows": summary["quality"]["rows"],
                "holdout": holdout,
                "verdict": verdict["verdict"],
                "failed": verdict["failed"],
                "close_auc": summary["by_horizon"].get("close", {}).get("holdout_auc"),
                "close_net_bps_30": (summary.get("pnl", {}).get("gated") or {}).get("close", {}).get("net_bps_30"),
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return {"summary": summary, "verdict": verdict, "out_dir": str(target),
            "roster": combined["roster"]}


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return str(value)


def _write_tables(combined: dict[str, Any], target: Path) -> None:
    calib = combined["calibration"]
    if len(calib):
        grouped = calib.groupby(["horizon", "bin"], sort=True).agg(
            n=("n", "sum"), sum_p=("sum_p", "sum"), sum_y=("sum_y", "sum"),
            sum_er=("sum_er", "sum"), sum_fr=("sum_fr", "sum"),
        ).reset_index()
        grouped["mean_p"] = grouped["sum_p"] / grouped["n"]
        grouped["frac_up"] = grouped["sum_y"] / grouped["n"]
        grouped["mean_er_bps"] = grouped["sum_er"] / grouped["n"] * 1e4
        grouped["mean_fr_bps"] = grouped["sum_fr"] / grouped["n"] * 1e4
        grouped[["horizon", "bin", "n", "mean_p", "frac_up", "mean_er_bps", "mean_fr_bps"]].to_parquet(
            target / "calibration.parquet", index=False
        )
    flips = combined["flips"]
    if len(flips):
        grouped = flips.groupby(["horizon", "variant", "from", "to"], sort=True).agg(
            count=("count", "sum"),
            dir_flips=("dir_flips", "sum"),
            delta_p_sum=("delta_p_sum", "sum"),
            delta_p_n=("delta_p_n", "sum"),
        ).reset_index()
        totals = grouped.groupby(["horizon", "variant"], sort=True).agg(
            transitions=("count", "sum"),
            dir_flips_total=("dir_flips", "sum"),
            delta_p_sum_total=("delta_p_sum", "sum"),
            delta_p_n_total=("delta_p_n", "sum"),
        ).reset_index()
        grouped = grouped.merge(totals, on=["horizon", "variant"], how="left")
        grouped["share"] = grouped["count"] / grouped["transitions"].replace(0, np.nan)
        grouped["direction_flip_rate"] = grouped["dir_flips_total"] / grouped["transitions"].replace(0, np.nan)
        grouped["mean_abs_delta_p"] = grouped["delta_p_sum_total"] / grouped["delta_p_n_total"].replace(0, np.nan)
        grouped[[
            "horizon", "variant", "from", "to", "count", "share",
            "direction_flip_rate", "mean_abs_delta_p", "transitions",
        ]].to_parquet(target / "flip_matrix.parquet", index=False)
    equity = combined["equity"]
    if len(equity):
        daily = equity.groupby(["session", "horizon", "variant"], sort=True).agg(
            trades=("trades", "sum"), gross=("gross", "sum"), wins=("wins", "sum")
        ).reset_index().sort_values(["variant", "horizon", "session"])
        daily["net_bps_30"] = (daily["gross"] - 0.0030 * daily["trades"]) / daily["trades"].replace(0, np.nan) * 1e4
        daily["cum_gross_bps"] = daily.groupby(["variant", "horizon"], sort=True)["gross"].cumsum() * 1e4
        net = daily["gross"] - 0.0030 * daily["trades"]
        daily["cum_net_bps_30"] = net.groupby([daily["variant"], daily["horizon"]], sort=True).cumsum() * 1e4
        daily.to_parquet(target / "equity.parquet", index=False)
    lead = combined["lead"]
    if len(lead):
        buckets = lead.groupby("bucket", sort=True).agg(n=("lead_minutes", "size"))
        buckets["share"] = buckets["n"] / buckets["n"].sum()
        buckets["median_lead_minutes"] = lead.groupby("bucket", sort=True)["lead_minutes"].median()
        buckets.reset_index().to_parquet(target / "lead_time.parquet", index=False)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-root", type=Path, default=Path("/tmp/backtest_5m"))
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--holdout-sessions", type=int, default=150)
    parser.add_argument("--cost-bps", type=float, default=30.0)
    parser.add_argument("--symbols", default="")
    args = parser.parse_args(argv)
    symbols = [s.strip().upper() for s in args.symbols.split(",") if s.strip()] or None
    try:
        analyse(
            args.work_root,
            out_dir=args.out_dir,
            holdout_sessions=args.holdout_sessions,
            cost_bps=args.cost_bps,
            symbols=symbols,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"BACKTEST_ANALYSIS_FAILED {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
