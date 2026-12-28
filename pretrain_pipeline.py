#!/usr/bin/env python3
"""Pre-training and continuous-retraining pipeline for the ALL-NSE 5-minute
multi-horizon model (andromyth/indian-market-trading).

Run offline (Colab or local), never inside Streamlit. Output is a CANDIDATE
bundle plus a JSON report. Nothing here touches production schedules, the
Drive backfill jobs, or the live collectors.

Stages
  Target: ONE label per 5-minute decision bar: is the 15:30 close above the current price (fr_close).
  A  unify_bars       backfill + accumulated live snapshots -> one clean 5m bar table
  B  label table      features_5m.py (native 5-minute features; import the same module in serving)
  C  walk_forward     session-level expanding window, embargo, untouched final holdout
  D  thresholds       chosen on out-of-fold predictions by NET expectancy after costs
  E  gate             promote only if the untouched holdout clears statistical tests
  F  append_day       idempotent daily accumulation of new sessions into the store

Bundle layout per horizon matches the existing serving adapter keys
(classifier_hgb, classifier_logistic, regressor_hgb, regressor_ridge, blend)
and adds `thresholds` and `gate`, which the adapter must be changed to honour.
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from scipy.stats import t as student_t
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from features_5m import DEFAULT_WARMUP, EXEC_COLUMNS, FEATURES_5M, build_training_table_5m
import features_5m_v2 as F2

IST = "Asia/Kolkata"
OHLCV = ["Open", "High", "Low", "Close", "Volume"]
GATE_CONF = 0.99               # one-sided; stricter than 95% because the gate is re-run every night


def tcrit(n_sessions: int, conf: float = GATE_CONF) -> float:
    """Student-t critical value: sessions are few (tens), so the normal quantile would be too lenient."""
    return float(student_t.ppf(conf, max(n_sessions - 1, 1)))


# ----------------------------------------------------------------------------
# Stage A: data unification
# ----------------------------------------------------------------------------
def _ist(ts: pd.Series) -> pd.Series:
    s = pd.to_datetime(ts, errors="coerce")
    return s.dt.tz_localize(IST) if s.dt.tz is None else s.dt.tz_convert(IST)


def unify_bars(backfill: pd.DataFrame | None, live: pd.DataFrame | None,
               min_bars: int = 68, max_gap_min: int = 10, stamp: str = "close") -> tuple[pd.DataFrame, dict]:
    """Merge historical backfill and accumulated live bars into one table.

    Rules (deliberately conservative):
      * columns: symbol, Timestamp (bar CLOSE time), Open, High, Low, Close, Volume
      * on a duplicate (symbol, Timestamp) the backfill bar wins; live only fills gaps
      * invalid prices, off-grid timestamps and out-of-session bars are dropped and counted
      * a (symbol, session) with too few bars or a long gap is EXCLUDED, never interpolated,
        because rolling features over a gap silently change meaning
    """
    parts = []
    for rank, df in ((0, backfill), (1, live)):
        if df is None or len(df) == 0:
            continue
        x = df[["symbol", "Timestamp", *OHLCV]].copy()
        x["symbol"] = x["symbol"].astype(str).str.strip().str.upper()
        x["Timestamp"] = _ist(x["Timestamp"])
        if stamp == "open":                       # re-stamp bar-open times to bar-close times
            x["Timestamp"] = x["Timestamp"] + pd.Timedelta(minutes=5)
        for c in OHLCV:
            x[c] = pd.to_numeric(x[c], errors="coerce")
        x["_rank"] = rank
        parts.append(x)
    if not parts:
        raise ValueError("No bars supplied")
    bars = pd.concat(parts, ignore_index=True)
    rep: dict = {"input_rows": int(len(bars))}

    ohlc = bars[["Open", "High", "Low", "Close"]]
    bad = ~np.isfinite(ohlc).all(axis=1) | (ohlc <= 0).any(axis=1) | (bars["High"] < bars["Low"]) | (bars["Volume"] < 0)
    bad |= bars["Timestamp"].isna()
    rep["dropped_invalid"] = int(bad.sum())
    bars = bars.loc[~bad]

    ts = bars["Timestamp"]
    mod = ts.dt.hour * 60 + ts.dt.minute
    on_grid = ts.eq(ts.dt.floor("5min"))
    in_session = (mod >= 9 * 60 + 15) & (mod <= 15 * 60 + 30) & (ts.dt.day_of_week < 5)
    rep["dropped_off_grid"] = int((~on_grid).sum())
    rep["dropped_out_of_session"] = int((on_grid & ~in_session).sum())
    bars = bars.loc[on_grid & in_session]

    # Source agreement check: if live and backfill disagree, features differ at serve time.
    b0, b1 = bars[bars["_rank"] == 0], bars[bars["_rank"] == 1]
    if len(b0) and len(b1):
        m = b0.merge(b1, on=["symbol", "Timestamp"], suffixes=("_b", "_l"))
        if len(m):
            d = (m["Close_l"] / m["Close_b"] - 1).abs() * 1e4
            rep["source_agreement"] = {"overlap_rows": int(len(m)),
                                       "median_abs_close_diff_bps": float(d.median()),
                                       "share_over_50bps": float((d > 50).mean())}

    bars = bars.sort_values(["symbol", "Timestamp", "_rank"], kind="mergesort")
    before = len(bars)
    bars = bars.drop_duplicates(["symbol", "Timestamp"], keep="first")
    rep["duplicates_removed"] = int(before - len(bars))

    bars["session"] = bars["Timestamp"].dt.floor("D")
    grp = bars.groupby(["symbol", "session"], sort=False)["Timestamp"]
    n = grp.transform("size")
    gap = grp.diff().dt.total_seconds() / 60.0
    maxgap = gap.groupby([bars["symbol"], bars["session"]], sort=False).transform("max").fillna(0)
    first = grp.transform("first")
    open_like = (first.dt.hour * 60 + first.dt.minute) == 9 * 60 + 15     # a close-stamped session cannot start at 09:15
    n_ss = max(int(bars.groupby(["symbol", "session"]).ngroups), 1)
    n_open = int(bars.loc[open_like].groupby(["symbol", "session"]).ngroups)
    rep["open_stamped_sessions"] = n_open
    if n_open / n_ss > 0.01:
        raise RuntimeError(f"{n_open}/{n_ss} symbol-sessions start at 09:15: bars look OPEN-stamped. A close-stamp model would see "
                           "the label bar's data (leakage). Pass stamp='open' to unify_bars to re-stamp, or fix the source.")
    first_mode = (first.dt.hour * 60 + first.dt.minute).mode()
    rep["first_bar_stamp_mode_min"] = int(first_mode.iat[0]) if len(first_mode) else None
    last = grp.transform("max")
    ends_at_close = (last.dt.hour * 60 + last.dt.minute) == 15 * 60 + 30     # the 15:30 bar is the label endpoint
    keep = (n >= min_bars) & (maxgap <= max_gap_min) & ends_at_close & ~open_like   # stray open-stamped sessions: excluded, counted
    rep["symbol_sessions_total"] = int(bars.groupby(["symbol", "session"]).ngroups)
    rep["missing_1530_symbol_sessions"] = int(bars.loc[~ends_at_close].groupby(["symbol", "session"]).ngroups)
    rep["rows_excluded_incomplete_session"] = int((~keep).sum())
    bars = bars.loc[keep].drop(columns=["_rank"]).reset_index(drop=True)
    if bars.empty:
        raise RuntimeError("No complete sessions survive (need >=68 bars, gaps <=10 min, final bar stamped 15:30)")

    spacing = bars.groupby(["symbol", "session"], sort=False)["Timestamp"].diff().dt.total_seconds().dropna() / 60
    rep["median_bar_spacing_min"] = float(spacing.median()) if len(spacing) else None
    if rep["median_bar_spacing_min"] not in (None, 5.0):
        raise RuntimeError("Bars are not 5-minute: training on another frequency breaks feature meaning")
    rep["output_rows"] = int(len(bars))
    rep["sessions"] = int(bars["session"].nunique())
    rep["symbols"] = int(bars["symbol"].nunique())
    return bars, rep


# ----------------------------------------------------------------------------
# Stage C helpers: horizon table, folds, models
# ----------------------------------------------------------------------------
def coverage_report(tbl: pd.DataFrame) -> dict:
    """How much of the table actually has NIFTY and F&O inputs. Check this before trusting any gate result."""
    mkt = [c for c in FEATURES_5M if c.startswith(("mkt_", "rel_"))]
    ts = pd.to_datetime(tbl["decision_ts"], utc=True).dt.tz_convert(IST)
    by_month = tbl["fno_available"].groupby(ts.dt.strftime("%Y-%m")).mean().round(3)
    return {"market_nonnull_share": {c: round(float(tbl[c].notna().mean()), 4) for c in mkt},
            "fno_available_share": round(float(tbl["fno_available"].mean()), 4),
            "fno_available_by_month": by_month.to_dict()}


def add_execution_args(parser: argparse.ArgumentParser, default_cost: float) -> None:
    cost = parser.add_mutually_exclusive_group()
    cost.add_argument("--cost", type=float, default=default_cost, help="Round-trip cost as a fraction")
    cost.add_argument("--cost-bps", type=float, help="Round-trip basis points, e.g. 35")
    parser.add_argument("--entry-lag-bars", type=int, choices=(0, 1), default=0)
    parser.add_argument("--min-price", type=float, default=0.0, help="Minimum decision price in INR")
    parser.add_argument("--min-liquidity-quantile", type=float, default=0.0,
                        help="Cross-sectional cutoff on prior 20 sessions' median bar volume (0 disables)")
    parser.add_argument("--long-only", action="store_true")


def validate_execution_args(parser: argparse.ArgumentParser, a: argparse.Namespace) -> bool:
    if a.cost_bps is not None:
        a.cost = a.cost_bps / 10_000
    if not (0 <= a.cost < 1 and 0 <= a.min_price < np.inf and 0 <= a.min_liquidity_quantile <= 1):
        parser.error("require 0 <= cost < 1, finite nonnegative price and liquidity quantile in [0, 1]")
    enabled = bool(a.entry_lag_bars or a.min_price or a.min_liquidity_quantile or a.long_only or a.cost_bps is not None)
    if enabled and a.horizon_model:
        parser.error("execution options require the single 15:30 target")
    return enabled


def tradable_rows(tbl: pd.DataFrame, bars: pd.DataFrame, *, entry_lag_bars: int = 0,
                  min_price: float = 0, min_liquidity_quantile: float = 0) -> pd.DataFrame:
    """Filter after feature construction. Only the label may see the fill or exit."""
    if not (entry_lag_bars or min_price or min_liquidity_quantile):
        return tbl
    if min_liquidity_quantile:
        # Shift the entire roster before ranking. Today's symbol availability, volume
        # and eligibility must not change today's cutoff or the rolling features.
        daily = bars.groupby(["session", "symbol"])["Volume"].median().unstack()
        prior = daily.shift(1).rolling(20, min_periods=1).median()
        liquid = prior.ge(prior.quantile(min_liquidity_quantile, axis=1), axis=0) & prior.gt(0)

    keep = np.zeros(len(tbl), dtype=bool)
    labels = tbl["fr_close"].to_numpy(dtype=float, copy=True)
    rows = tbl.groupby("symbol", sort=False).indices
    for symbol, group in bars.groupby("symbol", sort=False):
        if symbol not in rows:
            continue
        ix = rows[symbol]
        ts = pd.DatetimeIndex(tbl["decision_ts"].iloc[ix])
        day = ts.normalize()
        x = group.set_index("Timestamp")
        eligible = np.ones(len(ix), dtype=bool)
        if min_liquidity_quantile:
            eligible &= liquid[symbol].reindex(day, fill_value=False).to_numpy()
        if min_price:
            # The 09:15 open-prior decision knows only the first opening print.
            price = x["Close"].reindex(ts).to_numpy(float, copy=True)
            opening = ts == day + pd.Timedelta(hours=9, minutes=15)
            price[opening] = x["Open"].reindex(ts[opening] + pd.Timedelta(minutes=5)).to_numpy()
            eligible &= np.isfinite(price) & (price >= min_price)
        if entry_lag_bars:
            # Use the full grid, not the strided decision table. No gap/Close fallback.
            fill_ts = ts + pd.Timedelta(minutes=5)
            exit_ts = day + pd.Timedelta(hours=15, minutes=30)
            entry = x["Open"].reindex(fill_ts).to_numpy(float)
            exit_price = x["Close"].reindex(exit_ts).to_numpy(float)
            eligible &= (fill_ts < exit_ts) & np.isfinite(entry) & (entry > 0)
            eligible &= np.isfinite(exit_price) & (exit_price > 0)
            labels[ix[eligible]] = exit_price[eligible] / entry[eligible] - 1
        keep[ix] = eligible
    out = tbl.loc[keep].copy()
    out["fr_close"] = labels[keep]
    return out


def _finite_report(value):
    """Undefined small-sample statistics are JSON null."""
    if isinstance(value, dict):
        return {key: _finite_report(v) for key, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite_report(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    return None if isinstance(value, float) and not np.isfinite(value) else value


def prepare_target(tbl: pd.DataFrame, features: list[str], *, max_abs_return: float = 0.20,
                   drop_flat: bool = False, label_col: str = "fr_close", scale_col: str = "exp_move_to_close",
                   extra_cols: tuple[str, ...] = ()) -> pd.DataFrame:
    """Single target from the wide table. Label is same-session by construction.

    label_col: the realised return column ("fr_close" for the to-close model, "fr_slot" for the multi-horizon model).
    drop_flat: remove rows whose label is exactly zero. On a Rs 300 stock the 0.05 tick makes "unchanged" a real
    outcome; counting it as DOWN pulls every P(up) under 50% and makes a symmetric BUY>=t / SELL<=1-t rule lean toward
    SELL. Dropping it makes P(up) mean "up, given that the price moved".
    z_target: return divided by ``scale_col`` (the one-sigma move over the same horizon), clipped to +-5; NaN when the table
    has no such column (v1)."""
    z = tbl.loc[tbl[label_col].notna()].copy()
    z["future_return"] = z[label_col].astype(float)
    z = z.loc[z["future_return"].abs() <= max_abs_return]     # NSE circuit limit; beyond is a bad tick
    if drop_flat:
        z = z.loc[z["future_return"] != 0.0]
    z["decision_ts"] = _ist(z["decision_ts"])
    z["session"] = z["decision_ts"].dt.floor("D")
    z["target"] = (z["future_return"] > 0).astype(int)
    z["sess_id"] = pd.factorize(z["session"], sort=True)[0]
    cols = ["symbol", "decision_ts", "session", "sess_id", "future_return", "target", *features]
    cols += [c for c in (*extra_cols, *EXEC_COLUMNS) if c in z.columns and c not in cols]
    if scale_col in z.columns:
        em = z[scale_col].astype(float)
        z["z_target"] = (z["future_return"] / em.where(em > 0)).clip(-5, 5)
        cols.append("z_target")
    return z[cols].sort_values(["session", "decision_ts"]).reset_index(drop=True)


def make_folds(n_sessions: int, n_splits: int, min_train: int, embargo: int = 1):
    """Expanding window over session indices. `embargo` whole sessions separate train from test."""
    n_splits = max(1, min(n_splits, (n_sessions - min_train) // 10))
    if n_sessions - min_train < 10:
        raise ValueError(f"Need at least {min_train + 10} sessions for CV, have {n_sessions}")
    size = (n_sessions - min_train) // n_splits
    folds = []
    for k in range(n_splits):
        te0 = min_train + k * size
        te1 = n_sessions if k == n_splits - 1 else te0 + size
        folds.append((np.arange(0, te0 - embargo), np.arange(te0, te1)))
    return folds


def _imp():
    return SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)


def _select_rows(X: pd.DataFrame | np.ndarray, mask: np.ndarray) -> pd.DataFrame | np.ndarray:
    return X.loc[mask] if hasattr(X, "loc") else X[mask]


HORIZON_HEADS = ((1, 3), (4, 12), (13, 75))


def fit_models(X: pd.DataFrame, y: np.ndarray, fr: np.ndarray, w: np.ndarray, seed: int,
               zt: np.ndarray | None = None, scale_col: str = "exp_move_to_close") -> dict:
    if scale_col != "exp_move_h" or "k_steps" not in X:
        return _fit_model_pair(X, y, fr, w, seed, zt, scale_col)

    steps = X["k_steps"].to_numpy()
    heads = {}
    for lo, hi in HORIZON_HEADS:
        mask = (steps >= lo) & (steps <= hi)
        if not mask.any():
            continue
        if np.unique(y[mask]).size < 2 or (zt is not None and not np.isfinite(zt[mask]).any()):
            raise ValueError(f"Cannot train horizon {lo * 5}–{hi * 5}m with degenerate targets")
        heads[lo] = _fit_model_pair(
            X.loc[mask], y[mask], fr[mask], w[mask], seed,
            zt[mask] if zt is not None else None, scale_col,
        )
    if not heads:
        raise ValueError("No valid horizon training rows")
    return {"horizon_heads": heads}


def _fit_model_pair(X: pd.DataFrame, y: np.ndarray, fr: np.ndarray, w: np.ndarray, seed: int,
               zt: np.ndarray | None = None, scale_col: str = "exp_move_to_close") -> dict:
    """Fit the classifier pair and the return pair. With ``zt`` (z-score target) the regressors learn the standardised
    move and serving multiplies by ``exp_move_to_close``; without it they learn the raw return as before."""
    zmode = zt is not None
    if zmode:
        ok = np.isfinite(zt)
        tgt = np.clip(zt, -4.0, 4.0)
    else:
        ok = np.ones(len(fr), bool)
        lo, hi = np.nanquantile(fr, [0.005, 0.995])
        tgt = np.clip(fr, lo, hi)
    all_ok = bool(ok.all())
    reg_loss = "squared_error" if zmode else "absolute_error"

    # HistGradientBoosting handles NaNs natively; skipping SimpleImputer(add_indicator=True)
    # avoids doubling the column count and creating multi-GB imputed copies at 2.5M rows.
    clf_hgb = HistGradientBoostingClassifier(
        max_iter=200, learning_rate=0.04, max_leaf_nodes=15, min_samples_leaf=400,
        l2_regularization=5.0, random_state=seed,
    )
    clf_hgb.fit(X, y, sample_weight=w)

    reg_hgb = HistGradientBoostingRegressor(
        loss=reg_loss, max_iter=200, learning_rate=0.04, max_leaf_nodes=15,
        min_samples_leaf=400, l2_regularization=5.0, random_state=seed,
    )
    X_ok = X if all_ok else _select_rows(X, ok)
    tgt_ok = tgt if all_ok else tgt[ok]
    reg_hgb.fit(X_ok, tgt_ok)
    if not all_ok:
        del X_ok

    # Fit linear heads on a single in-place scaled matrix and free it immediately.
    imp_clf = _imp()
    scale_clf = StandardScaler(copy=False)
    Xs = scale_clf.fit_transform(imp_clf.fit_transform(X))
    lr = LogisticRegression(max_iter=3000, class_weight="balanced", random_state=seed)
    lr.fit(Xs, y, sample_weight=w)
    clf_log = Pipeline([("imputer", imp_clf), ("scale", scale_clf), ("model", lr)])

    ridge = Ridge(alpha=5.0, copy_X=False)
    if all_ok:
        ridge.fit(Xs, tgt)
        reg_ridge = Pipeline([("imputer", imp_clf), ("scale", scale_clf), ("model", ridge)])
    else:
        del Xs
        gc.collect()
        imp_reg = _imp()
        scale_reg = StandardScaler(copy=False)
        X_ok = _select_rows(X, ok)
        Xs = scale_reg.fit_transform(imp_reg.fit_transform(X_ok))
        del X_ok
        ridge.fit(Xs, tgt_ok)
        reg_ridge = Pipeline([("imputer", imp_reg), ("scale", scale_reg), ("model", ridge)])
    del Xs
    gc.collect()

    up, dn = fr[fr > 0], fr[fr < 0]
    m = {
        "classifier_hgb": clf_hgb,
        "classifier_logistic": clf_log,
        "regressor_hgb": reg_hgb,
        "regressor_ridge": reg_ridge,
        "blend": {"classifier_hgb_weight": 0.5, "regressor_hgb_weight": 0.5, "return_alpha": 1.0,
                  "return_beta_direction": 0.0,
                  "direction_up_return": float(up.mean()) if len(up) else 0.001,
                  "direction_down_return": float(dn.mean()) if len(dn) else -0.001,
                  "target_mode": "zscore" if zmode else "sign", "scale_col": scale_col},
    }
    return m


SHRINK_KNOTS = (1, 3, 6, 12, 24, 48, 75)      # steps ahead at which the return head's reliability is measured


def fit_return_shrink(z_hat: np.ndarray, z_true: np.ndarray, k_steps: np.ndarray, min_rows: int = 2000) -> dict | None:
    """Per-horizon reliability of the z-score return head, from OUT-OF-FOLD predictions.

    For each knot the slope through the origin of realised z on predicted z, over rows within a factor of sqrt(2) of that horizon,
    clipped to [0, 1.5]. Where a horizon carries no usable signal the slope falls toward 0 and the forecast return shrinks to
    nothing instead of showing a confident-looking number that is pure noise. Interpolated in log(steps) at serving."""
    ok = np.isfinite(z_hat) & np.isfinite(z_true) & np.isfinite(k_steps)
    if ok.sum() < min_rows:
        return None
    zh, zt, k = z_hat[ok], np.clip(z_true[ok], -4, 4), k_steps[ok]
    glob = float(np.clip(np.sum(zh * zt) / max(np.sum(zh * zh), 1e-12), 0.0, 1.5))
    betas = []
    for c in SHRINK_KNOTS:
        m = (k >= c / np.sqrt(2)) & (k <= c * np.sqrt(2))
        betas.append(float(np.clip(np.sum(zh[m] * zt[m]) / max(np.sum(zh[m] ** 2), 1e-12), 0.0, 1.5)) if m.sum() >= min_rows else glob)
    return {"log_k": [float(np.log(c)) for c in SHRINK_KNOTS], "beta": betas}


def apply_shrink(spec: dict | None, z_hat: np.ndarray, k_steps: np.ndarray | None) -> np.ndarray:
    if not spec or k_steps is None:
        return z_hat
    return z_hat * np.interp(np.log(np.clip(np.asarray(k_steps, float), 1.0, None)), spec["log_k"], spec["beta"])


def predict_components(m: dict, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(classifier probability, expected return, z_hat). z_hat is NaN unless the model is a z-score model."""
    if "horizon_heads" in m:
        steps = X["k_steps"].to_numpy()
        p, er, z = (np.full(len(X), np.nan) for _ in range(3))
        for lo, hi in HORIZON_HEADS:
            mask = (steps >= lo) & (steps <= hi)
            if mask.any() and lo in m["horizon_heads"]:
                p[mask], er[mask], z[mask] = predict_components(m["horizon_heads"][lo], X.loc[mask])
        z = apply_shrink(m.get("return_shrink"), z, steps)
        scale = X["exp_move_h"].to_numpy(float)
        return p, np.where(np.isfinite(z), z * scale, er), z
    b = m["blend"]
    cw, rw = b["classifier_hgb_weight"], b["regressor_hgb_weight"]
    p = cw * m["classifier_hgb"].predict_proba(X)[:, 1] + (1 - cw) * m["classifier_logistic"].predict_proba(X)[:, 1]
    reg = rw * m["regressor_hgb"].predict(X) + (1 - rw) * m["regressor_ridge"].predict(X)
    if b.get("target_mode") == "zscore":
        scale = np.asarray(X[b.get("scale_col", "exp_move_to_close")], dtype=float)
        reg = apply_shrink(m.get("return_shrink"), reg, np.asarray(X["k_steps"], float) if "k_steps" in X.columns else None)
        return np.clip(p, 0, 1), reg * scale, reg
    return np.clip(p, 0, 1), reg, np.full(len(reg), np.nan)


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def fit_stacker(p_cls: np.ndarray, z_hat: np.ndarray, y: np.ndarray) -> dict | None:
    """Two-input logistic stack on OUT-OF-FOLD (logit classifier probability, z_hat).

    It makes the displayed P(up) and the expected return come from one view of the data, so the table no longer shows
    P(up)=47% beside a positive expected return. Returns None when there is too little data."""
    ok = np.isfinite(p_cls) & np.isfinite(z_hat)
    if ok.sum() < 2000 or len(np.unique(y[ok])) < 2:
        return None
    lr = LogisticRegression(C=1.0, max_iter=1000)
    lr.fit(np.column_stack([_logit(p_cls[ok]), np.clip(z_hat[ok], -4, 4)]), y[ok])
    return {"w_logit": float(lr.coef_[0][0]), "w_z": float(lr.coef_[0][1]), "intercept": float(lr.intercept_[0])}


def apply_stacker(st: dict | None, p_cls: np.ndarray, z_hat: np.ndarray) -> np.ndarray:
    if not st:
        return p_cls
    z = np.clip(np.where(np.isfinite(z_hat), z_hat, 0.0), -4, 4)
    return 1.0 / (1.0 + np.exp(-(st["intercept"] + st["w_logit"] * _logit(p_cls) + st["w_z"] * z)))


def predict_raw(m: dict, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Blended probability BEFORE calibration, and expected return. The serving adapter uses this."""
    p, er, zh = predict_components(m, X)
    return np.clip(apply_stacker(m.get("stacker"), p, zh), 0, 1), er


P_FLOOR, P_CEIL = 0.02, 0.98     # no to-close probability is ever certain; also stops isotonic tails reading 0 or 1


def fit_calibration(p: np.ndarray, y: np.ndarray, method: str = "isotonic") -> dict:
    """Calibration spec in the repo's ``{"method": "isotonic", "x": [...], "y": [...]}`` format (applied by np.interp).

    isotonic: the classic step function. With a weak signal it fits noise and returns a handful of repeated values
              (the exported table shows one P(up) repeated nine times) and can reach 0 or 1 in thin tails.
    platt:    two-parameter logistic on logit(p), written out as a dense monotone table so no serving code changes.
              If the fitted slope is not positive the model carries no usable ordering, so the spec is the constant base rate
              (signals then cannot fire and the table shows HOLD, which is the honest answer)."""
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    y = np.asarray(y, float)
    if method == "platt":
        lr = LogisticRegression(C=1e6, max_iter=1000).fit(_logit(p).reshape(-1, 1), y.astype(int))
        slope, icpt = float(lr.coef_[0][0]), float(lr.intercept_[0])
        xs = np.unique(np.concatenate([np.linspace(0.001, 0.999, 199), np.quantile(p, np.linspace(0.005, 0.995, 100))]))
        ys = (1.0 / (1.0 + np.exp(-(icpt + slope * _logit(xs)))) if slope > 0 else np.full(len(xs), float(y.mean())))
        ys = np.maximum.accumulate(np.clip(ys, P_FLOOR, P_CEIL))
        return {"method": "isotonic", "x": xs.tolist(), "y": ys.tolist(), "fit": "platt", "slope": slope, "intercept": icpt}
    iso = IsotonicRegression(out_of_bounds="clip", y_min=P_FLOOR, y_max=P_CEIL).fit(p, y)
    return {"method": "isotonic", "x": iso.X_thresholds_.tolist(), "y": iso.y_thresholds_.tolist(), "fit": "isotonic"}


def calibrate(p: np.ndarray, spec: dict | None) -> np.ndarray:
    """Same arithmetic as probability_calibration.apply_probability_calibration (isotonic = np.interp)."""
    if not spec or spec.get("method") != "isotonic":
        return p
    return np.interp(np.clip(p, 1e-6, 1 - 1e-6), spec["x"], spec["y"])


def predict(m: dict, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    p, er = predict_raw(m, X)
    return calibrate(p, m.get("calibration")), er


def train_weights(fr: np.ndarray, sess_id: np.ndarray, half_life: float | None, mtc: np.ndarray) -> np.ndarray:
    """Sign-classifier weights. A 1% move with 5 minutes left is far more informative than with 5 hours
    left, so magnitude is standardised by sqrt(minutes to close) before weighting."""
    z = np.abs(fr) / np.sqrt(np.clip(mtc, 5, None))
    w = np.clip(z / max(np.median(z), 1e-12), 0.2, 5.0)
    if half_life:
        age = sess_id.max() - sess_id
        w = w * 0.5 ** (age / half_life)
    return w


# ----------------------------------------------------------------------------
# Stage D/E: trading-aware evaluation
# ----------------------------------------------------------------------------
def signal_net(p, er, fr, t_buy: float, cost: float, use_edge: bool = True, long_only: bool = False) -> np.ndarray:
    """Net return per trade, NaN where no trade. The validated rule must equal the served rule.
    use_edge=True : probability passes the threshold AND |expected return| exceeds the round-trip cost
                    (needs a small capture patch, see INTEGRATION.md)
    use_edge=False: probability thresholds only, which is what the capture's `_signal` does today."""
    if use_edge:
        long_m = (p >= t_buy) & (er > cost)
        short_m = (p <= 1.0 - t_buy) & (er < -cost)
    else:
        long_m = p >= t_buy
        short_m = p <= 1.0 - t_buy
    net = np.full(len(p), np.nan)
    net[long_m] = fr[long_m] - cost
    if not long_only:
        net[short_m] = -fr[short_m] - cost
    return net


def entry_adjusted_returns(er, fr, ratio) -> tuple[np.ndarray, np.ndarray]:
    """Convert decision-close forecasts/outcomes to next-bar-Open entry using ratio = decision Close / next Open."""
    er = np.asarray(er, float)
    fr = np.asarray(fr, float)
    ratio = np.asarray(ratio, float)
    ok = np.isfinite(ratio) & (ratio > 0)
    e = np.full(len(er), np.nan)
    f = np.full(len(fr), np.nan)
    e[ok] = (1.0 + er[ok]) * ratio[ok] - 1.0
    f[ok] = (1.0 + fr[ok]) * ratio[ok] - 1.0
    return e, f


def signal_net_next_open(p, er, fr, ratio, t_buy: float, cost: float, use_edge: bool = True,
                         long_only: bool = False) -> np.ndarray:
    """signal_net with entry at the next bar's Open instead of the decision bar's Close."""
    e, f = entry_adjusted_returns(er, fr, ratio)
    return signal_net(p, e, f, t_buy, cost, use_edge, long_only)


def _net_next_open_thresholds(p, e, f, thresholds, steps, cost: float, use_edge: bool,
                              long_only: bool = False) -> np.ndarray:
    """Apply either a single symmetric threshold or the per-horizon threshold map to next-open returns."""
    if "t_buy" in thresholds:
        return signal_net(p, e, f, thresholds["t_buy"], cost, use_edge, long_only)
    net = np.full(len(p), np.nan)
    if steps is None:
        return net
    for lo, hi in HORIZON_HEADS:
        if lo in thresholds:
            m = (steps >= lo) & (steps <= hi)
            net[m] = signal_net(p[m], e[m], f[m], thresholds[lo]["t_buy"], cost, use_edge, long_only)
    return net


def top_turnover_mask(sessions, symbols, prev_turnover, top_n: int) -> np.ndarray:
    """Per-session mask of the ``top_n`` symbols by previous-session rupee turnover (causal liquidity ranking)."""
    n = len(sessions)
    if top_n is None or int(top_n) <= 0:
        return np.ones(n, bool)
    df = pd.DataFrame({"s": np.asarray(sessions), "sym": np.asarray(symbols), "tv": np.asarray(prev_turnover, float)})
    uniq = df.drop_duplicates(["s", "sym"]).reset_index(drop=True)
    ranks = uniq.groupby("s")["tv"].rank(method="first", ascending=False)
    idx = pd.MultiIndex.from_arrays([uniq["s"].to_numpy(), uniq["sym"].to_numpy()])
    r = pd.Series(ranks.to_numpy(), index=idx).reindex(
        pd.MultiIndex.from_arrays([df["s"].to_numpy(), df["sym"].to_numpy()])
    ).to_numpy()
    return np.isfinite(r) & (r <= float(top_n))


def gross_pnl_concentration(gross_bps, symbols, symbol_sessions, sessions, top_n: int = 20,
                            young_sessions: int = 200) -> dict:
    """Where the gross P&L comes from: top symbols and symbols with a short history (< young_sessions)."""
    g = np.asarray(gross_bps, float)
    ok = np.isfinite(g)
    if not ok.any():
        return {"n_trades": 0, "n_sessions": 0, "top_symbols_gross_share": None, "young_symbols_share": None}
    gv = g[ok]
    sym = np.asarray(symbols)[ok]
    ages = np.asarray(symbol_sessions, float)[ok]
    ss = np.asarray(sessions)[ok]
    total = float(gv.sum())
    by_sym = pd.Series(gv, dtype=float).groupby(sym).sum().sort_values(ascending=False)
    top = by_sym.head(int(top_n))

    def share(x: float) -> float | None:
        return float(x / total) if total > 0 else None

    young = np.isfinite(ages) & (ages < young_sessions)
    profit = float(gv[gv > 0].sum())
    in_top = np.isin(sym, top.index.to_numpy())
    top_profit = float(gv[in_top & (gv > 0)].sum())
    young_profit = float(gv[young & (gv > 0)].sum())
    return {
        "n_trades": int(ok.sum()),
        "n_sessions": int(pd.Series(ss).nunique()),
        "gross_pnl_bps_total": total,
        "gross_pnl_bps_per_trade": float(gv.mean()),
        "gross_profit_bps_total": profit,
        "top_symbols_n": int(len(top)),
        "top_symbols_gross_share": share(float(top.sum())),
        "top_symbols_profit_share": float(top_profit / profit) if profit > 0 else None,
        "top_symbols": [{"symbol": str(s), "gross_pnl_bps": float(v), "share": share(float(v))} for s, v in top.items()],
        "young_symbols_share": share(float(gv[young].sum())) if young.any() else 0.0,
        "young_symbols_profit_share": float(young_profit / profit) if profit > 0 else None,
        "young_symbols_trade_share": float(young.mean()),
        "young_threshold_sessions": int(young_sessions),
        "symbol_sessions_min": float(np.nanmin(ages)) if np.isfinite(ages).any() else None,
    }


def tradability_check(z: pd.DataFrame, p, er, fr, threshold: dict | None, *, steps=None,
                      cost: float = 0.0035, min_price: float = 100.0, top_n: int = 200,
                      young_sessions: int = 200, use_edge: bool = True, long_only: bool = False,
                      already_next_open: bool = False) -> dict:
    """Holdout-only realism check on the already-trained model.

    Applies the three review conditions without retraining: next-bar Open entry, Rs price floor and top-N
    prior-session turnover universe, drop zero-volume/flat decision bars and unchanged outcomes, then reports
    the clustered net expectancy and the concentration of gross P&L in top symbols / young symbols."""
    out: dict = {"assumptions": {"entry": "next_bar_open", "already_next_open": bool(already_next_open),
                                 "cost": float(cost), "min_price": float(min_price),
                                 "top_turnover_names": int(top_n), "young_symbol_sessions": int(young_sessions),
                                 "drop_zero_volume": True, "drop_flat_bar": True, "drop_unchanged_outcome": True}}
    n = len(z)
    if not threshold:
        out["verdict"] = "NO_THRESHOLD"
        return out

    def col(name: str, default: float) -> np.ndarray:
        return z[name].to_numpy(float) if name in z.columns else np.full(n, default, float)

    fr = np.asarray(fr, float)
    ratio = col("exec_entry_ratio", np.nan)
    price = col("exec_price", np.nan)
    prev_tv = col("exec_prev_session_turnover", np.nan)
    ages = col("exec_symbol_sessions", np.nan)
    zero_vol = col("exec_zero_volume", 0.0) > 0.5
    flat = col("exec_flat_bar", 0.0) > 0.5
    sessions = z["session"].to_numpy()
    symbols = z["symbol"].to_numpy()
    available = np.isfinite(ratio) & (ratio > 0) & np.isfinite(fr)
    top_mask = top_turnover_mask(sessions, symbols, prev_tv, top_n)
    keep = np.ones(n, bool)
    dropped: dict[str, int] = {}
    reasons = (
        ("missing_execution", ~available),
        ("price_below_min", ~(np.isfinite(price) & (price >= min_price))),
        ("zero_volume", zero_vol),
        ("flat_bar", flat),
        ("unchanged_outcome", np.isfinite(fr) & (fr == 0)),
        ("not_top_turnover", ~top_mask),
    )
    for name, fail in reasons:
        fail = np.asarray(fail, bool) & keep
        dropped[name] = int(fail.sum())
        keep &= ~fail
    out.update({"rows": int(n), "kept": int(keep.sum()), "dropped": dropped})
    if not keep.any():
        out["verdict"] = "NO_TRADES"
        return out
    if already_next_open:
        e_r, f_r = np.asarray(er, float)[keep], fr[keep]
    else:
        e_r, f_r = entry_adjusted_returns(np.asarray(er, float)[keep], fr[keep], ratio[keep])
    step_r = np.asarray(steps, float)[keep] if steps is not None else None
    net = _net_next_open_thresholds(np.asarray(p, float)[keep], e_r, f_r, threshold, step_r,
                                    cost, use_edge, long_only)
    taken = np.isfinite(net)
    st = _cluster_stat(net, sessions[keep])
    out["holdout_trading"] = {**st, "mean_net_bps": st["mean"] * 1e4, "lower_net_bps": st["lower"] * 1e4,
                              "se_bps": st["se"] * 1e4, "coverage": float(taken.mean()) if len(net) else None,
                              "gross_hit_rate": float(((net[taken] + cost) > 0).mean()) if taken.any() else None}
    gc = gross_pnl_concentration(
        (net[taken] + cost) * 1e4, symbols[keep][taken], ages[keep][taken], sessions[keep][taken],
        top_n=20, young_sessions=young_sessions,
    )
    out["gross_concentration"] = gc
    top_syms = {str(r["symbol"]) for r in (gc.get("top_symbols") or [])}
    ex_mask = taken & ~np.isin(symbols[keep], list(top_syms))
    if ex_mask.any():
        ex_net = np.where(ex_mask, net, np.nan)
        ex_st = _cluster_stat(ex_net, sessions[keep])
        out["ex_top20_holdout_trading"] = {
            **ex_st,
            "mean_net_bps": ex_st["mean"] * 1e4,
            "lower_net_bps": ex_st["lower"] * 1e4,
            "se_bps": ex_st["se"] * 1e4,
            "excluded_symbols": len(top_syms),
            "gross_hit_rate": float(((net[ex_mask] + cost) > 0).mean()),
        }
    else:
        out["ex_top20_holdout_trading"] = {
            "n": 0,
            "sessions": 0,
            "excluded_symbols": len(top_syms),
            "reason": "no_trades_outside_top_20",
        }
    out["verdict"] = "PASS" if (np.isfinite(st["lower"]) and st["lower"] > 0 and st["sessions"] >= 5 and st["n"] >= 100) else "FAIL"
    return out


def capital_plan_simulation(
    z: pd.DataFrame,
    p,
    er,
    fr,
    threshold: dict | None,
    *,
    plan: dict | None = None,
    steps=None,
    cost: float = 0.0035,
    min_price: float = 100.0,
    top_n: int = 200,
    use_edge: bool = True,
    long_only: bool = False,
    already_next_open: bool = False,
) -> dict:
    """Constrained sequential account simulation matching ``capital_plan.json``.

    Unlike the unconstrained average-per-trade stat, this picks at most ``max_positions``
    trades per session (earliest qualifying signal per symbol, ranked by predicted net edge),
    applies integer share sizing, price cap, and reinvested realised P&L."""
    if not threshold:
        return {"status": "NO_THRESHOLD"}
    if plan is None:
        try:
            from prediction_universe import load_capital_plan

            plan = load_capital_plan()
        except Exception as exc:  # noqa: BLE001
            return {"status": "UNAVAILABLE", "error": f"{type(exc).__name__}: {exc}"}
    from prediction_universe import position_budget

    n = len(z)

    def col(name: str, default: float) -> np.ndarray:
        return z[name].to_numpy(float) if name in z.columns else np.full(n, default, float)

    fr_arr = np.asarray(fr, float)
    ratio = col("exec_entry_ratio", np.nan)
    price = col("exec_price", np.nan)
    prev_tv = col("exec_prev_session_turnover", np.nan)
    zero_vol = col("exec_zero_volume", 0.0) > 0.5
    flat = col("exec_flat_bar", 0.0) > 0.5
    sessions = z["session"].to_numpy()
    symbols = z["symbol"].to_numpy()
    d_ts = z["decision_ts"].to_numpy() if "decision_ts" in z.columns else np.arange(n)

    available = np.isfinite(ratio) & (ratio > 0) & np.isfinite(fr_arr) & np.isfinite(price) & (price > 0)
    top_mask = top_turnover_mask(sessions, symbols, prev_tv, top_n)
    keep = available & (price >= min_price) & ~zero_vol & ~flat & (fr_arr != 0) & top_mask
    if not keep.any():
        return {"status": "NO_ELIGIBLE_ROWS"}

    if already_next_open:
        e_r, f_r = np.asarray(er, float)[keep], fr_arr[keep]
    else:
        e_r, f_r = entry_adjusted_returns(np.asarray(er, float)[keep], fr_arr[keep], ratio[keep])
    # exec_entry_ratio = Close_decision / Open_next, so fill_price is the actual next-bar Open in both modes.
    fill_price = price[keep] / ratio[keep]
    step_r = np.asarray(steps, float)[keep] if steps is not None else None
    net = _net_next_open_thresholds(np.asarray(p, float)[keep], e_r, f_r, threshold, step_r,
                                    cost, use_edge, long_only)
    taken = np.isfinite(net)
    if not taken.any():
        return {"status": "NO_TRADES", "cost_bps": float(cost) * 1e4}

    cand = pd.DataFrame({
        "session": sessions[keep][taken],
        "symbol": symbols[keep][taken],
        "decision_ts": d_ts[keep][taken],
        "entry_price": fill_price[taken],
        "pred_edge": np.abs(e_r[taken]) - cost,
        "net_ret": net[taken],
    })
    cand = cand.sort_values(["session", "symbol", "decision_ts"]).drop_duplicates(
        ["session", "symbol"], keep="first"
    )
    starting_capital = float(plan.get("monthly_capital", 7000.0))
    equity = starting_capital
    peak = starting_capital
    max_dd = 0.0
    realised = 0.0
    wins = 0
    trades = 0
    skipped_price_cap = 0
    skipped_unaffordable = 0
    traded_sessions = 0
    for _, grp in cand.groupby("session", sort=True):
        budget = position_budget(plan, realised)
        max_pos = int(budget["positions"])
        price_cap = float(budget["price_cap"])
        per_trade = float(budget["per_trade"])
        day_pnl = 0.0
        day_trades = 0
        for row in grp.sort_values("pred_edge", ascending=False).itertuples(index=False):
            if day_trades >= max_pos:
                break
            ep = float(row.entry_price)
            if not np.isfinite(ep) or ep <= 0 or ep > price_cap:
                skipped_price_cap += 1
                continue
            qty = int(per_trade // ep)
            if qty < 1:
                skipped_unaffordable += 1
                continue
            notional = ep * qty
            pnl = notional * float(row.net_ret)
            day_pnl += pnl
            day_trades += 1
            trades += 1
            if pnl > 0:
                wins += 1
        if day_trades > 0:
            traded_sessions += 1
            realised += day_pnl
            equity = starting_capital + realised
            peak = max(peak, equity)
            if peak > 0:
                max_dd = max(max_dd, (peak - equity) / peak)
    return {
        "status": "OK",
        "starting_capital": round(starting_capital, 2),
        "ending_capital": round(equity, 2),
        "realised_pnl": round(realised, 2),
        "return_pct": round((realised / starting_capital) * 100.0, 2) if starting_capital > 0 else None,
        "max_drawdown_pct": round(max_dd * 100.0, 2),
        "trades": trades,
        "sessions_traded": traded_sessions,
        "win_rate": round(wins / trades, 4) if trades else None,
        "skipped_price_cap": skipped_price_cap,
        "skipped_unaffordable": skipped_unaffordable,
        "cost_bps": round(float(cost) * 1e4, 2),
        "long_only": bool(long_only),
    }


def _cluster_stat(values: np.ndarray, sessions: np.ndarray) -> dict:
    """Mean per-trade value with a session-clustered standard error (sessions are the independent units)."""
    ok = ~np.isnan(values)
    if ok.sum() == 0:
        return {"n": 0, "mean": np.nan, "lower": np.nan, "t": np.nan, "se": np.nan, "sessions": 0}
    s = pd.Series(values[ok]).groupby(sessions[ok]).mean()
    if len(s) < 5:
        return {"n": int(ok.sum()), "mean": float(values[ok].mean()), "lower": np.nan, "t": np.nan, "se": np.nan, "sessions": int(len(s))}
    se = s.std(ddof=1) / np.sqrt(len(s))
    mean = float(s.mean())
    crit = tcrit(len(s))
    return {"n": int(ok.sum()), "mean": mean, "se": float(se), "lower": float(mean - crit * se),
            "t": float(mean / se) if se > 0 else np.nan, "sessions": int(len(s))}


def session_auc(p, y, sessions, min_rows: int = 200) -> dict:
    vals = []
    for sid in np.unique(sessions):
        m = sessions == sid
        if m.sum() > min_rows and 0 < y[m].mean() < 1:
            vals.append(roc_auc_score(y[m], p[m]))
    if len(vals) < 5:
        return {"mean": np.nan, "lower": np.nan, "sessions": len(vals)}
    v = np.array(vals)
    se = v.std(ddof=1) / np.sqrt(len(v))
    return {"mean": float(v.mean()), "lower": float(v.mean() - tcrit(len(v)) * se), "sessions": len(v)}


def bucket_auc(p, y, sessions, mtc) -> dict:
    """Session-mean AUC by time left to close. Pooled AUC can hide a model that only works late in the day."""
    out = {}
    for name, lo, hi in (("over_240m", 240, 1e9), ("120_to_240m", 120, 240), ("under_120m", 0, 120)):
        m = (mtc > lo) & (mtc <= hi) if lo else (mtc <= hi)
        out[name] = session_auc(p[m], y[m], sessions[m], min_rows=100) if m.sum() else None
    return out


def choose_threshold(p, er, fr, sessions, cost: float, min_trades: int, min_sessions: int = 20, use_edge: bool = True, long_only: bool = False) -> dict | None:
    """One parameter (symmetric BUY/SELL) to limit overfitting. Picks the best session-clustered t-stat."""
    best = None
    for t in np.arange(0.52, 0.701, 0.01):
        st = _cluster_stat(signal_net(p, er, fr, t, cost, use_edge, long_only), sessions)
        if st["n"] >= min_trades and st["sessions"] >= min_sessions and np.isfinite(st["t"]) and st["mean"] > 0:
            if best is None or st["t"] > best["t"]:
                best = {"t_buy": round(float(t), 3), **st}
    return best


def horizon_bucket_auc(p, y, sessions, horizon_min) -> dict:
    """Session-mean AUC by how far ahead the target slot is."""
    out = {}
    for name, lo, hi in (("5_to_15m", 0, 15), ("20_to_60m", 15, 60), ("65_to_180m", 60, 180), ("over_180m", 180, 1e9)):
        m = (horizon_min > lo) & (horizon_min <= hi)
        out[name] = session_auc(p[m], y[m], sessions[m], min_rows=100) if m.sum() else None
    return out


def horizon_calibration(p, y, horizon_min) -> dict:
    """Mean predicted P(up) against realised up-rate by horizon bucket (a calibrated model has the two close)."""
    out = {}
    for name, lo, hi in (("5_to_15m", 0, 15), ("20_to_60m", 15, 60), ("65_to_180m", 60, 180), ("over_180m", 180, 1e9)):
        m = (horizon_min > lo) & (horizon_min <= hi)
        out[name] = {"mean_p": float(np.mean(p[m])), "up_rate": float(np.mean(y[m])), "rows": int(m.sum())} if m.sum() else None
    return out


def forecast_display_gate(auc: dict, p: np.ndarray, z_true: np.ndarray, z_hat: np.ndarray) -> tuple[dict, float]:
    """Does showing this model's per-slot forecasts do harm? Independent of the net-of-cost trading gate.

    The trading gate asks "can BUY/SELL beat costs" and a per-slot price forecast can fail it every night while still being a fair
    forecast. This gate asks only: finite outputs, not worse than forecasting "no change" (R2 of the standardised move >= -0.01),
    and holdout AUC not significantly below chance. BUY/SELL stay governed by the trading verdict."""
    z_true, z_hat = np.asarray(z_true, float), np.asarray(z_hat, float)
    ok = np.isfinite(z_true) & np.isfinite(z_hat)
    zt = np.clip(z_true[ok], -4, 4)
    r2 = float(1.0 - np.sum((zt - z_hat[ok]) ** 2) / np.sum(zt ** 2)) if ok.sum() >= 100 and np.sum(zt ** 2) > 0 else float("nan")
    mean, lower = auc.get("mean"), auc.get("lower")
    upper = 2.0 * float(mean) - float(lower) if mean is not None and lower is not None else float("nan")
    checks = {"finite_outputs": bool(np.isfinite(p).all() and len(z_true) and ok.mean() > 0.99),
              "not_worse_than_no_change": bool(np.isfinite(r2) and r2 >= -0.01),
              "auc_not_below_chance": bool(np.isfinite(upper) and upper >= 0.5)}
    return checks, r2


def session_ic(er: np.ndarray, fr: np.ndarray, sessions: np.ndarray, min_rows: int = 100) -> dict:
    """Mean per-session Spearman correlation between predicted and realised return (does the SIZE of the call carry information)."""
    from scipy.stats import spearmanr
    vals = []
    for sid in np.unique(sessions):
        m = (sessions == sid) & np.isfinite(er) & np.isfinite(fr)
        if m.sum() > min_rows and np.std(er[m]) > 0:
            vals.append(spearmanr(er[m], fr[m])[0])
    vals = np.array([v for v in vals if np.isfinite(v)])
    if len(vals) < 5:
        return {"mean": np.nan, "lower": np.nan, "sessions": int(len(vals))}
    se = vals.std(ddof=1) / np.sqrt(len(vals))
    return {"mean": float(vals.mean()), "lower": float(vals.mean() - tcrit(len(vals)) * se), "sessions": int(len(vals))}


def run_target(z: pd.DataFrame, features: list[str], a: argparse.Namespace, *, evaluate_only: bool = False) -> tuple[dict, dict]:
    """Walk-forward, threshold choice, holdout gate and deployment refit for the single to-close target.

    a.target_mode == "zscore" (needs ``exp_move_to_close`` in ``features`` and ``z_target`` in ``z``) trains the return
    heads on the standardised move and stacks (classifier, z_hat) into one probability. evaluate_only skips the final refit."""
    h = "close"
    n_sess = int(z["sess_id"].max()) + 1
    if n_sess <= a.holdout_sessions + a.min_train_sessions + 10:
        raise ValueError(f"to-close: {n_sess} sessions is too few for holdout={a.holdout_sessions}, min_train={a.min_train_sessions}")
    scale_col = getattr(a, "scale_col", "exp_move_to_close")
    weight_col = getattr(a, "weight_col", "minutes_to_close")
    zmode = bool(getattr(a, "target_mode", "sign") == "zscore" and scale_col in features and "z_target" in z.columns)
    cv_n = n_sess - a.holdout_sessions - 1                     # one embargo session before holdout
    sid = z["sess_id"].to_numpy()
    target_arr = z["target"].to_numpy(int)
    fr_arr = z["future_return"].to_numpy(float)
    zt_arr = z["z_target"].to_numpy(float) if zmode else None
    wt_arr = z[weight_col].to_numpy(float)
    mtc_arr = z["minutes_to_close"].to_numpy(float)
    ks_arr = z["k_steps"].to_numpy(float) if "k_steps" in z.columns else None
    scale_arr = z[scale_col].to_numpy(float) if zmode else None
    hm_arr = z["horizon_min"].to_numpy(float) if "horizon_min" in z.columns else None

    cv_mask = sid < cv_n
    ho_idx = np.flatnonzero(sid >= n_sess - a.holdout_sessions)
    cv_rows = int(cv_mask.sum())
    cv_target_mean = float(target_arr[cv_mask].mean())

    def xy_idx(idx: np.ndarray) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray | None]:
        X = z[features].iloc[idx]
        if any(dt != np.float32 for dt in X.dtypes):
            X = X.astype("float32")
        return X, target_arr[idx], fr_arr[idx], (zt_arr[idx] if zt_arr is not None else None)

    def sample_idx(idx: np.ndarray) -> np.ndarray:
        if len(idx) <= a.max_train_rows:
            return idx
        sel = np.random.RandomState(7).choice(len(idx), size=a.max_train_rows, replace=False)
        return idx[sel]

    oof = []
    for k, (tr_s, te_s) in enumerate(make_folds(cv_n, a.n_splits, a.min_train_sessions)):
        tr_idx = sample_idx(np.flatnonzero(np.isin(sid, tr_s)))
        te_idx = np.flatnonzero(np.isin(sid, te_s))
        Xt, yt, ft, zt_ = xy_idx(tr_idx)
        m = fit_models(Xt, yt, ft, train_weights(ft, sid[tr_idx], a.half_life, wt_arr[tr_idx]),
                       seed=20261100 + k, zt=zt_, scale_col=scale_col)
        del tr_idx, Xt, yt, ft, zt_
        Xe, ye, fe, _ = xy_idx(te_idx)
        pc, er, zh = predict_components(m, Xe)
        oof.append(pd.DataFrame({"p_cls": pc, "zh": zh, "er": er, "fr": fe, "y": ye, "sid": sid[te_idx], "fold": k,
                                 "z": zt_arr[te_idx] if zmode else np.nan,
                                 "ks": ks_arr[te_idx] if ks_arr is not None else np.nan,
                                 "scale": scale_arr[te_idx] if zmode else np.nan}))
        del te_idx, m, Xe, ye, fe, pc, er, zh
        gc.collect()
    oof = pd.concat(oof, ignore_index=True)
    shrink = None
    if zmode and "k_steps" in features:
        shrink = fit_return_shrink(oof["zh"].to_numpy(), oof["z"].to_numpy(), oof["ks"].to_numpy())
        oof["zh"] = apply_shrink(shrink, oof["zh"].to_numpy(), oof["ks"].to_numpy())
        oof["er"] = oof["zh"] * oof["scale"]
    stacker = fit_stacker(oof["p_cls"].to_numpy(), oof["zh"].to_numpy(), oof["y"].to_numpy()) if zmode else None
    oof["p"] = np.clip(apply_stacker(stacker, oof["p_cls"].to_numpy(), oof["zh"].to_numpy()), 0, 1)
    # Probability calibration on out-of-fold predictions only. The weighted, class-balanced models are
    # overconfident; thresholds and the served `probability_up` must both be on the calibrated scale.
    cal = fit_calibration(oof["p"].to_numpy(), oof["y"].to_numpy(), "platt" if zmode else "isotonic")   # repo spec format
    if hm_arr is not None:
        # Keep outcome probabilities calibrated. The advisory signal is
        # centered on the calibrated response to neutral classifier and return inputs.
        neutral = apply_stacker(stacker, np.array([0.5]), np.array([0.0]))
        cal["advisory_neutral_p"] = float(calibrate(neutral, cal)[0])
    oof["p"] = calibrate(oof["p"].to_numpy(), cal)

    long_only = getattr(a, "long_only", False)
    ue = getattr(a, "use_edge", True)
    cost = a.cost
    if hm_arr is not None:
        from paper_trading import estimate_round_trip_friction_bps

        cost = max(cost, estimate_round_trip_friction_bps("INTRADAY", 20_000.0)["break_even_return"])
        ue = True
    groups = HORIZON_HEADS if hm_arr is not None else ((1, 75),)
    cv_steps = oof["ks"].to_numpy() if hm_arr is not None else np.ones(len(oof))
    thr = {}
    for lo, hi in groups:
        f = oof.loc[(cv_steps >= lo) & (cv_steps <= hi)]
        result = choose_threshold(
            f["p"].to_numpy(), f["er"].to_numpy(), f["fr"].to_numpy(),
            f["sid"].to_numpy(), cost, a.min_trades_cv, a.min_trade_sessions_cv, ue, long_only,
        )
        if result is not None:
            thr[lo] = result

    def apply_thresholds(p, er, fr, steps):
        net = np.full(len(p), np.nan)
        for lo, hi in groups:
            if lo in thr:
                mask = (steps >= lo) & (steps <= hi)
                net[mask] = signal_net(p[mask], er[mask], fr[mask], thr[lo]["t_buy"], cost, ue, long_only)
        return net

    # Frozen chain on the untouched holdout: models fit on CV sessions only.
    cv_tr_idx = sample_idx(np.flatnonzero(cv_mask))
    Xt, yt, ft, zt_ = xy_idx(cv_tr_idx)
    m_eval = fit_models(Xt, yt, ft, train_weights(ft, sid[cv_tr_idx], a.half_life, wt_arr[cv_tr_idx]),
                        seed=20261199, zt=zt_, scale_col=scale_col)
    del cv_tr_idx, cv_mask, Xt, yt, ft, zt_
    m_eval["stacker"] = stacker
    m_eval["return_shrink"] = shrink
    m_eval["calibration"] = cal
    Xh, yh, fh, _ = xy_idx(ho_idx)
    ph, erh = predict(m_eval, Xh)
    sh = sid[ho_idx]
    del Xh
    gc.collect()

    res = {"horizon": h, "cv_sessions": int(cv_n), "holdout_sessions": int(a.holdout_sessions),
           "cv_rows": cv_rows, "holdout_rows": int(len(ho_idx)),
           "target_mode": "zscore" if zmode else "sign", "feature_count": len(features),
           "oof_auc_overall": float(roc_auc_score(oof["y"], oof["p"])),
           "holdout_auc": session_auc(ph, yh, sh),
           "holdout_brier": float(brier_score_loss(yh, ph)),
           "holdout_brier_baseline": float(brier_score_loss(yh, np.full(len(yh), cv_target_mean))),   # training base rate, not the oracle holdout rate
           "holdout_auc_by_time_left": bucket_auc(ph, yh, sh, mtc_arr[ho_idx]),
           **({"holdout_auc_by_horizon": horizon_bucket_auc(ph, yh, sh, hm_arr[ho_idx]),
               "holdout_calibration_by_horizon": horizon_calibration(ph, yh, hm_arr[ho_idx])}
              if hm_arr is not None else {}),
           "holdout_return_ic": session_ic(erh, fh, sh),
           "holdout_sign_agreement": float(np.mean(np.sign(ph - 0.5) == np.sign(erh))),
           "holdout_p_range": [float(np.min(ph)), float(np.max(ph))],
           "cost_assumed": cost, "cv_threshold": thr if hm_arr is not None else thr.get(1)}
    gate = {"auc_lower_gt_0.5": bool(np.isfinite(res["holdout_auc"]["lower"]) and res["holdout_auc"]["lower"] > 0.5)}
    net = np.full(len(ph), np.nan)
    if not thr:
        res["holdout_trading"] = None
        res["holdout_gross_concentration"] = None
        res["tradability_check"] = None
        res["capital_plan_simulation"] = None
        gate.update({"net_expectancy_lower_gt_0": False, "min_trades": False, "trade_sessions": False, "cv_fold_stability": False})
    else:
        holdout_steps = ks_arr[ho_idx] if hm_arr is not None else np.ones(len(ph))
        net = apply_thresholds(ph, erh, fh, holdout_steps)
        st = _cluster_stat(net, sh)
        taken = ~np.isnan(net)
        res["holdout_trading"] = {**st, "mean_net_bps": st["mean"] * 1e4, "lower_net_bps": st["lower"] * 1e4, "se_bps": st["se"] * 1e4,
                                  "coverage": float(taken.mean()),
                                  "gross_hit_rate": float(((net[taken] + cost) > 0).mean()) if taken.any() else None}
        need = [c for c in ("symbol", "session", "decision_ts", *EXEC_COLUMNS) if c in z.columns]
        zh = z[need].iloc[ho_idx].reset_index(drop=True)
        if {"symbol", "session"}.issubset(zh.columns):
            res["holdout_gross_concentration"] = gross_pnl_concentration(
                (net[taken] + cost) * 1e4, zh["symbol"].to_numpy()[taken],
                zh["exec_symbol_sessions"].to_numpy(float)[taken] if "exec_symbol_sessions" in zh.columns else np.full(int(taken.sum()), np.nan),
                sh[taken],
            )
            res["tradability_check"] = tradability_check(
                zh, ph, erh, fh, thr, steps=holdout_steps,
                cost=float(getattr(a, "tradability_cost", 0.0035)),
                min_price=float(getattr(a, "tradability_min_price", 100.0)),
                top_n=int(getattr(a, "top_turnover_names", 200)),
                young_sessions=int(getattr(a, "young_symbol_sessions", 200)),
                use_edge=ue, long_only=long_only,
                already_next_open=bool(getattr(a, "entry_lag_bars", 0)),
            )
            res["capital_plan_simulation"] = capital_plan_simulation(
                zh, ph, erh, fh, thr, steps=holdout_steps,
                cost=float(getattr(a, "tradability_cost", 0.0035)),
                min_price=float(getattr(a, "tradability_min_price", 100.0)),
                top_n=int(getattr(a, "top_turnover_names", 200)),
                use_edge=ue, long_only=long_only,
                already_next_open=bool(getattr(a, "entry_lag_bars", 0)),
            )
        else:
            res["holdout_gross_concentration"] = None
            res["tradability_check"] = {"verdict": "MISSING_METADATA"}
            res["capital_plan_simulation"] = {"status": "MISSING_METADATA"}
        del zh
        pos = []
        for k in sorted(oof["fold"].unique()):
            f = oof["fold"].to_numpy() == k
            fold_net = apply_thresholds(oof["p"].to_numpy()[f], oof["er"].to_numpy()[f],
                                        oof["fr"].to_numpy()[f], cv_steps[f])
            s_ = _cluster_stat(fold_net, oof["sid"].to_numpy()[f])
            pos.append(bool(np.isfinite(s_["mean"]) and s_["mean"] > 0))
        res["cv_folds_positive"] = f"{sum(pos)}/{len(pos)}"
        gate["net_expectancy_lower_gt_0"] = bool(np.isfinite(st["lower"]) and st["lower"] > 0)
        gate["min_trades"] = st["n"] >= a.min_trades_holdout
        gate["trade_sessions"] = st["sessions"] >= a.min_trade_sessions_holdout    # rows overlap; sessions are the real sample
        gate["cv_fold_stability"] = (sum(pos) / len(pos)) >= 0.6
    # Keep the default symmetric search. Use the serving adapter's unreachable
    # SELL threshold for BUY-only candidates (None would disable both sides).
    # The legacy session-close policy has no way to express per-horizon
    # thresholds. Leave its scalar thresholds inactive for these bundles.
    buy = thr[1]["t_buy"] if thr and hm_arr is None else None
    sell = round(1 - buy, 3) if buy is not None and not long_only else None
    thresholds = {"buy_p": buy, "sell_p": -0.01 if buy is not None and long_only else sell,
                  "min_edge": cost if ue else None}
    if hm_arr is not None:
        thresholds["by_horizon"] = {}
        res["holdout_trading_by_horizon"] = {}
        for lo, hi in HORIZON_HEADS:
            if lo not in thr:
                continue
            mask = (ks_arr[ho_idx] >= lo) & (ks_arr[ho_idx] <= hi)
            stats = _cluster_stat(net[mask], sh[mask])
            passed = bool(stats["lower"] > 0 and stats["n"] >= a.min_trades_holdout
                          and stats["sessions"] >= a.min_trade_sessions_holdout)
            res["holdout_trading_by_horizon"][lo] = {**stats, "passed": passed}
            t = thr[lo]["t_buy"]
            if passed:
                thresholds["by_horizon"][lo] = {
                    "buy_p": t, "sell_p": -0.01 if long_only else 1 - t, "min_edge": cost,
                }
        gate["approved_horizon"] = bool(thresholds["by_horizon"])
    res["by_side"] = {}
    for side, threshold in (("BUY", buy), ("SELL", sell)):
        values = net[(ph >= 0.5) if side == "BUY" else (ph < 0.5)]
        values = values[np.isfinite(values)]
        res["by_side"][side] = {"threshold": threshold, "holdout_trades": int(len(values)),
                                "holdout_mean_net_bps": float(values.mean() * 1e4) if len(values) else None}
    res["gate"] = gate
    res["verdict"] = "PASS" if all(gate.values()) else "FAIL"
    if hm_arr is not None and zmode:
        scale_h = scale_arr[ho_idx]
        with np.errstate(divide="ignore", invalid="ignore"):
            z_hat_h = erh / scale_h
        fchecks, fr2 = forecast_display_gate(res["holdout_auc"], ph, zt_arr[ho_idx], z_hat_h)
        res["forecast_gate"] = fchecks
        res["holdout_zscore_r2"] = fr2
        res["forecast_verdict"] = "PASS" if all(fchecks.values()) else "FAIL"
    if evaluate_only:
        # the frozen holdout model (fit on CV sessions only) with the same metadata a deployed bundle carries, so it can be
        # scored on sessions it never saw (scripts/intraday_slot_ab.py)
        m_eval["thresholds"] = thresholds
        m_eval.update({"gate": res["verdict"], "features": features, "scale_col": scale_col, "feature_set": "v2" if "exp_move_to_close" in features else "v1",
                       "target_mode": res["target_mode"], "ctx_columns": [f for f in features if f.startswith("ctx_")],
                       "include_open": bool(getattr(a, "include_open", False)), "feature_warmup": int(getattr(a, "warmup_bars", DEFAULT_WARMUP)),
                       "horizon_model": "horizon_min" in z.columns})
        if "horizon_min" in z.columns:
            m_eval["base_features"] = [f for f in features if f not in F2.HORIZON_FEATURES]
        return res, m_eval

    # Release CV/holdout evaluation artifacts before refitting on the full window.
    del m_eval, oof, yh, fh, ph, erh, sh, ho_idx
    gc.collect()

    # Deployment refit on every session (CV + holdout) with the frozen recipe.
    all_idx = sample_idx(np.arange(len(z)))
    Xa, ya, fa, za = xy_idx(all_idx)
    deploy = fit_models(Xa, ya, fa, train_weights(fa, sid[all_idx], a.half_life, wt_arr[all_idx]),
                        seed=20261299, zt=za, scale_col=scale_col)
    del all_idx, Xa, ya, fa, za
    gc.collect()
    deploy["stacker"] = stacker
    deploy["return_shrink"] = shrink
    deploy["calibration"] = cal
    deploy["training_symbols"] = sorted(z["symbol"].unique().tolist())
    deploy["feature_warmup"] = int(getattr(a, "warmup_bars", DEFAULT_WARMUP))
    deploy["thresholds"] = thresholds
    deploy["gate"] = res["verdict"]
    if "forecast_verdict" in res:
        deploy["forecast_verdict"] = res["forecast_verdict"]
    deploy["features"] = features
    horizon_model = "horizon_min" in z.columns
    deploy["feature_module"] = "features_5m_v2" if features and "exp_move_to_close" in features else "features_5m"
    deploy["horizon_model"] = horizon_model
    deploy["scale_col"] = scale_col
    if horizon_model:
        deploy["base_features"] = [f for f in features if f not in F2.HORIZON_FEATURES]
    deploy["feature_set"] = "v2" if deploy["feature_module"] == "features_5m_v2" else "v1"
    deploy["target_mode"] = res["target_mode"]
    deploy["ctx_columns"] = [f for f in features if f.startswith("ctx_")]
    deploy["include_open"] = bool(getattr(a, "include_open", False))
    deploy["drop_flat"] = bool(getattr(a, "drop_flat", False))
    return res, deploy


# ----------------------------------------------------------------------------
# Stage F: daily accumulation (idempotent, partitioned by session date)
# ----------------------------------------------------------------------------
def append_day(store_root: str | Path, day: str, bars: pd.DataFrame) -> Path:
    """Write one session's validated 5m bars. Re-running a day overwrites that partition only."""
    d = Path(store_root) / "bars" / f"date={day}"
    d.mkdir(parents=True, exist_ok=True)
    tmp, final = d / "part.parquet.tmp", d / "part.parquet"
    bars.to_parquet(tmp, index=False)
    tmp.replace(final)
    return final


def load_store(store_root: str | Path) -> pd.DataFrame:
    files = sorted((Path(store_root) / "bars").glob("date=*/part.parquet"))
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True) if files else pd.DataFrame()


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backfill-parquet", help="historical 5m bars: symbol,Timestamp,Open..Volume")
    ap.add_argument("--store", help="accumulated live-bar store written by append_day")
    ap.add_argument("--market-parquet", required=True, help="NIFTY 50 bars with Timestamp, Open..Volume (5-minute, or finer: it is resampled)")
    ap.add_argument("--fno-parquet", help="daily F&O features (date, symbol, pcr, oi_change, fut_return, fut_oi, fut_basis)")
    ap.add_argument("--warmup-bars", type=int, default=DEFAULT_WARMUP, help="12 = strict (first decision 10:20); 3 = NaN warm-up, first decision 09:35")
    ap.add_argument("--no-edge-rule", dest="use_edge", action="store_false", help="probability-only signals (matches the capture as it is today)")
    ap.add_argument("--stamp", choices=["close", "open"], default="close", help="are the bar timestamps bar-close or bar-open times")
    ap.add_argument("--feature-set", choices=["v1", "v2"], default="v1",
                    help="v2 = extra price-structure factors, 09:15 open rows and daily context (features_5m_v2)")
    ap.add_argument("--target-mode", choices=["sign", "zscore"], default="sign",
                    help="zscore = regress the move divided by its one-sigma size and stack it into P(up) (needs v2)")
    ap.add_argument("--drop-flat", action="store_true", help="drop rows whose close equals the decision price exactly")
    ap.add_argument("--horizon-model", action="store_true",
                    help="v2 + zscore: train ONE model that forecasts the price at every later 5-minute slot, not just the close")
    ap.add_argument("--horizons-per-row", type=int, default=3, help="target slots sampled per decision row (the close is always one)")
    ap.add_argument("--include-open", action="store_true", help="v2: add a 09:15 open-prior row per session")
    ap.add_argument("--context-parquet", action="append", default=[],
                    help="daily context table (date[, symbol], numeric columns). Repeatable. Append ':trade_date' if the "
                         "date is the NSE trade date (EOD data, usable from the next session); otherwise date = first usable session")
    ap.add_argument("--context-include", default="",
                    help="comma-separated context column names to use (default: every numeric column). Use it to keep level-like "
                         "columns such as futures prices out of the model")
    ap.add_argument("--ab", action="store_true", help="also evaluate v1 features + sign target on the same rows and report both")
    ap.add_argument("--out", required=True)
    ap.add_argument("--stride", type=int, default=3, help="keep every k-th 5m decision bar")
    ap.add_argument("--max-train-rows", type=int, default=2_500_000)
    ap.add_argument("--n-splits", type=int, default=5)
    ap.add_argument("--min-train-sessions", type=int, default=100, help="use ~80 when only 200 sessions exist")
    ap.add_argument("--holdout-sessions", type=int, default=40, help="use ~60 once 500 sessions exist")
    ap.add_argument("--half-life", type=float, default=None, help="recency half-life in sessions")
    add_execution_args(ap, default_cost=0.0005)
    ap.add_argument("--min-trades-cv", type=int, default=1500)
    ap.add_argument("--min-trades-holdout", type=int, default=500)
    ap.add_argument("--min-trade-sessions-cv", type=int, default=20)
    ap.add_argument("--min-trade-sessions-holdout", type=int, default=24)
    ap.add_argument("--tradability-cost", type=float, default=0.0035, help="round-trip cost used by the holdout tradability check (0.0035 = 35 bps)")
    ap.add_argument("--tradability-min-price", type=float, default=100.0, help="tradability check: minimum decision price in rupees")
    ap.add_argument("--top-turnover-names", type=int, default=200, help="tradability check: top N symbols per session by prior-session turnover")
    ap.add_argument("--young-symbol-sessions", type=int, default=200, help="tradability check: report P&L share from symbols with fewer sessions")
    a = ap.parse_args()
    validate_execution_args(ap, a)

    bf = pd.read_parquet(a.backfill_parquet) if a.backfill_parquet else None
    lv = load_store(a.store) if a.store else None
    bars, rep_a = unify_bars(bf, lv, stamp=a.stamp)
    del bf, lv
    gc.collect()
    market = load_market(a.market_parquet)
    fno = pd.read_parquet(a.fno_parquet) if a.fno_parquet else None

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ctx_frames = []
    for spec in a.context_parquet:
        if spec.endswith(":trade_date"):
            path, mode = spec[: -len(":trade_date")], "trade_date"
        else:
            path, mode = spec, ""
        frame = pd.read_parquet(path)
        ctx_frames.append(F2.shift_trade_date_to_valid_from(frame) if mode == "trade_date" else frame)
    if a.feature_set == "v2":
        ctx_cols = F2.discover_ctx_columns(ctx_frames, include=[c for c in a.context_include.split(",") if c.strip()])
        features = [*F2.FEATURES_5M_V2, *ctx_cols]
        if a.horizon_model:
            if a.target_mode != "zscore":
                raise SystemExit("--horizon-model needs --target-mode zscore")
            features = [*features, *F2.HORIZON_FEATURES]
            tbl = F2.build_horizon_table_5m_v2(bars, market, fno, ctx_frames or None, ctx_cols, True, a.stride, a.warmup_bars,
                                               a.include_open, a.horizons_per_row, a.max_train_rows)
        else:
            tbl = F2.build_training_table_5m_v2(bars, market, fno, ctx_frames or None, ctx_cols, True, a.stride, a.warmup_bars,
                                                a.include_open)
        if a.target_mode == "zscore" and "exp_move_to_close" not in features:
            raise SystemExit("--target-mode zscore needs --feature-set v2")
    else:
        if a.target_mode == "zscore" or a.include_open or ctx_frames:
            raise SystemExit("--target-mode zscore, --include-open and --context-parquet need --feature-set v2")
        features = list(FEATURES_5M)
        tbl = build_training_table_5m(bars, market, fno, stride=a.stride, warmup=a.warmup_bars)

    tbl = tradable_rows(tbl, bars, entry_lag_bars=a.entry_lag_bars, min_price=a.min_price,
                        min_liquidity_quantile=a.min_liquidity_quantile)
    if tbl.empty:
        raise SystemExit("No decisions meet execution filters")
    del bars, market, fno, ctx_frames
    gc.collect()
    table_rows = int(len(tbl))
    cov_rep = coverage_report(tbl)

    if getattr(a, "horizon_model", False):
        a.scale_col, a.weight_col = "exp_move_h", "horizon_min"
        z = prepare_target(tbl, features, drop_flat=a.drop_flat, label_col="fr_slot", scale_col="exp_move_h",
                           extra_cols=("horizon_min", "minutes_to_close"))
    else:
        z = prepare_target(tbl, features, drop_flat=a.drop_flat)
    del tbl
    gc.collect()
    res, deploy = run_target(z, list(features), a)
    res["execution"] = deploy["execution"] = {
        "cost_bps": a.cost * 1e4, "entry_lag_bars": a.entry_lag_bars, "min_price": a.min_price,
        "min_liquidity_quantile": a.min_liquidity_quantile, "long_only": a.long_only,
        "liquidity": "median of daily median bar volume over up to 20 prior sessions",
    }
    joblib.dump({"close": deploy}, out / "candidate_bundle.joblib")
    del deploy
    gc.collect()
    if a.ab and a.feature_set == "v2" and not getattr(a, "horizon_model", False):
        keep_ab = list(dict.fromkeys([
            "symbol", "decision_ts", "session", "sess_id", "future_return", "target", "minutes_to_close",
            *FEATURES_5M,
        ]))
        z = z[[c for c in keep_ab if c in z.columns]]
        gc.collect()
        base_args = argparse.Namespace(**{**vars(a), "target_mode": "sign"})
        res_b, _ = run_target(z, list(FEATURES_5M), base_args, evaluate_only=True)
        res["ab_baseline_v1_features_sign_target"] = {k: res_b.get(k) for k in (
            "holdout_auc", "holdout_brier", "holdout_auc_by_time_left", "holdout_return_ic", "holdout_sign_agreement",
            "holdout_p_range", "holdout_trading", "verdict")}
    report = {"data": rep_a, "table_rows": table_rows, "coverage": cov_rep, "result": res}
    (out / "training_report.json").write_text(json.dumps(_finite_report(report), indent=2, allow_nan=False))
    print(f"to-close  {res['verdict']}  holdout AUC={res['holdout_auc']['mean']:.4f}  trading={res['holdout_trading']}")
    tc = res.get("tradability_check")
    if tc:
        print("TRADABILITY_CHECK=" + json.dumps(tc, sort_keys=True))
    print("Candidate written. A FAIL verdict means serving must stay on HOLD.")


def load_market(path: str) -> pd.DataFrame:
    m = pd.read_parquet(path)
    m.columns = [str(c).strip().capitalize() if str(c).lower() != "timestamp" else "Timestamp" for c in m.columns]
    m = m.set_index(pd.DatetimeIndex(_ist(m.pop("Timestamp")))).sort_index()
    m = m[~m.index.duplicated(keep="last")]
    if len(m) > 2 and m.index.to_series().diff().median() >= pd.Timedelta(minutes=5):      # already 5-minute: check stamps
        first = m.index.to_series().groupby(m.index.floor("D")).first()
        if ((first.dt.hour * 60 + first.dt.minute) == 9 * 60 + 15).mean() > 0.5:
            raise RuntimeError("Market frame looks OPEN-stamped (sessions start 09:15); re-stamp to bar-close first")
    if len(m) > 2 and m.index.to_series().diff().median() < pd.Timedelta(minutes=5):
        agg = {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}
        m = m.resample("5min", label="right", closed="right").agg(agg).dropna(subset=["Close"])
    return m


if __name__ == "__main__":
    main()
