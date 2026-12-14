#!/usr/bin/env python3
"""Train and export the 15-minute market-only fallback model for production_model.

This model uses only price, NIFTY market-context, and cross-sectional features
that are 100% available from 5-minute OHLCV bars when optional F&O, news,
event, and fundamental blocks are absent. It targets 15-minute forward returns
(3 x 5m bars within the same NSE session) and uses named-column pandas
pipelines so StandardScaler.feature_names_in_ == MARKET_ONLY_FEATURES.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from data_fetcher import _normalize_historical_frame, _yahoo_chart_history

IST = "Asia/Kolkata"
MODEL_DIR = Path(__file__).resolve().parent / "production_model"
DEFAULT_SYMBOLS = [
    "RELIANCE", "TCS", "HDFCBANK", "INFY", "ICICIBANK", "SBIN",
    "BHARTIARTL", "ITC", "LT", "AXISBANK", "KOTAKBANK", "BAJFINANCE",
    "MARUTI", "M&M", "SUNPHARMA", "CIPLA", "NTPC", "POWERGRID",
    "ONGC", "TATASTEEL", "HINDALCO", "ADANIPORTS", "ADANIENT",
    "BPCL", "BANKBARODA", "INDUSINDBK", "ULTRACEMCO", "TITAN",
    "TMPV", "ETERNAL",
]


def _download_5m_batch(tickers: list[str], period: str = "60d", interval: str = "5m") -> dict[str, pd.DataFrame]:
    """Download 5m bars using yfinance batch download with _yahoo_chart_history fallback."""
    out: dict[str, pd.DataFrame] = {}
    try:
        import yfinance as yf

        raw = yf.download(
            tickers,
            period=period,
            interval=interval,
            auto_adjust=False,
            progress=False,
            group_by="ticker",
            threads=True,
        )
        if raw is not None and not raw.empty:
            if isinstance(raw.columns, pd.MultiIndex):
                level0 = set(map(str, raw.columns.get_level_values(0)))
                for t in tickers:
                    if t in level0:
                        sub = _normalize_historical_frame(raw[t].dropna(how="all"))
                        if not sub.empty:
                            out[t] = sub
            elif len(tickers) == 1:
                sub = _normalize_historical_frame(raw)
                if not sub.empty:
                    out[tickers[0]] = sub
    except Exception:
        pass
    for t in tickers:
        if t not in out or out[t].empty:
            sub = _yahoo_chart_history(t, period, interval)
            if not sub.empty:
                out[t] = sub
    return out

MARKET_ONLY_FEATURES = [
    "ret_1",
    "ret_3",
    "ret_6",
    "ret_12",
    "ret_24",
    "rsi14",
    "atr14",
    "ma20_ratio",
    "ma50_ratio",
    "volume_ratio",
    "range_pct",
    "body_pct",
    "market_ret_1",
    "market_ret_3",
    "market_ret_6",
    "market_ret_12",
    "market_rsi14",
    "relative_ret_1",
    "relative_ret_6",
    "relative_ret_12",
    "xs_ret_1_rank",
    "xs_ret_6_rank",
    "xs_ret_12_rank",
    "xs_volume_ratio_rank",
    "xs_breadth_up_pct",
]


def _rsi_series(series: pd.Series, period: int = 14) -> pd.Series:
    x = pd.to_numeric(series, errors="coerce")
    d = x.diff()
    gain = d.clip(lower=0).ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    loss = (-d.clip(upper=0)).ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    out = pd.Series(np.nan, index=x.index, dtype=float)
    valid = gain.notna() & loss.notna()
    zero_loss = valid & (loss == 0)
    nonzero = valid & (loss != 0)
    out.loc[zero_loss] = 100.0
    out.loc[nonzero] = 100.0 - 100.0 / (1.0 + gain.loc[nonzero] / loss.loc[nonzero])
    return out


def _atr_pct_series(df: pd.DataFrame, period: int = 14) -> pd.Series:
    h = pd.to_numeric(df["High"], errors="coerce")
    l = pd.to_numeric(df["Low"], errors="coerce")
    c = pd.to_numeric(df["Close"], errors="coerce")
    pc = c.shift(1)
    tr = pd.concat([(h - l), (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    return atr / c.replace(0, np.nan)


def compute_market_features_batch(market_df: pd.DataFrame, *, session_reset: bool = False) -> pd.DataFrame:
    m = market_df.copy().sort_index()
    if m.index.tz is None:
        m.index = m.index.tz_localize(IST)
    else:
        m.index = m.index.tz_convert(IST)
    if session_reset and not m.empty:
        return pd.concat(
            [compute_market_features_batch(day) for _, day in m.groupby(m.index.normalize(), sort=False)]
        )
    c = pd.to_numeric(m["Close"], errors="coerce")
    out = pd.DataFrame(index=m.index)
    for n in (1, 3, 6, 12):
        out[f"market_ret_{n}"] = c.pct_change(n, fill_method=None)
    out["market_rsi14"] = _rsi_series(c, 14)
    return out


def compute_symbol_features_batch(
    symbol: str,
    price_df: pd.DataFrame,
    market_feats: pd.DataFrame,
    *,
    horizon_bars: int = 3,
    session_reset: bool = False,
) -> pd.DataFrame:
    df = price_df.copy().sort_index()
    if df.index.tz is None:
        df.index = df.index.tz_localize(IST)
    else:
        df.index = df.index.tz_convert(IST)
    if session_reset and not df.empty:
        return pd.concat(
            [compute_symbol_features_batch(symbol, day, market_feats, horizon_bars=horizon_bars)
             for _, day in df.groupby(df.index.normalize(), sort=False)]
        )

    c = pd.to_numeric(df["Close"], errors="coerce")
    h = pd.to_numeric(df["High"], errors="coerce")
    l = pd.to_numeric(df["Low"], errors="coerce")
    o = pd.to_numeric(df["Open"], errors="coerce")
    v = pd.to_numeric(df["Volume"], errors="coerce")

    out = pd.DataFrame(index=df.index)
    out["symbol"] = symbol
    out["decision_ts"] = df.index
    for n in (1, 3, 6, 12, 24):
        out[f"ret_{n}"] = c.pct_change(n, fill_method=None)
    out["rsi14"] = _rsi_series(c, 14)
    out["atr14"] = _atr_pct_series(df, 14)
    ma20 = c.rolling(20, min_periods=20).mean()
    ma50 = c.rolling(50, min_periods=50).mean()
    vma20 = v.rolling(20, min_periods=20).mean()
    out["ma20_ratio"] = c / ma20.replace(0, np.nan) - 1.0
    out["ma50_ratio"] = c / ma50.replace(0, np.nan) - 1.0
    out["volume_ratio"] = v / vma20.replace(0, np.nan)
    out["range_pct"] = (h - l) / c.replace(0, np.nan)
    out["body_pct"] = (c - o) / o.replace(0, np.nan)

    aligned_mkt = market_feats.reindex(out.index, method="ffill", tolerance=pd.Timedelta(minutes=5))
    for col in ("market_ret_1", "market_ret_3", "market_ret_6", "market_ret_12", "market_rsi14"):
        out[col] = aligned_mkt[col]

    out["relative_ret_1"] = out["ret_1"] - out["market_ret_1"]
    out["relative_ret_6"] = out["ret_6"] - out["market_ret_6"]
    out["relative_ret_12"] = out["ret_12"] - out["market_ret_12"]

    # Same-session 15-minute (3 x 5m bars) forward return target without overnight carry.
    future_ts = out.index + pd.Timedelta(minutes=5 * horizon_bars)
    future_close = c.reindex(future_ts).to_numpy()
    same_session = future_ts.normalize() == out.index.normalize()
    fut_ret = np.where(same_session & (c > 0), future_close / c - 1.0, np.nan)
    next_open = o.reindex(out.index + pd.Timedelta(minutes=5)).to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        out["next_open_return_15m"] = np.where(same_session & (next_open > 0), future_close / next_open - 1, np.nan)
    out["future_return_15m"] = fut_ret
    out["target_15m"] = np.where(np.isfinite(fut_ret), (fut_ret > 0).astype(float), np.nan)
    return out


def add_cross_sectional_features(panel: pd.DataFrame) -> pd.DataFrame:
    x = panel.copy()
    for src, dst in [
        ("ret_1", "xs_ret_1_rank"),
        ("ret_6", "xs_ret_6_rank"),
        ("ret_12", "xs_ret_12_rank"),
        ("volume_ratio", "xs_volume_ratio_rank"),
    ]:
        x[dst] = x.groupby("decision_ts")[src].rank(pct=True)
    x["xs_breadth_up_pct"] = x.groupby("decision_ts")["ret_1"].transform(
        lambda s: float((pd.to_numeric(s, errors="coerce") > 0).mean())
        if pd.to_numeric(s, errors="coerce").notna().any()
        else np.nan
    )
    return x


def train_and_export(
    symbols: list[str] | None = None,
    period: str = "60d",
    interval: str = "5m",
    out_dir: Path = MODEL_DIR,
) -> dict[str, Any]:
    if interval != "5m":
        raise ValueError("The 15-minute fallback requires 5-minute input bars")
    universe = symbols or list(DEFAULT_SYMBOLS)
    tickers = [sym if sym.endswith(".NS") else f"{sym}.NS" for sym in universe]
    cutoff = pd.Timestamp.now(tz=IST)
    downloaded = _download_5m_batch(["^NSEI"] + tickers, period=period, interval=interval)
    for key, frame in downloaded.items():
        index = frame.index.tz_localize(IST) if frame.index.tz is None else frame.index.tz_convert(IST)
        bars = frame.copy()
        bars.index = index + pd.Timedelta(minutes=5)
        downloaded[key] = bars.loc[bars.index <= cutoff]
    market_df = downloaded.get("^NSEI", pd.DataFrame())
    if market_df.empty:
        raise RuntimeError("Failed to download ^NSEI 5m history for market-only training")
    market_feats = compute_market_features_batch(market_df, session_reset=True)

    frames = []
    used_symbols = []
    for sym, ticker in zip(universe, tickers):
        df = downloaded.get(ticker, pd.DataFrame())
        if df.empty or len(df) < 100:
            continue
        frames.append(compute_symbol_features_batch(sym, df, market_feats, horizon_bars=3, session_reset=True))
        used_symbols.append(sym)

    if len(frames) < 5:
        raise RuntimeError(f"Insufficient symbols downloaded ({len(frames)}); cannot train market-only fallback")

    panel = add_cross_sectional_features(pd.concat(frames, ignore_index=True))
    panel = panel.dropna(subset=["target_15m", "future_return_15m", "market_rsi14"]).copy()
    panel = panel.sort_values(["decision_ts", "symbol"]).reset_index(drop=True)

    # Chronological 80/20 split with a 3-bar purge gap.
    cut_ts = panel["decision_ts"].quantile(0.80)
    train_df = panel[panel["decision_ts"] < cut_ts].copy()
    test_df = panel[panel["decision_ts"] >= cut_ts + pd.Timedelta(minutes=15)].copy()
    if train_df["target_15m"].nunique() < 2 or test_df["target_15m"].nunique() < 2:
        raise RuntimeError("Fallback validation requires both classes in train and chronological holdout")

    X_train = train_df[MARKET_ONLY_FEATURES]
    y_train = train_df["target_15m"].astype(int)
    r_train = train_df["future_return_15m"].astype(float).clip(-0.05, 0.05)

    X_test = test_df[MARKET_ONLY_FEATURES]
    y_test = test_df["target_15m"].astype(int)

    clf = Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True).set_output(transform="pandas")),
        ("scale", StandardScaler().set_output(transform="pandas")),
        ("model", LogisticRegression(C=0.1, class_weight="balanced", max_iter=1500, random_state=20261208)),
    ])
    clf.fit(X_train, y_train)

    reg = Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True).set_output(transform="pandas")),
        ("scale", StandardScaler().set_output(transform="pandas")),
        ("model", Ridge(alpha=50.0, random_state=20261208)),
    ])
    reg.fit(X_train, r_train)

    assert list(clf.named_steps["scale"].feature_names_in_) == MARKET_ONLY_FEATURES
    assert list(reg.named_steps["scale"].feature_names_in_) == MARKET_ONLY_FEATURES

    probs = clf.predict_proba(X_test)[:, 1]
    preds = (probs >= 0.5).astype(int)
    exp_ret = reg.predict(X_test)
    validation_metrics = {
        "holdout_roc_auc": round(float(roc_auc_score(y_test, probs)), 6),
        "holdout_accuracy": round(float(accuracy_score(y_test, preds)), 6),
        "holdout_brier": round(float(brier_score_loss(y_test, probs)), 6),
        "holdout_prob_mean": round(float(np.mean(probs)), 6),
        "holdout_prob_std": round(float(np.std(probs)), 6),
        "holdout_prob_p05": round(float(np.quantile(probs, 0.05)), 6),
        "holdout_prob_p95": round(float(np.quantile(probs, 0.95)), 6),
        "holdout_exp_return_mean": round(float(np.mean(exp_ret)), 6),
    }
    from paper_trading import estimate_round_trip_friction_bps
    from pretrain_pipeline import _cluster_stat, session_auc, signal_net

    cost = estimate_round_trip_friction_bps("INTRADAY", 20_000.0)["break_even_return"]
    sessions = pd.factorize(test_df["decision_ts"].dt.normalize())[0]
    auc = session_auc(probs, y_test.to_numpy(), sessions, min_rows=30)
    net = signal_net(probs, exp_ret, test_df["next_open_return_15m"].to_numpy(),
                     0.55, cost, use_edge=True)
    pnl = _cluster_stat(net, sessions)
    if not (auc["lower"] > 0.5 and pnl["n"] >= 20 and pnl["lower"] > 0):
        raise RuntimeError(
            f"Fallback failed chronological validation: session AUC lower={auc['lower']:.4f}, "
            f"cost-cleared trades={pnl['n']}, net return lower={pnl['lower']:.4%}"
        )
    validation_metrics.update({
        "session_auc_lower": auc["lower"],
        "next_open_holdout_trades": pnl["n"],
        "next_open_net_return_lower": pnl["lower"],
        "round_trip_cost": cost,
    })

    # Refit the validated pipeline on the full recent 60d panel so the shipped
    # artifact's training_end_exclusive reflects the latest observed bar.
    X_full = panel[MARKET_ONLY_FEATURES]
    y_full = panel["target_15m"].astype(int)
    r_full = panel["future_return_15m"].astype(float).clip(-0.05, 0.05)
    clf.fit(X_full, y_full)
    reg.fit(X_full, r_full)

    assert list(clf.named_steps["scale"].feature_names_in_) == MARKET_ONLY_FEATURES
    assert list(reg.named_steps["scale"].feature_names_in_) == MARKET_ONLY_FEATURES

    out_dir.mkdir(parents=True, exist_ok=True)
    clf_path = out_dir / "market_only_classifier_2026.joblib"
    reg_path = out_dir / "market_only_regressor_2026.joblib"
    manifest_path = out_dir / "MARKET_ONLY_MODEL_MANIFEST_2026.json"

    joblib.dump(clf, clf_path)
    joblib.dump(reg, reg_path)

    train_end = pd.Timestamp(panel["decision_ts"].max()).tz_convert("UTC")
    holdout_start = pd.Timestamp(test_df["decision_ts"].min()).tz_convert("UTC")
    manifest = {
        "model_family": "market_only_logistic_regression+ridge",
        "model_role": "market_only_fallback",
        "target": "target_15m",
        "horizon_minutes": 15,
        "prediction_horizon": "15m",
        "bar_interval_minutes": 5,
        "session_reset_features": True,
        "feature_count": len(MARKET_ONLY_FEATURES),
        "features": MARKET_ONLY_FEATURES,
        "scaler_named_columns": True,
        "keep_empty_features": True,
        "classifier_path": clf_path.name,
        "regressor_path": reg_path.name,
        "classifier_sha256": hashlib.sha256(clf_path.read_bytes()).hexdigest(),
        "regressor_sha256": hashlib.sha256(reg_path.read_bytes()).hexdigest(),
        "training_rows": int(len(panel)),
        "holdout_rows": int(len(test_df)),
        "training_symbols": sorted(used_symbols),
        "training_end_exclusive": train_end.isoformat(),
        "holdout_start": holdout_start.isoformat(),
        "created_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "validation": validation_metrics,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description="Train 15m market-only fallback model")
    ap.add_argument("--period", default="60d")
    ap.add_argument("--interval", default="5m")
    args = ap.parse_args()
    manifest = train_and_export(period=args.period, interval=args.interval)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
