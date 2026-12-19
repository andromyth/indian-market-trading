"""Train and replay an offline dual-probability MIS candidate on a mounted Drive archive."""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

import features_5m as F
import intraday_liquid_mis as M
import mis_research_data as data
import pretrain_pipeline as P
import retrain_to_close_job as R
from assemble_native_5m_bars import _frame
from backtest_5m_hydrate import _archive_symbols
from nse_trading_calendar import is_nse_trading_day


def clock(value):
    parsed = datetime.strptime(value, "%H:%M")
    minutes = parsed.hour * 60 + parsed.minute
    if minutes % 5 or not 555 <= minutes <= 925:
        raise argparse.ArgumentTypeError("expected an NSE five-minute Open time (09:15..15:25)")
    return minutes


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--drive-root", type=Path, required=True)
    p.add_argument("--execution-benchmark", type=Path, help="Verified close-stamped NIFTY execution OHLC sidecar")
    p.add_argument("--nifty-open-csv", type=Path, help="Genuine Kaggle NIFTY 50 bar-start OHLC")
    p.add_argument("--mis-roster", type=Path, help="Pre-open, effective-session snapshots (CSV or parquet)")
    p.add_argument("--universe-mode", choices=["liquid_mis", "all"], default="liquid_mis")
    p.add_argument("--min-adtv-cr", type=float, default=25.)
    p.add_argument("--min-price", type=float, default=100.)
    p.add_argument("--session-exit-time", type=clock, default="15:10")
    p.add_argument("--last-entry-time", type=clock, default="14:45", help="Exclusive decision cutoff in IST")
    p.add_argument("--cost-hurdle-bps", type=float, default=35.)
    p.add_argument("--target-mode", choices=["raw", "excess"], default="raw")
    p.add_argument("--max-concurrent-positions", type=int, default=5)
    p.add_argument("--buy-threshold", type=float, default=.50)
    p.add_argument("--sell-threshold", type=float, default=.50)
    p.add_argument("--min-probability-margin", type=float, default=0.0,
                   help="Minimum |p_buy - p_sell| directional conviction margin")
    p.add_argument("--threshold-mode", choices=["fixed", "validation"], default="fixed")
    p.add_argument("--threshold-validation-sessions", type=int, default=60)
    p.add_argument("--threshold-min-trades-per-side", type=int, default=50)
    p.add_argument("--holdout-start", default="2026-05-07")
    p.add_argument("--holdout-end", default="2026-12-11")
    p.add_argument("--holdout-sessions", type=int, default=150)
    p.add_argument("--calibration-sessions", type=int, default=30)
    a = p.parse_args(argv)
    if not (0 <= a.min_price < np.inf and 0 <= a.min_adtv_cr < np.inf and 0 <= a.cost_hurdle_bps < 10000
            and a.max_concurrent_positions > 0 and a.last_entry_time < a.session_exit_time
            and a.holdout_sessions >= 1 and a.calibration_sessions >= 1
            and a.threshold_validation_sessions >= 1 and a.threshold_min_trades_per_side >= 1
            and 0 <= a.buy_threshold <= 1 and 0 <= a.sell_threshold <= 1
            and 0 <= a.min_probability_margin < 1):
        p.error("invalid universe, horizon, threshold or split settings")
    return a


def load_metadata(root, path):
    # Rows are dated by the session for which membership is known BEFORE its open.
    path = path or root / "production_data/nse_official/context/pit_mis_roster.parquet"
    empty = pd.DataFrame(columns=["is_mis_eligible", *M.SURVEILLANCE])
    if not path.exists():
        return {}, empty, False
    frame = pd.read_csv(path) if path.suffix.lower() == ".csv" else pd.read_parquet(path)
    frame["symbol"] = frame.symbol.str.strip().str.upper()
    frame.index = pd.DatetimeIndex(P._ist(frame["session"])).normalize()
    if frame.index.hasnans or frame.symbol.isna().any() or frame.reset_index(drop=True).assign(
            _day=frame.index).duplicated(["symbol", "_day"]).any():
        raise ValueError("invalid or duplicate symbol/session in MIS metadata")
    flags = ["is_mis_eligible", "is_fno", "is_nifty200", *M.SURVEILLANCE]
    for col in set(flags).intersection(frame):
        if not frame[col].dropna().isin([True, False, 0, 1]).all():
            raise ValueError(f"{col} must contain boolean or 0/1 flags")
    members = [col for col in ["is_fno", "is_nifty200"] if col in frame]
    if "is_mis_eligible" not in frame and members:
        frame["is_mis_eligible"] = frame[members].eq(True).any(axis=1)
    return dict(tuple(frame.groupby("symbol"))), empty, "is_mis_eligible" in frame


def checks_at_prefix(x, features, market, fno, meta, options, stamp, exit_min=910):
    prefix_market = market.loc[:stamp]
    prior_fno = fno.loc[fno["_date"] < stamp.normalize().tz_localize(None)] if fno is not None else None
    prefix = M.symbol_features(x.loc[:stamp], F.market_features_5m(prefix_market) if len(prefix_market) else None,
                               prefix_market.Close.groupby(prefix_market.index.normalize()).last(),
                               prior_fno, meta.loc[meta.index <= stamp.normalize()] if len(meta) else meta, **options)
    prefix["liquid_mis_ok"] &= prefix.fno_available.eq(1)
    prefix["minutes_to_mis_exit"] = exit_min - stamp.hour * 60 - stamp.minute
    cols = [name for name in M.FEATURES if name not in M.RANKS] + ["bar_pressure", "liquid_mis_ok"]
    return stamp in prefix.index and np.allclose(
        features.loc[stamp, cols].to_numpy(dtype=float), prefix.loc[stamp, cols].to_numpy(dtype=float),
        equal_nan=True, rtol=1e-8, atol=1e-10)


def build_panel(a, holdout, *, research=False):
    archive = a.drive_root / R.ARCHIVE_REL
    paths = _archive_symbols(archive)
    if not paths:
        raise ValueError(f"no symbol archives in {archive}")
    fno_path = R._local_first(a.drive_root, R.FNO_REL, R.FNO_FILES)
    cur = a.drive_root / R.FNO_REL / "fno_daily_features_2026.parquet"
    sources = list(dict.fromkeys(p for p in (fno_path, cur) if p and p.is_file()))
    fno = F.index_fno(pd.concat([pd.read_parquet(p) for p in sources], ignore_index=True) if sources else None)
    nifty = R._local_first(a.drive_root, f"{R.ARCHIVE_REL}/symbol={R.NIFTY_SYMBOL}", R.NIFTY_FILES)
    market = (P.load_market(str(nifty)) if nifty else
              pd.DataFrame(columns=["Close"], index=pd.DatetimeIndex([], tz=P.IST), dtype=float))
    mf = F.market_features_5m(market) if len(market) else None
    market_close = market.Close.groupby(market.index.normalize()).last()
    benchmark = data.execution_benchmark(market, a.nifty_open_csv)
    sidecar = a.execution_benchmark
    if sidecar is not None:
        from nifty_execution_archive import normalize, recover_opens
        if not sidecar.is_file():
            raise FileNotFoundError(sidecar)
        recovered = normalize(pd.read_parquet(sidecar))
        if not recovered.index.equals(recovered.index.floor("5min")):
            raise ValueError("execution benchmark must be close-stamped five-minute bars")
        benchmark, _ = recover_opens(market.Close, benchmark, recovered)
    if a.target_mode == "excess" and benchmark.empty:
        raise ValueError("excess requires genuine NIFTY Opens")
    roster = a.mis_roster or a.drive_root / "production_data/nse_official/context/pit_mis_roster.parquet"
    inputs = [*sources, *paths.values(), *[p for p in (nifty, a.nifty_open_csv, sidecar, roster) if p and p.is_file()]]
    hashes = data.fingerprint(inputs, a.drive_root)
    if a.mis_roster and not a.mis_roster.is_file():
        raise FileNotFoundError(a.mis_roster)
    meta, empty, has_roster = load_metadata(a.drive_root, a.mis_roster)
    source = str(a.mis_roster or "production_data/nse_official/context/pit_mis_roster.parquet") if has_roster else "pit_liquidity_and_fno_available"
    options = dict(has_roster=has_roster, min_price=a.min_price, min_adtv_cr=a.min_adtv_cr)
    parts = []
    audited = {}
    end = holdout[-1] + pd.Timedelta(days=1)
    scanned_rows = eligible_rows = 0
    features = M.FEATURES if a.universe_mode == "liquid_mis" else [*M.FEATURES, "log_price"]
    for symbol, path in paths.items():
        x = _frame(path)
        x = x.loc[x.index < end]
        if x.empty:
            continue
        metadata = meta.get(symbol, empty)
        out = M.symbol_features(x, mf, market_close, fno.get(symbol), metadata, **options)
        if out.empty:
            continue
        out["liquid_mis_ok"] &= out.fno_available.eq(1)
        minutes = out.index.hour * 60 + out.index.minute
        out["minutes_to_mis_exit"] = a.session_exit_time - minutes
        out = out.loc[minutes < a.last_entry_time]
        scanned_rows += len(out)
        eligible_rows += int(out.liquid_mis_ok.sum())
        if a.universe_mode == "liquid_mis":
            out = out.loc[out.liquid_mis_ok]
        if out.empty:
            continue
        stamps = out.index[out.index.normalize().isin(holdout)]
        if len(stamps) and len(audited) < 10:
            stamp = stamps[len(stamps) // 2]
            audited[symbol] = bool(checks_at_prefix(x, out, market, fno.get(symbol), metadata, options, stamp, a.session_exit_time))
        labels = M.execution_labels(x, out.index, benchmark, out.beta_20d.to_numpy(),
                                    a.session_exit_time, a.last_entry_time)
        if research:
            # Prior session mean normalized range during ATR warm-up.
            prior_atr = (x.High - x.Low).rolling(12).mean().div(x.Close)
            prior_atr = prior_atr.groupby(x.index.normalize()).last().shift(1)
            scale = out.atr12b_pct.fillna(pd.Series(out.index.normalize().map(prior_atr), index=out.index))
            labels["risk"] = scale.where(np.isfinite(scale) & scale.gt(0))
            labels = labels.join(data.barrier_returns(x, labels, labels.risk))
            labels["beta_20d"] = out.beta_20d
        cols = [c for c in features if c not in M.RANKS] + ["bar_pressure", "log_rupee_vol"]
        part = out[cols].astype("float32").join(labels)
        part["symbol"] = symbol
        part["liquid_mis_ok"] = out.liquid_mis_ok
        parts.append(part.rename_axis("decision_ts").reset_index())
    info = {"mis_roster_source": source, "metadata_symbols": len(meta), "archive_symbols": len(paths),
            "universe_mode": a.universe_mode, "pre_filter_decision_rows": scanned_rows,
            "liquid_decision_rows": eligible_rows, "post_filter_fno_available_share": None,
            "post_filter_fno_coverage": {name: None for name in F.FNO_COLS}, "fno_files": [str(p) for p in sources],
            "benchmark_file": str(nifty) if nifty else None,
            "execution_benchmark_sidecar": str(sidecar) if sidecar else None,
            "benchmark_execution_price": "Open" if len(benchmark) else None,
            "benchmark_open_observations": len(benchmark),
            "input_sha256": hashes, "feature_sha256": data.digest(features)}
    if hashes != data.fingerprint(inputs, a.drive_root):
        raise RuntimeError("inputs changed during panel construction")
    if not parts:
        return pd.DataFrame(), features, info, audited
    table = pd.concat(parts, ignore_index=True)
    del parts
    table["symbol"] = table.symbol.astype("category")
    M.add_ranks(table)
    info["post_filter_fno_coverage"] = {f: float(table[f].notna().mean()) for f in F.FNO_COLS}
    info["post_filter_fno_available_share"] = float(table.fno_available.mean())
    cov = table.market_return.notna().groupby(table.decision_ts.dt.strftime("%Y-%m-%d")).agg(["sum", "size"])
    info["benchmark_by_session"] = cov.to_dict(orient="index")
    if a.target_mode == "excess" and not table.loc[table.raw_session_exit.notna(), "market_return"].notna().all():
        raise ValueError("incomplete NIFTY Open coverage for excess training or replay")
    return table, features, info, audited


def _hgb_params(n_rows):
    return dict(
        max_iter=250,
        learning_rate=0.04,
        max_leaf_nodes=15,
        min_samples_leaf=max(20, min(400, n_rows // 300)),
        l2_regularization=10.0,
        max_features=0.65,
        early_stopping=False,
        random_state=41,
    )


def fit_balanced_platt(p, y):
    """Calibrate directional probability under a 50/50 prior so short-window drift cannot tilt BUY vs SELL."""
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    y = np.asarray(y, int)
    xs = np.unique(np.concatenate([np.linspace(0.001, 0.999, 199), np.quantile(p, np.linspace(0.005, 0.995, 100))]))
    if np.unique(y).size < 2:
        ys = np.full(len(xs), 0.5)
        return {"method": "isotonic", "x": xs.tolist(), "y": ys.tolist(),
                "fit": "platt_balanced", "slope": 0.0, "intercept": 0.0}
    lr = LogisticRegression(C=1e6, class_weight="balanced", max_iter=1000).fit(
        P._logit(p).reshape(-1, 1), y
    )
    slope, icpt = float(lr.coef_[0][0]), float(lr.intercept_[0])
    ys = 1.0 / (1.0 + np.exp(-(icpt + slope * P._logit(xs)))) if slope > 0 else np.full(len(xs), 0.5)
    ys = np.maximum.accumulate(np.clip(ys, P.P_FLOOR, P.P_CEIL))
    return {"method": "isotonic", "x": xs.tolist(), "y": ys.tolist(),
            "fit": "platt_balanced", "slope": slope, "intercept": icpt}


def select_thresholds(validation, buy, sell, a, horizon):
    """Legacy diagnostic only. One prespecified upper quartile per side, no search."""
    report = {"mode": "validation", "status": "no_qualified_pair", "pairs_evaluated": 0,
              "quantile": .75, "best_with_minimum_trades": None}
    if not (np.any(buy > sell) and np.any(sell > buy)):
        return np.inf, np.inf, report
    bt, st = float(np.quantile(buy[buy > sell], .75)), float(np.quantile(sell[sell > buy], .75))
    orders = validation.assign(edge=np.abs(buy - sell),
                               side=M.signals(buy, sell, bt, st, a.min_probability_margin))
    metrics = M.trade_metrics(M.allocate(orders, M.HORIZONS[horizon], a.session_exit_time,
                                         a.max_concurrent_positions))
    report["pairs_evaluated"] = 1
    sides = metrics["by_side"].values()
    if metrics["missing_outcomes"] or any(x["trades"] < a.threshold_min_trades_per_side for x in sides):
        return np.inf, np.inf, report
    candidate = dict(metrics, buy_threshold=bt, sell_threshold=st, min_margin=a.min_probability_margin)
    report["best_with_minimum_trades"] = candidate
    if any(x["net_bps_35"] <= 0 for x in sides):
        return np.inf, np.inf, report
    report.update(status="selected", selected=candidate)
    return bt, st, report


def fit_horizon(table, features, a, horizon, train_mask, calibration_mask, validation_mask, hold_mask, dates, output=None):
    target = table[f"{a.target_mode}_{horizon}"]
    raw = table[f"raw_{horizon}"]
    # Keep early-session bars (<10:20) in training using causal bar range where 12-bar ATR is still warming up.
    use = (train_mask & np.isfinite(target) & np.isfinite(raw)
           & (target.abs() <= 0.20) & (raw.abs() <= 0.20) & table.log_rupee_vol.notna())
    cal = calibration_mask & np.isfinite(target)
    test = table.loc[hold_mask]
    validation = table.loc[validation_mask]
    tune = a.threshold_mode == "validation" and horizon != "k1"
    if not use.any() or not cal.any():
        return None, None, None, "insufficient labelled training or calibration rows"
    weight_inputs = table.loc[use, ["atr12b_pct", "log_rupee_vol"]].copy()
    weight_inputs["atr12b_pct"] = weight_inputs["atr12b_pct"].fillna(table.loc[use, "range_pct"]).fillna(0.003)
    w, median = M.sample_weights(weight_inputs, raw.loc[use], dates[use])
    train_buy, train_sell = M.hurdle_labels(target.loc[use], a.cost_hurdle_bps)
    cal_buy_y, cal_sell_y = M.hurdle_labels(target.loc[cal], a.cost_hurdle_bps)
    for side, y, yc in zip(("BUY", "SELL"), (train_buy, train_sell), (cal_buy_y, cal_sell_y)):
        if y.nunique() != 2 or yc.nunique() != 2:
            return None, None, None, f"{side} lacks both classes in training or calibration"

    X = table.loc[use, features]
    X_cal = table.loc[cal, features]
    train_move = train_buy | train_sell
    cal_move_y = cal_buy_y | cal_sell_y
    move_model = HistGradientBoostingClassifier(**_hgb_params(len(X)))
    move_model.fit(X, train_move, sample_weight=w)
    cal_move_raw = move_model.predict_proba(X_cal)[:, 1]
    if cal_move_y.nunique() == 2:
        move_cal = P.fit_calibration(cal_move_raw, cal_move_y.to_numpy(), method="platt")
    else:
        base = float(cal_move_y.mean())
        move_cal = {"method": "isotonic", "x": [0.001, 0.999], "y": [base, base], "fit": "constant"}

    decisive = train_move.to_numpy()
    w_dir = w[decisive].copy()
    y_dir = train_buy.loc[decisive].to_numpy(bool)
    pos_sum, neg_sum = w_dir[y_dir].sum(), w_dir[~y_dir].sum()
    if pos_sum > 0 and neg_sum > 0:
        w_dir[y_dir] *= 0.5 * (pos_sum + neg_sum) / pos_sum
        w_dir[~y_dir] *= 0.5 * (pos_sum + neg_sum) / neg_sum
    X_dir = X.loc[decisive]
    dir_model = HistGradientBoostingClassifier(**_hgb_params(len(X_dir)))
    dir_model.fit(X_dir, y_dir, sample_weight=w_dir)
    cal_decisive = cal_move_y.to_numpy()
    dir_cal = fit_balanced_platt(
        dir_model.predict_proba(X_cal.loc[cal_decisive])[:, 1],
        cal_buy_y.loc[cal_decisive].to_numpy(),
    )

    def predict_probs(frame):
        if not len(frame):
            return np.array([]), np.array([])
        p_move = P.calibrate(move_model.predict_proba(frame)[:, 1], move_cal)
        p_dir = P.calibrate(dir_model.predict_proba(frame)[:, 1], dir_cal)
        return p_move * p_dir, p_move * (1.0 - p_dir)

    fitted = {
        "BUY": {"model": dir_model, "calibration": dir_cal},
        "SELL": {"model": dir_model, "calibration": dir_cal},
        "MOVE": {"model": move_model, "calibration": move_cal},
        "architecture": "decomposed_move_dir",
    }
    cal_buy, cal_sell = predict_probs(X_cal)
    validation_probabilities = predict_probs(validation[features]) if tune else None

    buy_threshold, sell_threshold = a.buy_threshold, a.sell_threshold
    min_margin = a.min_probability_margin
    threshold_report = {"mode": "fixed", "status": "fixed", "min_margin": float(min_margin)}
    if tune:
        selection_rows = validation[["decision_ts", "symbol", "entry_open"]].assign(
            realized=validation[f"raw_{horizon}"]
        )
        buy_threshold, sell_threshold, threshold_report = select_thresholds(
            selection_rows, *validation_probabilities, a, horizon
        )
        if "selected" in threshold_report:
            min_margin = threshold_report["selected"].get("min_margin", min_margin)

    # Only score the holdout after the policy for this horizon is frozen.
    buy, sell = predict_probs(test[features])

    def probability_report(p_buy, p_sell, buy_threshold, sell_threshold, margin):
        actions = M.signals(p_buy, p_sell, buy_threshold, sell_threshold, margin)
        return {
            "rows": int(len(p_buy)),
            "p_buy_quantiles": {str(q): float(np.quantile(p_buy, q)) for q in (0, .5, .9, .95, .99, 1)}
                if len(p_buy) else {},
            "p_sell_quantiles": {str(q): float(np.quantile(p_sell, q)) for q in (0, .5, .9, .95, .99, 1)}
                if len(p_sell) else {},
            "buy_above_threshold": int((p_buy >= buy_threshold).sum()),
            "sell_above_threshold": int((p_sell >= sell_threshold).sum()),
            "buy_actions_after_side_comparison": int((actions == 1).sum()),
            "sell_actions_after_side_comparison": int((actions == -1).sum()),
        }

    probability_diagnostics = {
        "buy_threshold": buy_threshold,
        "sell_threshold": sell_threshold,
        "min_margin": float(min_margin),
        "threshold_selection": threshold_report,
        "calibration": probability_report(cal_buy, cal_sell, buy_threshold, sell_threshold, min_margin),
        "holdout": probability_report(buy, sell, buy_threshold, sell_threshold, min_margin),
    }
    if tune:
        probability_diagnostics["validation"] = probability_report(
            *validation_probabilities, buy_threshold, sell_threshold, min_margin
        )
    scored = test[["decision_ts", "symbol", "entry_open", "session_exit_ts"]].copy()
    scored["side"] = M.signals(buy, sell, buy_threshold, sell_threshold, min_margin)
    scored["edge"] = np.abs(buy - sell)
    scored["p_buy"], scored["p_sell"] = buy, sell
    scored["realized"] = raw.loc[hold_mask]
    scored["r_excess"] = test["excess_" + horizon]
    if output is not None:
        scored.to_parquet(output / f"scores_{horizon}.parquet", index=False)
    selected = M.allocate(scored, M.HORIZONS[horizon], a.session_exit_time, a.max_concurrent_positions)
    if M.HORIZONS[horizon] is not None:
        selected["session_exit_ts"] = selected.decision_ts + M.HORIZONS[horizon] * M.BAR
    fitted["median_log_rupee_vol"] = median
    fitted["thresholds"] = P._finite_report({
        "buy": buy_threshold, "sell": sell_threshold, "min_margin": min_margin,
        "status": threshold_report["status"],
    })
    return fitted, selected, probability_diagnostics, None


def run(a):
    holdout = pd.date_range(a.holdout_start, a.holdout_end, tz=P.IST)
    holdout = holdout[[is_nse_trading_day(d.date()) for d in holdout]]
    if not len(holdout) or len(holdout) != a.holdout_sessions:
        raise ValueError(f"requested date interval contains {len(holdout)} scheduled sessions; expected {a.holdout_sessions}")
    table, features, info, audit = build_panel(a, holdout)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8]
    out = a.drive_root / "models/intraday_liquid_mis/candidates" / run_id
    out.mkdir(parents=True, exist_ok=False)

    def write(name, doc):
        (out / name).write_text(json.dumps(P._finite_report(doc), indent=2, allow_nan=False) + "\n")

    settings = {key: str(v) if isinstance(v, Path) else v for key, v in vars(a).items()}
    write("input_manifest.json", {"files": info["input_sha256"], "feature_sha256": info["feature_sha256"],
                                     "rows": len(table), "settings": settings})
    write("universe.json", {**settings, **info, "feature_contract": features})
    leakage = {"ok": False, "prefix_feature_checks": audit}
    counts = pd.Series(0, index=holdout)
    coverage = {"valid_exit_rows": 0, "total_rows": 0, "zero_coverage_session_count": len(holdout)}
    results = {}
    bundle = {"candidate_only": True, "features": features, "settings": settings, "horizons": {}}
    fallback = 0
    if not table.empty:
        day = table.decision_ts.dt.normalize()
        pre = pd.DatetimeIndex(day[day < holdout[0]].unique()).sort_values()
        hold = day.isin(holdout)
        observed = table.loc[hold]
        labels = observed.raw_session_exit.notna()
        counts = labels.groupby(day[hold]).sum().reindex(holdout, fill_value=0)
        coverage = {"valid_exit_rows": int(labels.sum()), "total_rows": len(observed),
                    "zero_coverage_session_count": int(counts.eq(0).sum())}
        fallback = len(observed.loc[observed.exit_fallback & labels, ["symbol", "session_exit_ts"]].drop_duplicates())
        validation_sessions = a.threshold_validation_sessions if a.threshold_mode == "validation" else 0
        reserved_sessions = a.calibration_sessions + validation_sessions
        if len(pre) > reserved_sessions:
            cal_start = pre[-reserved_sessions]
            validation_start = pre[-validation_sessions] if validation_sessions else holdout[0]
            train = day < cal_start
            cal = (day >= cal_start) & (day < validation_start)
            validation = (day >= validation_start) & (day < holdout[0])
            leakage.update(train_end=str(day[train].max().date()), calibration_start=str(cal_start.date()),
                           calibration_end=str(day[cal].max().date()), holdout_start=str(holdout[0].date()))
            leakage["ok"] = bool(audit and all(audit.values()) and
                                 day[train].max() < day[cal].min() <= day[cal].max() < validation_start)
            if validation_sessions:
                validation_end = day[validation].max()
                leakage.update(threshold_validation_start=str(validation_start.date()),
                               threshold_validation_end=str(validation_end.date()))
                leakage["ok"] = bool(leakage["ok"] and validation_start <= validation_end < holdout[0])
            dates = pd.DatetimeIndex(day.unique()).sort_values().get_indexer(day)
            for horizon in M.HORIZONS:
                model, trades, probability_diagnostics, reason = fit_horizon(
                    table, features, a, horizon, train, cal, validation, hold, dates, output=out
                )
                if reason:
                    results[horizon] = {"unavailable": reason}
                    continue
                bundle["horizons"][horizon] = model
                results[horizon] = M.trade_metrics(trades)
                results[horizon]["probability_diagnostics"] = probability_diagnostics
                trades.to_parquet(out / f"trades_{horizon}.parquet", index=False)
                results[horizon]["advisory_only"] = horizon != "session_exit"
        else:
            results = {horizon: {"unavailable": f"need more than {reserved_sessions} pre-holdout sessions "
                                               "for training and validation"}
                       for horizon in M.HORIZONS}
    metrics = results.get("session_exit", {})
    if "net_bps_35" not in metrics:
        empty = pd.DataFrame({"decision_ts": pd.Series([], dtype=f"datetime64[ns, {P.IST}]"),
                              "symbol": [], "side": [], "realized": []})
        metrics = M.trade_metrics(empty)
    verdict = M.liquid_verdict(metrics, coverage, leakage, a.universe_mode)
    verdict["live_approved"] = False
    if fallback:
        verdict["checks"]["exact_exit"] = False
        verdict["verdict"] = "FAIL"
    coverage["valid_exit_rows_by_session"] = {str(d.date()): int(n) for d, n in counts.items()}
    write("summary.json", {**settings, **info, "exit_bar_fallback_count": fallback,
                           "exit_label_coverage": coverage, "cost_bps_grid": M.COST_GRID,
                           "leakage": leakage, "horizons": results, "verdict": verdict["verdict"]})
    if bundle["horizons"]:
        joblib.dump(bundle, out / "candidate.joblib")
    write("verdict.json", verdict)
    print(f'{verdict["verdict"]}  {out}', flush=True)
    return out


if __name__ == "__main__":
    run(parse_args())
