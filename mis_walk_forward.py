"""Predeclared MIS research replay. No order, registry, promotion or deployment path."""
from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

import intraday_liquid_mis as M
import mis_research_data as data
import train_intraday_liquid_mis as T

START, SPLIT, END = "2026-02-04", "2026-05-07", "2026-12-11"
BLOCK, SEED = 20, 41
SLOTS = (570, 585, 615, 690, 795)
PRIMARY = "A_unit"
BASE = [name for name in M.FEATURES if name != "minutes_to_close"]
REGIME = ["breadth", "market_trend"]
VIX = ["vix_level", "vix_change"]
PARAMS = dict(num_leaves=9, min_data_in_leaf=300, learning_rate=.06, lambda_l2=10.,
              max_bin=63, num_threads=2, deterministic=True, force_col_wise=True,
              seed=SEED, verbosity=-1)
ROUNDS = 24


def calendar():
    days = pd.date_range(START, END, tz=T.P.IST)
    days = days[[T.is_nse_trading_day(d.date()) for d in days]]
    if len(days) != 210 or str(days[60].date()) != SPLIT:
        raise ValueError("unexpected evaluation calendar")
    return days


def load_panel(root, execution_benchmark=None):
    src = root / "Kaggle_5m_Equity_Source"
    nifty = src / "NIFTY 50_5minute.csv"
    vx = src / "INDIA VIX_5minute.csv"
    args = T.parse_args(["--drive-root", str(root)] +
                        (["--nifty-open-csv", str(nifty)] if nifty.is_file() else []) +
                        (["--execution-benchmark", str(execution_benchmark)] if execution_benchmark else []))
    table, features, info, audit = T.build_panel(args, calendar()[60:], research=True)
    if table.empty or features != M.FEATURES or not audit or not all(audit.values()):
        raise ValueError("missing panel, feature mismatch or prefix failure")
    aux = [vx] if vx.is_file() else []
    before = data.fingerprint(aux, root)
    table = table.join(data.regime_features(table, vx if aux else None))
    if data.fingerprint(aux, root) != before:
        raise ValueError("VIX input changed during replay")
    info["input_sha256"].update(before)
    return table.sort_values(["decision_ts", "symbol"]).reset_index(drop=True), info, audit


def folds(table, days, block=BLOCK):
    ts = table.decision_ts
    if (not ts.is_monotonic_increasing or table.duplicated(["decision_ts", "symbol"]).any()
            or not table.liquid_mis_ok.all() or not days.is_monotonic_increasing or not days.is_unique):
        raise ValueError("invalid chronological liquid panel")
    dates = ts.dt.normalize()
    if not days.isin(dates.unique()).all():
        raise ValueError("missing scheduled evaluation session")
    if table.exit_fallback.any() or not (table.session_exit_ts == dates + pd.Timedelta(minutes=910)).all():
        raise ValueError("strict MIS replay requires exact 15:10 IST exit")
    if not ((ts < dates + pd.Timedelta(minutes=885)) & (ts >= dates + pd.Timedelta(minutes=560))).all():
        raise ValueError("decision outside MIS window")
    for i in range(0, len(days), block):
        test = days[i:i + block]
        cut = dates.searchsorted(test[0])
        end = dates.searchsorted(test[-1], side="right")
        if not cut or table.session_exit_ts.iloc[:cut].max() >= test[0] or not dates.iloc[cut:end].isin(test).all():
            raise ValueError("purge or calendar failure")
        yield cut, end


def shuffle_labels(y, stamps, symbols):
    """Randomly reassign whole symbol paths within each date, retaining the slot marginals."""
    # A single random ordering per date is restricted to the available symbols in each slot.
    key = pd.DataFrame(dict(date=stamps.dt.normalize(), symbol=symbols, stamp=stamps))
    groups = key.groupby(["date", "symbol"], observed=True, sort=False).ngroup()
    priority = np.random.default_rng(SEED).random(groups.max() + 1)[groups]
    order = np.lexsort((priority, stamps.array.asi8))
    return np.asarray(y)[order]


def weights(frame):
    days = frame.decision_ts.dt.normalize()
    n = frame.groupby([days, "symbol"], observed=True, sort=False).symbol.transform("size")
    w = 1. / n.to_numpy()
    return w / w.mean()


def meta_inputs(rows, score, sign):
    return np.column_stack((sign * score, rows.risk * 100, rows.minutes_to_mis_exit / 360.))


def meta_probability(history, test, score, sign):
    """Meta-labels use only the preceding block's out-of-fold primary predictions."""
    x = meta_inputs(history, history.B_scaled, sign)
    outcome = history["barrier_long" if sign == 1 else "barrier_short"].to_numpy()
    good = np.isfinite(x).all(axis=1) & np.isfinite(outcome)
    y = outcome[good] > .0035
    z = meta_inputs(test, score, sign)
    ok = np.isfinite(z).all(axis=1)
    pred = np.full(len(test), np.nan)
    if len(y) and y.any() and not y.all() and ok.any():
        model = LogisticRegression(C=1., max_iter=300).fit(x[good], y, sample_weight=weights(history.loc[good]))
        pred[ok] = model.predict_proba(z[ok])[:, 1]
    return pred


def score_block(train, test, history=None, *, warmup=False):
    import lightgbm as lgb

    if train.session_exit_ts.max() >= test.decision_ts.min().normalize():
        raise ValueError("training outcomes not yet observable")
    keep = ["decision_ts", "symbol", "entry_open", "raw_session_exit", "unit_excess",
            "excess_session_exit", "risk", "barrier_long", "barrier_short", "minutes_to_mis_exit",
            "raw_k1", "raw_k3", "raw_k6", *REGIME, *VIX]
    result = test[keep].copy()
    usable = np.isfinite(train.raw_session_exit)
    event = (910 - train.minutes_to_mis_exit).isin(SLOTS)
    event_test = (910 - test.minutes_to_mis_exit).isin(SLOTS)
    matched = np.isfinite(train.unit_excess)
    counts = {}

    def fit(mask, predict_mask, cols, arms):
        """Reuse training-only histogram bins across identical samples in one fold."""
        idx = np.flatnonzero(mask)
        subset = train.iloc[idx][["symbol", "decision_ts", "raw_session_exit", "unit_excess",
                                   "excess_session_exit", "risk"]]
        ts = subset.decision_ts
        rows = np.flatnonzero(predict_mask)
        for arm in arms:
            counts[arm] = dict(rows=len(idx), sessions=ts.dt.normalize().nunique(),
                               last=str(ts.max().date()) if len(idx) else None)
            result[arm] = np.nan
        if not len(rows) or not len(idx):
            return
        w = weights(subset)
        x = train[cols].to_numpy(dtype=np.float32)[idx]
        z = test[cols].to_numpy(dtype=np.float32)[rows]
        dataset = lgb.Dataset(x, weight=w, params=PARAMS, feature_name=cols)
        raw = subset.raw_session_exit.to_numpy()
        for arm in arms:
            obj = "huber"
            group = None
            target = raw * 100
            if arm in {"A_unit", "D_breadth", "D_vix", "C_slots", "null"}:
                target = subset.unit_excess.to_numpy() * 100
                if arm == "null":
                    target = shuffle_labels(target, ts, subset.symbol)
            elif arm == "A_beta":
                target = subset.excess_session_exit.to_numpy() * 100
            elif arm == "B_scaled":
                target = raw / subset.risk.to_numpy()
            elif arm == "B_rank":
                obj = "lambdarank"
                rank = subset.raw_session_exit.groupby(ts, sort=False).rank(pct=True)
                target = np.ceil(5 * rank).to_numpy() - 1
                group = ts.groupby(ts, sort=False).size().to_numpy()
            elif arm == "binary35":
                obj = "regression"
                buy, sell = M.hurdle_labels(raw, 35.)
                target = buy.astype(float) - sell.astype(float)
            elif arm != "A_raw":
                raise ValueError(arm)
            if not np.isfinite(target).all():
                raise ValueError("incomplete training target")
            dataset.set_label(target)
            if group is not None:  # The rank arm is always last for this Dataset.
                dataset.set_group(group)
            model = lgb.train(dict(PARAMS, objective=obj), dataset, num_boost_round=ROUNDS)
            result.loc[result.index[rows], arm] = model.predict(z, num_threads=2)

    all_test = np.ones(len(test), dtype=bool)
    risk = usable & np.isfinite(train.risk) & (train.risk > 0)
    fit(risk, all_test, BASE, ["B_scaled"])
    if warmup:
        return result, counts
    fit(usable, all_test, BASE, ["binary35", "A_raw", "B_rank"])
    fit(matched, all_test, BASE, ["A_unit", "null"])
    fit(np.isfinite(train.excess_session_exit), all_test, BASE, ["A_beta"])
    fit(matched & event, event_test, BASE, ["C_slots"])
    known = train[REGIME].notna().all(axis=1)
    live = test[REGIME].notna().all(axis=1)
    fit(matched & known, live, BASE + REGIME, ["D_breadth"])
    fit(matched & known & train[VIX].notna().all(axis=1), live & test[VIX].notna().all(axis=1),
        BASE + REGIME + VIX, ["D_vix"])
    if history is None or history.session_exit_ts.max() >= test.decision_ts.min().normalize():
        raise ValueError("missing or overlapping meta calibration")
    for sign, name in [(1, "long"), (-1, "short")]:
        result["meta_" + name] = meta_probability(history, test, result.B_scaled, sign)
    return result, counts


def replay(table, out):
    days = calendar()
    history = None
    records = []
    for i, (cut, end) in enumerate(folds(table, days)):
        train, test = table.iloc[:cut], table.iloc[cut:end]
        if history is None:
            dates = train.decision_ts.dt.normalize().unique()
            if len(dates) <= BLOCK:
                raise ValueError("no preceding meta training block")
            k = train.decision_ts.searchsorted(dates[-BLOCK])
            history, _ = score_block(train.iloc[:k], train.iloc[k:], warmup=True)
            history["session_exit_ts"] = train.iloc[k:].session_exit_ts
        print(f"Fold {i + 1} {cut} training rows, {end-cut} score rows", flush=True)
        scored, counts = score_block(train, test, history)
        scored["fold"] = i + 1
        scored["session_exit_ts"] = test.session_exit_ts
        records.append(dict(fold=i + 1, train_end=str(train.decision_ts.max().date()),
                            meta_start=str(history.decision_ts.min().date()),
                            start=str(test.decision_ts.min().date()), end=str(test.decision_ts.max().date()),
                            training=counts))
        scored.to_parquet(out / f"scores_{i + 1:02}.parquet", index=False)
        (out / "folds.json").write_text(json.dumps(records, indent=2, default=int))
        history = scored
    return records


def future_mutation(table, vix_path):
    """Erase future observations and unseen outcomes in memory, before the May split."""
    import mis_replay_metrics as metrics

    date = calendar()[0]
    boundary = date + pd.Timedelta(minutes=615)
    ts = table.decision_ts
    preceding = ts[ts < date].dt.normalize().unique()
    sample = table.loc[(ts >= preceding[-25]) & (ts < date + pd.Timedelta(days=1))].copy()
    future = sample.decision_ts > boundary
    observed = (sample.decision_ts >= date) & ~future

    def inspect(panel):
        M.add_ranks(panel)
        panel[REGIME + VIX] = data.regime_features(panel, vix_path)
        train, test = panel[panel.decision_ts < date], panel[panel.decision_ts >= date]
        ledger, _ = score_block(train, test, warmup=True)
        trades, _ = metrics.select(ledger, ledger.B_scaled, "B_scaled")
        return (panel.loc[observed, BASE + REGIME + VIX], ledger.loc[observed, "B_scaled"],
                trades.loc[trades.decision_ts <= boundary, ["decision_ts", "symbol", "side"]])

    original = inspect(sample.copy())
    sample.loc[future, BASE + ["bar_pressure"]] = np.nan
    for col in ["raw_session_exit", "unit_excess", "excess_session_exit", "barrier_long", "barrier_short"]:
        sample.loc[sample.decision_ts >= date, col] = np.nan
    changed = inspect(sample)
    checks = dict(zip(("features", "predictions", "positions"), (a.equals(b) and len(a) > 0
                                                                  for a, b in zip(original, changed))))
    if not all(checks.values()):
        raise ValueError(f"future mutation failed {checks}")
    return checks


def manifest(table, info, audit, mutations):
    from importlib.metadata import version
    import mis_replay_metrics as metrics

    src = Path(__file__).resolve().parent
    paths = [src / f"{name}.py" for name in (
        "mis_walk_forward", "mis_replay_metrics", "mis_research_data", "train_intraday_liquid_mis",
        "intraday_liquid_mis", "nifty_execution_archive", "features_5m", "assemble_native_5m_bars", "pretrain_pipeline",
        "nse_trading_calendar", "retrain_to_close_job", "backtest_5m_hydrate")]
    config = dict(primary=PRIMARY, arms=metrics.ARMS, costs=metrics.COSTS, start=START, split=SPLIT,
                  end=END, refit_sessions=BLOCK, event_minutes=SLOTS, params=PARAMS, rounds=ROUNDS,
                  execution="entry_lag_1bar", decision_cutoff="14:45 exclusive", exit="15:10",
                  universe="liquid_mis", min_adtv_cr=25, min_price=100, position_cap=4,
                  base=BASE, regime=REGIME, vix=VIX)
    return dict(config=config, feature_sha256=data.digest(BASE + REGIME + VIX),
                config_sha256=data.digest(config), source_sha256=data.fingerprint(paths, src),
                input_sha256=info["input_sha256"], rows=len(table), python=platform.python_version(),
                versions={p: version(p) for p in ("pandas", "numpy", "scikit-learn", "scipy", "lightgbm", "pyarrow")},
                prefix=audit, future_mutation=mutations, roster=info["mis_roster_source"])


def main():
    import mis_replay_metrics as metrics

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive-root", required=True, type=Path)
    parser.add_argument("--execution-benchmark", type=Path)
    parser.add_argument("--out", required=True, type=Path, help="New local candidate directory")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    table, info, audit = load_panel(args.drive_root, args.execution_benchmark)
    vx = args.drive_root / "Kaggle_5m_Equity_Source/INDIA VIX_5minute.csv"
    mutations = future_mutation(table, vx if vx.is_file() else None)
    metadata = manifest(table, info, audit, mutations)
    (args.out / "input_manifest.json").write_text(json.dumps(metadata, indent=2))
    replay(table, args.out)
    metrics.feature_ic(table, BASE, calendar(), SPLIT, args.out)
    del table
    result = metrics.summarize(args.out, calendar(), SPLIT, PRIMARY, audit, mutations)
    print(result["verdict"], args.out)


if __name__ == "__main__":
    main()
