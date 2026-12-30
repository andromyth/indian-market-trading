"""CPU-only expanding-window G fitting and delayed, paired promotion."""
from __future__ import annotations

import argparse
from datetime import date, timedelta
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

import swing_v3_1_i as swing
from all_nse_delivery_model import DRIVE_MODEL_ROOT, SWING_V3_1_DRIVE_DIR, _drive_download
from delivery_swing_engine import apply_liquidity_and_circuit_filter
from nse_corporate_actions_layer import adjust_swing_history, fetch_all_nse_corporate_actions
from persistent_store import GoogleDriveStore, download_drive_file_with_retry

PERIOD = 10
EXIT_LAG = 11  # next open, then ten full trading sessions
CUTOVER = date(2026, 10, 1)
COLUMNS = ["symbol", "date", "open", "high", "low", "close", "volume", "delivery_pct", "delivery_qty"]


def initial_registry():
    model = swing.initial_g()
    return {"active": {"effective": model["first_signal"], "model": model},
            "last_fit": model["last_exit"], "pending": [], "previous": None}


def plan(registry, sessions):
    """Count actual NSE sessions. Repeated overnight jobs must not add observations."""
    last = registry["last_fit"]
    train = sum(d > last for d in sessions) >= PERIOD
    ready = [m for m in registry["pending"]
             if sum(d > m["last_exit"] for d in sessions) >= PERIOD + EXIT_LAG]
    return train, ready


def read_bars(path, historical):
    cols = COLUMNS + ["isin" if historical else "ISIN"]
    df = pd.read_parquet(path, columns=cols).rename(columns={"ISIN": "isin"})
    df["date"] = pd.to_datetime(df.date).dt.tz_localize(None).dt.normalize()
    if historical:
        df = df.loc[df.date.between("2026-01-01", "2026-09-30")].copy()
    return df


def load_panel(store, sessions, tmp, training):
    """Use the same 48 research shards and post-September daily PIT sources."""
    from backfill_missing_delivery_pit_snapshots import _resolve_folder
    frames = []
    local = tmp / "input.parquet"

    def get(file_id, name, historical):
        download_drive_file_with_retry(store.service, file_id, local, name)
        return read_bars(local, historical)

    if training:
        folder = _resolve_folder(store, f"{DRIVE_MODEL_ROOT}/panel_shards")
        files = {f["name"]: f["id"] for f in store.list_folder(folder)}
        for i in range(1, 49):
            name = f"panel_part_{i:05d}.parquet"
            frames.append(get(files[name], name, True))
    folder = _resolve_folder(store, "features/daily")
    daily = sorted(store.list_folder(folder), key=lambda f: (f.get("modifiedTime", ""), f["id"]))
    files = {f["name"]: f["id"] for f in daily if int(f.get("size", 0) or 0)}
    for day in sessions:
        name = f"DELIVERY_PIT_FEATURES_{day}.parquet"
        df = get(files[name], name, False)
        if df.empty or not df.date.eq(pd.Timestamp(day)).all():
            raise ValueError(f"Invalid session in {name}")
        frames.append(df)
    panel = pd.concat(frames, ignore_index=True).sort_values(["date", "symbol"]).reset_index(drop=True)
    actions = fetch_all_nse_corporate_actions(panel.date.min().date(), panel.date.max().date())
    if actions.empty:
        raise ValueError("Missing NSE action history")
    return adjusted_panel(panel, actions)


def adjusted_panel(panel, actions):
    for k in COLUMNS[2:]:
        panel[k] = pd.to_numeric(panel[k], errors="coerce").astype(float)
    coverage = panel.groupby("date").delivery_pct.count()
    if coverage.empty or coverage.min() < 100:
        raise ValueError("Insufficient observed delivery data for G")
    panel = adjust_swing_history(panel, actions)
    panel = apply_liquidity_and_circuit_filter(panel)
    if "ca_review" in panel:
        panel["is_tradable_swing"] &= ~panel.ca_review.fillna(True)
    return panel


def dataset(panel):
    grids = swing._grids(panel)
    _, o, _, _, cl, adv, delivery, _, _ = grids
    features, _ = swing._g_features(*grids)
    valid = panel.pivot(index="date", columns="symbol", values="is_tradable_swing").eq(True)
    valid &= delivery.notna() & adv.notna()
    gap = (100 * (panel.pivot(index="date", columns="symbol", values="open").shift(-1) / cl - 1)).round(8)
    allowed = valid & gap.gt(-4) & gap.lt(6)
    returns = {h: (o.shift(-1-h) / o.shift(-1) - 1) * 100 for h in (5, 10)}
    target = sum(y.sub(y.where(allowed).median(axis=1), axis=0).clip(-12, 12)
                 for y in returns.values()) / 2
    return features, valid, allowed, returns, target


def _node(n):
    if n["is_leaf"]:
        return float(n["value"])
    # sklearn uses +inf for a missing-vs-finite split. Inputs are float32.
    return [int(n["feature_idx"]), min(float(n["num_threshold"]), 1e100),
            int(n["missing_go_to_left"]), int(n["left"]), int(n["right"])]


def fit(data):
    features, _, allowed, _, target = data
    columns = swing.initial_g()["features"]
    if list(features) != columns:
        raise ValueError("G training and inference schemas differ")
    mask = (allowed & np.isfinite(target)).to_numpy(copy=True)
    mask[:20] = False
    mask[-EXIT_LAG:] = False
    if len(target) < 60 or mask.sum() < 10000 or not mask[-EXIT_LAG-1].any():
        raise ValueError("Insufficient mature G training data")
    X = swing.g_matrix(features, columns, slice(None))[mask]
    y = target.to_numpy()[mask]
    estimator = HistGradientBoostingRegressor(
        max_iter=70, max_leaf_nodes=11, min_samples_leaf=350, l2_regularization=15,
        learning_rate=.065, early_stopping=False, random_state=17)
    estimator.fit(X, y)
    end = target.index[-1].date()
    model = dict(first_signal=(end + timedelta(days=1)).isoformat(), last_exit=end.isoformat(),
                 last_training_signal=target.index[-EXIT_LAG-1].date().isoformat(),
                 rows=len(y), features=columns, bias=float(estimator._baseline_prediction.item()),
                 trees=[[_node(n) for n in tree[0].nodes] for tree in estimator._predictors])
    # Exercise the exact portable JSON representation used by the morning runner.
    model = json.loads(json.dumps(model, allow_nan=False))
    probe = np.vstack([X[::max(len(X)//2048, 1)], np.full((1, len(columns)), np.nan)])
    np.testing.assert_allclose(swing.predict_matrix(model, probe), estimator.predict(probe),
                               rtol=0, atol=1e-10)
    return model


def evaluate(data, model, dates, blends):
    """Replay the G basket on identical preselected holdout dates, starting with no carry."""
    features, valid, allowed, returns, target = data
    if len(dates) != PERIOD or dates[0] <= model["last_exit"]:
        raise ValueError("Holdout overlaps G training or has the wrong length")
    idx = target.index.get_indexer(pd.to_datetime(dates))
    if (idx < 0).any() or idx[-1] + EXIT_LAG >= len(target) or not (np.diff(idx) == 1).all():
        raise ValueError("Incomplete G validation window")
    sectors = pd.read_csv(swing.DATA / "sectors.csv", index_col="symbol", keep_default_na=False).sector
    sectors = sectors.reindex(target.columns).fillna("Unknown")
    previous = []
    results = []
    for day, i in zip(dates, idx):
        X = swing.g_matrix(features, model["features"], i)
        predictions = pd.Series(swing.predict_matrix(model, X), index=target.columns)
        adjustment = swing.g_adjustment(
            predictions, features["dn20"].iloc[i], features["range"].iloc[i-4:i+1].mean().where(
                features["range"].iloc[i-4:i+1].count() >= 4),
            features["adv"].iloc[i], valid.iloc[i], previous)
        blend = blends[day].reindex(target.columns)
        if blend[valid.iloc[i]].isna().mean() > .05:
            raise ValueError(f"Incomplete base scores on {day}")
        score = blend[allowed.iloc[i] & np.isfinite(blend)]
        # Pick before looking at future exits. Missing outcomes invalidate the comparison.
        previous = swing.g_top20(score, adjustment, sectors)
        net = [returns[h].iloc[i].loc[previous].to_numpy() - .30 for h in (5, 10)]
        if len(previous) != 20 or not np.isfinite(net).all():
            raise ValueError(f"Missing G basket outcomes for {day}")
        observed = target.iloc[i].loc[score.index].dropna()
        ic = predictions.loc[observed.index].rank().corr(observed.rank())
        if len(observed) < 100 or not np.isfinite(ic):
            raise ValueError(f"Insufficient G validation coverage for {day}")
        results.append([net[0].mean(), net[1].mean(), ic])
    r5, r10, ic = np.mean(results, axis=0).tolist()
    return dict(net5_pct=r5, net10_pct=r10, mean_net_pct=(r5 + r10) / 2, rank_ic=ic)


def better(candidate, active):
    return (candidate["mean_net_pct"] > active["mean_net_pct"]
            and candidate["rank_ic"] > active["rank_ic"])


def review(registry, model, data, sessions, day, tmp):
    dates = [d for d in sessions if d > model["last_exit"]][:PERIOD]
    report = dict(candidate_exit=model["last_exit"], first=dates[0], last=dates[-1],
                  active_exit=registry["active"]["model"]["last_exit"])
    blends = {}
    for dt in dates:
        name = f"SWING_V3_1_REBUILD_{dt}.parquet"
        try:
            _drive_download(f"{SWING_V3_1_DRIVE_DIR}/rebuilds/{name}", tmp / name)
        except FileNotFoundError:
            return dict(report, decision="KEEP", reason=f"Missing dated base scores for {dt}")
        df = pd.read_parquet(tmp / name)
        if df.empty or not df.session_date.eq(dt).all() or not df.model_version.eq("v3.1_xgb_gpu").all():
            return dict(report, decision="KEEP", reason=f"Wrong score revision for {dt}")
        blends[dt] = df.set_index("symbol", verify_integrity=True).blend_score
    try:
        report["active"] = evaluate(data, registry["active"]["model"], dates, blends)
        report["candidate"] = evaluate(data, model, dates, blends)
    except ValueError as exc:
        return dict(report, decision="KEEP", reason=str(exc))
    if not better(report["candidate"], report["active"]):
        return dict(report, decision="KEEP", reason="Both metrics must strictly improve")
    registry["previous"] = registry["active"]
    registry["active"] = dict(effective=day, model=model)
    return dict(report, decision="PROMOTE")


def save(store, tmp, registry, report):
    """Publish one complete registry last. No separate live pointer can get ahead of it."""
    path = tmp / swing.G_REGISTRY
    registry["report"] = report
    path.write_text(json.dumps(registry, allow_nan=False, separators=(",", ":")))
    for remote in (f"g_history/{report['day']}_{report['operation']}.json", path.name):
        result = store.upload_or_update(path, f"{SWING_V3_1_DRIVE_DIR}/{remote}", mime_type="application/json")
        if result.get("status") != "OK" or int(result.get("size", -1)) != path.stat().st_size:
            raise RuntimeError(f"G registry upload not confirmed for {remote}")


def run(store, tmp, day, rollback=False):
    path = tmp / swing.G_REGISTRY
    try:
        _drive_download(f"{SWING_V3_1_DRIVE_DIR}/{path.name}", path)
        registry = json.loads(path.read_text())
    except FileNotFoundError:
        registry = initial_registry()
    if rollback:
        if not registry["previous"]:
            raise ValueError("No previously promoted release to restore")
        registry["active"] = registry["previous"]
        registry["previous"] = None
        registry["pending"] = []
        report = dict(day=day, operation="rollback", restored_exit=registry["active"]["model"]["last_exit"])
        save(store, tmp, registry, report)
        return report

    if day < registry["last_fit"] or day < registry["active"]["effective"]:
        return dict(day=day, operation="skip", reason="Historical run")
    # Avoid walking the full Drive EOD archive during routine overnight retries.
    from backfill_missing_delivery_pit_snapshots import PIT_RE, _resolve_folder, load_drive_inventory
    folder = _resolve_folder(store, "features/daily")
    files = store.list_folder(folder)
    pit = sorted({m[1] for f in files
                  if (m := PIT_RE.fullmatch(f["name"]))
                  and CUTOVER.isoformat() <= m[1] <= day and date.fromisoformat(m[1]).weekday() < 5})
    if not pit or pit[-1] != day:
        raise ValueError(f"Missing target PIT snapshot {day}")
    train, ready = plan(registry, pit)
    if not train and not ready:
        return dict(day=day, operation="skip", last_fit=registry["last_fit"],
                    sessions_since_fit=sum(d > registry["last_fit"] for d in pit),
                    awaiting_validation=len(registry["pending"]))

    inventory = load_drive_inventory(store)
    sessions = sorted(d.isoformat() for d in inventory["eod"]
                      if CUTOVER <= d <= date.fromisoformat(day) and d.weekday() < 5)
    if sessions != pit:
        raise ValueError(f"EOD and PIT dates disagree: {sorted(set(pit) ^ set(sessions))}")
    start = 0
    if not train:
        start = max(0, sessions.index(ready[0]["last_exit"]) - 70)
    needed = sessions[start:]
    panel = load_panel(store, needed, tmp, train)
    data = dataset(panel)
    report = dict(day=day, operation="fit" if train else "review", comparisons=[])
    for model in ready:
        result = review(registry, model, data, sessions, day, tmp)
        report["comparisons"].append(result)
        registry["pending"].remove(model)
    if train:
        candidate = fit(data)
        if candidate["last_exit"] != day:
            raise ValueError("Unexpected G cutoff")
        registry["pending"].append(candidate)
        registry["last_fit"] = day
        report.update(training_rows=candidate["rows"], last_training_signal=candidate["last_training_signal"])
    report.update(active_exit=registry["active"]["model"]["last_exit"], awaiting_validation=len(registry["pending"]))
    save(store, tmp, registry, report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--as-of", type=date.fromisoformat)
    group.add_argument("--rollback", action="store_true")
    args = parser.parse_args()
    day = args.as_of or pd.Timestamp.now(tz="Asia/Kolkata").date()
    with TemporaryDirectory() as directory:
        print(json.dumps(run(GoogleDriveStore(), Path(directory), day.isoformat(), args.rollback), indent=2))
