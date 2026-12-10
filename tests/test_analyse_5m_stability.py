"""Stage 3 analysis: AUC binning, flip/lead math, and the full hydrate -> replay -> report path."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import analyse_5m_stability as A  # noqa: E402
import replay_5m_predictions as RP  # noqa: E402
from backtest_5m_fixtures import train_tiny_horizon_bundle, write_local_drive  # noqa: E402
from backtest_5m_hydrate import hydrate  # noqa: E402
from synth_intraday import make_synth  # noqa: E402


def test_binned_auc_matches_rank_auc():
    rng = np.random.default_rng(0)
    p = rng.uniform(0.2, 0.8, 20_000)
    y = (rng.uniform(size=len(p)) < p).astype(float)
    n_pos, n_neg = A._score_hist(p, y)
    assert A.binned_auc(n_pos, n_neg) == pytest.approx(roc_auc_score(y, p), abs=0.01)
    # a constant score carries no ordering
    flat = np.full(1000, 0.5)
    labels = np.r_[np.zeros(500), np.ones(500)]
    assert A.binned_auc(*A._score_hist(flat, labels)) == pytest.approx(0.5, abs=1e-9)


def test_horizon_label_and_position():
    k = pd.Series([1, 3, 6, 12])
    close = pd.Series([False, False, False, True])
    assert A.horizon_label(k, close).tolist() == ["k1", "k3", "k6", "close"]
    assert A.position_of(pd.Series(["BUY", "SELL", "HOLD", "buy"])).tolist() == [1.0, -1.0, 0.0, 1.0]


def test_stable_lead_minutes_and_buckets():
    signals = pd.Series(["HOLD", "BUY", "BUY", "BUY", "BUY"])
    minutes = pd.Series([60.0, 55.0, 50.0, 45.0, 40.0])
    assert A.stable_lead_minutes(signals, minutes) == 55.0
    assert A.stable_lead_minutes(pd.Series(["HOLD", "HOLD"]), pd.Series([10.0, 5.0])) == 10.0
    assert A.stable_lead_minutes(pd.Series([], dtype=object), pd.Series([], dtype=float)) != A.stable_lead_minutes(
        pd.Series([], dtype=object), pd.Series([], dtype=float)
    )  # NaN is not equal to itself
    assert A._lead_bucket(200) == "3h+" and A._lead_bucket(90) == "1-2h" and A._lead_bucket(10) == "<30m"
    assert A._lead_bucket(float("nan")) == "unknown"


def test_symbol_partials_joins_labels_and_measures_flips():
    symbol = "SYN00"
    day = pd.Timestamp("2026-01-05", tz="Asia/Kolkata")
    slots = pd.date_range(day + pd.Timedelta(minutes=560), periods=4, freq="5min")  # 09:20 .. 09:35
    target = day + pd.Timedelta(minutes=930)                                       # 15:30
    ledger = pd.DataFrame(
        {
            "decision_ts": slots,
            "symbol": symbol,
            "anchor_index": [1, 2, 3, 4],
            "target_ts": [target] * 4,
            "horizon_minutes": [370, 365, 360, 355],
            "k_steps": [74, 73, 72, 71],
            "is_close": [True] * 4,
            "is_open": [False] * 4,
            "p_up": [0.55, 0.62, 0.58, 0.61],
            "exp_return": [0.001, 0.002, 0.0015, 0.0021],
            "z_hat": [0.1, 0.2, 0.1, 0.3],
            "signal": ["HOLD", "BUY", "HOLD", "BUY"],
            "signal_raw": ["HOLD", "BUY", "HOLD", "BUY"],
            "policy_active": True,
            "reference_close": [100.0] * 4,
            "target_price": [100.1, 100.2, 100.15, 100.21],
            "feature_coverage": [1.0] * 4,
            "minutes_to_close": [370, 365, 360, 355],
            "bundle_sha256": "x",
            "bundle_version": "v",
            "feature_warmup": 0,
            "bar_completed": True,
            "row_hash": np.arange(4, dtype="uint64"),
        }
    )
    closes = pd.Series([101.0], index=pd.DatetimeIndex([target]))
    part = A.symbol_partials(ledger, closes, holdout_sessions={day.strftime("%Y-%m-%d")})

    assert part["quality"]["rows"] == 4 and part["quality"]["labelled"] == 4
    close = next(row for row in part["stats"] if row["horizon"] == "close" and row["split"] == "all")
    assert close["n"] == 4 and close["n_up"] == 4                       # +1% realised every time
    flips = part["flips"]
    gated = flips[flips["variant"] == "gated"]
    assert gated["transitions"].iloc[0] == 3
    # HOLD->BUY, BUY->HOLD, HOLD->BUY: every transition flips
    assert gated["count"].sum() == 3 and gated["from"].ne(gated["to"]).all()
    equity = part["equity"]
    assert int(equity.loc[equity["variant"] == "gated", "trades"].sum()) == 2  # two BUY decisions
    lead = part["lead"].iloc[0]
    assert lead["final_signal"] == "BUY" and lead["lead_minutes"] == 355  # last change is the 09:35 slot


def _close_ledger(symbol: str, day: pd.Timestamp, p_values: list[float]) -> tuple[pd.DataFrame, pd.Series]:
    """Minimal close-horizon ledger for one symbol on one session, plus its target closes."""
    n = len(p_values)
    slots = pd.date_range(day + pd.Timedelta(minutes=560), periods=n, freq="5min")
    target = day + pd.Timedelta(minutes=930)
    ledger = pd.DataFrame(
        {
            "decision_ts": slots,
            "symbol": symbol,
            "anchor_index": np.arange(1, n + 1, dtype="int16"),
            "target_ts": [target] * n,
            "horizon_minutes": np.full(n, 370, dtype="int16"),
            "k_steps": np.full(n, 74, dtype="int16"),
            "is_close": [True] * n,
            "is_open": [False] * n,
            "p_up": p_values,
            "exp_return": np.full(n, 0.001),
            "z_hat": np.zeros(n),
            "signal": ["HOLD"] * n,
            "signal_raw": ["HOLD"] * n,
            "policy_active": True,
            "reference_close": [100.0] * n,
            "target_price": [100.1] * n,
            "feature_coverage": [1.0] * n,
            "minutes_to_close": np.arange(370, 370 - n, -1),
            "bundle_sha256": "x",
            "bundle_version": "v",
            "feature_warmup": 0,
            "bar_completed": True,
            "row_hash": np.arange(n, dtype="uint64"),
        }
    )
    closes = pd.Series([101.0], index=pd.DatetimeIndex([target]))
    return ledger, closes


def test_universe_splits_stable_and_late_listed_symbols():
    """Late-listed names stay in the report but not in the stable sensitivity split."""
    day = pd.Timestamp("2026-01-05", tz="Asia/Kolkata")
    stamp = day.strftime("%Y-%m-%d")
    a, ca = _close_ledger("AAA", day, [0.62, 0.62])
    b, cb = _close_ledger("BBB", day, [0.62, 0.62])
    for frame in (a, b):
        frame["signal"] = "BUY"
        frame["signal_raw"] = "BUY"

    pa = A.symbol_partials(a, ca, holdout_sessions={stamp}, stable=True)
    pb = A.symbol_partials(b, cb, holdout_sessions={stamp}, stable=False)
    assert pa["equity"]["stable"].all()
    assert not pb["equity"]["stable"].any()
    assert any(r["split"] == "holdout_stable" for r in pa["stats"])
    assert not any(r["split"] == "holdout_stable" for r in pb["stats"])

    combined = A.combine([pa, pb])
    summary = A.summarise(combined, holdout=1, cost_bps=30.0, window_first=stamp)

    assert summary["universe"]["symbols"] == 2
    assert summary["universe"]["stable_symbols"] == 1
    assert summary["universe"]["late_listed_symbols"] == ["BBB"]
    assert summary["universe"]["holdout_close_rows_stable_share"] == pytest.approx(0.5)
    assert summary["by_horizon"]["close"]["holdout_stable_rows"] == 2
    assert summary["pnl"]["gated"]["close"]["trades"] == 4
    assert summary["pnl_stable"]["gated"]["close"]["trades"] == 2


def test_decision_level_aggregates_use_the_holdout_only():
    """P&L, flips and lead time must not include sessions the frozen bundle trained on."""
    day1 = pd.Timestamp("2026-01-05", tz="Asia/Kolkata")
    day2 = pd.Timestamp("2026-01-06", tz="Asia/Kolkata")
    first, first_closes = _close_ledger("AAA", day1, [0.62, 0.62])
    second, second_closes = _close_ledger("AAA", day2, [0.62, 0.62])
    for frame in (first, second):
        frame["signal"] = "BUY"
        frame["signal_raw"] = "BUY"
    ledger = pd.concat([first, second], ignore_index=True)
    closes = pd.concat([first_closes, second_closes])

    part = A.symbol_partials(
        ledger, closes, holdout_sessions={day2.strftime("%Y-%m-%d")}
    )

    equity = part["equity"]
    assert set(equity["session"]) == {day2.strftime("%Y-%m-%d")}
    gated = equity[equity["variant"] == "gated"]
    assert int(gated["trades"].sum()) == 2
    assert part["flips"]["transitions"].iloc[0] == 1  # only the holdout adjacent pair
    assert set(part["lead"]["session"]) == {day2.strftime("%Y-%m-%d")}
    assert part["quality"]["rows"] == 4  # quality still covers the whole window


def test_flip_summary_weights_symbols_instead_of_taking_the_first():
    """A 3-slot symbol must not outweigh a 2-slot one just because it sorted first."""
    day = pd.Timestamp("2026-01-05", tz="Asia/Kolkata")
    session = {day.strftime("%Y-%m-%d")}
    a_ledger, a_closes = _close_ledger("AAA", day, [0.55, 0.60, 0.62])   # |delta_p| = .05, .02 ; no sign flip
    b_ledger, b_closes = _close_ledger("BBB", day, [0.45, 0.55])         # |delta_p| = .10       ; one sign flip

    combined = A.combine([
        A.symbol_partials(a_ledger, a_closes, holdout_sessions=session),
        A.symbol_partials(b_ledger, b_closes, holdout_sessions=session),
    ])
    summary = A.summarise(combined, holdout=1, cost_bps=30)

    close = summary["flip"]["close"]["gated"]
    assert close["transitions"] == 3                     # 2 pairs from AAA + 1 from BBB
    assert close["direction_flip_rate"] == pytest.approx(1 / 3)
    assert close["mean_abs_delta_p"] == pytest.approx((0.05 + 0.02 + 0.10) / 3)


def test_full_report_on_synthetic_ledger(tmp_path):
    bars, market = make_synth(n_sessions=60, n_symbols=3, seed=17)
    drive = tmp_path / "drive"
    info = write_local_drive(drive, bars, market)
    work = tmp_path / "work"
    bundle = tmp_path / "candidate_bundle.joblib"
    train_tiny_horizon_bundle(bars, market, bundle)

    hydrate(work, drive_root=drive, sessions=60)
    RP.replay(work, bundle, sessions=60)
    result = A.analyse(work, holdout_sessions=12, cost_bps=30.0)

    out = Path(result["out_dir"])
    for name in ("summary.json", "verdict.json", "calibration.parquet", "flip_matrix.parquet",
                 "lead_time.parquet", "equity.parquet"):
        assert (out / name).is_file(), name

    summary = json.loads((out / "summary.json").read_text())
    verdict = json.loads((out / "verdict.json").read_text())
    assert summary["sessions"]["count"] == info["sessions"]
    assert summary["symbols"]["analysed"] == len(info["symbols"])
    assert summary["quality"]["rows"] > 0 and summary["quality"]["labelled"] > 0
    close = summary["by_horizon"]["close"]
    assert np.isfinite(close["holdout_auc"])
    assert 0.0 <= close["holdout_auc"] <= 1.0
    assert summary["pnl"]  # at least one signal variant produced trades
    assert verdict["verdict"] in {"PASS", "FAIL"}
    assert set(verdict["checks"]) == {
        "holdout_rows_sufficient", "auc_close_above_chance",
        "net_positive_after_40bps", "flip_rate_close_within_budget", "coverage_ok",
    }
    assert (out / "flip_matrix.parquet").stat().st_size > 0
