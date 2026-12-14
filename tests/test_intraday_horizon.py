"""Tests for the multi-horizon (one forecast per future slot) model: labels, horizon features, curve smoothing, and the table.

Synthetic data only (tests/synth_intraday.py): these prove mechanics, not market accuracy."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import features_5m_v2 as F2  # noqa: E402
import pretrain_pipeline as P  # noqa: E402
import session_table_v2 as T  # noqa: E402
import slot_curve  # noqa: E402
from synth_intraday import make_synth  # noqa: E402


def test_horizon_heads_learn_opposite_directions_for_the_same_anchor():
    impulse = np.tile(np.linspace(-1, 1, 40), 3)
    steps = np.repeat([1, 4, 75], 40)
    target = impulse * np.repeat([1, -1, -1], 40)
    X = pd.DataFrame({"impulse": impulse, "k_steps": steps, "exp_move_h": 0.01})
    model = P.fit_models(X, (target > 0).astype(int), target * 0.01, np.ones(len(X)),
                         seed=1, zt=target, scale_col="exp_move_h")
    anchor = pd.DataFrame({"impulse": [1] * 3, "k_steps": [75, 1, 4], "exp_move_h": [0.01] * 3})
    _, expected, _ = P.predict_components(model, anchor)
    assert np.sign(expected).tolist() == [-1, 1, -1]


def test_horizon_advice_and_execution_use_independent_gates():
    model = {"gate": "PASS", "calibration": {"advisory_neutral_p": 0.47},
             "thresholds": {"by_horizon": {1: {"buy_p": 0.60, "sell_p": 0.40, "min_edge": 0.0011}}}}
    neutral = T.horizon_signal(model, 0.47, 0.0, 15, execution_allowed=True)
    sub_cost = T.horizon_signal(model, 0.65, 0.002, 15, execution_allowed=True)
    approved = T.horizon_signal(model, 0.65, 0.005, 15, execution_allowed=True)
    blocked = T.horizon_signal(model, 0.65, 0.005, 15, execution_allowed=False)
    no_policy = T.horizon_signal(model, 0.65, 0.005, 20, execution_allowed=True)
    assert neutral["advisory_probability_up"] == 0.5
    assert (sub_cost["advisory_signal"], sub_cost["signal"], sub_cost["execution_gate"]) == (
        "BUY", "HOLD", "INSUFFICIENT_EDGE_FOR_COST")
    assert approved["signal"] == "BUY"
    assert blocked["execution_gate"] == "GATE_FAIL"
    assert no_policy["signal"] == "HOLD"


def test_horizon_labels_match_raw_bars_including_open_rows():
    bars, mkt = make_synth(n_sessions=30, n_symbols=2, seed=4)
    ub, _ = P.unify_bars(bars, None, stamp="close")
    h = F2.build_horizon_table_5m_v2(ub, mkt, None, None, [], True, 3, 0, True, 3, 100_000)
    by = {s: g.set_index("Timestamp").sort_index() for s, g in ub.groupby("symbol")}
    rng = np.random.default_rng(1)
    seen_open = 0
    for i in rng.choice(len(h), 300, replace=False):
        r = h.iloc[i]
        x = by[r.symbol]
        ts = pd.Timestamp(r.decision_ts)
        target = ts + pd.Timedelta(minutes=float(r.horizon_min))
        if ts.hour * 60 + ts.minute == 555:
            p0 = float(x[x.index.floor("D") == ts.floor("D")].iloc[0]["Open"])
            seen_open += 1
        else:
            p0 = float(x.loc[ts, "Close"])
        assert float(x.loc[target, "Close"]) / p0 - 1 == pytest.approx(float(r.fr_slot), abs=1e-6)
    assert seen_open > 0
    assert (h.loc[h.is_close_slot == 1, "slot_minutes_to_close"] == 0).all()


def test_every_decision_row_carries_the_close_as_one_target():
    bars, mkt = make_synth(n_sessions=20, n_symbols=1, seed=2)
    ub, _ = P.unify_bars(bars, None, stamp="close")
    h = F2.build_horizon_table_5m_v2(ub, mkt, None, None, [], True, 3, 0, True, 3, 100_000)
    per_row = h.groupby("decision_ts")["is_close_slot"].max()
    assert (per_row == 1).all()


def test_sample_horizons_stay_in_range_and_include_the_close():
    left = np.array([1, 2, 10, 75, 74])
    ks = F2.sample_horizons(left, 4, np.random.default_rng(0))
    assert (ks[:, 0] == left).all() and (ks >= 1).all() and (ks <= left[:, None]).all()


def test_horizon_columns_scale_with_sqrt_of_steps():
    base = pd.DataFrame({"minutes_to_close": [200.0, 200.0], "exp_move_to_close": [0.02, 0.02]})
    hz = F2.horizon_columns(base, np.array([10, 40]))
    assert hz["exp_move_h"].iloc[1] / hz["exp_move_h"].iloc[0] == pytest.approx(2.0)
    assert hz["slot_minutes_to_close"].tolist() == [150.0, 0.0] and hz["is_close_slot"].tolist() == [0.0, 1.0]


def test_smoothing_reduces_roughness_and_never_touches_the_close():
    rng = np.random.default_rng(3)
    v = np.cumsum(rng.normal(0, 0.1, 60)) + rng.normal(0, 0.3, 60)
    s = slot_curve._smooth(v, len(v) - 1)
    assert s[-1] == v[-1]
    assert np.abs(np.diff(s[:-1])).mean() < np.abs(np.diff(v[:-1])).mean()


def _curve(day, origin, left):
    slots = [origin + pd.Timedelta(minutes=5 * k) for k in range(1, left + 1)]
    return pd.DataFrame({"k": range(1, left + 1), "minutes_ahead": [5 * k for k in range(1, left + 1)],
                         "p_up": np.linspace(0.51, 0.56, left), "exp_return": np.linspace(0.0002, 0.003, left),
                         "target_price": 300 * (1 + np.linspace(0.0002, 0.003, left)), "z_hat": 0.1}, index=slots)


def test_build_records_gives_each_future_slot_its_own_forecast_and_the_close():
    day = pd.Timestamp("2026-12-01", tz="Asia/Kolkata")
    slots = T.grid_slots(day)
    now = day + pd.Timedelta(hours=14, minutes=30)
    closes = pd.Series({s: 300.0 for s in slots if 560 <= s.hour * 60 + s.minute <= 14 * 60 + 30})
    curve = _curve(day, now, 12)
    recs = T.build_records(day, now, closes, 300.0, lambda ts: {"p": 0.5, "er": 0.0, "ready": 1.0}, None, None, T.Policy(),
                           curve=curve, curve_origin=now)
    df = T.to_frame(recs)
    fut = df[df["Status"].str.startswith("FORECAST")]
    assert len(fut) == 12 and fut["Target close"].nunique() == 12                 # a separate price per slot
    assert fut["Status"].iloc[0].startswith("FORECAST +5m · 14:30") and fut["Status"].iloc[-1].startswith("FORECAST +60m")
    last = df.iloc[-1]
    assert last["Slot (IST)"] == "15:30 IST" and last["Horizon (min)"] == 0 and last["Status"].startswith("FORECAST +60m")
    after = T.build_records(day, day + pd.Timedelta(hours=15, minutes=30), pd.Series({s: 300.0 for s in slots[1:]}), 300.0,
                            lambda ts: None, None, None, T.Policy())
    assert T.to_frame(after).iloc[-1]["Status"] == "CLOSE"


def test_end_to_end_horizon_bundle_is_coherent_and_causal():
    bars, mkt = make_synth(n_sessions=90, n_symbols=5, seed=21)
    ub, _ = P.unify_bars(bars, None, stamp="close")
    tbl = F2.build_horizon_table_5m_v2(ub, mkt, None, None, [], True, 3, 0, True, 3, 200_000)
    feats = [*F2.FEATURES_5M_V2, *F2.HORIZON_FEATURES]
    z = P.prepare_target(tbl, feats, drop_flat=True, label_col="fr_slot", scale_col="exp_move_h", extra_cols=("horizon_min", "minutes_to_close"))
    a = argparse.Namespace(holdout_sessions=12, min_train_sessions=40, n_splits=2, half_life=None, max_train_rows=200_000, cost=0.0011,
                           min_trades_cv=50, min_trade_sessions_cv=5, min_trades_holdout=20, min_trade_sessions_holdout=3,
                           use_edge=True, warmup_bars=0, include_open=True, drop_flat=True, target_mode="zscore",
                           scale_col="exp_move_h", weight_col="horizon_min")
    res, bundle = P.run_target(z, feats, a)
    assert bundle["horizon_model"] is True and bundle["scale_col"] == "exp_move_h" and "k_steps" in bundle["features"]
    assert set(res["holdout_auc_by_horizon"]) == {"5_to_15m", "20_to_60m", "65_to_180m", "over_180m"}
    # the display gate is reported separately from the trading verdict, and travels with the bundle
    assert set(res["forecast_gate"]) == {"finite_outputs", "not_worse_than_no_change", "auc_not_below_chance"}
    assert res["forecast_verdict"] in ("PASS", "FAIL") and bundle["forecast_verdict"] == res["forecast_verdict"]
    assert np.isfinite(res["holdout_zscore_r2"])
    sym = bars[bars.symbol == "SYN02"].set_index("Timestamp")[["Open", "High", "Low", "Close", "Volume"]]
    d0 = sorted(set(sym.index.floor("D")))[-1]
    d0 = d0.tz_convert("Asia/Kolkata") if d0.tzinfo else d0
    now = d0 + pd.Timedelta(hours=11)
    df = T.replay_session(bundle, sym, mkt, d0, now)
    st = df["Status"].tolist()
    assert len(df) == 76 and st[0] == "OPEN_PRIOR"
    fut = df[df["Status"].str.startswith("FORECAST")]
    assert len(fut) == 54                                                            # 11:05 ... 15:30
    assert fut["Target close"].nunique() > 20                                       # distinct price per slot
    # coherence: the last elapsed row's close forecast equals the 15:30 forecast row (same model, same k)
    elapsed = df[df["Slot (IST)"] == "11:00 IST"].iloc[0]
    close_row = df[df["Slot (IST)"] == "15:30 IST"].iloc[0]
    assert elapsed["Target close"] == close_row["Target close"]
    assert elapsed["P(up)"] == pytest.approx(close_row["P(up)"], rel=1e-6)
    # causality
    sym2 = sym.copy()
    late = sym2.index > now
    sym2.loc[late, ["Open", "High", "Low", "Close"]] *= 1.2
    df2 = T.replay_session(bundle, sym2, mkt, d0, now)
    assert df.equals(df2)
