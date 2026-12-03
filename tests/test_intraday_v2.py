"""Tests for features_5m_v2, the z-score/stacker/Platt additions in pretrain_pipeline, daily_context and session_table_v2.

All data is synthetic (tests/synth_intraday.py): these tests prove mechanics (causality, train/serve parity, scaling,
format), not market accuracy."""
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

import daily_context as C  # noqa: E402
import features_5m_v2 as F2  # noqa: E402
import pretrain_pipeline as P  # noqa: E402
import session_table_v2 as T  # noqa: E402
from features_5m import FEATURES_5M  # noqa: E402
from synth_intraday import make_synth  # noqa: E402

EXPORT_HEADER = ["Slot (IST)", "Horizon (min)", "Signal", "P(up)", "Exp. return (%)", "Target close", "Actual (₹)", "Status"]


@pytest.fixture(scope="module")
def world():
    bars, mkt = make_synth(n_sessions=40, n_symbols=3, seed=3)
    g = bars[bars.symbol == "SYN00"].set_index("Timestamp")[["Open", "High", "Low", "Close", "Volume"]]
    return bars, mkt, g, F2.market_features_5m_v2(mkt)


# ------------------------------------------------------------------ features
def test_future_bars_never_change_past_features(world):
    _, _, g, mf = world
    base = F2.make_features_5m_v2(g, mf, None, 0)
    day = sorted(set(g.index.floor("D")))[25]
    cut = day + pd.Timedelta(hours=12)
    g2 = g.copy()
    late = g2.index > cut
    g2.loc[late, ["Open", "High", "Low", "Close"]] *= 1.07
    g2.loc[late, "Volume"] *= 5
    other = F2.make_features_5m_v2(g2, mf, None, 0)
    a, b = base.loc[base.index <= cut], other.loc[other.index <= cut]
    assert a.shape == b.shape
    assert np.allclose(a.to_numpy(float), b.to_numpy(float), equal_nan=True)


def test_training_row_equals_serving_window_row(world):
    _, mkt, g, mf = world
    full = F2.make_features_5m_v2(g, mf, None, 0)
    bar_rows = full.index[(full.index.hour * 60 + full.index.minute) != 555]
    for ts in (bar_rows[-40], bar_rows[-3], bar_rows[len(bar_rows) // 2]):
        win = g.loc[g.index <= ts].tail(300)
        mw = F2.market_features_5m_v2(mkt.loc[mkt.index <= ts].tail(300))
        part = F2.make_features_5m_v2(win, mw, None, 0, include_open=False)
        assert np.allclose(full.loc[ts, F2.FEATURES_5M_V2].to_numpy(float), part.loc[ts, F2.FEATURES_5M_V2].to_numpy(float),
                           equal_nan=True), ts


def test_v1_columns_are_untouched(world):
    from features_5m import make_features_5m, market_features_5m
    _, mkt, g, mf = world
    v2 = F2.make_features_5m_v2(g, mf, None, 0, include_open=False)
    v1 = make_features_5m(g, market_features_5m(mkt), None, 0)
    assert v2.index.equals(v1.index)
    assert np.allclose(v2[FEATURES_5M].to_numpy(float), v1[FEATURES_5M].to_numpy(float), equal_nan=True)


def test_open_row_shares_daily_columns_with_first_bar_row(world):
    _, _, g, mf = world
    f = F2.make_features_5m_v2(g, mf, None, 0)
    clock = f.index.hour * 60 + f.index.minute
    op, first = f[clock == 555], f[clock == 560]
    assert len(op) == len(first) > 30
    for col in ("gap_pct", "prev_day_ret"):
        assert np.allclose(op[col].to_numpy(float), first[col].to_numpy(float), equal_nan=True)
    assert (op["minutes_to_close"] == 375).all()
    bar_cols = ["ret_1b", "ret_12b", "rsi12b", "vwap_ratio", "session_return", "volume_ratio_12", "cum_vol_ratio", "ret_first6b"]
    assert op[bar_cols].isna().all().all()


def test_open_row_label_uses_the_opening_print(world):
    _, _, g, mf = world
    f = F2.make_features_5m_v2(g, mf, None, 0)
    lab = F2.make_label_close_v2(g, f.index)
    day = sorted(set(g.index.floor("D")))[10]
    d = day.tz_convert("Asia/Kolkata") if day.tzinfo else day
    stamp = d + pd.Timedelta(minutes=555)
    today = g.loc[(g.index >= d) & (g.index < d + pd.Timedelta(days=1))]
    want = today["Close"].iloc[-1] / today["Open"].iloc[0] - 1
    assert lab.loc[stamp] == pytest.approx(want)


def test_open_features_from_history_matches_training_open_row(world):
    _, _, g, mf = world
    f = F2.make_features_5m_v2(g, mf, None, 0)
    day = sorted(set(g.index.floor("D")))[20]
    d = day.tz_convert("Asia/Kolkata") if day.tzinfo else day
    row = f.loc[d + pd.Timedelta(minutes=555)]
    prior = g.loc[g.index < d]
    today = g.loc[(g.index >= d) & (g.index < d + pd.Timedelta(days=1))]
    got = F2.open_features_from_history(prior, d, float(today["Open"].iloc[0]), None, None, [], F2.FEATURES_5M_V2)
    for col in ("gap_pct", "prev_day_ret", "prev_close_ratio", "prev_hi_ratio", "prev_lo_ratio", "prev_range_pct", "log_price",
                "minutes_to_close", "dow_sin", "dow_cos", "exp_move_to_close", "tod_sin", "tod_cos"):
        assert got[col] == pytest.approx(row[col], rel=1e-6, abs=1e-9), col


def test_exp_move_scales_with_sqrt_time_left():
    sig = np.array([0.001, 0.001])
    mv = F2.exp_move(sig, np.array([100.0, 25.0]))
    assert mv[0] / mv[1] == pytest.approx(2.0)


# ------------------------------------------------------------------ daily context
def test_context_valid_from_date_is_usable_same_day_but_not_before():
    ctx = pd.DataFrame({"date": ["2026-01-05", "2026-01-06"], "g_x": [1.0, 2.0]})
    cx = F2.prepare_ctx(ctx, "ABC")
    idx = pd.DatetimeIndex(pd.to_datetime(["2026-01-02 10:00", "2026-01-05 10:00", "2026-01-06 09:15"]).tz_localize("Asia/Kolkata"))
    out = F2.ctx_asof(idx, cx, ["ctx_g_x"], exact=True)["ctx_g_x"].to_numpy()
    assert np.isnan(out[0]) and out[1] == 1.0 and out[2] == 2.0


def test_trade_date_tables_become_usable_next_weekday():
    ctx = pd.DataFrame({"date": ["2026-01-02"], "symbol": ["ABC"], "iv": [20.0]})   # Friday EOD
    shifted = F2.shift_trade_date_to_valid_from(ctx)
    cx = F2.prepare_ctx(shifted, "ABC")
    fri = pd.DatetimeIndex([pd.Timestamp("2026-01-02 10:00", tz="Asia/Kolkata")])
    mon = pd.DatetimeIndex([pd.Timestamp("2026-01-05 10:00", tz="Asia/Kolkata")])
    assert np.isnan(F2.ctx_asof(fri, cx, ["ctx_iv"])["ctx_iv"].iloc[0])
    assert F2.ctx_asof(mon, cx, ["ctx_iv"])["ctx_iv"].iloc[0] == 20.0


def test_symbol_rows_do_not_leak_between_symbols_and_mix_with_global_rows():
    ctx = C.merge_context(
        pd.DataFrame({"date": ["2026-01-05"], "g_spx": [0.7]}),
        pd.DataFrame({"date": ["2026-01-05"] * 2, "symbol": ["AAA", "BBB"], "news": [1.0, 2.0]}),
    )
    a = F2.prepare_ctx(ctx, "AAA")
    assert len(a) == 1 and a["ctx_g_spx"].iloc[0] == 0.7 and a["ctx_news"].iloc[0] == 1.0       # both families survive one date
    b = F2.prepare_ctx(ctx, "BBB")
    assert b["ctx_news"].iloc[0] == 2.0
    clash = pd.DataFrame({"date": ["2026-01-05"] * 2, "symbol": ["*", "AAA"], "v": [9.0, 1.0]})
    assert F2.prepare_ctx(clash, "AAA")["ctx_v"].iloc[0] == 1.0                                  # stock value beats global
    assert F2.prepare_ctx(clash, "CCC")["ctx_v"].iloc[0] == 9.0


def test_latest_completed_context_hides_future_and_stale_rows():
    frame = C.merge_context(
        pd.DataFrame({"date": ["2026-03-02", "2026-03-04", "2026-03-10"], "g_spx_r1": [0.01, 0.02, 0.03]}),
        pd.DataFrame({"date": ["2026-03-03"], "symbol": ["ABC"], "news": [0.5]}),
    )
    glob, per = C.latest_completed_context(frame, "2026-03-04")
    assert glob["ctx_g_spx_r1"] == 0.02 and per["ABC"]["ctx_news"] == 0.5          # 03-10 is in the future: invisible
    glob2, per2 = C.latest_completed_context(frame, "2026-03-30")
    assert glob2 == {} and per2 == {}                                                 # everything older than 7 days: omitted


# ------------------------------------------------------------------ pipeline heads
def _tbl(world, n=40):
    bars, mkt, _, _ = world
    ub, _ = P.unify_bars(bars, None, stamp="close")
    return F2.build_training_table_5m_v2(ub, mkt, None, None, [], True, 3, 0, True)


def test_drop_flat_and_z_target(world):
    z0 = P.prepare_target(_tbl(world), F2.FEATURES_5M_V2)
    z1 = P.prepare_target(_tbl(world), F2.FEATURES_5M_V2, drop_flat=True)
    assert (z0.future_return == 0).sum() > 0 and (z1.future_return == 0).sum() == 0
    assert z1.z_target.abs().max() <= 5.0 + 1e-6
    ok = z1.z_target.notna()
    assert np.allclose((z1.z_target * z1.exp_move_to_close)[ok & (z1.z_target.abs() < 5)], z1.future_return[ok & (z1.z_target.abs() < 5)],
                       rtol=1e-3, atol=1e-6)


def test_zscore_model_returns_z_times_expected_move(world):
    z = P.prepare_target(_tbl(world), F2.FEATURES_5M_V2, drop_flat=True)
    X = z[F2.FEATURES_5M_V2].astype("float32")
    m = P.fit_models(X, z.target.to_numpy(int), z.future_return.to_numpy(float), np.ones(len(z)), 1, zt=z.z_target.to_numpy(float))
    pc, er, zh = P.predict_components(m, X.head(300))
    assert np.allclose(er, zh * X["exp_move_to_close"].head(300).to_numpy(float), equal_nan=True)
    assert m["blend"]["target_mode"] == "zscore"


def test_stacker_ties_probability_to_expected_return_sign():
    rng = np.random.default_rng(0)
    n = 20000
    zhat = rng.normal(0, 1, n)
    y = (rng.random(n) < 1 / (1 + np.exp(-0.9 * zhat))).astype(int)
    pcls = np.clip(0.5 + 0.02 * rng.normal(size=n), 0.01, 0.99)                       # classifier that says almost nothing
    st = P.fit_stacker(pcls, zhat, y)
    p = P.apply_stacker(st, pcls, zhat)
    assert st["w_z"] > 0.5
    assert np.mean(np.sign(p - 0.5) == np.sign(zhat)) > 0.95


def test_platt_calibration_is_smooth_bounded_and_flat_when_useless():
    rng = np.random.default_rng(1)
    p = np.clip(rng.normal(0.5, 0.05, 30000), 0.05, 0.95)
    y = (rng.random(30000) < 0.5 + (p - 0.5) * 0.8).astype(int)
    iso, plat = P.fit_calibration(p, y, "isotonic"), P.fit_calibration(p, y, "platt")
    probe = rng.uniform(0.42, 0.58, 300)
    assert len(np.unique(P.calibrate(probe, plat).round(6))) > 5 * len(np.unique(P.calibrate(probe, iso).round(6))) // 3
    assert P.calibrate(np.array([1e-6, 1 - 1e-6]), iso).min() >= P.P_FLOOR - 1e-9
    assert P.calibrate(np.array([1e-6, 1 - 1e-6]), iso).max() <= P.P_CEIL + 1e-9
    anti = P.fit_calibration(p, (rng.random(30000) < 0.5 - (p - 0.5)).astype(int), "platt")
    assert np.ptp(P.calibrate(np.linspace(0.3, 0.7, 9), anti)) < 1e-9


# ------------------------------------------------------------------ session table
def test_project_fades_probability_and_keeps_target():
    p, er = T.project(0.62, 0.004, 101.0, 100.6, 120, 60)
    assert 0.5 < p < 0.62
    assert (100.6 * (1 + 0.004 * 0.5)) * (1 + er) == pytest.approx(101.0)
    p0, _ = T.project(0.62, 0.004, 101.0, 100.6, 120, 0)
    assert p0 == pytest.approx(0.5)


def test_grid_and_horizons():
    s = T.grid_slots("2026-12-01")
    assert len(s) == 76 and f"{s[0]:%H:%M}" == "09:15" and f"{s[-1]:%H:%M}" == "15:30"
    assert [T.horizon_minutes(x) for x in s[:3]] == [375, 370, 365] and T.horizon_minutes(s[-1]) == 0


def test_policy_forces_hold_on_failed_gate():
    pol = T.Policy.from_bundle({"gate": "FAIL", "thresholds": {"buy_p": 0.55, "sell_p": 0.45, "min_edge": 0.001}})
    assert T.signal_for(0.9, 0.01, pol) == "HOLD" and pol.note == "GATE_FAIL"
    ok = T.Policy.from_bundle({"gate": "PASS", "thresholds": {"buy_p": 0.55, "sell_p": 0.45, "min_edge": 0.001}})
    assert T.signal_for(0.6, 0.002, ok) == "BUY" and T.signal_for(0.4, -0.002, ok) == "SELL"
    assert T.signal_for(0.6, 0.0005, ok) == "HOLD" and T.signal_for(0.5, 0.01, ok) == "HOLD"


def test_formatting_matches_the_export():
    r = T.SlotRecord(pd.Timestamp("2026-12-01 14:25", tz="Asia/Kolkata"), 65, "HOLD", 0.472137, 0.0002, 309.72, 309.65, "PREDICTED")
    row = T._fmt_row(r)
    assert row["Slot (IST)"] == "14:25 IST" and row["Exp. return (%)"] == "+0.02%" and row["Target close"] == "₹309.72"
    assert row["Actual (₹)"] == "₹309.65" and row["P(up)"] == pytest.approx(47.2137)
    tiny = T._fmt_row(T.SlotRecord(pd.Timestamp("2026-12-01 14:30", tz="Asia/Kolkata"), 60, exp_ret=-1e-5))
    assert tiny["Exp. return (%)"] == "+0.00%" and tiny["Target close"] == "—" and tiny["Actual (₹)"] == "—"
    assert list(T.SLOT_TABLE_COLUMNS) == EXPORT_HEADER


def test_build_records_covers_every_slot_with_the_right_statuses():
    day = pd.Timestamp("2026-12-01", tz="Asia/Kolkata")
    slots = T.grid_slots(day)
    now = day + pd.Timedelta(hours=11)
    closes = pd.Series({s: 300.0 + i * 0.05 for i, s in enumerate(slots) if 560 <= s.hour * 60 + s.minute <= 11 * 60}).sort_index()
    stored = {slots[10]: {"p": 0.47, "er": -0.001, "target": 299.9, "signal": "HOLD", "status": "PREDICTED"}}
    recs = T.build_records(day, now, closes, 300.0, lambda ts: {"p": 0.48, "er": 0.0005, "ready": 1.0},
                           lambda: {"p": 0.46, "er": -0.001}, stored, T.Policy())
    df = T.to_frame(recs)
    assert len(df) == 76 and list(df.columns) == EXPORT_HEADER
    assert (df["Horizon (min)"].to_numpy() == [375 - 5 * i for i in range(76)]).all()
    st = df["Status"].tolist()
    assert st[0] == "OPEN_PRIOR" and st[10] == "PREDICTED" and st[11] == "REPLAYED" and st[-1] == "PENDING"
    assert any(x.startswith("PROJECTED") for x in st)
    proj = df[df["Status"].str.startswith("PROJECTED")]
    assert proj["Target close"].nunique() == 1                                         # same target carried forward
    ps = proj["P(up)"].to_numpy()
    assert abs(ps[-1] - 50) <= abs(ps[0] - 50) + 1e-9                                 # fades toward 50% as time runs out


# ------------------------------------------------------------------ end to end
def test_end_to_end_replay_is_causal_and_complete(monkeypatch):
    bars, mkt = make_synth(n_sessions=90, n_symbols=5, seed=21)
    ub, _ = P.unify_bars(bars, None, stamp="close")
    tbl = F2.build_training_table_5m_v2(ub, mkt, None, None, [], True, 3, 0, True)
    z = P.prepare_target(tbl, F2.FEATURES_5M_V2, drop_flat=True)
    a = argparse.Namespace(holdout_sessions=12, min_train_sessions=40, n_splits=2, half_life=None, max_train_rows=200_000, cost=0.0011,
                           min_trades_cv=50, min_trade_sessions_cv=5, min_trades_holdout=20, min_trade_sessions_holdout=3,
                           use_edge=True, warmup_bars=0, include_open=True, drop_flat=True, target_mode="zscore")
    res, bundle = P.run_target(z, list(F2.FEATURES_5M_V2), a)
    assert bundle["feature_set"] == "v2" and bundle["target_mode"] == "zscore" and bundle["include_open"] is True
    assert res["holdout_p_range"][0] >= P.P_FLOOR - 1e-9 and res["holdout_p_range"][1] <= P.P_CEIL + 1e-9
    sym = bars[bars.symbol == "SYN01"].set_index("Timestamp")[["Open", "High", "Low", "Close", "Volume"]]
    day = sorted(set(sym.index.floor("D")))[-1]
    d0 = day.tz_convert("Asia/Kolkata") if day.tzinfo else day
    now = d0 + pd.Timedelta(hours=13, minutes=40)
    df = T.replay_session(bundle, sym, mkt, d0, now)
    assert len(df) == 76 and df["Status"].iloc[0] == "OPEN_PRIOR"
    assert (df["Horizon (min)"].to_numpy() == [375 - 5 * i for i in range(76)]).all()
    assert not df["Status"].str.contains("PENDING").iloc[:-1].any()
    # causality: wreck every bar after "now"; rows up to "now" must not move
    sym2 = sym.copy()
    late = sym2.index > now
    sym2.loc[late, ["Open", "High", "Low", "Close"]] *= 1.2
    df2 = T.replay_session(bundle, sym2, mkt, d0, now)
    assert df.iloc[:55].equals(df2.iloc[:55])
    # serving path for the 09:15 slot agrees with the training-style open row used by the replay
    import champion_model_api as api
    monkeypatch.setattr(api, "_target", lambda: ({}, bundle))
    first_open = float(sym.loc[sym.index >= d0].iloc[0]["Open"])
    live = api.predict_open(sym.loc[sym.index < d0], d0, first_open, None)
    assert live["probability_up"] * 100 == pytest.approx(df["P(up)"].iloc[0], rel=1e-4)
    assert live["expected_return"] * 100 == pytest.approx(float(df["Exp. return (%)"].iloc[0].replace("%", "")), abs=0.006)


def test_index_ctx_frames_matches_prepare_ctx_multi():
    ctx_global = pd.DataFrame(
        {
            "date": ["2026-01-05", "2026-01-06"],
            "g_spx": [0.7, -0.3],
            "v": [9.0, 8.0],
        }
    )
    ctx_stock = pd.DataFrame(
        {
            "date": ["2026-01-05", "2026-01-05", "2026-01-06"],
            "symbol": ["aaa.ns", "BBB", "AAA"],
            "v": [1.0, 2.0, np.nan],
            "news": [0.4, 0.8, 0.5],
        }
    )
    cols = ["ctx_g_spx", "ctx_v", "ctx_news", "ctx_missing"]
    idx = F2.index_ctx_frames([ctx_global, ctx_stock], cols)
    for sym in ("AAA", "BBB", "CCC"):
        got = idx.for_symbol(sym)
        want = F2.prepare_ctx_multi([ctx_global, ctx_stock], sym, cols)
        pd.testing.assert_frame_equal(got.reset_index(drop=True), want.reset_index(drop=True))


def test_fit_models_handles_all_nan_columns_without_hgb_imputer(world):
    z = P.prepare_target(_tbl(world), F2.FEATURES_5M_V2, drop_flat=True)
    X = z[F2.FEATURES_5M_V2].astype("float32").copy()
    X["fno_pcr"] = np.nan
    m = P.fit_models(
        X,
        z.target.to_numpy(int),
        z.future_return.to_numpy(float),
        np.ones(len(z)),
        seed=7,
        zt=z.z_target.to_numpy(float),
    )
    assert not hasattr(m["classifier_hgb"], "named_steps")
    assert not hasattr(m["regressor_hgb"], "named_steps")
    pc, er, zh = P.predict_components(m, X.tail(50))
    assert np.isfinite(pc).all() and np.isfinite(er).all() and np.isfinite(zh).all()
