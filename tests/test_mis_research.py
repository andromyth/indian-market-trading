"""Policy and timing invariants. Real archive checks also run inside the replay CLI."""
import json

import numpy as np
import pandas as pd
import pytest

import mis_replay_metrics as metrics
import mis_research_data as data
import mis_walk_forward as walk
from live_signal_guards import approved_mis_inputs, gate_mis_signal
from test_intraday_liquid_mis import bars

IST = "Asia/Kolkata"


def test_no_benchmark_proxy_and_known_at_bar_completion(tmp_path):
    x = bars(pd.date_range("2026-03-02", periods=1, tz=IST))
    assert data.execution_benchmark(x[["Close"]]).empty
    path = tmp_path / "nifty.csv"
    src = x[["Open", "Close"]].rename(columns=str.lower)
    src.index = src.index - walk.M.BAR
    src.to_csv(path, index_label="date")
    opens = data.execution_benchmark(x[["Close"]], path)
    assert opens.iloc[0] == x.Open.iloc[0] and opens.index[0] == src.index[0]
    with pytest.raises(ValueError, match="alignment"):
        data.execution_benchmark(x.shift(1), path)


def test_future_mutation_leaves_pit_features_and_regimes_unchanged(tmp_path):
    x = bars(pd.bdate_range("2026-01-05", periods=24, tz=IST))
    cutoff = x.index[-45]
    source = tmp_path / "context.csv"

    def compute(frame):
        mkt = walk.T.F.market_features_5m(frame)
        f = walk.T.F.make_features_5m(frame, mkt, warmup=0)
        f["decision_ts"], f["liquid_mis_ok"] = f.index, True
        f["bar_pressure"] = frame.Close - frame.Open
        walk.M.add_ranks(f)
        vix = frame[["Open", "Close"]].rename(columns=str.lower)
        vix.index -= walk.M.BAR
        vix.to_csv(source, index_label="date")
        return f.join(data.regime_features(f, source)).loc[:cutoff]

    original = compute(x)
    x.loc[x.index > cutoff, :] = np.nan
    pd.testing.assert_frame_equal(original, compute(x))
    assert np.isfinite(original.vix_level.iloc[-1])


def test_shuffled_label_null_within_slots_preserves_each_marginal():
    # Use permutations of existing test records, never generate training or return evidence.
    x = bars(pd.date_range("2026-03-02", periods=2, tz=IST))
    stamps = pd.Series(x.index.floor("h"))
    names = stamps.groupby(stamps).cumcount()
    values = x.Close.to_numpy()
    shuffled = walk.shuffle_labels(values, stamps, names)
    np.testing.assert_array_equal(shuffled, walk.shuffle_labels(values, stamps, names))
    assert not np.array_equal(values, shuffled)
    for _, idx in stamps.groupby(stamps).groups.items():
        np.testing.assert_array_equal(np.sort(shuffled[idx]), np.sort(values[idx]))
    assert abs(metrics.rank_ic(pd.Series(shuffled), pd.Series(values), stamps).mean()) < .4


def test_permutation_and_rank_ic_handle_no_trades_and_ties():
    assert metrics.inference({"empty": pd.DataFrame()}, walk.calendar(), 35) == {}
    tied = pd.Series(np.ones(len(walk.calendar())))
    dates = pd.Series(walk.calendar()).dt.to_period("M").dt.to_timestamp()
    assert metrics.rank_ic(tied, tied, dates).isna().all()


def test_gate_only_allows_matched_release_at_exact_boundary(tmp_path):
    now = pd.Timestamp("2026-03-02 10:45", tz=IST)
    ids = dict(model_version="release", model_sha256="a" * 64, feature_sha256="b" * 64)
    row = dict(**ids, symbol="SYM", decision_timestamp=now, target_timestamp_utc=now.replace(hour=15, minute=10),
               prediction_horizon="session_exit", execution="entry_lag_1bar", prediction_health_status="PASS",
               signal="BUY", data_limited=False)
    checks = ("liquid_net_positive_after_35bps", "liquid_t_stat_ok", "both_sides_net_positive",
              "concentration_ok", "exit_label_coverage_ok", "no_lookahead", "permutation_ok",
              "shuffled_control_ok", "benchmark_coverage_ok", "rolling_update_ok", "full_score_coverage")
    verdict = dict(**ids, verdict="PASS", checks=dict.fromkeys(checks, True), live_approved=True,
                   universe_mode="liquid_mis", execution="entry_lag_1bar", horizon="session_exit",
                   missing_outcomes=0)
    pit = dict(symbol="SYM", session="2026-03-02", as_of="2026-03-02 09:14+05:30", adtv_20d_inr=25e7,
               prev_close=100, zero_vol_bar_share_20d=.02, is_fno=True, is_mis_eligible=True,
               is_asm=False, is_gsm=False, is_t2t=False)
    assert approved_mis_inputs(tmp_path, now) == ({}, {})
    root = tmp_path / "approved_liquid_mis"
    root.mkdir()
    (root / "verdict.json").write_text(json.dumps(verdict))
    (root / "eligibility_2026-03-02.json").write_text(json.dumps({"SYM": pit}))
    assert approved_mis_inputs(tmp_path, now) == (verdict, {"SYM": pit})
    at = now - pd.Timedelta(minutes=75)
    good = row.copy()
    gate_mis_signal(good, now, verdict, pit, "FRESH", at)
    assert good["signal"] == "BUY" and good["signal_is_tradable"]
    expires = row.copy()
    gate_mis_signal(expires, now + pd.Timedelta(seconds=1), verdict, pit, "FRESH", at)
    assert expires["signal"] == "HOLD" and expires["mis_gate"] == "STALE_OR_UNKNOWN_NEWS"
    for change, release, roster, status, stamp in [
            ({}, {}, pit, "FRESH", at), ({}, {**verdict, "live_approved": False}, pit, "FRESH", at),
            ({}, {**verdict, "checks": {}}, pit, "FRESH", at), ({}, verdict, pit, "STALE", at),
            ({}, verdict, pit, "FRESH", at - pd.Timedelta(seconds=1)),
            ({}, verdict, pit, "FRESH", now + pd.Timedelta(seconds=1)),
            ({"prediction_horizon": "k6"}, verdict, pit, "FRESH", at),
            ({"model_version": "another"}, verdict, pit, "FRESH", at),
            ({"calibration_applied": True}, verdict, pit, "FRESH", at),
            ({}, verdict, {**pit, "is_fno": False}, "FRESH", at),
            ({}, verdict, {**pit, "is_gsm": True}, "FRESH", at),
            ({}, verdict, {**pit, "adtv_20d_inr": 25e7 - 1}, "FRESH", at),
            ({}, verdict, {**pit, "prev_close": np.nan}, "FRESH", at)]:
        candidate = dict(row, **change, signal_calibrated="SELL")
        gate_mis_signal(candidate, now, release, roster, status, stamp)
        assert candidate["signal_advisory"] == "BUY" and not candidate["signal_is_tradable"]
        assert candidate["signal"] == candidate["signal_calibrated"] == "HOLD"


def test_expanding_purge_and_missing_session_fail_closed():
    days = walk.calendar()
    calendar = days.insert(0, days[0] - pd.Timedelta(days=1))
    table = pd.DataFrame(dict(decision_ts=calendar + pd.Timedelta(minutes=570), symbol="SYM",
                              liquid_mis_ok=True, exit_fallback=False,
                              session_exit_ts=calendar + pd.Timedelta(minutes=910)))
    cuts = list(walk.folds(table, days))
    assert len(cuts) == 11 and cuts[3] == (61, 81) and cuts[-1] == (201, 211)
    assert all(table.session_exit_ts.iloc[k - 1] < table.decision_ts.iloc[k] for k, _ in cuts)
    with pytest.raises(ValueError, match="missing scheduled"):
        list(walk.folds(table.drop(index=65), days))
    table.at[0, "exit_fallback"] = True
    with pytest.raises(ValueError, match="exact 15:10"):
        list(walk.folds(table, days))


def test_unobserved_regime_is_not_a_neutral_observation():
    x = bars(pd.date_range("2026-03-02", periods=1, tz=IST))
    frame = x.assign(decision_ts=x.index, liquid_mis_ok=True, session_return=x.Close.pct_change())
    f = data.regime_features(frame)
    assert f[walk.VIX].isna().all().all()
    assert metrics.policy_score(f.assign(D_vix=x.Open), "D_vix").isna().all()
