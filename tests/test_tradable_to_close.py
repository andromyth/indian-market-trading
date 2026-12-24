"""Synthetic archive, execution and threshold regressions. No external I/O."""
import argparse
import json

import joblib
import numpy as np
import pandas as pd
import pytest

import backtest_5m_hydrate as H
import consolidate_live_5m_into_archive as C
import pretrain_pipeline as P
import retrain_to_close_job as R
from scripts.same_day_gap_backfill import missing_live_history_slots
from backtest_5m_fixtures import write_local_drive
from synth_intraday import make_synth


def _session(day, start="09:20", count=75):
    ts = pd.date_range(f"{day} {start}", periods=count, freq="5min", tz=P.IST)
    return pd.DataFrame({"Open": 101., "High": 110., "Low": 90., "Close": 100., "Volume": 20.}, index=ts)


def test_december_archive_exact_close_and_stamp_recovery(tmp_path):
    dates = pd.bdate_range("2026-12-04", "2026-12-11").strftime("%Y-%m-%d").tolist()
    truncated = [_session(day, count=74) for day in dates]
    full = _session("2026-12-03")
    raw = pd.concat([full] + truncated)
    path = tmp_path / "mixed.parquet"
    raw.to_parquet(path)
    audit = H.audit_symbol(path, 500, 68)
    assert audit["session_dates"] == ["2026-12-03"]
    assert audit["missing_1530_symbol_sessions"] == 6
    assert audit["partial_sessions_excluded"] == dates
    assert audit["open_stamped_sessions_shifted"] == 0
    assert C.session_coverage_report({"A": truncated[0]}, ["A"])["missing_slots"] == ["15:30"]
    files = [{"name": f"capture_{ts:%Y%m%d_%H%M}.parquet"} for ts in truncated[0].index]
    assert missing_live_history_slots(files, truncated[0].index[0].date()) == ["1530"]

    opened = _session(dates[0], "09:15")
    opened["Close"] = np.linspace(100, 109, len(opened))
    # A later post-market print cannot stand in for the missing close either.
    extra = _session(dates[-1], "15:35", 1)
    pd.concat([full, opened, truncated[-1], extra]).to_parquet(path)
    recovered = H.audit_symbol(path, 500, 68)
    assert recovered["open_stamped_sessions_shifted"] == 1
    assert recovered["missing_1530_symbol_sessions"] == 1
    frame = recovered["frame"]
    assert list(frame.index) == list(full.index) + list(opened.index + pd.Timedelta(minutes=5))
    np.testing.assert_array_equal(frame["Close"].iloc[-75:], opened["Close"])
    bars, rep = P.unify_bars(frame.rename_axis("Timestamp").reset_index().assign(symbol="A"), None)
    assert rep["first_bar_stamp_mode_min"] == 560 and rep["sessions"] == 2
    assert bars["Close"].iloc[-1] == 109


def test_next_open_uses_full_grid_and_never_crosses_close_or_gap():
    day = _session("2026-12-04")
    day.iloc[1, 0] = 105
    day.iloc[-1, 3] = 103
    bars = pd.concat([day, _session("2026-12-07")]).rename_axis("Timestamp").reset_index().assign(symbol="A")
    table = pd.DataFrame({"symbol": "A", "decision_ts": day.index[[0, 3, -3, -2]],
                          "fr_close": .03, "minutes_to_close": [370, 355, 10, 5], "feature": [1, 2, 3, 4]})
    assert P.tradable_rows(table, bars) is table
    bars = bars.drop(index=4)
    result = P.tradable_rows(table, bars, entry_lag_bars=1)
    pd.testing.assert_frame_equal(result.drop(columns="fr_close"), table.iloc[[0, 2]].drop(columns="fr_close"))
    z = P.prepare_target(result, ["feature", "minutes_to_close"])
    np.testing.assert_allclose(z.future_return, [103 / 105 - 1, 103 / 101 - 1])
    assert z.target.tolist() == [0, 1]
    bars.loc[1, "Open"] = np.nan
    assert P.tradable_rows(table, bars, entry_lag_bars=1).index.tolist() == [2]


def test_trailing_liquidity_and_decision_price_are_point_in_time():
    first, today = _session("2026-12-03"), _session("2026-12-04")
    bars = pd.concat([pd.concat([first.assign(Volume=v), today]).assign(symbol=s)
                      for s, v in (("A", 20), ("B", 10))]).rename_axis("Timestamp").reset_index()
    bars, _ = P.unify_bars(bars, None)
    t = today.index[0]
    table = pd.DataFrame({"symbol": ["A", "A", "A", "B", "A"], "fr_close": .01,
                          "decision_ts": [first.index[0], t, today.index[1], t, t - pd.Timedelta(minutes=5)]})
    bars.loc[bars.Timestamp.eq(t), "Close"] = 50
    bars.loc[bars.Timestamp.eq(today.index[1]), "Close"] = 49
    bars.loc[bars.Timestamp.eq(t), "Open"] = 49
    opts = dict(min_price=50, min_liquidity_quantile=.5)
    before = P.tradable_rows(table, bars, **opts)
    assert before.index.tolist() == [1]
    bars.loc[(bars.symbol == "B") & (bars.Timestamp >= t), "Volume"] = 1e10
    bars.loc[bars.Timestamp > today.index[1], "Close"] = 1
    pd.testing.assert_frame_equal(before, P.tradable_rows(table, bars, **opts))


def test_cost_and_long_only_reach_threshold_selection():
    sessions = np.arange(25)
    p = np.full(25, .65)
    edge = np.full(25, .0035)
    realized = np.linspace(.002, .004, 25)
    assert P.choose_threshold(p, edge, realized, sessions, .0011, 10)
    assert P.choose_threshold(p, edge, realized, sessions, .0035, 10) is None
    assert np.isnan(P.signal_net(p, edge, realized, .6, .0035)).all()
    assert P.choose_threshold(1 - p, -edge, -realized, sessions, .0011, 10)
    assert P.choose_threshold(1 - p, -edge, -realized, sessions, .0011, 10, long_only=True) is None
    parser = argparse.ArgumentParser()
    P.add_execution_args(parser, .0011)
    with pytest.raises(SystemExit):
        parser.parse_args(["--cost", ".0011", "--cost-bps", "35"])


def test_isolated_tradable_candidate_training(tmp_path):
    bars, market = make_synth(n_sessions=55, n_symbols=3, seed=6)
    write_local_drive(tmp_path / "drive", bars, market)
    work = tmp_path / "work"
    rc = R.main(["--drive-root", str(tmp_path / "drive"), "--work-root", str(work), "--no-upload",
                 "--universe", "all", "--sessions", "55", "--n-splits", "1", "--max-train-rows", "4000",
                 "--v2", "--also-horizon", "--cost-bps", "35", "--entry-lag-bars", "1",
                 "--min-price", "50", "--min-liquidity-quantile", ".5", "--long-only"])
    assert rc == 0
    report = json.loads((work / "out/training_report.json").read_text())
    json.dumps(report, allow_nan=False)
    res = report["result"]
    bundle = joblib.load(work / "out/candidate_bundle.joblib")["close"]
    assert not (work / "out_horizon").exists()
    assert bundle["features"] == [*P.F2.FEATURES_5M_V2, "ctx_fno_atm_iv", "ctx_fno_iv_change"]
    assert bundle["thresholds"]["min_edge"] == res["cost_assumed"] == .0035
    assert res["execution"]["entry_lag_bars"] == 1
    assert res["execution"]["min_price"] == 50 and res["execution"]["min_liquidity_quantile"] == .5
    assert res["execution"]["long_only"]
    assert res["by_side"]["SELL"] == {"threshold": None, "holdout_trades": 0, "holdout_mean_net_bps": None}
    assert res["by_side"]["BUY"]["threshold"] == bundle["thresholds"]["buy_p"]


def test_allow_primary_publish_keeps_horizon_without_execution_flags(tmp_path, monkeypatch):
    bars, market = make_synth(n_sessions=55, n_symbols=3, seed=9)
    write_local_drive(tmp_path / "drive", bars, market)
    work = tmp_path / "work"
    commands: list[list[str]] = []
    real_run = R._run

    def capture_run(cmd, log_path):
        commands.append(list(cmd))
        if cmd[1] == "pretrain_pipeline.py":
            out_dir = R.Path(cmd[cmd.index("--out") + 1])
            out_dir.mkdir(parents=True, exist_ok=True)
            is_hz = "--horizon-model" in cmd
            bundle = {"close": {"features": ["f1"], "thresholds": {"buy_p": 0.6, "sell_p": -0.01, "min_edge": 0.0035},
                                "horizon_model": is_hz}}
            joblib.dump(bundle, out_dir / "candidate_bundle.joblib")
            report = {
                "coverage": {"fno_available_share": 1.0},
                "result": {
                    "verdict": "PASS",
                    "gate": {"auc_lower_gt_0.5": True},
                    "execution": {"cost_bps": 35.0, "entry_lag_bars": 0 if is_hz else 1,
                                  "min_price": 0.0 if is_hz else 100.0,
                                  "min_liquidity_quantile": 0.0 if is_hz else 0.5,
                                  "long_only": not is_hz},
                    "tradability_check": {"verdict": "PASS", "holdout_trading": {"lower_net_bps": 10.0}},
                    "capital_plan_simulation": {"status": "OK", "realised_pnl": 100.0},
                },
            }
            (out_dir / "training_report.json").write_text(json.dumps(report), encoding="utf-8")
            return 0
        return real_run(cmd, log_path)

    monkeypatch.setattr(R, "_run", capture_run)
    rc = R.main(["--drive-root", str(tmp_path / "drive"), "--work-root", str(work), "--no-upload",
                 "--universe", "all", "--sessions", "55", "--n-splits", "1", "--max-train-rows", "4000",
                 "--v2", "--also-horizon", "--allow-primary-publish", "--cost-bps", "35",
                 "--entry-lag-bars", "1", "--min-price", "100", "--min-liquidity-quantile", ".5", "--long-only"])
    assert rc == 0
    pretrain_cmds = [c for c in commands if c[1] == "pretrain_pipeline.py"]
    assert len(pretrain_cmds) == 2
    primary_cmd, hz_cmd = pretrain_cmds
    assert primary_cmd[primary_cmd.index("--cost") + 1] == "0.0035"
    for flag in ("--entry-lag-bars", "--min-price", "--min-liquidity-quantile", "--long-only"):
        assert flag in primary_cmd
        assert flag not in hz_cmd
    assert hz_cmd[hz_cmd.index("--cost") + 1] == "0.0035"
    assert "--horizon-model" in hz_cmd
    status = json.loads((work / "retrain_status.json").read_text())
    assert status["execution"]["cost_bps"] == 35.0
    assert status["execution"]["long_only"] is True
    assert status["capital_plan_simulation"]["status"] == "OK"
    assert status["horizon_run"]["horizon_model"] is True
    assert status["horizon_run"]["cost"] == pytest.approx(0.0035)
    assert status["horizon_run"]["status"] == "COMPLETED_PASS"
    assert (work / "out_horizon/candidate_bundle.joblib").is_file()


@pytest.mark.parametrize("long_only", [False, True])
def test_freeze_side_thresholds_and_holdout_expectancy(monkeypatch, long_only):
    # Deterministic predictions exercise the real fold, calibration and gate code.
    sid = np.repeat(np.arange(40), 2)
    sign = np.tile([1, -1], 40)
    z = pd.DataFrame({"sess_id": sid, "target": (sign > 0).astype(int), "minutes_to_close": 30.,
                      "direction": sign, "future_return": sign * (.005 + sid * .0001)})
    args = argparse.Namespace(holdout_sessions=6, min_train_sessions=15, n_splits=1, half_life=None,
                              max_train_rows=1000, cost=.0035, min_trades_cv=10, min_trade_sessions_cv=5,
                              min_trades_holdout=5, min_trade_sessions_holdout=5, long_only=long_only)

    def predict_components(model, X):
        side = X.direction.to_numpy(float)
        return .5 + .2 * side, .005 * side, np.zeros(len(X))

    monkeypatch.setattr(P, "fit_models", lambda *args, **kwargs: {})
    monkeypatch.setattr(P, "predict_components", predict_components)
    result, bundle = P.run_target(z, ["minutes_to_close", "direction"], args, evaluate_only=True)
    sides = result["by_side"]
    assert sides["BUY"]["threshold"] == bundle["thresholds"]["buy_p"]
    assert sides["BUY"]["holdout_trades"] == 6
    assert sides["BUY"]["holdout_mean_net_bps"] == pytest.approx(51.5)
    if long_only:
        assert sides["SELL"]["threshold"] is None and bundle["thresholds"]["sell_p"] < 0
        assert sides["SELL"]["holdout_trades"] == 0
        assert sides["SELL"]["holdout_mean_net_bps"] is None
    else:
        assert sides["SELL"]["threshold"] == bundle["thresholds"]["sell_p"]
        assert sides["SELL"]["holdout_trades"] == 6
        assert sides["SELL"]["holdout_mean_net_bps"] == pytest.approx(51.5)
