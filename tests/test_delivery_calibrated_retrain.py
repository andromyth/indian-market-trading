import json
import sys

import numpy as np
import pandas as pd
import pytest

import colab_build_all_nse_delivery_multifactor_candidate as builder
import delivery_calibrated_retrain as offline
from multifactor_data_layer_v2 import FEATURES_59, READINESS_COLUMNS


def _sample():
    days = pd.bdate_range("2026-01-01 15:30", periods=141, tz="Asia/Kolkata")
    # Two noisy groups, each with both outcomes. One predictor has outliers
    # far outside the fit distribution in the last 30 sessions.
    frame = pd.DataFrame(0., index=range(140 * 20), columns=FEATURES_59)
    frame["decision_timestamp"] = days[:-1].repeat(20)
    frame["_target_timestamp"] = days[1:].repeat(20)
    frame["symbol"] = np.tile([f"S{i}" for i in range(20)], 140)
    frame["ret_1"] = np.tile([-1.] * 10 + [1.] * 10, 140)
    frame[offline.RETURN] = np.tile([-.01] * 8 + [.002] * 2 + [.01] * 8 + [-.002] * 2, 140)
    frame.loc[frame.index[-600:], "ret_1"] *= 1e8
    frame[list(READINESS_COLUMNS.values())] = 1.
    frame.loc[frame.symbol == "S0", "ready_fundamentals"] = np.nan
    return frame


def test_offline_cli_paired_purged_splits_clipping_and_costs(tmp_path, monkeypatch):
    sample = tmp_path / "training_samples" / "TRAINING_SAMPLE_next_session_2026.parquet"
    sample.parent.mkdir()
    frame = _sample()
    frame.to_parquet(sample, index=False)
    monkeypatch.setattr(sys, "argv", ["builder", "--calibrated-retrain-candidate", "--out", str(tmp_path)])
    builder.main()
    output = tmp_path / "DELIVERY_CALIBRATED_RETRAIN.json"
    assert set(tmp_path.iterdir()) == {output, sample.parent}
    report = json.loads(output.read_text())
    json.dumps(report, allow_nan=False)
    folds, hold = report["walk_forward"], report["final_holdout"]
    assert len(folds) == 3
    assert folds[-1]["last_test_decision"] < hold["first_test_decision"]
    assert hold["test_rows"] == report["split"]["holdout_rows"]
    for fold in [*folds, hold]:
        assert fold["last_fit_target"] < fold["first_calibration_decision"]
        assert fold["last_calibration_target"] < fold["first_test_decision"]
        assert fold["calibration_status"] == "FITTED"
        assert fold["platt"]["fit_rows"] == 200
        for name in ("candidate", "replacement_v2"):
            stats = fold[name]
            assert stats["rows"] == fold["test_rows"]
            assert stats["approved"]["rows"] == stats["sessions"] * 19
            assert stats["positive_return"]["up_rate"] == .5
            assert stats["validated_up"]["up_rate"] == .4
            for side in ("BUY", "SELL"):
                assert stats[side]["precision"] == stats[side]["hit_rate"] == .8
                for cost in (25, 30):
                    assert stats[side]["mean_net_bps"][str(cost)] == pytest.approx(76 - cost)
    raw, candidate = hold["replacement_v2"], hold["candidate"]
    assert raw["probability"]["max"] > .99
    # Winsorization maps unseen outliers back to the training support.
    assert candidate["probability"]["max"] == pytest.approx(.8, abs=.01)
    assert candidate["probability"]["min"] == pytest.approx(.2, abs=.01)
    assert candidate["positive_return"]["log_loss"] < raw["positive_return"]["log_loss"]
    assert candidate["positive_return"]["mean_session_roc_auc"] == pytest.approx(.8)
    assert candidate["positive_return"]["median_session_roc_auc"] == pytest.approx(.8)


def test_holdout_outcomes_and_boundary_labels_do_not_change_fit():
    frame = _sample()
    frame["session"] = frame.decision_timestamp.dt.normalize()
    frame["target_session"] = frame._target_timestamp.dt.normalize()
    history = frame.iloc[:-600].copy()
    test = frame.iloc[-600:].copy()
    # A late target inside the test block must be purged even far back in history.
    history.loc[0, "target_session"] = test.session.min()
    first = offline._compare_fold(history, test)
    history.loc[[0, *history.index[-20:]], offline.RETURN] *= -1
    test[offline.RETURN] *= -1
    second = offline._compare_fold(history, test)
    assert first["platt"] == second["platt"]
    assert first["candidate"]["probability"] == second["candidate"]["probability"]
    assert first["candidate"]["BUY"]["hit_rate"] != second["candidate"]["BUY"]["hit_rate"]


def test_single_class_sessions_empty_sides_and_strict_validation_boundary():
    rows = pd.DataFrame({"session": [1, 1, 2, 2], offline.RETURN: [.005, .001, -.005, 0.]})
    stats = offline._metrics(rows, np.full(4, .3), np.full(4, -.01))
    assert stats["positive_return"]["auc_sessions"] == 0
    assert stats["validated_up"]["mean_session_roc_auc"] is None
    assert stats["validated_up"]["up_rate"] == 0
    assert stats["SELL"]["precision"] == 0 and stats["SELL"]["hit_rate"] == .25
    assert stats["BUY"]["mean_net_bps"]["30"] is None
    json.dumps(stats, allow_nan=False)


def test_missing_offline_input_fails_before_any_build(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["builder", "--calibrated-retrain-candidate", "--out", str(tmp_path)])
    with pytest.raises(SystemExit, match="2"):
        builder.main()
    assert not list(tmp_path.iterdir())


def test_separable_calibration_is_bounded_and_single_class_is_explicit():
    frame = _sample()
    frame["session"] = frame.decision_timestamp.dt.normalize()
    frame["target_session"] = frame._target_timestamp.dt.normalize()
    history = frame.iloc[:-600].copy()
    test = frame.iloc[-600:].copy()
    tail = history.index[-220:-20]
    history.loc[tail, offline.RETURN] = np.sign(history.loc[tail, "ret_1"]) * .01
    result = offline._compare_fold(history, test)
    assert result["calibration_status"] == "FITTED"
    assert result["candidate_probabilities_clipped"] == len(test)
    assert result["candidate"]["probability"]["max"] == .98
    assert result["candidate"]["probability"]["min"] == .02
    history.loc[tail, offline.RETURN] = .01
    result = offline._compare_fold(history, test)
    assert result["calibration_status"] == "FIT_UNAVAILABLE_UNWEIGHTED_FALLBACK"
    assert result["platt"] is None
    json.dumps(result, allow_nan=False)
