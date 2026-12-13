from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
import pytest

import all_nse_delivery_model as serving
import delivery_policy_update as updater
from delivery_policy_update import TARGET_HOLDOUT_PRECISION, _precision, _wilson_lower_bound
from strict_delivery_walkforward_audit import policy_signals, tune_policy_on_oof


def test_wilson_lower_bound_is_below_observed_precision_for_finite_sample() -> None:
    assert _wilson_lower_bound(24, 30) < 24 / 30
    assert _wilson_lower_bound(30, 30) < 1.0
    assert np.isnan(_wilson_lower_bound(0, 0))


def test_action_precision_counts_only_buy_and_sell_signals() -> None:
    frame = pd.DataFrame({
        "probability_up_next_session": [0.9, 0.9, 0.9, 0.1, 0.1, 0.5],
        "predicted_return_next_session": [0.01, 0.01, 0.01, -0.01, -0.01, 0.0],
        "actual_direction_d1": ["UP", "UP", "DOWN", "DOWN", "UP", "UP"],
    })
    score = _precision(frame, 0.8, 0.2, 0.0015)
    assert score["actions"] == 5
    assert score["precision"] == 0.6
    assert score["wilson_lower_95"] < score["precision"]
    assert score["coverage"] == 5 / 6


def test_policy_target_is_explicitly_high_precision() -> None:
    assert TARGET_HOLDOUT_PRECISION == 0.80


def test_sell_floor_applies_to_oof_adaptive_and_write(tmp_path, monkeypatch):
    frame = pd.DataFrame({
        "probability_up": [0.10], "predicted_return": [-0.01], "eligible_for_action": [True],
        "probability_up_next_session": [0.10], "predicted_return_next_session": [-0.01],
        "actual_direction_d1": ["DOWN"],
    })
    path = tmp_path / "policy.json"
    monkeypatch.setattr(updater, "LOCAL_POLICY", path)
    assert policy_signals(frame, 0.7, 0.10, 0.003).tolist() == ["SELL"]
    assert _precision(frame, 0.7, 0.10, 0.003)["precision"] == 1.0
    for sell in (0.0, 0.09999, np.nan):
        with pytest.raises(ValueError):
            policy_signals(frame, 0.7, sell, 0.003)
        with pytest.raises(ValueError):
            _precision(frame, 0.7, sell, 0.003)
        with pytest.raises(ValueError):
            updater._write_policy({**updater.DEFAULT, "sell_probability_threshold": sell})
    assert not path.exists()


def test_oof_selection_returns_only_servable_thresholds():
    oof = pd.DataFrame({
        "target_date": pd.bdate_range("2026-01-05", periods=10).repeat(3),
        "probability_up": 0.10, "predicted_return": -0.01,
        "actual_return": -0.02, "eligible_for_action": True,
    })
    policy, tuning = tune_policy_on_oof(oof)
    assert not policy["abstain_all"]
    assert policy["sell_probability_threshold"] >= 0.10
    assert all(row["policy"]["sell_probability_threshold"] >= 0.10 for row in tuning["top_candidates"])


@pytest.mark.parametrize("sell", [0.0, 0.10])
def test_serving_warns_only_on_fallback(tmp_path, monkeypatch, caplog, sell):
    path = tmp_path / "policy.json"
    path.write_text(json.dumps({"samples": 80, "buy_probability_threshold": 0.7,
                                "sell_probability_threshold": sell, "min_expected_return": 0.003}))
    monkeypatch.setattr(serving, "LOCAL_POLICY", path)
    monkeypatch.setattr(serving, "_signal_policy_cache", None)
    policy = serving._signal_policy()
    if sell == 0:
        assert policy == {"status": "DEFAULT", "samples": 0, **updater.DEFAULT}
        assert "fallback to DEFAULT" in caplog.text and "SELL=0.0" in caplog.text
    else:
        assert policy["sell_probability_threshold"] == 0.10
        assert "fallback" not in caplog.text


@pytest.mark.parametrize("sessions", [0, 1, 20])
def test_update_never_copies_invalid_existing_policy(tmp_path, monkeypatch, sessions, caplog):
    invalid = {"samples": 62086, "status": "UNCHANGED_TARGET_NOT_MET", "live_use_approved": True,
               "buy_probability_threshold": 0.70, "sell_probability_threshold": 0.0, "min_expected_return": 0.003}
    data = pd.DataFrame({
        "decision_timestamp": pd.bdate_range("2026-01-01", periods=sessions).repeat(80),
        "probability_up_next_session": 0.10, "predicted_return_next_session": -0.01,
        "actual_direction_d1": "UP",
    })
    uploads = []

    class LocalStore:
        def upload_or_update(self, path, remote, mime_type):
            uploads.append(json.loads(path.read_text()))

    monkeypatch.setattr(sys, "argv", ["delivery_policy_update.py"])
    monkeypatch.setattr(updater, "_load_existing", lambda: invalid)
    monkeypatch.setattr(updater, "_join", lambda: data)
    monkeypatch.setattr(updater, "LOCAL_POLICY", tmp_path / "policy.json")
    monkeypatch.setattr(updater, "GoogleDriveStore", LocalStore)
    updater.main()
    saved = json.loads(updater.LOCAL_POLICY.read_text())
    assert all(saved[key] == value for key, value in updater.DEFAULT.items())
    assert "live_use_approved" not in saved
    assert "fallback to DEFAULT" in caplog.text
    assert uploads == ([saved] if sessions == 20 else [])
    if sessions == 20:
        assert saved["status"] == "UNCHANGED_TARGET_NOT_MET"
        assert saved["baseline_holdout_actions"] == 6 * 80
