from __future__ import annotations

import pandas as pd
import pytest

import all_nse_delivery_model as serving
from delivery_validation_diagnostics import (
    ACTIVE_DELIVERY_MODEL_VERSIONS, V1, V2, CANDIDATE_V2, _chronological_metrics, build_report,
)


@pytest.fixture(autouse=True)
def local_policy(monkeypatch, tmp_path):
    path = tmp_path / "policy.json"
    path.write_text('{"samples": 80, "sell_probability_threshold": 0.4}')
    monkeypatch.setattr(serving, "LOCAL_POLICY", path)
    monkeypatch.setattr(serving, "_signal_policy_cache", None)


def _frames(n: int, model_version: str, quality_gate: bool):
    preds = []
    vals = []
    for i in range(n):
        pid = f"pred-{i}"
        preds.append({
            "prediction_id": pid,
            "symbol": f"SYM{i % 5}",
            "mode": "Delivery",
            "decision_timestamp": (pd.Timestamp("2026-01-01T15:30:00Z") + pd.Timedelta(days=i)).isoformat(),
            "probability_up_next_session": 0.9,
            "predicted_return_next_session": 0.01,
            "production_data_quality_gate": quality_gate,
            "production_data_quality_score": 1.0 if quality_gate else 0.0,
            "model_version": model_version,
            "decision_engine_version": "test-engine",
        })
        vals.append({
            "prediction_id": pid,
            "actual_direction_d1": "UP",
            "actual_d1_return": 0.01,
            "validation_status": "VALIDATED",
        })
    return pd.DataFrame(preds), pd.DataFrame(vals)


def test_legacy_model_successes_cannot_pass_active_model_scorecard():
    preds, vals = _frames(3, "2026.09-stage2", True)
    report = build_report(preds, vals)
    assert report["status"] == "NO_ACTIVE_MODEL_DATA"
    assert report["all_validated_all_versions_diagnostic_only"]["samples"] == 3
    assert report["active_model_scored_samples"] == 0
    assert report["all_validated"]["samples"] == 0


def test_active_model_with_zero_quality_approved_rows_cannot_pass():
    active_version = sorted(ACTIVE_DELIVERY_MODEL_VERSIONS)[0]
    preds, vals = _frames(12, active_version, False)
    report = build_report(preds, vals)
    assert report["status"] == "NO_QUALITY_APPROVED_DATA"
    assert report["active_model_scored_samples"] == 12
    assert report["quality_approved_active_samples"] == 0


def test_seven_active_rows_are_not_enough_to_claim_target_accuracy():
    active_version = sorted(ACTIVE_DELIVERY_MODEL_VERSIONS)[0]
    preds, vals = _frames(7, active_version, True)
    report = build_report(preds, vals)
    assert report["status"] == "INSUFFICIENT_HISTORY"
    assert report["history_sufficient"] is False
    assert report["scored_samples"] == 7


def test_future_active_targets_are_pending_not_missing_accuracy_data():
    active_version = sorted(ACTIVE_DELIVERY_MODEL_VERSIONS)[0]
    active_preds, _ = _frames(12, active_version, True)
    active_preds["prediction_id"] = "active-" + active_preds["prediction_id"].astype(str)
    active_preds["prediction_for_date"] = "2026-10-21"

    legacy_preds, legacy_vals = _frames(3, "2026.09-stage2", True)
    preds = pd.concat([active_preds, legacy_preds], ignore_index=True)
    report = build_report(
        preds,
        legacy_vals,
        latest_official_eod_date="2026-10-19",
    )

    assert report["status"] == "ACTIVE_MODEL_AWAITING_MATURITY"
    assert report["active_model_prediction_count"] == 12
    assert report["active_model_scored_samples"] == 0
    assert report["active_model_matured_prediction_count"] == 0
    assert report["active_model_waiting_for_target_count"] == 12
    assert report["all_validated_all_versions_diagnostic_only"]["samples"] == 3
    assert "unscored until their official target bars arrive" in report["diagnosis"]


def test_matured_active_targets_without_validations_remain_a_hard_gap():
    active_version = sorted(ACTIVE_DELIVERY_MODEL_VERSIONS)[0]
    preds, _ = _frames(4, active_version, True)
    preds["prediction_for_date"] = "2026-10-19"

    report = build_report(
        preds,
        pd.DataFrame(),
        latest_official_eod_date="2026-10-19",
    )

    assert report["status"] == "ACTIVE_MODEL_OUTCOME_GAP"
    assert report["active_model_prediction_count"] == 4
    assert report["active_model_matured_prediction_count"] == 4
    assert report["active_model_waiting_for_target_count"] == 0
    assert report["active_model_scored_samples"] == 0


def test_missing_decision_timestamp_uses_target_date_fallback_for_scoring():
    active_version = sorted(ACTIVE_DELIVERY_MODEL_VERSIONS)[0]
    preds, vals = _frames(80, active_version, True)
    preds["decision_timestamp"] = None
    preds["prediction_for_date"] = pd.date_range(
        "2026-06-01", periods=80, freq="B"
    ).strftime("%Y-%m-%d")

    report = build_report(
        preds,
        vals,
        latest_official_eod_date="2026-10-21",
    )

    assert report["status"] == "OOS_HISTORY_AVAILABLE_TARGET_UNPROVEN"
    assert report["joined_active_missing_decision_timestamp_count"] == 80
    assert report["joined_active_rows_scored_using_target_date_fallback"] == 80
    assert report["joined_active_rows_without_usable_ordering_date"] == 0
    assert report["joined_active_model_validated_rows_after_time_resolution"] == 80
    assert report["active_model_scored_samples"] == 80
    assert report["quality_approved_active_samples"] == 80


def test_missing_decision_and_target_dates_are_reported_as_timestamp_gap():
    active_version = sorted(ACTIVE_DELIVERY_MODEL_VERSIONS)[0]
    preds, vals = _frames(4, active_version, True)
    preds["decision_timestamp"] = None

    report = build_report(preds, vals, latest_official_eod_date="2026-10-21")

    assert report["status"] == "ACTIVE_MODEL_TIMESTAMP_GAP"
    assert report["joined_active_model_validated_rows"] == 4
    assert report["joined_active_model_validated_rows_after_time_resolution"] == 0
    assert report["active_model_scored_samples"] == 0
    assert "both a parseable decision_timestamp and a usable prediction_for_date" in report["diagnosis"]

def test_large_monitoring_sample_still_does_not_claim_holdout_target():
    active_version = sorted(ACTIVE_DELIVERY_MODEL_VERSIONS)[0]
    preds, vals = _frames(80, active_version, True)
    report = build_report(preds, vals)
    assert report["status"] == "OOS_HISTORY_AVAILABLE_TARGET_UNPROVEN"
    assert report["action_precision_target_met_on_monitoring_sample"] is True
    assert "later chronological holdout" in report["target_interpretation"]


def test_join_normalizes_prediction_ids_after_numeric_to_string_coercion():
    active_version = sorted(ACTIVE_DELIVERY_MODEL_VERSIONS)[0]
    preds, vals = _frames(80, active_version, True)
    integer_ids = list(range(1000, 1080))
    preds["prediction_id"] = integer_ids
    vals["prediction_id"] = [str(value) for value in integer_ids]

    report = build_report(preds, vals)

    assert report["prediction_validation_id_intersection_count"] == 80
    assert report["active_model_validation_id_intersection_count"] == 80
    assert report["active_model_validated_id_intersection_count"] == 80
    assert report["joined_validated_rows_before_metrics"] == 80
    assert report["joined_active_model_validated_rows"] == 80
    assert report["active_model_scored_samples"] == 80
    assert report["quality_approved_active_samples"] == 80
    assert report["status"] == "OOS_HISTORY_AVAILABLE_TARGET_UNPROVEN"


def test_chronological_metrics_missing_endpoints_are_null():
    rows = pd.DataFrame({
        "direction": ["UP"], "decision_timestamp": [pd.NaT],
        "signal": ["BUY"], "realised": [0.01],
    })
    metrics = _chronological_metrics(rows)
    assert metrics["samples"] == 1
    assert metrics["first_timestamp"] is None
    assert metrics["last_timestamp"] is None


def test_version_quality_and_chronological_holdout_are_independent():
    preds, vals = _frames(46, V2, True)
    preds.loc[40:41, "model_version"] = V1
    preds.loc[42:43, "model_version"] = CANDIDATE_V2
    preds.loc[44:45, "model_version"] = "legacy"
    preds["decision_timestamp"] = pd.bdate_range("2026-01-01", periods=23, tz="Asia/Kolkata").repeat(2)
    preds["probability_up_next_session"] = [0.9, 0.1] * 14 + [0.1, 0.9] * 6 + [0.9, 0.1] * 3
    preds["predicted_return_next_session"] = [0.01, -0.01] * 23
    vals["actual_direction_d1"] = ["UP", "DOWN"] * 23
    vals["actual_d1_return"] = [0.01, -0.01] * 23
    preds["production_data_quality_gate"] = [True] * 28 + ["False"] * 10 + [None] * 2 + [True] * 6
    report = build_report(preds.iloc[::-1], vals)
    groups = report["serving_policy_diagnostics"]["by_model_version"]
    v2 = groups["replacement_v2"]
    scores = v2["chronological"]
    assert scores["all_states"]["samples"] == 40
    assert scores["all_states"]["roc_auc"] == pytest.approx(0.70)
    assert scores["approved"]["roc_auc"] == 1.0
    assert scores["rejected"]["roc_auc"] == 0.0
    assert scores["rejected"]["samples"] == 10
    assert scores["unknown"]["samples"] == 2
    assert v2["holdout_sessions"] == 6
    assert v2["chronological_holdout"]["all_states"]["samples"] == 12
    assert v2["chronological_holdout"]["all_states"]["roc_auc"] == 0.0
    assert v2["chronological_holdout"]["approved"]["roc_auc"] is None
    pooled = groups["pooled_replacement_v1_v2"]["chronological"]["all_states"]
    assert pooled["samples"] == 42 and pooled["roc_auc"] == pytest.approx(15 / 21)
    assert groups["replacement_v1"]["chronological_holdout"] is None
    assert groups["candidate_v2"]["chronological"]["all_states"]["samples"] == 2


def test_effective_policy_counts_gated_actions_and_distinguishes_flat_returns(caplog):
    preds, vals = _frames(6, V2, True)
    preds["probability_up_next_session"] = [0.8, 0.65, 0.1, 0.3, 0.95, 0.1]
    preds["predicted_return_next_session"] = [0.01, 0.01, -0.01, -0.01, 0.01, -0.01]
    preds.loc[4, "production_data_quality_gate"] = False
    vals["actual_direction_d1"] = ["UP", "DOWN", "FLAT", "UP", "UP", "DOWN"]
    vals["actual_d1_return"] = [0.01, -0.01, -0.002, 0.01, 0.01, -0.01]
    policy = {"samples": 80, "buy_probability_threshold": 0.7,
              "sell_probability_threshold": 0.1, "min_expected_return": 0.003}
    result = build_report(preds, vals, signal_policy=policy)["serving_policy_diagnostics"]
    scores = result["by_model_version"]["replacement_v2"]["chronological"]
    assert scores["all_states"]["BUY"]["trades"] == 1
    assert scores["rejected"]["BUY"]["trades"] == 0
    assert scores["approved"]["SELL"] == {"trades": 2, "precision": 0.5, "return_samples": 2, "hit_rate": 1.0}
    assert scores["approved"]["samples"] == 4
    policy["sell_probability_threshold"] = 0.0
    fallback = build_report(preds, vals, signal_policy=policy)["serving_policy_diagnostics"]
    assert fallback["effective_policy"]["status"] == "DEFAULT"
    assert "fallback to DEFAULT" in caplog.text
    scores = fallback["by_model_version"]["replacement_v2"]["chronological"]["approved"]
    assert scores["SELL"]["trades"] == 3
    assert scores["BUY"] == {"trades": 2, "precision": 0.5, "return_samples": 2, "hit_rate": 0.5}
