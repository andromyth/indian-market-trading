#!/usr/bin/env python3
"""Generate an automated OOS diagnostic for the Delivery prediction ledger."""
from __future__ import annotations
import json
from datetime import date, datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from all_nse_delivery_model import _signal_policy
from delivery_policy_update import _date_block_split
from delivery_quality_gate import _known_binary
from delivery_signal_policy import DEFAULT, policy_actions, resolve_policy
from persistent_store import GoogleDriveStore
from prediction_ledger import load_records, load_validation_records, normalize_ist_timestamp
from delivery_decision_deep_audit import _json_clean
from probability_calibration import apply_probability_calibration, brier_score, fit_platt, log_loss
from prediction_validation import ValidationConfig, validation_status_for_sample_count

REMOTE="features/daily/DELIVERY_VALIDATION_DIAGNOSTICS.json"
LOCAL=Path("/tmp/DELIVERY_VALIDATION_DIAGNOSTICS.json")

DIAGNOSTICS_SCHEMA_VERSION = "2.0"
MIN_TARGET_VALIDATION_SAMPLES = 80
MIN_TARGET_ACTIONS = 30
TARGET_ACTION_PRECISION = 0.80
V1 = "2026-all-nse-delivery-multifactor-59-replacement-v1"
V2 = "2026-all-nse-delivery-multifactor-59-replacement-v2"
CANDIDATE_V2 = "2026-all-nse-delivery-multifactor-59-candidate-v2"
ACTIVE_DELIVERY_MODEL_VERSIONS = {V1, V2, CANDIDATE_V2}

def _evaluate(x):
    x=x.copy()
    required={"probability_up_next_session","predicted_return_next_session","actual_direction_d1"}
    if x.empty or not required.issubset(x.columns):
        return {"samples":0}
    p=pd.to_numeric(x["probability_up_next_session"],errors="coerce")
    r=pd.to_numeric(x["predicted_return_next_session"],errors="coerce")
    actual=x["actual_direction_d1"].astype(str).str.upper()
    valid=actual.isin(["UP","DOWN"]) & np.isfinite(p) & np.isfinite(r)
    x=x[valid].copy()
    if x.empty:
        return {"samples":0}
    p=pd.to_numeric(x["probability_up_next_session"],errors="coerce")
    r=pd.to_numeric(x["predicted_return_next_session"],errors="coerce")
    actual=x["actual_direction_d1"].astype(str).str.upper()
    y=actual.map({"UP":1,"DOWN":0}).astype(float)
    # Preserve the historical fixed-policy series for comparison.
    signal=policy_actions(p, r, DEFAULT["buy_probability_threshold"],
                          DEFAULT["sell_probability_threshold"], DEFAULT["min_expected_return"])
    action=np.isin(signal,["BUY","SELL"])
    correct=((signal=="BUY")&(y==1))|((signal=="SELL")&(y==0))
    out={
      "samples":int(len(x)),
      "roc_auc":float(roc_auc_score(y,p)) if y.nunique()==2 else None,
      "brier_score":float(((p-y)**2).mean()),
      "directional_accuracy":float((p.ge(0.5)==y.eq(1)).mean()),
      "action_precision":float(correct[action].mean()) if action.any() else None,
      "action_coverage":float(action.mean()),
      "buy_count":int((signal=="BUY").sum()),
      "sell_count":int((signal=="SELL").sum()),
      "hold_count":int((signal=="HOLD").sum()),
      "mean_actual_return":pd.to_numeric(x["actual_d1_return"],errors="coerce").mean() if "actual_d1_return" in x else None,
    }
    return out


def _chronological_metrics(rows):
    """Rows are already ordered and de-duplicated. FLAT has no binary AUC label."""
    binary = rows.loc[rows["direction"].isin(["UP", "DOWN"])]
    y = binary["direction"].eq("UP")
    first = binary["decision_timestamp"].iloc[0] if len(binary) else None
    last = binary["decision_timestamp"].iloc[-1] if len(binary) else None
    result = {
        "samples": len(binary),
        "roc_auc": float(roc_auc_score(y, binary["p"])) if y.nunique() == 2 else None,
        "first_timestamp": first.isoformat() if pd.notna(first) else None,
        "last_timestamp": last.isoformat() if pd.notna(last) else None,
    }
    for side, expected, sign in (("BUY", "UP", 1), ("SELL", "DOWN", -1)):
        trades = rows.loc[rows["signal"].eq(side)]
        returns = trades["realised"].dropna()
        result[side] = {
            "trades": len(trades),
            "precision": float(trades["direction"].eq(expected).mean()) if len(trades) else None,
            "return_samples": len(returns),
            "hit_rate": float((sign * returns > 0).mean()) if len(returns) else None,
        }
    return result


def _quality_metrics(rows):
    return {
        "approved": _chronological_metrics(rows.loc[rows["gate"].eq(1)]),
        "rejected": _chronological_metrics(rows.loc[rows["gate"].eq(0)]),
        "unknown": _chronological_metrics(rows.loc[rows["gate"].isna()]),
        "all_states": _chronological_metrics(rows),
    }


def _serving_diagnostics(active, policy):
    """Replay the effective policy on resolved, validated Delivery outcomes."""
    rows = active.reindex(columns=[
        "model_version", "_metrics_order_timestamp", "production_data_quality_gate",
        "probability_up_next_session", "predicted_return_next_session", "actual_direction_d1",
        "actual_d1_return",
    ]).rename(columns={
        "_metrics_order_timestamp": "decision_timestamp", "production_data_quality_gate": "gate",
        "probability_up_next_session": "p", "predicted_return_next_session": "r",
        "actual_direction_d1": "direction", "actual_d1_return": "realised",
    })
    for col in ("p", "r", "realised"):
        rows[col] = pd.to_numeric(rows[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
    rows["direction"] = rows["direction"].astype(str).str.strip().str.upper()
    rows = rows.loc[rows["direction"].isin(["UP", "DOWN", "FLAT"])].dropna(subset=["p", "r"])
    rows["gate"] = rows["gate"].map(_known_binary)
    rows["signal"] = policy_actions(
        rows["p"], rows["r"], policy["buy_probability_threshold"],
        policy["sell_probability_threshold"], policy["min_expected_return"],
    )
    rows.loc[~rows["gate"].eq(1), "signal"] = "DATA INSUFFICIENT"
    groups = {}
    for name, versions in (
        ("replacement_v1", [V1]), ("replacement_v2", [V2]),
        ("pooled_replacement_v1_v2", [V1, V2]), ("candidate_v2", [CANDIDATE_V2]),
    ):
        cohort = rows.loc[rows["model_version"].isin(versions)]
        split, sessions, holdout_sessions = _date_block_split(cohort)
        groups[name] = {
            "model_versions": versions,
            "sessions": sessions,
            "chronological": _quality_metrics(cohort),
            "holdout_sessions": holdout_sessions,
            "chronological_holdout": _quality_metrics(split[1]) if split else None,
        }
    return {
        "effective_policy": policy,
        "ordering": "decision_timestamp with prediction_for_date fallback, split by IST session",
        "holdout": "Later 30% of sessions within each cohort using the updater's history minimums. Descriptive replay.",
        "precision": "Share of approved trades matching the validated direction, including FLAT as a miss.",
        "hit_rate": "Share with positive signed actual_d1_return among trades with finite returns.",
        "by_model_version": groups,
    }


def _ledger_times(values):
    """Ledger timestamps without offsets are IST. Reject malformed timestamps."""
    def parse(value):
        try:
            return normalize_ist_timestamp(value)
        except (ValueError, TypeError, OverflowError):
            return pd.NaT

    unique = values.dropna().unique()
    return pd.to_datetime(values.map({v: parse(v) for v in unique}), errors="coerce", utc=True)


def _preopen_revisions(predictions):
    cols = ["prediction_id", "symbol", "model_version", "prediction_for_date", "decision_timestamp",
            "created_at", "created_timestamp", "prediction_revision", "probability_up_next_session",
            "predicted_return_next_session", "production_data_quality_gate", "quality_gate_block_reasons",
            "production_data_quality_gate_reasons", "signal_reason", "signal_policy"]
    rows = predictions.reindex(columns=cols).copy()
    rows["symbol"] = rows["symbol"].astype("string").str.strip().str.upper()
    rows["session"] = _ledger_times(rows["prediction_for_date"]).dt.tz_convert("Asia/Kolkata").dt.normalize()
    decision = _ledger_times(rows["decision_timestamp"])
    created = rows["created_at"].fillna(rows["created_timestamp"])
    available = _ledger_times(created).where(created.notna(), decision)
    rows["decision_timestamp"] = decision.where(rows["decision_timestamp"].notna(), available)
    rows["available"] = available
    rows["revision"] = pd.to_numeric(rows["prediction_revision"], errors="coerce").fillna(0)
    opening = rows["session"] + pd.Timedelta(hours=9, minutes=15)
    eligible = rows.loc[rows["symbol"].ne("") & rows["prediction_id"].notna()
                        & rows["decision_timestamp"].lt(opening) & available.lt(opening)]
    # Select before joining validations: a pending revision must never resurrect an old one.
    latest = eligible.sort_values(["available", "revision", "prediction_id"]).drop_duplicates(
        ["symbol", "session", "model_version"], keep="last"
    )
    return latest, len(eligible)


def _fundamentals_only(value):
    reason = "FUNDAMENTALS_STATE_UNKNOWN"
    if isinstance(value, str):
        if value.strip() == reason:
            return True
        try:
            value = json.loads(value)
        except ValueError:
            return False
    return isinstance(value, (tuple, list, np.ndarray)) and len(value) == 1 and str(value[0]) == reason


def _calibration_summary(rows):
    result = {"rows": len(rows)}
    for name, subset, label in (
        ("positive_return", rows.dropna(subset=["realised"]), "positive"),
        ("validated_up", rows, "up"),
    ):
        p, y = subset["p"], subset[label]
        result[name] = {
            "samples": len(p),
            "mean_p_up": float(p.mean()) if len(p) else None,
            "rate": float(y.mean()) if len(p) else None,
            "error_pp": float(100 * (p.mean() - y.mean())) if len(p) else None,
            "brier_score": brier_score(p, y),
            "log_loss": log_loss(p, y),
        }
    return result


def _replay_metrics(rows, policy):
    rows = rows.sort_values("decision_timestamp").copy()
    rows["signal"] = policy_actions(rows["p"], rows["r"], policy["buy_probability_threshold"],
                                    policy["sell_probability_threshold"], policy["min_expected_return"])
    result = _chronological_metrics(rows)
    result.update(_calibration_summary(rows))
    for side in ("BUY", "SELL"):
        result[side]["calibration"] = _calibration_summary(rows.loc[rows["signal"].eq(side)])
    return result


def _session_metrics(rows):
    binary = rows.loc[rows["direction"].isin(["UP", "DOWN"])]
    aucs = [float(roc_auc_score(group["up"], group["p"]))
            for _, group in binary.groupby("session") if group["up"].nunique() == 2]
    bins = (rows["p"] * 10).astype(int).clip(upper=9)
    return {
        **_calibration_summary(rows),
        "sessions": int(rows["session"].nunique()),
        "pooled_roc_auc": float(roc_auc_score(binary["up"], binary["p"])) if binary["up"].nunique() == 2 else None,
        "auc_sessions": len(aucs),
        "mean_session_roc_auc": float(np.mean(aucs)) if aucs else None,
        "median_session_roc_auc": float(np.median(aucs)) if aucs else None,
        "bins": [{"lower": i / 10, "upper": (i + 1) / 10, **_calibration_summary(group)}
                 for i, group in rows.groupby(bins)],
    }


def _shadow_platt(rows):
    """Freeze the calibration and policy before the first holdout decision."""
    split, sessions, holdout_sessions = _date_block_split(rows.assign(decision_timestamp=rows["session"]))
    report = {"sessions": sessions, "holdout_sessions": holdout_sessions, "status": "INSUFFICIENT_HISTORY"}
    if not split:
        return report
    train, test = (rows.loc[part.index] for part in split)
    purge = train["session"].max()
    first_decision = test["decision_timestamp"].min()
    close = train["session"] + pd.Timedelta(hours=15, minutes=30)
    fit = train.loc[train["session"].lt(purge) & close.lt(first_decision)
                    & train["available"].lt(first_decision) & train["label_time"].lt(first_decision)]
    report.update({"purged_session": purge.date().isoformat(), "fit_rows": len(fit),
                   "fit_sessions": int(fit["session"].nunique()), "holdout_rows": len(test),
                   "first_holdout_session": test["session"].min().date().isoformat(),
                   "first_holdout_decision": first_decision.isoformat()})
    spec = fit_platt(fit["p"], fit["positive"])
    if spec is None:
        return {**report, "status": "FIT_UNAVAILABLE"}
    # Today's adaptive policy may have seen holdout labels. Freeze a logged pre-split policy.
    last = fit.sort_values("available").iloc[-1]
    policy = resolve_policy(last["signal_policy"]) if isinstance(last["signal_policy"], dict) else DEFAULT
    raw = _replay_metrics(test, policy)
    calibrated = _replay_metrics(test.assign(p=apply_probability_calibration(test["p"], spec)), policy)
    return {
        **report, "status": "EVALUATED", "last_fit_session": fit["session"].max().date().isoformat(),
        "last_fit_label": fit["label_time"].max().isoformat(), "policy": policy,
        "fit": spec, "raw": raw, "calibrated": calibrated,
        "improvement": {name: {metric: raw[name][metric] - calibrated[name][metric]
                               for metric in ("brier_score", "log_loss")}
                        for name in ("positive_return", "validated_up")},
    }


def _calibration_diagnostics(predictions, validations, policy):
    latest, eligible = _preopen_revisions(predictions)
    values = validations.reindex(columns=["prediction_id", "validation_status", "actual_d1_return",
                                          "actual_direction_d1", "validated_at"])
    values = values.loc[values["validation_status"].astype(str).str.strip().str.upper().eq("VALIDATED")]
    rows = latest.merge(values, on="prediction_id", how="inner")
    for short, column in (("p", "probability_up_next_session"), ("r", "predicted_return_next_session"),
                          ("realised", "actual_d1_return")):
        rows[short] = pd.to_numeric(rows[column], errors="coerce").replace([np.inf, -np.inf], np.nan)
    rows["direction"] = rows["actual_direction_d1"].astype(str).str.strip().str.upper()
    rows = rows.loc[rows["direction"].isin(["UP", "DOWN", "FLAT"]) & rows["p"].between(0, 1)].copy()
    rows["up"] = rows["direction"].eq("UP")
    rows["positive"] = rows["realised"].gt(0)
    rows["gate"] = rows["production_data_quality_gate"].map(_known_binary)
    reasons = rows["quality_gate_block_reasons"].fillna(rows["production_data_quality_gate_reasons"])
    rows["sole_reason"] = reasons.fillna(rows["signal_reason"]).map(_fundamentals_only)
    rows["label_time"] = _ledger_times(rows["validated_at"]).where(
        rows["validated_at"].notna(), rows["session"] + pd.Timedelta(hours=15, minutes=30)
    )
    groups = {}
    for name, version in (("replacement_v1", V1), ("replacement_v2", V2), ("candidate_v2", CANDIDATE_V2)):
        cohort = rows.loc[rows["model_version"].eq(version)]
        approved = cohort.loc[cohort["gate"].eq(1)]
        rejected = cohort.loc[cohort["gate"].eq(0) & cohort["sole_reason"]]
        groups[name] = {
            "model_version": version,
            "all_states": _session_metrics(cohort),
            "approved": {**_session_metrics(approved), "replay": _replay_metrics(approved.dropna(subset=["r"]), policy)},
            "fundamentals_unknown_only_shadow": {
                **_session_metrics(rejected), "replay": _replay_metrics(rejected.dropna(subset=["r"]), policy),
            },
            "shadow_platt": _shadow_platt(approved.dropna(subset=["r", "realised"])),
        }
    return {
        "advisory_only": True, "preopen_rows": eligible, "latest_revisions": len(latest),
        "duplicates_removed": eligible - len(latest), "scored_rows": len(rows),
        "selection": (
            "Latest created revision per symbol, target session and model before 09:15 IST. "
            "Decision time if creation absent."
        ),
        "auc": "UP vs DOWN, excluding FLAT. Session averages weight each two-class target session equally.",
        "calibration": (
            "Nonempty deciles [lower, upper), including 1 in the final bin. Error in pp = mean P(UP) "
            "minus observed rate. Validated UP includes FLAT as a miss."
        ),
        "shadow": (
            "Fit on approved rows with target actual_d1_return > 0. Purge one target session and late "
            "labels before the final 30%. Missing validation times use target close. Freeze last fit "
            "policy or DEFAULT. Improvement = raw minus calibrated loss."
        ),
        "by_model_version": groups,
    }


def _score_input_coverage(frame: pd.DataFrame) -> dict:
    """Explain why joined outcomes may or may not be scorable."""
    rows = int(len(frame))
    p = pd.to_numeric(
        frame.get("probability_up_next_session", pd.Series(np.nan, index=frame.index)),
        errors="coerce",
    )
    r = pd.to_numeric(
        frame.get("predicted_return_next_session", pd.Series(np.nan, index=frame.index)),
        errors="coerce",
    )
    actual = (
        frame.get("actual_direction_d1", pd.Series(pd.NA, index=frame.index))
        .astype("string").str.strip().str.upper()
    )
    valid_direction = actual.isin(["UP", "DOWN"])
    complete = p.notna() & r.notna() & valid_direction
    coverage = {
        "rows": rows,
        "probability_non_null": int(p.notna().sum()),
        "predicted_return_non_null": int(r.notna().sum()),
        "actual_direction_up_or_down": int(valid_direction.sum()),
        "complete_score_input_rows": int(complete.sum()),
        "actual_direction_counts": {
            str(k): int(v) for k, v in actual.fillna("<MISSING>").value_counts(dropna=False).items()
        },
    }
    if "production_data_quality_gate" in frame.columns:
        coverage["quality_gate_approved_rows"] = int(
            frame["production_data_quality_gate"].map(_gate_pass).sum()
        )
    else:
        coverage["quality_gate_approved_rows"] = 0
    return coverage


def _gate_pass(value) -> bool:
    """Treat unknown data-quality state as unapproved."""
    if value is None or pd.isna(value):
        return False
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "pass", "ready"}
    try:
        return bool(int(value))
    except (TypeError, ValueError, OverflowError):
        return False


def _iso_date(value):
    """Parse a date-like field without assuming a missing value is current."""
    if value is None or str(value).strip() == "":
        return None
    parsed = pd.to_datetime(value, errors="coerce")
    if pd.isna(parsed):
        return None
    return parsed.date().isoformat()


def _normalise_prediction_ids(values: pd.Series) -> pd.Series:
    """Make ledger IDs comparable across JSON/Parquet type coercions."""
    ids = values.astype("string").str.strip()
    return ids.mask(ids.isna() | ids.eq("") | ids.str.lower().isin({"nan", "none", "<na>"}), pd.NA)


def build_report(
    preds: pd.DataFrame,
    vals: pd.DataFrame,
    *,
    latest_official_eod_date: str | date | None = None,
    signal_policy: dict | None = None,
) -> dict:
    """Score completed outcomes, distinguishing un-matured forecasts from data gaps."""
    rolling_health_minimum = int(ValidationConfig().minimum_health_samples)
    minimum = MIN_TARGET_VALIDATION_SAMPLES
    eod_day = _iso_date(latest_official_eod_date)
    report = {
        "prediction_ledger_input_rows": int(len(preds)),
        "validation_ledger_input_rows": int(len(vals)),
        "delivery_prediction_rows": 0,
        "delivery_prediction_unique_id_count": 0,
        "validation_unique_id_count": 0,
        "prediction_validation_id_intersection_count": 0,
        "active_model_validation_id_intersection_count": 0,
        "active_model_validated_id_intersection_count": 0,
        "joined_validation_rows_before_status_filter": 0,
        "joined_validated_rows_before_metrics": 0,
        "joined_active_model_validated_rows": 0,
        "joined_active_model_validated_rows_after_time_resolution": 0,
        "joined_active_missing_decision_timestamp_count": 0,
        "joined_active_rows_scored_using_target_date_fallback": 0,
        "joined_active_rows_without_usable_ordering_date": 0,
        "active_model_score_input_coverage_before_time_filter": {},
        "quality_approved_active_score_input_coverage_before_time_filter": {},
        "duplicate_validation_rows_collapsed": 0,
        "diagnostics_schema_version": DIAGNOSTICS_SCHEMA_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "NO_DATA",
        "status_scope": "quality-approved predictions from the active ALL-NSE 59-feature Delivery model",
        "minimum_samples_required": minimum,
        "minimum_rolling_health_samples": rolling_health_minimum,
        "target_action_precision": TARGET_ACTION_PRECISION,
        "minimum_target_actions": MIN_TARGET_ACTIONS,
        "active_model_versions_expected": sorted(ACTIVE_DELIVERY_MODEL_VERSIONS),
        "latest_official_eod_date": eod_day,
        "active_model_prediction_count": 0,
        "active_model_target_date_min": None,
        "active_model_target_date_max": None,
        "active_model_targets_with_known_date": 0,
        "active_model_matured_prediction_count": None,
        "active_model_waiting_for_target_count": None,
        "active_model_scored_samples": 0,
        "quality_approved_active_samples": 0,
        "history_sufficient": False,
    }
    if preds.empty or "prediction_id" not in preds.columns:
        report["diagnosis"] = "No prediction rows with stable IDs are available."
        return report
    if "mode" not in preds.columns:
        report["diagnosis"] = "Prediction ledger has no mode field; refusing to score an ambiguous population."
        return report

    p_all = preds[preds["mode"].astype(str).str.strip().str.lower().eq("delivery")].copy()
    p_all["prediction_id"] = _normalise_prediction_ids(p_all["prediction_id"])
    report["delivery_prediction_rows"] = int(len(p_all))
    report["delivery_prediction_unique_id_count"] = int(p_all["prediction_id"].nunique(dropna=True))
    if "model_version" in p_all.columns:
        p_all["model_version"] = p_all["model_version"].astype(str)
        active_prediction_mask = p_all["model_version"].isin(ACTIVE_DELIVERY_MODEL_VERSIONS)
    else:
        active_prediction_mask = pd.Series(False, index=p_all.index)
    active_predictions = p_all.loc[active_prediction_mask].copy()
    report["active_model_prediction_count"] = int(len(active_predictions))
    report["active_models_seen"] = (
        sorted(set(active_predictions["model_version"].dropna().astype(str)))
        if "model_version" in active_predictions.columns else []
    )

    target_dates = pd.Series(index=active_predictions.index, dtype="object")
    if "prediction_for_date" in active_predictions.columns:
        target_dates = active_predictions["prediction_for_date"].map(_iso_date)
    known_targets = target_dates.notna()
    report["active_model_targets_with_known_date"] = int(known_targets.sum())
    if bool(known_targets.any()):
        parsed_known = sorted(target_dates.loc[known_targets].tolist())
        report["active_model_target_date_min"] = parsed_known[0]
        report["active_model_target_date_max"] = parsed_known[-1]
    if eod_day is not None:
        report["active_model_matured_prediction_count"] = int(
            (target_dates.notna() & target_dates.le(eod_day)).sum()
        )
        report["active_model_waiting_for_target_count"] = int(
            (target_dates.notna() & target_dates.gt(eod_day)).sum()
        )

    if p_all.empty:
        report["diagnosis"] = "No Delivery prediction rows are available to score."
        return report

    cols = [
        "prediction_id", "symbol", "decision_timestamp", "prediction_for_date",
        "probability_up_next_session", "predicted_return_next_session",
        "production_data_quality_gate", "production_data_quality_score",
        "model_version", "engine_version", "decision_engine_version",
    ]
    p = p_all[[col for col in cols if col in p_all.columns]].copy()
    vcols = ["prediction_id", "actual_direction_d1", "actual_d1_return", "validation_status", "validated_at"]
    if vals.empty or "prediction_id" not in vals.columns:
        v = pd.DataFrame(columns=vcols)
    else:
        v = vals[[col for col in vcols if col in vals.columns]].copy()
        if "prediction_id" not in v.columns:
            v["prediction_id"] = pd.Series(dtype="object")
        v["prediction_id"] = _normalise_prediction_ids(v["prediction_id"])
        v = v.loc[v["prediction_id"].notna()].copy()
        report["validation_unique_id_count"] = int(v["prediction_id"].nunique(dropna=True))
        if "validated_at" in vals.columns:
            # Preserve the most recent state per prediction ID if a legacy ledger
            # contains repeated validation rows. NaT sorts before real timestamps.
            order = pd.to_datetime(vals.loc[v.index, "validated_at"], errors="coerce", utc=True)
            v["_validation_sort_order"] = order
            v = v.sort_values("_validation_sort_order", kind="mergesort", na_position="first")
        before = int(len(v))
        v = v.drop_duplicates("prediction_id", keep="last")
        report["duplicate_validation_rows_collapsed"] = before - int(len(v))
        v = v.drop(columns=["_validation_sort_order"], errors="ignore")
    p["prediction_id"] = _normalise_prediction_ids(p["prediction_id"])
    prediction_ids = set(p["prediction_id"].dropna().astype(str))
    validation_ids = set(v["prediction_id"].dropna().astype(str))
    active_ids = set(active_predictions["prediction_id"].dropna().astype(str))
    validated_ids = (
        set(v.loc[v["validation_status"].astype(str).str.strip().str.upper().eq("VALIDATED"), "prediction_id"].dropna().astype(str))
        if "validation_status" in v.columns else set()
    )
    report["prediction_validation_id_intersection_count"] = int(len(prediction_ids & validation_ids))
    report["active_model_validation_id_intersection_count"] = int(len(active_ids & validation_ids))
    report["active_model_validated_id_intersection_count"] = int(len(active_ids & validated_ids))
    x = p.merge(v, on="prediction_id", how="inner")
    report["joined_validation_rows_before_status_filter"] = int(len(x))
    if "validation_status" in x.columns:
        x = x[x["validation_status"].astype(str).str.strip().str.upper().eq("VALIDATED")].copy()
    report["joined_validated_rows_before_metrics"] = int(len(x))
    if "model_version" in x.columns:
        report["joined_active_model_validated_rows"] = int(
            x["model_version"].astype(str).isin(ACTIVE_DELIVERY_MODEL_VERSIONS).sum()
        )
    # Historical ledger revisions can have valid, ID-aligned actual outcomes but
    # lack a parseable decision_timestamp. Use the explicit target-session date
    # only as a diagnostic ordering fallback; never rewrite the stored decision
    # timestamp or infer an outcome from a later/non-target bar.
    if "model_version" in x.columns:
        active_before_time_resolution = x["model_version"].astype(str).isin(ACTIVE_DELIVERY_MODEL_VERSIONS)
    else:
        active_before_time_resolution = pd.Series(False, index=x.index)
    active_joined_raw = x.loc[active_before_time_resolution].copy()
    if "production_data_quality_gate" in active_joined_raw.columns:
        quality_active_joined_raw = active_joined_raw.loc[
            active_joined_raw["production_data_quality_gate"].map(_gate_pass)
        ].copy()
    else:
        quality_active_joined_raw = active_joined_raw.iloc[0:0].copy()
    report["active_model_score_input_coverage_before_time_filter"] = _score_input_coverage(
        active_joined_raw
    )
    report["quality_approved_active_score_input_coverage_before_time_filter"] = _score_input_coverage(
        quality_active_joined_raw
    )

    if "decision_timestamp" in x.columns:
        decision_ts = pd.to_datetime(x["decision_timestamp"], errors="coerce", utc=True)
    else:
        decision_ts = pd.Series(pd.NaT, index=x.index, dtype="datetime64[ns, UTC]")
    if "prediction_for_date" in x.columns:
        target_order_ts = pd.to_datetime(x["prediction_for_date"], errors="coerce", utc=True)
    else:
        target_order_ts = pd.Series(pd.NaT, index=x.index, dtype="datetime64[ns, UTC]")
    fallback_mask = decision_ts.isna() & target_order_ts.notna()
    metric_order_ts = decision_ts.where(decision_ts.notna(), target_order_ts)

    report["joined_active_missing_decision_timestamp_count"] = int(
        (active_before_time_resolution & decision_ts.isna()).sum()
    )
    report["joined_active_rows_scored_using_target_date_fallback"] = int(
        (active_before_time_resolution & fallback_mask).sum()
    )
    report["joined_active_rows_without_usable_ordering_date"] = int(
        (active_before_time_resolution & metric_order_ts.isna()).sum()
    )

    x["_metrics_order_timestamp"] = metric_order_ts
    x = x.loc[x["_metrics_order_timestamp"].notna()].copy()
    report["joined_active_model_validated_rows_after_time_resolution"] = int(
        x["model_version"].astype(str).isin(ACTIVE_DELIVERY_MODEL_VERSIONS).sum()
        if "model_version" in x.columns else 0
    )
    x = x.sort_values("_metrics_order_timestamp").drop_duplicates("prediction_id", keep="last")
    if "model_version" in x.columns:
        x["model_version"] = x["model_version"].astype(str)
        active_mask = x["model_version"].isin(ACTIVE_DELIVERY_MODEL_VERSIONS)
    else:
        active_mask = pd.Series(False, index=x.index)
    active = x.loc[active_mask].copy()
    legacy = x.loc[~active_mask].copy()
    policy = _signal_policy() if signal_policy is None else resolve_policy(signal_policy)
    report["serving_policy_diagnostics"] = _serving_diagnostics(active, policy)
    report["calibration_and_session_diagnostics"] = _calibration_diagnostics(active_predictions, v, policy)
    if "production_data_quality_gate" in active.columns:
        quality_active = active.loc[active["production_data_quality_gate"].map(_gate_pass)].copy()
    else:
        quality_active = active.iloc[0:0].copy()

    active_metrics = _evaluate(active)
    quality_metrics = _evaluate(quality_active)
    all_metrics = _evaluate(x)
    legacy_metrics = _evaluate(legacy)
    active_count = int(active_metrics.get("samples", 0))
    quality_count = int(quality_metrics.get("samples", 0))

    if active_count == 0:
        joined_active_before_order = int(report.get("joined_active_model_validated_rows", 0))
        joined_active_after_order = int(
            report.get("joined_active_model_validated_rows_after_time_resolution", 0)
        )
        if joined_active_before_order > 0 and joined_active_after_order == 0:
            status = "ACTIVE_MODEL_TIMESTAMP_GAP"
            diagnosis = (
                "Validated active-model prediction/outcome IDs joined, but every joined row lacked "
                "both a parseable decision_timestamp and a usable prediction_for_date for chronological "
                "ordering. Restore those timestamps/target dates before claiming accuracy."
            )
        elif joined_active_after_order > 0:
            status = "ACTIVE_MODEL_SCORE_INPUT_GAP"
            coverage = report.get("active_model_score_input_coverage_before_time_filter", {})
            diagnosis = (
                "Validated active-model prediction/outcome rows joined and were chronologically ordered, "
                "but none had all required scoring inputs (probability_up_next_session, "
                "predicted_return_next_session, and actual_direction_d1=UP/DOWN). "
                f"Score-input coverage: {json.dumps(coverage, sort_keys=True, default=str)}"
            )
        else:
            matured_count = report["active_model_matured_prediction_count"]
            waiting_count = report["active_model_waiting_for_target_count"]
            known_count = report["active_model_targets_with_known_date"]
            active_prediction_count = report["active_model_prediction_count"]
            if (
                active_prediction_count > 0
                and eod_day is not None
                and known_count == active_prediction_count
                and matured_count == 0
                and waiting_count == active_prediction_count
            ):
                status = "ACTIVE_MODEL_AWAITING_MATURITY"
                diagnosis = (
                    "Active-model forecasts are present, but every known target session is later "
                    "than the latest official EOD date. No active-model accuracy score is available "
                    "yet; these forecasts remain unscored until their official target bars arrive."
                )
            elif active_prediction_count > 0 and eod_day is not None and (matured_count or 0) > 0:
                status = "ACTIVE_MODEL_OUTCOME_GAP"
                diagnosis = (
                    "Active-model forecasts have target sessions at or before the latest official "
                    "EOD date, but no validated outcomes were joined for the active model. Repair "
                    "the prediction-ID/validation persistence or target-bar coverage before claiming accuracy."
                )
            else:
                status = "NO_ACTIVE_MODEL_DATA"
                diagnosis = (
                    "No completed outcomes from the active ALL-NSE 59-feature Delivery model were found, "
                    "and the available target-date evidence is insufficient to classify this as a normal maturity wait."
                )
    elif quality_count == 0:
        status = "NO_QUALITY_APPROVED_DATA"
        diagnosis = "Active-model outcomes exist, but none passed the production data-quality gate. Do not claim accuracy; repair PIT/data-readiness gates first."
    elif quality_count < minimum:
        status = "INSUFFICIENT_HISTORY"
        diagnosis = f"Only {quality_count} quality-approved active-model outcomes are available; at least {minimum} are required for policy evaluation. Seven outcomes can support short rolling monitoring, but not a reliable 80-90% accuracy claim."
    else:
        status = "OOS_HISTORY_AVAILABLE_TARGET_UNPROVEN"
        diagnosis = "Sufficient sample history exists to evaluate the policy, but this diagnostic is not itself a sealed holdout. Require the OOS-gated policy updater's later chronological holdout before claiming the 80% target."

    quality_all = x.loc[x["production_data_quality_gate"].map(_gate_pass)] if "production_data_quality_gate" in x.columns else x.iloc[0:0]
    report.update({
        "status": status,
        "history_sufficient": quality_count >= minimum,
        "scored_samples": quality_count,
        "active_model_scored_samples": active_count,
        "quality_approved_active_samples": quality_count,
        "all_validated": quality_metrics,
        "recent_30": _evaluate(quality_active.tail(30)),
        "recent_60": _evaluate(quality_active.tail(60)),
        "recent_120": _evaluate(quality_active.tail(120)),
        "all_validated_all_versions_diagnostic_only": all_metrics,
        "legacy_model_metrics_diagnostic_only": legacy_metrics,
        "active_model_all_quality_states": active_metrics,
        "quality_approved_all_versions_diagnostic_only": _evaluate(quality_all),
        "action_precision_target_met_on_monitoring_sample": bool(
            quality_metrics.get("action_precision") is not None
            and (quality_metrics.get("buy_count", 0) + quality_metrics.get("sell_count", 0)) >= MIN_TARGET_ACTIONS
            and quality_metrics["action_precision"] >= TARGET_ACTION_PRECISION
        ),
        "target_interpretation": "Monitoring precision is descriptive only; target success must be demonstrated by a later chronological holdout with enough BUY/SELL actions.",
        "active_model_outcome_versions_seen": sorted(set(active["model_version"].dropna().astype(str))) if "model_version" in active.columns else [],
        "legacy_models_seen": sorted(set(legacy["model_version"].dropna().astype(str))) if "model_version" in legacy.columns else [],
        "decision_engines": sorted(set(x["decision_engine_version"].dropna().astype(str))) if "decision_engine_version" in x.columns else [],
        "symbols": int(active["symbol"].nunique()) if "symbol" in active.columns else 0,
        "diagnosis": diagnosis,
    })
    return _json_clean(report)

def main():
    preds = pd.DataFrame(load_records())
    vals = pd.DataFrame(load_validation_records())
    report = build_report(preds, vals)
    payload = json.dumps(report, indent=2, default=str, allow_nan=False)
    LOCAL.write_text(payload, encoding="utf-8")
    g = GoogleDriveStore()
    g.upload_or_update(LOCAL, REMOTE, mime_type="application/json")
    print(payload)


if __name__ == "__main__":
    main()
