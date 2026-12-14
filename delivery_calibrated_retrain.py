"""Offline paired next-session evaluation. No artifact, ledger or policy writes."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import roc_auc_score

from colab_build_all_nse_delivery_multifactor_candidate import _delivery_estimators
from delivery_quality_gate import quality_gate_reasons
from delivery_signal_policy import BUY_P, SELL_P, MIN_EXPECTED_RETURN, policy_actions
from multifactor_data_layer_v2 import FEATURES_59, READINESS_COLUMNS
from prediction_validation import ValidationConfig
from probability_calibration import apply_probability_calibration, brier_score, fit_platt, log_loss
from purged_walk_forward import purged_chronological_split

RETURN = "target_return_next_session"
TOLERANCE = ValidationConfig().hold_tolerance_pct
COST_BPS = (25, 30)
BLOCK = 10  # decision sessions per calibration or walk-forward block


def _metrics(rows, p, predicted):
    actual = rows[RETURN].to_numpy(dtype=float)
    actions = policy_actions(p, predicted, BUY_P, SELL_P, MIN_EXPECTED_RETURN)
    result = {
        "rows": len(p), "sessions": int(rows.session.nunique()),
        "probability": {"min": float(p.min()), "max": float(p.max()), "mean": float(p.mean()),
                        "std": float(p.std()), "range": float(np.ptp(p))},
    }
    groups = list(rows.groupby("session").indices.values())
    spreads = [float(np.ptp(p[i])) for i in groups]
    result["probability"].update(mean_session_range=float(np.mean(spreads)),
                                 median_session_range=float(np.median(spreads)))
    for name, threshold in (("positive_return", 0.0), ("validated_up", TOLERANCE)):
        y = (actual > threshold).astype(int)
        aucs = [float(roc_auc_score(y[i], p[i])) for i in groups if np.unique(y[i]).size == 2]
        briers = [brier_score(p[i], y[i]) for i in groups]
        losses = [log_loss(p[i], y[i]) for i in groups]
        result[name] = {
            "up_above": threshold, "up_rate": float(y.mean()),
            "accuracy_at_0_5": float(((p >= .5) == y).mean()),
            "brier_score": brier_score(p, y), "log_loss": log_loss(p, y),
            "mean_session_brier_score": float(np.mean(briers)),
            "median_session_brier_score": float(np.median(briers)),
            "mean_session_log_loss": float(np.mean(losses)),
            "median_session_log_loss": float(np.median(losses)),
            "auc_sessions": len(aucs),
            "mean_session_roc_auc": float(np.mean(aucs)) if aucs else None,
            "median_session_roc_auc": float(np.median(aucs)) if aucs else None,
        }
    for side, sign in (("BUY", 1), ("SELL", -1)):
        signed = sign * actual[actions == side]
        gross = float(signed.mean() * 10000) if signed.size else None
        result[side] = {
            "trades": len(signed),
            "precision": float((signed > TOLERANCE).mean()) if signed.size else None,
            "hit_rate": float((signed > 0).mean()) if signed.size else None,
            "mean_gross_bps": gross,
            "mean_net_bps": {str(cost): gross - cost if signed.size else None for cost in COST_BPS},
        }
    return result


def _compare_fold(history, test):
    # Reserve the same calibration tail for both arms. A label at either
    # boundary is unavailable, even if the corresponding decision was earlier.
    start = test.session.min()
    eligible = history.loc[(history.session < start) & (history.target_session < start)]
    sessions = np.sort(eligible.session.unique())
    if len(sessions) <= BLOCK:
        raise ValueError("Insufficient history for disjoint fit and calibration sessions")
    boundary = sessions[-BLOCK]
    fit = eligible.loc[(eligible.session < boundary) & (eligible.target_session < boundary)]
    calibration = eligible.loc[eligible.session >= boundary]
    y = (fit[RETURN] > 0).astype(int)
    if y.nunique() != 2:
        raise ValueError("Purged fit requires both return classes")

    x = fit[FEATURES_59]
    xt = test[FEATURES_59]
    baseline, reg = _delivery_estimators()
    candidate = clone(baseline).set_params(model__class_weight=None)
    raw = baseline.fit(x, y).predict_proba(xt)[:, 1]
    # Hold the return filter fixed so only probability changes affect signals.
    predicted = reg.fit(x, fit[RETURN]).predict(xt)
    bounds = x.quantile([.01, .99])

    def clipped(frame):
        return frame[FEATURES_59].clip(bounds.iloc[0], bounds.iloc[1], axis=1).astype("float32")

    candidate.fit(clipped(fit), y)
    cal_p = candidate.predict_proba(clipped(calibration))[:, 1]
    spec = fit_platt(cal_p, calibration[RETURN] > 0)
    adjusted = apply_probability_calibration(candidate.predict_proba(clipped(test))[:, 1], spec)
    # A near-separable calibration block can itself produce extreme logits.
    bounded = np.clip(adjusted, .02, .98)
    report = {
        "fit_rows": len(fit), "last_fit_target": fit._target_timestamp.max().isoformat(),
        "first_calibration_decision": calibration.decision_timestamp.min().isoformat(),
        "last_calibration_target": calibration._target_timestamp.max().isoformat(),
        "calibration_rows": len(calibration), "platt": spec,
        "calibration_status": "FITTED" if spec else "FIT_UNAVAILABLE_UNWEIGHTED_FALLBACK",
        "first_test_decision": test.decision_timestamp.min().isoformat(),
        "last_test_decision": test.decision_timestamp.max().isoformat(),
        "test_rows": len(test), "candidate_probabilities_clipped": int((bounded != adjusted).sum()),
    }
    ready = list(READINESS_COLUMNS.values())
    approved = test[ready].apply(lambda row: not quality_gate_reasons(row), axis=1).to_numpy()
    for name, p in (("replacement_v2", raw), ("candidate", bounded)):
        metrics = _metrics(test, p, predicted)
        metrics["approved"] = (_metrics(test.loc[approved], p[approved], predicted[approved])
                               if approved.any() else None)
        report[name] = metrics
    return report


def compare_recipes(frame):
    """Three expanding folds followed by one frozen 60-calendar-day holdout."""
    cols = ["decision_timestamp", "_target_timestamp", RETURN, *READINESS_COLUMNS.values()]
    data = frame[cols].copy()
    for col in ("decision_timestamp", "_target_timestamp"):
        data[col] = pd.to_datetime(data[col], utc=True, errors="coerce")
    data[RETURN] = pd.to_numeric(data[RETURN], errors="coerce")
    data["session"] = data.decision_timestamp.dt.tz_convert("Asia/Kolkata").dt.normalize()
    data["target_session"] = data._target_timestamp.dt.tz_convert("Asia/Kolkata").dt.normalize()
    with np.errstate(over="ignore"):
        x = frame[FEATURES_59].apply(pd.to_numeric, errors="coerce").astype("float32")
    data = pd.concat([data, x.replace([np.inf, -np.inf], np.nan)], axis=1)
    data = data.loc[np.isfinite(data[RETURN]) & (data.target_session > data.session)]
    dev, holdout, audit = purged_chronological_split(
        data, decision_column="session", target_column="target_session", cutoff_days=60,
    )
    del data, x, frame
    sessions = np.sort(dev.session.unique())
    if len(sessions) <= 4 * BLOCK:
        raise ValueError("Insufficient pre-holdout sessions for walk-forward evaluation")
    folds = []
    for dates in np.split(sessions[-3 * BLOCK:], 3):
        folds.append(_compare_fold(dev, dev.loc[dev.session.isin(dates)]))
    return {
        "horizon": "next_session", "split": audit,
        "candidate": {"class_weight": None, "fit_quantiles": [.01, .99], "probability_bounds": [.02, .98]},
        "policy": {"buy_min": BUY_P, "sell_max": SELL_P, "min_expected_return": MIN_EXPECTED_RETURN},
        "side_metrics": "Precision requires a signed move above 0.5%. Hit rate requires a positive signed move. SELL is directional only.",
        "round_trip_cost_bps": list(COST_BPS),
        "cost_assumption": "Illustrative all-in costs include 20 bps STT, 1.5 bps stamp duty and an allowance for fees, DP and slippage.",
        "walk_forward": folds, "final_holdout": _compare_fold(dev, holdout),
    }
