"""Fail-closed live-input and feature-coverage guards for stock signals.

These guards validate data availability, not model profitability. They are
intentionally small and dependency-light so they can be unit-tested offline.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np
import pandas as pd

IST = "Asia/Kolkata"
MIN_LIVE_FEATURE_COVERAGE = 0.70
MAX_LIVE_BAR_AGE_SECONDS = 5 * 60
DEFAULT_MAX_MODEL_AGE_DAYS = 14
DEFAULT_MAX_ONE_SIDED_FRACTION = 0.95


def feature_coverage_fraction(frame: pd.DataFrame | None, features: Iterable[str]) -> float:
    """Return finite numeric coverage for the final row over named model features.

    Missing columns count as missing inputs. NaN, +/-inf and non-numeric values
    also count as missing; the function never imputes feature values.
    """
    columns = list(dict.fromkeys(str(c) for c in features if str(c)))
    if frame is None or frame.empty or not columns:
        return 0.0
    selected = frame.reindex(columns=columns)
    numeric = selected.apply(pd.to_numeric, errors="coerce")
    values = numeric.to_numpy(dtype=float, na_value=np.nan)
    finite = np.isfinite(values)
    if finite.shape[0] == 0 or finite.shape[1] == 0:
        return 0.0
    return float(finite[-1].mean())


def latest_completed_bar_status(
    frame: pd.DataFrame | None,
    now: Any = None,
    *,
    bar_minutes: int = 1,
    max_age_seconds: int = MAX_LIVE_BAR_AGE_SECONDS,
    require_current_session: bool = True,
) -> dict[str, Any]:
    """Check that the latest completed bar is from today and sufficiently fresh.

    Naive timestamps are interpreted as India Standard Time. The index holds
    opening timestamps, and a bar is complete at its opening time plus its interval.
    """
    now_ts = pd.Timestamp.now(tz=IST) if now is None else pd.Timestamp(now)
    now_ts = now_ts.tz_localize(IST) if now_ts.tzinfo is None else now_ts.tz_convert(IST)

    if frame is None or frame.empty:
        return {"ok": False, "status": "NO_DATA", "reason": "No benchmark candles returned."}

    try:
        idx = pd.DatetimeIndex(pd.to_datetime(frame.index, errors="coerce"))
        idx = idx[~idx.isna()]
        if idx.empty:
            return {"ok": False, "status": "INVALID_TIMESTAMPS", "reason": "No valid benchmark candle timestamps."}
        idx = idx.tz_localize(IST) if idx.tz is None else idx.tz_convert(IST)
    except Exception as exc:
        return {
            "ok": False,
            "status": "INVALID_TIMESTAMPS",
            "reason": f"Cannot normalize benchmark timestamps: {type(exc).__name__}: {exc}",
        }

    if bar_minutes <= 0:
        raise ValueError("bar_minutes must be positive")
    duration = pd.Timedelta(minutes=bar_minutes)
    completed = idx[idx + duration <= now_ts]
    if completed.empty:
        return {"ok": False, "status": "WAITING_FOR_BAR", "reason": "No completed benchmark candle is available."}

    latest = pd.Timestamp(completed.max())
    # Allow one full interval for the current bar to form. Preserve the
    # existing age report and freshness window for one-minute consumers.
    age_seconds = max(0.0, float((now_ts - latest).total_seconds()))
    max_start_age = max_age_seconds + int(duration.total_seconds()) - 60
    base = {
        "latest_candle_ist": latest.isoformat(),
        "age_seconds": age_seconds,
        "max_age_seconds": int(max_start_age),
    }

    if require_current_session and latest.date() != now_ts.date():
        return {
            **base,
            "ok": False,
            "status": "STALE_SESSION",
            "reason": f"Benchmark candle is from {latest.date()}, not the current session {now_ts.date()}.",
        }
    if age_seconds > max_start_age:
        return {
            **base,
            "ok": False,
            "status": "STALE",
            "reason": f"Latest benchmark candle is {age_seconds / 60:.1f} minutes old; maximum allowed is {max_start_age / 60:.1f} minutes.",
        }

    return {**base, "ok": True, "status": "PASS", "reason": None}


def target_session_is_underway(
    target_session_date: Any,
    now: Any = None,
    holidays: Iterable[Any] = (),
) -> bool:
    """Return whether a forecast's target NSE session is currently in regular hours.

    Used to prevent a prior-close Delivery forecast for today's session from
    being shown as a current live BUY/SELL after the session has started.
    """
    now_ts = pd.Timestamp.now(tz=IST) if now is None else pd.Timestamp(now)
    now_ts = now_ts.tz_localize(IST) if now_ts.tzinfo is None else now_ts.tz_convert(IST)

    try:
        target = pd.Timestamp(target_session_date).date()
    except Exception:
        return False
    if target != now_ts.date() or now_ts.weekday() >= 5:
        return False

    holiday_dates = set()
    for value in holidays:
        try:
            holiday_dates.add(pd.Timestamp(value).date())
        except Exception:
            continue
    if target in holiday_dates:
        return False

    local_time = now_ts.time().replace(tzinfo=None)
    return pd.Timestamp("09:15").time() <= local_time < pd.Timestamp("15:30").time()


def assess_horizon_completeness(
    horizons: Mapping[Any, Mapping[str, Any]],
    required_horizons: Iterable[int] = (5, 15, 30),
) -> dict[str, Any]:
    """Require a numeric model probability for each horizon shown as live output."""
    required = list(required_horizons)
    missing: list[int] = []
    details: list[str] = []
    all_missing_because_no_champion = True

    for horizon in required:
        item = horizons.get(horizon, horizons.get(str(horizon), {})) or {}
        probability = pd.to_numeric(item.get("probability_up"), errors="coerce")
        valid_probability = pd.notna(probability) and np.isfinite(float(probability))
        if valid_probability:
            all_missing_because_no_champion = False
            continue
        missing.append(int(horizon))
        reason = str(item.get("reason") or item.get("signal_reason") or "NO_PROBABILITY")
        details.append(f"+{horizon}m: {reason}")
        if reason != "NO_CHAMPION":
            all_missing_because_no_champion = False

    if not missing:
        return {"status": "PASS", "missing_horizons": [], "reason": None}

    status = "NO_VALIDATED_MODEL" if all_missing_because_no_champion else "INCOMPLETE_HORIZONS"
    return {
        "status": status,
        "missing_horizons": missing,
        "reason": "Required live horizon output unavailable — " + "; ".join(details),
    }


def check_degenerate_probabilities(
    probabilities: Iterable[float],
    *,
    min_rows: int = 5,
    max_one_sided_fraction: float = DEFAULT_MAX_ONE_SIDED_FRACTION,
    buy_threshold: float = 0.55,
    sell_threshold: float = 0.45,
    min_std: float = 1e-4,
) -> dict[str, Any]:
    """Block degenerate or collapsed batch probability outputs before signal emission."""
    probs = np.asarray(list(probabilities), dtype=float)
    if probs.size == 0:
        return {"ok": False, "status": "EMPTY", "reason": "No probability predictions returned."}
    if not np.all(np.isfinite(probs)):
        return {"ok": False, "status": "NON_FINITE", "reason": "Model returned NaN or infinite probabilities."}
    if probs.size < max(1, int(min_rows)):
        return {
            "ok": True,
            "status": "PASS",
            "reason": None,
            "count": int(probs.size),
            "mean": float(np.mean(probs)),
            "std": float(np.std(probs)),
        }

    buy_frac = float((probs >= float(buy_threshold)).mean())
    sell_frac = float((probs <= float(sell_threshold)).mean())
    one_sided_action = max(buy_frac, sell_frac)
    above_half = float((probs > 0.5).mean())
    below_half = float((probs < 0.5).mean())
    one_sided_half = max(above_half, below_half)
    mean_p = float(np.mean(probs))
    std_p = float(np.std(probs))

    base = {
        "count": int(probs.size),
        "mean": mean_p,
        "std": std_p,
        "buy_fraction": buy_frac,
        "sell_fraction": sell_frac,
    }
    if one_sided_action > float(max_one_sided_fraction):
        return {
            **base,
            "ok": False,
            "status": "DEGENERATE_ONE_SIDED",
            "reason": (
                f"Degenerate live probability output: {one_sided_action:.1%} of {probs.size} symbols "
                f"exceed actionable one-sided limit ({max_one_sided_fraction:.0%})."
            ),
        }
    if std_p < float(min_std):
        return {
            **base,
            "ok": False,
            "status": "DEGENERATE_COLLAPSED",
            "reason": f"Degenerate live probability output: probability std={std_p:.6f} is collapsed.",
        }
    if one_sided_half > float(max_one_sided_fraction):
        return {
            **base,
            "ok": False,
            "status": "DEGENERATE_ONE_SIDED",
            "reason": (
                f"Degenerate live probability output: {one_sided_half:.1%} of {probs.size} symbols "
                f"fall on one side of 0.5 (>{max_one_sided_fraction:.0%})."
            ),
        }
    return {**base, "ok": True, "status": "PASS", "reason": None}


def check_model_freshness(
    training_end_exclusive: Any,
    *,
    now: Any = None,
    max_age_days: int = DEFAULT_MAX_MODEL_AGE_DAYS,
) -> dict[str, Any]:
    """Ensure a model manifest's training cutoff is within ``max_age_days``."""
    if not training_end_exclusive:
        return {
            "ok": False,
            "status": "UNKNOWN_MODEL_AGE",
            "age_days": None,
            "max_age_days": int(max_age_days),
            "reason": "Model manifest is missing training_end_exclusive timestamp.",
        }
    try:
        end_ts = pd.Timestamp(training_end_exclusive)
        end_ts = end_ts.tz_localize("UTC") if end_ts.tzinfo is None else end_ts.tz_convert("UTC")
        now_ts = pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now)
        now_ts = now_ts.tz_localize("UTC") if now_ts.tzinfo is None else now_ts.tz_convert("UTC")
    except Exception as exc:
        return {
            "ok": False,
            "status": "INVALID_MODEL_TIMESTAMP",
            "age_days": None,
            "max_age_days": int(max_age_days),
            "reason": f"Invalid model training timestamp: {type(exc).__name__}: {exc}",
        }

    age_days = max(0, int((now_ts - end_ts).total_seconds() // 86400))
    if age_days > int(max_age_days):
        return {
            "ok": False,
            "status": "STALE_MODEL",
            "age_days": age_days,
            "max_age_days": int(max_age_days),
            "reason": (
                f"Model artifact is {age_days} days old (training_end_exclusive={end_ts.isoformat()}); "
                f"maximum allowed is {int(max_age_days)} days."
            ),
        }
    return {
        "ok": True,
        "status": "PASS",
        "age_days": age_days,
        "max_age_days": int(max_age_days),
        "reason": None,
    }


def approved_mis_inputs(root, now):
    """Only a separately approved local release can supply evidence. Never scan candidates."""
    import json
    from pathlib import Path

    directory = Path(root) / "approved_liquid_mis"
    try:
        verdict = json.loads((directory / "verdict.json").read_text(encoding="utf-8"))
        roster = json.loads((directory / f"eligibility_{now:%Y-%m-%d}.json").read_text(encoding="utf-8"))
        if isinstance(verdict, dict) and isinstance(roster, dict):
            return verdict, roster
    except (OSError, ValueError, TypeError):
        pass
    return {}, {}


def gate_mis_signal(row, now, verdict, eligibility, news_status=None, news_checked=None):
    """Last write guard, after calibration and fallback. No implicit release or live conversion."""
    def timestamp(value):
        try:
            return pd.Timestamp(value).tz_convert(IST) if value else pd.NaT
        except (TypeError, ValueError, OverflowError):
            return pd.NaT

    def number(key):
        try:
            val = eligibility.get(key)
            if isinstance(val, bool):
                return np.nan
            x = float(val)
            return x if np.isfinite(x) else np.nan
        except (KeyError, TypeError, ValueError, OverflowError):
            return np.nan

    eligibility = eligibility if isinstance(eligibility, Mapping) else {}
    verdict = verdict if isinstance(verdict, Mapping) else {}
    now = pd.Timestamp(now).tz_convert(IST)
    day = now.normalize()
    decision = timestamp(row.get("decision_timestamp"))
    checks = verdict.get("checks")
    required = {"liquid_net_positive_after_35bps", "liquid_t_stat_ok", "both_sides_net_positive",
                "concentration_ok", "exit_label_coverage_ok", "no_lookahead", "permutation_ok",
                "shuffled_control_ok", "benchmark_coverage_ok", "rolling_update_ok", "full_score_coverage"}
    blocked = []
    if not (verdict.get("verdict") == "PASS" and verdict.get("live_approved") is True
            and verdict.get("universe_mode") == "liquid_mis" and verdict.get("execution") == "entry_lag_1bar"
            and verdict.get("horizon") == "session_exit" and verdict.get("missing_outcomes") == 0
            and isinstance(checks, dict) and required.issubset(checks) and all(v is True for v in checks.values())
            and all(isinstance(row.get(k), str) and row[k] and row[k] == verdict.get(k)
                    for k in ("model_version", "feature_sha256", "model_sha256"))
            and all(len(row[k]) == 64 and set(row[k]) <= set("0123456789abcdef")
                    for k in ("feature_sha256", "model_sha256"))):
        blocked.append("NO_MATCHING_APPROVED_MIS_VERDICT")
    if not (row.get("prediction_horizon") == "session_exit" and row.get("execution") == "entry_lag_1bar"
            and timestamp(row.get("target_timestamp_utc")) == day + pd.Timedelta(minutes=910)
            and day + pd.Timedelta(minutes=560) <= decision <= now < day + pd.Timedelta(minutes=885)
            and decision == now.floor("5min") and row.get("prediction_health_status") == "PASS"
            and row.get("data_limited") is False and not row.get("calibration_applied")
            and not row.get("is_fallback")):
        blocked.append("ADVISORY_HORIZON_OR_UNVERIFIED_INFERENCE")
    checked = timestamp(news_checked)
    if not (news_status == "FRESH" and now - pd.Timedelta(minutes=75) <= checked <= decision):
        blocked.append("STALE_OR_UNKNOWN_NEWS")
    if not (row.get("symbol") and eligibility.get("symbol") == row.get("symbol")
            and eligibility.get("session") == str(day.date())
            and day <= timestamp(eligibility.get("as_of")) < day + pd.Timedelta(minutes=555)
            and number("adtv_20d_inr") >= 25e7 and number("prev_close") >= 100
            and 0 <= number("zero_vol_bar_share_20d") <= .02 and eligibility.get("is_fno") is True
            and eligibility.get("is_mis_eligible") is True
            and all(eligibility.get(k) is False for k in ("is_asm", "is_gsm", "is_t2t"))):
        blocked.append("MISSING_OR_INELIGIBLE_PIT_ROSTER")
    signal = row.get("signal")
    row["signal_advisory"] = signal
    row["mis_gate"] = "|".join(blocked) or "PASS"
    row["signal_is_tradable"] = not blocked and signal in ("BUY", "SELL")
    if not row["signal_is_tradable"]:
        row["signal"] = "ABSTAIN" if signal == "ABSTAIN" else "HOLD"
    if "signal_calibrated" in row:
        row.setdefault("calibrated_signal_advisory", row["signal_calibrated"])
        row["signal_calibrated"] = "HOLD"
