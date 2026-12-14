import pandas as pd

from live_signal_guards import (
    MIN_LIVE_FEATURE_COVERAGE,
    assess_horizon_completeness,
    check_degenerate_probabilities,
    check_model_freshness,
    feature_coverage_fraction,
    latest_completed_bar_status,
    target_session_is_underway,
)


def test_live_bar_guard_accepts_fresh_completed_current_session_bar():
    now = pd.Timestamp("2026-10-12 12:47:30", tz="Asia/Kolkata")
    frame = pd.DataFrame(
        {"close": [858.0]},
        index=pd.DatetimeIndex(["2026-10-12 12:45:00"], tz="Asia/Kolkata"),
    )
    result = latest_completed_bar_status(frame, now)
    assert result["ok"] is True
    assert result["status"] == "PASS"
    assert result["age_seconds"] == 150.0


def test_live_bar_guard_rejects_old_bar():
    now = pd.Timestamp("2026-10-12 12:47:30", tz="Asia/Kolkata")
    frame = pd.DataFrame(
        {"close": [858.0]},
        index=pd.DatetimeIndex(["2026-10-12 12:40:00"], tz="Asia/Kolkata"),
    )
    result = latest_completed_bar_status(frame, now)
    assert result["ok"] is False
    assert result["status"] == "STALE"


def test_five_minute_open_stamped_bar_waits_until_its_end():
    start = pd.Timestamp("2026-10-12 12:45:00", tz="Asia/Kolkata")
    frame = pd.DataFrame({"close": [858.0]}, index=[start])
    forming = latest_completed_bar_status(frame, start + pd.Timedelta(minutes=4, seconds=59), bar_minutes=5)
    closed = latest_completed_bar_status(frame, start + pd.Timedelta(minutes=5), bar_minutes=5)
    assert forming["status"] == "WAITING_FOR_BAR"
    assert closed["status"] == "PASS"


def test_live_bar_guard_rejects_previous_session_even_if_clock_is_wrong():
    now = pd.Timestamp("2026-10-12 12:47:30", tz="Asia/Kolkata")
    frame = pd.DataFrame(
        {"close": [858.0]},
        index=pd.DatetimeIndex(["2026-10-09 15:29:00"], tz="Asia/Kolkata"),
    )
    result = latest_completed_bar_status(frame, now)
    assert result["ok"] is False
    assert result["status"] == "STALE_SESSION"


def test_feature_coverage_counts_missing_columns_non_numeric_and_infinite_as_missing():
    frame = pd.DataFrame({"a": [1.0], "b": [float("inf")], "c": ["bad"]})
    coverage = feature_coverage_fraction(frame, ["a", "b", "c", "missing"])
    assert coverage == 0.25
    assert MIN_LIVE_FEATURE_COVERAGE == 0.70


def test_horizon_guard_requires_all_displayed_horizons():
    horizons = {
        5: {"probability_up": 0.61, "signal": "ABSTAIN"},
        15: {"probability_up": 0.58, "signal": "HOLD"},
        30: {"signal": "ABSTAIN", "reason": "NO_CHAMPION"},
    }
    result = assess_horizon_completeness(horizons)
    assert result["status"] == "INCOMPLETE_HORIZONS"
    assert result["missing_horizons"] == [30]


def test_horizon_guard_does_not_mark_missing_champions_as_pass():
    horizons = {
        5: {"signal": "ABSTAIN", "reason": "NO_CHAMPION"},
        15: {"signal": "ABSTAIN", "reason": "NO_CHAMPION"},
        30: {"signal": "ABSTAIN", "reason": "NO_CHAMPION"},
    }
    result = assess_horizon_completeness(horizons)
    assert result["status"] == "NO_VALIDATED_MODEL"



def test_delivery_forecast_is_in_progress_only_during_its_target_session():
    now = pd.Timestamp("2026-10-12 12:00:00", tz="Asia/Kolkata")
    assert target_session_is_underway("2026-10-12", now) is True
    assert target_session_is_underway("2026-10-13", now) is False


def test_delivery_forecast_is_not_in_progress_before_open_or_on_holiday():
    premarket = pd.Timestamp("2026-10-12 09:14:00", tz="Asia/Kolkata")
    during = pd.Timestamp("2026-10-12 12:00:00", tz="Asia/Kolkata")
    assert target_session_is_underway("2026-10-12", premarket) is False
    assert target_session_is_underway("2026-10-12", during, holidays=["2026-10-12"]) is False


def test_degenerate_probability_guard_blocks_one_sided_and_collapsed_batches():
    one_sided = [0.97, 0.98, 0.99, 0.96, 1.00, 0.995]
    res1 = check_degenerate_probabilities(one_sided)
    assert res1["ok"] is False
    assert res1["status"] == "DEGENERATE_ONE_SIDED"

    collapsed = [0.51, 0.51, 0.51, 0.51, 0.51]
    res2 = check_degenerate_probabilities(collapsed)
    assert res2["ok"] is False
    assert res2["status"] == "DEGENERATE_COLLAPSED"

    healthy = [0.47, 0.49, 0.51, 0.53, 0.48, 0.56]
    res3 = check_degenerate_probabilities(healthy)
    assert res3["ok"] is True
    assert res3["status"] == "PASS"


def test_model_freshness_guard_enforces_max_age_days():
    stale = check_model_freshness("2026-08-04T11:50:00+00:00", now="2026-12-08T09:00:00+00:00", max_age_days=14)
    assert stale["ok"] is False
    assert stale["status"] == "STALE_MODEL"
    assert stale["age_days"] == 125

    fresh = check_model_freshness("2026-12-07T09:00:00+00:00", now="2026-12-08T09:00:00+00:00", max_age_days=14)
    assert fresh["ok"] is True
    assert fresh["status"] == "PASS"
    assert fresh["age_days"] == 1
