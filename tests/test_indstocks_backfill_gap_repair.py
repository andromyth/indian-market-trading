from __future__ import annotations

import pandas as pd

from indstocks_backfill_all_nse_5m_history import (
    _align_to_monday,
    _repair_lookback,
    merge_symbol_history,
    normalize_indstocks_5m,
    _recent_incomplete_session_dates,
)


def _session_frame(day: str, missing: set[str] | None = None, symbol: str = "SBIN") -> pd.DataFrame:
    index = pd.date_range(
        f"{day} 09:20",
        f"{day} 15:30",
        freq="5min",
        tz="Asia/Kolkata",
        name="Datetime",
    )
    missing = missing or set()
    index = index[~index.strftime("%H:%M").isin(missing)]
    return pd.DataFrame(
        {
            "Symbol": symbol,
            "Open": 100.0,
            "High": 101.0,
            "Low": 99.0,
            "Close": 100.5,
            "Volume": 1000,
        },
        index=index,
    )


def test_recent_session_gap_is_flagged_but_complete_sessions_are_not() -> None:
    complete = _session_frame("2026-11-05")
    partial = _session_frame("2026-11-04", {"10:00"})
    frame = pd.concat([partial, complete]).sort_index()

    gaps = _recent_incomplete_session_dates(
        frame,
        pd.Timestamp("2026-11-05 15:30", tz="Asia/Kolkata").to_pydatetime(),
    )

    assert gaps == ["2026-11-04"]


def test_recent_session_gap_detects_a_whole_missing_session_between_observed_days() -> None:
    before = _session_frame("2026-11-03")
    after = _session_frame("2026-11-05")
    frame = pd.concat([before, after]).sort_index()

    gaps = _recent_incomplete_session_dates(
        frame,
        pd.Timestamp("2026-11-06 15:30", tz="Asia/Kolkata").to_pydatetime(),
    )

    assert gaps == ["2026-11-04", "2026-11-06"]


def test_checkpoint_window_alignment_is_stable_within_the_same_week() -> None:
    monday = pd.Timestamp("2026-11-02 15:30", tz="Asia/Kolkata").to_pydatetime()
    friday = pd.Timestamp("2026-11-06 15:30", tz="Asia/Kolkata").to_pydatetime()
    assert _align_to_monday(monday) == _align_to_monday(friday)
    assert pd.Timestamp(_align_to_monday(monday)).isoformat() == "2026-11-02T00:00:00+05:30"

def test_delayed_provider_repair_recovers_only_genuine_closes():
    end = pd.Timestamp("2026-12-16 15:30", tz="Asia/Kolkata")
    manifest = {"range_end_ist": "2026-12-03T15:30:00+05:30"}
    days = _repair_lookback(end, manifest)
    assert days == 13
    assert _repair_lookback(end, {}) == 10
    assert _repair_lookback(end, {"range_end_ist": "2026-10-01"}) == 30
    broken = pd.bdate_range("2026-12-04", "2026-12-11").strftime("%Y-%m-%d").tolist()
    archive = pd.concat([_session_frame(d, {"15:30"} if d in broken else set())
                         for d in pd.bdate_range("2026-12-03", end.date()).strftime("%Y-%m-%d")])
    assert _recent_incomplete_session_dates(archive, end, lookback_days=days) == broken
    # Only provider candles are open-stamped. The archived 15:25 bars stay put.
    raw = archive.loc[archive.index.strftime("%Y-%m-%d").isin(broken)].at_time("15:25").copy()
    raw["Close"] = 100.75
    fetched = normalize_indstocks_5m(raw, cutoff=raw.index[-1])
    merged = merge_symbol_history(archive, fetched, fetched_wins=False)
    assert _recent_incomplete_session_dates(merged, end, lookback_days=days) == broken[-1:]
    assert merged.at_time("15:25")["Close"].eq(100.5).all()
    repaired = merge_symbol_history(archive, normalize_indstocks_5m(raw, cutoff=end), fetched_wins=False)
    assert _recent_incomplete_session_dates(repaired, end, lookback_days=days) == []
    assert repaired.loc["2026-12-04":"2026-12-11"].at_time("15:30")["Close"].eq(100.75).all()
