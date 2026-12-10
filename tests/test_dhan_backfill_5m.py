from __future__ import annotations

from datetime import time

import numpy as np
import pandas as pd

from dhan_backfill_all_nse_5m_history import (
    choose_backfill_start,
    normalize_dhan_5m,
    retain_latest_sessions,
    sessions_closed_mask,
    usable_session_summary,
)

IST = "Asia/Kolkata"


def test_dhan_start_timestamps_become_completed_five_minute_close_timestamps():
    index = pd.date_range("2026-10-30 09:15", periods=3, freq="5min", tz=IST)
    frame = pd.DataFrame(
        {
            "Open": [100.0, 101.0, 102.0],
            "High": [101.0, 102.0, 103.0],
            "Low": [99.0, 100.0, 101.0],
            "Close": [100.5, 101.5, 102.5],
            "Volume": [10.0, np.nan, 30.0],
        },
        index=index,
    )
    bars = normalize_dhan_5m(frame, cutoff=pd.Timestamp("2026-10-30 09:26", tz=IST))
    assert bars.index.tolist() == [
        pd.Timestamp("2026-10-30 09:20", tz=IST),
        pd.Timestamp("2026-10-30 09:25", tz=IST),
    ]
    assert pd.isna(bars["Volume"].iloc[1])


def test_backfill_retains_latest_500_usable_sessions_without_fabricating_bars():
    dates = pd.bdate_range("2024-01-01", periods=505)
    parts = []
    for day_no, day in enumerate(dates):
        index = pd.date_range(
            pd.Timestamp(day).replace(hour=9, minute=20).tz_localize(IST),
            periods=50,
            freq="5min",
        )
        close = np.arange(50, dtype=float) + 100.0 + day_no
        parts.append(pd.DataFrame(
            {
                "Open": close - 0.1,
                "High": close + 0.2,
                "Low": close - 0.2,
                "Close": close,
                "Volume": 1000.0,
            },
            index=index,
        ))
    frame = pd.concat(parts).sort_index()
    assert usable_session_summary(frame)["usable_sessions"] == 505
    retained = retain_latest_sessions(frame, 500)
    assert usable_session_summary(retained)["usable_sessions"] == 500
    assert retained.index.min().date() == dates[5].date()
    assert retained.index.max().date() == dates[-1].date()


def test_empty_dhan_history_is_safe():
    empty = normalize_dhan_5m(pd.DataFrame())
    assert empty.empty
    assert usable_session_summary(empty)["usable_sessions"] == 0
    assert retain_latest_sessions(empty, 500).empty


def test_retain_latest_sessions_can_require_a_finished_session():
    days = pd.bdate_range("2026-01-05", periods=3)
    parts = []
    for day_no, day in enumerate(days):
        index = pd.date_range(
            pd.Timestamp(day).replace(hour=9, minute=20).tz_localize(IST),
            periods=75,  # close-stamped 09:20 .. 15:30
            freq="5min",
        )
        rows = pd.DataFrame(
            {
                "Open": 100.0 + day_no,
                "High": 100.2 + day_no,
                "Low": 99.8 + day_no,
                "Close": 100.0 + day_no,
                "Volume": 1000.0,
            },
            index=index,
        )
        if day_no == len(days) - 1:
            # a parquet refreshed mid-session: 70 bars, still >= the 68-bar floor,
            # but the day never reached the 15:25 close
            rows = rows[rows.index.time <= time(15, 5)]
        parts.append(rows)
    frame = pd.concat(parts).sort_index()

    assert usable_session_summary(frame, 68)["usable_sessions"] == 3
    unfinished = retain_latest_sessions(frame, 10, 68)
    assert usable_session_summary(unfinished, 68)["usable_sessions"] == 3
    assert unfinished.index.max().date() == days[-1].date()

    mask = sessions_closed_mask(frame, time(15, 25))
    assert mask.dtype == bool and len(mask) == len(frame)
    assert not mask[frame.index.date == days[-1].date()].any()

    finished = retain_latest_sessions(frame, 10, 68, last_bar_at_or_after=time(15, 25))
    assert usable_session_summary(finished, 68)["usable_sessions"] == 2
    assert finished.index.max().date() == days[-2].date()
    assert finished.index.date.min() == days[0].date()


def test_backfill_uses_full_range_until_500_sessions_are_reached():
    end = pd.Timestamp("2026-10-31 09:15", tz=IST).to_pydatetime()
    initial = end - pd.Timedelta(days=1000)
    summary = {
        "usable_sessions": 250,
        "last_timestamp_ist": pd.Timestamp("2026-10-30 15:30", tz=IST).isoformat(),
    }
    assert choose_backfill_start(summary, end, initial, 30, 500) == initial


def test_backfill_uses_incremental_range_only_after_500_fresh_sessions():
    end = pd.Timestamp("2026-10-31 09:15", tz=IST).to_pydatetime()
    initial = end - pd.Timedelta(days=1000)
    summary = {
        "usable_sessions": 500,
        "last_timestamp_ist": pd.Timestamp("2026-10-30 15:30", tz=IST).isoformat(),
    }
    assert choose_backfill_start(summary, end, initial, 30, 500) == end - pd.Timedelta(days=30)
