import numpy as np
import pandas as pd
import unittest

from daily_ohlc_batch import (
    SHARDS, HORIZONS, _one, read_symbol, shard_symbols, validate_batch,
)
from daily_ohlc_forecast import guard_daily_forecast_for_display


def test_all_eligible_dynamic_shards():
    for n in [1, 7, 8, 1519, 2579, 3001]:
        symbols = [f"NSE{i}" for i in range(n)]
        assert sorted(x for i in range(SHARDS) for x in shard_symbols(symbols, i)) == sorted(symbols)


def test_frozen_forecasts_and_stale_history():
    rng = np.random.default_rng(42)
    dates = pd.bdate_range(end="2026-12-31", periods=300)
    close = 100 * np.exp(np.cumsum(rng.normal(0, .012, len(dates))))
    opening = close * np.exp(rng.normal(0, .005, len(dates)))
    history = pd.DataFrame(dict(date=dates, open=opening, close=close,
        high=np.maximum(opening, close)*1.01, low=np.minimum(opening, close)*.99,
        volume=rng.integers(10000, 100000, len(dates))))
    session = "2026-12-31"
    frame = pd.DataFrame([
        _one(("AAA", session, history, None)),
        _one(("BBB", session, history.iloc[:-1], None)),
        _one(("CCC", session, history, "Unresolved event")),
    ])
    validate_batch(frame, ["AAA","BBB","CCC"], session)
    result = read_symbol(frame, "AAA", session)
    assert result["status"] == "CALCULATED"
    assert len(result["forecasts"]) == HORIZONS
    assert read_symbol(frame, "BBB", session)["status"] == "STALE_HISTORY"
    assert read_symbol(frame, "CCC", session)["status"] == "CORPORATE_ACTION_REVIEW"
    assert read_symbol(frame, "MISSING", session)["status"] == "UNAVAILABLE"
    assert read_symbol(frame, "AAA", "2027-01-01")["status"] == "UNAVAILABLE"
    targets = pd.bdate_range(start="2027-01-01", periods=HORIZONS)
    for now, offset in [("2027-01-01 08:30+05:30", 0), ("2027-01-01 09:17+05:30", 1)]:
        guarded = guard_daily_forecast_for_display(result, expected_latest_session=session,
            now_ist=now, target_sessions=targets)
        assert guarded["status"] == "CALCULATED"
        assert guarded["forecasts"][0]["horizon"] == 1 + offset
        assert len(guarded["forecasts"][:7]) == 7
        assert len(guarded["forecasts"][:10]) == 10
    with unittest.TestCase().assertRaises(ValueError):
        validate_batch(frame.iloc[:1], ["AAA","BBB","CCC"], session)
    with unittest.TestCase().assertRaises(ValueError):
        validate_batch(pd.concat([frame, frame.iloc[:1]]), ["AAA","BBB","CCC"], session)


if __name__ == "__main__":
    test_all_eligible_dynamic_shards()
    test_frozen_forecasts_and_stale_history()
    print("Daily OHLC batch tests passed")
