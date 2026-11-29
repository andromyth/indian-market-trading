from __future__ import annotations

import pandas as pd

from scripts import sync_nifty_5m_context as sync_nifty


def test_normalize_yahoo_nsei_5m_close_stamps_regular_session():
    stamps_ist = pd.date_range("2026-11-27 09:15", "2026-11-27 15:30", freq="5min", tz="Asia/Kolkata")
    payload = {
        "chart": {
            "result": [
                {
                    "timestamp": [int(ts.timestamp()) for ts in stamps_ist],
                    "indicators": {
                        "quote": [
                            {
                                "open": [25000.0] * len(stamps_ist),
                                "high": [25010.0] * len(stamps_ist),
                                "low": [24990.0] * len(stamps_ist),
                                "close": [25005.0 + i for i in range(len(stamps_ist))],
                                "volume": [0.0] * len(stamps_ist),
                            }
                        ]
                    },
                }
            ]
        }
    }

    out = sync_nifty.normalize_yahoo_nsei_5m(payload)

    assert len(out) == 75
    assert str(out["Timestamp"].iloc[0]) == "2026-11-27 09:20:00"
    assert str(out["Timestamp"].iloc[-1]) == "2026-11-27 15:30:00"
    assert out["Timestamp"].dt.tz is None


def test_merge_nifty_context_preserves_existing_and_appends_new():
    existing = pd.DataFrame(
        {
            "Timestamp": pd.to_datetime(["2026-11-20 15:25:00", "2026-11-20 15:30:00"]).astype("datetime64[us]"),
            "Open": [float("nan"), float("nan")],
            "High": [float("nan"), float("nan")],
            "Low": [float("nan"), float("nan")],
            "Close": [25784.75, 25800.60],
            "Volume": [float("nan"), float("nan")],
        }
    )
    fresh = pd.DataFrame(
        {
            "Timestamp": pd.to_datetime(["2026-11-20 15:30:00", "2026-11-23 09:20:00"]).astype("datetime64[us]"),
            "Open": [25799.0, 25810.0],
            "High": [25805.0, 25820.0],
            "Low": [25795.0, 25805.0],
            "Close": [25801.0, 25815.0],
            "Volume": [0.0, 0.0],
        }
    )

    merged, stats = sync_nifty.merge_nifty_context(existing, fresh)

    assert len(merged) == 3
    assert stats["added_rows"] == 1
    assert float(merged.loc[merged["Timestamp"] == pd.Timestamp("2026-11-20 15:30:00"), "Close"].iloc[0]) == 25800.60
    assert str(merged["Timestamp"].iloc[-1]) == "2026-11-23 09:20:00"
