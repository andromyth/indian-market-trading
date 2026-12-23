"""Tests for the direct multi-horizon 5-minute intraday slot forecaster."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from intraday_slot_forecast import IST, forecast_unpredicted_slots
from slot_table import build_slot_table_rows
from ui_charts import build_slot_trajectory_chart


def _make_synthetic_5m_history(days: int = 18) -> pd.DataFrame:
    rng = np.random.default_rng(123)
    session_dates = pd.bdate_range("2026-10-01", periods=days)
    rows: list[dict] = []
    price = 308.0
    for d in session_dates[:-1]:
        times = pd.date_range(f"{d:%Y-%m-%d} 09:20", f"{d:%Y-%m-%d} 15:30", freq="5min", tz=IST)
        for k, ts in enumerate(times):
            drift = 0.00025 * np.sin(k / 9.0) - 0.00015 * ((price - 308.0) / 308.0)
            ret = drift + rng.normal(0, 0.0016)
            o = price
            c = price * (1.0 + ret)
            h = max(o, c) * (1.0 + abs(rng.normal(0, 0.0005)))
            l = min(o, c) * (1.0 - abs(rng.normal(0, 0.0005)))
            rows.append({
                "Timestamp": ts,
                "Open": o,
                "High": h,
                "Low": l,
                "Close": c,
                "Volume": float(rng.integers(5000, 40000)),
            })
            price = c

    last_day = session_dates[-1]
    today_times = pd.date_range(f"{last_day:%Y-%m-%d} 09:20", f"{last_day:%Y-%m-%d} 13:55", freq="5min", tz=IST)
    for ts in today_times:
        o = price
        c = price * (1.0 + rng.normal(0, 0.0012))
        rows.append({
            "Timestamp": ts,
            "Open": o,
            "High": max(o, c) * 1.0004,
            "Low": min(o, c) * 0.9996,
            "Close": c,
            "Volume": 15000.0,
        })
        price = c
    return pd.DataFrame(rows).set_index("Timestamp")


def test_forecast_unpredicted_slots_produces_distinct_nonlinear_future_predictions():
    hist = _make_synthetic_5m_history(days=18)
    today = hist.index.max().date()
    close_ts = pd.Timestamp(f"{today:%Y-%m-%d} 15:30", tz=IST)
    all_slots = pd.date_range(f"{today:%Y-%m-%d} 09:15", f"{today:%Y-%m-%d} 15:30", freq="5min", tz=IST)

    slots = []
    for ts in all_slots:
        hm = ts.strftime("%H:%M")
        actual = float(hist.loc[ts, "Close"]) if ts in hist.index else (
            308.65 if hm == "14:00" else (308.55 if hm == "14:05" else None)
        )
        item = {
            "slot_ist": ts.isoformat(),
            "slot_label": ts.strftime("%H:%M IST"),
            "horizon_minutes": int((close_ts - ts).total_seconds() // 60),
            "actual_price": actual,
        }
        if pd.Timestamp(f"{today:%Y-%m-%d} 09:35", tz=IST) <= ts <= pd.Timestamp(f"{today:%Y-%m-%d} 13:55", tz=IST):
            item["prediction"] = {
                "prediction_status": "PREDICTED",
                "signal": "HOLD",
                "probability_up": 0.4681,
                "expected_return": -0.00003,
                "predicted_price": 308.44,
            }
        slots.append(item)

    result = forecast_unpredicted_slots(hist, slots, now_ist=close_ts - pd.Timedelta(minutes=85))
    assert result["status"] == "OK"
    assert result["forecast_count"] == 19
    assert result["anchor_label"] == "14:05 IST"

    future_slots = [s for s in slots if not s.get("prediction") and s.get("forecast_prediction")]
    assert len(future_slots) == 19

    # Probabilities and expected returns vary genuinely across future slots
    # rather than repeating one frozen percentage.
    probs = {round(s["forecast_prediction"]["probability_up"], 6) for s in future_slots}
    rets = {round(s["forecast_prediction"]["expected_return"], 6) for s in future_slots}
    assert len(probs) > 3
    assert len(rets) > 3

    table = build_slot_table_rows(slots)
    forecast_rows = table[table["Status"].str.startswith("FORECAST · ")]
    assert len(forecast_rows) == 19
    assert forecast_rows.iloc[0]["Status"] == "FORECAST · 14:00 IST"
    assert forecast_rows.iloc[1]["Status"] == "FORECAST · 14:05 IST"
    assert forecast_rows.iloc[2]["Status"] == "FORECAST · 14:05 IST"
    for slot in future_slots:
        prediction = slot["forecast_prediction"]
        p_up, ret = prediction["probability_up"], prediction["expected_return"]
        assert (p_up - 0.5) * ret >= 0
        assert prediction["signal"] == "HOLD"
        assert prediction["predicted_price"] == pytest.approx(prediction["reference_price"] * (1 + ret))

    chart = build_slot_trajectory_chart(slots)
    assert chart is not None


def test_forecast_unpredicted_slots_degrades_cleanly_with_short_history():
    hist = _make_synthetic_5m_history(days=3)
    today = hist.index.max().date()
    slots = [
        {"slot_ist": f"{today:%Y-%m-%d}T13:55:00+05:30", "slot_label": "13:55 IST", "horizon_minutes": 95,
         "prediction": {"prediction_status": "PREDICTED", "signal": "HOLD", "probability_up": 0.5, "expected_return": 0.001, "predicted_price": 308.5}},
        {"slot_ist": f"{today:%Y-%m-%d}T14:00:00+05:30", "slot_label": "14:00 IST", "horizon_minutes": 90},
    ]

    result = forecast_unpredicted_slots(hist, slots)
    assert result["forecast_count"] == 0
    assert "forecast_prediction" not in slots[1]


def test_forecast_unpredicted_slots_does_not_supersede_fresher_stored_prediction():
    hist = _make_synthetic_5m_history(days=18)
    today = hist.index.max().date()
    # Keep today's bars only up to 11:00 while a stored prediction already exists at 11:25.
    trimmed_hist = hist.loc[hist.index <= pd.Timestamp(f"{today:%Y-%m-%d} 11:00", tz=IST)]
    slots = [
        {"slot_ist": f"{today:%Y-%m-%d}T11:25:00+05:30", "slot_label": "11:25 IST", "horizon_minutes": 245,
         "prediction": {"prediction_status": "PREDICTED", "signal": "HOLD", "probability_up": 0.5, "expected_return": 0.001, "predicted_price": 308.5}},
        {"slot_ist": f"{today:%Y-%m-%d}T11:30:00+05:30", "slot_label": "11:30 IST", "horizon_minutes": 240},
    ]

    result = forecast_unpredicted_slots(trimmed_hist, slots)
    assert result["status"] == "STALE_ANCHOR"
    assert result["forecast_count"] == 0
    assert "forecast_prediction" not in slots[1]


def test_fallback_forecaster_preserves_t_minus_5_target_price_when_t_arrives():
    hist = _make_synthetic_5m_history(days=18)
    today = hist.index.max().date()
    close_ts = pd.Timestamp(f"{today:%Y-%m-%d} 15:30", tz=IST)
    all_slots = pd.date_range(f"{today:%Y-%m-%d} 09:15", f"{today:%Y-%m-%d} 15:30", freq="5min", tz=IST)
    t_prev = pd.Timestamp(f"{today:%Y-%m-%d} 14:00", tz=IST)
    t_curr = pd.Timestamp(f"{today:%Y-%m-%d} 14:05", tz=IST)

    def _slots(with_t_curr: bool) -> list[dict]:
        out = []
        for ts in all_slots:
            hm = ts.strftime("%H:%M")
            actual = float(hist.loc[ts, "Close"]) if ts in hist.index else (
                308.65 if hm == "14:00" else (308.55 if (with_t_curr and hm == "14:05") else None)
            )
            item = {
                "slot_ist": ts.isoformat(),
                "slot_label": ts.strftime("%H:%M IST"),
                "horizon_minutes": int((close_ts - ts).total_seconds() // 60),
                "actual_price": actual,
            }
            if pd.Timestamp(f"{today:%Y-%m-%d} 09:35", tz=IST) <= ts <= pd.Timestamp(f"{today:%Y-%m-%d} 13:55", tz=IST):
                item["prediction"] = {
                    "prediction_status": "PREDICTED",
                    "signal": "HOLD",
                    "probability_up": 0.4681,
                    "expected_return": -0.00003,
                    "predicted_price": 308.44,
                }
            out.append(item)
        return out

    slots_before = _slots(with_t_curr=False)
    res_before = forecast_unpredicted_slots(hist, slots_before, now_ist=t_prev)
    assert res_before["status"] == "OK"
    df_before = build_slot_table_rows(slots_before)
    target_before = df_before.loc[df_before["Slot (IST)"] == "14:05 IST", "Target close"].iloc[0]

    slots_after = _slots(with_t_curr=True)
    res_after = forecast_unpredicted_slots(hist, slots_after, now_ist=t_curr)
    assert res_after["status"] == "OK"
    df_after = build_slot_table_rows(slots_after)
    target_after = df_after.loc[df_after["Slot (IST)"] == "14:05 IST", "Target close"].iloc[0]
    assert target_after == target_before
