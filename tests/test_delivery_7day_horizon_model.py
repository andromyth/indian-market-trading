from __future__ import annotations

import numpy as np
import pandas as pd

from daily_ohlc_forecast import guard_daily_forecast_for_display
from delivery_7day_horizon_model import (
    P_CEIL,
    P_FLOOR,
    aggregate_5m_session_features,
    build_delivery_feature_panel,
    forecast_7day_ohlc,
    forecast_with_pooled_7day_bundle,
    train_pooled_7day_ohlc_bundle,
)


def _synthetic_daily(
    n: int = 280,
    *,
    seed: int = 20261205,
    with_delivery: bool = True,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2025-01-02", periods=n)
    close = 200.0 * np.exp(np.cumsum(rng.normal(0.0003, 0.012, size=n)))
    gap = rng.normal(0.0, 0.004, size=n)
    open_ = np.r_[close[0], close[:-1]] * np.exp(gap)
    high = np.maximum(open_, close) * np.exp(np.abs(rng.normal(0.002, 0.006, size=n)))
    low = np.minimum(open_, close) * np.exp(-np.abs(rng.normal(0.002, 0.006, size=n)))
    volume = rng.integers(200_000, 2_500_000, size=n)
    data: dict[str, object] = {
        "Open": open_,
        "High": high,
        "Low": low,
        "Close": close,
        "Volume": volume,
    }
    if with_delivery:
        data["delivery_pct"] = np.clip(rng.normal(48.0, 8.0, size=n), 15.0, 85.0)
        data["delivery_qty"] = (volume * (data["delivery_pct"] / 100.0)).astype(float)
    return pd.DataFrame(data, index=dates)


def _synthetic_5m_bars(daily: pd.DataFrame, *, seed: int = 20261206) -> pd.DataFrame:
    """Generate close-stamped 5-minute bars (09:20..15:30 IST) for the last 25 sessions."""
    rng = np.random.default_rng(seed)
    rows = []
    for dt, row in daily.tail(25).iterrows():
        day_base = pd.Timestamp(dt).tz_localize("Asia/Kolkata")
        stamps = [day_base + pd.Timedelta(minutes=m) for m in range(9 * 60 + 20, 15 * 60 + 35, 5)]
        n_bars = len(stamps)
        path = np.linspace(float(row["Open"]), float(row["Close"]), n_bars)
        noise = rng.normal(0.0, 0.001, size=n_bars)
        closes = np.maximum(1.0, path * np.exp(noise))
        closes[-1] = float(row["Close"])
        opens = np.r_[float(row["Open"]), closes[:-1]]
        highs = np.maximum(opens, closes) * 1.001
        lows = np.minimum(opens, closes) * 0.999
        vols = np.full(n_bars, max(1000.0, float(row["Volume"]) / n_bars))
        for ts, o, h, lo, c, v in zip(stamps, opens, highs, lows, closes, vols):
            rows.append({"Timestamp": ts, "Open": o, "High": h, "Low": lo, "Close": c, "Volume": v})
    return pd.DataFrame(rows)


def test_single_symbol_hybrid_7day_ohlc_and_probability_contract():
    stock = _synthetic_daily(280, seed=101, with_delivery=True)
    market = _synthetic_daily(280, seed=202, with_delivery=False)
    bars_5m = _synthetic_5m_bars(stock)

    result = forecast_7day_ohlc(
        stock,
        n_sessions=7,
        symbol="TCS",
        market_frame=market,
        bars_5m=bars_5m,
        delivery_prediction={
            "prediction_status": "PASS",
            "signal": "BUY",
            "probability_up_next_session": 0.64,
            "predicted_return_next_session": 0.008,
            "model_version": "test-d1",
        },
    )

    assert result["status"] == "CALCULATED"
    assert result["calculation_status"] == "CALCULATED"
    assert result["trade_eligibility"] == "NOT_ELIGIBLE_PAPER_TRIAL_REQUIRED"
    assert result["delivery_features_available"] is True
    assert result["market_context_available"] is True
    assert result["intraday_5m_features_available"] is True
    assert result["d1_delivery_model_alignment"]["signal"] == "BUY"
    assert len(result["forecasts"]) == 7
    assert len(result["validation"]) == 7

    for idx, row in enumerate(result["forecasts"], start=1):
        assert row["horizon"] == idx
        assert all(np.isfinite(row[k]) and row[k] > 0 for k in ("open", "high", "low", "close"))
        assert row["high"] >= max(row["open"], row["close"])
        assert row["low"] <= min(row["open"], row["close"])
        assert P_FLOOR <= row["probability_up"] <= P_CEIL
        assert np.isfinite(row["expected_close_return"])
        assert np.isfinite(row["expected_range_pct"]) and row["expected_range_pct"] >= 0.0


def test_pure_ohlcv_fallback_works_without_delivery_or_5m_or_market():
    stock = _synthetic_daily(260, seed=303, with_delivery=False)
    result = forecast_7day_ohlc(stock, n_sessions=7, symbol="INFY")

    assert result["status"] == "CALCULATED"
    assert result["delivery_features_available"] is False
    assert result["market_context_available"] is False
    assert result["intraday_5m_features_available"] is False
    assert len(result["forecasts"]) == 7


def test_5m_microstructure_aggregation_is_strictly_causal_and_5m_only():
    stock = _synthetic_daily(260, seed=404, with_delivery=True)
    bars_5m = _synthetic_5m_bars(stock)

    # Inject a 1-minute off-grid row that must be ignored by the 5-minute aggregator.
    off_grid = pd.DataFrame([{
        "Timestamp": pd.Timestamp(stock.index[-1]).tz_localize("Asia/Kolkata") + pd.Timedelta(hours=10, minutes=1),
        "Open": 9999.0, "High": 9999.0, "Low": 9999.0, "Close": 9999.0, "Volume": 100.0,
    }])
    bars_with_1m = pd.concat([bars_5m, off_grid], ignore_index=True)

    feats_clean = aggregate_5m_session_features(bars_5m)
    feats_with_1m = aggregate_5m_session_features(bars_with_1m)
    pd.testing.assert_frame_equal(feats_clean, feats_with_1m)

    # Causality: modifying future 5m bars must not alter prior sessions' daily feature panel.
    target_day = pd.Timestamp(stock.index[-5]).normalize()
    panel_orig = build_delivery_feature_panel(stock, bars_5m=bars_5m)
    bars_mutated = bars_5m.copy()
    future_mask = pd.to_datetime(bars_mutated["Timestamp"]).dt.tz_localize(None).dt.normalize() > target_day
    bars_mutated.loc[future_mask, "Close"] *= 1.25
    panel_mutated = build_delivery_feature_panel(stock, bars_5m=bars_mutated)
    pd.testing.assert_frame_equal(panel_orig.loc[:target_day], panel_mutated.loc[:target_day])


def test_display_guard_compatibility_and_short_history_fail_closed():
    short = forecast_7day_ohlc(_synthetic_daily(110), n_sessions=7, symbol="SBIN")
    assert short["status"] == "INSUFFICIENT_HISTORY"
    assert short["forecasts"] == []

    stock = _synthetic_daily(260, seed=505)
    res = forecast_7day_ohlc(stock, n_sessions=7, symbol="SBIN")
    as_of = res["as_of_date"]
    targets = pd.bdate_range(pd.Timestamp(as_of) + pd.Timedelta(days=1), periods=7).date.tolist()
    guarded = guard_daily_forecast_for_display(
        res,
        expected_latest_session=as_of,
        now_ist=f"{as_of}T18:00:00+05:30",
        target_sessions=targets,
    )
    assert guarded["status"] == "CALCULATED"
    assert guarded["trade_eligibility"] == "NOT_ELIGIBLE_PAPER_TRIAL_REQUIRED"
    assert len(guarded["forecasts"]) == 7


def test_pooled_7day_bundle_training_and_inference():
    mkt = _synthetic_daily(240, seed=600, with_delivery=False)
    frames = {
        "RELIANCE": _synthetic_daily(240, seed=601, with_delivery=True),
        "TCS": _synthetic_daily(240, seed=602, with_delivery=True),
        "HDFCBANK": _synthetic_daily(240, seed=603, with_delivery=True),
    }
    bundle = train_pooled_7day_ohlc_bundle(frames, n_sessions=7, market_frame=mkt)
    assert bundle["model_family"] == "delivery_7day_hybrid_pooled_v1"
    assert set(bundle["symbols_trained"]) == {"HDFCBANK", "RELIANCE", "TCS"}

    out = forecast_with_pooled_7day_bundle(
        bundle,
        frames["RELIANCE"],
        symbol="RELIANCE",
        market_frame=mkt,
    )
    assert out["status"] == "CALCULATED"
    assert out["pooled_bundle_used"] is True
    assert len(out["forecasts"]) == 7
    for row in out["forecasts"]:
        assert row["high"] >= max(row["open"], row["close"])
        assert row["low"] <= min(row["open"], row["close"])
        assert P_FLOOR <= row["probability_up"] <= P_CEIL
