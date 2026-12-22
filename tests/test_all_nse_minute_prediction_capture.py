from __future__ import annotations

from datetime import date
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

import all_nse_minute_prediction_capture as capture

IST = ZoneInfo("Asia/Kolkata")


def test_session_aware_return_does_not_use_overnight_gap():
    import all_nse_intraday_model as model

    idx = pd.DatetimeIndex([
        pd.Timestamp("2026-10-23 15:28:00", tz=IST),
        pd.Timestamp("2026-10-23 15:29:00", tz=IST),
        pd.Timestamp("2026-10-26 09:15:00", tz=IST),
    ])
    close = pd.Series([99.0, 100.0, 150.0], index=idx)
    assert model._session_aware_returns(close, 1) == pytest.approx(100.0 / 99.0 - 1.0)


def test_current_quote_is_actual_close_without_fabricated_minute_ohlc():
    minute = pd.Timestamp("2026-10-21 10:00:00", tz=IST)
    quote = {
        "quote_status": "PASS",
        "actual_observed_price": 102.5,
        "quote_observed_at_ist": (minute + pd.Timedelta(seconds=7)).isoformat(),
        "day_volume": 12000,
    }

    record, price_row, day_volume = capture._current_minute_row(
        symbol="RELIANCE",
        snapshot_minute=minute,
        quote=quote,
        prior_history=pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"]),
        previous_day_volume=None,
        previous_volume_date=None,
        snapshot_date=minute.date(),
    )

    assert record["symbol"] == "RELIANCE"
    assert record["actual_market_value"] == 102.5
    assert record["actual_quote_status"] == "PASS"
    assert record["actual_quote_age_seconds"] == pytest.approx(7.0)
    assert record["actual_timestamp_basis"] == "collector_observation_time_not_exchange_tick_timestamp"
    assert price_row is not None
    assert price_row["Close"] == 102.5
    assert np.isnan(price_row["Open"])
    assert np.isnan(price_row["High"])
    assert np.isnan(price_row["Low"])
    assert np.isnan(price_row["Volume"])
    assert record["current_minute_ohlc_complete"] is False
    assert day_volume == 12000


def test_cumulative_volume_delta_uses_previous_same_day_observation():
    minute = pd.Timestamp("2026-10-21 10:01:00", tz=IST)
    prior = pd.DataFrame(
        [{"Open": 100, "High": 101, "Low": 99, "Close": 100, "Volume": 50}],
        index=pd.DatetimeIndex([minute - pd.Timedelta(minutes=1)], name="Datetime"),
    )
    quote = {
        "quote_status": "PASS",
        "actual_observed_price": 101.0,
        "quote_observed_at_ist": (minute + pd.Timedelta(seconds=3)).isoformat(),
        "day_volume": 12050,
    }
    record, price_row, _ = capture._current_minute_row(
        symbol="SBIN",
        snapshot_minute=minute,
        quote=quote,
        prior_history=prior,
        previous_day_volume=12000,
        previous_volume_date=minute.date(),
        snapshot_date=minute.date(),
    )
    assert record["minute_volume_delta"] == 50
    assert price_row["Volume"] == 50


def test_missing_or_nonpositive_quote_never_creates_a_price_row():
    minute = pd.Timestamp("2026-10-21 10:02:00", tz=IST)
    quote = {
        "quote_status": "MISSING_QUOTE",
        "actual_observed_price": None,
        "quote_observed_at_ist": minute.isoformat(),
    }
    record, price_row, _ = capture._current_minute_row(
        symbol="SBIN",
        snapshot_minute=minute,
        quote=quote,
        prior_history=pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"]),
        previous_day_volume=None,
        previous_volume_date=None,
        snapshot_date=minute.date(),
    )
    assert record["actual_market_value"] is None
    assert record["prediction_status"] == "MISSING_CURRENT_QUOTE"
    assert price_row is None


def test_actionable_signal_abstains_when_feature_readiness_is_low():
    assert capture._signal(0.8, 0.85) == ("BUY", "BUY")
    assert capture._signal(0.2, 0.85) == ("SELL", "SELL")
    assert capture._signal(0.8, 0.60) == ("BUY", "HOLD")
    assert capture._signal(0.5, 0.90) == ("HOLD", "HOLD")


def test_active_calibration_never_overrides_data_readiness_hold():
    guard = capture._primary_signal_with_readiness_guard
    assert guard("PREDICTED", False, "BUY") == "BUY"
    assert guard("PREDICTED", False, "SELL") == "SELL"
    assert guard("PREDICTED_DATA_LIMITED", True, "BUY") == "HOLD"
    assert guard("PREDICTED", True, "BUY") == "HOLD"
    assert guard("PREDICTED_UNTRAINED_SYMBOL", False, "SELL") == "HOLD"
    assert guard("PREDICTED", None, "BUY") == "HOLD"
    assert guard("PREDICTED", False, "ABSTAIN") == "HOLD"


def test_parse_candles_keeps_exchange_candle_fields_and_ist_timestamps():
    ts = int(pd.Timestamp("2026-10-21 10:00:00", tz=IST).timestamp())
    frame = capture.AllNSEMinutePredictor._parse_candles([
        {"ts": ts, "o": 100, "h": 102, "l": 99, "c": 101, "v": 12},
        {"ts": ts + 300, "o": 101, "h": 103, "l": 100, "c": 102, "v": 18},
    ])
    assert len(frame) == 2
    assert str(frame.index.tz) == "Asia/Kolkata"
    assert frame.index.tolist() == [pd.Timestamp("2026-10-21 10:05:00", tz=IST), pd.Timestamp("2026-10-21 10:10:00", tz=IST)]
    assert frame.iloc[-1]["Close"] == 102
    assert frame.iloc[-1]["Volume"] == 18


def test_run_for_capture_predicts_only_stock_with_stored_quote_without_universe_history(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from all_nse_minute_prediction_capture import AllNSEMinutePredictor

    monkeypatch.setattr(
        "prediction_universe.authoritative_roster",
        lambda: ["AAA", "BBB"] + [f"EXTRA{i:03d}" for i in range(498)],
    )

    # Pin the decision clock to mid-session: a bare now() fails after 15:30 IST.
    minute = pd.Timestamp.now(tz=IST).normalize() + pd.Timedelta(hours=11, minutes=30)
    predictor = AllNSEMinutePredictor(tmp_path)
    predictor.start = lambda: pytest.fail("Drive-only inference must not start the INDstocks history seed")
    predictor._seed_ready = False
    predictor._seed_complete = False
    predictor._seed_status = "READY_PARTIAL"
    predictor._symbols = ["AAA", "BBB", "CCC"]
    predictor._codes = {"AAA": "NSE_1", "BBB": "NSE_2", "CCC": "NSE_3"}
    predictor._seed_coverage = 0
    predictor._seed_errors = 1
    predictor._trained_symbols = {"AAA"}
    predictor._model_status = {
        "training_symbol_count": 1,
        "trained_until": "2026-10-20T09:15:00+00:00",
        "manifest_sha256_match": True,
    }
    predictor._schedule_current_session_history_refresh = lambda _minute: pytest.fail(
        "Drive-only inference must not call INDstocks history endpoints"
    )
    predictor._load_completed_fno_context = lambda _minute: ({}, "UNAVAILABLE", None)
    predictor._history = {
        symbol: pd.DataFrame(
            {
                "Open": [price - 1.0],
                "High": [price + 1.0],
                "Low": [price - 2.0],
                "Close": [price],
                "Volume": [1000.0],
            },
            index=pd.DatetimeIndex([minute], tz=IST, name="Datetime"),
        )
        for symbol, price in (("AAA", 101.25), ("BBB", 202.25))
    }
    predictor._market_history = pd.DataFrame(
        columns=["Open", "High", "Low", "Close", "Volume"],
        index=pd.DatetimeIndex([], tz=IST, name="Datetime"),
    )
    predictor._model_api = SimpleNamespace(
        FEATURES=["f1", "f2"],
        _latest_features=lambda price_df, market_df=None, fno=None, decision_timestamp=None: {
            "f1": float(price_df["Close"].iloc[-1]),
            "f2": 0.5,
        },
    )
    def predict_one(frame):
        if float(frame.iloc[0]["f1"]) > 200:
            raise ValueError("symbol-specific model failure")
        return np.array([[0.2, 0.8]])
    predictor._classifier = SimpleNamespace(predict_proba=predict_one)
    predictor._regressor = SimpleNamespace(
        predict=lambda frame: np.array([0.01])
    )
    predictor._fetch_current_nifty_quote = lambda: pytest.fail("Drive-only inference must not call a live broker quote endpoint")

    snapshot_dir = tmp_path / "all_universe_minute_snapshots"
    snapshot_dir.mkdir(parents=True)
    quote_path = snapshot_dir / f"snapshot_{minute:%Y%m%d_%H%M}.parquet"
    pd.DataFrame([
        {
            "symbol": "AAA",
            "instrument_code": "NSE_1",
            "cycle_minute_ist": minute.isoformat(),
            "quote_status": "PASS",
            "actual_observed_price": 101.25,
            "quote_observed_at_ist": (minute + pd.Timedelta(seconds=2)).isoformat(),
            "day_volume": 10000,
        },
        {
            "symbol": "BBB",
            "instrument_code": "NSE_2",
            "cycle_minute_ist": minute.isoformat(),
            "quote_status": "PASS",
            "actual_observed_price": 202.25,
            "quote_observed_at_ist": (minute + pd.Timedelta(seconds=3)).isoformat(),
            "day_volume": 20000,
        },
        {
            "symbol": "OUTSIDE",
            "instrument_code": "NSE_4",
            "cycle_minute_ist": minute.isoformat(),
            "quote_status": "PASS",
            "actual_observed_price": 150.25,
            "quote_observed_at_ist": (minute + pd.Timedelta(seconds=4)).isoformat(),
            "day_volume": 15000,
        },
    ]).to_parquet(quote_path, index=False)

    class FakeDriveStore:
        def upload_or_update(self, local_path, remote_relative_path, mime_type="application/octet-stream"):
            return {
                "status": "OK",
                "action": "created",
                "remote_path": remote_relative_path,
                "file_id": "fake-drive-id",
            }

    monkeypatch.setattr("persistent_store.GoogleDriveStore", FakeDriveStore)

    result = predictor.run_for_capture(
        {
            "cycle_minute_ist": minute.isoformat(),
            "status": "PERSISTENCE_ERROR",
            "snapshot_persisted": True,
            "expected_symbol_count": 500,
            "row_count": 3,
            "snapshot_drive_path": (
                "production_data/all_universe_minute_snapshots/"
                f"{minute:%Y/%m/%d}/snapshot_{minute:%Y%m%d_%H%M}.parquet"
            ),
        },
        worker_root=tmp_path,
        drive_only=True,
    )

    assert result["status"] == "STORED"
    assert result["row_count"] == 2
    assert result["expected_symbol_count"] == 500
    assert result["eligible_symbol_count"] == 2
    assert result["prediction_count"] == 1
    assert result["prediction_status_counts"] == {
        "PREDICTED": 1,
        "MODEL_INFERENCE_ERROR": 1,
    }
    stored = pd.read_parquet(
        tmp_path / "all_nse_minute_predictions" / f"{minute:%Y}" /
        f"{minute:%m}" / f"{minute:%d}" /
        f"predictions_{minute:%Y%m%d_%H%M}.parquet"
    )
    assert set(stored["symbol"]) == {"AAA", "BBB"}
    assert stored.set_index("symbol").loc["AAA", "prediction_status"] == "PREDICTED"
    assert stored.set_index("symbol").loc["BBB", "prediction_status"] == "MODEL_INFERENCE_ERROR"
    assert "quality_gate_pass" not in result

    written = pd.read_parquet(
        tmp_path / "all_nse_minute_predictions" / f"{minute:%Y}" / f"{minute:%m}" /
        f"{minute:%d}" / f"predictions_{minute:%Y%m%d_%H%M}.parquet"
    ).set_index("symbol")
    assert written.index.tolist() == ["AAA", "BBB"]
    assert written.loc["AAA", "actual_market_value"] == 101.25
    assert written.loc["AAA", "probability_up_session_close"] == pytest.approx(0.8)
    assert written.loc["AAA", "prediction_horizon"] == "session_close"
    assert written.loc["AAA", "signal"] == "BUY"
    assert written.loc["AAA", "history_input_mode"] == "CLOSED_5M_HISTORY_ONLY"
    assert written.loc["AAA", "decision_bar_ist"] == minute.isoformat()
    assert written.loc["BBB", "prediction_status"] == "MODEL_INFERENCE_ERROR"

    import json
    minute_manifest_path = (
        tmp_path / "all_nse_minute_predictions" / f"{minute:%Y}" / f"{minute:%m}" /
        f"{minute:%d}" / f"manifest_{minute:%Y%m%d_%H%M}.json"
    )
    saved_manifest = json.loads(minute_manifest_path.read_text(encoding="utf-8"))
    assert saved_manifest["model_version"] == predictor._production_model_version()
    assert saved_manifest["eligible_symbol_count"] == 2
    assert saved_manifest["skipped_missing_quote_count"] == 498
    assert "quality_gate_pass" not in saved_manifest


@pytest.mark.parametrize("mode", [None, "HOLD", "PAPER", "UNAVAILABLE"])
def test_missing_actual_uses_previous_predicted_close_as_reference(tmp_path, monkeypatch, mode):
    from types import SimpleNamespace

    from all_nse_minute_prediction_capture import AllNSEMinutePredictor

    monkeypatch.setattr(
        "prediction_universe.authoritative_roster",
        lambda: ["AAA", "BBB"] + [f"EXTRA{i:03d}" for i in range(498)],
    )

    minute = pd.Timestamp("2026-10-28 11:30:00", tz=IST)
    predictor = AllNSEMinutePredictor(tmp_path)
    predictor.start = lambda: pytest.fail("Drive-only inference must not start the history seed")
    predictor._seed_ready = True
    predictor._seed_complete = True
    predictor._seed_status = "READY"
    predictor._symbols = ["AAA", "BBB"]
    predictor._trained_symbols = {"AAA", "BBB"}
    predictor._model_status = {
        "training_symbol_count": 2,
        "trained_until": "2026-10-27T09:15:00+00:00",
        "manifest_sha256_match": True,
    }
    predictor._schedule_current_session_history_refresh = lambda _minute: pytest.fail(
        "Drive-only inference must not call INDstocks history endpoints"
    )
    predictor._load_completed_fno_context = lambda _minute: ({}, "UNAVAILABLE", None)
    predictor._history = {
        symbol: pd.DataFrame(
            {
                "Open": [price - 1.0],
                "High": [price + 1.0],
                "Low": [price - 2.0],
                "Close": [price],
                "Volume": [1000.0],
            },
            index=pd.DatetimeIndex([minute], tz=IST, name="Datetime"),
        )
        for symbol, price in (("AAA", 109.0), ("BBB", 202.25))
    }
    predictor._market_history = pd.DataFrame(
        columns=["Open", "High", "Low", "Close", "Volume"],
        index=pd.DatetimeIndex([], tz=IST, name="Datetime"),
    )
    predictor._model_api = SimpleNamespace(
        FEATURES=["f1", "f2"],
        _latest_features=lambda price_df, market_df=None, fno=None, decision_timestamp=None: {
            "f1": float(price_df["Close"].iloc[-1]),
            "f2": 0.5,
        },
    )
    predictor._classifier = SimpleNamespace(
        predict_proba=lambda frame: np.array([[0.2, 0.8]])
    )
    predictor._regressor = SimpleNamespace(predict=lambda frame: np.array([0.01]))
    predictor._fetch_current_nifty_quote = lambda: pytest.fail(
        "Drive-only inference must not call a live broker quote endpoint"
    )
    # AAA already has a predicted close from an earlier slot; its current
    # quote below is invalid, so this slot must chain to that value.
    # A previous forecast exists for BBB too, but the fresh actual must take priority.
    predictor._previous_predicted_close = {"AAA": 110.0, "BBB": 205.0}
    if mode:
        predictor._model_status.update(status="CHAMPION", model_family="hgb_logistic_ensemble",
                                       trained_through="2026-10-27", serving_reason="cached")
        if mode != "UNAVAILABLE":
            predictor._model_api.serving_policy = lambda: {
                "horizons": {"close": {"mode": mode, "reason": "current reason"}}}
        monkeypatch.setattr(capture.calibration_overlay_module, "resolve_mode",
                            lambda _: pytest.fail("legacy overlay called for champion"))
    predictor._reference_price_date = minute.date()

    snapshot_dir = tmp_path / "all_universe_minute_snapshots"
    snapshot_dir.mkdir(parents=True)
    pd.DataFrame([
        {
            "symbol": "AAA",
            "instrument_code": "NSE_1",
            "cycle_minute_ist": minute.isoformat(),
            "quote_status": "FAIL",
            "actual_observed_price": 111.5,
            "quote_observed_at_ist": (minute + pd.Timedelta(seconds=2)).isoformat(),
            "day_volume": 10000,
        },
        {
            "symbol": "BBB",
            "instrument_code": "NSE_2",
            "cycle_minute_ist": minute.isoformat(),
            "quote_status": "PASS",
            "actual_observed_price": 202.25,
            "quote_observed_at_ist": (minute + pd.Timedelta(seconds=3)).isoformat(),
            "day_volume": 20000,
        },
    ]).to_parquet(snapshot_dir / f"snapshot_{minute:%Y%m%d_%H%M}.parquet", index=False)

    class FakeDriveStore:
        def upload_or_update(self, local_path, remote_relative_path, mime_type="application/octet-stream"):
            return {
                "status": "OK",
                "action": "created",
                "remote_path": remote_relative_path,
                "file_id": "fake-drive-id",
            }

    monkeypatch.setattr("persistent_store.GoogleDriveStore", FakeDriveStore)

    result = predictor.run_for_capture(
        {
            "cycle_minute_ist": minute.isoformat(),
            "status": "STORED",
            "snapshot_persisted": True,
            "expected_symbol_count": 500,
            "row_count": 2,
            "snapshot_drive_path": (
                "production_data/all_universe_minute_snapshots/"
                f"{minute:%Y/%m/%d}/snapshot_{minute:%Y%m%d_%H%M}.parquet"
            ),
        },
        worker_root=tmp_path,
        drive_only=True,
    )

    assert result["status"] == "STORED"
    assert result["prediction_count"] == 2
    assert result["chained_reference_symbol_count"] == 1
    stored = pd.read_parquet(
        tmp_path / "all_nse_minute_predictions" / f"{minute:%Y}" / f"{minute:%m}" /
        f"{minute:%d}" / f"predictions_{minute:%Y%m%d_%H%M}.parquet"
    ).set_index("symbol")
    assert set(stored.index) == {"AAA", "BBB"}
    aaa = stored.loc["AAA"]
    assert aaa["prediction_status"] == "PREDICTED"
    assert pd.isna(aaa["actual_market_value"])
    assert aaa["reference_price"] == pytest.approx(110.0)
    assert aaa["reference_price_source"] == "PREVIOUS_PREDICTED_CLOSE"
    assert aaa["predicted_price_session_close"] == pytest.approx(111.1)
    bbb = stored.loc["BBB"]
    assert bbb["reference_price"] == pytest.approx(202.25)
    assert bbb["reference_price_source"] == "ACTUAL_MARKET_VALUE"
    assert bbb["predicted_price_session_close"] == pytest.approx(204.2725)
    if mode:
        import json
        manifest = json.loads((predictor.root / "2026/10/28/manifest_20261028_1130.json").read_text())
        assert manifest["chained_reference_symbol_count"] == 1
        assert manifest["model_trained_through"] == "2026-10-27"
        assert bbb["model_family"] == "hgb_logistic_ensemble"
        expected = "Serving policy unavailable" if mode == "UNAVAILABLE" else "current reason"
        assert manifest["model_serving_reason"] == bbb["model_serving_reason"] == expected
        assert bbb["signal"] == ("BUY" if mode == "PAPER" else "HOLD")
        assert not bbb["calibration_applied"]
    # The next slot chains from this slot's predicted close.
    assert predictor._previous_predicted_close["AAA"] == pytest.approx(111.1)


def test_isolated_drive_only_drain_does_not_overwrite_live_session_state(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from all_nse_minute_prediction_capture import AllNSEMinutePredictor

    monkeypatch.setattr(
        "prediction_universe.authoritative_roster",
        lambda: ["AAA"] + [f"EXTRA{i:03d}" for i in range(499)],
    )

    drain_minute = pd.Timestamp("2026-10-28 10:15:00", tz=IST)
    live_minute = pd.Timestamp("2026-10-28 11:30:00", tz=IST)
    predictor = AllNSEMinutePredictor(tmp_path)
    predictor._seed_ready = True
    predictor._seed_complete = True
    predictor._seed_status = "READY"
    predictor._symbols = ["AAA"]
    predictor._trained_symbols = {"AAA"}
    predictor._model_status = {
        "training_symbol_count": 1,
        "trained_until": "2026-10-27T09:15:00+00:00",
        "manifest_sha256_match": True,
    }
    predictor._load_completed_fno_context = lambda _minute: ({}, "UNAVAILABLE", None)
    predictor._history = {
        "AAA": pd.DataFrame(
            {"Open": [99.0], "High": [101.0], "Low": [98.0], "Close": [100.0], "Volume": [1000.0]},
            index=pd.DatetimeIndex([drain_minute], tz=IST, name="Datetime"),
        )
    }
    predictor._market_history = pd.DataFrame(
        columns=["Open", "High", "Low", "Close", "Volume"],
        index=pd.DatetimeIndex([], tz=IST, name="Datetime"),
    )
    predictor._model_api = SimpleNamespace(
        FEATURES=["f1"],
        _latest_features=lambda price_df, market_df=None, fno=None, decision_timestamp=None: {"f1": 100.0},
    )
    predictor._classifier = SimpleNamespace(predict_proba=lambda frame: np.array([[0.3, 0.7]]))
    predictor._regressor = SimpleNamespace(predict=lambda frame: np.array([0.02]))
    predictor._last_minute = live_minute.isoformat()
    predictor._last_health = {"last_capture_minute_ist": live_minute.isoformat(), "status": "STORED"}
    predictor._reference_price_date = live_minute.date()
    predictor._previous_predicted_close = {"AAA": 250.0}

    snapshot_dir = tmp_path / "all_universe_minute_snapshots"
    snapshot_dir.mkdir(parents=True)
    pd.DataFrame([
        {
            "symbol": "AAA",
            "instrument_code": "NSE_1",
            "cycle_minute_ist": drain_minute.isoformat(),
            "quote_status": "PASS",
            "actual_observed_price": 100.0,
            "quote_observed_at_ist": (drain_minute + pd.Timedelta(seconds=2)).isoformat(),
            "day_volume": 10000,
        }
    ]).to_parquet(snapshot_dir / f"snapshot_{drain_minute:%Y%m%d_%H%M}.parquet", index=False)

    class FakeDriveStore:
        def upload_or_update(self, local_path, remote_relative_path, mime_type="application/octet-stream"):
            return {"status": "OK", "action": "created", "remote_path": remote_relative_path, "file_id": "id"}

    monkeypatch.setattr("persistent_store.GoogleDriveStore", FakeDriveStore)

    result = predictor.run_for_capture(
        {
            "cycle_minute_ist": drain_minute.isoformat(),
            "status": "STORED",
            "snapshot_persisted": True,
            "expected_symbol_count": 500,
            "row_count": 1,
            "snapshot_drive_path": (
                "production_data/all_universe_minute_snapshots/"
                f"{drain_minute:%Y/%m/%d}/snapshot_{drain_minute:%Y%m%d_%H%M}.parquet"
            ),
        },
        worker_root=tmp_path,
        drive_only=True,
        isolate_session_state=True,
    )

    assert result["status"] == "STORED"
    assert predictor._last_minute == live_minute.isoformat()
    assert predictor._last_health["last_capture_minute_ist"] == live_minute.isoformat()
    assert predictor._reference_price_date == live_minute.date()
    assert predictor._previous_predicted_close == {"AAA": 250.0}


def test_prediction_close_helper_restores_the_last_predicted_value():
    frame = pd.DataFrame([
        {
            "symbol": "AAA",
            "actual_market_value": 100.0,
            "expected_return_session_close": 0.01,
        },
        {
            "symbol": "BBB",
            "reference_price": 200.0,
            "expected_return_session_close": 0.02,
        },
        {
            "symbol": "CCC",
            "predicted_price_session_close": 305.0,
            "actual_market_value": 300.0,
            "expected_return_session_close": 0.01,
        },
    ])

    assert capture._prediction_close_by_symbol(frame) == pytest.approx({
        "AAA": 101.0,
        "BBB": 204.0,
        "CCC": 305.0,
    })


def test_prediction_capture_blocks_when_snapshot_was_not_persisted(tmp_path):
    from all_nse_minute_prediction_capture import AllNSEMinutePredictor

    minute = pd.Timestamp("2026-10-28 10:00:00", tz=IST)
    predictor = AllNSEMinutePredictor(tmp_path)
    predictor.start = lambda: None
    predictor._schedule_current_session_history_refresh = lambda _minute: pytest.fail(
        "History refresh must not run when snapshot persistence is unconfirmed"
    )

    result = predictor.run_for_capture(
        {"cycle_minute_ist": minute.isoformat(), "status": "PERSISTENCE_ERROR"},
        worker_root=tmp_path,
    )

    assert result["status"] == "BLOCKED_SNAPSHOT_CAPTURE"
    assert result["prediction_count"] == 0
    assert not list((tmp_path / "all_nse_minute_predictions").rglob("predictions_*.parquet"))


def test_prediction_capture_blocks_when_same_slot_snapshot_is_missing(tmp_path):
    from all_nse_minute_prediction_capture import AllNSEMinutePredictor

    minute = pd.Timestamp("2026-10-28 10:00:00", tz=IST)
    predictor = AllNSEMinutePredictor(tmp_path)
    predictor.start = lambda: None
    predictor._schedule_current_session_history_refresh = lambda _minute: pytest.fail(
        "History refresh must not run when the source snapshot is missing"
    )
    result = predictor.run_for_capture(
        {
            "cycle_minute_ist": minute.isoformat(),
            "status": "OK",
            "expected_symbol_count": 1,
            "row_count": 1,
            "snapshot_drive_path": (
                "production_data/all_universe_minute_snapshots/"
                f"{minute:%Y/%m/%d}/snapshot_{minute:%Y%m%d_%H%M}.parquet"
            ),
        },
        worker_root=tmp_path,
    )

    assert result["status"] == "BLOCKED_SNAPSHOT_VALIDATION"
    assert result["prediction_count"] == 0
    assert not list((tmp_path / "all_nse_minute_predictions").rglob("predictions_*.parquet"))


def test_missing_nifty_context_does_not_break_timestamp_filtering():
    minute = pd.Timestamp("2026-10-27 10:00:00", tz=IST)
    # Empty frames from pandas default to RangeIndex; comparing that index to
    # a Timestamp previously raised TypeError for almost every symbol.
    empty_range_index = pd.DataFrame(
        columns=["Open", "High", "Low", "Close", "Volume"]
    )

    empty_market = capture.AllNSEMinutePredictor._market_history_before(
        empty_range_index,
        minute,
    )

    assert empty_market.empty
    assert isinstance(empty_market.index, pd.DatetimeIndex)
    assert str(empty_market.index.tz) == "Asia/Kolkata"

    index = pd.date_range(
        end=minute,
        periods=3,
        freq="5min",
        tz=IST,
        name="Datetime",
    )
    market = pd.DataFrame(
        {
            "Open": [100.0, 101.0, 102.0],
            "High": [101.0, 102.0, 103.0],
            "Low": [99.0, 100.0, 101.0],
            "Close": [100.5, 101.5, 102.5],
            "Volume": [10.0, 12.0, 11.0],
        },
        index=index,
    )
    before = capture.AllNSEMinutePredictor._market_history_before(market, minute)
    assert len(before) == 3
    assert before.index.max() == minute


def test_stale_market_history_is_excluded_from_feature_context():
    minute = pd.Timestamp("2026-10-27 10:00:00", tz=IST)
    index = pd.date_range(
        end=minute - pd.Timedelta(minutes=10),
        periods=3,
        freq="5min",
        tz=IST,
        name="Datetime",
    )
    market = pd.DataFrame(
        {
            "Open": [100.0, 101.0, 102.0],
            "High": [101.0, 102.0, 103.0],
            "Low": [99.0, 100.0, 101.0],
            "Close": [100.5, 101.5, 102.5],
            "Volume": [10.0, 12.0, 11.0],
        },
        index=index,
    )

    before = capture.AllNSEMinutePredictor._market_history_before(market, minute)

    assert before.empty
    assert isinstance(before.index, pd.DatetimeIndex)
    assert str(before.index.tz) == "Asia/Kolkata"


def test_fresh_market_context_refetches_when_cached_nifty_history_is_stale(tmp_path, monkeypatch):
    predictor = capture.AllNSEMinutePredictor(tmp_path)
    minute = pd.Timestamp("2026-10-27 10:00:00", tz=IST)
    stale_idx = pd.date_range(
        end=minute - pd.Timedelta(minutes=10),
        periods=4,
        freq="5min",
        tz=IST,
        name="Datetime",
    )
    fresh_idx = pd.date_range(
        end=minute,
        periods=30,
        freq="5min",
        tz=IST,
        name="Datetime",
    )

    def bars(index, offset=0.0):
        close = np.linspace(100.0, 103.0, len(index)) + offset
        return pd.DataFrame({
            "Open": close - 0.1,
            "High": close + 0.2,
            "Low": close - 0.2,
            "Close": close,
            "Volume": np.arange(1000, 1000 + len(index), dtype=float),
        }, index=index)

    predictor._market_history = bars(stale_idx)
    fresh = bars(fresh_idx, offset=1.0)
    fresh.attrs["market_context_source"] = "fake_yahoo_current_session"
    calls = []
    monkeypatch.setattr(
        predictor,
        "_fetch_yahoo_nifty_history",
        lambda cutoff: calls.append(cutoff) or fresh,
    )

    before = predictor._fresh_market_history_before(predictor._market_history.copy(), minute)

    assert calls == [minute]
    assert not before.empty
    assert before.index.max() == minute
    assert (before.index <= minute).all()
    assert predictor._market_history.index.max() == minute


def test_fresh_market_context_refreshes_when_cached_bar_is_behind_decision_minute(tmp_path, monkeypatch):
    predictor = capture.AllNSEMinutePredictor(tmp_path)
    minute = pd.Timestamp("2026-10-27 14:05:00", tz=IST)
    lagged_idx = pd.date_range(
        end=minute - pd.Timedelta(minutes=5),
        periods=12,
        freq="5min",
        tz=IST,
        name="Datetime",
    )
    fresh_idx = pd.date_range(
        end=minute,
        periods=13,
        freq="5min",
        tz=IST,
        name="Datetime",
    )

    def bars(index):
        close = np.linspace(25000.0, 25050.0, len(index))
        return pd.DataFrame({
            "Open": close - 1.0,
            "High": close + 2.0,
            "Low": close - 2.0,
            "Close": close,
            "Volume": np.zeros(len(index)),
        }, index=index)

    predictor._market_history = bars(lagged_idx)
    fresh = bars(fresh_idx)
    calls = []
    monkeypatch.setattr(
        predictor,
        "_fetch_yahoo_nifty_history",
        lambda cutoff: calls.append(cutoff) or fresh,
    )

    before = predictor._fresh_market_history_before(predictor._market_history.copy(), minute)

    assert calls == [minute]
    assert before.index.max() == minute
    assert predictor._market_history.index.max() == minute


def test_yahoo_nifty_history_fallback_uses_only_real_predecision_candles(monkeypatch):
    import data_fetcher

    minute = pd.Timestamp("2026-10-27 10:00:00", tz=IST)
    idx = pd.date_range(
        minute.tz_convert("UTC") - pd.Timedelta(minutes=10),
        periods=5,
        freq="5min",
        tz="UTC",
        name="Datetime",
    )
    frame = pd.DataFrame(
        {
            "Open": [100.0, 101.0, 102.0, 103.0, 104.0],
            "High": [101.0, 102.0, 103.0, 104.0, 105.0],
            "Low": [99.0, 100.0, 101.0, 102.0, 103.0],
            "Close": [100.5, 101.5, 102.5, 103.5, 104.5],
            "Volume": [10.0, 12.0, 11.0, 13.0, 14.0],
        },
        index=idx,
    )
    monkeypatch.setattr(
        data_fetcher,
        "_yahoo_chart_history",
        lambda symbol, period, interval: frame,
    )

    result = capture.AllNSEMinutePredictor._fetch_yahoo_nifty_history(minute)

    assert len(result) == 2
    assert str(result.index.tz) == "Asia/Kolkata"
    assert result.index.max() == minute
    assert result["Close"].tolist() == [100.5, 101.5]




def test_model_hash_mismatch_refreshes_cached_artifacts_from_drive(monkeypatch, tmp_path):
    import hashlib
    import json
    import all_nse_intraday_model as model

    local_manifest = tmp_path / "manifest.json"
    local_classifier = tmp_path / "classifier.joblib"
    local_regressor = tmp_path / "regressor.joblib"
    monkeypatch.setattr(model, "CACHE_ROOT", tmp_path)
    monkeypatch.setattr(model, "LOCAL_MANIFEST", local_manifest)
    monkeypatch.setattr(model, "LOCAL_CLASSIFIER", local_classifier)
    monkeypatch.setattr(model, "LOCAL_REGRESSOR", local_regressor)

    classifier_bytes = b"verified-current-classifier"
    regressor_bytes = b"verified-current-regressor"
    manifest = {
        "status": "REPLACEMENT",
        "model_version": "unit-test",
        "bar_interval_minutes": 5,
        "target": "target_session_close",
        "prediction_horizon": "session_close",
        "classifier_sha256": hashlib.sha256(classifier_bytes).hexdigest(),
        "regressor_sha256": hashlib.sha256(regressor_bytes).hexdigest(),
        "training_symbols": ["AAA"],
        "training_symbol_count": 1,
    }
    local_manifest.write_text(json.dumps(manifest), encoding="utf-8")
    local_classifier.write_bytes(b"stale-classifier")
    local_regressor.write_bytes(b"stale-regressor")

    downloads = []
    payloads = {
        model.REMOTE_MANIFEST: json.dumps(manifest).encode("utf-8"),
        model.REMOTE_CLASSIFIER: classifier_bytes,
        model.REMOTE_REGRESSOR: regressor_bytes,
    }

    def fake_drive_download(remote, local):
        downloads.append(remote)
        local.parent.mkdir(parents=True, exist_ok=True)
        local.write_bytes(payloads[remote])

    monkeypatch.setattr(model, "_drive_download", fake_drive_download)

    status = model.model_status()

    assert status["manifest_sha256_match"] is True
    assert local_classifier.read_bytes() == classifier_bytes
    assert local_regressor.read_bytes() == regressor_bytes
    assert downloads == [
        model.REMOTE_MANIFEST,
        model.REMOTE_CLASSIFIER,
        model.REMOTE_REGRESSOR,
    ]

@pytest.mark.parametrize(
    "column_order",
    [
        [("Open", "^NSEI"), ("High", "^NSEI"), ("Low", "^NSEI"), ("Close", "^NSEI"), ("Volume", "^NSEI")],
        [("^NSEI", "Open"), ("^NSEI", "High"), ("^NSEI", "Low"), ("^NSEI", "Close"), ("^NSEI", "Volume")],
    ],
)
def test_yfinance_multindex_nifty_fallback_normalizes_real_ohlcv(
    monkeypatch, column_order
):
    import data_fetcher
    import yfinance as yf

    minute = pd.Timestamp("2026-10-27 10:00:00", tz=IST)
    idx = pd.date_range(
        minute - pd.Timedelta(minutes=10),
        periods=5,
        freq="5min",
        tz=IST,
        name="Datetime",
    )
    values_by_field = {
        "Open": [100.0, 101.0, 102.0, 103.0, 104.0],
        "High": [101.0, 102.0, 103.0, 104.0, 105.0],
        "Low": [99.0, 100.0, 101.0, 102.0, 103.0],
        "Close": [100.5, 101.5, 102.5, 103.5, 104.5],
        "Volume": [10.0, 12.0, 11.0, 13.0, 14.0],
    }
    frame = pd.DataFrame(
        {
            col: values_by_field[col[0] if col[0] != "^NSEI" else col[1]]
            for col in column_order
        },
        index=idx,
    )
    frame.columns = pd.MultiIndex.from_tuples(column_order, names=["Price", "Ticker"])
    empty = pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])
    monkeypatch.setattr(data_fetcher, "_yahoo_chart_history", lambda *args, **kwargs: empty)
    monkeypatch.setattr(data_fetcher, "get_historical", lambda *args, **kwargs: empty)
    monkeypatch.setattr(
        yf,
        "Ticker",
        lambda *args, **kwargs: type("FakeTicker", (), {"history": lambda self, **kw: empty})(),
    )
    monkeypatch.setattr(yf, "download", lambda *args, **kwargs: frame)

    result = capture.AllNSEMinutePredictor._fetch_yahoo_nifty_history(minute)

    assert len(result) == 2
    assert list(result.columns) == ["Open", "High", "Low", "Close", "Volume"]
    assert str(result.index.tz) == "Asia/Kolkata"
    assert result.index.max() == minute
    assert result["Close"].tolist() == [100.5, 101.5]
    assert result["Volume"].tolist() == [10.0, 12.0]


def test_yfinance_ticker_history_is_preferred_before_download(monkeypatch):
    import data_fetcher
    import yfinance as yf

    minute = pd.Timestamp("2026-10-27 10:00:00", tz=IST)
    idx = pd.date_range(
        minute - pd.Timedelta(minutes=10),
        periods=5,
        freq="5min",
        tz=IST,
        name="Datetime",
    )
    ticker_frame = pd.DataFrame(
        {
            "Open": [100.0, 101.0, 102.0, 103.0, 104.0],
            "High": [101.0, 102.0, 103.0, 104.0, 105.0],
            "Low": [99.0, 100.0, 101.0, 102.0, 103.0],
            "Close": [100.5, 101.5, 102.5, 103.5, 104.5],
            "Volume": [10.0, 12.0, 11.0, 13.0, 14.0],
        },
        index=idx,
    )
    empty = pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])
    monkeypatch.setattr(data_fetcher, "_yahoo_chart_history", lambda *args, **kwargs: empty)
    monkeypatch.setattr(data_fetcher, "get_historical", lambda *args, **kwargs: empty)
    calls = []

    class FakeTicker:
        def history(self, **kwargs):
            calls.append(("ticker", kwargs))
            return ticker_frame

    monkeypatch.setattr(yf, "Ticker", lambda symbol: FakeTicker())

    def forbidden_download(*args, **kwargs):
        raise AssertionError("download fallback should not run when Ticker.history succeeds")

    monkeypatch.setattr(yf, "download", forbidden_download)

    result = capture.AllNSEMinutePredictor._fetch_yahoo_nifty_history(minute)

    assert len(result) == 2
    assert result["Close"].tolist() == [100.5, 101.5]
    assert str(result.index.tz) == "Asia/Kolkata"
    assert len(calls) == 1
    assert calls[0][1]["interval"] == "5m"

def test_unsupported_indstocks_index_id_is_not_used_as_rest_scrip_code():
    assert capture.AllNSEMinutePredictor._nifty_instrument_code() is None


def test_nifty_quote_uses_a_fresh_real_candle_when_no_rest_index_token_exists(tmp_path):
    predictor = capture.AllNSEMinutePredictor(tmp_path)
    now = pd.Timestamp.now(tz=IST).floor("5min")
    latest = now
    predictor._market_history = pd.DataFrame(
        {
            "Open": [24990.0],
            "High": [25010.0],
            "Low": [24980.0],
            "Close": [25000.0],
            "Volume": [1000.0],
        },
        index=pd.DatetimeIndex([latest], name="Datetime"),
    )

    price, observed_at, error = predictor._fetch_current_nifty_quote()

    assert price == pytest.approx(25000.0)
    assert observed_at == latest
    assert error is None


def test_session_history_refresh_is_nonblocking_during_partial_seed(tmp_path, monkeypatch):
    import threading

    predictor = capture.AllNSEMinutePredictor(tmp_path)
    minute = pd.Timestamp("2026-10-27 10:20:00", tz=IST)
    calls = []
    completed = threading.Event()
    execution_context = []
    predictor._seed_ready = True
    predictor._seed_complete = False
    predictor._codes = {"AAA": "NSE_100"}
    predictor._history = {"AAA": pd.DataFrame({"Close": [100.0]})}

    def fake_refresh(target):
        calls.append(target)
        execution_context.append(threading.current_thread() is not threading.main_thread())
        completed.set()
        return {
            "status": "PARTIAL",
            "minute": target.isoformat(),
            "batch_count": 1,
            "failed_batches": 0,
            "failed_symbols": [],
            "updated_symbols": 1,
            "current_session_candle_rows": 1,
            "elapsed_seconds": 0.01,
        }

    monkeypatch.setattr(predictor, "_refresh_current_session_history", fake_refresh)
    scheduled = predictor._schedule_current_session_history_refresh(minute)

    assert scheduled["status"] == "SCHEDULED_ASYNC"
    assert scheduled["batch_count"] == 0
    assert completed.wait(timeout=2.0)
    assert len(calls) == 1
    assert execution_context == [True]



def test_partial_seed_refresh_only_requests_symbols_with_cached_history(tmp_path, monkeypatch):
    import indstocks_client

    predictor = capture.AllNSEMinutePredictor(tmp_path)
    minute = pd.Timestamp("2026-10-27 10:20:00", tz=IST)
    predictor._seed_ready = True
    predictor._seed_complete = False
    predictor._symbols = ["AAA", "BBB"]
    predictor._codes = {"AAA": "NSE_100", "BBB": "NSE_101"}
    idx = pd.date_range(
        end=minute - pd.Timedelta(minutes=5),
        periods=20,
        freq="5min",
        tz=IST,
        name="Datetime",
    )
    predictor._history = {
        "AAA": pd.DataFrame({
            "Open": np.full(20, 100.0),
            "High": np.full(20, 101.0),
            "Low": np.full(20, 99.0),
            "Close": np.full(20, 100.5),
            "Volume": np.arange(20, dtype=float),
        }, index=idx)
    }
    monkeypatch.setattr(predictor, "_reserve_history_request_slot", lambda: None)
    monkeypatch.setattr(
        predictor,
        "_fetch_yahoo_nifty_history",
        lambda _minute: pd.DataFrame(
            columns=["Open", "High", "Low", "Close", "Volume"],
            index=pd.DatetimeIndex([], tz=IST, name="Datetime"),
        ),
    )
    requests = []

    class FakeResponse:
        def json(self):
            return {
                "success": True,
                "data": {
                    "NSE_100": {"candles": [{
                        "ts": int((minute - pd.Timedelta(minutes=5)).timestamp()),
                        "o": 100, "h": 101, "l": 99, "c": 100.5, "v": 10,
                    }]}
                },
            }

    def fake_request(method, path, *, params=None):
        requests.append((method, path, params))
        return FakeResponse()

    monkeypatch.setattr(indstocks_client, "_request", fake_request)

    summary = predictor._refresh_current_session_history(minute)

    assert summary["status"] == "OK"
    assert summary["updated_symbols"] == 1
    assert len(requests) == 1
    assert requests[0][2]["scrip-codes"] == "NSE_100"
    assert "NSE_101" not in requests[0][2]["scrip-codes"]


def test_successful_refresh_without_fresh_candle_keeps_symbol_pending(tmp_path, monkeypatch):
    import indstocks_client

    predictor = capture.AllNSEMinutePredictor(tmp_path)
    minute = pd.Timestamp("2026-10-27 10:20:00", tz=IST)
    predictor._seed_ready = True
    predictor._seed_complete = True
    predictor._symbols = ["AAA", "BBB"]
    predictor._codes = {"AAA": "NSE_100", "BBB": "NSE_101"}
    monkeypatch.setattr(predictor, "_reserve_history_request_slot", lambda: None)
    monkeypatch.setattr(
        predictor,
        "_fetch_yahoo_nifty_history",
        lambda _minute: pd.DataFrame(
            columns=["Open", "High", "Low", "Close", "Volume"],
            index=pd.DatetimeIndex([], tz=IST, name="Datetime"),
        ),
    )

    class FakeResponse:
        def json(self):
            return {
                "success": True,
                "data": {
                    "NSE_100": {"candles": [{
                        "ts": int((minute - pd.Timedelta(minutes=15)).timestamp()),
                        "o": 100, "h": 101, "l": 99, "c": 100.5, "v": 10,
                    }]},
                    "NSE_101": {"candles": []},
                },
            }

    monkeypatch.setattr(
        indstocks_client,
        "_request",
        lambda method, path, *, params=None: FakeResponse(),
    )

    summary = predictor._refresh_current_session_history(minute)

    assert summary["status"] == "PARTIAL"
    assert summary["updated_symbols"] == 1
    assert summary["missing_fresh_candle_symbols"] == 1
    assert summary["failed_symbols"] == ["BBB"]
    assert predictor._history_refresh_pending_symbols == {"BBB"}


def test_auth_recovery_errors_are_classified_without_masking_data_errors():
    assert capture._is_auth_recovery_error(
        "RuntimeError: INDstocks token generation failed: HTTP 400; provider_response=Please wait a min"
    )
    assert capture._is_auth_recovery_error(
        "INDstocks token generation is cooling down for another 55s"
    )
    assert not capture._is_auth_recovery_error(
        "historical refresh response did not report success"
    )
    assert not capture._is_auth_recovery_error(
        "No candles returned for inactive instrument"
    )


def test_history_refresh_stops_on_auth_failure_and_queues_unprocessed_symbols(
    tmp_path, monkeypatch
):
    import indstocks_client

    predictor = capture.AllNSEMinutePredictor(tmp_path)
    minute = pd.Timestamp("2026-10-27 10:20:00", tz=IST)
    symbols = [f"STOCK{i:02d}" for i in range(15)]
    predictor._seed_ready = True
    predictor._seed_complete = True
    predictor._codes = {symbol: f"NSE_{i}" for i, symbol in enumerate(symbols, start=1)}
    predictor._nifty_code = None
    monkeypatch.setattr(capture, "HISTORY_REFRESH_WORKERS", 1)
    monkeypatch.setattr(predictor, "_reserve_history_request_slot", lambda: None)
    monkeypatch.setattr(
        predictor,
        "_fetch_yahoo_nifty_history",
        lambda _minute: pd.DataFrame(
            columns=["Open", "High", "Low", "Close", "Volume"],
            index=pd.DatetimeIndex([], tz=IST, name="Datetime"),
        ),
    )
    candle_ts = int((minute - pd.Timedelta(minutes=5)).timestamp())
    requests = []

    class FakeResponse:
        def __init__(self, body):
            self.body = body

        def json(self):
            return self.body

    def fake_request(method, path, *, params=None):
        requests.append((method, path, params))
        if len(requests) == 2:
            raise RuntimeError(
                "INDstocks token generation failed: HTTP 400; provider_response=Please wait a min"
            )
        codes = (params or {}).get("scrip-codes", "").split(",")
        return FakeResponse({
            "success": True,
            "data": {
                code: {"candles": [{
                    "ts": candle_ts, "o": 100, "h": 101, "l": 99, "c": 100.5, "v": 10,
                }]}
                for code in codes
            },
        })

    monkeypatch.setattr(indstocks_client, "_request", fake_request)
    summary = predictor._refresh_current_session_history(minute)

    assert summary["status"] == "AUTH_DEFERRED"
    assert summary["auth_circuit_open"] is True
    assert summary["pending_symbol_count"] == 10
    assert summary["updated_symbols"] == 5
    assert summary["deferred_batches"] >= 1
    assert len(requests) == 2, "No further history batches should be sent after auth failure"
    assert predictor._history_refresh_pending_symbols == set(symbols[5:])
    assert summary["auth_error"]




def test_initial_history_seed_stops_after_shared_auth_failure(tmp_path, monkeypatch):
    import all_universe_minute_capture
    import indstocks_client

    symbols = [f"STOCK{i}" for i in range(15)]
    codes = {symbol: f"NSE_{i}" for i, symbol in enumerate(symbols)}
    requests = []

    monkeypatch.setattr(all_universe_minute_capture, "_instrument_map", lambda: codes)
    monkeypatch.setattr(
        "prediction_universe.authoritative_roster",
        lambda: symbols + [f"EXTRA{i:03d}" for i in range(485)],
    )
    monkeypatch.setattr(indstocks_client, "configured", lambda: True)

    def rejected_request(*args, **kwargs):
        requests.append((args, kwargs))
        raise RuntimeError(
            "INDstocks token generation failed: HTTP 400; provider_response=message"
        )

    monkeypatch.setattr(indstocks_client, "_request", rejected_request)
    predictor = capture.AllNSEMinutePredictor(tmp_path)
    monkeypatch.setattr(predictor, "_nifty_instrument_code", lambda: None)
    monkeypatch.setattr(
        predictor,
        "_fetch_yahoo_nifty_history",
        lambda minute: pd.DataFrame(
            columns=["Open", "High", "Low", "Close", "Volume"],
            index=pd.DatetimeIndex([], tz=IST, name="Datetime"),
        ),
    )

    predictor._seed_history()

    status = predictor.status()
    assert len(requests) == 1, "a shared token failure must stop all remaining seed batches"
    assert status["history_seed_complete"] is False
    assert status["history_seed_failed_batches"] == 1
    assert status["history_seed_deferred_batches"] == 2
    assert status["status"] == "AUTH_DEFERRED"
    assert "token generation failed" in status["history_seed_error"]


def test_nifty_context_is_fetched_before_indstocks_instrument_auth(tmp_path, monkeypatch):
    import all_universe_minute_capture
    import indstocks_client

    def rejected_instrument_master():
        raise RuntimeError(
            "INDstocks token generation failed: HTTP 400; provider_response=message=Please wait a minute"
        )

    monkeypatch.setattr(
        all_universe_minute_capture, "_instrument_map", rejected_instrument_master
    )
    monkeypatch.setattr(indstocks_client, "configured", lambda: True)

    predictor = capture.AllNSEMinutePredictor(tmp_path)
    cutoff = pd.Timestamp.now(tz=IST).floor("5min")
    idx = pd.date_range(
        end=cutoff,
        periods=30,
        freq="5min",
        tz=IST,
        name="Datetime",
    )
    nifty = pd.DataFrame(
        {
            "Open": np.linspace(24970, 25000, len(idx)),
            "High": np.linspace(24975, 25005, len(idx)),
            "Low": np.linspace(24965, 24995, len(idx)),
            "Close": np.linspace(24972, 25002, len(idx)),
            "Volume": np.arange(1, len(idx) + 1, dtype=float),
        },
        index=idx,
    )
    nifty.attrs["market_context_source"] = "test_yahoo"
    monkeypatch.setattr(predictor, "_fetch_yahoo_nifty_history", lambda minute: nifty)
    monkeypatch.setattr(
        capture.time,
        "sleep",
        lambda seconds: (_ for _ in ()).throw(AssertionError("auth failures must not sleep-loop")),
    )

    predictor._seed_history()

    assert len(predictor._market_history) == len(nifty)
    assert predictor._market_history["Close"].notna().all()
    status = predictor.status()
    assert status["status"] == "AUTH_DEFERRED"
    assert status["history_seed_complete"] is False
    assert "token generation failed" in status["history_seed_error"]


def test_daily_fno_context_is_point_in_time_and_reaches_model_features():
    import all_nse_intraday_model as model

    decision_date = date(2026, 10, 28)
    daily = pd.DataFrame([
        {
            "symbol": "RELIANCE",
            "date": "2026-10-26",
            "fno_pcr": 1.10,
            "fno_oi_change": 1200.0,
            "fno_fut_return": 0.012,
            "fno_fut_oi": 125000.0,
            "fno_fut_basis": 0.003,
        },
        {
            # Latest completed F&O row must win over the older one.
            "symbol": "RELIANCE",
            "date": "2026-10-27",
            "fno_pcr": 1.25,
            "fno_oi_change": 1400.0,
            "fno_fut_return": 0.015,
            "fno_fut_oi": 130000.0,
            "fno_fut_basis": 0.004,
        },
        {
            # Same-day EOD data must not leak into an intraday decision.
            "symbol": "RELIANCE",
            "date": "2026-10-28",
            "fno_pcr": 9.99,
            "fno_oi_change": 999999.0,
            "fno_fut_return": 0.99,
            "fno_fut_oi": 9999999.0,
            "fno_fut_basis": 0.99,
        },
        {
            # Eight calendar days old is outside the allowed freshness window.
            "symbol": "SBIN",
            "date": "2026-10-20",
            "fno_pcr": 0.8,
            "fno_oi_change": -10.0,
            "fno_fut_return": -0.01,
            "fno_fut_oi": 1000.0,
            "fno_fut_basis": -0.002,
        },
        {
            # A symbol with only a same-day row has no eligible prior context.
            "symbol": "INFY",
            "date": "2026-10-28",
            "fno_pcr": 1.0,
            "fno_oi_change": 10.0,
            "fno_fut_return": 0.01,
            "fno_fut_oi": 2000.0,
            "fno_fut_basis": 0.001,
        },
    ])

    context = capture._latest_completed_fno_context(daily, decision_date)

    assert set(context) == {"RELIANCE"}
    assert context["RELIANCE"]["source_date"] == "2026-10-27"
    assert context["RELIANCE"]["pcr"] == pytest.approx(1.25)
    assert context["RELIANCE"]["oi_change"] == pytest.approx(1400.0)
    assert context["RELIANCE"]["fut_return"] == pytest.approx(0.015)
    assert context["RELIANCE"]["fut_oi"] == pytest.approx(130000.0)
    assert context["RELIANCE"]["basis"] == pytest.approx(0.004)

    idx = pd.date_range(
        "2026-10-28 09:15:00",
        periods=30,
        freq="5min",
        tz=IST,
        name="Datetime",
    )
    prices = np.linspace(100.0, 103.0, len(idx))
    price_frame = pd.DataFrame({
        "Open": prices - 0.1,
        "High": prices + 0.2,
        "Low": prices - 0.2,
        "Close": prices,
        "Volume": np.arange(1000, 1030, dtype=float),
    }, index=idx)
    features = model._latest_features(
        price_frame,
        fno=context["RELIANCE"],
        decision_timestamp=idx[-1],
    )
    assert features["fno_pcr"] == pytest.approx(1.25)
    assert features["fno_oi_change"] == pytest.approx(1400.0)
    assert features["fno_fut_return"] == pytest.approx(0.015)
    assert features["fno_fut_oi"] == pytest.approx(130000.0)
    assert features["fno_basis"] == pytest.approx(0.004)
    assert features["fno_available"] == 1.0


def test_fno_drive_failure_keeps_cached_context_status_visible(tmp_path, monkeypatch):
    import all_nse_intraday_model as model

    predictor = capture.AllNSEMinutePredictor(tmp_path)
    predictor._fno_context_raw = pd.DataFrame([{
        "symbol": "RELIANCE",
        "date": "2026-10-27",
        "fno_pcr": 1.2,
        "fno_oi_change": 12.0,
        "fno_fut_return": 0.01,
        "fno_fut_oi": 1000.0,
        "fno_fut_basis": 0.002,
    }])
    predictor._fno_context_status = "LOADED"
    monkeypatch.setattr(
        model,
        "_drive_download",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("Drive temporarily unavailable")),
    )

    minute = pd.Timestamp("2026-10-28 10:00:00", tz=IST)
    first, first_status, first_date = predictor._load_completed_fno_context(minute)
    second, second_status, second_date = predictor._load_completed_fno_context(minute)

    assert first_status == "STALE_CACHE_FALLBACK"
    assert second_status == "STALE_CACHE_FALLBACK"
    assert first_date == second_date == "2026-10-27"
    assert first["RELIANCE"]["pcr"] == pytest.approx(1.2)
    assert second["RELIANCE"]["pcr"] == pytest.approx(1.2)


def test_fno_context_falls_back_to_range_file_and_seeds_nifty_from_drive(tmp_path, monkeypatch):
    import all_nse_intraday_model as model

    predictor = capture.AllNSEMinutePredictor(tmp_path)
    range_df = pd.DataFrame([{
        "symbol": "RELIANCE",
        "date": "2026-11-27",
        "fno_pcr": 1.15,
        "fno_oi_change": 50.0,
        "fno_fut_return": 0.005,
        "fno_fut_oi": 5000.0,
        "fno_fut_basis": 0.001,
    }])
    nifty_df = pd.DataFrame({
        "Timestamp": pd.date_range("2026-11-27 09:20", periods=3, freq="5min"),
        "Close": [25000.0, 25010.0, 25020.0],
    })

    calls = []

    def fake_download(remote, local):
        calls.append(remote)
        local.parent.mkdir(parents=True, exist_ok=True)
        if remote == capture.FNO_DAILY_REMOTE:
            raise RuntimeError("primary missing")
        if remote == capture.FNO_DAILY_FALLBACK_REMOTE:
            range_df.to_parquet(local, index=False)
            return
        if remote == capture.NIFTY_MERGED_REMOTE:
            nifty_df.to_parquet(local, index=False)
            return
        raise RuntimeError(f"unexpected remote: {remote}")

    monkeypatch.setattr(model, "_drive_download", fake_download)
    monkeypatch.setattr("persistent_store.gdrive_config", lambda: {"configured": True})

    minute = pd.Timestamp("2026-11-30 09:25:00", tz=IST)
    context, status, source_date = predictor._load_completed_fno_context(minute)
    assert status == "OK"
    assert source_date == "2026-11-27"
    assert context["RELIANCE"]["pcr"] == pytest.approx(1.15)
    assert calls == [capture.FNO_DAILY_REMOTE, capture.FNO_DAILY_FALLBACK_REMOTE]

    seeded = predictor._seed_market_history_from_drive(minute)
    assert seeded is True
    assert len(predictor._market_history) == 3
    assert predictor._market_history["Close"].iloc[-1] == pytest.approx(25020.0)

def test_history_seed_progress_is_published_before_universe_seed_finishes(tmp_path):
    predictor = capture.AllNSEMinutePredictor(tmp_path)
    predictor._symbols = ["AAA", "BBB", "CCC"]
    idx = pd.date_range(
        "2026-10-26 15:20:00",
        periods=3,
        freq="5min",
        tz=IST,
        name="Datetime",
    )
    frame = pd.DataFrame(
        {
            "Open": [100.0, 101.0, 102.0],
            "High": [101.0, 102.0, 103.0],
            "Low": [99.0, 100.0, 101.0],
            "Close": [100.5, 101.5, 102.5],
            "Volume": [10.0, 12.0, 11.0],
        },
        index=idx,
    )

    predictor._publish_history_seed_progress(
        {"__NIFTY50__": frame, "AAA": frame},
        coverage_symbols=1,
        failed_batches=0,
    )

    status = predictor.status()
    assert status["history_ready"] is True
    assert status["history_seed_complete"] is False
    assert status["history_seed_coverage_symbols"] == 1
    assert status["status"] == "READY_PARTIAL"
    assert "AAA" in predictor._history
    assert len(predictor._market_history) == 3

def test_history_seed_batches_never_mix_nifty_index_with_equities():
    entries = [(f"STOCK{i}", f"NSE_{i}") for i in range(1, 11)]

    batches = capture._history_seed_batches(entries, "NSE_99999", batch_size=5)

    assert [len(batch) for batch in batches] == [1, 5, 5]
    assert batches[0] == [("__NIFTY50__", "NSE_99999")]
    assert all(all(symbol != "__NIFTY50__" for symbol, _ in batch) for batch in batches[1:])
    assert [symbol for batch in batches[1:] for symbol, _ in batch] == [
        symbol for symbol, _ in entries
    ]


def test_history_seed_batches_work_without_nifty_index():
    entries = [(f"STOCK{i}", f"NSE_{i}") for i in range(1, 8)]

    batches = capture._history_seed_batches(entries, None, batch_size=5)

    assert [len(batch) for batch in batches] == [5, 2]
    assert [symbol for batch in batches for symbol, _ in batch] == [
        symbol for symbol, _ in entries
    ]

def test_nse_equity_universe_falls_back_to_indstocks_when_archive_is_blocked(tmp_path, monkeypatch):
    import requests
    import nse_data_layer

    monkeypatch.setattr(nse_data_layer, "NORMALIZED_ROOT", tmp_path / "normalized")
    monkeypatch.setattr(nse_data_layer, "RAW_ROOT", tmp_path / "raw")

    def blocked_archive(*_args, **_kwargs):
        raise requests.HTTPError("403 Forbidden")

    def fake_instruments(exchange):
        assert exchange == "NSE"
        return pd.DataFrame([
            {"TRADING_SYMBOL": "AAA", "SECURITY_ID": "100", "EXCH": "NSE", "SERIES": "EQ"},
            {"TRADING_SYMBOL": "BBB", "SECURITY_ID": "200", "EXCH": "NSE", "SERIES": "BE"},
            {"TRADING_SYMBOL": "BBB", "SECURITY_ID": "201", "EXCH": "NSE", "SERIES": "EQ"},
            {"TRADING_SYMBOL": "IGNORED", "SECURITY_ID": "300", "EXCH": "BSE", "SERIES": "EQ"},
            {"TRADING_SYMBOL": "T0TEST", "SECURITY_ID": "400", "EXCH": "NSE", "SERIES": "T0"},
        ])

    monkeypatch.setattr(nse_data_layer.requests, "get", blocked_archive)
    monkeypatch.setattr("indstocks_client._load_instruments", fake_instruments)

    first = nse_data_layer.fetch_nse_equity_universe(force_refresh=True)
    assert set(first["SYMBOL"]) == {"AAA", "BBB"}
    assert first["UNIVERSE_SOURCE"].eq("INDSTOCKS_NSE_INSTRUMENT_MASTER_FALLBACK").all()
    assert first.loc[first["SYMBOL"].eq("BBB"), "SECURITY_ID"].iloc[0] == "201"

    # A fresh fallback cache avoids repeatedly hitting the NSE archive during
    # every five-minute tick while that endpoint remains blocked.
    def should_not_call_archive(*_args, **_kwargs):
        raise AssertionError("cached universe should be used while fresh")

    monkeypatch.setattr(nse_data_layer.requests, "get", should_not_call_archive)
    second = nse_data_layer.fetch_nse_equity_universe(force_refresh=False)
    assert set(second["SYMBOL"]) == {"AAA", "BBB"}
    assert second["UNIVERSE_SOURCE"].eq("INDSTOCKS_NSE_INSTRUMENT_MASTER_FALLBACK").all()



def test_snapshot_quote_diagnostics_exposes_persisted_status_and_rejected_row():
    minute = pd.Timestamp("2026-10-28 10:00:00", tz=IST)
    diagnostics = capture._snapshot_quote_diagnostics([{
        "symbol": "TATASTEEL",
        "instrument_code": "NSE_123",
        "cycle_minute_ist": minute.isoformat(),
        "quote_status": "MISSING_QUOTE",
        "quote_error": "provider returned no price",
        "actual_observed_price": None,
        "quote_observed_at_ist": None,
    }], minute)

    assert diagnostics["quote_status_counts"] == {"MISSING_QUOTE": 1}
    assert diagnostics["rejection_reason_counts"] == {"Quote status is not PASS.": 1}
    assert diagnostics["provider_error_counts"] == {"provider returned no price": 1}
    assert diagnostics["rejected_row_samples"][0]["symbol"] == "TATASTEEL"
    assert diagnostics["rejected_row_samples"][0]["quote_error"] == "provider returned no price"
    assert diagnostics["rejected_row_samples"][0]["rejection_reason"] == "Quote status is not PASS."


def test_snapshot_quote_diagnostics_handles_null_status_and_empty_rows():
    minute = pd.Timestamp("2026-10-28 10:00:00", tz=IST)
    diagnostics = capture._snapshot_quote_diagnostics([
        {"symbol": "AAA", "quote_status": None},
    ], minute)
    assert diagnostics["quote_status_counts"] == {"<NULL>": 1}
    assert len(diagnostics["rejected_row_samples"]) == 1
    assert capture._snapshot_quote_diagnostics([], minute)["quote_status_counts"] == {}


def test_empty_snapshot_slot_skips_prediction_without_failing_other_slots(tmp_path):
    minute = pd.Timestamp("2026-10-28 10:00:00", tz=IST)
    predictor = capture.AllNSEMinutePredictor(tmp_path)
    predictor.start = lambda: pytest.fail("No symbol is eligible; history seeding must not run")
    predictor._schedule_current_session_history_refresh = lambda _minute: pytest.fail(
        "No symbol is eligible; history refresh must not run"
    )
    snapshot_dir = tmp_path / "all_universe_minute_snapshots"
    snapshot_dir.mkdir(parents=True)
    pd.DataFrame([{
        "symbol": "AAA",
        "instrument_code": "NSE_1",
        "cycle_minute_ist": minute.isoformat(),
        "quote_status": "MISSING_QUOTE",
        "actual_observed_price": None,
        "quote_observed_at_ist": None,
    }]).to_parquet(snapshot_dir / f"snapshot_{minute:%Y%m%d_%H%M}.parquet", index=False)

    result = predictor.run_for_capture({
        "cycle_minute_ist": minute.isoformat(),
        "status": "PERSISTENCE_ERROR",
        "snapshot_persisted": True,
        "expected_symbol_count": 1,
        "snapshot_drive_path": (
            "production_data/all_universe_minute_snapshots/"
            f"{minute:%Y/%m/%d}/snapshot_{minute:%Y%m%d_%H%M}.parquet"
        ),
    }, worker_root=tmp_path)

    assert result["status"] == "NO_ELIGIBLE_SYMBOLS"
    assert result["prediction_count"] == 0
    assert not list((tmp_path / "all_nse_minute_predictions").rglob("predictions_*.parquet"))


def _fake_model_drive_store(folder_names, complete_folder_names):
    import all_nse_intraday_model as model

    folders = [
        {
            "id": f"folder-{name}",
            "name": name,
            "mimeType": "application/vnd.google-apps.folder",
        }
        for name in folder_names
    ]
    files_by_parent = {}
    for name in complete_folder_names:
        files_by_parent[f"folder-{name}"] = {
            filename: {"id": f"{name}-{filename}", "name": filename}
            for filename in model.MODEL_BUNDLE_FILES
        }

    class Request:
        def __init__(self, payload):
            self.payload = payload

        def execute(self):
            return self.payload

    class Files:
        def list(self, **kwargs):
            parent_id = kwargs["q"].split("'")[1]
            return Request({"files": folders if parent_id == "models-id" else []})

    class Store:
        service = type("Service", (), {"files": lambda _self: Files()})()

        def _find_child(self, parent_id, name, **_kwargs):
            return files_by_parent.get(parent_id, {}).get(name)

    return Store()


def test_model_drive_path_resolves_one_complete_sibling_bundle():
    import all_nse_intraday_model as model

    store = _fake_model_drive_store(
        ["legacy_delivery", "intraday_candidate_2026"],
        ["intraday_candidate_2026"],
    )
    assert model._discover_model_bundle_folder(store, "models-id") == "folder-intraday_candidate_2026"


def test_model_drive_path_rejects_ambiguous_sibling_bundles():
    import all_nse_intraday_model as model

    store = _fake_model_drive_store(
        ["intraday_candidate_a", "intraday_candidate_b"],
        ["intraday_candidate_a", "intraday_candidate_b"],
    )
    with pytest.raises(RuntimeError, match="Multiple complete five-minute model bundles"):
        model._discover_model_bundle_folder(store, "models-id")


def test_model_drive_path_fails_closed_when_no_complete_bundle_exists():
    import all_nse_intraday_model as model

    store = _fake_model_drive_store(
        ["legacy_delivery", "intraday_training_logs"],
        [],
    )
    with pytest.raises(FileNotFoundError, match="no sibling contains the exact manifest"):
        model._discover_model_bundle_folder(store, "models-id")


def test_model_drive_path_resolves_complete_bundle_nested_in_models_tree():
    import all_nse_intraday_model as model

    folder_type = "application/vnd.google-apps.folder"
    hierarchy = {
        "models-id": [{"id": "folder-archive", "name": "archive", "mimeType": folder_type}],
        "folder-archive": [{"id": "folder-old-builds", "name": "old-builds", "mimeType": folder_type}],
        "folder-old-builds": [{"id": "folder-exact-bundle", "name": "bundle-v2", "mimeType": folder_type}],
    }
    class Request:
        def __init__(self, payload):
            self.payload = payload
        def execute(self):
            return self.payload
    class Files:
        def list(self, **kwargs):
            parent_id = kwargs["q"].split("'")[1]
            return Request({"files": hierarchy.get(parent_id, [])})
    class Store:
        service = type("Service", (), {"files": lambda _self: Files()})()
        def _find_child(self, parent_id, name, *_args, **_kwargs):
            if parent_id == "folder-exact-bundle" and name in model.MODEL_BUNDLE_FILES:
                return {"id": f"artifact-{name}", "name": name}
            return None

    assert model._discover_model_bundle_folder(Store(), "models-id") == "folder-exact-bundle"


def test_legacy_manifest_refresh_cools_down_after_hash_mismatch(tmp_path, monkeypatch):
    import json
    import all_nse_intraday_model as model

    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "bar_interval_minutes": 5,
                "classifier_sha256": "expected-clf",
                "regressor_sha256": "expected-reg",
            }
        ),
        encoding="utf-8",
    )
    calls = []

    def fake_ensure_artifacts(force_refresh=False):
        calls.append(force_refresh)

    monkeypatch.setattr(model, "LOCAL_MANIFEST", manifest_path)
    monkeypatch.setattr(model, "LOCAL_CLASSIFIER", tmp_path / "missing_clf.joblib")
    monkeypatch.setattr(model, "LOCAL_REGRESSOR", tmp_path / "missing_reg.joblib")
    monkeypatch.setattr(model, "_ensure_artifacts", fake_ensure_artifacts)
    monkeypatch.setattr(model, "_MANIFEST_REFRESH_COOLDOWN_SECONDS", 900.0)
    monkeypatch.setattr(model, "_MANIFEST_LAST_FAILED_REFRESH_AT", None)
    monkeypatch.setattr(model, "_MANIFEST_LAST_REFRESH_ERROR", None)

    model._manifest()
    model._manifest()

    assert calls == [False, True]


def test_drive_only_market_context_never_refreshes_from_yahoo(monkeypatch):
    minute = pd.Timestamp("2026-10-21 10:05:00", tz=IST)
    predictor = object.__new__(capture.AllNSEMinutePredictor)
    predictor._market_history = pd.DataFrame(
        columns=["Open", "High", "Low", "Close", "Volume"],
        index=pd.DatetimeIndex([], tz=IST, name="Datetime"),
    )
    predictor._log = lambda *args, **kwargs: None

    def forbidden_refresh(_minute):
        raise AssertionError("Drive-only prediction attempted an external market-data request")

    predictor._fetch_yahoo_nifty_history = forbidden_refresh
    result = predictor._fresh_market_history_before(
        predictor._market_history,
        minute,
        allow_refresh=False,
    )

    assert result.empty
    assert isinstance(result.index, pd.DatetimeIndex)


def _drive_only_slot_result(tmp_path, monkeypatch, minute, history, seen):
    from types import SimpleNamespace

    monkeypatch.setattr(
        "prediction_universe.authoritative_roster",
        lambda: ["AAA"] + [f"X{i:03d}" for i in range(499)],
    )
    monkeypatch.setattr(
        "persistent_store.GoogleDriveStore",
        lambda: SimpleNamespace(
            upload_or_update=lambda local_path, remote, mime_type="application/octet-stream": {
                "status": "OK", "remote_path": remote,
            }
        ),
    )

    predictor = capture.AllNSEMinutePredictor(tmp_path)
    predictor.start = lambda: pytest.fail("drive-only inference must not seed INDstocks history")
    predictor._schedule_current_session_history_refresh = lambda _minute: pytest.fail(
        "drive-only inference must not refresh live history"
    )
    predictor._load_completed_fno_context = lambda _minute: ({}, "UNAVAILABLE", None)
    predictor._fetch_current_nifty_quote = lambda: pytest.fail(
        "drive-only inference must not fetch a live index quote"
    )
    predictor._trained_symbols = {"AAA"}
    predictor._model_status = {"manifest_sha256_match": True}
    predictor._history = history
    predictor._market_history = pd.DataFrame(
        columns=["Open", "High", "Low", "Close", "Volume"],
        index=pd.DatetimeIndex([], tz=IST, name="Datetime"),
    )

    def latest_features(price_df, market_df=None, fno=None, decision_timestamp=None,
                        feature_names=None):
        seen["decision_timestamp"] = decision_timestamp
        seen["stamps"] = list(price_df.index)
        return {"f1": float(price_df["Close"].iloc[-1])}

    predictor._model_api = SimpleNamespace(
        FEATURES=["f1"],
        active_feature_names=lambda: ["f1"],
        _latest_features=latest_features,
    )
    predictor._classifier = SimpleNamespace(
        predict_proba=lambda frame: np.array([[0.3, 0.7]])
    )
    predictor._regressor = SimpleNamespace(predict=lambda frame: np.array([0.01]))

    snapshot_dir = tmp_path / "all_universe_minute_snapshots"
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{
        "symbol": "AAA",
        "instrument_code": "NSE_1",
        "cycle_minute_ist": minute.isoformat(),
        "quote_status": "PASS",
        "actual_observed_price": 101.25,
        "quote_observed_at_ist": (minute + pd.Timedelta(seconds=37)).isoformat(),
        "day_volume": 10000,
    }]).to_parquet(
        snapshot_dir / f"snapshot_{minute:%Y%m%d_%H%M}.parquet", index=False
    )

    return predictor.run_for_capture(
        {
            "cycle_minute_ist": minute.isoformat(),
            "status": "STORED",
            "snapshot_persisted": True,
            "expected_symbol_count": 500,
            "row_count": 1,
            "snapshot_drive_path": (
                "production_data/all_universe_minute_snapshots/"
                f"{minute:%Y/%m/%d}/snapshot_{minute:%Y%m%d_%H%M}.parquet"
            ),
        },
        worker_root=tmp_path,
        drive_only=True,
    )


def test_off_grid_quote_uses_closed_decision_bar_without_feature_error(tmp_path, monkeypatch):
    minute = pd.Timestamp("2026-10-21 10:20:00", tz=IST)
    idx = pd.date_range(end=minute, periods=13, freq="5min", tz=IST, name="Datetime")
    history = {
        "AAA": pd.DataFrame(
            {
                "Open": 100.0, "High": 102.0, "Low": 99.0,
                "Close": 101.0, "Volume": 1000.0,
            },
            index=idx,
        )
    }
    seen = {}
    result = _drive_only_slot_result(tmp_path, monkeypatch, minute, history, seen)

    assert result["status"] == "STORED"
    assert result["prediction_count"] == 1
    assert result["prediction_status_counts"].get("FEATURE_BUILD_ERROR", 0) == 0
    assert pd.Timestamp(seen["decision_timestamp"]) == minute
    assert seen["stamps"][-1] == minute


def test_no_closed_decision_bar_is_warmup_not_feature_error(tmp_path, monkeypatch):
    minute = pd.Timestamp("2026-10-21 10:25:00", tz=IST)
    seen = {}
    result = _drive_only_slot_result(tmp_path, monkeypatch, minute, {}, seen)

    assert result["status"] == "STORED"
    assert result["prediction_count"] == 0
    assert result["prediction_status_counts"].get("FEATURE_BUILD_ERROR", 0) == 0
    assert result["prediction_status_counts"].get("WARMING_HISTORY") == 1
    assert "decision_timestamp" not in seen


def test_run_for_capture_hoists_thresholds_batches_inference_and_reuses_market_features(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import all_nse_minute_prediction_capture as capture
    import prediction_universe

    minute = pd.Timestamp("2026-10-21 10:20:00", tz=IST)
    idx = pd.date_range(end=minute, periods=13, freq="5min", tz=IST, name="Datetime")
    syms = ["AAA", "BBB", "CCC"]
    roster = syms + [f"X{i:03d}" for i in range(497)]
    monkeypatch.setattr(prediction_universe, "authoritative_roster", lambda: roster)
    monkeypatch.setattr(
        "persistent_store.GoogleDriveStore",
        lambda: SimpleNamespace(
            upload_or_update=lambda local_path, remote, mime_type="application/octet-stream": {
                "status": "OK", "remote_path": remote,
            }
        ),
    )

    predictor = capture.AllNSEMinutePredictor(tmp_path)
    predictor._load_completed_fno_context = lambda _minute: ({}, "UNAVAILABLE", None)
    predictor._trained_symbols = set(syms)
    predictor._model_status = {"manifest_sha256_match": True, "training_symbol_count": 3}
    predictor._history = {
        sym: pd.DataFrame(
            {"Open": 100.0 + i, "High": 102.0 + i, "Low": 99.0 + i, "Close": 101.0 + i, "Volume": 1000.0},
            index=idx,
        )
        for i, sym in enumerate(syms)
    }
    predictor._market_history = pd.DataFrame(
        {"Open": 24000.0, "High": 24010.0, "Low": 23990.0, "Close": 24005.0, "Volume": 0.0},
        index=idx,
    )

    counts = {"thresholds": 0, "prepare_mkt": 0, "latest_features": 0, "batch_proba": 0, "batch_reg": 0}

    def fake_thresholds():
        counts["thresholds"] += 1
        return 0.60, 0.40

    def fake_prepare_market(mkt_df):
        counts["prepare_mkt"] += 1
        return {"prepared": len(mkt_df)}

    def fake_latest_features(price_df, market_df=None, fno=None, decision_timestamp=None,
                             feature_names=None, prepared_market_features=None):
        counts["latest_features"] += 1
        assert prepared_market_features == {"prepared": len(idx)}
        return {"f1": float(price_df["Close"].iloc[-1])}

    def fake_predict_proba(frame):
        counts["batch_proba"] += 1
        return np.tile([0.3, 0.7], (len(frame), 1))

    def fake_predict_reg(frame):
        counts["batch_reg"] += 1
        return np.full(len(frame), 0.015)

    predictor._model_api = SimpleNamespace(
        FEATURES=["f1"],
        active_feature_names=lambda: ["f1"],
        signal_thresholds=fake_thresholds,
        prepare_market_features=fake_prepare_market,
        _latest_features=fake_latest_features,
    )
    predictor._classifier = SimpleNamespace(predict_proba=fake_predict_proba)
    predictor._regressor = SimpleNamespace(predict=fake_predict_reg)

    snapshot_dir = tmp_path / "all_universe_minute_snapshots"
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([
        {
            "symbol": sym,
            "instrument_code": f"NSE_{i+1}",
            "cycle_minute_ist": minute.isoformat(),
            "quote_status": "PASS",
            "actual_observed_price": 101.0 + i,
            "quote_observed_at_ist": (minute + pd.Timedelta(seconds=10)).isoformat(),
            "day_volume": 10000,
        }
        for i, sym in enumerate(syms)
    ]).to_parquet(snapshot_dir / f"snapshot_{minute:%Y%m%d_%H%M}.parquet", index=False)

    res = predictor.run_for_capture(
        {
            "cycle_minute_ist": minute.isoformat(),
            "status": "STORED",
            "snapshot_persisted": True,
            "expected_symbol_count": 500,
            "row_count": len(syms),
            "snapshot_drive_path": f"production_data/all_universe_minute_snapshots/{minute:%Y/%m/%d}/snapshot_{minute:%Y%m%d_%H%M}.parquet",
        },
        worker_root=tmp_path,
        drive_only=True,
    )
    assert res["status"] == "STORED"
    assert res["prediction_count"] == 3
    assert counts["thresholds"] == 1
    assert counts["prepare_mkt"] == 1
    assert counts["latest_features"] == 3
    assert counts["batch_proba"] == 1
    assert counts["batch_reg"] == 1


def test_hourly_opening_recovery_reuses_requests_and_archives_older_bars(tmp_path, monkeypatch):
    import indstocks_client

    predictor = capture.AllNSEMinutePredictor(tmp_path)
    minute = pd.Timestamp("2026-12-18 11:00", tz=IST)
    opening = minute.normalize() + pd.Timedelta(hours=9, minutes=20)
    predictor._seed_ready = predictor._seed_complete = True
    predictor._codes = {"AAA": "NSE_100", "BBB": "NSE_101"}
    predictor._nifty_code = None
    monkeypatch.setattr(capture, "HISTORY_BATCH_SIZE", 1)
    monkeypatch.setattr(predictor, "_reserve_history_request_slot", lambda: None)
    monkeypatch.setattr(predictor, "_fetch_yahoo_nifty_history", lambda _: pd.DataFrame())
    predictor._history = {
        "AAA": pd.DataFrame({"Open": 100., "High": 101., "Low": 99.,
                             "Close": 100., "Volume": 10.},
                            index=pd.DatetimeIndex([opening + pd.Timedelta(minutes=5),
                                                    minute - pd.Timedelta(minutes=5)])),
        "BBB": pd.DataFrame({"Open": 100., "High": 101., "Low": 99.,
                             "Close": 100., "Volume": 10.},
                            index=pd.DatetimeIndex([opening])),
    }
    calls, archived = [], {}

    def persist(frames, sources, cutoff):
        archived.update(frames)
        return {"status": "OK"}

    monkeypatch.setattr(predictor, "_persist_history_archive", persist)

    def request(method, path, *, params):
        calls.append(params)
        code = params["scrip-codes"]
        start = pd.Timestamp(params["start_time"], unit="ms", tz="UTC").tz_convert(IST)
        end = pd.Timestamp(params["end_time"], unit="ms", tz="UTC").tz_convert(IST)
        stamps = [end]
        if start <= opening - pd.Timedelta(minutes=5):
            stamps.append(opening)
        # Provider stamps at bar start; parser converts to completed close.
        candles = [{"ts": int((t - pd.Timedelta(minutes=5)).timestamp()),
                    "o": 100, "h": 101, "l": 99, "c": 100, "v": 10} for t in stamps]
        class Response:
            def json(self):
                return {"success": True, "data": {code: {"candles": candles}}}
        return Response()

    monkeypatch.setattr(indstocks_client, "_request", request)
    summary = predictor._refresh_current_session_history(minute)
    assert len(calls) == 2 and summary["opening_recovery_symbols"] == 1
    starts = {c["scrip-codes"]: pd.Timestamp(c["start_time"], unit="ms", tz="UTC").tz_convert(IST)
              for c in calls}
    assert starts["NSE_100"].strftime("%H:%M") == "09:15"
    assert starts["NSE_101"].strftime("%H:%M") == "09:30"
    assert opening in predictor._history["AAA"].index and opening in archived["AAA"].index
    assert opening not in archived["BBB"].index
    calls.clear()
    assert predictor._refresh_current_session_history(minute + pd.Timedelta(minutes=5))["opening_recovery_symbols"] == 0
    assert len(calls) == 2
    assert all(pd.Timestamp(c["start_time"], unit="ms", tz="UTC").tz_convert(IST).strftime("%H:%M") == "09:35"
               for c in calls)
