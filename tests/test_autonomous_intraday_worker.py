from __future__ import annotations

from datetime import date, datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from autonomous_intraday_worker import (
    current_session_completed,
    is_fresh_current_session,
    normalize_bars,
    segment_should_stop,
    is_all_nse_capture_slot,
)
from selfdriving.sd_intraday_v2 import _session_rows
from verify_minute_prediction_persistence import _required_prediction_snapshot_keys

IST = ZoneInfo("Asia/Kolkata")


def _bars(start: str, count: int, *, tz=IST) -> pd.DataFrame:
    index = pd.date_range(start, periods=count, freq="min", tz=tz)
    close = 100 + np.arange(count) * 0.03 + np.sin(np.arange(count) / 4) * 0.1
    return pd.DataFrame(
        {
            "Open": close - 0.01,
            "High": close + 0.05,
            "Low": close - 0.05,
            "Close": close,
            "Volume": np.full(count, 1000.0),
        },
        index=index,
    )


def test_segment_worker_stops_at_expected_nse_market_bounds():
    assert segment_should_stop(datetime(2026, 10, 13, 12, 15, tzinfo=IST), "morning")
    assert not segment_should_stop(datetime(2026, 10, 13, 12, 14, tzinfo=IST), "morning")
    assert not segment_should_stop(datetime(2026, 10, 13, 15, 29, tzinfo=IST), "afternoon")
    assert segment_should_stop(datetime(2026, 10, 13, 15, 30, tzinfo=IST), "afternoon")
    assert segment_should_stop(datetime(2026, 10, 17, 10, 0, tzinfo=IST), "once")


def test_all_nse_capture_uses_five_minute_session_anchors():
    assert is_all_nse_capture_slot(datetime(2026, 10, 21, 9, 15, 20, tzinfo=IST))
    assert is_all_nse_capture_slot(datetime(2026, 10, 21, 9, 20, tzinfo=IST))
    assert is_all_nse_capture_slot(datetime(2026, 10, 21, 15, 25, tzinfo=IST))
    assert is_all_nse_capture_slot(datetime(2026, 10, 21, 15, 30, tzinfo=IST))
    assert not is_all_nse_capture_slot(datetime(2026, 10, 21, 9, 17, tzinfo=IST))
    assert not is_all_nse_capture_slot(datetime(2026, 10, 21, 15, 35, tzinfo=IST))
    assert not is_all_nse_capture_slot(datetime(2026, 10, 24, 10, 0, tzinfo=IST))


def test_late_tick_still_resolves_to_its_anchor_within_grace():
    from autonomous_intraday_worker import all_nse_capture_slot

    assert all_nse_capture_slot(
        datetime(2026, 10, 21, 10, 7, 30, tzinfo=IST), grace_minutes=3
    ) == pd.Timestamp("2026-10-21 10:05:00", tz=IST)
    assert all_nse_capture_slot(
        datetime(2026, 10, 21, 10, 5, 20, tzinfo=IST), grace_minutes=3
    ) == pd.Timestamp("2026-10-21 10:05:00", tz=IST)
    assert all_nse_capture_slot(
        datetime(2026, 10, 21, 10, 9, 0, tzinfo=IST), grace_minutes=3
    ) is None
    assert all_nse_capture_slot(
        datetime(2026, 10, 21, 10, 9, 0, tzinfo=IST), grace_minutes=0
    ) is None
    assert all_nse_capture_slot(
        datetime(2026, 10, 21, 10, 5, 0, tzinfo=IST), grace_minutes=0
    ) == pd.Timestamp("2026-10-21 10:05:00", tz=IST)
    assert all_nse_capture_slot(
        datetime(2026, 10, 21, 15, 33, 0, tzinfo=IST), grace_minutes=3
    ) == pd.Timestamp("2026-10-21 15:30:00", tz=IST)
    assert all_nse_capture_slot(
        datetime(2026, 10, 21, 15, 34, 0, tzinfo=IST), grace_minutes=3
    ) is None
    assert all_nse_capture_slot(
        datetime(2026, 10, 21, 15, 35, 0, tzinfo=IST), grace_minutes=4
    ) is None


def test_normalize_and_freshness_use_current_completed_candles():
    now = pd.Timestamp("2026-10-13 11:00:30", tz=IST)
    raw = _bars("2026-10-13 10:55", 6)
    raw.index.name = "timestamp"
    normalized = normalize_bars(raw)
    completed = current_session_completed(normalized, now)
    fresh, details = is_fresh_current_session(completed, now)

    assert len(completed) == 5
    assert fresh is True
    assert details["status"] == "PASS"
    assert completed.index.max() == pd.Timestamp("2026-10-13 10:59:00", tz=IST)


def test_normalize_bars_handles_duplicate_yahoo_multilevel_fields():
    columns = pd.MultiIndex.from_tuples(
        [
            ("Open", "HCLTECH.NS"),
            ("High", "HCLTECH.NS"),
            ("Low", "HCLTECH.NS"),
            ("Close", "HCLTECH.NS"),
            ("Volume", "HCLTECH.NS"),
            ("Open", "duplicate-provider-column"),
        ]
    )
    raw = pd.DataFrame(
        [[100.0, 101.0, 99.0, 100.5, 1200.0, 999.0]],
        columns=columns,
        index=pd.DatetimeIndex(["2026-10-13 10:00:00"], tz=IST),
    )

    normalized = normalize_bars(raw)

    assert not normalized.empty
    assert normalized.iloc[0]["Open"] == 100.0
    assert normalized.iloc[0]["High"] == 101.0
    assert normalized.iloc[0]["Close"] == 100.5
    assert normalized.columns.is_unique


def test_worker_rejects_stale_candles():
    now = pd.Timestamp("2026-10-13 11:10:00", tz=IST)
    old = _bars("2026-10-13 10:00", 5)
    fresh, details = is_fresh_current_session(old, now)
    assert fresh is False
    assert details["status"] == "STALE"


def test_live_inference_can_emit_minute_anchors_while_training_default_stays_five_minutes():
    prices = _bars("2026-10-13 09:15", 100)
    prices["symbol"] = "HCLTECH"
    market = _bars("2026-10-13 09:15", 100)

    minute_rows = _session_rows(
        prices,
        market,
        (5, 15, 30),
        include_future=False,
        decision_interval_minutes=1,
    )
    default_rows = _session_rows(
        prices,
        market,
        (5, 15, 30),
        include_future=False,
    )

    minute_anchors = {
        pd.Timestamp(row["decision_timestamp"])
        for row in minute_rows
    }
    default_anchors = {
        pd.Timestamp(row["decision_timestamp"])
        for row in default_rows
    }

    assert len(minute_anchors) > len(default_anchors) * 4
    assert len(default_anchors) >= 10
    assert all(ts.second == 0 for ts in minute_anchors)


def test_cloud_run_worker_tick_skips_weekend_and_persists_stopped_status_once(tmp_path, monkeypatch):
    from autonomous_intraday_worker import AutonomousIntradayWorker

    worker = AutonomousIntradayWorker(
        segment="service",
        root=tmp_path,
        flush_every=5,
    )
    flush_calls = []
    monkeypatch.setattr(
        worker,
        "_flush",
        lambda final=False: (
            flush_calls.append(final)
            or {
                "status": "OK",
                "data_partitions_synced": 0,
                "ledger_synced": False,
                "status_synced": True,
                "errors": [],
            }
        ),
    )

    result = worker.tick_once(datetime(2026, 10, 17, 10, 15, tzinfo=IST))
    second = worker.tick_once(datetime(2026, 10, 17, 10, 16, tzinfo=IST))

    assert result["status"] == "MARKET_CLOSED"
    assert second["status"] == "MARKET_CLOSED"
    assert worker.cycle_count == 0
    assert worker.run_status == "STOPPED"
    assert flush_calls == [True]


def test_cloud_run_worker_runs_at_most_one_cycle_per_minute(tmp_path, monkeypatch):
    from autonomous_intraday_worker import AutonomousIntradayWorker

    worker = AutonomousIntradayWorker(
        segment="service",
        root=tmp_path,
        flush_every=5,
    )
    monkeypatch.setattr(worker, "_hydrate_daily_ledger", lambda: None)
    calls = []
    monkeypatch.setattr(
        worker,
        "_cycle",
        lambda: calls.append("cycle") or {"errors": [], "predictions_written": 2},
    )
    tick_time = datetime(2026, 10, 13, 11, 15, 30, tzinfo=IST)

    first = worker.tick_once(tick_time)
    duplicate = worker.tick_once(tick_time.replace(second=50))

    assert first["status"] == "PASS"
    assert duplicate["status"] == "DUPLICATE_MINUTE_SKIPPED"
    assert len(calls) == 1
    assert worker.cycle_count == 1



def test_beta_v2_runtime_imports_numpy_alias():
    from selfdriving import sd_v2_runtime

    assert sd_v2_runtime.np is np


def test_prediction_health_distinguishes_runtime_failure_from_valid_abstain():
    from autonomous_intraday_worker import _prediction_row_failure

    failure = _prediction_row_failure(
        "RBLBANK",
        {
            "horizon_min": 5,
            "signal": "ABSTAIN",
            "reason": "NameError: name 'np' is not defined",
        },
    )
    assert failure == {
        "symbol": "RBLBANK",
        "horizon_min": 5,
        "error": "Prediction unavailable: NameError: name 'np' is not defined",
    }

    valid_abstain = _prediction_row_failure(
        "RBLBANK",
        {
            "horizon_min": 5,
            "signal": "ABSTAIN",
            "signal_reason": "NO_VALIDATED_ACTION_BAND",
            "probability_up": 0.51,
            "decision_timestamp": "2026-10-14T05:09:00Z",
        },
    )
    assert valid_abstain is None


def test_cloud_run_partial_prediction_tick_flushes_immediately(tmp_path, monkeypatch):
    from autonomous_intraday_worker import AutonomousIntradayWorker

    worker = AutonomousIntradayWorker(
        segment="service",
        root=tmp_path,
        flush_every=5,
    )
    monkeypatch.setattr(worker, "_hydrate_daily_ledger", lambda: None)
    monkeypatch.setattr(
        worker,
        "_cycle",
        lambda: {
            "errors": [
                {"symbol": "RBLBANK", "horizon_min": 5, "error": "Prediction unavailable"}
            ],
            "predictions_written": 6,
            "prediction_rows_valid": 0,
            "prediction_errors": 6,
            "prediction_abstains": 0,
        },
    )
    flush_calls = []
    monkeypatch.setattr(
        worker,
        "_flush",
        lambda final=False: (
            flush_calls.append(final)
            or {
                "status": "OK",
                "data_partitions_synced": 5,
                "ledger_synced": True,
                "status_synced": True,
                "errors": [],
            }
        ),
    )

    result = worker.tick_once(datetime(2026, 10, 14, 10, 15, 30, tzinfo=IST))

    assert result["status"] == "PARTIAL"
    assert result["flush"]["status"] == "OK"
    assert flush_calls == [False]



def test_worker_health_records_empty_prediction_output_as_failure(tmp_path, monkeypatch):
    from autonomous_intraday_worker import AutonomousIntradayWorker

    worker = AutonomousIntradayWorker(
        segment="service",
        root=tmp_path,
        flush_every=5,
    )
    monkeypatch.setattr(worker, "_hydrate_daily_ledger", lambda: None)
    monkeypatch.setattr(
        worker,
        "_cycle",
        lambda: {
            "errors": [
                {
                    "symbol": "RBLBANK",
                    "error": "Intraday runtime produced no prediction rows after warmup",
                }
            ],
            "predictions_written": 0,
            "prediction_rows_valid": 0,
            "prediction_errors": 1,
            "prediction_abstains": 0,
            "warmup_symbols": [
                {"symbol": "RBLBANK", "rows": 85, "required": 80,
                 "reason": "runtime produced no eligible rows"}
            ],
        },
    )
    flush_calls = []
    monkeypatch.setattr(
        worker,
        "_flush",
        lambda final=False: (
            flush_calls.append(final)
            or {
                "status": "OK",
                "data_partitions_synced": 5,
                "ledger_synced": True,
                "status_synced": True,
                "errors": [],
            }
        ),
    )

    result = worker.tick_once(datetime(2026, 10, 14, 10, 16, 30, tzinfo=IST))

    assert result["status"] == "PARTIAL"
    assert result["summary"]["prediction_errors"] == 1
    assert result["flush"]["status"] == "OK"
    assert flush_calls == [False]


def test_worker_health_endpoint_retains_specific_prediction_error(monkeypatch):
    from autonomous_intraday_worker_service import STATE, _record_tick_result

    original = dict(STATE)
    try:
        _record_tick_result({
            "status": "PARTIAL",
            "summary": {
                "errors": [
                    {
                        "symbol": "RBLBANK",
                        "horizon_min": 5,
                        "error": "Prediction unavailable: NameError: name 'np' is not defined",
                    }
                ]
            },
        })
        assert "NameError: name 'np' is not defined" in STATE["last_error"]
    finally:
        STATE.clear()
        STATE.update(original)


def test_cloud_run_worker_final_minute_flushes_successful_prediction_batch(tmp_path, monkeypatch):
    from autonomous_intraday_worker import AutonomousIntradayWorker

    worker = AutonomousIntradayWorker(
        segment="service",
        root=tmp_path,
        flush_every=5,
    )
    monkeypatch.setattr(worker, "_hydrate_daily_ledger", lambda: None)
    monkeypatch.setattr(
        worker,
        "_cycle",
        lambda: {
            "errors": [],
            "predictions_written": 30,
            "prediction_rows_valid": 30,
            "prediction_errors": 0,
            "prediction_abstains": 0,
        },
    )
    flush_calls = []
    monkeypatch.setattr(
        worker,
        "_flush",
        lambda final=False: (
            flush_calls.append(final)
            or {
                "status": "OK",
                "data_partitions_synced": 5,
                "ledger_synced": True,
                "status_synced": True,
                "errors": [],
            }
        ),
    )

    result = worker.tick_once(datetime(2026, 10, 13, 15, 29, 30, tzinfo=IST))

    assert result["status"] == "PASS"
    assert result["flush"]["status"] == "OK"
    assert flush_calls == [True]
    assert result["worker_status"] == "STOPPED"


def test_cloud_run_closed_tick_retries_final_flush_when_local_ledger_exists(tmp_path, monkeypatch):
    from autonomous_intraday_worker import AutonomousIntradayWorker

    worker = AutonomousIntradayWorker(
        segment="service",
        root=tmp_path,
        flush_every=5,
    )
    closed_time = datetime(2026, 10, 17, 10, 15, tzinfo=IST)
    worker._ensure_paths(pd.Timestamp(closed_time))
    assert worker.daily_ledger is not None
    worker.daily_ledger.write_text('{"prediction_id":"unsynced-test-row"}\\n', encoding="utf-8")

    flush_calls = []
    monkeypatch.setattr(
        worker,
        "_flush",
        lambda final=False: (
            flush_calls.append(final)
            or {
                "status": "OK",
                "data_partitions_synced": 0,
                "ledger_synced": True,
                "status_synced": True,
                "errors": [],
            }
        ),
    )

    result = worker.tick_once(closed_time)

    assert result["status"] == "MARKET_CLOSED"
    assert result["run_status"] == "STOPPED"
    assert flush_calls == [True]



def test_minute_snapshot_persists_prediction_and_actual_price_to_drive(tmp_path, monkeypatch):
    import json
    import sys
    from types import SimpleNamespace
    from autonomous_intraday_worker import AutonomousIntradayWorker

    uploads = []

    class FakeDriveStore:
        def upload_or_update(self, local_path, remote_path, mime_type=None):
            with open(local_path, encoding="utf-8") as handle:
                content = handle.read()
            uploads.append({
                "remote_path": remote_path,
                "mime_type": mime_type,
                "content": content,
            })
            return {"status": "updated", "path": remote_path}

    monkeypatch.setitem(
        sys.modules, "persistent_store", SimpleNamespace(GoogleDriveStore=FakeDriveStore)
    )
    worker = AutonomousIntradayWorker(segment="service", root=tmp_path)
    worker.last_minute_snapshot_rows = [{
        "record_type": "intraday_minute_observation",
        "symbol": "SBIN",
        "actual_observed_close": 812.35,
        "actual_observed_timestamp_ist": "2026-10-14T10:14:00+05:30",
        "predictions": [{
            "horizon_min": 5,
            "signal": "BUY",
            "predicted_price": 814.0,
            "outcome_status": "WAITING_FOR_HORIZON",
        }],
    }]

    result = worker._persist_minute_snapshot(
        pd.Timestamp("2026-10-14 10:15:00", tz=IST), {"status": "PASS"}
    )

    assert result["status"] == "OK"
    assert result["snapshot_rows"] == 1
    assert result["prediction_rows"] == 1
    assert uploads[0]["remote_path"] == (
        "production_data/intraday_minute_snapshots/2026/10/14/"
        "snapshot_20261014_1015.jsonl"
    )
    saved = json.loads(uploads[0]["content"].strip())
    assert saved["actual_observed_close"] == 812.35
    assert saved["predictions"][0]["predicted_price"] == 814.0
    assert saved["predictions"][0]["outcome_status"] == "WAITING_FOR_HORIZON"



def test_all_nse_history_refresh_is_started_before_quote_capture(monkeypatch):
    import autonomous_intraday_worker_service as service

    calls = []

    class FakePredictor:
        def start(self):
            calls.append(("start", None))

        def _schedule_current_session_history_refresh(self, minute):
            calls.append(("refresh", minute))
            return {"status": "SCHEDULED_ASYNC", "minute": minute.isoformat()}

    monkeypatch.setattr(service, "ALL_NSE_MINUTE_PREDICTOR", FakePredictor())
    result = service._prepare_all_nse_history_before_capture(
        pd.Timestamp("2026-10-28 14:20:12", tz=IST)
    )
    assert [name for name, _ in calls] == ["start", "refresh"]
    assert calls[1][1] == pd.Timestamp("2026-10-28 14:20:00", tz=IST)
    assert result["status"] == "SCHEDULED_ASYNC"

    calls.clear()
    result = service._prepare_all_nse_history_before_capture(
        pd.Timestamp("2026-10-28 14:24:12", tz=IST)
    )
    assert [name for name, _ in calls] == ["start"]
    assert result["status"] == "NOT_SCHEDULED"


def test_service_drive_preflight_failure_is_diagnostic_not_startup_exception(monkeypatch):
    import persistent_store
    from autonomous_intraday_worker_service import STATE, _preflight

    original = dict(STATE)
    monkeypatch.setattr(
        persistent_store,
        "drive_status",
        lambda require_write=True: {
            "configured": True,
            "reachable": False,
            "write_ready": False,
            "auth_method": "oauth",
            "reason": "simulated expired OAuth token",
        },
    )
    try:
        result = _preflight()
        assert result["ready"] is False
        assert STATE["drive_preflight_status"] == "ERROR"
        assert "simulated expired OAuth token" in STATE["drive_preflight"]["reason"]
        assert "Google Drive preflight failed" in STATE["last_error"]
    finally:
        STATE.clear()
        STATE.update(original)


def test_live_inference_can_record_abstentions_after_opening_window_before_training_minimum():
    prices = _bars("2026-10-13 09:15", 16)
    prices["symbol"] = "HCLTECH"
    market = _bars("2026-10-13 09:15", 16)

    live_rows = _session_rows(
        prices,
        market,
        (5, 10, 15, 20, 25, 30),
        include_future=False,
        decision_interval_minutes=1,
    )
    training_rows = _session_rows(
        prices,
        market,
        (5, 10, 15, 20, 25, 30),
        include_future=True,
    )

    assert live_rows
    assert {row["horizon_min"] for row in live_rows} == {5, 10, 15, 20, 25, 30}
    assert all(pd.Timestamp(row["decision_timestamp"]).tz_convert(IST).strftime("%H:%M") == "09:30" for row in live_rows)
    assert all(pd.isna(row["target_timestamp"]) for row in live_rows)
    assert training_rows == []


def test_prediction_audit_starts_after_opening_warmup_and_caps_live_minutes():
    day = date(2026, 10, 21)
    full_session_keys = [
        (pd.Timestamp(day, tz=IST) + pd.Timedelta(minutes=9 * 60 + 15 + offset)).strftime("%Y%m%d_%H%M")
        for offset in range(0, 380, 5)
    ]

    required, first_key = _required_prediction_snapshot_keys(full_session_keys, day)

    assert first_key == "20261021_0935"
    assert len(required) == 71
    assert required[0] == "20261021_0935"
    assert required[-1] == "20261021_1525"

    live_through_0930 = [key for key in full_session_keys if key <= "20261021_0930"]
    required_live, _ = _required_prediction_snapshot_keys(live_through_0930, day)
    assert required_live == []

    live_through_0931 = [key for key in full_session_keys if key <= "20261021_0931"]
    required_live, _ = _required_prediction_snapshot_keys(live_through_0931, day)
    assert required_live == []


def test_watchlist_uses_fresh_drive_pit_news_when_live_rss_has_no_symbol_matches(tmp_path, monkeypatch):
    import autonomous_intraday_worker as worker_module
    from autonomous_intraday_worker import AutonomousIntradayWorker

    worker = AutonomousIntradayWorker(
        segment="service",
        root=tmp_path,
        flush_every=5,
    )
    worker.news_context_status = "FRESH"
    worker.news_manifest = {"checked_at_utc": "2026-11-09T04:30:00+00:00"}
    worker.news_context_by_symbol = {
        "SBIN": {
            "article_count_24h": 3,
            "news_event_impact_24h": 0.8,
            "source_count_24h": 2,
            "latest_news_available_at_utc": "2026-11-09T04:25:00+00:00",
        },
        "RELIANCE": {
            "article_count_24h": 1,
            "news_event_impact_24h": 0.9,
            "source_count_24h": 1,
            "latest_news_available_at_utc": "2026-11-09T04:20:00+00:00",
        },
        "TCS": {
            "article_count_24h": 0,
            "news_event_impact_24h": 1.0,
            "source_count_24h": 3,
            "latest_news_available_at_utc": "2026-11-09T04:15:00+00:00",
        },
    }
    monkeypatch.setattr(
        worker_module,
        "_watchlist",
        lambda _limit: ([], {"status": "NO_SOURCE_MATCHES", "article_count": 0}),
    )

    worker._refresh_watchlist_if_due()

    assert worker.symbols == ["SBIN", "RELIANCE"]
    assert worker.watchlist_meta["status"] == "PIT_NEWS_FALLBACK"
    assert worker.watchlist_meta["fallback_source"] == "GOOGLE_DRIVE_PIT_ARCHIVE"


def test_watchlist_does_not_use_stale_drive_pit_news_as_fallback(tmp_path, monkeypatch):
    import autonomous_intraday_worker as worker_module
    from autonomous_intraday_worker import AutonomousIntradayWorker

    worker = AutonomousIntradayWorker(
        segment="service",
        root=tmp_path,
        flush_every=5,
    )
    worker.news_context_status = "STALE_OR_PARTIAL"
    worker.news_context_by_symbol = {
        "SBIN": {
            "article_count_24h": 3,
            "news_event_impact_24h": 0.8,
            "source_count_24h": 2,
            "latest_news_available_at_utc": "2026-10-27T09:00:00+00:00",
        },
    }
    monkeypatch.setattr(
        worker_module,
        "_watchlist",
        lambda _limit: ([], {"status": "NO_SOURCE_MATCHES", "article_count": 0}),
    )

    worker._refresh_watchlist_if_due()

    assert worker.symbols == []
    assert worker.watchlist_meta["status"] == "NO_SOURCE_MATCHES"


def test_all_nse_in_worker_prediction_disabled_delegates(monkeypatch):
    import autonomous_intraday_worker_service as service

    calls = []

    class FakePredictor:
        def run_for_capture(self, *args, **kwargs):
            calls.append((args, kwargs))
            return {"status": "STORED"}

    monkeypatch.setattr(service, "ALL_NSE_MINUTE_PREDICTOR", FakePredictor())
    monkeypatch.setattr(service, "ALL_NSE_IN_WORKER_PREDICTION", False)
    capture = {
        "status": "STORED",
        "cycle_minute_ist": "2026-11-16T09:20:00+05:30",
        "snapshot_drive_path": "production_data/all_universe_minute_snapshots/2026/11/16/manifest_20261116_0920.json",
    }

    result = service._run_all_nse_prediction_in_worker(capture)

    assert result["status"] == "DELEGATED_TO_GITHUB_ACTIONS"
    assert result["cycle_minute_ist"] == capture["cycle_minute_ist"]
    assert "disabled" in result["reason"]
    assert calls == []


def test_all_nse_in_worker_prediction_runs_predictor_for_captured_slot(monkeypatch):
    import autonomous_intraday_worker_service as service

    calls = []

    class FakePredictor:
        def run_for_capture(self, capture, worker_root=None, *, drive_only=True):
            calls.append((capture, worker_root, drive_only))
            return {
                "status": "STORED",
                "cycle_minute_ist": capture["cycle_minute_ist"],
                "prediction_count": 3638,
            }

    monkeypatch.setattr(service, "ALL_NSE_MINUTE_PREDICTOR", FakePredictor())
    monkeypatch.setattr(service, "ALL_NSE_IN_WORKER_PREDICTION", True)
    capture = {
        "status": "STORED",
        "cycle_minute_ist": "2026-11-16T09:20:00+05:30",
        "snapshot_drive_path": "production_data/all_universe_minute_snapshots/2026/11/16/manifest_20261116_0920.json",
    }

    result = service._run_all_nse_prediction_in_worker(capture)

    assert result["status"] == "STORED"
    assert result["prediction_mode"] == "CLOUD_RUN_IN_WORKER"
    assert result["prediction_count"] == 3638
    assert result["prediction_latency_seconds"] >= 0
    assert calls == [(capture, service.WORKER_ROOT, False)]


def test_all_nse_in_worker_prediction_falls_back_on_error(monkeypatch):
    import autonomous_intraday_worker_service as service

    class FailingPredictor:
        def run_for_capture(self, *args, **kwargs):
            raise RuntimeError("simulated drive write failure")

    monkeypatch.setattr(service, "ALL_NSE_MINUTE_PREDICTOR", FailingPredictor())
    monkeypatch.setattr(service, "ALL_NSE_IN_WORKER_PREDICTION", True)
    capture = {"status": "STORED", "cycle_minute_ist": "2026-11-16T09:20:00+05:30"}

    result = service._run_all_nse_prediction_in_worker(capture)

    assert result["status"] == "PREDICTION_PENDING"
    assert "simulated drive write failure" in result["error"]
    assert "backlog drain" in result["reason"]


def test_all_nse_in_worker_prediction_falls_back_on_deadline(monkeypatch):
    import threading
    import time

    import autonomous_intraday_worker_service as service

    finished_event = threading.Event()
    release_event = threading.Event()

    class SlowPredictor:
        def run_for_capture(self, *args, **kwargs):
            release_event.wait(timeout=2.0)
            finished_event.set()
            return {"status": "STORED"}

    monkeypatch.setattr(service, "ALL_NSE_MINUTE_PREDICTOR", SlowPredictor())
    monkeypatch.setattr(service, "ALL_NSE_IN_WORKER_PREDICTION", True)
    monkeypatch.setattr(service, "ALL_NSE_IN_WORKER_DEADLINE_SECONDS", 0.05)
    capture = {"status": "STORED", "cycle_minute_ist": "2026-11-16T09:20:00+05:30"}
    slot_key = service._slot_key(capture["cycle_minute_ist"])

    try:
        result = service._run_all_nse_prediction_in_worker(capture)
        assert result["status"] == "PREDICTION_PENDING"
        assert "deadline" in result["reason"]
        assert result["prediction_latency_seconds"] >= 0.05
        assert slot_key in service._inflight_prediction_keys()
    finally:
        release_event.set()
        finished_event.wait(timeout=2.0)
        deadline = time.monotonic() + 2.0
        while slot_key in service._inflight_prediction_keys() and time.monotonic() < deadline:
            time.sleep(0.01)
        service._clear_prediction_inflight(slot_key)


def test_all_nse_in_worker_prediction_defers_when_tick_budget_too_small(monkeypatch):
    import autonomous_intraday_worker_service as service

    class NeverCalledPredictor:
        def run_for_capture(self, *args, **kwargs):
            raise AssertionError("predictor must not run when remaining tick budget < 15s")

    monkeypatch.setattr(service, "ALL_NSE_MINUTE_PREDICTOR", NeverCalledPredictor())
    monkeypatch.setattr(service, "ALL_NSE_IN_WORKER_PREDICTION", True)
    capture = {"status": "STORED", "cycle_minute_ist": "2026-11-27T09:20:00+05:30"}

    result = service._run_all_nse_prediction_in_worker(capture, deadline_seconds=5.0)
    assert result["status"] == "PREDICTION_PENDING"
    assert "Remaining tick budget" in result["reason"]


def test_backlog_drain_predicts_missing_slots(monkeypatch):
    import autonomous_intraday_worker_service as service
    import drive_all_nse_prediction_compiler as compiler
    import persistent_store

    minute = pd.Timestamp("2026-11-26T09:20:00", tz=IST)
    selections = [
        ({"cycle_minute_ist": minute.isoformat(), "snapshot_drive_path": "snap"}, None, minute),
        None,
    ]
    calls = []

    class FakePredictor:
        def run_for_capture(
            self, capture, worker_root=None, *, drive_only=True, isolate_session_state=False
        ):
            calls.append((capture, worker_root, drive_only, isolate_session_state))
            return {
                "status": "STORED",
                "cycle_minute_ist": capture["cycle_minute_ist"],
                "prediction_count": 10,
            }

    monkeypatch.setattr(service, "ALL_NSE_MINUTE_PREDICTOR", FakePredictor())
    monkeypatch.setattr(service, "ALL_NSE_IN_WORKER_PREDICTION", True)
    monkeypatch.setattr(service, "ALL_NSE_BACKLOG_DRAIN", True)
    monkeypatch.setattr(service, "ALL_NSE_BACKLOG_MAX_SLOTS", 5)
    monkeypatch.setattr(service, "ALL_NSE_BACKLOG_DEADLINE_SECONDS", 30.0)
    monkeypatch.setattr(
        compiler, "_recovery_capture", lambda store, target, **kwargs: selections.pop(0)
    )
    monkeypatch.setattr(
        compiler,
        "_find_remote",
        lambda store, path: {"id": "pred"} if "all_nse_minute_predictions" in path else {"id": "quote"},
    )
    monkeypatch.setattr(
        compiler,
        "_list_children",
        lambda store, folder_id: (
            [{"name": "manifest_20261126_0920.json"}] if folder_id == "quote" else []
        ),
    )
    monkeypatch.setattr(persistent_store, "GoogleDriveStore", lambda: object())

    report = service._drain_missing_prediction_slots(
        now=pd.Timestamp("2026-11-26T10:00:00", tz=IST)
    )

    assert report["drained"] == 1
    assert report["attempted"] == 1
    assert report["newest_stored_cycle_minute_ist"] == minute.isoformat()
    assert report["prediction_slots_missing_today"] == 0
    assert calls == [
        (
            {"cycle_minute_ist": minute.isoformat(), "snapshot_drive_path": "snap"},
            service.WORKER_ROOT,
            True,
            True,
        )
    ]


def test_backlog_drain_skips_scan_when_nothing_missing(monkeypatch):
    import autonomous_intraday_worker_service as service
    import drive_all_nse_prediction_compiler as compiler
    import persistent_store

    scans = []
    monkeypatch.setattr(service, "ALL_NSE_IN_WORKER_PREDICTION", True)
    monkeypatch.setattr(service, "ALL_NSE_BACKLOG_DRAIN", True)
    monkeypatch.setattr(
        compiler, "_recovery_capture", lambda store, target, **kwargs: scans.append(target)
    )
    monkeypatch.setattr(
        compiler,
        "_find_remote",
        lambda store, path: {"id": "pred"} if "all_nse_minute_predictions" in path else {"id": "quote"},
    )
    monkeypatch.setattr(
        compiler,
        "_list_children",
        lambda store, folder_id: (
            [{"name": "manifest_20261126_0920.json"}] if folder_id == "quote" else [{"name": "manifest_20261126_0920.json"}]
        ),
    )
    monkeypatch.setattr(persistent_store, "GoogleDriveStore", lambda: object())

    report = service._drain_missing_prediction_slots(
        now=pd.Timestamp("2026-11-26T10:00:00", tz=IST)
    )

    assert report["status"] == "NO_BACKLOG"
    assert report["drained"] == 0
    assert report["prediction_slots_missing_today"] == 0
    assert scans == []


def test_backlog_drain_is_disabled_by_flag(monkeypatch):
    import autonomous_intraday_worker_service as service

    monkeypatch.setattr(service, "ALL_NSE_BACKLOG_DRAIN", False)
    report = service._drain_missing_prediction_slots(
        now=pd.Timestamp("2026-11-26T10:00:00", tz=IST)
    )

    assert report["status"] == "DISABLED"
    assert report["drained"] == 0
    assert report["attempted"] == 0


def _stub_drain_drive(monkeypatch, *, quote_name="manifest_20261126_0920.json"):
    """Point the drain's cheap missing-slot count at one quote, no prediction."""
    import drive_all_nse_prediction_compiler as compiler
    import persistent_store

    monkeypatch.setattr(
        compiler,
        "_find_remote",
        lambda store, path: (
            {"id": "pred"} if "all_nse_minute_predictions" in path else {"id": "quote"}
        ),
    )
    monkeypatch.setattr(
        compiler,
        "_list_children",
        lambda store, folder_id: (
            [{"name": quote_name}] if folder_id == "quote" else []
        ),
    )
    monkeypatch.setattr(persistent_store, "GoogleDriveStore", lambda: object())


def test_backlog_drain_hard_caps_slow_slot(monkeypatch):
    import threading
    import time

    import autonomous_intraday_worker_service as service
    import drive_all_nse_prediction_compiler as compiler

    minute = pd.Timestamp("2026-11-28T09:20:00", tz=IST)
    slot_key = service._slot_key(minute)
    _stub_drain_drive(monkeypatch, quote_name="manifest_20261128_0920.json")
    release_event = threading.Event()
    finished_event = threading.Event()

    class SlowPredictor:
        def run_for_capture(self, *args, **kwargs):
            release_event.wait(timeout=2.0)
            finished_event.set()
            return {"status": "STORED"}

    monkeypatch.setattr(service, "ALL_NSE_MINUTE_PREDICTOR", SlowPredictor())
    monkeypatch.setattr(service, "ALL_NSE_IN_WORKER_PREDICTION", True)
    monkeypatch.setattr(service, "ALL_NSE_BACKLOG_DRAIN", True)
    monkeypatch.setattr(service, "ALL_NSE_BACKLOG_MAX_SLOTS", 5)
    monkeypatch.setattr(service, "ALL_NSE_BACKLOG_DEADLINE_SECONDS", 0.25)
    monkeypatch.setattr(service, "ALL_NSE_BACKLOG_MIN_SLOT_SECONDS", 0.05)
    monkeypatch.setattr(service, "ALL_NSE_IN_WORKER_DEADLINE_SECONDS", 0.25)
    monkeypatch.setattr(
        compiler,
        "_recovery_capture",
        lambda store, target, **kwargs: (
            {"cycle_minute_ist": minute.isoformat(), "snapshot_drive_path": "snap"},
            None,
            minute,
        ),
    )

    try:
        report = service._drain_missing_prediction_slots(
            now=pd.Timestamp("2026-11-28T10:00:00", tz=IST)
        )
        assert report["drained"] == 0
        assert report["attempted"] == 1
        assert report["results"][0]["status"] == "TIMEOUT"
        # The call is hard-capped; it must not wait for the 2s predictor.
        assert report["elapsed_seconds"] < 0.9
        assert slot_key in service._inflight_prediction_keys()
    finally:
        release_event.set()
        finished_event.wait(timeout=2.0)
        deadline = time.monotonic() + 2.0
        while slot_key in service._inflight_prediction_keys() and time.monotonic() < deadline:
            time.sleep(0.01)
        service._clear_prediction_inflight(slot_key)


def test_backlog_drain_excludes_inflight_slots(monkeypatch):
    import autonomous_intraday_worker_service as service
    import drive_all_nse_prediction_compiler as compiler

    minute = pd.Timestamp("2026-11-29T09:20:00", tz=IST)
    slot_key = service._slot_key(minute)
    service._mark_prediction_inflight(slot_key)
    _stub_drain_drive(monkeypatch, quote_name="manifest_20261129_0920.json")

    class NeverCalledPredictor:
        def run_for_capture(self, *args, **kwargs):
            raise AssertionError("drain must not predict while any slot is in flight")

    def fail_if_called(*args, **kwargs):
        raise AssertionError("drain must defer without scanning Drive while any slot is in flight")

    monkeypatch.setattr(service, "ALL_NSE_MINUTE_PREDICTOR", NeverCalledPredictor())
    monkeypatch.setattr(service, "ALL_NSE_IN_WORKER_PREDICTION", True)
    monkeypatch.setattr(service, "ALL_NSE_BACKLOG_DRAIN", True)
    monkeypatch.setattr(service, "ALL_NSE_BACKLOG_DEADLINE_SECONDS", 30.0)
    monkeypatch.setattr(compiler, "_recovery_capture", fail_if_called)

    try:
        report = service._drain_missing_prediction_slots(
            now=pd.Timestamp("2026-11-29T10:00:00", tz=IST)
        )
    finally:
        service._clear_prediction_inflight(slot_key)

    assert report["status"] == "DEFERRED_INFLIGHT"
    assert report["attempted"] == 0
    assert report["drained"] == 0
    assert report["inflight_slots"] == [slot_key]


def test_in_worker_prediction_defers_different_slot_while_inflight(monkeypatch):
    import autonomous_intraday_worker_service as service

    older_slot = service._slot_key("2026-11-30T09:20:00+05:30")
    capture = {"status": "STORED", "cycle_minute_ist": "2026-11-30T09:25:00+05:30"}
    service._mark_prediction_inflight(older_slot)

    class NeverCalledPredictor:
        def run_for_capture(self, *args, **kwargs):
            raise AssertionError("must not overlap a different slot while another is running")

    monkeypatch.setattr(service, "ALL_NSE_MINUTE_PREDICTOR", NeverCalledPredictor())
    monkeypatch.setattr(service, "ALL_NSE_IN_WORKER_PREDICTION", True)
    try:
        result = service._run_all_nse_prediction_in_worker(capture)
    finally:
        service._clear_prediction_inflight(older_slot)

    assert result["status"] == "PREDICTION_PENDING"
    assert "Another prediction thread is still running" in result["reason"]
    assert result["inflight_slots"] == [older_slot]


def test_in_worker_prediction_resumes_after_inflight_clears(monkeypatch):
    import autonomous_intraday_worker_service as service

    older_slot = service._slot_key("2026-11-30T09:20:00+05:30")
    capture = {"status": "STORED", "cycle_minute_ist": "2026-11-30T09:25:00+05:30"}
    service._mark_prediction_inflight(older_slot)
    service._clear_prediction_inflight(older_slot)

    class FastPredictor:
        def run_for_capture(self, *args, **kwargs):
            return {"status": "STORED", "prediction_count": 5}

    monkeypatch.setattr(service, "ALL_NSE_MINUTE_PREDICTOR", FastPredictor())
    monkeypatch.setattr(service, "ALL_NSE_IN_WORKER_PREDICTION", True)

    result = service._run_all_nse_prediction_in_worker(capture)

    assert result["status"] == "STORED"
    assert service._inflight_prediction_keys() == set()


def test_in_worker_prediction_skips_duplicate_inflight_slot(monkeypatch):
    import autonomous_intraday_worker_service as service

    capture = {"status": "STORED", "cycle_minute_ist": "2026-11-30T09:20:00+05:30"}
    slot_key = service._slot_key(capture["cycle_minute_ist"])
    service._mark_prediction_inflight(slot_key)

    class NeverCalledPredictor:
        def run_for_capture(self, *args, **kwargs):
            raise AssertionError("must not start a duplicate inference")

    monkeypatch.setattr(service, "ALL_NSE_MINUTE_PREDICTOR", NeverCalledPredictor())
    monkeypatch.setattr(service, "ALL_NSE_IN_WORKER_PREDICTION", True)
    try:
        result = service._run_all_nse_prediction_in_worker(capture)
    finally:
        service._clear_prediction_inflight(slot_key)

    assert result["status"] == "PREDICTION_PENDING"
    assert "already running" in result["reason"]


def test_in_worker_prediction_clears_inflight_marker(monkeypatch):
    import autonomous_intraday_worker_service as service

    capture = {"status": "STORED", "cycle_minute_ist": "2026-11-30T09:25:00+05:30"}
    slot_key = service._slot_key(capture["cycle_minute_ist"])

    class FastPredictor:
        def run_for_capture(self, *args, **kwargs):
            return {"status": "STORED", "prediction_count": 3}

    monkeypatch.setattr(service, "ALL_NSE_MINUTE_PREDICTOR", FastPredictor())
    monkeypatch.setattr(service, "ALL_NSE_IN_WORKER_PREDICTION", True)

    result = service._run_all_nse_prediction_in_worker(capture)

    assert result["status"] == "STORED"
    assert slot_key not in service._inflight_prediction_keys()


def test_resource_usage_reports_peak_rss_and_cpu():
    import autonomous_intraday_worker_service as service

    usage = service._resource_usage()

    assert set(usage) == {"peak_rss_mb", "cpu_seconds"}
    assert usage["peak_rss_mb"] is None or usage["peak_rss_mb"] > 0
    assert usage["cpu_seconds"] >= 0


def test_watchlist_prediction_skips_legacy_fallback_by_default(monkeypatch):
    import autonomous_intraday_worker as worker
    import all_nse_intraday_model as legacy
    import champion_model_api as champion

    monkeypatch.delenv("AUTONOMOUS_LEGACY_FALLBACK", raising=False)
    monkeypatch.setattr(legacy, "model_status", lambda: pytest.fail("legacy fallback must not run by default"))
    monkeypatch.setattr(champion, "_CFG", {"store": object()})
    monkeypatch.setattr(champion, "model_status", lambda: {"manifest_sha256_match": True, "features": ["f1"]})
    monkeypatch.setattr(champion, "prepare_market_features", lambda _mkt: None)

    def fail_features(*args, **kwargs):
        raise ValueError("Feature row unavailable: missing opening bar")

    monkeypatch.setattr(champion, "_latest_features", fail_features)
    idx = pd.date_range("2026-12-21 09:20", periods=4, freq="5min", tz=IST)
    bars = pd.DataFrame(
        {"Open": 100.0, "High": 101.0, "Low": 99.0, "Close": 100.5, "Volume": 1000.0},
        index=idx,
    )
    rows = worker._predict_session_close_5m("FOCUS", bars, bars, idx[-1])

    assert len(rows) == 1
    assert rows[0]["signal"] == "HOLD"
    assert "Feature row unavailable" in rows[0]["reason"]


def test_resample_1m_to_5m_close_produces_close_stamped_bars_and_preserves_nan_volume():
    from autonomous_intraday_worker import resample_1m_to_5m_close

    bars = _bars("2026-10-13 09:15", 20)
    bars["Volume"] = np.nan
    cutoff = pd.Timestamp("2026-10-13 09:30:00", tz=IST)

    out = resample_1m_to_5m_close(bars, cutoff=cutoff)

    assert list(out.index) == [
        pd.Timestamp("2026-10-13 09:20:00", tz=IST),
        pd.Timestamp("2026-10-13 09:25:00", tz=IST),
        pd.Timestamp("2026-10-13 09:30:00", tz=IST),
    ]
    assert out["Volume"].isna().all()
    assert out.loc[pd.Timestamp("2026-10-13 09:20:00", tz=IST), "Open"] == bars.iloc[0]["Open"]
    assert out.loc[pd.Timestamp("2026-10-13 09:20:00", tz=IST), "Close"] == bars.iloc[4]["Close"]


def test_worker_cycle_predicts_session_close_only_on_five_minute_anchors(tmp_path, monkeypatch):
    import json
    import autonomous_intraday_worker as worker_module
    from audit_autonomous_intraday_outcomes import evaluate_record

    worker = worker_module.AutonomousIntradayWorker(
        segment="service",
        root=tmp_path,
        flush_every=99,
    )
    worker.symbols = ["SBIN"]
    worker.last_watchlist_refresh = 1e12
    worker.last_news_context_refresh = 1e12

    monkeypatch.setattr(worker, "_hydrate_daily_ledger", lambda: None)
    monkeypatch.setattr(worker, "_refresh_news_context_if_due", lambda force=False: None)
    monkeypatch.setattr(worker, "_refresh_watchlist_if_due", lambda force=False: None)
    monkeypatch.setattr(worker, "_persist_minute_snapshot", lambda now, res: {"status": "OK"})
    monkeypatch.setattr(worker, "_flush", lambda final=False: {"status": "OK", "errors": []})
    monkeypatch.setattr(worker, "_champion_context_for_symbol", lambda sym, slot: None)

    full_day_1m = _bars("2026-10-13 09:15", 375)
    nifty_day_1m = _bars("2026-10-13 09:15", 375)
    monkeypatch.setattr(
        worker_module,
        "_fetch_stock_bars",
        lambda sym: (full_day_1m.copy(), "INDSTOCKS_API", {}),
    )
    monkeypatch.setattr(
        worker_module,
        "_fetch_market_bars",
        lambda bench: (nifty_day_1m.copy(), "HIST"),
    )

    predict_calls = []

    def fake_predict(sym, stock_hist, mkt_hist, slot, fno_context=None):
        predict_calls.append(slot)
        target = pd.Timestamp("2026-10-13 15:30:00", tz=IST)
        return [{
            "symbol": sym,
            "horizon_min": int((target - slot).total_seconds() // 60),
            "calibration_horizon_min": 390,
            "prediction_horizon": "session_close",
            "decision_timestamp": slot.isoformat(),
            "target_timestamp": target.isoformat(),
            "signal_horizon_end": target.isoformat(),
            "target_timestamp_utc": target.tz_convert("UTC").isoformat(),
            "reference_close": 100.0,
            "expected_return": 0.01,
            "predicted_price": 101.0,
            "price_forecast_status": "OK",
            "probability_up": 0.65,
            "signal": "BUY",
            "model_version": "champ-v2",
            "signal_reason": "CHAMPION_LIVE",
        }]

    monkeypatch.setattr(worker_module, "_predict_session_close_5m", fake_predict)

    # Opening 5m bar still forming (09:15:10 IST): warms up cleanly with zero errors.
    open_slot = worker.tick_once(datetime(2026, 10, 13, 9, 15, 10, tzinfo=IST))
    assert open_slot["status"] == "PASS"
    assert open_slot["summary"]["errors"] == []
    assert open_slot["summary"]["predictions_written"] == 0
    assert predict_calls == []

    # Off-5m tick (10:19 is 4 min past 10:15 anchor, beyond 3m grace): no prediction emitted.
    off_slot = worker.tick_once(datetime(2026, 10, 13, 10, 19, 10, tzinfo=IST))
    assert off_slot["status"] == "PASS"
    assert off_slot["summary"]["predictions_written"] == 0
    assert predict_calls == []

    # 15:25 5m tick (last decision anchor before 15:30 close): emits 1 session_close row.
    on_slot = worker.tick_once(datetime(2026, 10, 13, 15, 25, 10, tzinfo=IST))
    assert on_slot["status"] == "PASS"
    assert on_slot["summary"]["predictions_written"] == 1
    assert predict_calls == [pd.Timestamp("2026-10-13 15:25:00", tz=IST)]

    # Post-close finalize at 15:32 IST persists the 15:30:00 closing bar into local parquet.
    monkeypatch.setattr(worker, "_capture_close_if_needed", lambda slot: {"status": "STORED", "cycle_minute_ist": slot.isoformat()})
    closed = worker.tick_once(datetime(2026, 10, 13, 15, 32, 0, tzinfo=IST))
    assert closed["status"] == "MARKET_CLOSED"
    assert closed["close_bar_finalize"]["status"] == "OK"
    assert closed["close_bar_finalize"]["symbols_updated"] >= 1

    ledger_rows = [json.loads(line) for line in worker.daily_ledger.read_text().splitlines() if line.strip()]
    assert len(ledger_rows) == 1
    row = ledger_rows[0]
    assert row["prediction_horizon"] == "session_close"
    assert row["horizon_min"] == 5
    assert row["calibration_horizon_min"] == 390
    assert pd.Timestamp(row["target_timestamp_utc"]) == pd.Timestamp("2026-10-13 15:30:00", tz=IST).tz_convert("UTC")

    saved_bars = pd.read_parquet(tmp_path / "2026" / "10" / "13" / "bars" / "SBIN.parquet")
    saved_bars.columns = [c.lower() for c in saved_bars.columns]
    evaluated = evaluate_record(row, saved_bars)
    assert evaluated["validation_status"] == "VALIDATED"
    assert evaluated["actual_price"] == float(full_day_1m.iloc[-1]["Close"])


def test_native_5m_worker_defaults_slot_normalization_and_backfill(tmp_path, monkeypatch):
    from datetime import date
    import autonomous_intraday_worker as worker_module
    import backfill_missing_worker_actuals as backfill_mod
    from selfdriving import sd_v2_runtime
    import inspect

    worker = worker_module.AutonomousIntradayWorker(segment="service", root=tmp_path)
    assert worker.interval_seconds == 300
    assert inspect.signature(sd_v2_runtime.beta_intraday_predict).parameters["decision_interval_minutes"].default == 5

    # Open-stamped 5m session (09:15..15:25) shifts to close-stamped (09:20..15:30).
    idx_5m_open = pd.date_range("2026-10-13 09:15", periods=75, freq="5min", tz=IST)
    bars_5m_open = pd.DataFrame({
        "Open": 100.0,
        "High": 101.0,
        "Low": 99.0,
        "Close": 100.5 + np.arange(75) * 0.1,
        "Volume": 1000.0,
    }, index=idx_5m_open)

    normalized = worker_module.normalize_5m_close_bars(bars_5m_open)
    assert normalized.index[0] == pd.Timestamp("2026-10-13 09:20:00", tz=IST)
    assert normalized.index[-1] == pd.Timestamp("2026-10-13 15:30:00", tz=IST)

    # Idempotent if already close-stamped.
    assert list(worker_module.normalize_5m_close_bars(normalized).index) == list(normalized.index)

    completed_1525 = worker_module.current_session_completed_5m(
        bars_5m_open, pd.Timestamp("2026-10-13 15:25:10", tz=IST)
    )
    assert completed_1525.index[-1] == pd.Timestamp("2026-10-13 15:25:00", tz=IST)

    # Backfill fetches 5m bars including the 15:30 IST close bar.
    monkeypatch.setattr(backfill_mod.yf, "download", lambda *args, **kwargs: bars_5m_open.copy())
    backfilled = backfill_mod._fetch_yahoo_bars("SBIN", date(2026, 10, 13))
    assert backfilled.index[0] == pd.Timestamp("2026-10-13 09:20:00", tz=IST)
    assert backfilled.index[-1] == pd.Timestamp("2026-10-13 15:30:00", tz=IST)


def test_close_tick_1530_saves_snapshots_without_prediction_errors(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace
    import autonomous_intraday_worker as worker_module
    import autonomous_intraday_worker_service as service

    idx = pd.date_range("2026-10-13 09:15", "2026-10-13 15:30", freq="min", tz=IST)
    bars = pd.DataFrame({
        "Open": 100.0,
        "High": 101.0,
        "Low": 99.0,
        "Close": 100.0 + np.arange(len(idx)) * 0.01,
        "Volume": 1000.0,
    }, index=idx)

    worker = worker_module.AutonomousIntradayWorker(segment="service", root=tmp_path, flush_every=5)
    monkeypatch.setattr(worker, "_hydrate_daily_ledger", lambda: None)
    monkeypatch.setattr(worker, "_refresh_news_context_if_due", lambda: None)
    monkeypatch.setattr(worker, "_refresh_watchlist_if_due", lambda force=False: None)
    worker.symbols = ["SBIN"]
    monkeypatch.setattr(worker_module, "_fetch_market_bars", lambda sym: (bars.copy(), "MOCK"))
    monkeypatch.setattr(worker_module, "_fetch_stock_bars", lambda sym: (bars.copy(), "MOCK", {}))
    monkeypatch.setattr(worker_module, "ALL_NSE_CAPTURE_WORKERS", 1)
    monkeypatch.setattr(
        worker,
        "_flush",
        lambda final=False: {
            "status": "OK",
            "data_partitions_synced": 1,
            "ledger_synced": True,
            "status_synced": True,
            "errors": [],
        },
    )

    uploads = []

    class FakeDriveStore:
        def upload_or_update(self, local_path, remote_path, mime_type=None):
            uploads.append(remote_path)
            return {"status": "OK", "path": remote_path}

    monkeypatch.setitem(
        sys.modules, "persistent_store", SimpleNamespace(GoogleDriveStore=FakeDriveStore)
    )
    capture_slots = []
    import all_universe_snapshot_assembly as assembly
    monkeypatch.setattr(assembly, "read_canonical_manifest", lambda *_: None)
    import all_universe_minute_capture as capture_mod

    monkeypatch.setattr(
        capture_mod,
        "capture_all_universe_minute_snapshot",
        lambda **kwargs: (
            capture_slots.append(pd.Timestamp(kwargs["now"]))
            or {
                "status": "STORED",
                "snapshot_persisted": True,
                "cycle_minute_ist": pd.Timestamp(kwargs["now"]).isoformat(),
                "snapshot_drive_path": "production_data/all_universe_minute_snapshots/2026/10/13/snapshot_20261013_1530.parquet",
            }
        ),
    )

    result = worker.tick_once(datetime(2026, 10, 13, 15, 30, 10, tzinfo=IST))

    assert result["status"] == "PASS"
    assert result["summary"]["errors"] == []
    assert result["summary"]["prediction_errors"] == 0
    assert result["summary"]["predictions_written"] == 0
    assert result["worker_status"] == "STOPPED"
    assert capture_slots == [pd.Timestamp("2026-10-13 15:30:00", tz=IST)]
    assert any(path.endswith("snapshot_20261013_1530.jsonl") for path in uploads)

    pred_result = service._run_all_nse_prediction_in_worker(result["all_universe_capture"])
    assert pred_result["status"] == "NOT_SCHEDULED"

    # A 1-minute-late retry at 15:31:10 still resolves to the 15:30 close snapshot
    # before the 15:32 post-close boundary.
    uploads.clear()
    capture_slots.clear()
    late_worker = worker_module.AutonomousIntradayWorker(segment="service", root=tmp_path, flush_every=5)
    monkeypatch.setattr(late_worker, "_hydrate_daily_ledger", lambda: None)
    monkeypatch.setattr(late_worker, "_refresh_news_context_if_due", lambda: None)
    monkeypatch.setattr(late_worker, "_refresh_watchlist_if_due", lambda force=False: None)
    late_worker.symbols = ["SBIN"]
    monkeypatch.setattr(
        late_worker,
        "_flush",
        lambda final=False: {
            "status": "OK",
            "data_partitions_synced": 1,
            "ledger_synced": True,
            "status_synced": True,
            "errors": [],
        },
    )
    late_result = late_worker.tick_once(datetime(2026, 10, 13, 15, 31, 10, tzinfo=IST))
    assert late_result["status"] == "PASS"
    assert capture_slots == [pd.Timestamp("2026-10-13 15:30:00", tz=IST)]
    assert any(path.endswith("snapshot_20261013_1530.jsonl") for path in uploads)


def test_close_capture_precedes_cycle_and_finalize_retries(tmp_path, monkeypatch):
    import autonomous_intraday_worker as worker_module
    import all_universe_snapshot_assembly as assembly
    import persistent_store

    worker = worker_module.AutonomousIntradayWorker(segment="service", root=tmp_path)
    calls = []
    outcome = {}
    monkeypatch.setattr(persistent_store, "GoogleDriveStore", lambda: object())
    monkeypatch.setattr(assembly, "read_canonical_manifest", lambda *_: outcome or None)
    monkeypatch.setattr(assembly, "_find_remote", lambda *_: {"id": "snapshot"})
    monkeypatch.setattr(worker, "_hydrate_daily_ledger", lambda: calls.append("hydrate"))
    monkeypatch.setattr(worker, "_cycle", lambda: calls.append("cycle") or {"errors": []})
    monkeypatch.setattr(worker, "_flush", lambda **_: {"status": "OK"})
    monkeypatch.setattr(worker, "_finalize_session_close_bars", lambda *_: {"status": "OK"})

    def capture(slot, prediction_snapshots=None):
        calls.append("capture")
        if calls.count("capture") == 1:
            return {"status": "ERROR", "cycle_minute_ist": slot.isoformat()}
        outcome.update(status="STORED", snapshot_persisted=True, quoted_symbol_count=500,
                       cycle_minute_ist=slot.isoformat())
        return outcome.copy()

    monkeypatch.setattr(worker, "_capture_universe", capture)
    t = datetime(2026, 10, 13, 15, 30, tzinfo=IST)
    first = worker.tick_once(t)
    assert calls[:3] == ["capture", "hydrate", "cycle"]
    assert first["all_universe_capture"]["status"] == "ERROR"
    late = worker.tick_once(t.replace(minute=32))
    assert late["status"] == "MARKET_CLOSED"
    assert late["all_universe_capture"]["status"] == "STORED"
    worker.tick_once(t.replace(minute=33))
    worker.tick_once(t.replace(minute=35))
    assert calls.count("capture") == 2


def test_close_skips_forward_model_prefetch(monkeypatch):
    import autonomous_intraday_worker_service as service
    class NoPrediction:
        def start(self):
            raise AssertionError("No model startup needed at close")
    monkeypatch.setattr(service, "ALL_NSE_MINUTE_PREDICTOR", NoPrediction())
    assert service._prepare_all_nse_history_before_capture(
        pd.Timestamp("2026-10-13 15:30", tz=IST))["status"] == "NOT_SCHEDULED"


def test_watchlist_champion_prediction_forwards_fno_context(monkeypatch):
    import autonomous_intraday_worker as worker
    import champion_model_api as champion

    captured = {}
    monkeypatch.setattr(champion, "_CFG", {"store": object()})
    monkeypatch.setattr(
        champion,
        "model_status",
        lambda: {
            "manifest_sha256_match": True,
            "features": ["f1", "ctx_g_spx_r1"],
            "serving_mode": "LIVE",
            "model_version": "champ-v2",
        },
    )
    monkeypatch.setattr(champion, "prepare_market_features", lambda _mkt: None)

    def fake_latest_features(*args, **kwargs):
        captured["fno"] = kwargs.get("fno")
        return {"f1": 1.0, "ctx_g_spx_r1": 0.02}

    monkeypatch.setattr(champion, "_latest_features", fake_latest_features)
    monkeypatch.setattr(
        champion,
        "predict_raw_batch",
        lambda _X: (np.array([0.62]), np.array([0.005])),
    )
    monkeypatch.setattr(champion, "calibrate_probability", lambda p: float(p))
    monkeypatch.setattr(champion, "signal_thresholds", lambda: (0.55, 0.45))
    monkeypatch.setattr(champion, "signal_min_edge", lambda: 0.001)

    idx = pd.date_range("2026-12-21 09:20", periods=4, freq="5min", tz=IST)
    bars = pd.DataFrame(
        {"Open": 100.0, "High": 101.0, "Low": 99.0, "Close": 100.5, "Volume": 1000.0},
        index=idx,
    )
    ctx = {"ctx_g_spx_r1": 0.02, "fno_pcr": 1.15}
    rows = worker._predict_session_close_5m("BSE", bars, bars, idx[-1], fno_context=ctx)

    assert captured["fno"] == ctx
    assert len(rows) == 1
    assert rows[0]["feature_coverage"] == 1.0
    assert rows[0]["signal"] == "BUY"
    assert rows[0]["signal_reason"] == "CHAMPION_LIVE"
