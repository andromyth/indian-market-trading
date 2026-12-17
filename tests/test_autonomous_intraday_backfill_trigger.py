from __future__ import annotations

import io
import json
import threading

import pytest

import autonomous_intraday_worker_service as service
import indstocks_client


@pytest.fixture(autouse=True)
def reset_backfill_state(monkeypatch):
    monkeypatch.setattr(service, "BACKFILL_START_LOCK", threading.Lock())
    monkeypatch.setattr(service, "BACKFILL_THREAD", None)
    monkeypatch.setattr(service, "BACKFILL_OPTIONS", {})
    monkeypatch.setattr(service, "BACKFILL_MARKET_PAUSED", False)
    monkeypatch.setattr(service, "is_nse_trading_day", lambda _date: False)
    with service.STATE_LOCK:
        service.STATE["five_minute_backfill"] = {"status": "IDLE"}
    yield


def _post_backfill(body: bytes):
    handler = service.WorkerHandler.__new__(service.WorkerHandler)
    handler.path = "/backfill"
    handler.headers = {"Content-Length": str(len(body))}
    handler.rfile = io.BytesIO(body)
    handler.wfile = io.BytesIO()
    response = {}
    handler.send_response = lambda code: response.update(http_status=code)
    handler.send_header = lambda *_args: None
    handler.end_headers = lambda: None

    handler.do_POST()

    response["body"] = json.loads(handler.wfile.getvalue().decode("utf-8"))
    return response


def _confirmed_body() -> bytes:
    return json.dumps({"confirm": service.BACKFILL_CONFIRMATION}).encode("utf-8")


def test_backfill_requires_exact_explicit_confirmation(monkeypatch):
    monkeypatch.setattr(
        service,
        "_preflight",
        lambda: pytest.fail("preflight must not run without explicit confirmation"),
    )

    for body in (
        b"",
        b"{",
        b'{"confirm":"YES"}',
        b'{"confirm":"start_native_5m_backfill"}',
    ):
        response = _post_backfill(body)
        assert response["http_status"] == 400
        assert response["body"]["status"] == "BACKFILL_CONFIRMATION_REQUIRED"
        assert response["body"]["required_confirmation"] == service.BACKFILL_CONFIRMATION

    response = _post_backfill(b"x" * (service.MAX_BACKFILL_REQUEST_BYTES + 1))
    assert response["http_status"] == 413
    assert response["body"]["status"] == "BACKFILL_PAYLOAD_TOO_LARGE"
    assert response["body"]["max_bytes"] == service.MAX_BACKFILL_REQUEST_BYTES


def test_backfill_requires_strict_drive_write_preflight(monkeypatch):
    monkeypatch.setattr(
        service,
        "_preflight",
        lambda: {
            "ready": True,
            "configured": True,
            "reachable": True,
            "write_ready": None,
            "reason": None,
        },
    )
    monkeypatch.setattr(
        indstocks_client,
        "configured",
        lambda: pytest.fail("INDstocks check must not run after failed Drive gate"),
    )

    response = _post_backfill(_confirmed_body())

    assert response["http_status"] == 503
    assert response["body"]["status"] == "DRIVE_PREFLIGHT_FAILED"
    assert response["body"]["checks"]["write_ready"] is None
    assert service.BACKFILL_THREAD is None


def test_backfill_rejects_when_an_existing_run_is_active(monkeypatch):
    class RunningThread:
        @staticmethod
        def is_alive():
            return True

    service.BACKFILL_THREAD = RunningThread()
    with service.STATE_LOCK:
        service.STATE["five_minute_backfill"] = {"status": "RUNNING"}
    monkeypatch.setattr(
        service,
        "_preflight",
        lambda: pytest.fail("active run must be rejected before preflight"),
    )

    response = _post_backfill(_confirmed_body())

    assert response["http_status"] == 409
    assert response["body"]["status"] == "BACKFILL_ALREADY_RUNNING"


def test_backfill_requires_configured_indstocks_credentials(monkeypatch):
    monkeypatch.setattr(
        service,
        "_preflight",
        lambda: {
            "ready": True,
            "configured": True,
            "reachable": True,
            "write_ready": True,
        },
    )
    monkeypatch.setattr(indstocks_client, "configured", lambda: False)

    response = _post_backfill(_confirmed_body())

    assert response["http_status"] == 503
    assert response["body"]["status"] == "INDSTOCKS_CREDENTIALS_NOT_CONFIGURED"
    assert service.BACKFILL_THREAD is None


def test_backfill_starts_one_in_process_thread_after_all_gates_pass(monkeypatch):
    monkeypatch.setattr(
        service,
        "_preflight",
        lambda: {
            "ready": True,
            "configured": True,
            "reachable": True,
            "write_ready": True,
        },
    )
    monkeypatch.setattr(indstocks_client, "configured", lambda: True)

    created = []

    class StubThread:
        def __init__(self, *, target, name, daemon):
            self.target = target
            self.name = name
            self.daemon = daemon
            self.started = False
            created.append(self)

        def start(self):
            self.started = True

        def is_alive(self):
            return self.started

    monkeypatch.setattr(service.threading, "Thread", StubThread)

    response = _post_backfill(_confirmed_body())

    assert response["http_status"] == 202
    assert response["body"]["status"] == "BACKFILL_STARTED"
    assert response["body"]["status_endpoint"] == "/backfillz"
    assert len(created) == 1
    assert created[0].target is service._run_five_minute_backfill
    assert created[0].name == "indstocks-native-5m-backfill"
    assert created[0].daemon is True
    assert created[0].started is True
    assert service.BACKFILL_THREAD is created[0]



def test_backfill_job_retries_after_transient_failure_and_resumes(monkeypatch):
    import indstocks_backfill_all_nse_5m_history as backfill

    attempts = []
    sleeps = []

    monkeypatch.setattr(indstocks_client, "configured", lambda: True)
    monkeypatch.setattr(service.time, "sleep", lambda seconds: sleeps.append(seconds))

    def flaky_main(_argv):
        attempts.append(1)
        if len(attempts) == 1:
            raise RuntimeError("SSLError: UNEXPECTED_EOF_WHILE_READING")
        return 0

    monkeypatch.setattr(backfill, "main", flaky_main)

    service._run_five_minute_backfill()

    assert len(attempts) == 2
    assert sleeps == [10]
    with service.STATE_LOCK:
        status = dict(service.STATE["five_minute_backfill"])
    assert status["status"] == "COMPLETED"
    assert status["exit_code"] == 0
    assert status["error"] is None or "Transient attempt" in status["error"]


def test_backfill_pauses_until_post_close_on_trading_days(monkeypatch):
    monkeypatch.setattr(service, "is_nse_trading_day", lambda _date: True)

    from datetime import datetime
    from zoneinfo import ZoneInfo

    ist = ZoneInfo("Asia/Kolkata")
    assert not service._is_nse_live_priority_window(datetime(2026, 11, 6, 0, 0, tzinfo=ist))
    assert not service._is_nse_live_priority_window(datetime(2026, 11, 6, 9, 14, tzinfo=ist))
    assert service._is_nse_live_priority_window(datetime(2026, 11, 6, 9, 15, tzinfo=ist))
    assert service._is_nse_live_priority_window(datetime(2026, 11, 6, 15, 29, tzinfo=ist))
    assert service._is_nse_live_priority_window(datetime(2026, 11, 6, 15, 30, tzinfo=ist))
    assert service._is_nse_live_priority_window(datetime(2026, 11, 6, 15, 31, tzinfo=ist))
    assert not service._is_nse_live_priority_window(datetime(2026, 11, 6, 15, 32, tzinfo=ist))
    assert not service._is_nse_live_priority_window(datetime(2026, 11, 6, 16, 0, tzinfo=ist))
    assert not service._is_nse_live_priority_window(datetime(2026, 11, 6, 23, 59, tzinfo=ist))


def test_backfill_start_allowed_outside_live_priority_window_on_trading_days(monkeypatch):
    monkeypatch.setattr(service, "is_nse_trading_day", lambda _date: True)

    from datetime import datetime
    from zoneinfo import ZoneInfo

    ist = ZoneInfo("Asia/Kolkata")
    # Delayed overnight runs land before the open and must be accepted.
    assert service._backfill_start_allowed(datetime(2026, 11, 6, 0, 0, tzinfo=ist))
    assert service._backfill_start_allowed(datetime(2026, 11, 6, 4, 46, tzinfo=ist))
    assert service._backfill_start_allowed(datetime(2026, 11, 6, 9, 14, tzinfo=ist))
    assert not service._backfill_start_allowed(datetime(2026, 11, 6, 9, 15, tzinfo=ist))
    assert not service._backfill_start_allowed(datetime(2026, 11, 6, 15, 29, tzinfo=ist))
    assert not service._backfill_start_allowed(datetime(2026, 11, 6, 15, 30, tzinfo=ist))
    assert not service._backfill_start_allowed(datetime(2026, 11, 6, 15, 31, tzinfo=ist))
    assert service._backfill_start_allowed(datetime(2026, 11, 6, 15, 32, tzinfo=ist))
    assert service._backfill_start_allowed(datetime(2026, 11, 6, 16, 0, tzinfo=ist))
    assert service._backfill_start_allowed(datetime(2026, 11, 6, 23, 59, tzinfo=ist))


def test_backfill_start_allowed_all_day_on_non_trading_days(monkeypatch):
    monkeypatch.setattr(service, "is_nse_trading_day", lambda _date: False)

    from datetime import datetime
    from zoneinfo import ZoneInfo

    ist = ZoneInfo("Asia/Kolkata")
    assert service._backfill_start_allowed(datetime(2026, 11, 7, 0, 0, tzinfo=ist))
    assert service._backfill_start_allowed(datetime(2026, 11, 7, 10, 0, tzinfo=ist))
    assert service._backfill_start_allowed(datetime(2026, 11, 7, 23, 59, tzinfo=ist))


def test_backfill_waits_without_provider_requests_during_market_hours(monkeypatch):
    windows = iter([True, False])
    monkeypatch.setattr(service, "_is_nse_live_priority_window", lambda _now: next(windows))
    sleeps = []
    events = []
    monkeypatch.setattr(service.time, "sleep", lambda seconds: sleeps.append(seconds))
    monkeypatch.setattr(service, "_log", lambda event, **fields: events.append(event))

    service._wait_for_backfill_request_slot()

    with service.STATE_LOCK:
        state = dict(service.STATE["five_minute_backfill"])
    assert sleeps == [30]
    assert state["status"] == "RUNNING"
    assert state["phase"] == "DOWNLOADING"
    assert state["last_heartbeat_at_utc"]
    assert events == [
        "indstocks_5m_backfill_paused_for_live_market",
        "indstocks_5m_backfill_resumed_after_market",
    ]


def test_manual_backfill_start_is_rejected_before_1600_on_trading_day(monkeypatch):
    monkeypatch.setattr(service, "_backfill_start_allowed", lambda _now: False)
    monkeypatch.setattr(
        service,
        "_preflight",
        lambda: pytest.fail("preflight must not run during the blocked window"),
    )

    response = _post_backfill(_confirmed_body())

    assert response["http_status"] == 423
    assert response["body"]["status"] == "BACKFILL_OUTSIDE_ALLOWED_WINDOW"
    assert service.BACKFILL_THREAD is None


def test_dead_worker_with_stale_running_status_can_be_resumed(monkeypatch):
    monkeypatch.setattr(
        service,
        "_preflight",
        lambda: {
            "ready": True,
            "configured": True,
            "reachable": True,
            "write_ready": True,
        },
    )
    monkeypatch.setattr(indstocks_client, "configured", lambda: True)

    class DeadThread:
        @staticmethod
        def is_alive():
            return False

    class StubThread:
        def __init__(self, *, target, name, daemon):
            self.target = target
            self.name = name
            self.daemon = daemon
            self.started = False

        def start(self):
            self.started = True

        def is_alive(self):
            return self.started

    with service.STATE_LOCK:
        service.STATE["five_minute_backfill"] = {
            "status": "RUNNING",
            "last_heartbeat_at_utc": "2026-11-08T10:00:00+00:00",
        }
    service.BACKFILL_THREAD = DeadThread()
    monkeypatch.setattr(service.threading, "Thread", StubThread)

    response = _post_backfill(_confirmed_body())

    assert response["http_status"] == 202
    assert response["body"]["status"] == "BACKFILL_STARTED"
    assert service.BACKFILL_THREAD.started is True
    with service.STATE_LOCK:
        assert service.STATE["five_minute_backfill"]["status"] == "RECOVERING_STALE_WORKER"


def test_backfill_persists_requested_target_end_date_in_status(monkeypatch):
    monkeypatch.setattr(
        service,
        "_preflight",
        lambda: {
            "ready": True,
            "configured": True,
            "reachable": True,
            "write_ready": True,
        },
    )
    monkeypatch.setattr(indstocks_client, "configured", lambda: True)

    class StubThread:
        def __init__(self, *, target, name, daemon):
            self.target = target
            self.name = name
            self.daemon = daemon
            self.started = False

        def start(self):
            self.started = True

        def is_alive(self):
            return self.started

    monkeypatch.setattr(service.threading, "Thread", StubThread)
    body = json.dumps({
        "confirm": service.BACKFILL_CONFIRMATION,
        "end_date": "2026-11-25",
        "replace_existing_history": "no",
    }).encode("utf-8")

    response = _post_backfill(body)

    assert response["http_status"] == 202
    with service.STATE_LOCK:
        assert service.STATE["five_minute_backfill"]["target_end_date"] == "2026-11-25"
    assert service.BACKFILL_OPTIONS["end_date"] == "2026-11-25"


def test_maybe_start_post_close_backfill_starts_after_session_close_when_gaps_exist(monkeypatch):
    from datetime import datetime
    from zoneinfo import ZoneInfo

    ist = ZoneInfo("Asia/Kolkata")
    monkeypatch.setattr(service, "is_nse_trading_day", lambda _date: True)
    monkeypatch.setattr(indstocks_client, "configured", lambda: True)
    monkeypatch.setattr(
        service,
        "_has_post_close_backfill_gaps",
        lambda _day: {
            "needs_backfill": True,
            "missing_live_history_slots": [],
            "missing_snapshot_slots": ["20261127_1415"],
            "reason": "missing_snapshot_slots",
        },
    )

    created = []

    class StubThread:
        def __init__(self, *, target, name, daemon):
            self.target = target
            self.name = name
            self.daemon = daemon
            self.started = False
            created.append(self)

        def start(self):
            self.started = True

        def is_alive(self):
            return self.started

    monkeypatch.setattr(service.threading, "Thread", StubThread)

    # During live session: not due.
    before_close = service._maybe_start_post_close_backfill(datetime(2026, 11, 27, 15, 25, tzinfo=ist))
    assert before_close["status"] == "NOT_DUE"
    assert created == []

    # At 15:32 IST right after market close: starts backfill automatically.
    after_close = service._maybe_start_post_close_backfill(datetime(2026, 11, 27, 15, 32, tzinfo=ist))
    assert after_close["status"] == "BACKFILL_STARTED"
    assert after_close["target_end_date"] == "2026-11-27"
    assert after_close["reason"] == "missing_snapshot_slots"
    assert after_close["missing_snapshot_count"] == 1
    assert len(created) == 1
    assert created[0].started is True
    assert service.BACKFILL_OPTIONS == {"end_date": "2026-11-27", "replace_existing_history": False}

    # A repeat tick on the same session does not start a duplicate backfill.
    repeat = service._maybe_start_post_close_backfill(datetime(2026, 11, 27, 15, 35, tzinfo=ist))
    assert repeat["status"] == "BACKFILL_ALREADY_RUNNING"
    assert len(created) == 1


def test_maybe_start_post_close_backfill_skips_when_no_gaps(monkeypatch):
    from datetime import datetime
    from zoneinfo import ZoneInfo

    ist = ZoneInfo("Asia/Kolkata")
    monkeypatch.setattr(service, "is_nse_trading_day", lambda _date: True)
    monkeypatch.setattr(indstocks_client, "configured", lambda: True)
    monkeypatch.setattr(
        service,
        "_has_post_close_backfill_gaps",
        lambda _day: {
            "needs_backfill": False,
            "missing_live_history_slots": [],
            "missing_snapshot_slots": [],
            "reason": "none",
        },
    )

    result = service._maybe_start_post_close_backfill(datetime(2026, 11, 27, 15, 32, tzinfo=ist))
    assert result["status"] == "NO_GAPS_DETECTED"
    assert service.BACKFILL_THREAD is None


def test_run_five_minute_backfill_repairs_missing_snapshots_for_target_date(monkeypatch):
    import indstocks_backfill_all_nse_5m_history as backfill
    import repair_missing_minute_snapshots

    monkeypatch.setattr(indstocks_client, "configured", lambda: True)
    monkeypatch.setattr(service, "is_nse_trading_day", lambda _date: True)
    monkeypatch.setattr(backfill, "main", lambda _argv: 0)

    repair_calls = []
    monkeypatch.setattr(
        repair_missing_minute_snapshots,
        "run_repair",
        lambda session_day: repair_calls.append(session_day) or {
            "repair_status": "COMPLETED",
            "repaired_count": 3,
            "archive_repaired_count": 3,
            "skipped_count": 0,
        },
    )
    service.BACKFILL_OPTIONS = {"end_date": "2026-11-27", "replace_existing_history": False}

    service._run_five_minute_backfill()

    assert len(repair_calls) == 1
    assert repair_calls[0].isoformat() == "2026-11-27"
    with service.STATE_LOCK:
        state = dict(service.STATE["five_minute_backfill"])
    assert state["status"] == "COMPLETED"
    assert state["snapshot_repair"]["repair_status"] == "COMPLETED"
    assert state["snapshot_repair"]["repaired_count"] == 3


def test_large_confirmed_exact_symbol_request_reaches_existing_preflight(monkeypatch):
    symbols = [f"SYMBOL{index:03d}" for index in range(500)]
    payload = json.dumps({
        "confirm": service.BACKFILL_CONFIRMATION,
        "end_date": "2026-12-16",
        "replace_existing_history": "no",
        "symbols": ",".join(symbols),
    }).encode()
    assert 1024 < len(payload) <= service.MAX_BACKFILL_REQUEST_BYTES
    monkeypatch.setattr(service, "_preflight", lambda: {
        "ready": False, "configured": True, "reachable": False,
        "write_ready": False, "reason": "test stop",
    })
    response = _post_backfill(payload)
    assert response["http_status"] == 503
    assert response["body"]["status"] == "DRIVE_PREFLIGHT_FAILED"
    assert service.BACKFILL_THREAD is None
