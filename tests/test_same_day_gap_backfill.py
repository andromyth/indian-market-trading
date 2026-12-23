from __future__ import annotations

import sys
from datetime import date, datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import same_day_gap_backfill as gap
from consolidate_live_5m_into_archive import expected_session_slots


def test_missing_live_history_slots_reports_only_absent_captures():
    session_date = date(2026, 11, 23)
    slots = expected_session_slots()
    files = [
        {"name": f"capture_20261123_{slot:%H%M}.parquet"}
        for slot in slots
        if slot.strftime("%H%M") != "1210"
    ]

    assert gap.missing_live_history_slots(files, session_date) == ["1210"]


def test_warming_prediction_slots_ignores_latest_pointer_and_non_warming():
    manifests = [
        (
            "manifest_20261123_1210.json",
            {"prediction_count": 0, "prediction_status_counts": {"WARMING_HISTORY": 500}},
        ),
        (
            "manifest_20261123_1215.json",
            {"prediction_count": 12, "prediction_status_counts": {"PREDICTED": 12}},
        ),
        ("latest_manifest.json", {"prediction_count": 0}),
    ]

    assert gap.warming_prediction_slots(manifests) == ["20261123_1210"]


def test_discover_gap_state_uses_roster_only_when_a_gap_exists():
    session_date = date(2026, 11, 23)
    roster = ["AAA", "BBB", "CCC"]

    no_gap = gap.discover_gap_state(
        session_date=session_date,
        live_history_files=[
            {"name": f"capture_20261123_{slot:%H%M}.parquet"}
            for slot in expected_session_slots()
        ],
        prediction_manifests=[],
        roster=roster,
    )
    assert no_gap["needs_backfill"] is False
    assert no_gap["gap_symbol_count"] == 0
    assert no_gap["reason"] == "none"

    with_gap = gap.discover_gap_state(
        session_date=session_date,
        live_history_files=[],
        prediction_manifests=[],
        roster=roster,
    )
    assert with_gap["needs_backfill"] is True
    assert with_gap["gap_symbol_count"] == len(roster)
    assert with_gap["reason"] == "missing_live_history_slots"


def test_backfill_payload_is_provider_safe():
    payload = gap.backfill_payload(date(2026, 11, 23), ["AAA", "BBB"])

    assert payload == {
        "confirm": "START_NATIVE_5M_BACKFILL",
        "end_date": "2026-11-23",
        "replace_existing_history": "no",
        "symbols": "AAA,BBB",
    }


def test_large_symbol_list_falls_back_to_runner_gap_detection():
    symbols = [f"SYMBOL{index:03d}" for index in range(500)]

    assert gap.backfill_symbol_argument(symbols) == ""
    assert gap.backfill_payload(date(2026, 11, 23), symbols)["symbols"] == ""


def test_classify_backfill_status():
    assert gap.classify_backfill_status("COMPLETED") == "DONE"
    assert gap.classify_backfill_status("COMPLETED_WITH_GAPS") == "DONE"
    assert gap.classify_backfill_status("RUNNING") == "ACTIVE"
    assert gap.classify_backfill_status("PAUSED_FOR_LIVE_MARKET") == "ACTIVE"
    assert gap.classify_backfill_status("FAILED") == "FAILED"
    assert gap.classify_backfill_status("IDLE") == "IDLE"


def test_wait_ignores_previous_session_completion(monkeypatch):
    monkeypatch.setattr(
        gap,
        "backfill_state",
        lambda *args, **kwargs: {
            "status": "COMPLETED",
            "http_status": 200,
            "state": {"started_at_utc": "2026-11-22T10:35:00+00:00"},
        },
    )

    result = gap.wait_for_backfill(
        "https://example.test",
        "token",
        session_date=date(2026, 11, 23),
        max_wait_minutes=1,
    )

    assert result["status"] == "IDLE"


def test_wait_returns_current_session_failure(monkeypatch):
    monkeypatch.setattr(
        gap,
        "backfill_state",
        lambda *args, **kwargs: {
            "status": "FAILED",
            "http_status": 200,
            "state": {"started_at_utc": "2026-11-23T10:35:00+00:00"},
        },
    )

    result = gap.wait_for_backfill(
        "https://example.test",
        "token",
        session_date=date(2026, 11, 23),
        max_wait_minutes=1,
    )

    assert result["status"] == "FAILED"


def test_start_backfill_accepts_already_running(monkeypatch):
    monkeypatch.setattr(
        gap,
        "_request_json",
        lambda *args, **kwargs: (409, {"status": "BACKFILL_ALREADY_RUNNING"}),
    )

    result = gap.start_backfill(
        "https://example.test", "token", date(2026, 11, 23), ["AAA"]
    )

    assert result["status"] == "BACKFILL_ALREADY_RUNNING"


def test_start_backfill_defers_outside_allowed_window(monkeypatch):
    monkeypatch.setattr(
        gap,
        "_request_json",
        lambda *args, **kwargs: (
            423,
            {
                "status": "BACKFILL_OUTSIDE_ALLOWED_WINDOW",
                "next_allowed_time_ist": "16:00 IST today",
            },
        ),
    )

    result = gap.start_backfill(
        "https://example.test", "token", date(2026, 11, 23), ["AAA"]
    )

    assert result["http_status"] == 423
    assert result["status"] == "BACKFILL_OUTSIDE_ALLOWED_WINDOW"
    assert result["next_allowed_time_ist"] == "16:00 IST today"


def test_main_exits_zero_when_backfill_is_deferred(monkeypatch, capsys):
    import market_session_guard
    import persistent_store
    import prediction_universe

    monkeypatch.setattr(gap, "resolve_session_date", lambda raw=None: date(2026, 11, 23))
    monkeypatch.setattr(market_session_guard, "is_nse_trading_day", lambda _date: True)
    monkeypatch.setattr(persistent_store, "GoogleDriveStore", lambda: object())
    monkeypatch.setattr(prediction_universe, "authoritative_roster", lambda: ["AAA", "BBB"])
    monkeypatch.setattr(gap, "_load_live_history_files", lambda store, session: [])
    monkeypatch.setattr(gap, "_load_prediction_manifests", lambda store, session: [])
    monkeypatch.setattr(gap, "_load_snapshot_files", lambda store, session: [])
    monkeypatch.setattr(
        gap,
        "discover_gap_state",
        lambda **kwargs: {
            "needs_backfill": True,
            "gap_symbol_count": 2,
            "reason": "missing_live_history_slots",
        },
    )
    monkeypatch.setattr(gap, "service_url", lambda: "https://example.test")
    monkeypatch.setattr(gap, "identity_token", lambda url: "token")
    monkeypatch.setattr(gap, "backfill_state", lambda url, token: {"status": "IDLE"})
    monkeypatch.setattr(
        gap,
        "start_backfill",
        lambda *args, **kwargs: {
            "http_status": 423,
            "status": "BACKFILL_OUTSIDE_ALLOWED_WINDOW",
            "next_allowed_time_ist": "16:00 IST today",
        },
    )

    monkeypatch.setattr(sys, "argv", ["same_day_gap_backfill.py", "--date", "2026-11-23"])
    code = gap.main()

    assert code == 0
    assert "SKIPPED_OUTSIDE_WINDOW" in capsys.readouterr().out


def _backfill_state(status: str, started: str, updated: str) -> dict:
    return {
        "status": status,
        "state": {"started_at_utc": started, "updated_at_utc": updated},
    }


def test_should_skip_existing_backfill_only_for_clean_current_session():
    now = datetime(2026, 11, 25, 13, 0, tzinfo=timezone.utc)
    current = _backfill_state(
        "COMPLETED",
        "2026-11-25T10:35:00+00:00",
        "2026-11-25T10:40:00+00:00",
    )

    assert gap.should_skip_existing_backfill(current, date(2026, 11, 25), now=now)
    assert not gap.should_skip_existing_backfill(
        current, date(2026, 11, 25), now=now, force=True
    )
    assert not gap.should_skip_existing_backfill(current, date(2026, 11, 24), now=now)


def test_should_retry_gapped_session_only_after_cooldown():
    now = datetime(2026, 11, 25, 13, 0, tzinfo=timezone.utc)
    recent = _backfill_state(
        "COMPLETED_WITH_GAPS",
        "2026-11-25T10:35:00+00:00",
        "2026-11-25T12:45:00+00:00",
    )
    stale = _backfill_state(
        "COMPLETED_WITH_GAPS",
        "2026-11-25T10:35:00+00:00",
        "2026-11-25T11:30:00+00:00",
    )

    assert gap.should_skip_existing_backfill(
        recent, date(2026, 11, 25), now=now, retry_minutes=30
    )
    assert not gap.should_skip_existing_backfill(
        stale, date(2026, 11, 25), now=now, retry_minutes=30
    )


def test_backfill_session_ownership_uses_target_end_date_before_start_time():
    current = {
        "status": "COMPLETED",
        "state": {
            "target_end_date": "2026-11-25",
            "started_at_utc": "2026-11-26T10:35:00+00:00",
        },
    }
    assert gap._belongs_to_session(current, date(2026, 11, 25))
    assert not gap._belongs_to_session(current, date(2026, 11, 26))


def test_backfill_session_ownership_falls_back_to_started_at_when_target_missing():
    current = {"state": {"started_at_utc": "2026-11-25T10:35:00+00:00"}}
    assert gap._belongs_to_session(current, date(2026, 11, 25))
    assert not gap._belongs_to_session(current, date(2026, 11, 26))


def test_missing_snapshot_slots_detects_absent_snapshots():
    from audit_all_universe_minute_snapshots import expected_minutes

    session_date = date(2026, 11, 23)
    expected = expected_minutes(session_date)
    all_files = [{"name": f"snapshot_{key}.parquet"} for key in expected]

    assert gap.missing_snapshot_slots(all_files, session_date) == []

    # One missing slot
    with_gap = [f for f in all_files if "1210" not in f["name"]]
    missing = gap.missing_snapshot_slots(with_gap, session_date)
    assert missing == ["20261123_1210"]


def test_discover_gap_state_detects_missing_snapshots():
    from audit_all_universe_minute_snapshots import expected_minutes

    session_date = date(2026, 11, 23)
    roster = ["AAA", "BBB", "CCC"]
    expected = expected_minutes(session_date)
    all_snapshots = [{"name": f"snapshot_{key}.parquet"} for key in expected]
    missing_one_snapshot = [f for f in all_snapshots if "1210" not in f["name"]]

    state = gap.discover_gap_state(
        session_date=session_date,
        live_history_files=[
            {"name": f"capture_20261123_{slot:%H%M}.parquet"}
            for slot in expected_session_slots()
        ],
        prediction_manifests=[],
        snapshot_files=missing_one_snapshot,
        roster=roster,
    )
    assert state["needs_backfill"] is True
    assert state["gap_symbol_count"] == len(roster)
    assert state["reason"] == "missing_snapshot_slots"
    assert state["missing_snapshot_slots"] == ["20261123_1210"]


def test_post_backfill_snapshot_repair_invoked_on_missing_snapshots(monkeypatch, capsys):
    import market_session_guard
    import persistent_store
    import prediction_universe

    monkeypatch.setattr(gap, "resolve_session_date", lambda raw=None: date(2026, 11, 23))
    monkeypatch.setattr(market_session_guard, "is_nse_trading_day", lambda _date: True)
    monkeypatch.setattr(persistent_store, "GoogleDriveStore", lambda: object())
    monkeypatch.setattr(prediction_universe, "authoritative_roster", lambda: ["AAA", "BBB"])
    monkeypatch.setattr(gap, "_load_live_history_files", lambda store, session: [])
    monkeypatch.setattr(gap, "_load_prediction_manifests", lambda store, session: [])
    monkeypatch.setattr(gap, "_load_snapshot_files", lambda store, session: [])
    monkeypatch.setattr(
        gap,
        "discover_gap_state",
        lambda **kwargs: {
            "needs_backfill": True,
            "gap_symbol_count": 2,
            "reason": "missing_snapshot_slots",
            "missing_snapshot_slots": ["20261123_1210"],
        },
    )
    monkeypatch.setattr(gap, "service_url", lambda: "https://example.test")
    monkeypatch.setattr(gap, "identity_token", lambda url: "token")
    monkeypatch.setattr(
        gap,
        "backfill_state",
        lambda url, token: {
            "status": "COMPLETED",
            "state": {"started_at_utc": "2026-11-23T10:35:00+00:00"},
        },
    )

    repaired_calls = []
    import repair_missing_minute_snapshots
    monkeypatch.setattr(
        repair_missing_minute_snapshots,
        "run_repair",
        lambda session_date, minutes=None, expected_universe=None: (
            repaired_calls.append((session_date, minutes, expected_universe)) or {
                "repair_status": "COMPLETED",
                "repaired_count": 1,
            }
        ),
    )

    monkeypatch.setattr(sys, "argv", ["same_day_gap_backfill.py", "--date", "2026-11-23"])
    code = gap.main()

    assert code == 0
    assert len(repaired_calls) == 1
    assert repaired_calls[0][0] == date(2026, 11, 23)
    assert repaired_calls[0][1] == ["20261123_1210"]
    assert "POST_BACKFILL_SNAPSHOT_REPAIR=" in capsys.readouterr().out


def test_post_backfill_snapshot_repair_can_be_disabled(monkeypatch, capsys):
    import market_session_guard
    import persistent_store
    import prediction_universe

    monkeypatch.setattr(gap, "resolve_session_date", lambda raw=None: date(2026, 11, 23))
    monkeypatch.setattr(market_session_guard, "is_nse_trading_day", lambda _date: True)
    monkeypatch.setattr(persistent_store, "GoogleDriveStore", lambda: object())
    monkeypatch.setattr(prediction_universe, "authoritative_roster", lambda: ["AAA", "BBB"])
    monkeypatch.setattr(gap, "_load_live_history_files", lambda store, session: [])
    monkeypatch.setattr(gap, "_load_prediction_manifests", lambda store, session: [])
    monkeypatch.setattr(gap, "_load_snapshot_files", lambda store, session: [])
    monkeypatch.setattr(
        gap,
        "discover_gap_state",
        lambda **kwargs: {
            "needs_backfill": True,
            "gap_symbol_count": 2,
            "reason": "missing_snapshot_slots",
            "missing_snapshot_slots": ["20261123_1210"],
        },
    )
    monkeypatch.setattr(gap, "service_url", lambda: "https://example.test")
    monkeypatch.setattr(gap, "identity_token", lambda url: "token")
    monkeypatch.setattr(
        gap,
        "backfill_state",
        lambda url, token: {
            "status": "COMPLETED",
            "state": {"started_at_utc": "2026-11-23T10:35:00+00:00"},
        },
    )

    repaired_calls = []
    import repair_missing_minute_snapshots
    monkeypatch.setattr(
        repair_missing_minute_snapshots,
        "run_repair",
        lambda *args, **kwargs: repaired_calls.append(args),
    )

    monkeypatch.setattr(
        sys,
        "argv",
        ["same_day_gap_backfill.py", "--date", "2026-11-23", "--no-repair-snapshots"],
    )
    code = gap.main()

    assert code == 0
    assert len(repaired_calls) == 0
    assert "POST_BACKFILL_SNAPSHOT_REPAIR=" not in capsys.readouterr().out


def test_start_backfill_accepts_start_in_progress_and_surfaces_detail(monkeypatch):
    monkeypatch.setattr(
        gap,
        "_request_json",
        lambda *args, **kwargs: (409, {"status": "BACKFILL_START_IN_PROGRESS"}),
    )
    res = gap.start_backfill("https://example.test", "token", date(2026, 11, 23), ["AAA"])
    assert res["status"] == "BACKFILL_START_IN_PROGRESS"

    monkeypatch.setattr(
        gap,
        "_request_json",
        lambda *args, **kwargs: (503, {"status": "DRIVE_PREFLIGHT_FAILED", "reason": "invalid_grant"}),
    )
    import pytest

    with pytest.raises(RuntimeError, match="detail=invalid_grant"):
        gap.start_backfill("https://example.test", "token", date(2026, 11, 23), ["AAA"])


def test_main_falls_back_to_scheduler_impersonation_on_403(monkeypatch):
    import market_session_guard
    import persistent_store
    import prediction_universe

    monkeypatch.setattr(gap, "resolve_session_date", lambda raw=None: date(2026, 11, 23))
    monkeypatch.setattr(market_session_guard, "is_nse_trading_day", lambda _date: True)
    monkeypatch.setattr(persistent_store, "GoogleDriveStore", lambda: object())
    monkeypatch.setattr(prediction_universe, "authoritative_roster", lambda: ["AAA"])
    monkeypatch.setattr(gap, "_load_live_history_files", lambda store, session: [])
    monkeypatch.setattr(gap, "_load_prediction_manifests", lambda store, session: [])
    monkeypatch.setattr(gap, "_load_snapshot_files", lambda store, session: [])
    monkeypatch.setattr(
        gap,
        "discover_gap_state",
        lambda **kwargs: {
            "needs_backfill": True,
            "gap_symbol_count": 1,
            "reason": "missing_live_history_slots",
            "missing_snapshot_slots": [],
        },
    )
    monkeypatch.setattr(gap, "service_url", lambda: "https://example.test")

    def fake_token(url, service_account=None):
        return "sa-token" if service_account else "self-token"

    monkeypatch.setattr(gap, "identity_token", fake_token)
    monkeypatch.setattr(
        gap,
        "backfill_state",
        lambda url, token: (
            {"http_status": 403, "status": "", "state": {}}
            if token == "self-token"
            else {
                "http_status": 200,
                "status": "COMPLETED",
                "state": {"started_at_utc": "2026-11-23T10:35:00+00:00"},
            }
        ),
    )

    monkeypatch.setattr(sys, "argv", ["same_day_gap_backfill.py", "--date", "2026-11-23"])
    assert gap.main() == 0


def test_filename_present_but_partial_roster_and_missing_close(monkeypatch):
    from unittest.mock import Mock
    import pandas as pd

    day = date(2026, 12, 15)
    files = [{"id": "open", "name": "snapshot_20261215_0915.parquet"}]
    monkeypatch.setattr(gap, "_load_snapshot_files", lambda *_: files)
    frame = pd.DataFrame({
        "symbol": ["A", "B"], "actual_observed_price": [100, 0],
        "quote_status": ["PASS", "PASS"], "cycle_minute_ist": ["2026-12-15T09:15:00+05:30"] * 2,
    })
    store = Mock()
    store.service.files().get_media.return_value.execute.return_value = frame.to_parquet()
    gaps = gap.snapshot_symbol_gaps(store, day, ["A", "B"])
    assert len(gaps) == 76
    assert gaps["20261215_0915"] == ["B"]
    assert gaps["20261215_1530"] == ["A", "B"]


def test_strict_backfill_sends_exact_symbols_above_legacy_limit(monkeypatch):
    import json

    symbols = [f"SYMBOL{index:03d}" for index in range(115)]
    sent = []

    def request(url, token, *, method, payload):
        sent.append(payload)
        return 202, {"status": "BACKFILL_STARTED"}

    monkeypatch.setattr(gap, "_request_json", request)
    result = gap.start_backfill("https://example.test", "token",
                                date(2026, 12, 16), symbols, exact_symbols=True)
    assert result["status"] == "BACKFILL_STARTED"
    assert sent[0]["symbols"] == ",".join(symbols)
    assert sent[0]["confirm"] == gap.CONFIRM
    assert sent[0]["replace_existing_history"] == "no"
    assert 1024 < len(json.dumps(sent[0]).encode()) <= gap.MAX_BACKFILL_REQUEST_BYTES


def test_strict_backfill_rejects_over_limit_before_network(monkeypatch):
    import pytest

    monkeypatch.setattr(gap, "_request_json",
                        lambda *a, **kw: pytest.fail("oversize request must not be sent"))
    symbols = [f"LONG_SYMBOL_{index:04d}" for index in range(1000)]
    with pytest.raises(ValueError, match="BACKFILL_PAYLOAD_TOO_LARGE"):
        gap.start_backfill("https://example.test", "token",
                           date(2026, 12, 16), symbols, exact_symbols=True)


def test_snapshot_readiness_preserves_all_slots_and_coverage():
    roster = [f"S{index}" for index in range(500)]
    gaps = {"20261216_0915": roster[:150],
            "20261216_0920": roster[:151],
            "20261216_1530": roster}
    assert gap.blocking_snapshot_gaps(gaps, roster) == {
        "20261216_0920": roster[:151],
        "20261216_1530": roster,
    }


def test_verify_only_bar_coverage_rejects_stale_date(monkeypatch):
    import pandas as pd
    import repair_missing_minute_snapshots

    day = date(2026, 12, 16)
    roster = ["AAA", "BBB"]
    index = pd.date_range("2026-12-15 09:20", "2026-12-15 15:30",
                          freq="5min", tz=gap.IST)
    frames = {s: pd.DataFrame({"Close": 100.0}, index=index) for s in roster}
    monkeypatch.setattr(repair_missing_minute_snapshots, "load_archive_histories",
                        lambda *a: frames)
    assert gap.verified_bar_coverage(object(), day, roster)["complete"] is False
    assert gap.verified_bar_coverage(object(), date(2026, 12, 15), roster)["complete"] is True
    frames["AAA"] = frames["AAA"].iloc[:-1]
    frames["BBB"] = frames["BBB"].iloc[:-1]
    assert gap.verified_bar_coverage(object(), date(2026, 12, 15), roster)["complete"] is False


def test_verify_only_never_repairs_or_contacts_worker(monkeypatch):
    import market_session_guard
    import persistent_store
    import prediction_universe

    monkeypatch.setattr(market_session_guard, "is_nse_trading_day", lambda _: True)
    monkeypatch.setattr(persistent_store, "GoogleDriveStore", lambda: object())
    monkeypatch.setattr(prediction_universe, "authoritative_roster", lambda: ["AAA"])
    monkeypatch.setattr(gap, "service_url",
                        lambda: (_ for _ in ()).throw(AssertionError("worker contacted")))
    checked = []
    monkeypatch.setattr(gap, "verify_session",
                        lambda store, session, roster, *, repair:
                        checked.append((session, roster, repair)) or 0)
    monkeypatch.setattr(sys, "argv", ["same_day_gap_backfill.py", "--date",
                                     "2026-12-16", "--verify-only"])
    assert gap.main() == 0
    assert checked == [(date(2026, 12, 16), ["AAA"], False)]


def test_strict_retrain_waits_for_slow_backfill_then_verifies(monkeypatch, capsys):
    import json
    from types import SimpleNamespace
    import pandas as pd
    import consolidate_live_5m_into_archive as archive
    import persistent_store
    import prediction_universe

    day = date(2026, 12, 21)
    roster = ["AAA", "BBB"]
    monkeypatch.setattr(persistent_store, "GoogleDriveStore", lambda: object())
    monkeypatch.setattr(prediction_universe, "authoritative_roster", lambda: roster)
    for name in ("_load_live_history_files", "_load_prediction_manifests", "_load_snapshot_files"):
        monkeypatch.setattr(gap, name, lambda *_: [])
    monkeypatch.setattr(gap, "discover_gap_state", lambda **kw: {
        "needs_backfill": False, "gap_symbol_count": 0, "reason": "none", "missing_snapshot_slots": []})
    monkeypatch.setattr(gap, "snapshot_symbol_gaps", lambda *_: {})
    bars = pd.DataFrame({"Close": 100.}, index=pd.date_range("2026-12-21 09:20", periods=75,
                                                             freq="5min", tz=gap.IST))
    monkeypatch.setattr(archive, "_day_snapshots", lambda *_: {"AAA": bars, "BBB": bars.iloc[1:]})
    monkeypatch.setattr(gap, "service_url", lambda: "https://example.test")
    monkeypatch.setattr(gap, "identity_token", lambda _: "token")
    clock = [0]
    monkeypatch.setattr(gap, "time", SimpleNamespace(monotonic=lambda: clock[0],
                        sleep=lambda s: clock.__setitem__(0, clock[0] + s)))
    monkeypatch.setattr(gap, "backfill_state", lambda *_: {
        "status": "RUNNING" if clock[0] < 1515 else "COMPLETED_WITH_GAPS",
        "state": {"target_end_date": day.isoformat()}})
    calls = []
    monkeypatch.setattr(gap, "start_backfill", lambda url, token, session, symbols, exact_symbols:
                        calls.append((symbols, exact_symbols)) or {"status": "BACKFILL_STARTED"})
    checked = []
    monkeypatch.setattr(gap, "verify_session", lambda store, session, symbols, repair:
                        checked.append((session, symbols)) or 1)
    for minutes in (12, 45):
        clock[0] = 0
        monkeypatch.setattr(sys, "argv", ["backfill", "--date", str(day), "--strict-session",
                                         "--max-wait-minutes", str(minutes)])
        assert gap.main() == 1  # timeout or failed coverage must never permit training
        result = json.loads(capsys.readouterr().out.split("SAME_DAY_BACKFILL_JSON=")[-1])
        assert result["symbols"] == result["gap_symbol_count"] == 1
        assert result["reason"] == "strict_symbol_gaps"
        assert result["status"] == ("TIMEOUT" if minutes == 12 else "COMPLETED_WITH_GAPS")
        assert len(checked) == (0 if minutes == 12 else 1)
    assert calls == [(["BBB"], True)] * 2
    assert checked == [(day, roster)]


def test_start_backfill_retries_transient_http_429_and_503(monkeypatch):
    import pytest

    responses = iter([
        (429, {}),
        (503, {"error": "unavailable"}),
        (202, {"status": "BACKFILL_STARTED"}),
    ])
    calls = []

    def fake_request_json(url, token, *, method="GET", payload=None):
        calls.append((url, method, payload))
        return next(responses)

    monkeypatch.setattr(gap, "_request_json", fake_request_json)
    result = gap.start_backfill(
        "https://example.test",
        "token",
        date(2026, 12, 16),
        ["AAA", "BBB"],
        retries=3,
        retry_delay_seconds=0.0,
    )
    assert result == {"http_status": 202, "status": "BACKFILL_STARTED"}
    assert len(calls) == 3

    monkeypatch.setattr(gap, "_request_json", lambda *a, **kw: (429, {}))
    with pytest.raises(RuntimeError, match="BACKFILL_START_FAILED http=429"):
        gap.start_backfill(
            "https://example.test",
            "token",
            date(2026, 12, 16),
            ["AAA"],
            retries=2,
            retry_delay_seconds=0.0,
        )


def test_start_backfill_does_not_retry_non_transient_http_error(monkeypatch):
    import pytest

    calls = []

    def fake_request_json(*args, **kwargs):
        calls.append(1)
        return (400, {"error": "bad request"})

    monkeypatch.setattr(gap, "_request_json", fake_request_json)
    with pytest.raises(RuntimeError, match="BACKFILL_START_FAILED http=400"):
        gap.start_backfill(
            "https://example.test",
            "token",
            date(2026, 12, 16),
            ["AAA"],
            retries=3,
            retry_delay_seconds=0.0,
        )
    assert len(calls) == 1
