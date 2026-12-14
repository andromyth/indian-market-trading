from __future__ import annotations

from datetime import date, datetime
from zoneinfo import ZoneInfo

import pandas as pd

import backfill_1530_snapshots as mod
from all_universe_snapshot_assembly import FOLDER_MIME

IST = ZoneInfo("Asia/Kolkata")


def test_discover_session_folders_filters_non_dates_and_open_today(monkeypatch):
    children = {
        "root": [
            {"id": "y2026", "name": "2026", "mimeType": FOLDER_MIME},
            {"id": "audits", "name": "audits", "mimeType": FOLDER_MIME},
        ],
        "y2026": [
            {"id": "m12", "name": "12", "mimeType": FOLDER_MIME},
            {"id": "badm", "name": "tmp", "mimeType": FOLDER_MIME},
        ],
        "m12": [
            {"id": "d11", "name": "11", "mimeType": FOLDER_MIME},
            {"id": "d11_dup", "name": "11", "mimeType": FOLDER_MIME},
            {"id": "d12", "name": "12", "mimeType": FOLDER_MIME},  # Saturday
            {"id": "d14", "name": "14", "mimeType": FOLDER_MIME},
        ],
    }
    monkeypatch.setattr(mod, "_find_folder", lambda store, parts: "root")
    monkeypatch.setattr(mod, "_list_children", lambda store, fid: children.get(fid, []))
    monkeypatch.setattr(mod, "is_nse_trading_day", lambda d: d.weekday() < 5)

    before_close = mod.discover_session_folders(
        object(), now_ist=datetime(2026, 12, 14, 15, 20, tzinfo=IST)
    )
    assert before_close == [(date(2026, 12, 11), "d11")]

    after_close = mod.discover_session_folders(
        object(), now_ist=datetime(2026, 12, 14, 15, 35, tzinfo=IST)
    )
    assert after_close == [
        (date(2026, 12, 11), "d11"),
        (date(2026, 12, 14), "d14"),
    ]


def test_session_needs_1530_backfill_checks_parquet_and_stored_manifest(monkeypatch):
    day = date(2026, 12, 11)
    day_files = [
        {"id": "s1", "name": "snapshot_20261211_1530.parquet"},
        {"id": "m1", "name": "manifest_20261211_1530.json"},
    ]

    monkeypatch.setattr(
        mod, "_download_json",
        lambda store, fid: {"status": "STORED", "snapshot_persisted": True},
    )
    assert mod.session_needs_1530_backfill(object(), day, day_files) == (False, "ALREADY_AVAILABLE")

    monkeypatch.setattr(
        mod, "_download_json",
        lambda store, fid: {"status": "PERSISTENCE_ERROR", "snapshot_persisted": False},
    )
    needs, reason = mod.session_needs_1530_backfill(object(), day, day_files)
    assert needs is True
    assert "NON_STORED_MANIFEST" in reason

    needs, reason = mod.session_needs_1530_backfill(object(), day, day_files[:1])
    assert (needs, reason) == (True, "MISSING_MANIFEST")

    needs, reason = mod.session_needs_1530_backfill(object(), day, [])
    assert (needs, reason) == (True, "MISSING_SNAPSHOT_AND_MANIFEST")


def test_run_1530_backfill_reconstructs_only_missing_sessions(monkeypatch, tmp_path):
    import persistent_store
    import prediction_universe

    monkeypatch.setattr(persistent_store, "GoogleDriveStore", lambda: object())
    monkeypatch.setattr(prediction_universe, "authoritative_roster", lambda: ["AAA"])
    monkeypatch.setattr(
        mod,
        "discover_session_folders",
        lambda store, **kwargs: [
            (date(2026, 12, 10), "f10"),
            (date(2026, 12, 11), "f11"),
        ],
    )
    monkeypatch.setattr(
        mod,
        "_list_children",
        lambda store, fid: (
            [
                {"id": "s10", "name": "snapshot_20261210_1530.parquet"},
                {"id": "m10", "name": "manifest_20261210_1530.json"},
            ]
            if fid == "f10" else []
        ),
    )
    monkeypatch.setattr(
        mod,
        "_download_json",
        lambda store, fid: {"status": "STORED", "snapshot_persisted": True},
    )

    archive_df = pd.DataFrame(
        {
            "Open": [100.0, 102.0],
            "High": [101.0, 103.0],
            "Low": [99.0, 101.0],
            "Close": [100.5, 102.5],
            "Volume": [10.0, 20.0],
        },
        index=pd.DatetimeIndex(["2026-12-10 15:30", "2026-12-11 15:30"], tz=IST),
    )
    monkeypatch.setattr(
        mod,
        "_load_full_archive_histories",
        lambda store, roster, work_dir, max_minute: {"AAA": archive_df},
    )
    monkeypatch.setattr(
        mod,
        "_merge_live_day_bars",
        lambda store, history, session_date, roster, work_dir: history,
    )

    repaired_minutes: list[pd.Timestamp] = []
    monkeypatch.setattr(
        mod,
        "repair_slot_from_archive",
        lambda store, minute, frame, *, roster_size, work_dir: (
            repaired_minutes.append(minute)
            or {
                "status": "ARCHIVE_REPAIRED",
                "cycle_minute_ist": minute.isoformat(),
                "row_count": len(frame),
                "quoted_symbol_count": len(frame),
                "missing_quote_count": roster_size - len(frame),
                "snapshot_persisted": True,
            }
        ),
    )

    report = mod.run_1530_backfill(history_work_dir=tmp_path)

    assert report["status"] == "COMPLETED"
    assert report["sessions_scanned"] == 2
    assert report["already_available_count"] == 1
    assert report["missing_count"] == 1
    assert report["backfilled_count"] == 1
    assert repaired_minutes == [pd.Timestamp("2026-12-11 15:30:00", tz=IST)]
