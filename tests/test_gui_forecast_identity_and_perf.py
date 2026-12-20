"""Regression tests for composite prediction identity, Asia/Kolkata alignment,
cache invalidation, safe partial reads, and GUI performance fixes.
"""
from __future__ import annotations

import ast
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import daily_cycle
import forecast_identity
import prediction_ledger
import persistent_store
import slot_table
import ui_charts


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_two_predictions_for_same_target_ts_preserved_and_locked_chart_keeps_0915(tmp_path):
    """Both 09:15 -> 09:20 and 09:20 -> 09:20 must remain in history;
    Live Action Table picks latest issued_at per (symbol, horizon);
    Locked Horizon Chart keeps 09:15 at x=09:20; Revision Audit lists both."""
    raw = pd.DataFrame(
        [
            {
                "symbol": "reliance",
                "issued_at": "2026-06-15 09:15:00+05:30",
                "horizon": "h5",
                "target_ts": "2026-06-15 09:20:00+05:30",
                "predicted_price": 1510.0,
                "probability_up": 0.64,
                "expected_return": 0.0067,
                "signal": "BUY",
                "reference_price": 1500.0,
            },
            {
                # Later run at 09:20 also targeting 09:20 must NOT overwrite 09:15 -> 09:20.
                "symbol": "RELIANCE",
                "issued_at": "2026-06-15 09:20:00+05:30",
                "horizon": "h5",
                "target_ts": "2026-06-15 09:20:00+05:30",
                "predicted_price": 1495.0,
                "probability_up": 0.42,
                "expected_return": -0.0033,
                "signal": "HOLD",
                "reference_price": 1500.0,
            },
            {
                "symbol": "RELIANCE",
                "issued_at": "2026-06-15 09:20:00+05:30",
                "horizon": "h5",
                "target_ts": "2026-06-15 09:25:00+05:30",
                "predicted_price": 1522.0,
                "probability_up": 0.68,
                "expected_return": 0.0147,
                "signal": "BUY",
                "reference_price": 1500.0,
            },
            {
                # Different horizon from 09:15 must stay separate in Live Action Table & charts.
                "symbol": "RELIANCE",
                "issued_at": "2026-06-15 09:15:00+05:30",
                "horizon": "h15",
                "target_ts": "2026-06-15 09:30:00+05:30",
                "predicted_price": 1535.0,
                "probability_up": 0.72,
                "expected_return": 0.0233,
                "signal": "BUY",
                "reference_price": 1500.0,
            },
        ]
    )

    preserved = forecast_identity.dedupe_exact_prediction_identity(raw)
    assert len(preserved) == 4
    h5_0920 = preserved[
        (preserved["horizon"] == "h5")
        & (preserved["target_ts"] == pd.Timestamp("2026-06-15 09:20:00", tz="Asia/Kolkata"))
    ]
    assert len(h5_0920) == 2
    assert h5_0920["issued_at"].dt.strftime("%H:%M").tolist() == ["09:15", "09:20"]

    # Persist via append-only prediction_ledger and reload via load_canonical_records.
    ledger = tmp_path / "intraday_preds.jsonl"
    for row in raw.iloc[:3].to_dict(orient="records"):
        prediction_ledger.append_record(
            ledger,
            {
                "symbol": row["symbol"],
                "decision_timestamp": row["issued_at"],
                "horizon_min": 5,
                "target_timestamp": row["target_ts"],
                "signal": row["signal"],
                "reference_close": row["reference_price"],
                "predicted_price": row["predicted_price"],
                "probability_up": row["probability_up"],
            },
            auto_apply_intelligence=False,
        )
    reloaded = prediction_ledger.load_canonical_records(ledger)
    assert len(reloaded) == 3

    # View A: Live Action Table -> latest issued_at per (symbol, horizon)
    action_table = slot_table.build_live_action_rows(preserved)
    assert len(action_table) == 2  # (RELIANCE, h5) and (RELIANCE, h15)
    for col in ("Symbol", "Issued At (IST)", "Horizon", "Target (IST)"):
        assert col in action_table.columns
    h5_row = action_table.loc[action_table["Horizon"] == "h5"].iloc[0]
    assert "09:20 IST" in h5_row["Issued At (IST)"]
    assert "09:25 IST" in h5_row["Target (IST)"]
    h15_row = action_table.loc[action_table["Horizon"] == "h15"].iloc[0]
    assert "09:15 IST" in h15_row["Issued At (IST)"]
    assert "09:30 IST" in h15_row["Target (IST)"]

    # View B: Locked Horizon Chart -> h5 keeps 09:15 forecast at x=09:20, excludes h15
    bars = pd.DataFrame(
        {"close": [1500.0, 1508.5, 1518.0, 1525.0]},
        index=pd.to_datetime(
            [
                "2026-06-15 09:15:00+05:30",
                "2026-06-15 09:20:00+05:30",
                "2026-06-15 09:25:00+05:30",
                "2026-06-15 09:30:00+05:30",
            ]
        ),
    )
    locked = forecast_identity.build_locked_horizon_series(
        preserved, symbol="RELIANCE", horizon="h5", actual_bars=bars
    )
    row_0920 = locked.loc[
        locked["target_ts"] == pd.Timestamp("2026-06-15 09:20:00", tz="Asia/Kolkata")
    ].iloc[0]
    assert float(row_0920["predicted_price"]) == pytest.approx(1510.0)
    assert row_0920["issued_at"] == pd.Timestamp("2026-06-15 09:15:00", tz="Asia/Kolkata")
    assert float(row_0920["actual_price"]) == pytest.approx(1508.5)
    assert pd.Timestamp("2026-06-15 09:30:00", tz="Asia/Kolkata") not in locked[locked["predicted_price"].notna()]["target_ts"].tolist()

    chart = ui_charts.build_horizon_forecast_vs_actual_chart(
        preserved, symbol="RELIANCE", horizon="h5", actual_bars=bars
    )
    assert chart is not None
    spec = chart.to_dict(validate=True)
    all_rows = [row for ds in spec["datasets"].values() for row in ds]
    chart_0920 = [
        r for r in all_rows
        if r.get("target_str") == "2026-06-15 09:20 IST" and r.get("predicted_price") is not None
    ]
    assert len(chart_0920) >= 1
    assert chart_0920[0]["issued_str"] == "2026-06-15 09:15 IST"
    assert float(chart_0920[0]["predicted_price"]) == pytest.approx(1510.0)

    # View C: Revision / Audit table -> all revisions for target_ts=09:20 ordered by issued_at
    audit = slot_table.build_revision_audit_rows(
        preserved,
        symbol="RELIANCE",
        target_ts="2026-06-15 09:20:00+05:30",
        horizon="h5",
    )
    assert len(audit) == 2
    assert audit["Rev #"].tolist() == [1, 2]
    assert "09:15 IST" in audit.iloc[0]["Issued At (IST)"]
    assert "09:20 IST" in audit.iloc[1]["Issued At (IST)"]


def test_mixed_horizons_not_collapsed_by_daily_cycle_or_slot_extract():
    df = pd.DataFrame(
        [
            {"symbol": "TCS", "decision_ts": "2026-06-15 09:20:00+05:30", "horizon": "h5", "target_ts": "2026-06-15 09:25:00+05:30", "probability_up": 0.61},
            {"symbol": "TCS", "decision_ts": "2026-06-15 09:20:00+05:30", "horizon": "h15", "target_ts": "2026-06-15 09:35:00+05:30", "probability_up": 0.65},
            {"symbol": "TCS", "decision_ts": "2026-06-15 09:20:00+05:30", "horizon": "h30", "target_ts": "2026-06-15 09:50:00+05:30", "probability_up": 0.70},
        ]
    )
    norm = daily_cycle.normalize_predictions(df)
    assert len(norm) == 3
    assert set(norm["horizon"]) == {"h5", "h15", "h30"}

    slots = [
        {
            "slot_ist": "2026-06-15T09:15:00+05:30",
            "slot_label": "09:15 IST",
            "actual_price": 3900.0,
            "prediction": {
                "issued_at": "2026-06-15T09:15:00+05:30",
                "horizon": "session_close",
                "target_ts": "2026-06-15T15:30:00+05:30",
                "signal": "BUY",
                "probability_up": 0.62,
                "expected_return": 0.01,
                "predicted_price": 3939.0,
            },
        },
        {
            "slot_ist": "2026-06-15T09:20:00+05:30",
            "slot_label": "09:20 IST",
            "actual_price": 3905.0,
            "forecast_prediction": {
                "issued_at": "2026-06-15T09:15:00+05:30",
                "horizon": "h5",
                "minutes_ahead": 5,
                "target_ts": "2026-06-15T09:20:00+05:30",
                "signal": "HOLD",
                "probability_up": 0.53,
                "expected_return": 0.002,
                "predicted_price": 3907.8,
            },
        },
    ]
    extracted = forecast_identity.extract_prediction_history_from_slots(slots, symbol="TCS")
    assert set(extracted["horizon"]) == {"session_close", "h5"}
    h5_traj = ui_charts.build_slot_trajectory_chart(slots, target_horizon="h5")
    assert h5_traj is not None
    spec = h5_traj.to_dict(validate=True)
    bar_rows = [row for ds in spec["datasets"].values() for row in ds if "horizon" in row]
    assert len(bar_rows) == 1
    assert bar_rows[0]["horizon"] == "h5"


def test_asia_kolkata_timestamp_alignment_mixed_naive_and_utc(tmp_path):
    """Naive IST timestamps must localize to Asia/Kolkata without +05:30 drift,
    UTC timestamps must convert accurately to IST, and partial missing target_timestamp
    must never overwrite existing valid targets."""
    ledger = tmp_path / "tz_mixed.jsonl"
    records = [
        {
            "symbol": "SBIN",
            "decision_timestamp": "2026-06-15 09:15:00",  # naive IST wall-clock
            "horizon_min": 5,
            "target_timestamp": "2026-06-15 09:20:00",
            "reference_close": 820.0,
            "predicted_price": 824.0,
            "probability_up": 0.6,
        },
        {
            "symbol": "SBIN",
            "decision_timestamp": "2026-06-15T03:50:00Z",  # UTC = 09:20 IST
            "horizon_min": 5,
            "target_timestamp": None,  # missing only here
            "reference_close": 822.0,
            "predicted_price": 827.0,
            "probability_up": 0.63,
        },
        {
            "symbol": "SBIN",
            "decision_timestamp": "2026-06-15T09:25:00+05:30",
            "horizon_min": 15,
            "target_timestamp": "2026-06-15T09:40:00+05:30",
            "reference_close": 825.0,
            "predicted_price": 832.0,
            "probability_up": 0.67,
        },
    ]
    ledger.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

    loaded = prediction_ledger.load_records(ledger)
    assert len(loaded) == 3
    assert str(loaded["decision_timestamp"].dt.tz) == "Asia/Kolkata"
    assert str(loaded["target_timestamp"].dt.tz) == "Asia/Kolkata"

    assert loaded.iloc[0]["decision_timestamp"].strftime("%H:%M") == "09:15"
    assert loaded.iloc[0]["target_timestamp"].strftime("%H:%M") == "09:20"
    assert loaded.iloc[1]["decision_timestamp"].strftime("%H:%M") == "09:20"
    assert loaded.iloc[1]["target_timestamp"].strftime("%H:%M") == "09:25"
    # Existing valid 09:40 target on row 3 must NEVER be overwritten because row 2 had NaN target!
    assert loaded.iloc[2]["decision_timestamp"].strftime("%H:%M") == "09:25"
    assert loaded.iloc[2]["target_timestamp"].strftime("%H:%M") == "09:40"

    # Chart series x-coordinates match Asia/Kolkata wall clock times cleanly.
    chart = ui_charts.build_horizon_forecast_vs_actual_chart(loaded, symbol="SBIN", horizon="h5")
    assert chart is not None
    spec = chart.to_dict(validate=True)
    all_rows = [r for ds in spec["datasets"].values() for r in ds if "target_str" in r]
    targets_rendered = sorted(r["target_str"] for r in all_rows)
    assert targets_rendered == ["2026-06-15 09:20 IST", "2026-06-15 09:25 IST"]


def test_cache_invalidation_and_safe_empty_or_partial_writes(tmp_path):
    """Updated ledger files invalidate cache keys cleanly; empty and partial/truncated
    in-progress ledger writes never crash readers."""
    empty_jsonl = tmp_path / "empty.jsonl"
    empty_jsonl.write_bytes(b"")
    assert prediction_ledger.load_records(empty_jsonl).empty

    empty_csv = tmp_path / "empty.csv"
    empty_csv.write_bytes(b"")
    assert prediction_ledger.load_records(empty_csv).empty

    live_jsonl = tmp_path / "live_ledger.jsonl"
    prediction_ledger.append_record(
        live_jsonl,
        {
            "symbol": "INFY",
            "decision_timestamp": "2026-06-15T09:15:00+05:30",
            "horizon_min": 5,
            "signal": "BUY",
            "reference_close": 1600.0,
            "predicted_price": 1606.0,
            "probability_up": 0.59,
        },
        auto_apply_intelligence=False,
    )
    key_1 = prediction_ledger.ledger_file_cache_key(live_jsonl)
    assert key_1[1] > 0 and key_1[2] > 0

    # Simulate an in-progress truncated trailing write mid-tick.
    with live_jsonl.open("a", encoding="utf-8") as fh:
        fh.write('{"symbol": "INFY", "decision_timestamp": "2026-06-15T09:20')

    # Reader safely skips truncated trailing line and keeps the intact record.
    safe_loaded = prediction_ledger.load_records(live_jsonl)
    assert len(safe_loaded) == 1
    assert safe_loaded.iloc[0]["symbol"] == "INFY"

    # Rewrite cleanly and append second record -> cache key invalidates.
    clean_lines = [
        line for line in live_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip().endswith("}")
    ]
    live_jsonl.write_text("\n".join(clean_lines) + "\n", encoding="utf-8")
    prediction_ledger.append_record(
        live_jsonl,
        {
            "symbol": "INFY",
            "decision_timestamp": "2026-06-15T09:20:00+05:30",
            "horizon_min": 5,
            "signal": "BUY",
            "reference_close": 1605.0,
            "predicted_price": 1612.0,
            "probability_up": 0.64,
        },
        auto_apply_intelligence=False,
    )
    key_2 = prediction_ledger.ledger_file_cache_key(live_jsonl)
    assert key_2 != key_1

    # Simulated cache keyed by ledger_file_cache_key refreshes automatically.
    cache_store: dict[tuple[str, int, int], pd.DataFrame] = {}

    def cached_read(p: Path) -> pd.DataFrame:
        k = prediction_ledger.ledger_file_cache_key(p)
        if k not in cache_store:
            cache_store[k] = prediction_ledger.load_canonical_records(p)
        return cache_store[k]

    df_loaded = cached_read(live_jsonl)
    assert len(df_loaded) == 2
    # Ensure no stray .tmp files left behind.
    assert list(tmp_path.glob("*.tmp*")) == []


def test_performance_fixes_and_lazy_gating_contracts(tmp_path, monkeypatch):
    """Verify cache decorator fixes, targeted stem globs, and workspace lazy gating."""
    # 1. persistent_store.local_partition_files globs only the target symbol stem.
    sym_dir = tmp_path / "2026" / "06" / "15"
    sym_dir.mkdir(parents=True)
    pd.DataFrame({"Close": [100.0]}).to_parquet(sym_dir / "RELIANCE.parquet")
    pd.DataFrame({"Close": [200.0]}).to_parquet(sym_dir / "TCS.parquet")
    monkeypatch.setattr(persistent_store, "INTRADAY_ROOT", tmp_path)
    monkeypatch.setattr(persistent_store, "ensure_dirs", lambda: None)
    rel_files = persistent_store.local_partition_files("RELIANCE")
    assert [p.name for p in rel_files] == ["RELIANCE.parquet"]

    # 2. prediction_history_ui & Champion page avoid cache_data on Drive resource & duplicate defs.
    hist_ui_text = (REPO_ROOT / "prediction_history_ui.py").read_text(encoding="utf-8")
    hist_tree = ast.parse(hist_ui_text)
    func_names = [n.name for n in ast.walk(hist_tree) if isinstance(n, ast.FunctionDef)]
    assert func_names.count("_stock_history_from_drive") == 1
    drive_fn = next(n for n in ast.walk(hist_tree) if isinstance(n, ast.FunctionDef) and n.name == "_drive_store")
    assert len(drive_fn.decorator_list) == 1
    assert "cache_resource" in ast.unparse(drive_fn.decorator_list[0])
    bench_fn = next(n for n in ast.walk(hist_tree) if isinstance(n, ast.FunctionDef) and n.name == "_benchmark_history")
    assert len(bench_fn.decorator_list) == 1

    champ_text = (REPO_ROOT / "pages" / "1_Champion_Predictions.py").read_text(encoding="utf-8")
    champ_tree = ast.parse(champ_text)
    champ_drive_fn = next(n for n in ast.walk(champ_tree) if isinstance(n, ast.FunctionDef) and n.name == "_drive_store")
    assert "cache_resource" in ast.unparse(champ_drive_fn.decorator_list[0])

    # 3. app.py gates heavy _today_stock_watchlist() behind Market overview & preserves views.
    app_text = (REPO_ROOT / "app.py").read_text(encoding="utf-8")
    assert 'if active_workspace == "Market overview" or not pinned_roster:' in app_text
    assert "_cached_drive_parquet_columns" in app_text
    assert "_cached_local_ledger_history" in app_text
    assert 'intraday_view == "Live Action & Horizon Chart"' in app_text
    assert 'intraday_view == "Session-Close Slots"' in app_text
    assert "build_revision_audit_rows" in app_text


def test_local_capture_multi_slot_ist_and_atomic_write(tmp_path):
    """Multi-slot local captures load all session slots in IST with explicit identity."""
    import local_capture

    day_snap = tmp_path / "all_universe_minute_snapshots" / "2026" / "06" / "15"
    day_pred = tmp_path / "all_nse_minute_predictions" / "2026" / "06" / "15"
    day_snap.mkdir(parents=True)
    day_pred.mkdir(parents=True)

    for minute_key, iso_ts, price, pred_close in (
        ("20260615_0915", "2026-06-15T09:15:00+05:30", 1500.0, 1512.0),
        ("20260615_0920", "2026-06-15T09:20:00+05:30", 1505.0, 1518.0),
    ):
        pd.DataFrame(
            [{"symbol": "RELIANCE", "actual_observed_price": price}]
        ).to_parquet(day_snap / f"snapshot_{minute_key}.parquet", index=False)
        (day_snap / f"manifest_{minute_key}.json").write_text(
            json.dumps({"status": "STORED", "cycle_minute_ist": iso_ts}),
            encoding="utf-8",
        )
        pd.DataFrame(
            [
                {
                    "symbol": "RELIANCE",
                    "prediction_status": "PREDICTED",
                    "signal": "BUY",
                    "probability_up_session_close": 0.62,
                    "expected_return_session_close": 0.008,
                    "horizon_minutes": 370,
                    "minutes_to_close": 370,
                    "target_timestamp": "2026-06-15T15:30:00+05:30",
                    "snapshot_minute_ist": iso_ts,
                    "prediction_horizon": "session_close",
                    "model_target": "session_close",
                    "actual_market_value": price,
                    "reference_price": price,
                    "predicted_price_session_close": pred_close,
                }
            ]
        ).to_parquet(day_pred / f"predictions_{minute_key}.parquet", index=False)
        (day_pred / f"manifest_{minute_key}.json").write_text(
            json.dumps({"status": "STORED", "cycle_minute_ist": iso_ts}),
            encoding="utf-8",
        )

    payload = local_capture.load_local_session_slots("RELIANCE", search_dirs=(tmp_path,))
    assert payload is not None
    assert payload["total_slots"] == 2
    assert [s["minute_key"] for s in payload["slots"]] == ["20260615_0915", "20260615_0920"]
    hist = forecast_identity.extract_prediction_history_from_slots(payload["slots"], symbol="RELIANCE")
    assert len(hist) == 2
    assert hist["issued_at"].dt.strftime("%H:%M").tolist() == ["09:15", "09:20"]
    assert hist["target_ts"].dt.strftime("%H:%M").tolist() == ["15:30", "15:30"]


def test_streamlit_apptest_live_desk_and_champion_page():
    """Headless AppTest verifies app.py and Champion page render without exceptions."""
    from streamlit.testing.v1 import AppTest

    app_at = AppTest.from_file(str(REPO_ROOT / "app.py"), default_timeout=30)
    app_at.run()
    assert list(app_at.exception) == []
    toggle_keys = {t.key for t in app_at.toggle if t.key}
    assert "desk_live_polling_toggle" in toggle_keys

    champ_at = AppTest.from_file(str(REPO_ROOT / "pages" / "1_Champion_Predictions.py"), default_timeout=30)
    champ_at.run()
    assert list(champ_at.exception) == []
    champ_toggle_keys = {t.key for t in champ_at.toggle if t.key}
    assert "champion_live_polling_enabled" in champ_toggle_keys

    # Ensure top hero banner has sufficient header clearance above fixed stHeader.
    ui_charts_text = (REPO_ROOT / "ui_charts.py").read_text(encoding="utf-8")
    assert '[data-testid="stMainBlockContainer"]' in ui_charts_text
    assert "padding-top: 4.5rem;" in ui_charts_text

    # Default Intraday view keeps 09:15..15:30 5m session slots visible alongside Live Action & Horizon Chart.
    app_text = (REPO_ROOT / "app.py").read_text(encoding="utf-8")
    live_section = app_text.split('if intraday_view == "Live Action & Horizon Chart":', 1)[1].split(
        'elif intraday_view == "Session-Close Slots":', 1
    )[0]
    assert "_render_slot_predictions_head(slot_predictions, selected_root)" in live_section
    assert "_render_slot_predictions_grid(slot_predictions, selected_root)" in live_section


def test_drive_store_thread_local_sockets_and_ssl_recovery(monkeypatch):
    """Concurrent threads must never share one httplib2 Drive client; SSL errors reset & retry."""
    from concurrent.futures import ThreadPoolExecutor
    import ssl
    import threading
    import app as app_mod

    build_calls: list[int] = []
    build_lock = threading.Lock()

    class _FakeFiles:
        def __init__(self, client_id: int):
            self.client_id = client_id
            self.calls = 0

        def get_media(self, fileId: str):
            self.calls += 1
            cid = self.client_id
            call_num = self.calls

            class _Exec:
                def execute(self_exec):
                    if cid == 1 and call_num == 1:
                        raise ssl.SSLError("[SSL: RECORD_LAYER_FAILURE] record layer failure")
                    return f"bytes-{cid}-{fileId}".encode("utf-8")

            return _Exec()

    class _FakeService:
        def __init__(self, client_id: int):
            self.client_id = client_id
            self._files = _FakeFiles(client_id)

        def files(self):
            return self._files

    def _fake_build(*args, **kwargs):
        with build_lock:
            idx = len(build_calls) + 1
            build_calls.append(idx)
            return _FakeService(idx)

    store = persistent_store.GoogleDriveStore.__new__(persistent_store.GoogleDriveStore)
    store.cfg = {"configured": True, "root_folder_id": "root"}
    store._thread_local = threading.local()
    store._folder_cache_lock = threading.Lock()
    store._cred_lock = threading.Lock()
    store._folder_id_cache = {}
    store._build = _fake_build
    store.credentials = object()
    store.root_id = "root"

    # 1. Each thread gets its own isolated Drive service object.
    # Tiny tasks can all finish on one thread before the pool starts the others.
    # Hold all four workers concurrently and verify reuse within each thread.
    ready = threading.Barrier(4, timeout=10)

    def service_on_worker(_):
        service = store.service
        ready.wait()
        assert store.service is service
        return service

    with ThreadPoolExecutor(max_workers=4) as pool:
        services = list(pool.map(service_on_worker, range(8)))
    assert len({id(service) for service in services}) == 4

    # 2. _download_drive_bytes_raw resets the broken thread-local socket on SSLError and retries cleanly.
    store.reset_thread_service()
    build_calls.clear()
    with app_mod._DRIVE_BYTES_LOCK:
        app_mod._DRIVE_BYTES_CACHE.clear()
    monkeypatch.setattr(app_mod, "_drive_store_resource", lambda: store)
    payload = app_mod._download_drive_bytes_raw("file-abc", "2026-12-14T07:00:00Z")
    assert payload == b"bytes-2-file-abc"
    assert len(build_calls) == 2


def test_locked_horizon_series_scopes_multiday_bars_to_active_session():
    """Multi-day 5m bars must scope to active session day instead of bridging nights."""
    preds = pd.DataFrame(
        [
            {
                "symbol": "SBIN",
                "issued_at": "2026-12-14 09:15:00+05:30",
                "horizon": "h5",
                "target_ts": "2026-12-14 09:20:00+05:30",
                "predicted_price": 825.0,
            }
        ]
    )
    bars = pd.DataFrame(
        {"close": [810.0, 822.0, 824.5]},
        index=pd.to_datetime(
            [
                "2026-12-11 15:25:00+05:30",
                "2026-12-14 09:15:00+05:30",
                "2026-12-14 09:20:00+05:30",
            ]
        ),
    )
    series = forecast_identity.build_locked_horizon_series(
        preds, symbol="SBIN", horizon="h5", actual_bars=bars
    )
    dates = {ts.strftime("%Y-%m-%d") for ts in series["plot_ts"]}
    assert dates == {"2026-12-14"}
