from datetime import date, timedelta

import pandas as pd

import backfill_intraday_selection as backfill
import intraday_selection_audit as audit
import intraday_session_timing as timing
from test_intraday_selection import pair, ROSTER

DAY = date(2026, 12, 18)


def test_duplicate_date_folders_and_late_or_ambiguous_files(monkeypatch):
    t = audit.slots(DAY)
    def item(i, label, delay=1):
        return {"name": f"snapshot_{t[i]:%Y%m%d_%H%M}.parquet", "id": label,
                "modifiedTime": (t[i]+timedelta(minutes=delay)).isoformat()}
    class Store:
        def list_folder(self, ident):
            return {
                "month": [{"name": "18", "id": "a", "mimeType": "application/vnd.google-apps.folder"},
                          {"name": "18", "id": "b", "mimeType": "application/vnd.google-apps.folder"}],
                "a": [item(0, "first"), item(1, "ambiguous1"), item(3, "late", 60)],
                "b": [item(1, "ambiguous2"), item(2, "second")],
            }[ident]
    monkeypatch.setattr(backfill, "_find_remote", lambda *_: {"id": "month"})
    files, info = backfill.find_files(Store(), DAY, audit.SNAPSHOT_ROOT, "snapshot", t[:5])
    assert set(files) == {"0915", "0925"}
    assert info == {"folders": 2, "missing": ["0935"], "ambiguous": ["0920"], "late": ["0930"], "timely": 2}


def test_complete_period_requires_whole_decision_window():
    all_slots = set(timing.PERIOD)
    assert len(backfill.complete_periods(all_slots, all_slots)) == 6
    partial = all_slots - {"0935"}
    assert "0930" not in backfill.complete_periods(all_slots, partial)
    assert "0915" in backfill.complete_periods(all_slots, set())
    assert backfill.complete_periods(set(), set()) == []


def test_missing_files_do_not_become_forecasts(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    def inventory(store, day, root, prefix, slots):
        return {}, {"folders": 0, "timely": 0, "missing": ["all"]}
    monkeypatch.setattr(backfill, "find_files", inventory)
    with ThreadPoolExecutor(1) as pool:
        panel, periods, coverage = backfill.historical_panel(None, DAY, ROSTER[:2], pool)
    assert len(panel) == 152 and not panel.valid.any() and not periods
    result, history, days = timing.advance(DAY.isoformat(), panel, {}, [], periods=periods, coverage=coverage)
    assert not result["next_profile"] and result["usable_history_days"] == 0
    assert result["rotation_eligible_sessions"] == 0
    assert not days[0]["rotation_eligible"]
    assert history[DAY.isoformat()].empty


def test_native_prices_exact_bar_and_no_duplicate_or_invalid():
    idx = pd.DatetimeIndex(["2026-12-18 09:20", "2026-12-18 09:25", "2026-12-18 09:25",
                            "2026-12-18 09:31", "2026-12-18 09:35", "2026-12-18 15:15"], tz=audit.IST)
    df = pd.DataFrame({"Open": 100., "High": 102., "Low": 99., "Close": [101, 101, 102, 101, 200, 101], "Volume": 100}, index=idx)
    out = backfill.native_prices(df, "ABC", DAY, DAY)
    assert out.to_dict("records") == [{"session": DAY.isoformat(), "symbol": "ABC", "slot": "0920", "price": 101}]
    assert backfill.native_prices(df.tz_localize(None), "ABC", DAY, DAY).empty


def test_partial_windows_never_enable_rotation_or_native_fill_primary():
    s, p = pair(audit.slots(DAY)[27])
    frame = audit.audit_slot(audit.slots(DAY)[27], ROSTER[:2], s, p)
    # Time 11:30 decision, 11:35 entry, 11:40 exit.
    quotes = pd.concat([frame, frame.assign(slot="1135"), frame.assign(slot="1140", price=202.)])
    quotes["reason"] = "MISSING_CLOSE"
    leaders = timing.ranks(quotes)
    # Explicit native proxy changes only the settlement prices.
    primary = timing.outcomes(quotes, leaders)
    proxy = timing.outcomes(quotes, leaders, settlement=quotes.assign(price=200.))
    assert len(primary) and len(proxy)
    assert primary["net10"].notna().any()
    assert not primary["net10"].equals(proxy["net10"])
    assert timing.evaluate(primary, [], rotation_eligible=False)["rotation_eligible"] is False


def test_publish_amends_only_timing_and_uses_verified_state(monkeypatch):
    from datetime import datetime
    import gzip
    import json

    now = datetime(2026, 12, 20, 18, tzinfo=audit.IST)
    root = f"{audit.ROOT}/2026/12/18"
    old = {"session": "2026-12-18", "target": "2026-12-21", "action": "NO_TRADE",
           "status": "BENCHMARK_UNAVAILABLE", "benchmark_error": "NO_SETTLED_FORECASTS",
           "roster_hash": audit.digest(audit.encode(ROSTER)), "partition": f"{root}/panel.parquet",
           "timing": {"history_days": 1}}
    raw = audit.encode(old)
    data = {audit.LATEST: raw}
    class Store:
        def upload_or_update(self, local, path, **kwargs):
            data[path] = local.read_bytes()
    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return now
    monkeypatch.setattr(backfill, "datetime", Clock)
    monkeypatch.setattr(audit, "_download_bytes", lambda store, path: data.get(path))
    monkeypatch.setattr(timing, "WINDOW", 2)
    def panel(store, day, roster, pool):
        s, p = pair(audit.slots(day)[27])
        frame = audit.audit_slot(audit.slots(day)[27], ROSTER[:2], s, p)
        frame = pd.concat([frame, frame.assign(slot="1135"), frame.assign(slot="1140", price=202.)])
        return frame, ["1130"], {"session": day.isoformat(), "complete_periods": ["1130"],
                                 "eligible_forecasts": 2}
    monkeypatch.setattr(backfill, "historical_panel", panel)
    monkeypatch.setattr(backfill, "native_archive", lambda *_: (None, {"status": "ARCHIVE_MISSING"}))
    result = backfill.run(Store(), now, publish=True, workers=1)
    assert result["status"] == old["status"] and result["action"] == "NO_TRADE"
    assert result["benchmark_error"] == old["benchmark_error"]
    assert result["timing"]["history_days"] == 2
    assert result["timing"]["rotation_eligible_sessions"] == 0
    assert data[f"{root}/pre_backfill_{audit.digest(raw)}.json"] == raw
    assert json.loads(data[audit.LATEST]) == result
    state = gzip.decompress(data[result["timing"]["state_path"]])
    assert json.loads(state)["through"] == old["session"]
    assert audit.digest(data[result["timing"]["state_path"]]) == result["timing"]["state_hash"]
    assert result["timing"]["backfill"]["audit_path"] in data


def test_dated_version_with_commit_suffix_preserves_age_gate():
    t = audit.slots(DAY)[27]
    s, p = pair(t)
    p["model_version"] = "all_nse_intraday__v2026-12-07-f7fa0101__f7fa0101fc00__READINESS_READY"
    assert audit.audit_slot(t, ROSTER[:2], s, p).reason.tolist() == ["OK", "OK"]
    for version in ["all_nse_intraday__v2026-11-01-f7fa0101__abc__READY",
                    "all_nse_intraday__v2026-12-21-f7fa0101__abc__READY",
                    "all_nse_intraday__v2026-12-07-arbitrary__abc__READY"]:
        p["model_version"] = version
        assert audit.audit_slot(t, ROSTER[:2], s, p).reason.tolist() == ["UNKNOWN_OR_STALE_MODEL"] * 2
