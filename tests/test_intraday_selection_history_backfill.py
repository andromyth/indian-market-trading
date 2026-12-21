from datetime import date, timedelta

import pandas as pd
import pytest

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
    def inventory(store, day, root, prefix, slots, **kwargs):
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


def test_late_repaired_close_settles_without_becoming_a_live_price(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    slots = audit.slots(DAY)
    t, close_t = slots[27], slots[-1]
    roster = ROSTER[:2]
    live, pred = pair(t)
    close, _ = pair(close_t)
    close["quote_source"] = audit.ARCHIVE_CLOSE_SOURCE
    close["quote_timestamp_basis"] = "exchange_5m_bar_close_from_archive"
    close["quote_freshness_status"] = "ARCHIVE_CRON_REPAIR"
    close["quote_observed_at_utc"] = pd.Timestamp(close_t).tz_convert("UTC")
    close["actual_observed_price"] = [204., 196.]
    payload = close.to_parquet(index=False)
    manifest = audit.encode({"status": "STORED", "snapshot_persisted": True, "archive_repair": True,
                            "source": audit.ARCHIVE_CLOSE_SOURCE, "assembly_mode": "ARCHIVE_REPAIR",
                            "cycle_minute_ist": close_t.isoformat(), "snapshot_sha256": audit.digest(payload),
                            "row_count": 2, "expected_symbol_count": 2})
    def item(name, ident, ts):
        return {"name": name, "id": ident, "modifiedTime": ts.isoformat()}
    items = [item(f"snapshot_{t:%Y%m%d_%H%M}.parquet", "live", t),
             item(f"snapshot_{close_t:%Y%m%d_%H%M}.parquet", "close", close_t + timedelta(hours=2)),
             item(f"manifest_{close_t:%Y%m%d_%H%M}.json", "manifest", close_t + timedelta(hours=2))]
    predictions = [item(f"predictions_{t:%Y%m%d_%H%M}.parquet", "pred", t)]
    blobs = {"live": live.to_parquet(index=False), "close": payload,
             "pred": pred.to_parquet(index=False), "manifest": manifest}
    class Store:
        def list_folder(self, ident):
            if ident.endswith("month"):
                return [{"name": "18", "id": ident.replace("month", "day"),
                         "mimeType": "application/vnd.google-apps.folder"}]
            return items if ident == "snapday" else predictions
    monkeypatch.setattr(backfill, "_find_remote", lambda store, path: {"id": "snapmonth" if path.startswith(audit.SNAPSHOT_ROOT) else "predmonth"})
    monkeypatch.setattr(backfill, "_download", lambda store, ident, path: path.write_bytes(blobs[ident]))
    with ThreadPoolExecutor(1) as pool:
        panel, periods, coverage = backfill.historical_panel(Store(), DAY, roster, pool)
    assert panel.valid.sum() == 2
    assert not periods
    assert coverage["settled_forecasts"] == 2
    assert coverage["close_sources"] == {"ARCHIVE_BAR": 2}
    assert coverage["snapshot"]["late"] == ["1530"]
    assert panel.loc[panel.slot.eq("1530"), "price"].isna().all()
    # A duplicate manifest must not silently choose a close label.
    items.append({**items[-1], "id": "duplicate-manifest"})
    with ThreadPoolExecutor(1) as pool:
        panel, _, coverage = backfill.historical_panel(Store(), DAY, roster, pool)
    assert not panel.valid.any()
    assert coverage["settled_forecasts"] == 0


@pytest.mark.parametrize("status,old_days,prior_evaluation", [
    ("BENCHMARK_UNAVAILABLE", 0, []),
    ("WARMING", 1, [{"session": "2026-12-16"}]),
    ("WARMING", 3, [{"session": "2026-12-16"}]),
])
def test_replay_rebuilds_unavailable_benchmark_without_retroactive_trades(monkeypatch, status, old_days, prior_evaluation):
    import json
    from datetime import datetime
    now = datetime(2026, 12, 20, 18, tzinfo=audit.IST)
    root = f"{audit.ROOT}/2026/12/18"
    old = {"session": "2026-12-18", "target": "2026-12-21", "action": "NO_TRADE",
           "status": status, "benchmark_error": "NO_SETTLED_FORECASTS",
           "history_days": old_days, "evaluation": prior_evaluation,
           "roster_hash": audit.digest(audit.encode(ROSTER)), "partition": f"{root}/old.parquet"}
    data = {audit.LATEST: audit.encode(old)}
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
    def historical(store, day, roster, pool):
        frames = []
        for t in audit.slots(day):
            if t.strftime("%H%M") not in {"1130", "1135", "1510", "1530"}:
                continue
            s, p = pair(t)
            if t.strftime("%H%M") == "1530":
                s["quote_source"] = audit.ARCHIVE_CLOSE_SOURCE
                frame = audit.audit_slot(t, ROSTER, s, None)
                frame["archived_close"] = frame.symbol.map(dict(zip(ROSTER[:2], [204., 196.])))
            else:
                frame = audit.audit_slot(t, ROSTER, s, p)
            frames.append(frame)
        panel = audit.reconcile(frames)
        return panel, [], {"session": day.isoformat(), "complete_periods": [],
                          "eligible_forecasts": 6, "settled_forecasts": 6,
                          "close_sources": {"ARCHIVE_BAR": 2}}
    monkeypatch.setattr(backfill, "historical_panel", historical)
    monkeypatch.setattr(backfill, "native_archive", lambda *_: (None, {"status": "ARCHIVE_MISSING"}))
    result = backfill.run(Store(), now, publish=True, workers=1)
    assert result["status"] == "WARMING"
    assert result["timing"]["history_days"] == 2
    assert result["action"] == "NO_TRADE" and result["evaluation"] == prior_evaluation
    if old_days > 2:
        assert result["history_days"] == old_days and result["partition"] == old["partition"]
        assert json.loads(data[audit.LATEST]) == result
        return
    assert result["history_days"] == 2 and not result["shortlist"]
    assert "benchmark_error" not in result
    assert result["timing"]["backfill"]["settled_forecasts"] == 12
    assert audit.digest(data[result["history_path"]]) == result["calibration_id"]
    assert audit.digest(data[result["partition"]]) == result["source_hash"]
    assert json.loads(data[audit.LATEST]) == result
