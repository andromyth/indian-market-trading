"""One-off, watch-only reconstruction from saved Drive data. No forecasts are generated."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
import gzip
import io
import json
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

import intraday_selection_audit as audit
import intraday_session_timing as timing
from drive_all_nse_prediction_compiler import _download, _find_remote
from market_session_guard import IST, OPEN, latest_auditable_nse_session
from nse_trading_calendar import next_trading_day, previous_trading_day

ARCHIVE = "production_data/nse_official/intraday_seed/olo_5m_archive"
SCHEMA = "indstocks_5m_completed_close_ist_v2"
SNAP_COLUMNS = ["symbol", "exchange", "cycle_minute_ist", "quote_observed_at_ist",
                "actual_observed_price", "quote_status", "day_volume", "previous_close"]
PRED_COLUMNS = ["symbol", "exchange", "snapshot_minute_ist"]


def timely(item, slot):
    return slot <= audit.stamp(item.get("modifiedTime")) < slot + timedelta(minutes=5)


def find_files(store, day, root, prefix, slots, *, close_labels=False):
    """Enumerate every matching date folder, never choose the first duplicate."""
    month = _find_remote(store, f"{root}/{day:%Y/%m}")
    folders = [f for f in store.list_folder(month["id"]) if f["name"] == f"{day:%d}"
               and f.get("mimeType") == "application/vnd.google-apps.folder"] if month else []
    files = {}
    for folder in folders:
        for f in store.list_folder(folder["id"]):
            files.setdefault(f["name"], {})[f["id"]] = f
    result, missing, ambiguous, late = {}, [], [], []
    for t in slots:
        key = t.strftime("%H%M")
        name = f"{prefix}_{t:%Y%m%d_%H%M}.parquet"
        choices = list(files.get(name, {}).values())
        if not choices:
            missing.append(key)
        elif len(choices) != 1:
            ambiguous.append(key)
        elif not timely(choices[0], t):
            late.append(key)
        else:
            result[key] = choices[0]
    count = len(result)
    if close_labels and prefix == "snapshot":
        # A late close can provide a label, not a live-decision/entry quote.
        choices = list(files.get(f"snapshot_{day:%Y%m%d}_1530.parquet", {}).values())
        manifests = list(files.get(f"manifest_{day:%Y%m%d}_1530.json", {}).values())
        if len(choices) == len(manifests) == 1:
            result["1530"] = choices[0]
            result["close_manifest"] = manifests[0]
    return result, {"folders": len(folders), "missing": missing, "ambiguous": ambiguous, "late": late,
                    "timely": count}


def complete_periods(snap, pred):
    """A missing decision must not be replaced with a later first-ranked opportunity."""
    return [period for period, _ in timing.WINDOWS
            if all(slot in snap and (period == "0915" or slot in pred)
                   for slot, p in timing.PERIOD.items() if p == period)]


def historical_panel(store, day, roster, pool):
    slots = audit.slots(day)
    snapshots, sq = find_files(store, day, audit.SNAPSHOT_ROOT, "snapshot", slots, close_labels=True)
    predictions, pq = find_files(store, day, audit.PREDICTIONS_ROOT, "predictions", slots[:-1])
    frames, bad, snap_ok, pred_ok = [], [], set(), set()

    def read(t):
        k = t.strftime("%H%M")
        s, p = snapshots.get(k), predictions.get(k)
        # Even on a partial day materialize missing rows, never substitute prices.
        snap, pred = pd.DataFrame(columns=SNAP_COLUMNS), pd.DataFrame(columns=PRED_COLUMNS)
        with tempfile.TemporaryDirectory() as tmp:
            for item, name in [(s, "snapshot"), (p if s else None, "prediction")]:
                if item is None:
                    continue
                path = Path(tmp) / f"{name}.parquet"
                _download(store, item["id"], path)
                try:
                    frame = pd.read_parquet(path)
                except (ValueError, OSError):
                    return k, None, False, False
                if name == "snapshot":
                    snap = frame
                else:
                    pred = frame
            try:
                result = audit.audit_slot(t, roster, snap, pred)
                if s and not timely(s, t):
                    result["price"] = np.nan
                    result["quote"] = "LATE_OR_REPAIRED"
                    result.loc[result.reason.eq("OK"), "reason"] = "LATE_OR_REPAIRED"
                manifest = snapshots.get("close_manifest") if k == "1530" else None
                if s and manifest and audit.stamp(s.get("modifiedTime")) >= t and audit.stamp(manifest.get("modifiedTime")) >= t:
                    path = Path(tmp) / "manifest.json"
                    _download(store, manifest["id"], path)
                    try:
                        document = json.loads(path.read_bytes())
                    except ValueError:
                        document = {}
                    audit.attach_close_label(result, t, roster, snap, document,
                                             (Path(tmp) / "snapshot.parquet").read_bytes())
            except (KeyError, ValueError, TypeError):
                return k, None, False, False
        good = s is not None and timely(s, t)
        return k, result, good, good and p is not None

    for t, (k, frame, good_s, good_p) in zip(slots, pool.map(read, slots)):
        if frame is None:
            bad.append(k)
            frame = audit.audit_slot(t, roster, pd.DataFrame(columns=SNAP_COLUMNS),
                                     pd.DataFrame(columns=PRED_COLUMNS))
        if good_s:
            snap_ok.add(k)
        if good_p:
            pred_ok.add(k)
        frames.append(frame)
    panel = audit.reconcile(frames)
    periods = complete_periods(snap_ok, pred_ok)
    coverage = {"session": day.isoformat(), "snapshot": sq, "prediction": pq,
                "schema_errors": bad, "complete_periods": periods,
                "eligible_forecasts": int(panel.reason.isin(["OK", "MISSING_CLOSE"]).sum()),
                "settled_forecasts": int(panel.valid.sum()),
                "close_sources": panel.loc[panel.slot.eq("1530"), "close_source"].value_counts().to_dict(),
                "source_hash": audit.digest(audit.encode({"snapshots": snapshots, "predictions": predictions}))}
    return panel, periods, coverage


def native_prices(frame, symbol, start, end):
    """Exact completed bar closes, as an independent retrospective price proxy."""
    empty = pd.DataFrame(columns=["session", "symbol", "slot", "price"])
    required = ["Open", "High", "Low", "Close", "Volume"]
    if not isinstance(frame.index, pd.DatetimeIndex) or frame.index.tz is None or not set(required).issubset(frame):
        return empty
    x = frame[required].apply(pd.to_numeric, errors="coerce").copy()
    x.index = x.index.tz_convert(IST)
    x = x.loc[~x.index.duplicated(keep=False)]
    valid = (np.isfinite(x).all(axis=1) & x[required[:4]].gt(0).all(axis=1)
             & x.Volume.gt(0) & x.High.ge(x[["Open", "Close", "Low"]].max(axis=1))
             & x.Low.le(x[["Open", "Close"]].min(axis=1)))
    x = x.loc[valid & (x.index.date >= start) & (x.index.date <= end)
              & (x.index.minute % 5 == 0) & (x.index.second == 0)
              & (x.index.microsecond == 0)]
    x = x.between_time("09:20", "15:10")
    return pd.DataFrame({"session": x.index.strftime("%Y-%m-%d"), "symbol": symbol,
                         "slot": x.index.strftime("%H%M"), "price": x.Close.to_numpy()})


def native_archive(store, symbols, start, end, pool):
    manifest = json.loads(audit._download_bytes(store, f"{ARCHIVE}/backfill_manifest.json") or b"{}")
    if manifest.get("history_schema") != SCHEMA:
        return None, {"status": "UNVERIFIED_SCHEMA"}
    folder = _find_remote(store, f"{ARCHIVE}/symbols")
    if not folder:
        return None, {"status": "ARCHIVE_MISSING"}
    directories = {}
    for item in store.list_folder(folder["id"]):
        directories.setdefault(item["name"], []).append(item)
    metadata = {}

    def one(symbol):
        candidates = directories.get(f"symbol={symbol}", [])
        if len(candidates) != 1:
            return symbol, None, None
        files = [f for f in store.list_folder(candidates[0]["id"]) if f["name"] == f"{symbol}.parquet"]
        if len(files) != 1:
            return symbol, None, None
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "native.parquet"
            _download(store, files[0]["id"], path)
            try:
                bars = native_prices(pd.read_parquet(path), symbol, start, end)
            except (KeyError, ValueError, OSError):
                return symbol, None, None
        return symbol, bars, files[0]

    frames = []
    for symbol, bars, item in pool.map(one, sorted(symbols)):
        if bars is not None and not bars.empty:
            frames.append(bars)
            metadata[symbol] = item
    output = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["session", "symbol", "slot", "price"])
    return output, {"status": "CLOSE_PROXY_ONLY", "symbols_requested": len(symbols), "symbols_read": len(metadata),
                    "source_hash": audit.digest(audit.encode(metadata)), "rows": len(output),
                    "provenance": "Merged native OHLCV archive; no per-row provider/live provenance. Not verified fills."}


def run(store, now, *, publish=False, workers=8):
    day = latest_auditable_nse_session(now)
    target = next_trading_day(day)
    if now.astimezone(IST) >= datetime.combine(target, OPEN, IST):
        raise ValueError("OUTSIDE_PUBLICATION_WINDOW")
    raw = audit._download_bytes(store, audit.LATEST)
    latest = json.loads(raw or b"{}")
    roster = audit.authoritative_roster()
    roster_hash = audit.digest(audit.encode(roster))
    root = f"{audit.ROOT}/{day:%Y/%m/%d}"
    if (len(roster) != 500 or latest.get("roster_hash") != roster_hash
            or latest.get("session") != day.isoformat() or latest.get("target") != target.isoformat()
            or latest.get("action") != "NO_TRADE" or latest.get("status") == "DATA_BLOCKED"
            or not latest.get("partition", "").startswith(root + "/")):
        raise ValueError("CURRENT_VERIFIED_REPORT_REQUIRED")
    dates = [day]
    for _ in range(timing.WINDOW - 1):
        dates.append(previous_trading_day(dates[-1]))
    panels, coverage, leaders = {}, {}, set()
    # A stable current panel already passed the full audit, but re-read its source
    # just like every other date so coverage and historical methodology agree.
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for d in reversed(dates):
            ds = d.isoformat()
            panel, periods, info = historical_panel(store, d, roster, pool)
            panels[ds] = panel, periods
            coverage[ds] = info
            names = timing.ranks(panel)
            leaders.update(names.loc[names.period.isin(periods), "symbol"])
            print(f"{ds} complete periods {len(periods)} / 6, eligible forecasts {info['eligible_forecasts']}", flush=True)
        native, native_info = native_archive(store, leaders, dates[-1], day, pool)

    history, days = {}, []
    native_history, native_days, proxy = {}, [], None
    for ds, (panel, periods) in panels.items():
        result, history, days = timing.advance(ds, panel, history, days, periods=periods, coverage=coverage[ds])
        if native is not None:
            proxy, native_history, native_days = timing.advance(ds, panel, native_history, native_days,
                                                               periods=periods, settlement=native.loc[native.session.eq(ds)])
    # Keep reconstructed native-close prices out of the production profile entirely.
    # Diagnose fragmented exact model versions without pooling dissimilar fits.
    support = timing.calibration_support(history)
    source = {"coverage": list(coverage.values()), "native": native_info, "calibration_support": support,
              "native_sensitivity": {k: proxy[k] for k in ["grid", "rotation", "sessions", "rotation_eligible_sessions"]}
              if proxy is not None else None,
              "policy": "historical-timing-replay-v1", "session": day.isoformat(), "target": target.isoformat(),
              "roster_hash": roster_hash, "no_orders": True,
              "usable_history_days": result["usable_history_days"],
              "rotation_eligible_sessions": result["rotation_eligible_sessions"]}
    result["backfill"] = {"policy": source["policy"], "days": len(dates),
                           "usable_history_days": result["usable_history_days"],
                           "rotation_eligible_sessions": result["rotation_eligible_sessions"],
                           "complete_period_counts": {period: sum(period in x["complete_periods"] for x in coverage.values())
                                                      for period, _ in timing.WINDOWS},
                           "native": native_info, "calibration_support": support,
                           "settled_forecasts": sum(x.get("settled_forecasts", 0) for x in coverage.values()),
                           "verified_archive_close_sessions": sum(x.get("close_sources", {}).get("ARCHIVE_BAR", 0) > 0
                                                                  for x in coverage.values())}
    state = {"through": day.isoformat(), "roster_hash": roster_hash,
             "history": {d: audit.records(frame) for d, frame in history.items()}, "days": days}
    payload = gzip.compress(audit.encode(state), compresslevel=3, mtime=0)
    checksum = audit.digest(payload)
    state_path = f"{root}/timing_{checksum}.json.gz"
    result.update(state_path=state_path, state_hash=checksum)
    report = {**latest, "timing": result}
    # Explain the benchmark's shorter sample even when the timing study
    # evaluated 30 days. These are the identical validation gates as build().
    benchmark_coverage = []
    for ds, (panel, _) in panels.items():
        try:
            if "valid" not in panel:
                raise ValueError("NO_SETTLED_FORECASTS")
            audit.validate_benchmark(panel)
        except (ValueError, KeyError) as error:
            status = str(error)
        else:
            status = "OK"
        benchmark_coverage.append({"session": ds, "status": status,
                                   "settled_1130": int((panel.slot.eq("1130") & panel.valid).sum())
                                   if "valid" in panel else 0})
    result["backfill"]["benchmark_coverage"] = benchmark_coverage
    benchmark_history = {}
    current_panel = panels[day.isoformat()][0]
    if latest["status"] in {"BENCHMARK_UNAVAILABLE", "WARMING"} and "close" in current_panel:
        try:
            audit.validate_benchmark(current_panel)
        except ValueError:
            pass
        else:
            # Historical days must have all three benchmark decision/exit slots;
            # no fabricated history rows or retrospective trading decisions.
            for ds, (panel, _) in panels.items():
                if ds == day.isoformat():
                    continue
                try:
                    audit.validate_benchmark(panel)
                except ValueError:
                    continue
                benchmark_history[ds] = audit.records(audit.observations(panel))
            info, benchmark_history = audit.build(day, current_panel, None, benchmark_history)
            # A second repair may add historical dates while the benchmark is
            # warming. Preserve already-published evaluation and never regress
            # the usable-date count if a source file has since disappeared.
            if info["history_days"] >= latest.get("history_days", 0):
                info["evaluation"] = latest.get("evaluation", [])
                panel_bytes = current_panel.to_parquet(index=False)
                source_hash = audit.digest(panel_bytes)
                partition = f"{root}/{source_hash}.parquet"
                history_path = f"{root}/history_{info['calibration_id']}.json"
                report.update(info, partition=partition, source_hash=source_hash, history_path=history_path)
                report.pop("benchmark_error", None)
                if publish:
                    audit.put(store, partition, panel_bytes)
                    audit.put(store, history_path, audit.encode(benchmark_history))
    source["benchmark_status"] = report["status"]
    source["benchmark_history_days"] = report.get("history_days", 0)
    source_bytes = audit.encode({**source, "timing": result})
    # Separate immutable research artifact first, even in non-publishing mode.
    output = f"{root}/history_backfill_{audit.digest(source_bytes)}.json"
    audit.put(store, output, source_bytes)
    if publish:
        if (datetime.now(IST) >= datetime.combine(target, OPEN, IST)
                or audit._download_bytes(store, audit.LATEST) != raw):
            raise ValueError("REPORT_CHANGED_OR_TARGET_OPEN")
        audit.put(store, f"{root}/pre_backfill_{audit.digest(raw)}.json", raw)
        audit.put(store, state_path, payload)
        result["backfill"]["audit_path"] = output
        payload_report = audit.encode(report)
        audit.put(store, f"{root}/report.json", payload_report)
        audit.put(store, f"{audit.ROOT}/settled.json", payload_report)
        audit.put(store, audit.LATEST, payload_report)
    print(json.dumps({"output": output, "published": publish, "status": report["status"],
                      "benchmark_history_days": report.get("history_days", 0),
                      "settled_forecasts": result["backfill"]["settled_forecasts"],
                      "calibration_support": support,
                      "history_days": result["history_days"], "usable_history_days": result["usable_history_days"],
                      "rotation_eligible_sessions": result["rotation_eligible_sessions"],
                      "qualified": len(result["next_profile"]), "rotation": result["rotation"],
                      "native": native_info}, allow_nan=False), flush=True)
    return report


if __name__ == "__main__":
    from persistent_store import GoogleDriveStore
    parser = argparse.ArgumentParser()
    parser.add_argument("--publish", action="store_true")
    parser.add_argument("--workers", type=int, choices=range(1, 13), default=8)
    args = parser.parse_args()
    run(GoogleDriveStore(), datetime.now(IST), publish=args.publish, workers=args.workers)
