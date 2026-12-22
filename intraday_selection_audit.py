"""After-hours audit of the pinned NSE roster. No changes to serving or trading."""
from __future__ import annotations

import gzip
import hashlib
import io
import json
import tempfile
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

import intraday_session_timing as timing
from intraday_symbol_calibration import POLICY, WINDOW, matched_control, observations, rank, settle
from market_session_guard import IST, OPEN, latest_auditable_nse_session
from nse_trading_calendar import next_trading_day, previous_trading_day
from prediction_universe import PREDICTIONS_ROOT, SNAPSHOT_ROOT, _download_bytes, authoritative_roster

ROOT = "production_data/intraday_selection"
LATEST = f"{ROOT}/latest.json"
ARCHIVE_CLOSE_SOURCE = "NSE_5M_ARCHIVE_REPAIR"
COLS = ["prediction_status", "trained_for_symbol", "data_limited", "decision_bar_ist",
        "target_timestamp", "prediction_horizon", "model_version", "model_serving_mode",
        "reference_price_source", "reference_price", "probability_up_session_close",
        "expected_return_session_close", "actual_quote_status", "forecast_key",
        "error", "history_input_mode", "model_serving_reason"]


def encode(obj):
    return json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def digest(payload):
    return hashlib.sha256(payload).hexdigest()


def slots(day):
    return [datetime.combine(day, OPEN, IST) + timedelta(minutes=i * 5) for i in range(76)]


def stamp(values):
    return pd.to_datetime(values, utc=True, errors="coerce", format="mixed")


def aligned(frame, roster, key, slot):
    rows = frame.loc[frame.exchange.eq("NSE") & frame.symbol.isin(roster)]
    if rows.symbol.duplicated().any() or not stamp(rows[key]).eq(slot).all():
        raise ValueError(f"DUPLICATE_OR_WRONG_SLOT {key} {slot:%H%M}")
    return rows.set_index("symbol").reindex(roster)


def audit_slot(slot, roster, snapshot, prediction, on_time=True):
    s = aligned(snapshot, roster, "cycle_minute_ist", slot)
    observed = stamp(s.quote_observed_at_ist)
    fresh = observed.ge(slot) & observed.lt(slot + timedelta(minutes=5))
    price = pd.to_numeric(s.actual_observed_price, errors="coerce")
    repair = s.get("quote_source", pd.Series("", index=s.index)).eq(ARCHIVE_CLOSE_SOURCE).fillna(False)
    usable = fresh & ~repair & s.quote_status.eq("PASS") & price.gt(0) & np.isfinite(price)
    out = pd.DataFrame({"slot": slot.strftime("%H%M"), "price": price.where(usable),
                        "volume": pd.to_numeric(s.day_volume, errors="coerce")}, index=s.index)
    out["previous_close"] = pd.to_numeric(s.get("previous_close", np.nan), errors="coerce")
    out["quote"] = np.select([s.quote_status.isna(), repair, ~fresh, ~usable],
                             ["MISSING", "LATE_OR_REPAIRED", "STALE", "INVALID"], "OK")
    out["quote_error"] = s.get("quote_error", pd.Series(pd.NA, index=s.index))
    if prediction is None:
        return out.reset_index()
    # A whole slot can be warming up and omit model-only fields.
    p = aligned(prediction, roster, "snapshot_minute_ist", slot).reindex(columns=COLS)
    out["p"] = pd.to_numeric(p.probability_up_session_close, errors="coerce")
    out["expected"] = pd.to_numeric(p.expected_return_session_close, errors="coerce")
    out["model_version"] = p.model_version
    out["mode"] = p.model_serving_mode
    out["serving_reason"] = p.model_serving_reason
    out["trained"] = p.trained_for_symbol.eq(True)
    out["forecast_key"] = p.forecast_key
    out["prediction_status"] = p.prediction_status
    out["history_input_mode"] = p.history_input_mode
    out["prediction_error"] = p.error
    target = slot.replace(hour=15, minute=30)
    valid_time = (stamp(p.decision_bar_ist).eq(slot) & stamp(p.target_timestamp).eq(target)
                  & p.prediction_horizon.eq("session_close"))
    version = stamp(p.model_version.astype("string").str.extract(r"__v(\d{4}-\d{2}-\d{2})(?:-[0-9a-fA-F]{7,40})?__", expand=False))
    age = (pd.Timestamp(slot.date(), tz="UTC") - version).dt.days
    checks = [
        (p.prediction_status.isna(), "MISSING_PREDICTION"),
        (~usable, "BAD_QUOTE"),
        (pd.Series(not on_time, index=s.index), "LATE_OR_REPAIRED"),
        (~p.prediction_status.eq("PREDICTED"), "NOT_PREDICTED"),
        (~out.trained | ~p.data_limited.eq(False), "UNTRAINED_OR_LIMITED"),
        (~p.reference_price_source.eq("ACTUAL_MARKET_VALUE"), "CHAINED"),
        (~p.actual_quote_status.eq("PASS") | ~p.reference_price.eq(price), "REFERENCE_MISMATCH"),
        (~valid_time | p.forecast_key.isna(), "WRONG_TARGET_OR_BAR"),
        (~age.between(0, 30), "UNKNOWN_OR_STALE_MODEL"),
        (~out.p.between(0, 1) | ~np.isfinite(out.expected), "BAD_SCORE"),
    ]
    out["reason"] = np.select([x.fillna(True).astype(bool) for x, _ in checks],
                              [reason for _, reason in checks], "OK")
    return out.reset_index()


def verified_archive_close(slot, roster, snapshot, manifest, snapshot_bytes):
    """Exact archive bar as an outcome label only; never an executable quote."""
    if (slot.strftime("%H%M") != "1530" or not isinstance(manifest, dict)
            or manifest.get("status") != "STORED"
            or manifest.get("snapshot_persisted") is not True
            or manifest.get("archive_repair") is not True
            or manifest.get("source") != ARCHIVE_CLOSE_SOURCE
            or manifest.get("assembly_mode") != "ARCHIVE_REPAIR"
            or stamp(manifest.get("cycle_minute_ist")) != slot
            or manifest.get("snapshot_sha256") != digest(snapshot_bytes)
            or manifest.get("row_count") != len(snapshot)
            or manifest.get("expected_symbol_count") != len(roster)):
        return pd.Series(dtype=float)
    required = {"quote_source", "quote_timestamp_basis", "quote_freshness_status",
                "quote_observed_at_utc", "quote_observed_at_ist", "quote_status",
                "actual_observed_price"}
    if not required.issubset(snapshot):
        return pd.Series(dtype=float)
    s = aligned(snapshot, roster, "cycle_minute_ist", slot)
    price = pd.to_numeric(s.actual_observed_price, errors="coerce")
    eligible = (s.quote_source.eq(ARCHIVE_CLOSE_SOURCE)
                & s.quote_timestamp_basis.eq("exchange_5m_bar_close_from_archive")
                & s.quote_freshness_status.eq("ARCHIVE_CRON_REPAIR")
                & stamp(s.quote_observed_at_ist).eq(slot)
                & stamp(s.quote_observed_at_utc).eq(slot)
                & s.quote_status.eq("PASS") & price.gt(0) & np.isfinite(price))
    return price.where(eligible).dropna()


def attach_close_label(frame, slot, roster, snapshot, manifest, snapshot_bytes):
    labels = verified_archive_close(slot, roster, snapshot, manifest, snapshot_bytes)
    if not labels.empty:
        frame["archived_close"] = frame.symbol.map(labels)
    return frame


def reconcile(frames):
    panel = pd.concat(frames, ignore_index=True)
    close = panel.slot.eq("1530")
    closing = panel.loc[close].set_index("symbol")
    live = closing.price
    archive = closing.get("archived_close", pd.Series(np.nan, index=closing.index))
    labels = live.combine_first(archive)
    sources = pd.Series(np.select([live.notna(), archive.notna()],
                                 ["LIVE_QUOTE", "ARCHIVE_BAR"], "MISSING"), index=closing.index)
    panel["close"] = panel.symbol.map(labels)
    panel["close_source"] = panel.symbol.map(sources).fillna("MISSING")
    panel.loc[panel.reason.eq("OK") & panel.close.isna(), "reason"] = "MISSING_CLOSE"
    panel["valid"] = panel.reason.eq("OK")
    if panel.loc[panel.reason.isin(["OK", "MISSING_CLOSE"]), "forecast_key"].duplicated().any():
        raise ValueError("DUPLICATE_FORECAST")
    return panel


def diagnostics(panel):
    forecast = panel.loc[panel.slot.ne("1530")]
    by = forecast.assign(stale=forecast.quote.eq("STALE"), missing=forecast.price.isna(),
                         eligible=forecast.valid, trained=forecast.trained.eq(True),
                         repaired=forecast.reason.eq("LATE_OR_REPAIRED"))
    coverage = by.groupby("symbol")[["trained", "eligible", "missing", "stale", "repaired"]].sum()
    coverage["close_available"] = by.groupby("symbol").close.first().notna()
    valid = forecast.loc[forecast.valid].copy()
    valid["up"] = valid.close.gt(valid.price).astype(int)
    valid["band"] = (valid.p * 20).astype(int).clip(upper=19) * 5
    valid["period"] = valid.slot.str[:2] + ":00"
    bins = valid.groupby(["period", "band"]).agg(
        forecasts=("p", "size"), predicted=("p", "mean"), observed=("up", "mean"))
    close_sources = panel.loc[panel.slot.eq("1530"), "close_source"].value_counts().to_dict() if "close_source" in panel else {}
    # Preserve the original serving/collector reasons rather than guessing
    # which feature prerequisite failed. Older panels lack these columns.
    failures = forecast.loc[~forecast.valid].copy()
    detail_cols = ["prediction_status", "history_input_mode", "prediction_error", "quote_error"]
    details = []
    if set(detail_cols).issubset(failures):
        details = records(failures.groupby(["symbol", "reason", *detail_cols], dropna=False)
                          .size().rename("rows").reset_index())
    return {"coverage": coverage.reset_index().to_dict("records"),
            "failure_details": details,
            "forecast_rows": len(forecast),
            "baseline_brier": 0.25 if len(valid) else None,
            "settled_forecasts": len(valid),
            "close_sources": close_sources,
            "reasons": forecast.reason.value_counts().to_dict(),
            "modes": sorted(forecast["mode"].dropna().unique()),
            "serving_reasons": sorted(forecast.serving_reason.dropna().unique()) if "serving_reason" in forecast else [],
            "models": sorted(forecast.loc[forecast.reason.isin(["OK", "MISSING_CLOSE"]), "model_version"].unique()),
            "brier": float(((valid.p - valid.up) ** 2).mean()) if len(valid) else None,
            "reliability": bins.reset_index().round(5).to_dict("records")}


def inventory(store, day):
    from drive_all_nse_prediction_compiler import _find_remote

    results, missing = {}, []
    for root, prefix, times in [(SNAPSHOT_ROOT, "snapshot", slots(day)),
                                (PREDICTIONS_ROOT, "predictions", slots(day)[:-1])]:
        month = _find_remote(store, f"{root}/{day:%Y/%m}")
        folders = [f for f in store.list_folder(month["id"])
                   if f["name"] == f"{day:%d}" and f.get("mimeType") == "application/vnd.google-apps.folder"] if month else []
        files = list({f["id"]: f for folder in folders for f in store.list_folder(folder["id"])}.values())
        if prefix == "snapshot":
            name = f"manifest_{day:%Y%m%d}_1530.json"
            matches = [f for f in files if f["name"] == name]
            if len(matches) == 1:
                results[name] = matches[0]
        for t in times:
            name = f"{prefix}_{t:%Y%m%d_%H%M}.parquet"
            matches = [f for f in files if f["name"] == name]
            if len(matches) != 1:
                missing.append(f"{'DUPLICATE' if matches else 'MISSING'} {name}")
            else:
                results[name] = matches[0]
    if missing:
        raise ValueError(f"{len(missing)} SLOT_ERRORS " + ", ".join(missing[:4]))
    return results


def read_panel(store, day, roster, files, *, compact=False):
    from drive_all_nse_prediction_compiler import _download

    frames = []
    with tempfile.TemporaryDirectory() as tmp:
        def read(item):
            path = Path(tmp) / item["name"]
            _download(store, item["id"], path)
            return pd.read_parquet(path)

        for t in slots(day):
            if compact and t.strftime("%H%M") not in {"1130", "1135", "1510", "1530"}:
                continue
            snap = files[f"snapshot_{t:%Y%m%d_%H%M}.parquet"]
            pred = files.get(f"predictions_{t:%Y%m%d_%H%M}.parquet")
            # Drive availability is a conservative issuance proxy. Late uploads cannot
            # enter the research set, including forecasts rebuilt after the close.
            if compact and t.strftime("%H%M") != "1130":
                pred = None
            timely = all(t <= stamp(item.get("modifiedTime")) < t + timedelta(minutes=5)
                         for item in (snap, pred) if item)
            snapshot = read(snap)
            frame = audit_slot(t, roster, snapshot, read(pred) if pred else None, timely)
            if not t <= stamp(snap.get("modifiedTime")) < t + timedelta(minutes=5):
                frame["price"] = np.nan
                frame["quote"] = "LATE_OR_REPAIRED"
            if t.strftime("%H%M") == "1530":
                manifest_item = files.get(f"manifest_{t:%Y%m%d_%H%M}.json")
                if manifest_item and stamp(snap.get("modifiedTime")) >= t and stamp(manifest_item.get("modifiedTime")) >= t:
                    path = Path(tmp) / manifest_item["name"]
                    _download(store, manifest_item["id"], path)
                    try:
                        manifest = json.loads(path.read_bytes())
                    except ValueError:
                        manifest = {}
                    attach_close_label(frame, t, roster, snapshot, manifest,
                                       (Path(tmp) / snap["name"]).read_bytes())
            frames.append(frame)
    return reconcile(frames)


def put(store, path, data):
    with tempfile.TemporaryDirectory() as tmp:
        file = Path(tmp) / Path(path).name
        file.write_bytes(data)
        mime = "application/json" if path.endswith(".json") else "application/octet-stream"
        store.upload_or_update(file, path, mime_type=mime)
    if _download_bytes(store, path) != data:
        raise IOError(f"READBACK_FAILED {path}")


def validate_panel(panel):
    if not panel.valid.any():
        raise ValueError("NO_SETTLED_FORECASTS")


def validate_benchmark(panel):
    validate_panel(panel)
    if not panel.loc[panel.slot.eq("1130"), "valid"].any():
        raise ValueError("NO_VALID_DECISION_ROWS")
    for slot in ("1135", "1510"):
        if panel.loc[panel.slot.eq(slot), "price"].isna().all():
            raise ValueError(f"NO_VALID_QUOTES {slot}")


def records(frame):
    return json.loads(frame.to_json(orient="records", double_precision=12))


def bootstrap(store, day, roster):
    """Cold start only. Require an unbroken window, never cherry-pick available dates."""
    history = {}
    for _ in range(WINDOW - 1):
        day = previous_trading_day(day)
        try:
            files = inventory(store, day)
            panel = read_panel(store, day, roster, files, compact=True)
            validate_benchmark(panel)
        except (ValueError, KeyError) as error:
            print(f"History stops at {day} · {str(error)[:120]}")
            break
        history[day.isoformat()] = records(observations(panel))
    return history


def build(day, panel, previous, history):
    validate_benchmark(panel)
    info = diagnostics(panel)
    today = observations(panel)
    session = day.isoformat()
    outcome = settle(previous, today, session)
    history = {**history, session: records(today)}
    cutoff = day
    for _ in range(WINDOW - 1):
        cutoff = previous_trading_day(cutoff)
    history = {d: history[d] for d in sorted(history) if cutoff.isoformat() <= d <= session}
    chosen, pooled = rank(history, today)
    evaluation = previous["evaluation"] if previous else []
    if outcome:
        evaluation = [*evaluation, outcome]
    return {**info, "history_days": len(history), "evaluation": evaluation[-250:],
            "shortlist": chosen, "pooled": pooled, "random": matched_control(today, chosen, session),
            "opportunities": len(today),
            "unresolved": int(today.net10.isna().sum()),
            "status": "WARMING" if len(history) < WINDOW else "WATCH_ONLY" if chosen else "NO_SELECTION",
            "calibration_id": digest(encode(history))}, history


def timing_state(store, day, previous, roster_hash):
    """Re-use complete audited partitions. Compact 11:30 history cannot seed other times."""
    saved = (previous or {}).get("timing", {})
    if saved.get("version") == timing.VERSION:
        payload = _download_bytes(store, saved["state_path"])
        if not payload or digest(payload) != saved["state_hash"]:
            raise IOError("TIMING_CHECKSUM_FAILED")
        state = json.loads(gzip.decompress(payload))
        if state["through"] != previous["session"] or state["roster_hash"] != roster_hash:
            raise IOError("TIMING_SESSION_MISMATCH")
        return {d: pd.DataFrame(rows, columns=timing.KEYS + ["bps"])
                for d, rows in state["history"].items()}, state["days"]
    history = {}
    for _ in range(WINDOW - 1):
        day = previous_trading_day(day)
        root = f"{ROOT}/{day:%Y/%m/%d}"
        report = json.loads(_download_bytes(store, f"{root}/report.json") or b"{}")
        if (report.get("session") != day.isoformat() or report.get("roster_hash") != roster_hash
                or report.get("action") != "NO_TRADE" or not report.get("partition", "").startswith(root + "/")):
            break
        data = _download_bytes(store, report["partition"])
        if not data:
            break
        panel = pd.read_parquet(io.BytesIO(data))
        if "previous_close" not in panel:
            panel["previous_close"] = np.nan
        if set(panel.slot) != {s.strftime("%H%M") for s in slots(day)}:
            break
        history[day.isoformat()] = timing.training_rows(timing.outcomes(panel, timing.ranks(panel)))
    return dict(sorted(history.items())), []


def timing_report(store, day, previous, roster_hash, panel):
    history, days = timing_state(store, day, previous, roster_hash)
    report, history, days = timing.advance(day.isoformat(), panel, history, days)
    state = {"through": day.isoformat(), "roster_hash": roster_hash,
             "history": {d: records(frame) for d, frame in history.items()}, "days": days}
    payload = gzip.compress(encode(state), compresslevel=3, mtime=0)
    checksum = digest(payload)
    path = f"{ROOT}/{day:%Y/%m/%d}/timing_{checksum}.json.gz"
    put(store, path, payload)
    return {**report, "state_path": path, "state_hash": checksum}


def publish(store, now, *, recovered_session=None):
    day = latest_auditable_nse_session(now)
    session = day.isoformat()
    target = next_trading_day(day)
    if now.astimezone(IST) >= datetime.combine(target, OPEN, IST):
        return "OUTSIDE_PUBLICATION_WINDOW"
    roster = authoritative_roster()
    base = {"session": session, "target": target.isoformat(), "policy": POLICY,
            "roster_hash": digest(encode(roster)), "action": "NO_TRADE",
            "permissions": "UNVERIFIED", "shortlist": []}
    root = f"{ROOT}/{day:%Y/%m/%d}"
    latest = json.loads(_download_bytes(store, LATEST) or b"{}")
    if recovered_session is not None and (
            recovered_session != session or latest.get("session") != session
            or latest.get("status") != "DATA_BLOCKED"):
        return "NO_BLOCKED_SESSION_TO_RETRY"
    if latest.get("session", "") > session:
        return "NEWER_REPORT_EXISTS"
    if latest.get("session") == session and latest["status"] != "DATA_BLOCKED":
        return latest["status"]
    previous = None
    history = {}
    if latest.get("status") == "DATA_BLOCKED":
        latest = json.loads(_download_bytes(store, f"{ROOT}/settled.json") or b"{}")
    if (latest.get("session") == previous_trading_day(day).isoformat()
            and latest.get("policy") == POLICY and latest.get("roster_hash") == base["roster_hash"]):
        previous = latest
        cached = _download_bytes(store, previous["history_path"])
        if not cached or digest(cached) != previous["calibration_id"]:
            raise IOError("HISTORY_CHECKSUM_FAILED")
        history = json.loads(cached)
    panel = None
    try:
        if len(roster) != 500:
            raise ValueError("ROSTER_MISMATCH")
        files = inventory(store, day)
        source = digest(encode(files))
        panel = read_panel(store, day, roster, files)
        try:
            validate_benchmark(panel)
        except ValueError as error:
            # Intraday holding periods have their own exits. An unverified close
            # is never a label, and an absent control is never a zero-return day.
            if not (panel.slot.isin(timing.PERIOD) & panel.reason.isin(["OK", "MISSING_CLOSE"])).any():
                raise
            history = {}
            info = {**diagnostics(panel), "history_days": 0, "evaluation": [], "shortlist": [],
                    "pooled": [], "random": [], "opportunities": 0, "unresolved": 0,
                    "status": "BENCHMARK_UNAVAILABLE", "benchmark_error": str(error),
                    "calibration_id": digest(encode(history))}
        else:
            if previous is None:
                history = bootstrap(store, day, roster)
            info, history = build(day, panel, previous, history)
        partition = f"{root}/{source}.parquet"
        put(store, partition, panel.to_parquet(index=False))
    except (ValueError, KeyError) as error:
        report = {**base, "status": "DATA_BLOCKED", "reason": str(error)[:300]}
        if panel is not None:
            report.update(diagnostics(panel))
        put(store, f"{root}/blocked.json", encode(report))
    else:
        info["timing"] = timing_report(store, day, previous, base["roster_hash"], panel)
        history_path = f"{root}/history_{info['calibration_id']}.json"
        put(store, history_path, encode(history))
        report = {**base, **info, "partition": partition, "source_hash": source,
                  "history_path": history_path,
                  "cutoff": max(f["modifiedTime"] for f in files.values())}
        put(store, f"{root}/report.json", encode(report))
        put(store, f"{ROOT}/settled.json", encode(report))
    put(store, LATEST, encode(report))
    return report["status"]


if __name__ == "__main__":
    from persistent_store import GoogleDriveStore

    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--recovered-session", help="Retry only a matching DATA_BLOCKED report (YYYY-MM-DD)")
    status = publish(GoogleDriveStore(), datetime.now(IST), recovered_session=parser.parse_args().recovered_session)
    print(f"After-hours selection {status} · NO_TRADE")
    if status in ("DATA_BLOCKED", "BENCHMARK_UNAVAILABLE"):
        print("::warning::Incomplete selection data. See the Selection view.")
