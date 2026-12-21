"""Separate, retrospective OHLCV walk-forward baseline. Never produces live forecasts."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime
import json
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import intraday_selection_audit as audit
import intraday_session_timing as timing
from backfill_intraday_selection import ARCHIVE, SCHEMA
from drive_all_nse_prediction_compiler import _download, _find_remote
from intraday_symbol_calibration import observations, rank, settle
from market_session_guard import IST, latest_auditable_nse_session
from nse_trading_calendar import previous_trading_day

POLICY = "archive-ridge-session-close-v1"
ROOT = f"{audit.ROOT}/historical_research"
LATEST = f"{ROOT}/latest.json"
LIQUIDITY_DAYS = 20
TRAIN_DAYS = 30
MIN_TRAIN_DAYS = 20
WINDOW = timing.WINDOW
SLOTS = [timing.clock(m) for m in range(560, 931, 5)]
DECISIONS = set(timing.PERIOD) & set(SLOTS)
OHLCV = ["Open", "High", "Low", "Close", "Volume"]
FEATURES = ["gap", "session_return", "r1", "r3", "range", "vwap_distance", "time", "turnover_fraction"]


def session_dates(end):
    days = [end]
    for _ in range(LIQUIDITY_DAYS + TRAIN_DAYS + 2 * WINDOW - 1):
        days.append(previous_trading_day(days[-1]))
    return days[::-1]


# First failed gate, in order. These codes are research diagnostics only.
ELIGIBILITY_FAILURES = ("ELIGIBLE", "CURRENT_BAR_INVALID", "EARLIER_BAR_INVALID",
                        "PRIOR_20_SESSION_HISTORY_INCOMPLETE", "PRIOR_ADTV_BELOW_25CR",
                        "PREVIOUS_CLOSE_MISSING", "PRICE_BELOW_100",
                        "ZERO_CURRENT_VOLUME", "FEATURE_NOT_FINITE")


def prepare(frame, symbol, dates, *, opening_proxy=False, eligibility_audit=False):
    """Exact completed-bar grid. Incomplete future bars cannot disqualify a decision."""
    if not isinstance(frame.index, pd.DatetimeIndex) or frame.index.tz is None or not set(OHLCV) <= set(frame):
        raise ValueError("UNVERIFIED_NATIVE_SCHEMA")
    x = frame[OHLCV].apply(pd.to_numeric, errors="coerce")
    x.index = x.index.tz_convert(IST)
    x = x.loc[~x.index.duplicated(keep=False)]
    index = pd.DatetimeIndex([f"{d} {s[:2]}:{s[2:]}" for d in dates for s in SLOTS], tz=IST)
    op, hi, lo, cl, vol = x.reindex(index).to_numpy(float).reshape(len(dates), len(SLOTS), 5).transpose(2, 0, 1)
    valid = (np.isfinite([op, hi, lo, cl, vol]).all(axis=0) & (lo > 0) & (op > 0) & (cl > 0)
             & (hi >= np.maximum.reduce([op, lo, cl])) & (lo <= np.minimum(op, cl)) & (vol >= 0))
    prefix = np.logical_and.accumulate(valid, axis=1)
    # Prior turnover uses only complete *previous* standard sessions. No future liquidity filter.
    turnover = np.where(valid.all(axis=1), (cl * vol).sum(axis=1), np.nan)
    adtv = pd.Series(turnover).shift(1).rolling(LIQUIDITY_DAYS).mean().to_numpy()[:, None]
    previous = np.r_[np.nan, np.where(valid[:, -1], cl[:, -1], np.nan)[:-1]][:, None]
    cumvol = np.cumsum(np.where(valid, vol, 0), axis=1)
    amount = np.cumsum(np.where(valid, cl * vol, 0), axis=1)
    eligible = prefix & (adtv >= 25e7) & (cl >= 100) & (vol > 0) & (previous > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        one = np.c_[op[:, 0], cl[:, :-1]]
        three = np.c_[np.repeat(op[:, :1], 3, axis=1), cl[:, :-3]]
        features = [op[:, :1] / previous - 1 + np.zeros_like(cl), cl / op[:, :1] - 1,
                    cl / one - 1, cl / three - 1, hi / lo - 1,
                    cl / (amount / cumvol) - 1,
                    np.broadcast_to(np.arange(len(SLOTS)) / (len(SLOTS) - 1), cl.shape),
                    amount / adtv]
        close = np.where(valid[:, -1:] & (vol[:, -1:] > 0), cl[:, -1:], np.nan)
        target = close / cl - 1
    eligible &= np.isfinite(features).all(axis=0)
    price = np.where(valid & (vol > 0), cl, np.nan)
    result = pd.DataFrame({
        "day": np.repeat(np.arange(len(dates), dtype=np.int16), len(SLOTS)),
        "slot": np.tile(SLOTS, len(dates)), "symbol": symbol,
        "price": price.ravel(), "volume": cumvol.ravel(),
        "previous_close": np.where(eligible, previous, np.nan).ravel(),
        "close": np.broadcast_to(close, cl.shape).ravel(),
        "eligible": eligible.ravel(), "label": target.ravel(),
        **{name: np.where(eligible, values, np.nan).ravel().astype("float32")
           for name, values in zip(FEATURES, features)},
    })

    if eligibility_audit:
        # Keep the original eligibility predicate unchanged. Count a mutually
        # exclusive first failure using precisely the same inputs and cutoff.
        reason = np.select(
            [~valid, ~prefix, ~np.isfinite(adtv), adtv < 25e7,
             ~(previous > 0), cl < 100, vol <= 0,
             ~np.isfinite(features).all(axis=0)],
            list(range(1, len(ELIGIBILITY_FAILURES))), default=0).astype("uint8")
        if not np.array_equal(reason == 0, eligible):
            raise ValueError("ELIGIBILITY_AUDIT_DIVERGENCE")
        result["eligibility_failure"] = reason.ravel()

    if not opening_proxy:
        return result
    # Native first bar Open is a retrospective proxy for the 09:15 print.
    # No current candle high/low/close/volume or future completeness enters eligibility.
    opening = op[:, 0]
    before = previous[:, 0]
    open_ok = np.isfinite(opening) & (opening >= 100) & (before > 0) & (adtv[:, 0] >= 25e7)
    with np.errstate(divide="ignore", invalid="ignore"):
        opening_gap = np.where(open_ok, opening / before - 1, np.nan)
    proxy = pd.DataFrame({"day": np.arange(len(dates), dtype=np.int16), "slot": "0915", "symbol": symbol,
                          "price": np.where(np.isfinite(opening) & (opening > 0), opening, np.nan),
                          "eligible": open_ok, "previous_close": before,
                          "gap": opening_gap.astype("float32")})
    if eligibility_audit:
        proxy["eligibility_failure"] = np.uint8(255)  # Opening proxy is not a completed bar.
    # Only the gap is an opening feature; later candle features remain unknown.
    return pd.concat([result, proxy], ignore_index=True).sort_values(["day", "slot"]).reset_index(drop=True)


def predict(data, day):
    """Daily refit; no same-day label, feature scaling or sampling enters the fit."""
    train = data.loc[data.day.between(day - TRAIN_DAYS, day - 1)
                     & data.eligible & data.slot.isin(DECISIONS) & np.isfinite(data.label)]
    today = data.loc[data.day.eq(day)].copy()
    today["p"], today["expected"] = np.nan, np.nan
    fit_days = int(train.day.nunique())
    cutoff = int(train.day.max()) if fit_days else None
    if fit_days >= MIN_TRAIN_DAYS and len(train) >= 200:
        labels = train.label.to_numpy()
        # Two fixed Ridge targets: expected return and linear probability of an up close.
        # Clipping is explicit; this is not an assertion of probability calibration.
        model = make_pipeline(StandardScaler(), Ridge(alpha=100.0))
        model.fit(train[FEATURES], np.column_stack([labels, (labels > 0).astype(float)]))
        mask = today.eligible & today.slot.isin(DECISIONS)
        if mask.any():
            scores = model.predict(today.loc[mask, FEATURES])
            today.loc[mask, "expected"] = scores[:, 0]
            today.loc[mask, "p"] = scores[:, 1].clip(0, 1)
    today["quote"] = np.where(today.price.notna(), "OK", "MISSING")
    today["model_version"] = POLICY  # Same fixed recipe across causal daily refits; never a live model ID.
    today["reason"] = np.where(today.p.notna(), "OK", "NOT_PREDICTED")
    return today, {"training_days": fit_days, "training_rows": len(train), "last_training_day": cutoff}


def replay(data, dates, roster, sources):
    if data.empty:
        raise ValueError("NO_NATIVE_BARS")
    # Thirty prior model sessions, then thirty prior scored sessions for the 30-day evaluation.
    start = LIQUIDITY_DAYS + TRAIN_DAYS
    history, days, benchmark_history, benchmark_days, coverage = {}, [], {}, [], []
    scored = 0
    benchmark_ready = 0
    for i in range(start, len(dates)):
        panel, fit = predict(data, i)
        session = dates[i].isoformat()
        fit["last_training_day"] = dates[fit["last_training_day"]].isoformat() if fit["last_training_day"] is not None else None
        ranks = timing.ranks(panel)
        trades = timing.outcomes(panel, ranks)
        frozen = timing.profile(history)
        evaluation = timing.evaluate(trades, frozen)
        obs = observations(panel)
        # Freeze benchmark names from previous sessions only, with the current
        # eligible universe defined by the previous day's observations.
        prior = benchmark_history.get(dates[i - 1].isoformat())
        if i >= start + WINDOW:
            ready = (len(benchmark_history) == WINDOW and prior is not None
                     and all(not f.empty for f in benchmark_history.values()))
            adjusted, pooled = (rank({d: audit.records(f) for d, f in benchmark_history.items()}, prior)
                                if ready else ([], []))
            previous = {"target": session, "history_days": WINDOW, "shortlist": adjusted,
                        "pooled": pooled, "random": []}
            result = settle(previous, obs, session)
            benchmark_days.append(result)
            benchmark_ready += int(ready)
        label = panel.loc[panel.p.notna() & panel.close.notna()]
        valid_1130 = int(((label.slot == "1130")).sum())
        info = {"session": session, **fit, "forecasts": int(panel.p.notna().sum()),
                "settled_1130": valid_1130, "eligible_1130": len(obs),
                "symbols_scored": int(panel.loc[panel.p.notna(), "symbol"].nunique()),
                "decision_slots": int(panel.loc[panel.p.notna(), "slot"].nunique()),
                "brier": float(np.mean((label.p - (label.label > 0)) ** 2)) if len(label) else None,
                "complete_1130": bool(valid_1130 and panel.loc[panel.slot.eq("1135"), "price"].notna().any()
                                      and panel.loc[panel.slot.eq("1510"), "price"].notna().any())}
        if i >= start + WINDOW:
            days.append({"session": session, **evaluation})
            coverage.append(info)
            scored += info["complete_1130"]
        history = dict(list({**history, session: timing.training_rows(trades)}.items())[-WINDOW:])
        benchmark_history = dict(list({**benchmark_history, session: obs}.items())[-WINDOW:])
        print(session, "training", fit["training_days"], "forecast rows", info["forecasts"], flush=True)
    # Never expose research names as tomorrow's live shortlist.
    summary = timing.summary(days)
    benchmark = {}
    for key in ("adjusted", "pooled", "liquidity"):
        rows = [d[key] for d in benchmark_days]
        # CASH is zero rather than a simulated trade; unresolved totals withheld.
        benchmark[key] = {s: timing.totals(rows, "net" + s) for s in ("5", "10")}
        benchmark[key]["evaluated_sessions"] = len(rows)
    return {"policy": POLICY, "action": "NO_TRADE", "source": "ARCHIVED_OHLCV_RESEARCH",
            "session": dates[-1].isoformat(), "roster_hash": audit.digest(audit.encode(roster)),
            "source_hashes": sources, "symbols_requested": len(roster),
            "symbols_read": len(sources), "evaluation_start": dates[start + WINDOW].isoformat(),
            "benchmark_days": scored, "benchmark_calibrated_sessions": benchmark_ready,
            "benchmark": benchmark, "coverage": coverage,
            "calibration_support": timing.calibration_support(history),
            "status": ("RESEARCH_ONLY" if scored and coverage[-1]["forecasts"] else "INCOMPLETE_ARCHIVE"),
            "limitations": ["Current roster, not historical constituents; survivorship bias possible.",
                            "Merged archive may contain later corrections; not original issuance or live quotes.",
                            "First completed bar 09:20; missing prices unresolved, no 09:15 decision.",
                            "Rotation runs on available decision slots; archive gaps can hide opportunities.",
                            "Fixed ₹25,000 per independent account; estimated fees and proxy closes, not broker fills.",
                            "Prior 30-session recipe refitted daily; research profiles pool refits, never live model versions."],
            **{k: summary[k] for k in ("grid", "sessions", "rotation", "unresolved_details")}}


def load_archive(store, roster, dates, workers, *, prepare_fn=prepare):
    manifest = json.loads(audit._download_bytes(store, f"{ARCHIVE}/backfill_manifest.json") or b"{}")
    if manifest.get("history_schema") != SCHEMA:
        raise ValueError("UNVERIFIED_ARCHIVE_SCHEMA")
    root = _find_remote(store, f"{ARCHIVE}/symbols")
    if not root:
        raise ValueError("ARCHIVE_MISSING")
    directories = {}
    for item in store.list_folder(root["id"]):
        directories.setdefault(item["name"], []).append(item)

    def one(symbol):
        dirs = directories.get(f"symbol={symbol}", [])
        if len(dirs) != 1:
            return symbol, None, None
        files = [f for f in store.list_folder(dirs[0]["id"]) if f["name"] == f"{symbol}.parquet"]
        if len(files) != 1:
            return symbol, None, None
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "native.parquet"
            _download(store, files[0]["id"], path)
            sha = audit.digest(path.read_bytes())
            try:
                frame = prepare_fn(pd.read_parquet(path), symbol, dates)
            except (ValueError, OSError):
                return symbol, None, None
        return symbol, frame, sha

    frames, sources = [], {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for symbol, frame, sha in pool.map(one, roster):
            if frame is not None and frame.price.notna().any():
                frames.append(frame)
                sources[symbol] = sha
    return (pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()), sources


def run(store, end, *, workers=8, refresh=False):
    roster = audit.authoritative_roster()
    if len(roster) != 500:
        raise ValueError("INVALID_ROSTER")
    existing = json.loads(audit._download_bytes(store, LATEST) or b"{}")
    if (not refresh and existing.get("session") == end.isoformat()
            and existing.get("policy") == POLICY and existing.get("status") == "RESEARCH_ONLY"
            and existing.get("roster_hash") == audit.digest(audit.encode(roster))):
        return existing
    dates = session_dates(end)
    data, sources = load_archive(store, roster, dates, workers)
    report = replay(data, dates, roster, sources)
    payload = audit.encode(report)
    path = f"{ROOT}/{end:%Y/%m/%d}/{audit.digest(payload)}.json"
    audit.put(store, path, payload)
    # Never replace a newer research report with a manually requested historical date.
    if existing.get("session", "") <= end.isoformat():
        audit.put(store, LATEST, payload)
    return report


if __name__ == "__main__":
    from persistent_store import GoogleDriveStore
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, choices=range(1, 13), default=8)
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    report = run(GoogleDriveStore(), latest_auditable_nse_session(datetime.now(IST)),
                 workers=args.workers, refresh=args.refresh)
    print(json.dumps({k: report[k] for k in ("session", "status", "symbols_read", "benchmark_days", "rotation")}))
