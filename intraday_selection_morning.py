"""Frozen 10-minute morning rule and one causal relative-feature ablation."""
from __future__ import annotations

import argparse
from datetime import date, timedelta
import io
import json

import numpy as np
import pandas as pd

import intraday_selection_audit as audit
import intraday_selection_horizon as horizon
import intraday_selection_net_diagnostics as netdiag
import intraday_selection_pooled as pooled
import intraday_selection_research as archive
import intraday_session_timing as timing
from nse_trading_calendar import is_nse_trading_day, next_trading_day

POLICY = "archive-frozen-morning-v1"
ROOT = f"{audit.ROOT}/morning_research"
LATEST = f"{ROOT}/latest.json"
END = date(2026, 12, 18)
FROZEN_HASH = "51a42dc2e0f42a9f6870ca61624c9c4f531db51cabc0904cd62a697a7699ee2d"
FROZEN_PATH = f"{netdiag.ROOT}/2026/12/18/{FROZEN_HASH}.json"
EVAL_DAYS = 300
EXTENDED_DAYS = 150
HOLD = 10
DECISIONS = tuple(s for s, period in timing.PERIOD.items()
                  if period == netdiag.MORNING and (s, HOLD) in timing.EXITS)
RELATIVE_VERSION = POLICY + "-relative"
RELATIVE_BASE = ("r1", "r3", "session_return", "turnover_fraction")
RELATIVE_FEATURES = tuple("relative_" + c for c in RELATIVE_BASE) + ("relative_missing",)
MIN_BREADTH = 20
# NSE/CMTR/65587 (2024-12-13): standard 2025 cash-market holiday calendar.
# Diwali Muhurat and weekend special sessions are not full 75-bar sessions.
HOLIDAYS_2025 = frozenset(date.fromisoformat(s) for s in (
    "2025-02-26","2025-03-14","2025-03-31","2025-04-10","2025-04-14",
    "2025-04-18","2025-05-01","2025-08-15","2025-08-27","2025-10-02",
    "2025-10-21","2025-10-22","2025-11-05","2025-12-25"))


def standard_day(day):
    if day.year == 2025:
        return day.weekday() < 5 and day not in HOLIDAYS_2025
    if day.year == 2026:
        return is_nse_trading_day(day)
    raise ValueError("UNVERIFIED_MORNING_CALENDAR_YEAR")


def previous_session(day):
    day -= timedelta(days=1)
    while not standard_day(day):
        day -= timedelta(days=1)
    return day


def session_dates():
    days = [END]
    for _ in range(archive.LIQUIDITY_DAYS + archive.TRAIN_DAYS + EVAL_DAYS - 1):
        days.append(previous_session(days[-1]))
    return days[::-1]


def prepare(frame, symbol, dates):
    # The exact same completed-bar / entry / exit labels; no unused horizon arrays.
    data = horizon.prepare(frame, symbol, dates, horizons=(HOLD,))
    return data.loc[data.price.notna()].reset_index(drop=True)


def relative_features(data):
    """Contemporaneous equal-weight liquid-peer median; never future price or label."""
    eligible = (data.eligible & data.price.between(100, timing.CAPITAL * .995)
                & data.slot.ne("0915"))
    subset = data.loc[eligible, ["day", "slot", *RELATIVE_BASE]]
    group = subset.groupby(["day", "slot"], observed=True, sort=False)
    minima = group["r1"].transform("size")
    medians = group[list(RELATIVE_BASE)].transform("median")
    supported = minima.ge(MIN_BREADTH) & np.isfinite(medians).all(axis=1)
    # Neutral zero and a missing-context indicator preserve the original sample,
    # rather than inventing a peer median or selecting only high-coverage dates.
    data["relative_missing"] = np.float32(1.)
    data.loc[subset.index[supported], "relative_missing"] = np.float32(0.)
    for c in RELATIVE_BASE:
        key = "relative_" + c
        data[key] = np.float32(0.)
        data.loc[subset.index[supported], key] = (
            subset.loc[supported, c] - medians.loc[supported, c]).astype("float32")
    return data


def panel_fingerprint(panel, session):
    # Hash only input-window normalized data, not full parquet bytes or future
    # appended rows. Order and dtype/package versions are part of the fingerprint.
    cols = ["symbol", "slot", "price", "eligible", *archive.FEATURES,
            horizon.label_name(HOLD), *horizon.VIX_FEATURES, *RELATIVE_FEATURES]
    canonical = panel.sort_values(["symbol", "slot"])[cols].reset_index(drop=True)
    hashes = pd.util.hash_pandas_object(canonical, index=False).to_numpy(dtype="<u8")
    return audit.digest(session.encode() + "|".join(cols).encode() + hashes.tobytes())


def one_position(trades):
    # Frozen original independent window/hold cell: one first leader, no hindsight retry.
    ranked = trades.sort_values(["slot", "rank", "symbol"])
    return timing.rotate(ranked.head(1))


def summarize(days):
    # Retain separate one-entry and profit-gated two-entry accounts.
    return {mode: pooled.cohort([{"session": d["session"], "rotation": d[mode]} for d in days])
            for mode in ("one", "rotation")}


def replay(data, dates, roster, sources, vix):
    start = archive.LIQUIDITY_DAYS + archive.TRAIN_DAYS
    if data.empty or len(dates) != start + EVAL_DAYS or dates[-1] != END:
        raise ValueError("MORNING_INPUT_WINDOW_INVALID")
    context = horizon.vix_context(data, dates, vix, previous_session=previous_session)
    relative_features(data)
    variants = {"frozen": [], "relative": []}
    coverage, hashes = [], {}
    for i, d in enumerate(dates):
        day = d.isoformat()
        if i < start:
            hashes[day] = panel_fingerprint(data.loc[data.day.eq(i)], day)
            continue
        panel, base = horizon.predict(data, i, horizons=(HOLD,), decision_slots=DECISIONS)
        hashes[day] = panel_fingerprint(panel, day)
        _, relative = horizon.predict(data, i, horizons=(HOLD,), decision_slots=DECISIONS,
                                      extra_bar_features=RELATIVE_FEATURES, bar_version=RELATIVE_VERSION)
        for name, candidates in (("frozen", base), ("relative", relative)):
            trades = timing.outcomes(panel, candidates)
            variants[name].append({"session": day, "one": one_position(trades),
                                  "rotation": netdiag.raw_rotation(trades)})
        eligible = panel.eligible & panel.slot.isin(DECISIONS) & panel.price.between(100, timing.CAPITAL*.995)
        support = panel.loc[eligible]
        coverage.append({"session": day, "opening_symbols": int((panel.eligible & panel.slot.eq("0915")).sum()),
                         "morning_symbols": int(support.symbol.nunique()),
                         "peer_supported_rows": int(support.relative_missing.eq(0).sum()),
                         "eligible_rows": len(support), "frozen_candidates": len(base),
                         "relative_candidates": len(relative),
                         "vix_available": bool(panel.vix_missing.eq(0).any())})
        print(day, "frozen", len(base), "relative", len(relative),
              "morning symbols", coverage[-1]["morning_symbols"], flush=True)
    slices = {"extended": slice(0, EXTENDED_DAYS),
              "earlier": slice(EXTENDED_DAYS, EXTENDED_DAYS+pooled.EARLIER_DAYS),
              "recent": slice(EXTENDED_DAYS+pooled.EARLIER_DAYS, None)}
    compare = {cohort: {m: summarize(rows[span]) for m, rows in variants.items()}
               for cohort, span in slices.items()}
    complete = (set(sources) == set(roster) and len(coverage) == EVAL_DAYS
                and context["available_days"] == len(dates)
                and all(c["opening_symbols"] > 0 and c["morning_symbols"] > 0
                        and c["vix_available"] for c in coverage))
    gates = {}
    for method in variants:
        gates[method] = {}
        for mode in ("one","rotation"):
            blocks = [b for v in compare.values() for b in v[method][mode]["blocks"]]
            gates[method][mode] = bool(complete and len(blocks) == EVAL_DAYS//horizon.BLOCK_DAYS
                                       and all(b["passed"] for b in blocks))
    return {"policy": POLICY, "source": "ARCHIVED_OHLCV_FROZEN_MORNING", "action": "NO_TRADE",
            "status": "RETROSPECTIVE_ONLY", "conditional_profiles": [],
            "session": END.isoformat(), "target": next_trading_day(END).isoformat(),
            "roster_hash": audit.digest(audit.encode(roster)), "source_hashes": sources,
            "symbols_read": len(sources), "symbols_requested": len(roster),
            "evaluation_days": len(coverage), "complete_coverage": complete, "vix": context,
            "comparison": compare, "historical_gates": gates, "coverage": coverage,
            "input_window_fingerprints": hashes, "fingerprint_pandas": pd.__version__,
            "daily": variants, "limitations": [
                "10-minute 09:30–10:30 candidate selected retrospectively; 09:15 remains the monitoring start.",
                "Extended 150, earlier 60 and recent 90 sessions do not overlap; all are retrospective.",
                "Same causal 30-session Ridge fit, costs, integer sizing and delayed candle-close fills.",
                "Relative features use eligible contemporaneous peers (not a verified NIFTY index feed); "
                "fewer than 20 peers produces zero relative values with an explicit missing flag.",
                "Reference one-entry rule and optional single rotation are independent accounts; never add their P&L.",
                "Current roster, revised archive, market-proxy fills and VIX from prior standard session; no live eligibility.",
                "No production action even if all historical blocks pass; future unseen archive evaluation required."]}


def reference_check(report, reference):
    # Compare the exact originally observed 10-minute cell, not the different
    # multi-horizon raw rotation. A source hash change never proves input equality.
    matches = {}
    for cohort in ("earlier", "recent"):
        original = next(r for r in reference["morning_grid"][cohort]["agreement"] if r["minutes"] == HOLD)
        new = report["comparison"][cohort]["frozen"]["one"]["rotation"]
        matches[cohort] = all(new[s] == original[s] for s in ("5","10"))
    changed = sorted(k for k in set(report["source_hashes"]) | set(reference["source_hashes"])
                     if report["source_hashes"].get(k) != reference["source_hashes"].get(k))
    vix_match = report["vix"]["source_hash"] == reference["vix"]["source_hash"]
    return {"metrics_match": matches, "changed_source_count": len(changed), "changed_sources": changed,
            "vix_match": vix_match,
            "status": ("METRICS_CHANGED" if not all(matches.values()) else
                       "METRICS_MATCH_SOURCE_CHANGED" if changed or not vix_match else "MATCH")}


def run(store, *, workers=8):
    reference_raw = audit._download_bytes(store, FROZEN_PATH)
    if not reference_raw or audit.digest(reference_raw) != FROZEN_HASH:
        raise ValueError("FROZEN_NET_DIAGNOSTICS_MISSING_OR_CHANGED")
    reference = json.loads(reference_raw)
    roster = audit.authoritative_roster()
    if (len(roster) != 500 or reference["session"] != END.isoformat()
            or reference["policy"] != netdiag.POLICY or reference["action"] != "NO_TRADE"
            or reference["roster_hash"] != audit.digest(audit.encode(roster))):
        raise ValueError("FROZEN_NET_DIAGNOSTICS_MISMATCH")
    dates = session_dates()
    data, sources = archive.load_archive(store, roster, dates, workers, prepare_fn=prepare)
    raw = audit._download_bytes(store, horizon.VIX_PATH)
    report = replay(data, dates, roster, sources, pd.read_parquet(io.BytesIO(raw)) if raw else None)
    report["vix"]["source_hash"] = audit.digest(raw) if raw else None
    report["reference_hash"] = FROZEN_HASH
    report["reference_check"] = reference_check(report, reference)
    if report["reference_check"]["status"] == "METRICS_CHANGED":
        report["status"] = "REFERENCE_METRICS_CHANGED"
    elif not report["complete_coverage"]:
        report["status"] = "INCOMPLETE_COVERAGE"
    payload = audit.encode(report)
    audit.put(store, f"{ROOT}/{END:%Y/%m/%d}/{audit.digest(payload)}.json", payload)
    audit.put(store, LATEST, payload)
    return report


if __name__ == "__main__":
    from persistent_store import GoogleDriveStore
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, choices=range(1, 13), default=6)
    result = run(GoogleDriveStore(), workers=parser.parse_args().workers)
    print(json.dumps({k: result[k] for k in ("status", "symbols_read", "evaluation_days",
                                            "complete_coverage", "reference_check", "historical_gates")}))
    print(json.dumps({c: {m: {mode: row["rotation"] for mode,row in v.items()}
                          for m,v in cohort.items()} for c,cohort in result["comparison"].items()}))
