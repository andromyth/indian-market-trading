"""Frozen archive experiment: explain calibration failures and ablate the probability gate."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import date
import io
import json

import pandas as pd

import intraday_selection_audit as audit
import intraday_selection_horizon as horizon
import intraday_selection_pooled as pooled
import intraday_session_timing as timing

POLICY = "archive-net-diagnostics-v1"
ROOT = f"{audit.ROOT}/net_diagnostics"
LATEST = f"{ROOT}/latest.json"
MORNING = "0930"
METHODS = ("symbol", "pooled", "raw_agreement", "raw_net",
           "pooled_net", "morning_agreement", "morning_net")


def raw_rotation(trades, *, morning=False):
    """Rank by contemporaneous estimated *net* bps, never the realized return."""
    if morning:
        trades = trades.loc[trades.period.eq(MORNING)]
    ranked = trades.sort_values(["slot", "strength", "rank", "minutes", "symbol"],
                               ascending=[True, False, True, True, True])
    return timing.rotate(ranked)


def count_diagnostics(records, stats, by_group):
    """Each record is one group evaluated at one prior-session cutoff."""
    for r in records:
        key = (r["period"], r["side"], r["model_version"], r["minutes"], r["regime"])
        for counts in (stats, by_group.setdefault(key, Counter())):
            counts["ASSESSED"] += 1
            counts["STAGE_" + r["stage"]] += 1
            for reason in r["reasons"]:
                counts["REASON_" + reason] += 1


def diagnostic_report(stats, groups, last):
    return {"total": dict(stats),
            "by_group": [{**dict(zip(pooled.GROUP, k)), **v} for k, v in sorted(groups.items())],
            "latest_groups": last}


def replay(data, dates, roster, sources, vix):
    if data.empty or len(dates) != (pooled.archive.LIQUIDITY_DAYS + pooled.archive.TRAIN_DAYS
                                    + timing.WINDOW + pooled.EVAL_DAYS):
        raise ValueError("INCOMPLETE_NET_DIAGNOSTICS_INPUT")
    context = horizon.vix_context(data, dates, vix)
    exact, grouped, net_grouped = {}, {}, {}
    runs = {m: [] for m in METHODS}
    stats = {m: Counter() for m in ("agreement", "net")}
    groups = {m: {} for m in stats}
    coverage, morning = [], {"agreement": [], "net": []}
    start = pooled.archive.LIQUIDITY_DAYS + pooled.archive.TRAIN_DAYS

    for i in range(start, len(dates)):
        panel, agreement, net = horizon.predict(data, i, include_net_only=True)
        day = dates[i].isoformat()
        band = pooled.day_regime(panel)
        # Same fit/quotes/costs, with and without directional-probability agreement.
        trades = timing.outcomes(panel, agreement)
        net_trades = timing.outcomes(panel, net)
        details, net_details = [], []
        prior = pooled.profiles(grouped, day, diagnostics=details)
        net_prior = pooled.profiles(net_grouped, day, diagnostics=net_details)
        if i >= start + timing.WINDOW:
            for name, rows in (("agreement", details), ("net", net_details)):
                count_diagnostics(rows, stats[name], groups[name])
            symbol_selection = timing.evaluate(trades, timing.profile(exact))
            pooled_selection = timing.evaluate(trades, pooled.match_profiles(agreement, prior, band))
            net_selection = timing.evaluate(net_trades, pooled.match_profiles(net, net_prior, band))
            rotations = {"symbol": symbol_selection["rotation"],
                         "pooled": pooled_selection["rotation"],
                         "raw_agreement": raw_rotation(trades),
                         "raw_net": raw_rotation(net_trades),
                         "pooled_net": net_selection["rotation"],
                         "morning_agreement": raw_rotation(trades, morning=True),
                         "morning_net": raw_rotation(net_trades, morning=True)}
            for method, rotation in rotations.items():
                runs[method].append({"session": day, "rotation": rotation})
            for name, result in (("agreement", pooled_selection), ("net", net_selection)):
                morning[name].append({"session": day, "cells": [
                    r for r in result["cells"] if r["period"] == MORNING and r["method"] == "raw"]})
            coverage.append({"session": day, "regime": band,
                             "agreement_candidates": len(agreement), "net_candidates": len(net),
                             "agreement_groups": len(prior), "net_groups": len(net_prior),
                             "opening_eligible_symbols": int((panel.slot.eq("0915") & panel.eligible).sum())})
        exact[day] = timing.training_rows(trades)
        for h, t in ((grouped, trades), (net_grouped, net_trades)):
            h[day] = pooled.training_rows(t, day, band)
        for h in (exact, grouped, net_grouped):
            if len(h) > timing.WINDOW:
                del h[next(iter(h))]
        print(day, "agreement", len(agreement), "net", len(net),
              "qualified", len(prior), len(net_prior), flush=True)

    compare, morning_grid = {}, {}
    for name, span in (("earlier", slice(0, pooled.EARLIER_DAYS)),
                       ("recent", slice(pooled.EARLIER_DAYS, None))):
        compare[name] = {m: pooled.cohort(rows[span]) for m, rows in runs.items()}
        morning_grid[name] = {}
        for method, days in morning.items():
            cells = [r for d in days[span] for r in d["cells"]]
            morning_grid[name][method] = [
                {"minutes": h, **{s: timing.totals([r for r in cells if r["minutes"] == h], "net" + s)
                                  for s in ("5", "10")}} for h in timing.HORIZONS]
    next_day = horizon.next_trading_day(dates[-1]).isoformat()
    diagnostic = {}
    for name, history in (("agreement", grouped), ("net", net_grouped)):
        latest = []
        pooled.profiles(history, next_day, diagnostics=latest)
        diagnostic[name] = diagnostic_report(stats[name], groups[name], latest)
    complete = (set(roster) == set(sources) and len(coverage) == pooled.EVAL_DAYS
                and context["available_days"] == len(dates)
                and context["target_prior_close"] is not None
                and all(r["regime"] and r["opening_eligible_symbols"] > 0 for r in coverage))
    return {"policy": POLICY, "action": "NO_TRADE", "source": "ARCHIVED_OHLCV_NET_DIAGNOSTICS",
            "status": "RETROSPECTIVE_ONLY", "conditional_profiles": [],
            "session": dates[-1].isoformat(), "target": next_day,
            "roster_hash": audit.digest(audit.encode(roster)), "source_hashes": sources,
            "symbols_read": len(sources), "symbols_requested": len(roster),
            "evaluation_days": len(coverage), "complete_coverage": complete, "vix": context,
            "comparison": compare, "coverage": coverage, "diagnostics": diagnostic,
            "morning_grid": morning_grid,
            "limitations": [
                "Current roster and revised OHLCV; historical exploration, not an untouched future holdout.",
                "Raw policies choose first qualifying time then highest estimated net bps across horizons.",
                "The morning window 09:30–10:30 was identified in previous results; not independent validation.",
                "Both net-only policies remove probability agreement, not the positive net forecast hurdle.",
                "Rejected and unresolved executions retain original accounting. No broker fill verification.",
                "Reason counts can overlap within a stage; group-cutoff counts are not independent trades.",
                "No policy authorized for live use; any promising recipe needs a frozen prospective archive test."]}


def frozen_check(report, frozen):
    if (report["session"] != frozen["session"] or report["source_hashes"] != frozen["source_hashes"]
            or report["vix"]["source_hash"] != frozen["vix"]["source_hash"]):
        return "FROZEN_SOURCE_CHANGED"
    actual = {c: {m: rows[m] for m in ("symbol", "pooled")} for c, rows in report["comparison"].items()}
    return "MATCH" if actual == frozen["comparison"] else "FROZEN_BASELINE_MISMATCH"


def run(store, *, workers=8):
    # Anchor to the actual pooled report instead of implicitly changing the test period.
    raw_frozen = audit._download_bytes(store, pooled.LATEST)
    if not raw_frozen:
        raise ValueError("FROZEN_POOLED_REPORT_MISSING")
    frozen = json.loads(raw_frozen)
    roster = audit.authoritative_roster()
    if (len(roster) != 500 or frozen["policy"] != pooled.POLICY
            or frozen["action"] != "NO_TRADE"
            or frozen["roster_hash"] != audit.digest(audit.encode(roster))):
        raise ValueError("FROZEN_POOLED_REPORT_INVALID")
    end = date.fromisoformat(frozen["session"])
    dates = pooled.session_dates(end)
    data, sources = pooled.archive.load_archive(store, roster, dates, workers, prepare_fn=horizon.prepare)
    raw = audit._download_bytes(store, horizon.VIX_PATH)
    report = replay(data, dates, roster, sources, pd.read_parquet(io.BytesIO(raw)) if raw else None)
    report["vix"]["source_hash"] = audit.digest(raw) if raw else None
    report["frozen_report_hash"] = audit.digest(raw_frozen)
    report["frozen_baseline_check"] = frozen_check(report, frozen)
    if report["frozen_baseline_check"] != "MATCH":
        report["status"] = report["frozen_baseline_check"]
    elif not report["complete_coverage"]:
        report["status"] = "INCOMPLETE_COVERAGE"
    payload = audit.encode(report)
    audit.put(store, f"{ROOT}/{end:%Y/%m/%d}/{audit.digest(payload)}.json", payload)
    old = json.loads(audit._download_bytes(store, LATEST) or b"{}")
    if old.get("session", "") <= end.isoformat():
        audit.put(store, LATEST, payload)
    return report


if __name__ == "__main__":
    from persistent_store import GoogleDriveStore
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, choices=range(1, 13), default=8)
    args = parser.parse_args()
    result = run(GoogleDriveStore(), workers=args.workers)
    print(json.dumps({k: result[k] for k in ("status", "symbols_read", "evaluation_days",
                                             "comparison", "frozen_baseline_check")}))
    print(json.dumps({k: v["total"] for k, v in result["diagnostics"].items()}))
