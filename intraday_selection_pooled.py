"""Isolated calibration experiment; no production or conditional live watchlist writes."""
from __future__ import annotations

import argparse
from datetime import datetime
import io
import json

import numpy as np
import pandas as pd

import intraday_selection_audit as audit
import intraday_selection_research as archive
import intraday_selection_horizon as horizon
import intraday_session_timing as timing
from market_session_guard import IST, latest_auditable_nse_session
from nse_trading_calendar import previous_trading_day

POLICY = "archive-horizon-pooled-v1"
ROOT = f"{audit.ROOT}/pooled_research"
LATEST = f"{ROOT}/latest.json"
EARLIER_DAYS = 60
RECENT_DAYS = horizon.EVAL_DAYS
EVAL_DAYS = EARLIER_DAYS + RECENT_DAYS
MIN_GROUP_DAYS = 12
MIN_SYMBOL_DAYS = 60
MIN_SYMBOLS = 8
MIN_LEADER_FILLS = 10
PARENT = ["period", "side", "model_version", "minutes"]
GROUP = [*PARENT, "regime"]
DAILY = [*GROUP, "date", "mean", "leader", "symbols", "settled",
         "rejected", "unresolved", "leader_filled"]


def session_dates(end):
    dates = horizon.session_dates(end)
    for _ in range(EARLIER_DAYS):
        dates.insert(0, previous_trading_day(dates[0]))
    return dates


def regime(vix):
    # Fixed experimental bands, not fitted to the evaluation returns.
    if vix is None or not np.isfinite(vix) or vix <= 0:
        return None
    return "LOW" if vix < 15 else "MID" if vix < 20 else "HIGH"


def day_regime(panel):
    values = panel.loc[panel.vix_missing.eq(0), "vix_prior_close"].unique()
    return regime(float(values[0])) if len(values) == 1 else None


def training_rows(trades, date, band):
    """One first opportunity per symbol/group/date; keep failed entries visible."""
    if band is None or trades.empty:
        return pd.DataFrame(columns=DAILY)
    rows = trades.sort_values(["slot", "rank", "symbol"]).drop_duplicates(timing.KEYS).copy()
    rows["regime"] = band
    # Rejected entry is cash, not an imaginary next fill. Unresolved is never zero.
    rows["observed"] = np.select(
        [rows.result.eq("SIMULATED"), rows.result.eq("REJECTED")],
        [rows.bps, 0.], default=np.nan)
    valid = rows.result.eq("SIMULATED") & np.isfinite(rows.observed)
    rows["settled"] = valid.astype(int)
    rows["rejected"] = rows.result.eq("REJECTED").astype(int)
    rows["unresolved"] = (~valid & ~rows.result.eq("REJECTED")).astype(int)
    means = rows.groupby(GROUP).agg(mean=("observed", "mean"),
                                    settled=("settled", "sum"), rejected=("rejected", "sum"),
                                    unresolved=("unresolved", "sum"))
    means.loc[means.unresolved.gt(0), "mean"] = np.nan
    # drop_duplicates preserves a missing first leader (groupby.first skips NaN).
    leader = rows.drop_duplicates(GROUP).set_index(GROUP)
    means["leader"] = leader.observed
    means["leader_filled"] = leader.settled
    symbols = rows.loc[valid].groupby(GROUP).symbol.agg(lambda s: tuple(sorted(s.unique())))
    means["symbols"] = [symbols.get(key, ()) for key in means.index]
    means["date"] = date
    return means.reset_index()[DAILY]


def profiles(history, decision_date, *, diagnostics=None):
    """Equal weight per prior *session*, not per correlated stock or five-minute row."""
    if any(d >= decision_date for d in history):
        raise ValueError("NON_CAUSAL_POOLED_HISTORY")
    if not history:
        return []
    frames = [history[d] for d in sorted(history)[-timing.WINDOW:] if not history[d].empty]
    if not frames:
        return []
    data = pd.concat(frames, ignore_index=True)
    if data.empty:
        return []
    if data.duplicated([*PARENT, "date"]).any() or any(data.date.ge(decision_date)):
        raise ValueError("INVALID_POOLED_SESSION_ROWS")
    # Broad parent uses one mean per date (a date belongs to exactly one regime).
    parent = data.groupby(PARENT).agg(mean=("mean", "mean"), unresolved=("unresolved", "sum"))
    out = []
    for key, g in data.groupby(GROUP, sort=True):
        n = g.date.nunique()
        settled = int(g.settled.sum())
        symbols = len({s for names in g.symbols for s in names})
        filled = int(g.leader_filled.sum())
        # Log all support failures, then the parent and economics stages only
        # when reached. Diagnostics never loosen a guard or affect selection.
        reasons = [reason for reason, failed in (
            ("MIN_DATES", n < MIN_GROUP_DAYS),
            ("MIN_SYMBOL_DAYS", settled < MIN_SYMBOL_DAYS),
            ("MIN_SYMBOLS", symbols < MIN_SYMBOLS),
            ("MIN_LEADER_FILLS", filled < MIN_LEADER_FILLS),
            ("UNRESOLVED_GROUP", bool(g.unresolved.sum())),
            ("MISSING_GROUP_MEAN", bool(g["mean"].isna().any())),
            ("MISSING_LEADER", bool(g.leader.isna().any())),
        ) if failed]
        evidence = {**dict(zip(GROUP, key)), "minutes": int(key[3]),
                    "days": int(n), "symbol_days": settled, "symbols": symbols,
                    "leader_fills": filled, "unresolved": int(g.unresolved.sum()),
                    "rejected": int(g.rejected.sum())}
        def record(stage, failures, metrics=None):
            if diagnostics is not None:
                diagnostics.append({**evidence, **(metrics or {}), "stage": stage,
                                    "reasons": failures})
        if reasons:
            record("SUPPORT", reasons)
            continue
        mu = float(g["mean"].mean())
        std = float(g["mean"].std(ddof=1))
        lower = mu - 1.96 * std / np.sqrt(n)
        parent_row = parent.loc[key[:-1]]
        reasons = [reason for reason, failed in (
            ("UNRESOLVED_PARENT", bool(parent_row.unresolved)),
            ("MISSING_PARENT_MEAN", not np.isfinite(parent_row["mean"])),
        ) if failed]
        if reasons:
            record("PARENT", reasons)
            continue
        broad = float(parent_row["mean"])
        score = (n * mu + timing.PRIOR * broad) / (n + timing.PRIOR)
        leader = float(g.leader.mean())
        reasons = [reason for reason, passed in (
            ("NONPOSITIVE_LOWER", lower > 0),
            ("NONPOSITIVE_SHRUNK_SCORE", score > 0),
            ("NONPOSITIVE_FIRST_LEADER", leader > 0),
        ) if not passed]
        metrics = {"mean": mu, "lower": float(lower), "parent_mean": broad,
                   "leader_mean": leader, "score": score}
        record("ECONOMICS" if reasons else "PASSED", reasons,
               {k: round(v, 5) if np.isfinite(v) else None for k, v in metrics.items()})
        if not reasons:
            out.append({**dict(zip(GROUP, key)), "minutes": int(key[3]),
                        "days": int(n), "symbol_days": settled,
                        "symbols": symbols, "leader_fills": filled,
                        **{k: round(v, 5) for k, v in metrics.items()}})
    return sorted(out, key=lambda r: (-r["score"], r["period"], r["minutes"], r["side"], r["regime"]))


def match_profiles(candidates, frozen, band):
    """Expand prior group evidence only onto today's observed qualifying candidates."""
    if not frozen or candidates.empty or band is None:
        return []
    groups = pd.DataFrame([r for r in frozen if r["regime"] == band])
    if groups.empty:
        return []
    keys = candidates[timing.KEYS].drop_duplicates().copy()
    keys["regime"] = band
    return keys.merge(groups, on=GROUP)[timing.KEYS + ["score"]].to_dict("records")


def block_rows(days):
    result = []
    for i in range(0, len(days), horizon.BLOCK_DAYS):
        block = days[i:i+horizon.BLOCK_DAYS]
        stats = timing.totals([r for d in block for r in d["rotation"]["10"]], "net")
        result.append({"start": block[0]["session"], "end": block[-1]["session"],
                       "sessions": len(block), **stats,
                       "passed": bool(len(block) == horizon.BLOCK_DAYS
                                      and stats["trades"] >= horizon.MIN_BLOCK_TRADES
                                      and stats["unresolved"] == 0 and stats["net"] is not None
                                      and stats["net"] > 0)})
    return result


def cohort(days):
    return {"start": days[0]["session"], "end": days[-1]["session"], "sessions": len(days),
            "rotation": {s: timing.totals([r for d in days for r in d["rotation"][s]], "net")
                         for s in ("5", "10")},
            "blocks": block_rows(days), "rotation_symbols": horizon.symbol_summary(days)}


def comparison(baseline, pooled):
    result = {}
    for name, span in [("earlier", slice(0, EARLIER_DAYS)), ("recent", slice(EARLIER_DAYS, None))]:
        result[name] = {"symbol": cohort(baseline[span]), "pooled": cohort(pooled[span])}
    return result


def replay(data, dates, roster, sources, vix=None):
    if data.empty or len(dates) != archive.LIQUIDITY_DAYS + archive.TRAIN_DAYS + timing.WINDOW + EVAL_DAYS:
        raise ValueError("INCOMPLETE_POOLED_INPUT_WINDOW")
    context = horizon.vix_context(data, dates, vix)
    exact, grouped, baseline, pooled, coverage = {}, {}, [], [], []
    start = archive.LIQUIDITY_DAYS + archive.TRAIN_DAYS
    for i in range(start, len(dates)):
        panel, candidates = horizon.predict(data, i)
        day = dates[i].isoformat()
        band = day_regime(panel)
        # Both policies use exactly the same forecasts and simulated outcomes.
        prior = profiles(grouped, day)
        expanded = match_profiles(candidates, prior, band)
        trades = timing.outcomes(panel, candidates)
        if i >= start + timing.WINDOW:
            baseline.append({"session": day, **timing.evaluate(trades, timing.profile(exact))})
            pooled.append({"session": day, **timing.evaluate(trades, expanded)})
            coverage.append({"session": day, "regime": band, "candidates": len(candidates),
                             "opening_eligible_symbols": int((panel.slot.eq("0915") & panel.eligible).sum()),
                             "opening_candidates": int(candidates.slot.eq("0915").sum()),
                             "prior_groups": len(prior),
                             "matching_profiles": len(expanded),
                             "fit_cutoff_at_most": dates[i-1].isoformat()})
        exact = dict(list({**exact, day: timing.training_rows(trades)}.items())[-timing.WINDOW:])
        grouped = dict(list({**grouped, day: training_rows(trades, day, band)}.items())[-timing.WINDOW:])
        print(day, "candidates", len(candidates), "prior groups", len(prior), "matches", len(expanded), flush=True)
    compare = comparison(baseline, pooled)
    blocks_passed = all(b["passed"] for c in compare.values() for b in c["pooled"]["blocks"])
    improvement = all(c["pooled"]["rotation"]["10"]["net"] is not None
                      and c["symbol"]["rotation"]["10"]["net"] is not None
                      and c["pooled"]["rotation"]["10"]["net"] > c["symbol"]["rotation"]["10"]["net"]
                      for c in compare.values())
    complete = (set(sources) == set(roster) and len(coverage) == EVAL_DAYS
                and all(c["opening_eligible_symbols"] > 0 and c["regime"] is not None for c in coverage))
    passed = bool(complete and context["target_prior_close"] is not None
                  and blocks_passed and improvement)
    next_day = horizon.next_trading_day(dates[-1]).isoformat()
    frozen = profiles(grouped, next_day)
    # Even a successful retrospective comparison cannot authorize a live stock.
    return {"policy": POLICY, "source": "ARCHIVED_OHLCV_POOLED", "action": "NO_TRADE",
            "status": "HISTORICAL_GATE_PASSED" if passed else "NO_QUALIFIED_POLICY",
            "session": dates[-1].isoformat(), "target": next_day,
            "roster_hash": audit.digest(audit.encode(roster)),
            "symbols_read": len(sources), "symbols_requested": len(roster), "source_hashes": sources,
            "vix": context, "evaluation_days": len(coverage), "complete_coverage": complete,
            "block_gate_passed": blocks_passed, "both_cohorts_improved": improvement,
            "comparison": compare, "coverage": coverage, "research_groups": frozen,
            "target_regime": regime(context["target_prior_close"]),
            "historical_gate_passed": passed, "conditional_profiles": [],
            "grid": timing.summary(pooled)["grid"],
            "rotation_daily": [{"session": d["session"], "trades": d["rotation"]} for d in pooled],
            "limitations": [
                "Earlier 60 and recent 90 sessions do not overlap; both are retrospective, not an untouched future holdout.",
                "Same fixed horizon Ridge forecasts, prices, fills, costs and single-account rotation as baseline.",
                "Pooled across liquid names, grouped by decision window, side, exact horizon, model recipe and prior VIX regime.",
                "Daily equally weighted uncertainty is descriptive; serial dependence and multiple comparisons remain.",
                "Fixed VIX bands <15, 15–<20, >=20; no stale carry, no low-support regime fallback.",
                "09:15 uses archive first-bar Open proxy; not a verified live quote.",
                "Current roster and revised archive may introduce survivorship and revision bias.",
                "No live serving, orders, broker eligibility or verified fills; prospective holdout required."]}


def frozen_comparison(report, frozen):
    if not frozen or frozen.get("session") != report["session"]:
        return "FROZEN_BASELINE_UNAVAILABLE"
    if (frozen.get("source_hashes") != report["source_hashes"]
            or frozen.get("vix", {}).get("source_hash") != report["vix"]["source_hash"]):
        return "FROZEN_SOURCE_CHANGED"
    return ("MATCH" if frozen.get("rotation") == report["comparison"]["recent"]["symbol"]["rotation"]
            else "FROZEN_BASELINE_MISMATCH")


def run(store, end, *, workers=8):
    roster = audit.authoritative_roster()
    if len(roster) != 500:
        raise ValueError("INVALID_ROSTER")
    dates = session_dates(end)
    data, sources = archive.load_archive(store, roster, dates, workers, prepare_fn=horizon.prepare)
    raw = audit._download_bytes(store, horizon.VIX_PATH)
    report = replay(data, dates, roster, sources, pd.read_parquet(io.BytesIO(raw)) if raw else None)
    report["vix"]["source_hash"] = audit.digest(raw) if raw else None
    baseline = json.loads(audit._download_bytes(store, horizon.LATEST) or b"{}")
    report["frozen_baseline_check"] = frozen_comparison(report, baseline)
    if report["frozen_baseline_check"] == "FROZEN_BASELINE_MISMATCH":
        report["status"] = "BASELINE_MISMATCH"
        report["historical_gate_passed"] = False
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
    result = run(GoogleDriveStore(), latest_auditable_nse_session(datetime.now(IST)), workers=args.workers)
    print(json.dumps({k: result[k] for k in ("status", "symbols_read", "evaluation_days",
                                             "comparison", "frozen_baseline_check")}))
