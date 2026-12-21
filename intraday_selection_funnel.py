"""Research-only audit of the exact frozen morning eligibility and score gates."""
from __future__ import annotations

import argparse
from collections import Counter
import io
import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import intraday_selection_audit as audit
import intraday_selection_horizon as horizon
import intraday_selection_morning as morning
import intraday_selection_research as archive
import intraday_session_timing as timing

POLICY = "archive-morning-funnel-v1"
ROOT = f"{audit.ROOT}/morning_funnel_research"
LATEST = f"{ROOT}/latest.json"
REFERENCE_HASH = "81df3bfd066f099ab5928a625b2631bc054778acffa791085b73698b62b018b4"
REFERENCE_PATH = f"{morning.ROOT}/{morning.END:%Y/%m/%d}/{REFERENCE_HASH}.json"
CAUSES = ("SOURCE_UNAVAILABLE", *archive.ELIGIBILITY_FAILURES[1:],
          "INSUFFICIENT_CAPITAL", "NOT_SCORED", "NONFINITE_SCORE",
          "COST_HURDLE", "DIRECTION_DISAGREEMENT", "QUALIFIED")
LABEL = horizon.label_name(morning.HOLD)
BINS = [-np.inf, -15, -10, -5, 0, 5, 15, np.inf]
BAND_NAMES = ["<=-15", "(-15,-10]", "(-10,-5]", "(-5,0]", "(0,5]", "(5,15]", ">15"]


def prepare(frame, symbol, dates):
    data = horizon.prepare(frame, symbol, dates, horizons=(morning.HOLD,),
                           eligibility_audit=True)
    # Retain invalid decision rows so missing bars cannot disappear from
    # denominators. Keep the original priced rows for fitting and settlements.
    return data.loc[data.price.notna() | data.slot.isin(morning.DECISIONS)].reset_index(drop=True)


def eligibility_counts(panel, roster):
    decision = panel.loc[panel.slot.isin(morning.DECISIONS)]
    counts = Counter(dict.fromkeys(CAUSES, 0))
    total = len(roster) * len(morning.DECISIONS)
    if decision.duplicated(["slot", "symbol"]).any() or not set(decision.symbol) <= set(roster):
        raise ValueError("FUNNEL_DECISION_GRID_INVALID")
    counts["SOURCE_UNAVAILABLE"] = total - len(decision)
    for code, reason in enumerate(archive.ELIGIBILITY_FAILURES[1:], 1):
        counts[reason] = int(decision.eligibility_failure.eq(code).sum())
    eligible = decision.eligibility_failure.eq(0)
    if not eligible.equals(decision.eligible):
        raise ValueError("FUNNEL_ELIGIBILITY_MISMATCH")
    affordable = decision.price.between(100, timing.CAPITAL * .995)
    counts["INSUFFICIENT_CAPITAL"] = int((eligible & ~affordable).sum())
    ready = decision.loc[eligible & affordable]
    if sum(counts.values()) + len(ready) != total:
        raise ValueError("FUNNEL_ELIGIBILITY_NOT_CONSERVED")
    return counts, ready


def score_counts(counts, ready, scores, candidates):
    if not scores.index.is_unique or not scores.index.isin(ready.index).all():
        raise ValueError("FUNNEL_SCORE_GRID_INVALID")
    counts["NOT_SCORED"] = len(ready) - len(scores)
    finite = np.isfinite(scores[["expected_bps", "probability", "cost_bps", "strength"]]).all(axis=1)
    above = scores.strength.gt(0)
    agree = scores.direction_agrees
    counts["NONFINITE_SCORE"] = int((~finite).sum())
    counts["COST_HURDLE"] = int((finite & ~above).sum())
    counts["DIRECTION_DISAGREEMENT"] = int((finite & above & ~agree).sum())
    counts["QUALIFIED"] = int((finite & above & agree).sum())
    expected = set(map(tuple, scores.loc[finite & above & agree, ["symbol", "slot"]].to_numpy()))
    actual = set(map(tuple, candidates[["symbol", "slot"]].to_numpy()))
    if expected != actual or counts["QUALIFIED"] != len(candidates):
        raise ValueError("FUNNEL_CANDIDATE_MISMATCH")
    return scores.loc[finite]


def diagnostics(panel, scores):
    """Post-decision only. All scored rows, including rejected signals."""
    settled = scores.join(panel[[LABEL]])
    settled = settled.loc[np.isfinite(settled[LABEL])].copy()
    truth = settled[LABEL].gt(0)
    probability = settled.probability
    skill = {"scored": len(scores), "labelled": len(settled),
             "up": int(truth.sum()),
             "brier_sum": float(((probability - truth.astype(float))**2).sum()),
             "signed_hits": int((np.sign(settled.expected_bps) * settled[LABEL] > 0).sum()),
             "direction_agrees": int(scores.direction_agrees.sum()),
             "gross_forecast_bps_sum": float(scores.expected_bps.abs().sum()),
             "cost_bps_sum": float(scores.cost_bps.sum()),
             "ic_sum": 0., "ic_slots": 0, "auc_sum": 0., "auc_slots": 0}
    # Equal-weight valid session/slot statistics, not a pooled-row AUC or
    # significance claim based on highly correlated repeated observations.
    for _, g in settled.groupby("slot"):
        if len(g) < 3:
            continue
        if g.expected_bps.nunique() > 1 and g[LABEL].nunique() > 1:
            ic = g.expected_bps.rank().corr(g[LABEL].rank())
            if np.isfinite(ic):
                skill["ic_sum"] += float(ic)
                skill["ic_slots"] += 1
        target = g[LABEL].gt(0)
        if target.nunique() == 2:
            skill["auc_sum"] += float(roc_auc_score(target, g.probability))
            skill["auc_slots"] += 1

    # Each row is an independent hypothetical trade; net bps are descriptive
    # conditional outcomes, NEVER a portfolio or a proposed threshold.
    ranked = scores.assign(rank=1)
    trades = timing.outcomes(panel, ranked)
    bands = pd.cut(trades.strength, BINS, labels=BAND_NAMES)
    stats = {}
    for name in BAND_NAMES:
        part = trades.loc[bands.eq(name)]
        fills = part.loc[part.result.eq("SIMULATED")]
        stats[name] = {"rows": len(part), "filled": len(fills),
                       "unresolved": int(part.result.eq("UNRESOLVED").sum()),
                       "rejected": int(part.result.eq("REJECTED").sum()),
                       "wins": int(fills.net10.gt(0).sum()),
                       "net_bps_sum": float(fills.bps.sum())}
    return skill, stats


def aggregate(days):
    def total(rows, key):
        return sum(x[key] for x in rows)
    def ratio(a, b):
        return a / b if b else None
    causes = {k: sum(d["causes"][k] for d in days) for k in CAUSES}
    rows = [d["skill"] for d in days]
    skill = {k: total(rows, k) for k in rows[0]} if rows else {}
    if skill:
        skill.update(brier=ratio(skill["brier_sum"], skill["labelled"]),
                     baseline_brier_05=.25 if skill["labelled"] else None,
                     signed_hit_rate=ratio(skill["signed_hits"], skill["labelled"]),
                     mean_abs_forecast_bps=ratio(skill["gross_forecast_bps_sum"], skill["scored"]),
                     mean_cost_bps=ratio(skill["cost_bps_sum"], skill["scored"]),
                     mean_slot_rank_ic=ratio(skill["ic_sum"], skill["ic_slots"]),
                     mean_slot_auc=ratio(skill["auc_sum"], skill["auc_slots"]))
    bands = {}
    for name in BAND_NAMES:
        vals = [d["bands"][name] for d in days]
        if vals:
            r = {k: total(vals, k) for k in vals[0]}
            bands[name] = {**r, "mean_net_bps": ratio(r["net_bps_sum"], r["filled"]),
                           "win_rate": ratio(r["wins"], r["filled"])}
    return {"sessions": len(days), "causes": causes, "skill": skill, "bands": bands}


def replay(data, dates, roster, sources, vix, reference):
    if data.empty or len(dates) != archive.LIQUIDITY_DAYS + archive.TRAIN_DAYS + morning.EVAL_DAYS:
        raise ValueError("FUNNEL_INPUT_WINDOW_INVALID")
    if dates[-1] != morning.END:
        raise ValueError("FUNNEL_CUTOFF_MISMATCH")
    context = horizon.vix_context(data, dates, vix, previous_session=morning.previous_session)
    daily = []
    reference_days = {d["session"]: d for d in reference["daily"]["frozen"]}
    reference_coverage = {d["session"]: d for d in reference["coverage"]}
    mismatches = []
    for i in range(archive.LIQUIDITY_DAYS + archive.TRAIN_DAYS, len(dates)):
        day = dates[i].isoformat()
        observed = []
        panel, candidates = horizon.predict(data, i, horizons=(morning.HOLD,),
                                            decision_slots=morning.DECISIONS,
                                            score_audit=observed.append)
        counts, ready = eligibility_counts(panel, roster)
        scores = pd.concat(observed) if observed else pd.DataFrame(
            columns=["slot", *timing.KEYS, "price", "strength", "expected_bps",
                     "probability", "cost_bps", "direction_agrees"])
        # Numeric columns also need concrete dtypes on the no-model edge case.
        for key in ("strength", "expected_bps", "probability", "cost_bps", "price"):
            scores[key] = scores[key].astype(float)
        scores["direction_agrees"] = scores.direction_agrees.astype(bool)
        finite = score_counts(counts, ready, scores, candidates)
        total = len(roster) * len(morning.DECISIONS)
        if sum(counts.values()) != total:
            raise ValueError("FUNNEL_NOT_CONSERVED")
        if (len(candidates) != reference_coverage[day]["frozen_candidates"]
                or morning.one_position(timing.outcomes(panel, candidates)) != reference_days[day]["one"]):
            mismatches.append(day)
        skill, bands = diagnostics(panel, finite)
        daily.append({"session": day, "causes": dict(counts), "skill": skill, "bands": bands})
        print(day, "eligible", len(ready), "scored", len(scores), "qualified", len(candidates), flush=True)
    changed = sorted(k for k in set(sources) | set(reference["source_hashes"])
                     if sources.get(k) != reference["source_hashes"].get(k))
    cohorts = {"extended": daily[:morning.EXTENDED_DAYS],
               "earlier": daily[morning.EXTENDED_DAYS:morning.EXTENDED_DAYS+morning.pooled.EARLIER_DAYS],
               "recent": daily[morning.EXTENDED_DAYS+morning.pooled.EARLIER_DAYS:]}
    return {"policy": POLICY, "action": "NO_TRADE", "status": "RETROSPECTIVE_DIAGNOSTICS",
            "session": morning.END.isoformat(), "reference_hash": REFERENCE_HASH,
            "roster_hash": audit.digest(audit.encode(roster)), "symbols_read": len(sources),
            "symbols_requested": len(roster), "vix": context, "source_hashes": sources,
            "reference_mismatch_days": mismatches, "changed_sources": changed,
            "all": aggregate(daily), "cohorts": {k: aggregate(v) for k, v in cohorts.items()},
            "daily": daily, "limitations": [
                "First failed gate only; other failures on the same row are not counted.",
                "09:30–10:25 decisions; 09:15 is monitoring only. Same frozen 10-minute recipe.",
                "Cost-band rows are independent hypothetical fills, not strategy P&L.",
                "Slot correlations and AUC are descriptive, not independent-sample inference.",
                "Current roster, revised archive and proxy fills; no actual broker eligibility or live promotion."]}


def run(store, *, workers=6):
    raw = audit._download_bytes(store, REFERENCE_PATH)
    if not raw or audit.digest(raw) != REFERENCE_HASH:
        raise ValueError("FUNNEL_REFERENCE_MISSING_OR_CHANGED")
    reference = json.loads(raw)
    roster = audit.authoritative_roster()
    if (len(roster) != 500 or reference["policy"] != morning.POLICY
            or reference["action"] != "NO_TRADE" or reference["session"] != morning.END.isoformat()
            or reference["roster_hash"] != audit.digest(audit.encode(roster))):
        raise ValueError("FUNNEL_REFERENCE_MISMATCH")
    dates = morning.session_dates()
    data, sources = archive.load_archive(store, roster, dates, workers, prepare_fn=prepare)
    vix = audit._download_bytes(store, horizon.VIX_PATH)
    report = replay(data, dates, roster, sources, pd.read_parquet(io.BytesIO(vix)) if vix else None, reference)
    report["vix_match"] = bool(vix and audit.digest(vix) == reference["vix"]["source_hash"])
    if report["reference_mismatch_days"]:
        report["status"] = "REFERENCE_METRICS_CHANGED"
    elif len(sources) != len(roster) or report["vix"]["available_days"] != len(dates) or not report["vix_match"]:
        report["status"] = "INCOMPLETE_OR_CHANGED_CONTEXT"
    payload = audit.encode(report)
    audit.put(store, f"{ROOT}/{morning.END:%Y/%m/%d}/{audit.digest(payload)}.json", payload)
    audit.put(store, LATEST, payload)
    return report


if __name__ == "__main__":
    from persistent_store import GoogleDriveStore
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, choices=range(1, 13), default=6)
    report = run(GoogleDriveStore(), workers=parser.parse_args().workers)
    print(json.dumps({k: report[k] for k in ("status", "symbols_read", "reference_mismatch_days",
                                           "vix_match", "all", "cohorts")}))
