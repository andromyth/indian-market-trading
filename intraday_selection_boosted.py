"""Retrospective, cost-aware 10-minute morning challenger. No live signal path."""
from __future__ import annotations

import argparse
import io
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score

import intraday_selection_audit as audit
import intraday_selection_funnel as funnel
import intraday_selection_horizon as horizon
import intraday_selection_morning as morning
import intraday_selection_research as archive
import intraday_session_timing as timing

POLICY = "archive-morning-net-hgb-v1"
ROOT = f"{audit.ROOT}/morning_boosted_research"
FEATURES = [*archive.FEATURES, *morning.RELATIVE_FEATURES, *horizon.VIX_FEATURES]
PARAMS = dict(max_iter=40, learning_rate=.06, max_leaf_nodes=7, min_samples_leaf=250,
              l2_regularization=10., early_stopping=False, random_state=0)
TARGETS = ["buy_net", "sell_net"]


def examples(panel):
    """One past session. Both hypothetical sides use the original settlement engine."""
    rows = panel.loc[panel.eligible & panel.price.between(100, timing.CAPITAL * .995)
                     & panel.slot.isin(timing.PERIOD) & panel.slot.ne("0915")].copy()
    keys = rows[["symbol", "slot", "price"]].assign(minutes=morning.HOLD, rank=1)
    for side, target in zip(("BUY", "SELL"), TARGETS):
        trades = timing.outcomes(panel, keys.assign(side=side)).set_index(["symbol", "slot"])
        # A rejected entry leaves the account in cash. Missing prices stay unresolved.
        pnl = trades.net10.mask(trades.result.eq("REJECTED"), 0.)
        rows[target] = pnl.reindex(pd.MultiIndex.from_frame(keys[["symbol", "slot"]])).to_numpy()
    return rows


def predict(history, today, day):
    """Fit on previous sessions only. Expected net rupees include slippage and charges."""
    prior = history.loc[history.day.between(day - archive.TRAIN_DAYS, day - 1)
                        & np.isfinite(history[TARGETS]).all(axis=1)]
    mask = (today.day.eq(day) & today.eligible & today.slot.isin(morning.DECISIONS)
            & today.price.between(100, timing.CAPITAL * .995))
    rows = today.loc[mask, ["symbol", "slot", "price"]].copy()
    if rows.empty or prior.day.nunique() < archive.MIN_TRAIN_DAYS or len(prior) < 2 * PARAMS["min_samples_leaf"]:
        return pd.DataFrame(columns=[*horizon.COLS, "direction_score"])
    X = prior[FEATURES]
    current = today.loc[mask, FEATURES]
    estimates = []
    for target in TARGETS:
        model = HistGradientBoostingRegressor(**PARAMS).fit(X, prior[target])
        estimates.append(model.predict(current))
    buy, sell = estimates
    rows["direction_score"] = buy - sell
    rows["strength"] = np.maximum(buy, sell)
    rows["side"] = np.where(buy > sell, "BUY", "SELL")
    rows["minutes"] = morning.HOLD
    rows["period"] = rows.slot.map(timing.PERIOD)
    rows["model_version"] = POLICY
    return rows


def select(scores, *, peer_check=False):
    if peer_check and not scores.empty:
        # Half the paired net difference isolates the directional component in rupees.
        # Remove the common same-slot move while retaining the round-trip cost.
        scores = scores.copy()
        group = scores.direction_score.groupby(scores.slot)
        common = group.transform("median") / 2
        supported = group.transform("size").ge(morning.MIN_BREADTH)
        relative = scores.strength - np.sign(scores.direction_score) * common
        scores["strength"] = np.minimum(scores.strength, relative).where(supported)
        scores["model_version"] += "-peer"
    valid = (np.isfinite(scores.strength.astype(float)) & scores.strength.gt(0)
             & np.isfinite(scores.direction_score.astype(float)) & scores.direction_score.ne(0))
    chosen = scores.loc[valid].sort_values(["slot", "strength", "symbol"], ascending=[True, False, True]).copy()
    chosen["rank"] = chosen.groupby("slot").cumcount() + 1
    return chosen[horizon.COLS]


def evaluate(history, panel, day, session):
    scores = predict(history, panel, day)
    candidates = select(scores)
    peer = select(scores, peer_check=True)
    one = morning.one_position(timing.outcomes(panel, candidates))
    peer_one = morning.one_position(timing.outcomes(panel, peer))
    # Outcomes only enter diagnostics after ranking and selection.
    label = horizon.label_name(morning.HOLD)
    settled = scores.join(panel[[label]]).dropna(subset=[label])
    ic, auc = [], []
    for _, group in settled.groupby("slot"):
        if len(group) < 3:
            continue
        y, score = group[label], group.direction_score
        if y.nunique() > 1 and score.nunique() > 1:
            ic.append(score.rank().corr(y.rank()))
        if y.gt(0).nunique() == 2:
            auc.append(roc_auc_score(y.gt(0), score))
    return {"session": session, "peer": peer_one, "peer_qualified": len(peer),
            "rotation": one, "scored": len(scores), "labelled": len(settled),
            "qualified": len(candidates), "ic_sum": float(sum(ic)), "ic_slots": len(ic),
            "auc_sum": float(sum(auc)), "auc_slots": len(auc)}


def summarize(days, reference):
    original = [{"session": d["session"], "rotation": d["one"]} for d in reference["daily"]["frozen"]]
    if len(days) != morning.EVAL_DAYS or [d["session"] for d in days] != [d["session"] for d in original]:
        raise ValueError("BOOSTED_DATE_MISMATCH")

    def total(key):
        return sum(d[key] for d in days)

    def mean(key):
        slots = total(key + "_slots")
        return total(key + "_sum") / slots if slots else None

    # All accounts allow only the first candidate. Reuse the existing 30-session gate.
    result = {}
    peer = [{"session": d["session"], "rotation": d["peer"]} for d in days]
    for name, rows in (("frozen", original), ("boosted", days), ("boosted_peer", peer)):
        account = morning.pooled.cohort(rows)
        result[name] = {"net_by_slippage": account["rotation"], "blocks": account["blocks"],
                        "passed": all(b["passed"] for b in account["blocks"])}
    return {"policy": POLICY, "action": "NO_TRADE", "status": "RETROSPECTIVE_ONLY",
            "reference_hash": funnel.REFERENCE_HASH, "session": morning.END.isoformat(),
            "parameters": PARAMS, "features": FEATURES, "sessions": len(days),
            "scored": total("scored"), "labelled": total("labelled"), "qualified": total("qualified"),
            "peer_qualified": total("peer_qualified"),
            "ic_slots": total("ic_slots"), "auc_slots": total("auc_slots"),
            "mean_slot_rank_ic": mean("ic"), "mean_slot_direction_auc": mean("auc"),
            "one_entry": result, "daily": days,
            "limitations": ["Current roster and revised archive. Reused dates and simulated fills.",
                            "Peer screening was added after inspecting the same sample.",
                            "Direction AUC ranks BUY minus SELL net estimates, not probabilities.",
                            "Training includes 10 bps slippage. The 5 bps result only reprices executions."]}


def replay(data, dates, vix, reference):
    context = horizon.vix_context(data, dates, vix, previous_session=morning.previous_session)
    if context["available_days"] != len(dates) or set(data.day) != set(range(len(dates))):
        raise ValueError("BOOSTED_INCOMPLETE_HISTORY")
    history, days = [], []
    for i, panel in data.groupby("day", sort=True):
        session = dates[i].isoformat()
        panel = morning.relative_features(panel.copy())
        if morning.panel_fingerprint(panel, session) != reference["input_window_fingerprints"][session]:
            raise ValueError(f"BOOSTED_INPUT_DRIFT {session}")
        if i < archive.LIQUIDITY_DAYS:
            continue
        if len(history) == archive.TRAIN_DAYS:
            days.append(evaluate(pd.concat(history, ignore_index=True), panel, i, session))
            history.pop(0)
        # Build today's training labels only after the decision.
        history.append(examples(panel)[["day", *FEATURES, *TARGETS]])
    return summarize(days, reference)


def run(store, *, workers=6):
    raw = audit._download_bytes(store, funnel.REFERENCE_PATH)
    if not raw or audit.digest(raw) != funnel.REFERENCE_HASH:
        raise ValueError("BOOSTED_REFERENCE_MISSING_OR_CHANGED")
    reference = json.loads(raw)
    roster = audit.authoritative_roster()
    if len(roster) != 500 or audit.digest(audit.encode(roster)) != reference["roster_hash"]:
        raise ValueError("BOOSTED_ROSTER_MISMATCH")
    vix = audit._download_bytes(store, horizon.VIX_PATH)
    if not vix or audit.digest(vix) != reference["vix"]["source_hash"]:
        raise ValueError("BOOSTED_VIX_MISMATCH")
    dates = morning.session_dates()
    data, sources = archive.load_archive(store, roster, dates, workers, prepare_fn=morning.prepare)
    if set(sources) != set(roster):
        raise ValueError("BOOSTED_INCOMPLETE_ROSTER")
    report = replay(data, dates, pd.read_parquet(io.BytesIO(vix)), reference)
    report["changed_sources"] = sorted(s for s in roster if sources[s] != reference["source_hashes"][s])
    report["symbols_read"] = len(sources)
    report["roster_hash"] = reference["roster_hash"]
    report["vix_hash"] = reference["vix"]["source_hash"]
    payload = audit.encode(report)
    audit.put(store, f"{ROOT}/{morning.END:%Y/%m/%d}/{audit.digest(payload)}.json", payload)
    return report


if __name__ == "__main__":
    from persistent_store import GoogleDriveStore
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, choices=range(1, 13), default=6)
    result = run(GoogleDriveStore(), workers=parser.parse_args().workers)
    print(f"{ROOT}/{morning.END:%Y/%m/%d}/{audit.digest(audit.encode(result))}.json")
    print(json.dumps({k: v for k, v in result.items() if k != "daily"}))
