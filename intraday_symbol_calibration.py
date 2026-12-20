"""Research only. One decision per day, separate from the session-close label."""
from __future__ import annotations

import random

import numpy as np
import pandas as pd

CAPITAL = 25_000
WINDOW = 30
MIN_DAYS = 10
PRIOR = 20
LIMIT = 5
POLICY = "v1-1130-1135-1510"
KEYS = ["model_version", "side", "bin"]


def charges(buy, sell):
    # Estimated ProZero charges from the frozen experiment. No subscription.
    return .00025 * sell + .00003 * buy + 1.18 * (.0000317 * (buy + sell) + .02)


def observations(panel):
    """The opportunity is defined before seeing the entry, exit or close."""
    sample = panel.loc[panel.slot.eq("1130") & panel.reason.isin(["OK", "MISSING_CLOSE"])].copy()
    sample = sample.loc[(sample.price >= 100) & (sample.price <= CAPITAL * .998)
                        & (sample.volume * sample.price >= 25e7)]
    sample["side"] = np.where(sample.p >= .5, "BUY", "SELL")
    sample = sample.loc[((sample.p - .5) * sample.expected > 0)].copy()
    sample["bin"] = (sample.p * 20).astype(int).clip(upper=19)
    # A favourable exit must never be a condition of selection.
    idx = panel.set_index(["slot", "symbol"]).price
    for slot, name in [("1135", "entry"), ("1510", "exit")]:
        sample[name] = sample.symbol.map(idx.loc[slot])
    qty = np.floor(CAPITAL * .998 / sample.entry)
    sample["value"] = qty * sample.entry
    long = sample.side.eq("BUY")
    buy = qty * sample.entry.where(long, sample.exit)
    sell = qty * sample.exit.where(long, sample.entry)
    fees = charges(buy, sell)
    sample["gross"] = sell - buy
    sample["fees"] = fees
    resolved = (qty >= 1) & sample.close.notna()
    for slip in (5, 10):
        sample[f"net{slip}"] = (sell - buy - fees - sample.value * slip / 10000).where(resolved)
    sample["bps"] = sample.net10 / sample.value * 10000
    cols = ["symbol", *KEYS, "p", "expected", "value", "gross", "fees", "net5", "net10", "bps"]
    return sample[cols].sort_values("symbol")


def rank(history, current):
    """Pool by side and probability at one fixed time/horizon, shrink within each bin."""
    if len(history) < WINDOW or current.empty:
        return [], []
    data = pd.concat([pd.DataFrame(rows).assign(day=day) for day, rows in history.items()],
                     ignore_index=True)
    if data.empty:
        return [], []
    # No survivorship filter on training rows. Only current coverage gates tomorrow.
    # Require complete labels for the individual name and side.
    complete = data.groupby(["symbol", "model_version", "side"]).bps.transform("count")
    data = data.loc[complete.eq(data.groupby(["symbol", "model_version", "side"]).bps.transform("size"))].copy()
    if data.empty:
        return [], []
    pool = data.groupby(KEYS).bps.transform("mean")
    local = data.groupby(KEYS + ["symbol"]).bps
    data["pooled"] = pool
    data["adjusted"] = (local.transform("sum") + PRIOR * pool) / (local.transform("size") + PRIOR)
    summary = data.groupby(["symbol", "model_version", "side"]).agg(
        days=("day", "nunique"), adjusted=("adjusted", "mean"), pooled=("pooled", "mean"),
        mean=("bps", "mean"), std=("bps", "std")).reset_index()
    summary = summary.merge(current[["symbol", "model_version"]].drop_duplicates())
    summary = summary.loc[summary.days >= MIN_DAYS].copy()
    summary["lower"] = summary["mean"] - 1.96 * summary["std"] / np.sqrt(summary.days)
    summary["upper"] = summary["mean"] + 1.96 * summary["std"] / np.sqrt(summary.days)

    def top(column):
        score = summary[column] * summary.days / WINDOW
        names = summary.assign(score=score).loc[(score > 0) & (summary.lower > 0)]
        names = names.sort_values(["score", "symbol", "side"], ascending=[False, True, True])
        return names.drop_duplicates("symbol").head(LIMIT).round(4).to_dict("records")

    return top("adjusted"), top("pooled")


def matched_control(today, picks, session):
    """Freeze one deterministic, side-matched control using only this evening's universe."""
    rng = random.Random(session)
    candidates = today[["symbol", "model_version"]].sort_values("symbol").to_dict("records")
    return [dict(row, side=pick["side"]) for row, pick in
            zip(rng.sample(candidates, len(picks)), picks)]


def settle(previous, today, session):
    """Replay exactly one position per policy. Never substitute for a missing exit."""
    if not previous or previous["target"] != session or previous["history_days"] < WINDOW:
        return None
    lookup = {(r.symbol, r.side, r.model_version): r for r in today.itertuples()}

    def first(names):
        for name in names:
            row = lookup.get((name["symbol"], name["side"], name["model_version"]))
            if row is None:
                continue
            if not np.isfinite(row.net10):
                return {"result": "UNRESOLVED", "symbol": row.symbol}
            return {"result": "SIMULATED", "symbol": row.symbol, "side": row.side,
                    **{k: round(getattr(row, k), 4) for k in ("value", "gross", "fees", "net5", "net10")}}
        return {"result": "CASH", "net5": 0., "net10": 0.}

    # A control ranked by signal strength available at the decision timestamp.
    control = today.assign(strength=today.expected.abs()).sort_values(
        ["strength", "symbol"], ascending=[False, True])
    chosen = previous["shortlist"]
    return {"session": session, "adjusted": first(chosen), "pooled": first(previous["pooled"]),
            "random": first(previous["random"]),
            "liquidity": first(control.to_dict("records")), "opportunities": len(today),
            "captured": sum((r["symbol"], r["side"], r["model_version"]) in lookup for r in chosen)}
