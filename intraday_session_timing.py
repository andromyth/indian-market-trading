"""Research-only time-of-day ranks and delayed-fill walk-forward evaluation."""
from __future__ import annotations

from datetime import timedelta

import numpy as np
import pandas as pd

from intraday_symbol_calibration import CAPITAL, LIMIT, MIN_DAYS, PRIOR, WINDOW, charges

VERSION = "timing-v1"
HORIZONS = (5, 10, 15, 20, 25, 30, 60)
# Start inclusive, end exclusive. A 14:40 decision would fill at the 14:45 cutoff.
WINDOWS = (("0915", "0930"), ("0930", "1030"), ("1030", "1130"),
           ("1130", "1300"), ("1300", "1400"), ("1400", "1445"))
OPENING = "gap-v1"
NAME = ["period", "symbol", "side", "model_version"]
KEYS = [*NAME, "minutes"]


def clock(minutes):
    return f"{minutes // 60:02d}{minutes % 60:02d}"


def minute(slot):
    return int(slot[:2]) * 60 + int(slot[2:])


PERIOD = {clock(t): start for start, end in WINDOWS
          for t in range(minute(start), minute(end), 5) if t + 5 < minute("1445")}
ENTRY = {s: clock(minute(s) + 5) for s in PERIOD}
EXITS = {(s, h): clock(minute(e) + h) for s, e in ENTRY.items()
         for h in HORIZONS if minute(e) + h <= minute("1510")}


def ranks(panel):
    """One top-five list per slot using only information already observed there."""
    rows = panel.loc[panel.slot.isin(PERIOD) & panel.quote.eq("OK")
                     & panel.price.between(100, CAPITAL * .995)].copy()
    rows["period"] = rows.slot.map(PERIOD)
    early = rows.period.eq("0915")
    prev = rows.previous_close
    gap = (rows.price / prev - 1).where(prev.gt(0) & np.isfinite(prev))
    # Use the opening move while intraday indicators warm up. At the first
    # observation we require positive volume, never a completed five-minute bar.
    forecast = (rows.reason.isin(["OK", "MISSING_CLOSE"])
                & ((rows.p - .5) * rows.expected > 0))
    edge = gap.where(early, rows.expected.where(forecast))
    elapsed = rows.slot.map(minute).astype(float) - minute("0915")
    liquid = (np.isfinite(rows.volume) & rows.volume.gt(0)
              & (rows.volume * rows.price >= 25e7 * elapsed / 375))
    rows["model_version"] = rows.model_version.where(~early, OPENING)
    rows["side"] = np.where(edge.gt(0), "BUY", "SELL")
    rows["strength"] = edge.abs() * 10000
    rows = rows.loc[liquid & np.isfinite(edge) & edge.ne(0)].sort_values(
        ["slot", "strength", "symbol"], ascending=[True, False, True])
    rows["rank"] = rows.groupby("slot").cumcount() + 1
    return rows.loc[rows["rank"] <= LIMIT, ["slot", *NAME, "price", "strength", "rank"]].reset_index(drop=True)


def board(frame):
    return frame.round({"strength": 4}).to_dict("records")


def live_board(slot, roster, snapshot, records, now):
    """Attach only a small watch-only payload to the existing five-minute manifest."""
    from intraday_selection_audit import audit_slot, digest, encode, stamp
    from market_session_guard import IST
    from nse_trading_calendar import is_nse_trading_day

    t = slot.tz_convert(IST)
    if not is_nse_trading_day(t.date()) or not t <= now < t + timedelta(minutes=5):
        return None
    key = t.strftime("%H%M")
    if key not in PERIOD:
        return None
    pred = pd.DataFrame(records, columns=None if records else ["symbol", "exchange", "snapshot_minute_ist"])
    if stamp(snapshot.quote_observed_at_ist).gt(now).any():
        return None
    frame = audit_slot(t, roster, snapshot, pred)
    return {"version": VERSION, "action": "NO_TRADE", "roster_hash": digest(encode(roster)),
            "slot": key, "entry": ENTRY[key], "rows": board(ranks(frame))}


def outcomes(panel, leaders, *, settlement=None):
    """Never use a future quote to choose a candidate, size it or shorten a horizon."""
    grid = pd.DataFrame([(s, h, ENTRY[s], end) for (s, h), end in EXITS.items()],
                        columns=["slot", "minutes", "entry_slot", "exit_slot"])
    keys = ["slot", "minutes"] if "minutes" in leaders else ["slot"]
    trades = leaders.merge(grid, on=keys).sort_values(["slot", "rank", "minutes"])
    quotes = (panel if settlement is None else settlement).set_index(["symbol", "slot"]).price

    def lookup(slots):
        return quotes.reindex(pd.MultiIndex.from_arrays([trades.symbol, slots])).to_numpy()

    entry, exit_price = lookup(trades.entry_slot), lookup(trades.exit_slot)
    qty = np.floor(CAPITAL * .995 / trades.price)
    value = qty * entry
    long = trades.side.eq("BUY")
    buy = value.where(long, qty * exit_price)
    sell = value.where(~long, qty * exit_price)
    filled = value.le(CAPITAL * .998) & value.gt(0)
    trades["result"] = np.select(
        [value.gt(CAPITAL * .998), ~filled | ~np.isfinite(exit_price)],
        ["REJECTED", "UNRESOLVED"], "SIMULATED")
    for slip in (5, 10):
        net = sell - buy - charges(buy, sell) - value * slip / 10000
        trades[f"net{slip}"] = net.where(trades.result.eq("SIMULATED"))
    trades["bps"] = trades.net10 / value * 10000
    # Describe missing execution observations without replacing them. Native
    # proxy settlements have no quote-status column.
    trades["issue"] = np.select(
        [trades.result.eq("REJECTED"), ~np.isfinite(entry) | (entry <= 0),
         ~np.isfinite(exit_price) | (exit_price <= 0)],
        ["ENTRY_OVER_CAPITAL", "ENTRY_PRICE_UNAVAILABLE", "EXIT_PRICE_UNAVAILABLE"], "")
    source = panel if settlement is None else settlement
    if "quote" in source:
        states = source.set_index(["symbol", "slot"]).quote
        for kind in ("entry", "exit"):
            trades[f"{kind}_quote"] = states.reindex(
                pd.MultiIndex.from_arrays([trades.symbol, trades[f"{kind}_slot"]])
            ).fillna("MISSING").to_numpy()
    else:
        trades["entry_quote"] = trades["exit_quote"] = "UNAVAILABLE"
    return trades


def training_rows(trades):
    # One observation per day per name, side, period, version and horizon.
    # Keep the first even if its price is missing. Never replace a failed fill.
    first = trades.drop_duplicates(KEYS)
    return first[KEYS + ["bps"]].round(6)


def calibration_support(history):
    """Count distinct dates, retaining exact model versions and profile keys."""
    from collections import defaultdict

    versions, settled = defaultdict(set), defaultdict(set)
    for day, frame in history.items():
        for row in frame.itertuples(index=False):
            versions[row.model_version].add(day)
            if pd.notna(row.bps) and np.isfinite(row.bps):
                settled[tuple(getattr(row, key) for key in KEYS)].add(day)
    return {"model_version_days": {v: len(d) for v, d in sorted(versions.items())},
            "max_settled_dates_per_profile": max(map(len, settled.values()), default=0),
            "profiles_at_minimum_dates": sum(len(d) >= MIN_DAYS for d in settled.values()),
            "minimum_dates": MIN_DAYS}


def profile(history):
    """Calibrate only on prior sessions. Require independent dates and complete labels."""
    if len(history) < MIN_DAYS:
        return []
    data = pd.concat(history.values(), ignore_index=True)
    if data.empty:
        return []
    data["bps"] = pd.to_numeric(data.bps, errors="coerce")
    groups = data.groupby(KEYS).bps
    data = data.loc[groups.transform("size").eq(groups.transform("count"))].copy()
    if data.empty:
        return []
    pool = ["period", "side", "model_version", "minutes"]
    data["pooled"] = data.groupby(pool).bps.transform("mean")
    stats = data.groupby(KEYS).agg(days=("bps", "size"), mean=("bps", "mean"),
                                   std=("bps", "std"), pooled=("pooled", "first")).reset_index()
    stats["lower"] = stats["mean"] - 1.96 * stats["std"] / np.sqrt(stats.days)
    stats["score"] = (stats["mean"] * stats.days + PRIOR * stats.pooled) / (stats.days + PRIOR)
    passed = stats.loc[(stats.days >= MIN_DAYS) & (stats.lower > 0) & (stats.score > 0)]
    ordered = passed.sort_values(["score", "symbol", "minutes"], ascending=[False, True, True])
    return ordered.round(5).to_dict("records")


def matches(leaders, frozen):
    """Apply a fixed prior profile to today's independently observed slot leaders."""
    if not frozen or leaders.empty:
        return leaders.iloc[:0]
    if "minutes" in leaders:
        choices = leaders.merge(pd.DataFrame(frozen), on=KEYS)
    else:
        choices = leaders.merge(pd.DataFrame(frozen), on=NAME)
        choices = choices.loc[[(s, h) in EXITS for s, h in zip(choices.slot, choices.minutes)]]
    return choices.sort_values(["slot", "score", "rank", "minutes"],
                               ascending=[True, False, True, True])


def evaluate(trades, frozen, *, rotation_eligible=True):
    """Each cell has its own cash account. The rotation below has just one account."""
    selected = matches(trades, frozen)
    cells = []
    for method, rows in [("raw", trades), ("calibrated", selected)]:
        for row in rows.drop_duplicates(["period", "minutes"]).itertuples():
            cells.append({"method": method, "period": row.period, "minutes": row.minutes,
                          "symbol": row.symbol, "side": row.side, "decision": row.slot,
                          "entry": row.entry_slot, "exit": row.exit_slot,
                          "issue": row.issue, "entry_quote": row.entry_quote,
                          "exit_quote": row.exit_quote,
                          "result": row.result, "net5": round(row.net5, 4) if np.isfinite(row.net5) else None,
                          "net10": round(row.net10, 4) if np.isfinite(row.net10) else None})
    return {"cells": cells, "rotation": rotate(selected, rotation_eligible=rotation_eligible),
            "rotation_eligible": rotation_eligible}


def rotate(selected, *, rotation_eligible=True):
    """Run the same fixed-capital single-account execution over a causal ranking."""
    rotation = {}
    for slip in (5, 10):
        fills = []
        for row in selected.itertuples() if rotation_eligible else ():
            if fills and (row.slot < fills[0]["exit"] or row.symbol == fills[0]["symbol"]):
                continue
            net = getattr(row, f"net{slip}")
            fills.append({"symbol": row.symbol, "side": row.side, "decision": row.slot,
                          "entry": row.entry_slot, "exit": row.exit_slot, "minutes": row.minutes,
                          "result": row.result, "net": round(net, 4) if np.isfinite(net) else None})
            if len(fills) == 2 or not np.isfinite(net) or net <= 0:
                break
        rotation[str(slip)] = fills
    return rotation


def totals(rows, field):
    unresolved = sum(r["result"] == "UNRESOLVED" for r in rows)
    net = np.array([r[field] for r in rows if r["result"] == "SIMULATED"])
    curve = np.r_[0., net.cumsum()]
    return {"trades": len(net), "wins": int((net > 0).sum()), "unresolved": unresolved,
            "rejected": sum(r["result"] == "REJECTED" for r in rows),
            "net": None if unresolved else round(float(net.sum()), 2),
            "drawdown": None if unresolved else round(float((np.maximum.accumulate(curve) - curve).max()), 2)}


def summary(days):
    cells = [r for d in days for r in d["cells"]]
    grid = []
    for method in ("raw", "calibrated"):
        for period, _ in WINDOWS:
            for h in HORIZONS:
                rows = [r for r in cells if (r["method"], r["period"], r["minutes"]) == (method, period, h)]
                grid.append({"method": method, "period": period, "minutes": h,
                             **{s: totals(rows, "net" + s) for s in ("5", "10")}})
    # Older saved states intentionally lack symbol and quote details.
    # Do not reconstruct them from a later ranking or a repaired price.
    unresolved_details = [
        {"session": d.get("session", ""), **r}
        for d in days for r in d["cells"] if r["result"] == "UNRESOLVED"
    ]
    return {"grid": grid, "sessions": len(days),
            "unresolved_details": unresolved_details,
            "rotation_eligible_sessions": sum(d.get("rotation_eligible", True) for d in days),
            "rotation": {s: totals([r for d in days for r in d["rotation"][s]], "net")
                         for s in ("5", "10")}}


def advance(session, panel, history, days, *, periods=None, settlement=None, coverage=None):
    if any(date >= session for date in history):
        raise ValueError("NON_CAUSAL_TIMING_HISTORY")
    leaders = ranks(panel)
    if periods is not None:
        leaders = leaders.loc[leaders.period.isin(periods)]
    trades = outcomes(panel, leaders, settlement=settlement)
    prior = profile(history)
    result = evaluate(trades, prior, rotation_eligible=periods is None or set(periods) == {p for p, _ in WINDOWS})
    days = [*days, {"session": session, **result, **({"coverage": coverage} if coverage is not None else {})}][-150:]
    history = dict(sorted({**history, session: training_rows(trades)}.items())[-WINDOW:])
    # Keep realised outcomes out of the ranking and the live manifest.
    detail = {}
    for row in trades.itertuples():
        detail.setdefault(row.slot, []).append({
            "symbol": row.symbol, "minutes": row.minutes, "result": row.result,
            "issue": row.issue, "entry": row.entry_slot, "exit": row.exit_slot,
            "entry_quote": row.entry_quote, "exit_quote": row.exit_quote,
            "net5": round(row.net5, 2) if np.isfinite(row.net5) else None,
            "net10": round(row.net10, 2) if np.isfinite(row.net10) else None,
        })
    report = {"version": VERSION, "history_days": len(history), "usable_history_days": sum(not frame.empty for frame in history.values()),
              "leaders": board(leaders),
              "outcomes": detail,
              "evaluated_profile": prior, "next_profile": profile(history),
              "calibration_support": calibration_support(history),
              "latest_rotation": result["rotation"], **summary(days)}
    return report, history, days
