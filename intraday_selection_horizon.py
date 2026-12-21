"""Automatic research-only stock × decision period × holding horizon selector.

Does not write production prediction, model, live selection or order paths.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import io
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import intraday_selection_audit as audit
import intraday_selection_research as archive
import intraday_session_timing as timing
from intraday_symbol_calibration import CAPITAL, charges
from market_session_guard import IST, latest_auditable_nse_session
from nse_trading_calendar import next_trading_day, previous_trading_day

POLICY = "archive-horizon-ridge-v1"
ROOT = f"{audit.ROOT}/horizon_research"
LATEST = f"{ROOT}/latest.json"
VIX_PATH = "VIX_RESEARCH_20261220/vix_eod_features.parquet"
VIX_FEATURES = ["vix_prior_close", "vix_missing"]
EVAL_DAYS = 90
BLOCK_DAYS = 30
MIN_BLOCK_TRADES = 10
SLOTS = ["0915", *archive.SLOTS]
COLS = ["slot", *timing.KEYS, "price", "strength", "rank"]


def session_dates(end):
    dates = [end]
    for _ in range(archive.LIQUIDITY_DAYS + archive.TRAIN_DAYS + timing.WINDOW + EVAL_DAYS - 1):
        dates.append(previous_trading_day(dates[-1]))
    return dates[::-1]


def label_name(h):
    return f"return_{h}"


def prepare(frame, symbol, dates, *, horizons=timing.HORIZONS, eligibility_audit=False):
    data = archive.prepare(frame, symbol, dates, opening_proxy=True,
                           eligibility_audit=eligibility_audit)
    prices = data.price.to_numpy().reshape(len(dates), len(SLOTS))
    # Entry is next completed candle close, then hold h minutes; no overnight carry.
    for h in horizons:
        label = np.full(prices.shape, np.nan, dtype="float32")
        for j, slot in enumerate(SLOTS):
            if (slot, h) in timing.EXITS:
                k = SLOTS.index(timing.ENTRY[slot])
                l = SLOTS.index(timing.EXITS[slot, h])
                with np.errstate(divide="ignore", invalid="ignore"):
                    label[:, j] = prices[:, l] / prices[:, k] - 1
        data[label_name(h)] = label.ravel()
    return data.drop(columns=["close", "label", "previous_close", "volume"])


def vix_context(data, dates, frame=None, *, previous_session=previous_trading_day):
    """Exact preceding exchange date only. No current-day close or stale carry."""
    lookup = {}
    if frame is not None:
        required = {"vix_source_date", "vix_available_after_session", "vix_close_lag"}
        if not required <= set(frame):
            raise ValueError("UNVERIFIED_VIX_SCHEMA")
        v = frame[list(required)].copy()
        v["vix_source_date"] = pd.to_datetime(v.vix_source_date, errors="raise").dt.date
        v["vix_available_after_session"] = pd.to_datetime(v.vix_available_after_session, errors="raise").dt.date
        v["vix_close_lag"] = pd.to_numeric(v.vix_close_lag, errors="raise")
        if v.vix_source_date.duplicated().any():
            raise ValueError("DUPLICATE_VIX_DATE")
        values = {r.vix_source_date: r for r in v.itertuples()}
        for i, day in enumerate([*dates, next_trading_day(dates[-1])]):
            prev = previous_session(day)
            row = values.get(prev)
            if (row is not None and pd.notna(row.vix_available_after_session)
                    and row.vix_available_after_session < day and np.isfinite(row.vix_close_lag)
                    and row.vix_close_lag > 0):
                lookup[i] = float(row.vix_close_lag)
    # Explicit missing feature rather than silently substituting an old VIX close.
    target_vix = lookup.pop(len(dates), None)
    data["vix_prior_close"] = data.day.map(lookup).fillna(0).astype("float32")
    data["vix_missing"] = (~data.day.isin(lookup)).astype("float32")
    return {"available_days": len(lookup), "requested_days": len(dates),
            "latest_prior_close": lookup.get(len(dates)-1), "target_prior_close": target_vix}


def predict(data, day, *, include_net_only=False, horizons=timing.HORIZONS,
            decision_slots=None, extra_bar_features=(), bar_version=POLICY+"-bar",
            score_audit=None, neutral_ties=False):
    """Fit each entry-to-exit horizon on prior days, with a distinct opening fit."""
    train = data.loc[data.day.between(day - archive.TRAIN_DAYS, day - 1) & data.eligible]
    today = data.loc[data.day.eq(day)].copy()
    today["quote"] = np.where(today.price.notna(), "OK", "MISSING")
    available = today.eligible & today.price.between(100, CAPITAL * .995)
    leaders, net_only = [], []
    for h in horizons:
        slots = {s for s in timing.PERIOD if (s, h) in timing.EXITS}
        label = label_name(h)
        for opening in (True, False):
            features = (["gap"] if opening else [*archive.FEATURES, *extra_bar_features]) + VIX_FEATURES
            prior = train.loc[train.slot.isin(slots) & train.slot.eq("0915").eq(opening) & np.isfinite(train[label])]
            mask = available & today.slot.isin(slots) & today.slot.eq("0915").eq(opening)
            if decision_slots is not None:
                mask &= today.slot.isin(decision_slots)
            if prior.day.nunique() < archive.MIN_TRAIN_DAYS or len(prior) < 200 or not mask.any():
                continue
            y = prior[label].to_numpy()
            model = make_pipeline(StandardScaler(), Ridge(alpha=100.0))
            # Absent VIX uses only the prior fit's median; zero is never
            # interpreted as a genuine volatility observation.
            vix_observed = prior.loc[prior.vix_missing.eq(0), "vix_prior_close"]
            median = float(vix_observed.median()) if len(vix_observed) else 0.
            X, current = prior[features].copy(), today.loc[mask, features].copy()
            X.loc[X.vix_missing.eq(1), "vix_prior_close"] = median
            current.loc[current.vix_missing.eq(1), "vix_prior_close"] = median
            targets = [y, (y > 0).astype(float)]
            if neutral_ties:
                # A flat return supports neither side. Keep P(up) separate for Brier/AUC.
                targets.append(np.sign(y))
            model.fit(X, np.column_stack(targets))
            rows = today.loc[mask, ["slot", "symbol", "price"]].copy()
            scores = model.predict(current)
            expected, prob = scores[:, 0], scores[:, 1].clip(0, 1)
            direction = scores[:, 2] if neutral_ties else prob - .5
            agrees = expected * direction > 0
            value = np.floor(CAPITAL * .995 / rows.price) * rows.price
            cost = charges(value, value) / value * 10000 + 10
            rows["strength"] = np.abs(expected) * 10000 - cost
            rows["side"] = np.where(expected > 0, "BUY", "SELL")
            rows["period"] = rows.slot.map(timing.PERIOD)
            rows["minutes"] = h
            rows["model_version"] = POLICY + "-open" if opening else bar_version
            if neutral_ties:
                rows["model_version"] += "-neutral-ties"
            if score_audit is not None:
                # Observer receives a copy of pre-gate scores, not the labels.
                score_audit(rows.assign(expected_bps=expected * 10000,
                                        probability=prob, cost_bps=cost,
                                        direction_agrees=agrees))
            if include_net_only:
                net_only.append(rows.loc[rows.strength.gt(0)])
            rows = rows.loc[agrees & rows.strength.gt(0)]
            leaders.append(rows)
    # Retain every qualifying candidate for symbol evidence, not just the top five.
    def ranked(parts):
        if not parts:
            return pd.DataFrame(columns=COLS)
        ranks = pd.concat(parts, ignore_index=True).sort_values(
            ["slot", "minutes", "strength", "symbol"], ascending=[True, True, False, True])
        ranks["rank"] = ranks.groupby(["slot", "minutes"]).cumcount() + 1
        return ranks.sort_values(["slot", "rank", "minutes"])[COLS].reset_index(drop=True)

    # Default preserves existing candidates and ranks without an extra model fit.
    baseline = ranked(leaders)
    return (today, baseline, ranked(net_only)) if include_net_only else (today, baseline)


def block_results(days):
    groups = []
    for i in range(0, len(days), BLOCK_DAYS):
        block = days[i:i+BLOCK_DAYS]
        rows = [r for d in block for r in d["rotation"]["10"]]
        stats = timing.totals(rows, "net")
        groups.append({"start": block[0]["session"], "end": block[-1]["session"],
                       "sessions": len(block), **stats})
    passed = (len(groups) == EVAL_DAYS // BLOCK_DAYS and
              all(g["sessions"] == BLOCK_DAYS and g["trades"] >= MIN_BLOCK_TRADES
                  and not g["unresolved"] and g["net"] is not None and g["net"] > 0 for g in groups))
    return groups, passed


def symbol_summary(days):
    # Selected trades only: never count simultaneous independent grid cells as one account.
    rows = [{"session": d["session"], **r} for d in days for r in d["rotation"]["10"]]
    if not rows:
        return []
    out = []
    for symbol in sorted({r["symbol"] for r in rows}):
        matching = [r for r in rows if r["symbol"] == symbol]
        out.append({"symbol": symbol, **timing.totals(matching, "net")})
    return out


def cell_symbol_summary(days):
    """Independent cell leaders, not one combined portfolio."""
    from collections import defaultdict
    groups = defaultdict(list)
    for d in days:
        for r in d["cells"]:
            groups[tuple(r[k] for k in ("method", "symbol", "period", "side", "minutes"))].append(r)
    return [{"method": key[0], "symbol": key[1], "period": key[2], "side": key[3],
             "minutes": key[4], **timing.totals(rows, "net10")}
            for key, rows in sorted(groups.items())]


def replay(data, dates, roster, sources, vix=None):
    if data.empty:
        raise ValueError("NO_NATIVE_BARS")
    context = vix_context(data, dates, vix)
    history, days, coverage = {}, [], []
    start = archive.LIQUIDITY_DAYS + archive.TRAIN_DAYS
    for i in range(start, len(dates)):
        panel, candidates = predict(data, i)
        trades = timing.outcomes(panel, candidates)
        frozen = timing.profile(history)
        day = dates[i].isoformat()
        if i >= start + timing.WINDOW:
            evaluation = timing.evaluate(trades, frozen)
            days.append({"session": day, **evaluation})
            coverage.append({"session": day, "candidates": len(candidates),
                             "opening_candidates": int(candidates.slot.eq("0915").sum()),
                             "opening_eligible_symbols": int((panel.slot.eq("0915") & panel.eligible).sum()),
                             "symbols": int(candidates.symbol.nunique()),
                             "prior_profiles": len(frozen),
                             "vix_available": bool(panel.vix_missing.eq(0).any()),
                             "fit_cutoff_at_most": dates[i-1].isoformat()})
        history = dict(list({**history, day: timing.training_rows(trades)}.items())[-timing.WINDOW:])
        print(day, "candidates", len(candidates), "prior profiles", len(frozen), flush=True)
    summary = timing.summary(days)
    blocks, passed = block_results(days)
    proposed = timing.profile(history)
    support = timing.calibration_support(history)
    # Promising historical profiles are not live horizon forecasts. No name is
    # eligible for the current selector unless the walk-forward policy passed.
    fresh = bool(coverage and coverage[-1]["candidates"])
    complete_roster = set(sources) == set(roster)
    full_opening_history = len(coverage) == EVAL_DAYS and all(x["opening_eligible_symbols"] > 0 for x in coverage)
    status = ("RESEARCH_WATCH_ONLY" if passed and fresh and proposed and complete_roster and full_opening_history
                  and context["target_prior_close"] is not None
              else "NO_QUALIFIED_POLICY")
    return {"policy": POLICY, "action": "NO_TRADE", "source": "ARCHIVED_OHLCV_HORIZONS",
            "session": dates[-1].isoformat(), "target": next_trading_day(dates[-1]).isoformat(),
            "roster_hash": audit.digest(audit.encode(roster)), "symbols_requested": len(roster),
            "symbols_read": len(sources), "source_hashes": sources, "vix": context,
            "evaluation_days": len(days), "status": status, "blocks": blocks,
            "minimum_block_trades": MIN_BLOCK_TRADES, "block_gate_passed": passed,
            "complete_roster": complete_roster, "full_opening_history": full_opening_history,
            "profile_count": len(proposed), "support": support,
            "conditional_profiles": proposed if status == "RESEARCH_WATCH_ONLY" else [],
            "research_profiles": proposed, "rotation_symbols": symbol_summary(days),
            "cell_symbols": cell_symbol_summary(days),
            "rotation_daily": [{"session": d["session"], "trades": d["rotation"]} for d in days],
            "coverage": coverage, **summary,
            "limitations": ["09:15 price is first candle Open proxy, not a verified original opening quote.",
                            "Completed-bar models use separate delayed-entry horizon targets; not the live champion.",
                            "Current roster and revised archive entail survivorship and revision bias.",
                            "90-session rolling evaluation overlaps other research; not an untouched holdout.",
                            "Profiles use prior daily out-of-sample forecasts; policy gate requires 3 positive 30-session blocks at 10 bps.",
                            "Missing VIX is explicit; exact preceding-session value only.",
                            "No broker eligibility, actual fill or automated order verification."]}


def run(store, end, *, workers=8, refresh=False):
    roster = audit.authoritative_roster()
    if len(roster) != 500:
        raise ValueError("INVALID_ROSTER")
    old = json.loads(audit._download_bytes(store, LATEST) or b"{}")
    if (not refresh and old.get("session") == end.isoformat() and old.get("policy") == POLICY
            and old.get("roster_hash") == audit.digest(audit.encode(roster))):
        return old
    dates = session_dates(end)
    data, sources = archive.load_archive(store, roster, dates, workers, prepare_fn=prepare)
    raw = audit._download_bytes(store, VIX_PATH)
    vix = pd.read_parquet(io.BytesIO(raw)) if raw else None
    report = replay(data, dates, roster, sources, vix)
    report["vix"]["source_hash"] = audit.digest(raw) if raw else None
    payload = audit.encode(report)
    audit.put(store, f"{ROOT}/{end:%Y/%m/%d}/{audit.digest(payload)}.json", payload)
    if old.get("session", "") <= end.isoformat():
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
    print(json.dumps({k: report[k] for k in ("session", "symbols_read", "status", "profile_count", "blocks", "rotation")}))
