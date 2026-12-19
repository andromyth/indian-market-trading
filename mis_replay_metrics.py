"""Decision-slot IC, constrained fills, session inference and candidate-only verdict."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, norm, skew

import intraday_liquid_mis as M
from pretrain_pipeline import _finite_report

COSTS = (15, 20, 30, 35)
ARMS = ("binary35", "directional", "A_raw", "A_unit", "A_beta", "B_scaled", "B_rank",
        "B_meta", "C_slots", "D_breadth", "D_matched", "D_vix", "null")


def rank_ic(score, outcome, ts):
    """Average tied ranks across at least five stocks, then equal weight slots within day."""
    pair = pd.DataFrame({"x": score, "y": outcome}).replace([np.inf, -np.inf], np.nan).dropna()
    group = ts.loc[pair.index]
    ranks = pair.groupby(group, sort=False).rank()
    ctr = ranks - ranks.groupby(group, sort=False).transform("mean")
    sums = ctr.pow(2).groupby(group).sum()
    denom = np.sqrt(sums.x * sums.y)
    corr = (ctr.x * ctr.y).groupby(group).sum() / denom.where(denom > 0)
    corr = corr.where(group.groupby(group).size() >= 5)
    return corr.groupby(corr.index.normalize()).mean()


def policy_score(frame, arm):
    base = {"directional": "binary35", "B_meta": "B_scaled", "D_matched": "D_breadth"}.get(arm, arm)
    score = frame[base]
    if arm.startswith("D_"):
        ok = frame.breadth.between(.10, .90) & np.isfinite(frame.market_trend)
        if arm in {"D_vix", "D_matched"}:
            ok &= frame.vix_level.gt(0) & frame.vix_change.abs().le(.10)
        score = score.where(ok)
    return score


def select(frame, score, arm):
    """Reserve 25% notional per leg, no reuse before session end, no exit-based filtering.

    Decisions use only the score, the optional OOF meta gate and the symbol.
    Reserve capacity even for rejected fills. Never backfill after observing outcomes.
    """
    cols = ["decision_ts", "symbol"]
    if arm == "B_meta":
        cols += ["meta_long", "meta_short"]
    rows = frame[cols].assign(score=score).loc[np.isfinite(score)]
    ordered = rows.sort_values(["decision_ts", "score", "symbol"], ascending=[True, False, True])
    selected = []
    for _, daily in ordered.groupby(ordered.decision_ts.dt.normalize(), sort=False):
        held = set()
        for _, candidates in daily.groupby("decision_ts", sort=False):
            if len(held) == 4:
                break
            if len(candidates) < 5:
                continue
            remaining = candidates.loc[~candidates.symbol.isin(held)]
            if len(remaining) < 2 or remaining.score.iloc[0] <= remaining.score.iloc[-1]:
                continue
            top, bottom = remaining.index[0], remaining.index[-1]
            if arm == "B_meta" and not (rows.at[top, "meta_long"] >= .5 and rows.at[bottom, "meta_short"] >= .5):
                continue
            for idx, side in [(top, 1), (bottom, -1)]:
                if arm == "directional":
                    side = int(np.sign(rows.at[idx, "score"]))
                    if not side:
                        continue
                if len(held) < 4:
                    selected.append((idx, side))
                    held.add(rows.at[idx, "symbol"])
    idx = [i for i, _ in selected]
    legs = frame.loc[idx, ["decision_ts", "symbol", "entry_open"]].copy()
    legs["side"] = np.asarray([s for _, s in selected], dtype=int)
    legs["score"] = score.loc[idx]
    legs["arm"] = arm
    filled = np.isfinite(legs.entry_open) & legs.entry_open.gt(0)
    if arm != "directional":
        filled = filled.groupby(legs.decision_ts).transform("all")
    legs = legs.loc[filled].copy()
    if arm == "B_meta":
        long = frame.loc[legs.index, "barrier_long"]
        short = frame.loc[legs.index, "barrier_short"]
        legs["realized"] = long.where(legs.side == 1, -short)
    else:
        legs["realized"] = frame.loc[legs.index, "raw_session_exit"]
    legs["gross"] = legs.realized * legs.side * 1e4
    legs["day"] = legs.decision_ts.dt.normalize()
    return legs, len(idx) - len(legs)


def stats(trades, sessions, ic):
    g = trades.gross
    daily = trades.groupby("day").gross.agg(["sum", "count"])
    n = len(daily)
    scores = daily["sum"] - daily["count"] * g.mean()
    se = np.sqrt(n / (n - 1) * scores.pow(2).sum()) / len(g) if n > 1 and len(g) else np.nan
    shares = trades.symbol.value_counts(normalize=True)
    report = dict(sessions=len(sessions), active_days=n, ic_days=int(ic.count()), rank_ic=ic.mean(),
                  trades=len(g), missing=int(g.isna().sum()), gross=g.mean(),
                  top10_pct=100 * shares.head(10).sum() if len(g) else np.nan)
    for label, sign in [("buy", 1), ("sell", -1)]:
        side = g[trades.side == sign]
        report[label + "_trades"] = len(side)
        report[label + "_gross"] = side.mean()
        for c in COSTS:
            report[f"{label}_net{c}"] = side.mean() - c
    for cost in COSTS:
        net = g.mean() - cost
        report[f"net{cost}"] = net
        report[f"t{cost}"] = net / se if se > 0 else np.nan
        equity = np.r_[0., ((daily["sum"] - cost * daily["count"]) / 4).cumsum()]
        report[f"drawdown{cost}_bps"] = (np.maximum.accumulate(equity) - equity).max() if len(g) else np.nan
    return report


def inference(books, days, cost, draws=4096):
    """One-sided synchronized daily sign test, max-t over the declared family.

    Uses the same studentized per-trade mean as the reports. DSR is an
    additional diagnostic on fixed-notional daily P&L, zero on abstention days.
    """
    rng = np.random.default_rng(41)
    signs = rng.choice([-1., 1.], size=(draws, len(days)))
    results, nulls, sharpe = {}, [], {}
    for arm, book in books.items():
        if arm == "null" or book.empty or book.gross.isna().any():
            continue
        g = (book.gross - cost).groupby(book.day)
        values = g.sum().reindex(days, fill_value=0.).to_numpy()
        count = g.size().reindex(days, fill_value=0).to_numpy()
        n = np.count_nonzero(count)
        if n < 2 or values.std() == 0:
            continue
        def stat(x):
            mu = x.sum(axis=1) / count.sum()
            ss = ((x - mu[:, None] * count) ** 2).sum(axis=1)
            se = np.sqrt(ss * n / (n - 1)) / count.sum()
            return np.divide(mu, se, out=np.full_like(mu, np.nan), where=se > 0)
        t = stat(values[None, :])[0]
        if not np.isfinite(t):
            continue
        perm = stat(signs * values)
        # Degenerate replicates cannot provide evidence against the null.
        perm[~np.isfinite(perm)] = np.inf
        results[arm] = dict(t=t, permutation_p=(1 + (perm >= t).sum()) / (draws + 1))
        nulls.append(perm)
        sharpe[arm] = (values.mean() / values.std(ddof=1), values)
    if not results:
        return {}
    maximum = np.max(nulls, axis=0)
    k = len(results)
    if k >= 2:
        dispersion = np.std([x[0] for x in sharpe.values()], ddof=1)
        benchmark = dispersion * ((1 - np.euler_gamma) * norm.ppf(1 - 1 / k)
                                  + np.euler_gamma * norm.ppf(1 - 1 / (np.e * k)))
    for arm, row in results.items():
        row["family_p"] = (1 + (maximum >= row["t"]).sum()) / (draws + 1)
        row["trials"] = k
        sr, daily = sharpe[arm]
        var = 1 - skew(daily) * sr + (kurtosis(daily, fisher=False) - 1) * sr ** 2 / 4
        row["dsr"] = norm.cdf((sr - benchmark) * np.sqrt((len(days) - 1) / var)) if k >= 2 and var > 0 else None
    return results


def summarize(out, days, split, primary, audit, mutations):
    files = sorted(out.glob("scores_*.parquet"))
    scored = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    # Native archives may round-trip through Parquet at microsecond resolution.
    scored["decision_ts"] = scored.decision_ts.dt.as_unit("ns")
    ts = scored.decision_ts
    dates = ts.dt.normalize()
    if (scored.duplicated(["decision_ts", "symbol"]).any() or not ts.is_monotonic_increasing
            or not days.equals(pd.DatetimeIndex(dates.unique()))):
        raise ValueError("incomplete or duplicate fold ledger")
    folds = json.loads((out / "folds.json").read_text())
    for f in folds:
        sample = dates[scored.fold == f["fold"]]
        if (str(sample.min().date()) != f["start"] or str(sample.max().date()) != f["end"]
                or f["train_end"] >= f["start"]):
            raise ValueError("training overlaps scoring block")
    hold = days[days >= split]
    val = days[days < split]
    daily = pd.DataFrame(index=days)
    daily["decisions"] = dates.value_counts()
    for key in ("raw_session_exit", "unit_excess", "excess_session_exit", "risk", "vix_level",
                "barrier_long", "barrier_short"):
        daily[key] = scored[key].groupby(dates).count()
    daily.to_csv(out / "coverage.csv", index_label="session")
    totals, monthly, decomp, books, hold_books = [], [], [], {}, {}
    ics = {}
    for arm in ARMS:
        score = policy_score(scored, arm)
        daily_ic = rank_ic(score, scored.raw_session_exit, ts).reindex(days)
        ics[arm] = daily_ic
        trades, rejected = select(scored, score, arm)
        books[arm] = trades
        for phase, subset in [("validation", val), ("holdout", hold)]:
            book = trades[trades.day.isin(subset)]
            if phase == "holdout":
                hold_books[arm] = book
            totals.append(dict(arm=arm, phase=phase, **stats(book, subset, daily_ic.loc[subset])))
            for month in subset.strftime("%Y-%m").unique():
                sessions = subset[subset.strftime("%Y-%m") == month]
                monthly.append(dict(arm=arm, phase=phase, month=month, **stats(
                    book[book.day.isin(sessions)], sessions, daily_ic.loc[sessions])))
        if rejected:
            raise ValueError(f"{rejected} unfilled legs in {arm}, refusing partial evaluation")
        if arm in {primary, "A_raw", "B_rank", "D_vix", "null"}:
            for target in ("raw_k1", "raw_k3", "raw_k6", "raw_session_exit", "unit_excess",
                           "excess_session_exit", "scaled", "magnitude"):
                if target == "scaled":
                    y = scored.raw_session_exit / scored.risk
                elif target == "magnitude":
                    y = scored.raw_session_exit.abs()
                else:
                    y = scored[target]
                x = score.abs() if target == "magnitude" else score
                ic = rank_ic(x, y, ts)
                for phase, subset in [("validation", val), ("holdout", hold)]:
                    v = ic.reindex(subset).dropna()
                    decomp.append(dict(arm=arm, target=target, phase=phase, days=len(v), rank_ic=v.mean(),
                                       t_ic=v.mean() / v.sem() if v.sem() > 0 else np.nan))
    pd.DataFrame(ics).to_csv(out / "daily_ic.csv", index_label="session")
    pd.concat(books.values(), ignore_index=True).to_parquet(out / "trades.parquet", index=False)
    pd.DataFrame(monthly).to_csv(out / "monthly.csv", index=False)
    pd.DataFrame(decomp).to_csv(out / "decomposition.csv", index=False)
    tests = {str(cost): inference(hold_books, hold, cost) for cost in COSTS}
    for row in totals:
        if row["phase"] == "holdout":
            for cost in COSTS:
                values = tests[str(cost)].get(row["arm"], {})
                for key in ("family_p", "permutation_p", "dsr"):
                    row[f"{key}{cost}"] = values.get(key)
    pd.DataFrame(totals).to_csv(out / "summary.csv", index=False)
    coverage = daily.loc[hold]
    counts = dict(total_rows=coverage.decisions.sum(), valid_exit_rows=coverage.raw_session_exit.sum(),
                  zero_coverage_session_count=(coverage.raw_session_exit == 0).sum())
    metrics = M.trade_metrics(hold_books[primary])
    leakage = bool(audit and all(audit.values()) and mutations and all(mutations.values()))
    result = M.liquid_verdict(metrics, counts, {"ok": leakage}, "liquid_mis")
    p = tests["35"].get(primary, {}).get("family_p")
    null_ic = ics["null"].loc[hold]
    # An apparently profitable or significantly predictive shuffled control invalidates the study.
    random_t = null_ic.mean() / null_ic.sem() if null_ic.sem() > 0 else np.nan
    null_net = hold_books["null"].gross.mean() - 15
    result["checks"].update(
        permutation_ok=bool(p is not None and p < .05),
        shuffled_control_ok=bool(np.isfinite(random_t) and abs(random_t) < 2 and null_net <= 0),
        benchmark_coverage_ok=bool((daily.unit_excess == daily.decisions).all()),
        rolling_update_ok=all(f["training"][primary]["last"] == f["train_end"] for f in folds),
        full_score_coverage=bool(ics[primary].loc[hold].notna().all()))
    result.update(primary=primary, live_approved=False, prefix=audit, future_mutation=mutations,
                  null_ic_t=random_t, null_net15=null_net, coverage=counts, inference=tests,
                  advisory_only=["k1", "k3", "k6"])
    if not all(result["checks"].values()):
        result["verdict"] = "FAIL"
    (out / "verdict.json").write_text(json.dumps(_finite_report(result), indent=2, allow_nan=False))
    return result


def feature_ic(table, features, days, split, out):
    """Descriptive only. Never pass monthly correlations to the feature selector."""
    sample = table[table.decision_ts.dt.normalize().isin(days)]
    ts = sample.decision_ts.dt.as_unit("ns")
    target = sample.raw_session_exit
    results = []
    for name in features:
        daily = rank_ic(sample[name], target, ts).reindex(days)
        for phase, dates in (("validation", days[days < split]), ("holdout", days[days >= split])):
            for month in dates.strftime("%Y-%m").unique():
                values = daily.loc[dates[dates.strftime("%Y-%m") == month]].dropna()
                results.append(dict(feature=name, phase=phase, month=month, days=len(values),
                                    rank_ic=values.mean(), t_ic=values.mean() / values.sem()
                                    if values.sem() > 0 else np.nan))
    pd.DataFrame(results).to_csv(out / "feature_ic.csv", index=False)
