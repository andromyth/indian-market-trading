"""Offline long-only delivery/momentum horizon study on identity-preserved NSE cash.

Uses an existing 70/30 score with equal notional, exact next-session Open entries,
and no threshold/model selection from evaluation results. Does not trade or promote.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from mis_research_data import fingerprint
from nse_corporate_actions_layer import parse_corporate_action_subject
from nse_trading_calendar import is_nse_trading_day

START, SPLIT, END = "2026-02-04", "2026-05-07", "2026-12-11"
HORIZONS = (1, 3, 5, 7)
COSTS = (20, 35, 50, 75)
TOP = 50
# Scope these published NSE CM calendar exceptions to this historical study.
# NSE/CMTR/65587 (2025 holidays) and NSE/CMTR/72349 (Budget Sunday).
HOLIDAYS_2025 = frozenset(pd.to_datetime([
    "2025-08-15", "2025-08-27", "2025-10-02", "2025-10-22",
    "2025-11-05", "2025-12-25",
]))
EXTRA_SESSIONS = frozenset(pd.to_datetime(["2026-02-01"]))


def calendar(start, end):
    dates = pd.date_range(start, end)
    return dates[[t in EXTRA_SESSIONS or
                  (is_nse_trading_day(t.date()) and t not in HOLIDAYS_2025)
                  for t in dates]]


def read_cash(cash, delivery):
    con = duckdb.connect()
    try:
        con.execute("SET threads=2")
        # Explicit current-day identifiers only; no final constituent list or
        # future symbol/ISIN crosswalk. Exclude ambiguous symbol-date delivery joins.
        df = con.execute("""
            WITH c AS (
              SELECT CAST(date AS DATE) AS date, symbol, isin, open, high, low, close,
                     prev_close, traded_value, volume
              FROM read_parquet(?) WHERE date BETWEEN '2025-07-01' AND ?
                AND series='EQ' AND security_class='FULLY_PAID_EQUITY'
              QUALIFY count(*) OVER (PARTITION BY date, isin)=1
                   AND count(*) OVER (PARTITION BY date, symbol)=1
            ), d AS (
              SELECT CAST(date AS DATE) AS date,symbol,delivery_pct
              FROM read_parquet(?) WHERE date BETWEEN '2025-07-01' AND ? AND series='EQ'
              QUALIFY count(*) OVER (PARTITION BY date, symbol)=1
            )
            SELECT c.*,d.delivery_pct FROM c LEFT JOIN d USING (date,symbol)
            ORDER BY isin,date
        """, [str(cash), END, str(delivery), END]).df()
    finally:
        con.close()
    df["date"] = pd.to_datetime(df.date).dt.normalize()
    return df


def add_actions(frame, ca):
    """Use exchange ex-date records only for realized paths; no future membership.

    Unparsed price-changing events and ambiguous duplicate actions invalidate the
    affected step. Exact-ISIN discontinuities remain unknown, never forward-filled.
    """
    actions = ca.copy()
    actions["date"] = pd.to_datetime(actions.ex_date).dt.normalize()
    actions = actions[actions.date.between("2025-07-01", END)]
    actions = actions.drop_duplicates(["isin", "date", "subject"])
    parsed = pd.DataFrame(actions.subject.map(parse_corporate_action_subject).tolist(), index=actions.index)
    actions = actions.join(parsed)
    actions["factor"] = actions.split_factor * actions.bonus_factor
    uncertain = actions.subject.str.contains(r"split|sub.?divisi|bonus|merger|demerger|rights|dividend|reduction|consolidat", case=False, regex=True, na=False)
    actions["unknown"] = actions.is_demerger | actions.is_rights | (uncertain & actions.action_types.eq("OTHER"))
    actions["unknown"] |= (
        (actions.subject.str.contains(r"split|sub.?divisi|consolidat", case=False, na=False) & actions.split_factor.eq(1)) |
        (actions.subject.str.contains("bonus", case=False, na=False) & actions.bonus_factor.eq(1)) |
        (actions.subject.str.contains("dividend", case=False, na=False) & actions.dividend_cash.eq(0))
    )
    # Price-changing events whose ISIN does not match the cash row are unknown.
    # Do not infer an identity link from a symbol or from later security records.
    changing = actions[uncertain]
    exact = frame[["symbol", "date", "isin"]].merge(
        changing[["symbol", "date", "isin"]].drop_duplicates(),
        on=["symbol", "date"], suffixes=("", "_event"))
    unmatched = exact.loc[exact["isin"].ne(exact.isin_event), ["isin", "date"]].drop_duplicates()
    unmatched["mismatched_action"] = True
    # Distinct records with identical economic terms should not compound twice.
    actions = actions.drop_duplicates(["isin", "date", "factor", "dividend_cash", "unknown"])
    events = actions.groupby(["isin", "date"]).agg(factor=("factor", "prod"), dividend=("dividend_cash","sum"),
                                                     unknown=("unknown","any"))
    out = frame.merge(events.reset_index(), how="left", on=["isin", "date"], validate="one_to_one")
    out["factor"] = out.factor.fillna(1)
    out["dividend"] = out.dividend.fillna(0)
    out = out.merge(unmatched, how="left", on=["isin", "date"], validate="one_to_one")
    out["unknown"] = out.unknown.eq(True) | out.pop("mismatched_action").eq(True)
    return out.sort_values(["isin", "date"]).reset_index(drop=True)


def features(frame, dates):
    out = frame.copy()
    out["sid"] = dates.get_indexer(out.date)
    out = out[out.sid.ge(0)].copy()
    out = out.sort_values(["isin", "sid"]).reset_index(drop=True)
    if out.duplicated(["isin", "sid"]).any():
        raise ValueError("duplicate stock/session")
    gr = out.groupby("isin", sort=False)
    previous = gr.close.shift()
    adjacent = out.sid.sub(gr.sid.shift()).eq(1)
    valid = out[["open", "high", "low", "close"]].gt(0).all(axis=1) & (out.high >= out.low)
    ret = (out.close * out.factor + out.dividend) / previous - 1
    # Extreme unexplained price moves and non-exact observations are unverified.
    good = adjacent & valid & ~out.unknown & np.isfinite(ret) & ret.gt(-.8) & ret.lt(1.)
    out["log_ret"] = np.log1p(ret.where(good))
    out["adv"] = gr.traded_value.transform(lambda x: x.rolling(20, min_periods=20).mean())
    out["delivery"] = gr.delivery_pct.transform(lambda x: x.where(x.between(0,100)).rolling(10,min_periods=10).mean())
    out["momentum"] = np.expm1(out.groupby("isin").log_ret.transform(lambda x:x.rolling(60,min_periods=60).sum()))
    eligible = (valid & (out.close >= 20) & (out.adv >= 2e7) & out.momentum.notna()
                & out.delivery.notna() & out.high.gt(out.low))
    out["eligible"] = eligible
    panel = out.loc[eligible, ["date","momentum","delivery"]]
    score = .70 * panel.groupby("date").delivery.rank(pct=True) + .30 * panel.groupby("date").momentum.rank(pct=True)
    out["score"] = score.reindex(out.index)
    return out


def outcomes(panel, h):
    """Entry next NSE Open; subsequent close-to-close adjusted total returns.

    No future exit availability in selection. Missing or unverified fills remain
    NaN and must be disclosed. No dividend entitlement on the entry ex-date.
    """
    g = panel.groupby("isin", sort=False)
    entry = g.open.shift(-1)
    entry_close = g.close.shift(-1)
    locked = g.high.shift(-1).le(g.low.shift(-1))
    gross = entry_close / entry
    exit_locked = g.high.shift(-h).le(g.low.shift(-h))
    valid = (g.sid.shift(-h) - panel.sid).eq(h) & entry.gt(0) & entry_close.gt(0) & ~locked & ~exit_locked
    for k in range(2, h + 1):
        step = g.log_ret.shift(-k)
        valid &= np.isfinite(step)
        gross *= np.exp(step)
    return (gross - 1).where(valid & np.isfinite(gross))


def evaluate(panel, dates):
    monthly, cohorts, legs = [], [], []
    for h in HORIZONS:
        realized = outcomes(panel,h)
        # The same dates define each phase. Do not let holdings cross the phase
        # boundary or allow a final exit after END.
        for phase, start, end in [("validation",START,"2026-05-06"),("replay",SPLIT,END)]:
            ds = dates[(dates >= start)&(dates<=end)]
            for day in ds[:-h:h]:
                candidates = panel.loc[panel.date.eq(day) & panel.eligible].copy()
                candidates["ret"] = realized.loc[candidates.index]
                candidates = candidates.sort_values(["score","isin"],ascending=[False,True])
                chosen = candidates.head(TOP).copy()
                base = candidates.ret
                r = chosen.ret
                valid = base.notna()
                ic = spearmanr(candidates.loc[valid,"score"], base.loc[valid]).statistic if valid.sum() >= 5 else np.nan
                cohorts.append(dict(horizon=h,phase=phase,date=str(day.date()),universe=len(base),selected=len(chosen),
                                    valid=int(r.notna().sum()),universe_valid=int(valid.sum()),ic=ic,
                                    gross_bps=r.mean()*1e4,universe_bps=base.mean()*1e4))
                chosen["phase"],chosen["horizon"] = phase,h
                legs.append(chosen[["date","symbol","isin","phase","horizon","score","ret"]])
    c = pd.DataFrame(cohorts)
    c["month"]=c.date.str[:7]
    c["excess_bps"] = c.gross_bps-c.universe_bps
    for (h,phase), part in c.groupby(["horizon","phase"]):
        for month, g in [("ALL",part), *list(part.groupby("month"))]:
            s = dict(horizon=int(h),phase=phase,month=month,cohorts=len(g),selected=int(g.selected.sum()),
                     valid=int(g.valid.sum()),active_cohorts=int(g.gross_bps.notna().sum()),
                     selected_coverage=g.valid.sum()/g.selected.sum() if g.selected.sum() else np.nan,
                     universe_coverage=g.universe_valid.sum()/g.universe.sum() if g.universe.sum() else np.nan,
                     gross_bps=g.gross_bps.mean(),universe_bps=g.universe_bps.mean(),
                     excess_bps=g.excess_bps.mean(),rank_ic=g.ic.mean())
            se = g.excess_bps.sem()
            s["excess_t"] = g.excess_bps.mean()/se if se > 0 else np.nan
            for cost in COSTS:
                net=g.gross_bps-cost
                se=net.sem()
                s[f"net{cost}"]=net.mean()
                s[f"t{cost}"]=net.mean()/se if se>0 else np.nan
                equity=np.r_[0,net.dropna().cumsum()]
                s[f"drawdown{cost}_bps"]=np.max(np.maximum.accumulate(equity)-equity) if len(equity)>1 else np.nan
            monthly.append(s)
    return pd.DataFrame(monthly),c,pd.concat(legs,ignore_index=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("cash","delivery","actions","out"):
        p.add_argument("--"+key,required=True,type=Path)
    a=p.parse_args()
    d=calendar("2025-07-01",END)
    inputs=[a.cash,a.delivery,a.actions]
    hashes=fingerprint(inputs,a.cash.parent)
    raw = read_cash(a.cash, a.delivery)
    for label, observed in [("cash", raw.date), ("delivery", raw.loc[raw.delivery_pct.notna(), "date"])]:
        observed = pd.DatetimeIndex(observed.unique())
        if len(d.difference(observed)) or len(observed.difference(d)):
            raise ValueError(f"{label} dates disagree with historical NSE calendar: "
                             f"missing={d.difference(observed).tolist()}, extra={observed.difference(d).tolist()}")
    panel=features(add_actions(raw,pd.read_parquet(a.actions)),d)
    summary,cohorts,legs=evaluate(panel,d)
    if hashes!=fingerprint(inputs,a.cash.parent):
        raise RuntimeError("source changed")
    a.out.mkdir(parents=True,exist_ok=False)
    summary.to_csv(a.out/"summary.csv",index=False)
    cohorts.to_csv(a.out/"cohorts.csv",index=False)
    legs.to_parquet(a.out/"legs.parquet",index=False)
    (a.out/"manifest.json").write_text(json.dumps(dict(inputs=hashes, research_only=True,
        approved=False, score="70% delivery MA10 rank + 30% 60-session total-return rank",
        universe="EQ fully paid, exact ISIN, >= INR20, >= INR2cr ADV20", top=TOP,
        dates=[START,SPLIT,END], horizons=HORIZONS,costs=COSTS,
        session_calendar="NSE/CMTR/65587; NSE/CMTR/72349; archive session dates checked",
        code=fingerprint([Path(__file__)], Path(__file__).parent),
        caveats=["publication timestamps for date-level delivery not verified; assume available by next open",
                 "missing or blocked legs remain unresolved; conditional returns are descriptive",
                 "non-overlapping cohorts within each horizon; fixed notional daily costs",
                 "historical replay dates already observed in prior research"]),indent=2))
    print(summary[summary.month.eq("ALL")].to_string(index=False))


if __name__=="__main__":
    main()
