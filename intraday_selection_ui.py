"""Read-only Streamlit view of the last verified after-hours report."""
import json
from datetime import datetime

import pandas as pd
import streamlit as st

from intraday_selection_audit import LATEST, POLICY, WINDOW, digest, encode
from market_session_guard import IST, latest_auditable_nse_session
from nse_trading_calendar import next_trading_day
from prediction_universe import _download_bytes, authoritative_roster


@st.cache_data(ttl=120, show_spinner=False)
def load_report(_store):
    return json.loads(_download_bytes(_store, LATEST) or b"{}")


def comparison(days):
    results = []
    for key, name in [("adjusted", "Symbol adjusted"), ("pooled", "Pooled"),
                      ("random", "Matched random"), ("liquidity", "Liquid universe")]:
        rows = pd.DataFrame([d[key] for d in days])
        missing = rows.result.eq("UNRESOLVED").sum()
        record = {"Method": name, "Trades": int(rows.result.eq("SIMULATED").sum()),
                  "Unresolved": int(missing)}
        if not missing:
            for slip in (5, 10):
                pnl = rows[f"net{slip}"]
                equity = pnl.cumsum()
                record[f"Net ₹ · {slip} bps"] = round(pnl.sum(), 2)
                record[f"Drawdown ₹ · {slip} bps"] = round((equity.cummax().clip(lower=0) - equity).max(), 2)
        results.append(record)
    return pd.DataFrame(results)


def render(report, now):
    st.title("Intraday selection")
    st.caption("NSE cash  /  After-hours research  /  IST")
    st.info("NO_TRADE  ·  Watch only. Broker eligibility is unverified. Live signals stay unchanged.")
    session = latest_auditable_nse_session(now)
    target = next_trading_day(session)
    if not report:
        st.warning("Waiting for the first evening report.")
        return
    roster = authoritative_roster()
    if (report.get("session") != session.isoformat() or report.get("target") != target.isoformat()
            or report.get("policy") != POLICY or report.get("action") != "NO_TRADE"
            or len(roster) != 500 or report.get("roster_hash") != digest(encode(roster))):
        st.warning(f"Report unavailable or out of date. Waiting for {session:%d %b %Y}.")
        return
    st.subheader(f"Watchlist for {target:%A, %d %b %Y}")
    st.caption(f"Based on the {session:%d %b} close · Current 500-symbol roster")
    if report["status"] == "DATA_BLOCKED":
        st.error("DATA_BLOCKED · " + report["reason"])
        if report.get("coverage"):
            st.dataframe(pd.DataFrame(report["coverage"]), hide_index=True, width="stretch")
        return
    coverage = pd.DataFrame(report["coverage"])
    if (report["status"] not in ("WARMING", "WATCH_ONLY", "NO_SELECTION")
            or sorted(coverage.symbol) != roster):
        st.error("Invalid report. Watchlist hidden.")
        return
    a, b, c = st.columns(3)
    a.metric("Sessions", f"{report['history_days']} / {WINDOW}")
    b.metric("Names scored", f"{(coverage.eligible > 0).sum()} / 500")
    c.metric("Close prices", f"{coverage.close_available.sum()} / 500")
    if report["status"] == "WARMING":
        st.progress(report["history_days"] / WINDOW)
        st.write("Building the calibration window. No names ranked yet.")
    elif report["status"] == "WATCH_ONLY" and report["shortlist"]:
        picks = pd.DataFrame(report["shortlist"])
        picks.index = range(1, len(picks) + 1)
        st.dataframe(picks[["symbol", "side", "days", "score", "lower", "upper"]].rename(columns={
            "symbol": "Symbol", "side": "Side", "days": "Days", "score": "Score (bps)",
            "lower": "Low (bps)", "upper": "High (bps)"}), width="stretch")
        st.caption("Ranked by frequency-weighted estimated net return. Bounds describe historical "
                   "mean returns before accounting for multiple comparisons.")
    else:
        st.write("No symbols met the evidence requirements. The list stays empty.")
    st.caption("Serving modes · " + ", ".join(report["modes"]))
    replay, calibration, quality = st.tabs(["Backtest", "Calibration", "Coverage"])
    with replay:
        st.subheader("Next-session results")
        st.caption("₹25,000 · One position · 11:30 decision → 11:35 entry → 15:10 exit. "
                   "Estimated ProZero fees plus round-trip slippage. Cash earns ₹0.")
        days = report["evaluation"]
        if days:
            st.dataframe(comparison(days), hide_index=True, width="stretch")
            st.caption(f"Watchlist covered {sum(d['captured'] for d in days)} of "
                       f"{sum(d['opportunities'] for d in days)} qualifying signals. "
                       "Matched random uses one seeded comparison per day.")
            st.caption(f"{days[0]['session']} to {days[-1]['session']} · Totals are withheld "
                       "for methods with unresolved trades.")
            st.dataframe(pd.DataFrame([{"Session": d["session"], **d["adjusted"]} for d in days][::-1]),
                         hide_index=True, width="stretch")
        else:
            st.write("Results appear after the first frozen list reaches its next close.")
        st.caption(f"Latest session · {report['opportunities']} opportunities · "
                   f"{report['unresolved']} unresolved")
    with calibration:
        st.subheader("15:30 forecast accuracy")
        st.caption("All valid forecasts from the latest session, grouped by hour and lower probability "
                   "band (%). Predicted and observed rates are fractions. Lower Brier scores are better.")
        st.metric("Brier score", f"{report['brier']:.4f}")
        st.dataframe(pd.DataFrame(report["reliability"]), width="stretch", hide_index=True)
    with quality:
        st.subheader("Forecast coverage")
        st.caption("Counts per symbol across 75 pre-close slots. Quote times reflect collector observations.")
        st.dataframe(pd.DataFrame(report["reasons"].items(), columns=["Reason", "Rows"]),
                     hide_index=True, width="stretch")
        query = st.text_input("Find a symbol").strip().upper()
        st.dataframe(coverage[coverage.symbol.str.contains(query, regex=False)], hide_index=True, width="stretch")
        with st.expander("Report details"):
            st.json({k: report[k] for k in ("policy", "cutoff", "models", "roster_hash",
                                             "source_hash", "calibration_id")})


def page(get_store):
    try:
        report = load_report(get_store())
    except Exception:
        st.error("Intraday selection · Drive report unavailable. NO_TRADE.")
        return
    try:
        render(report, datetime.now(IST))
    except (KeyError, TypeError, ValueError, AttributeError):
        st.error("Incomplete selection report. NO_TRADE.")
