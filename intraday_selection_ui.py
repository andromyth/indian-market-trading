"""Read-only Streamlit view of the last verified after-hours report."""
import gzip
import json
from datetime import datetime

import pandas as pd
import streamlit as st

import intraday_session_timing as timing
import intraday_selection_research as research
import intraday_selection_horizon as horizon
import intraday_selection_pooled as pooled
import intraday_selection_net_diagnostics as netdiag
import intraday_selection_morning as morning
import intraday_selection_funnel as funnel
from intraday_selection_audit import LATEST, POLICY, WINDOW, digest, encode
from market_session_guard import IST, latest_auditable_nse_session
from nse_trading_calendar import next_trading_day
from prediction_universe import PREDICTIONS_ROOT, _download_bytes, authoritative_roster


@st.cache_data(ttl=120, show_spinner=False)
def load_report(_store):
    report = json.loads(_download_bytes(_store, LATEST) or b"{}")
    study = report.get("timing", {})
    # Existing reports predate per-cell diagnostics. A checksummed saved state
    # can still identify dates, without modifying or re-running the replay.
    if study.get("state_path") and "unresolved_details" not in study:
        try:
            payload = _download_bytes(_store, study["state_path"])
            if payload and digest(payload) == study.get("state_hash"):
                state = json.loads(gzip.decompress(payload))
                if state["through"] == report["session"] and state["roster_hash"] == report["roster_hash"]:
                    study["unresolved_details"] = timing.summary(state["days"])["unresolved_details"]
        except (OSError, ValueError, KeyError, TypeError):
            pass  # Historical details are optional; primary report remains intact.
    return report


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


def clock(slot):
    return f"{slot[:2]}:{slot[2:]}"


def show_board(rows, frozen, slot):
    if not rows:
        st.caption("No qualifying names at this time.")
        return
    leaders = pd.DataFrame(rows)
    selected = timing.matches(leaders, frozen)
    horizon = {} if selected.empty else selected.groupby("symbol").minutes.apply(
        lambda group: ", ".join(map(str, group))).to_dict()
    st.caption(f"{clock(slot)} decision → {clock(timing.ENTRY[slot])} simulated entry. "
               + ("Opening move from the prior close." if slot < "0930" else "Forecast to 15:30."))
    st.dataframe(pd.DataFrame({
        "Rank": leaders["rank"], "Symbol": leaders.symbol, "Side": leaders.side,
        "Price ₹": leaders.price, "Magnitude (bps)": leaders.strength.round(1),
        "Qualified holds (min)": [horizon.get(symbol, "—") for symbol in leaders.symbol],
    }), hide_index=True, width="stretch")


def current_board(manifest, now, roster):
    """Never carry the preceding slot or a late recovery into the current slot."""
    current = pd.Timestamp(now).tz_convert(IST)
    slot = current.floor("5min")
    payload = manifest.get("selection_research") or {}
    if (manifest.get("status") != "STORED" or payload.get("action") != "NO_TRADE"
            or payload.get("version") != timing.VERSION or payload.get("slot") not in timing.PERIOD
            or payload["slot"] != slot.strftime("%H%M")
            or pd.Timestamp(manifest.get("cycle_minute_ist")) != slot
            or not slot <= pd.Timestamp(manifest.get("finished_at_utc")) <= current
            or payload.get("roster_hash") != digest(encode(roster))
            or any(row["slot"] != payload["slot"] or row["symbol"] not in roster for row in payload["rows"])):
        return None
    return payload


@st.fragment(run_every=60)
def live_view(get_store, report):
    now = datetime.now(IST)
    if now.date().isoformat() != report["target"]:
        return
    if now.strftime("%H%M") >= "1440":
        st.caption("Entry window closed. Existing simulations exit by 15:10.")
        return
    if now.strftime("%H%M") < "0915":
        return
    st.subheader("Current five-minute ranking")
    try:
        manifest = json.loads(_download_bytes(get_store(), f"{PREDICTIONS_ROOT}/latest_manifest.json") or b"{}")
        board = current_board(manifest, datetime.now(IST), authoritative_roster())
    except Exception:
        board = None
    if board is None:
        st.caption("Waiting for a verified current-slot ranking.")
        return
    show_board(board["rows"], report.get("timing", {}).get("next_profile", []), board["slot"])


def timing_view(report):
    study = report.get("timing")
    if not study or study.get("version") != timing.VERSION:
        st.caption("Session timing will appear after the next full audit.")
        return
    st.subheader("Decision window × holding period")
    st.caption(f"{study['sessions']} sessions evaluated · {study['history_days']} of {WINDOW} "
               "sessions in calibration. Each cell simulates its own ₹25,000 account. "
               "Do not add cells together.")
    if "usable_history_days" in study:
        st.caption(f"{study['usable_history_days']} sessions with usable ranked observations in the history. "
                   f"{study.get('rotation_eligible_sessions', study['sessions'])} sessions had a complete decision sequence for rotation.")
    support = study.get("calibration_support") or study.get("backfill", {}).get("calibration_support")
    if support:
        st.caption(f"Most observed dates for an exact profile: {support['max_settled_dates_per_profile']} / "
                   f"{support['minimum_dates']} required. Model versions are not pooled.")
    if study.get("backfill"):
        details = study["backfill"]
        with st.expander("Historical replay coverage"):
            st.dataframe(pd.DataFrame([{"Window start": clock(k), "Complete sessions": v}
                                       for k, v in details["complete_period_counts"].items()]),
                         hide_index=True, width="stretch")
            st.caption("Missing, ambiguous and late decision files exclude their entire window. "
                       "Native candle closes are an independent price-proxy sensitivity, not part of the watchlist calibration.")
            if "settled_forecasts" in details:
                st.caption(f"{details['settled_forecasts']:,} settled forecasts across the replay, including "
                           f"{details['verified_archive_close_sessions']} sessions with verified archive close labels.")
            if details.get("benchmark_coverage"):
                st.markdown("**11:30 benchmark by date**")
                st.dataframe(pd.DataFrame(details["benchmark_coverage"]), hide_index=True, width="stretch")
            if details.get("audit_path"):
                st.caption("Drive audit: " + details["audit_path"])
    method = st.radio("Selection rule", ["Raw ranking", "Calibrated"], horizontal=True)
    basis = "raw" if method == "Raw ranking" else "calibrated"
    a, b = st.columns(2)
    metric = a.selectbox("Show", ["Net ₹", "Trades", "Drawdown ₹", "Wins", "Unresolved", "Rejected"])
    slip = b.selectbox("Round-trip slippage", ["10", "5"], format_func=lambda s: s + " bps")
    field = {"Net ₹": "net", "Drawdown ₹": "drawdown"}.get(metric, metric.lower())
    entries = {(r["period"], r["minutes"]): r[slip] for r in study["grid"] if r["method"] == basis}
    table = []
    for start, end in timing.WINDOWS:
        row = {"IST": f"{clock(start)}–{clock(end)}"}
        for h in timing.HORIZONS:
            item = entries[start, h]
            value = item[field]
            if field in ("net", "drawdown"):
                value = (f"Pending ({item['unresolved']} unresolved)" if value is None
                         else f"{value:,.2f} ({item['trades']} trades)" if item["trades"] else "—")
            row[f"{h}m"] = value
        table.append(row)
    st.dataframe(pd.DataFrame(table), hide_index=True, width="stretch")
    st.caption("First qualifying decision per window and duration. A dash means no fills. "
               "Pending means a price is missing. The final decision is 14:35. "
               "Holds that would end after 15:10 are excluded. Figures include the number of settled trades.")
    if any(r[slip]["unresolved"] for r in study["grid"] if r["method"] == basis):
        with st.expander("Unresolved simulations · dates and prices"):
            issues = [r for r in study.get("unresolved_details", []) if r["method"] == basis]
            if issues:
                detail = pd.DataFrame(issues).reindex(columns=[
                    "session", "symbol", "side", "period", "minutes", "decision",
                    "entry", "exit", "issue", "entry_quote", "exit_quote"])
                st.dataframe(detail, hide_index=True, width="stretch")
                if detail.symbol.isna().any():
                    st.caption("Older replay records contain dates and holds only. Exact symbols and prices "
                               "require a fresh historical replay; blank fields are not inferred.")
            else:
                st.caption("Details are unavailable in this older report. A fresh replay can recover them.")
    if support:
        with st.expander("Calibration evidence by model version"):
            st.dataframe(pd.DataFrame(support["model_version_days"].items(), columns=["Model version", "Dates"]),
                         hide_index=True, width="stretch")
    st.markdown("#### One position at a time")
    st.caption("Uses only previous sessions’ calibration. One rotation to a different name "
               "is allowed after a profitable exit. Estimated ProZero costs included.")
    results = study["rotation"]
    st.dataframe(pd.DataFrame([{"Slippage": s + " bps", "Trades": r["trades"], "Wins": r["wins"],
                                "Net ₹": r["net"], "Drawdown ₹": r["drawdown"],
                                "Unresolved": r["unresolved"]} for s, r in results.items()]),
                 hide_index=True, width="stretch")
    if study["latest_rotation"][slip]:
        st.dataframe(pd.DataFrame(study["latest_rotation"][slip]), hide_index=True, width="stretch")
    st.markdown(f"#### Conditional watchlist · {report['target']}")
    picks = study["next_profile"]
    if picks:
        st.dataframe(pd.DataFrame([{"From": clock(p["period"]), "Symbol": p["symbol"], "Side": p["side"],
                                    "Hold (min)": p["minutes"], "Days": p["days"],
                                    "Net estimate (bps)": round(p["score"], 2)} for p in picks]),
                     hide_index=True, width="stretch")
    else:
        st.write("No combination has qualified yet.")
    st.caption(f"At least {timing.MIN_DAYS} distinct usable dates and a positive lower bound at "
               "10 bps are required. Each name must qualify again at the decision time. "
               "Multiple comparisons can produce apparent winners.")
    with st.expander(f"Review five-minute rankings · {report['session']}"):
        slot = st.selectbox("Decision time", list(timing.PERIOD), format_func=clock)
        show_board([r for r in study["leaders"] if r["slot"] == slot], study["evaluated_profile"], slot)
        outcomes = study["outcomes"].get(slot, [])
        if outcomes:
            by_symbol = {}
            for row in outcomes:
                net = row["net" + slip]
                by_symbol.setdefault(row["symbol"], {})[f"{row['minutes']}m"] = (
                    f"{net:,.2f}" if net is not None else row["result"].title())
            st.caption(f"Simulated net ₹ at {slip} bps for this slot. Each hold is a separate test.")
            st.dataframe(pd.DataFrame([{"Symbol": name, **values} for name, values in by_symbol.items()]),
                         width="stretch", hide_index=True)



@st.cache_data(ttl=120, show_spinner=False)
def load_research(_store):
    return json.loads(_download_bytes(_store, research.LATEST) or b"{}")


def research_view(get_store, session, roster):
    st.subheader("Historical archive research")
    st.caption("Independent walk-forward baseline · not original forecasts, not an active watchlist.")
    if get_store is None:
        return
    try:
        study = load_research(get_store())
    except Exception:
        st.warning("Archive research report unavailable.")
        return
    try:
        if not study:
            st.info("Waiting for the first archive research workflow.")
            return
        if (study["policy"] != research.POLICY or study["action"] != "NO_TRADE"
                or study["source"] != "ARCHIVED_OHLCV_RESEARCH"
                or study["roster_hash"] != digest(encode(roster))):
            raise ValueError("RESEARCH_REPORT_MISMATCH")
        if study["session"] != session.isoformat() or study["status"] != "RESEARCH_ONLY":
            st.warning("Historical research is stale or incomplete. Do not use for today's selection.")
        st.caption(f"Archive evaluation: {study['evaluation_start']} to {study['session']}")
        a, b, c = st.columns(3)
        a.metric("Reconstructed benchmark days", f"{study['benchmark_days']} / {WINDOW}")
        b.metric("Archive symbols", f"{study['symbols_read']} / {study['symbols_requested']}")
        c.metric("Prior calibration ready", f"{study['benchmark_calibrated_sessions']} / {WINDOW}")
        st.caption("These dates never count towards the original 11:30 benchmark.")
        st.markdown("#### 11:30 benchmark · ₹25,000")
        st.dataframe(pd.DataFrame([{"Rule": label, "Slippage": s + " bps",
                                    "Sessions": study["benchmark"][key]["evaluated_sessions"], **totals}
                                   for key, label in [("liquidity", "Raw"), ("adjusted", "Symbol adjusted"),
                                                      ("pooled", "Pooled")]
                                   for s in ("5", "10")
                                   for totals in [study["benchmark"][key][s]]]),
                     hide_index=True, width="stretch")
        st.markdown("#### Session timing · each cell is a separate account")
        method = st.radio("Research ranking", ["Raw", "Calibrated"], horizontal=True, key="archive_method").lower()
        slip = st.selectbox("Research round-trip slippage (bps)", ["10", "5"], key="archive_slip")
        lookup = {(r["period"], r["minutes"]): r[slip] for r in study["grid"] if r["method"] == method}
        rows = []
        for start, end in timing.WINDOWS:
            record = {"IST": f"{clock(start)}–{clock(end)}"}
            for h in timing.HORIZONS:
                item = lookup[start, h]
                record[f"{h}m"] = ("Pending" if item["net"] is None else
                                     f"{item['net']:,.2f} ({item['trades']})" if item["trades"] else "—")
            rows.append(record)
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.caption("Net ₹ (settled trade count). Earliest decision uses the completed 09:20 bar.")
        st.markdown("#### Single-position profit-gated rotation")
        st.dataframe(pd.DataFrame([{"Slippage": s + " bps", **r} for s, r in study["rotation"].items()]),
                     hide_index=True, width="stretch")
        with st.expander("Archive coverage, fit cutoffs and limitations"):
            st.dataframe(pd.DataFrame(study["coverage"]), hide_index=True, width="stretch")
            for limitation in study["limitations"]:
                st.write("• " + limitation)
    except (KeyError, ValueError, TypeError, AttributeError, OSError):
        st.warning("Archive research report unavailable or invalid.")


@st.cache_data(ttl=120, show_spinner=False)
def load_horizon(_store):
    return json.loads(_download_bytes(_store, horizon.LATEST) or b"{}")


def agreed_profiles(board, profiles):
    """Match observed direction only, not pretend the historical model is served."""
    slot = board["slot"]
    names = {(r["symbol"], r["side"]) for r in board["rows"]}
    version = horizon.POLICY + ("-open" if slot == "0915" else "-bar")
    return sorted([p for p in profiles if p["period"] == timing.PERIOD[slot]
                   and p["model_version"] == version
                   and (p["symbol"], p["side"]) in names
                   and (slot, p["minutes"]) in timing.EXITS],
                  key=lambda p: (-p["score"], p["symbol"], p["minutes"]))


def profile_table(profiles):
    return pd.DataFrame([{"Symbol": p["symbol"], "Side": p["side"], "From": clock("0920" if p["period"] == "0915" and p["model_version"].endswith("-bar") else p["period"]),
                          "Hold (min)": p["minutes"], "Days": p["days"],
                          "Net estimate (bps)": p["score"], "Lower bound (bps)": p["lower"]}
                         for p in profiles])


@st.fragment(run_every=60)
def selector_live(get_store, study, roster):
    now = datetime.now(IST)
    if now.date().isoformat() != study["target"] or now.strftime("%H%M") < "0915":
        st.caption("Current-slot comparison begins at 09:15 IST on the target session.")
        return
    if now.strftime("%H%M") >= "1440":
        st.caption("Entry window closed; simulated exits no later than 15:10.")
        return
    st.markdown("#### Current-slot direction agreement")
    try:
        manifest = json.loads(_download_bytes(get_store(), f"{PREDICTIONS_ROOT}/latest_manifest.json") or b"{}")
        board = current_board(manifest, datetime.now(IST), roster)
    except Exception:
        board = None
    if board is None:
        st.info("Waiting for a fresh, verified five-minute observation.")
        return
    picks = agreed_profiles(board, study["conditional_profiles"])
    st.caption(f"{clock(board['slot'])} IST · verified current direction only. "
               "The new horizon model is not served live; this is not a trade signal.")
    if picks:
        st.dataframe(profile_table(picks), hide_index=True, width="stretch")
    else:
        st.write("No qualified historical profile agrees with the current ranking.")
    if board["rows"]:
        leaders = pd.DataFrame(board["rows"])
        st.dataframe(leaders[["rank", "symbol", "side", "price", "strength"]],
                     hide_index=True, width="stretch")


def selector_view(get_store, session, roster):
    st.subheader("Daily stock / time selector")
    st.caption("09:15–14:35 IST · ₹25,000 · 5–60 min holds · at most one position, "
               "one different-symbol rotation after a profitable exit · last exit 15:10.")
    if get_store is None:
        st.info("Waiting for the first horizon research report.")
        return
    try:
        study = load_horizon(get_store())
        if not study:
            st.info("Waiting for the first horizon research workflow.")
            return
        if (study["policy"] != horizon.POLICY or study["action"] != "NO_TRADE"
                or study["source"] != "ARCHIVED_OHLCV_HORIZONS"
                or study["roster_hash"] != digest(encode(roster)) or len(roster) != 500):
            raise ValueError("HORIZON_REPORT_MISMATCH")
        fresh = (study["session"] == session.isoformat()
                 and study["target"] == next_trading_day(session).isoformat())
        qualified = (fresh and study["status"] == "RESEARCH_WATCH_ONLY"
                     and study["block_gate_passed"] and study["complete_roster"]
                     and study["full_opening_history"]
                     and study["vix"].get("target_prior_close") is not None)
        st.caption(f"Through {study['session']} · target {study['target']} · archived prices, not live fills.")
        a, b, c = st.columns(3)
        a.metric("Evaluation sessions", f"{study['evaluation_days']} / {horizon.EVAL_DAYS}")
        b.metric("Archive symbols", f"{study['symbols_read']} / {study['symbols_requested']}")
        c.metric("Prior profiles", study["profile_count"])
        vix = study["vix"]
        st.caption(f"Prior-session India VIX: {vix['available_days']} / {vix['requested_days']} dates. "
                   "No same-day close or stale carry.")
        if vix.get("target_prior_close") is None:
            st.warning("Target-session prior VIX is missing; conditional list disabled.")
        if not fresh:
            st.warning("Stale report. Today's conditional list is disabled.")
        elif not qualified:
            st.warning("NO_QUALIFIED_POLICY · No stock/time combination authorized by the research gate.")
        else:
            st.markdown("#### Conditional research watchlist")
            st.dataframe(profile_table(study["conditional_profiles"]), hide_index=True, width="stretch")
            st.caption("Historical estimates only. A fresh direction match is required; no horizon model is served live.")
        if fresh:
            selector_live(get_store, {**study, "conditional_profiles":
                                      study["conditional_profiles"] if qualified else []}, roster)
        st.markdown("#### Walk-forward single-account results")
        st.dataframe(pd.DataFrame([{"Slippage (bps)": s, **r} for s, r in study["rotation"].items()]),
                     hide_index=True, width="stretch")
        st.caption("Each consecutive 30-session block requires at least 10 settled trades, "
                   "positive net at 10 bps, and no unresolved trades. This is a research gate, not proof of profit.")
        st.dataframe(pd.DataFrame(study["blocks"]), hide_index=True, width="stretch")
        st.markdown("#### Historical stock × time × holding period")
        st.caption("Independent cell leaders at 10 bps. Do not add their P&L together.")
        method = st.radio("Historical selection", ["Calibrated", "Raw"], horizontal=True, key="horizon_method")
        rows = pd.DataFrame([r for r in study["cell_symbols"] if r["method"] == method.lower()])
        query = st.text_input("Find historical symbol", key="horizon_symbol").strip().upper()
        if not rows.empty:
            rows = rows.loc[rows.symbol.str.contains(query, regex=False)]
            rows = rows.sort_values(["trades", "net", "symbol"], ascending=[False, False, True])
            rows["period"] = rows.period.map(clock)
            st.dataframe(rows.drop(columns="method"), hide_index=True, width="stretch")
        else:
            st.caption("No settled candidates for this rule.")
        with st.expander("Independent window and horizon results"):
            grid = pd.DataFrame([{"Window": clock(r["period"]), "Hold (min)": r["minutes"], **r["10"]}
                                 for r in study["grid"] if r["method"] == method.lower()])
            st.dataframe(grid, hide_index=True, width="stretch")
        with st.expander("Historical profiles and data quality"):
            if study["research_profiles"]:
                st.dataframe(profile_table(study["research_profiles"]), hide_index=True, width="stretch")
            st.dataframe(pd.DataFrame(study["coverage"]), hide_index=True, width="stretch")
            for limitation in study["limitations"]:
                st.write("• " + limitation)
    except (KeyError, ValueError, TypeError, AttributeError, OSError):
        st.warning("Horizon research report unavailable or invalid. NO_TRADE.")



@st.cache_data(ttl=120, show_spinner=False)
def load_pooled(_store):
    return json.loads(_download_bytes(_store, pooled.LATEST) or b"{}")


def pooled_view(get_store, session, roster):
    st.subheader("Pooled regime calibration")
    st.caption("09:15 onward · ₹25,000 · 5–60 minute holds · independent research, no live serving.")
    if get_store is None:
        st.info("Waiting for the first pooled calibration workflow.")
        return
    try:
        study = load_pooled(get_store())
        if not study:
            st.info("Waiting for the first pooled calibration workflow.")
            return
        if (study["policy"] != pooled.POLICY or study["action"] != "NO_TRADE"
                or study["source"] != "ARCHIVED_OHLCV_POOLED"
                or study["roster_hash"] != digest(encode(roster)) or len(roster) != 500
                or study["conditional_profiles"]):
            raise ValueError("POOLED_REPORT_MISMATCH")
        st.caption(f"Through {study['session']} · {study['symbols_read']} / {study['symbols_requested']} files · "
                   f"{study['evaluation_days']} retrospective sessions. No orders or watchlist.")
        if study["session"] != session.isoformat():
            st.warning("Historical report is not current.")
        if study["historical_gate_passed"]:
            st.info("Historical gate passed; prospective validation still required. NO_TRADE.")
        else:
            st.warning(f"{study['status']} · No qualified pooled policy.")
        st.caption(f"Frozen baseline: {study['frozen_baseline_check']} · target VIX regime: "
                   f"{study['target_regime'] or 'missing'}")
        slippage = st.selectbox("Round-trip slippage (bps)", ["10", "5"], key="pooled_slip")
        comparisons, blocks = [], []
        for cohort, policies in study["comparison"].items():
            for method, stats in policies.items():
                comparisons.append({"Window": cohort, "Method": method, "Start": stats["start"],
                                    "End": stats["end"], **stats["rotation"][slippage]})
                for block in stats["blocks"]:
                    blocks.append({"Window": cohort, "Method": method, **block})
        st.markdown("#### Same forecasts, two selection policies")
        st.dataframe(pd.DataFrame(comparisons), hide_index=True, width="stretch")
        st.markdown("#### 30-session consistency · 10 bps")
        st.dataframe(pd.DataFrame(blocks), hide_index=True, width="stretch")
        st.caption("Gate: ≥10 settled trades, positive net, zero unresolved in every block; "
                   "pooled must beat the symbol policy in both disjoint cohorts.")
        st.markdown("#### Historical group evidence")
        if study["research_groups"]:
            groups = pd.DataFrame(study["research_groups"])
            groups["period"] = groups.period.map(clock)
            st.dataframe(groups, hide_index=True, width="stretch")
        else:
            st.caption("No exact VIX regime / horizon group met the prior evidence gate.")
        with st.expander("Independent time window × hold results"):
            cells = [{"Method": "Pooled" if r["method"] == "calibrated" else "Raw",
                      "Window": clock(r["period"]), "Hold (min)": r["minutes"], **r[slippage]}
                     for r in study["grid"]]
            st.caption("Independent cell accounts, 150 sessions. Never sum their P&L.")
            st.dataframe(pd.DataFrame(cells), hide_index=True, width="stretch")
        with st.expander("Selected historical symbols at 10 bps"):
            symbols = [{"Window": c, "Method": m, **row}
                       for c, policies in study["comparison"].items()
                       for m, stats in policies.items() for row in stats["rotation_symbols"]]
            st.dataframe(pd.DataFrame(symbols), hide_index=True, width="stretch")
        with st.expander("Archive coverage and limitations"):
            st.dataframe(pd.DataFrame(study["coverage"]), hide_index=True, width="stretch")
            for limitation in study["limitations"]:
                st.write("• " + limitation)
    except (KeyError, ValueError, TypeError, AttributeError, OSError):
        st.warning("Pooled research report unavailable or invalid. NO_TRADE.")



@st.cache_data(ttl=120, show_spinner=False)
def load_net_diagnostics(_store):
    return json.loads(_download_bytes(_store, netdiag.LATEST) or b"{}")


def net_diagnostics_view(get_store, session, roster):
    st.subheader("Net-return diagnostics")
    st.caption("Historical only · ₹25,000 · single position · 09:15–14:35 IST · exit by 15:10.")
    if get_store is None:
        st.info("Waiting for the first net-return diagnostics workflow.")
        return
    try:
        report = load_net_diagnostics(get_store())
        if not report:
            st.info("Waiting for the first net-return diagnostics workflow.")
            return
        if (report["policy"] != netdiag.POLICY or report["action"] != "NO_TRADE"
                or report["source"] != "ARCHIVED_OHLCV_NET_DIAGNOSTICS"
                or report["conditional_profiles"] or len(roster) != 500
                or report["roster_hash"] != digest(encode(roster))):
            raise ValueError("NET_DIAGNOSTICS_REPORT_MISMATCH")
        st.caption(f"Through {report['session']} · {report['evaluation_days']} evaluation sessions · "
                   f"frozen baseline: {report['frozen_baseline_check']}")
        if report["session"] != session.isoformat():
            st.warning("Frozen historical report, not today's selection.")
        if report["status"] != "RETROSPECTIVE_ONLY":
            st.warning(f"{report['status']} · comparison is not verified.")
        st.info("NO_TRADE · Neither raw nor calibrated research is a live signal.")
        slip = st.selectbox("Round-trip slippage (bps)", ["10", "5"], key="netdiag_slip")
        comparisons, blocks = [], []
        for cohort, methods in report["comparison"].items():
            for method, results in methods.items():
                comparisons.append({"Cohort": cohort, "Method": method, **results["rotation"][slip]})
                blocks.extend({"Method": method, **b} for b in results["blocks"])
        st.markdown("#### Single-account comparisons")
        st.dataframe(pd.DataFrame(comparisons), hide_index=True, width="stretch")
        with st.expander("30-session consistency at 10 bps"):
            st.dataframe(pd.DataFrame(blocks), hide_index=True, width="stretch")
        st.markdown("#### Why calibration rejected groups")
        variant = st.radio("Candidate rule", ["agreement", "net"], key="netdiag_variant", horizontal=True)
        diag = report["diagnostics"][variant]
        st.caption("Counts are group × prior-session cutoffs, not trades. Reasons can overlap "
                   "within a stage; later gates are checked only if earlier gates pass.")
        st.dataframe(pd.DataFrame([{"Reason or stage": k, "Count": v}
                                   for k, v in diag["total"].items()]), hide_index=True, width="stretch")
        with st.expander("Group-specific rejection counts"):
            st.dataframe(pd.DataFrame(diag["by_group"]), hide_index=True, width="stretch")
        with st.expander("Latest prior-window evidence"):
            st.dataframe(pd.DataFrame(diag["latest_groups"]), hide_index=True, width="stretch")
        st.markdown("#### 09:30–10:30 independent holding periods")
        st.caption("Previously identified window; exploratory only. Each hold uses its own account.")
        rows = [{"Cohort": cohort, "Hold (min)": r["minutes"], **r[slip]}
                for cohort, variants in report["morning_grid"].items() for r in variants[variant]]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        with st.expander("Coverage and limitations"):
            st.dataframe(pd.DataFrame(report["coverage"]), hide_index=True, width="stretch")
            for limitation in report["limitations"]:
                st.write("• " + limitation)
    except (KeyError, ValueError, TypeError, AttributeError, OSError):
        st.warning("Net-return diagnostics report unavailable or invalid. NO_TRADE.")


@st.cache_data(ttl=120, show_spinner=False)
def load_morning(_store):
    return json.loads(_download_bytes(_store, morning.LATEST) or b"{}")


def morning_view(get_store, roster):
    st.subheader("Frozen morning research")
    st.caption("09:15 monitoring · 09:30–10:30 decision window · 10-minute hold · ₹25,000.")
    if get_store is None:
        st.info("Waiting for the first frozen morning research workflow.")
        return
    try:
        report = load_morning(get_store())
        if not report:
            st.info("Waiting for the first frozen morning research workflow.")
            return
        if (report["policy"] != morning.POLICY or report["action"] != "NO_TRADE"
                or report["source"] != "ARCHIVED_OHLCV_FROZEN_MORNING"
                or report["session"] != morning.END.isoformat() or report["reference_hash"] != morning.FROZEN_HASH
                or report["conditional_profiles"] or len(roster) != 500
                or report["roster_hash"] != digest(encode(roster))):
            raise ValueError("MORNING_REPORT_MISMATCH")
        st.info("NO_TRADE · Frozen historical research, not a live trading recommendation.")
        st.caption(f"{report['evaluation_days']} sessions · {report['symbols_read']} / {report['symbols_requested']} "
                   f"archive files · through {report['session']}")
        check = report["reference_check"]
        st.caption(f"Original 10-minute cell: {check['status']} · "
                   f"{check['changed_source_count']} source files changed.")
        if check["status"] != "MATCH" or not report["complete_coverage"]:
            st.warning("Source revisions or incomplete evidence: not an exact frozen-data match.")
        a, b = st.columns(2)
        mode = a.radio("Account rule", ["one", "rotation"], key="morning_mode",
                       format_func=lambda x: "One entry" if x == "one" else "Profit-gated rotation")
        slip = b.selectbox("Round-trip slippage (bps)", ["10", "5"], key="morning_slip")
        rows, blocks = [], []
        for cohort, methods in report["comparison"].items():
            for method, policies in methods.items():
                summary = policies[mode]
                rows.append({"Cohort": cohort, "Method": method, "Start": summary["start"],
                             "End": summary["end"], **summary["rotation"][slip]})
                blocks.extend({"Cohort": cohort, "Method": method, **r} for r in summary["blocks"])
        st.markdown("#### Baseline versus relative-feature model")
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.caption("Separate accounts; do not add methods. Relative features use observed eligible peers, not NIFTY.")
        st.markdown("#### 30-session consistency · 10 bps")
        st.dataframe(pd.DataFrame(blocks), hide_index=True, width="stretch")
        st.caption("At least 10 settled trades, positive net and no unresolved trades in every block.")
        with st.expander("Daily data and relative-feature coverage"):
            st.dataframe(pd.DataFrame(report["coverage"]), hide_index=True, width="stretch")
            for limitation in report["limitations"]:
                st.write("• " + limitation)
    except (KeyError, ValueError, TypeError, AttributeError, OSError):
        st.warning("Frozen morning report unavailable or invalid. NO_TRADE.")


@st.cache_data(ttl=120, show_spinner=False)
def load_funnel(_store):
    return json.loads(_download_bytes(_store, funnel.LATEST) or b"{}")


def funnel_view(get_store, roster):
    st.subheader("Morning eligibility and signal diagnostics")
    st.caption("Frozen 10-minute model · 09:30–10:25 decisions · 300 sessions.")
    st.info("NO_TRADE · Historical diagnostic, not live rankings or a threshold recommendation.")
    if get_store is None:
        st.info("Waiting for the first morning funnel audit.")
        return
    try:
        report = load_funnel(get_store())
        if not report:
            st.info("Waiting for the first morning funnel audit.")
            return
        if (report["policy"] != funnel.POLICY or report["action"] != "NO_TRADE"
                or report["reference_hash"] != funnel.REFERENCE_HASH or len(roster) != 500
                or report["roster_hash"] != digest(encode(roster))):
            raise ValueError("FUNNEL_REPORT_MISMATCH")
        st.caption(f"{report['session']} · {report['symbols_read']}/{report['symbols_requested']} archive files")
        if report["status"] != "RETROSPECTIVE_DIAGNOSTICS":
            st.warning(report["status"])
        st.caption(f"Frozen replay mismatches: {len(report['reference_mismatch_days'])} days · "
                   f"Changed source files: {len(report['changed_sources'])} · VIX match: {report['vix_match']}")
        cohort = st.selectbox("Period", ["All 300 sessions", "extended", "earlier", "recent"], key="funnel_cohort")
        section = report["all"] if cohort == "All 300 sessions" else report["cohorts"][cohort]
        counts = section["causes"]
        total = sum(counts.values())
        st.markdown("#### First failed gate")
        st.caption("Rows are stock × decision slot × session; failures are mutually exclusive.")
        st.dataframe(pd.DataFrame([{"Reason": r, "Rows": counts[r],
                                    "% of roster slots": 100*counts[r]/total if total else None}
                                   for r in funnel.CAUSES]), hide_index=True, width="stretch")
        st.markdown("#### Ranking and directional skill before gates")
        skill = section["skill"]
        st.dataframe(pd.DataFrame([{"Measure": k, "Value": skill.get(k)}
                                   for k in ("scored", "labelled", "mean_abs_forecast_bps", "mean_cost_bps",
                                             "mean_slot_rank_ic", "mean_slot_auc", "signed_hit_rate",
                                             "brier", "baseline_brier_05")]), hide_index=True, width="stretch")
        st.markdown("#### Predicted net edge versus realized net bps")
        st.caption("Individual hypothetical rows at 10 bps slippage, not a combined account or strategy.")
        st.dataframe(pd.DataFrame([{"Predicted net bps band": band, **section["bands"][band]}
                                   for band in funnel.BAND_NAMES]), hide_index=True, width="stretch")
        with st.expander("Daily funnel and limitations"):
            st.dataframe(pd.DataFrame([{"Session": d["session"], **d["causes"]} for d in report["daily"]]),
                         hide_index=True, width="stretch")
            for limitation in report["limitations"]:
                st.write("• " + limitation)
    except (KeyError, ValueError, TypeError, AttributeError, OSError):
        st.warning("Morning funnel report unavailable or invalid. NO_TRADE.")


def render(report, now, get_store=None):
    st.title("Intraday selection")
    st.caption("NSE cash  /  Session research  /  IST")
    st.info("NO_TRADE  ·  Watch only. Broker eligibility is unverified. Live signals stay unchanged.")
    session = latest_auditable_nse_session(now)
    target = next_trading_day(session)
    roster = authoritative_roster()
    view = st.radio("View", ["Original forecast research", "Daily stock / time selector", "Pooled calibration research", "Net-return diagnostics", "Frozen morning research", "Morning signal diagnostics", "Archive research"],
                    key="selection_view")
    if view == "Daily stock / time selector":
        selector_view(get_store, session, roster)
        return
    if view == "Pooled calibration research":
        pooled_view(get_store, session, roster)
        return
    if view == "Net-return diagnostics":
        net_diagnostics_view(get_store, session, roster)
        return
    if view == "Frozen morning research":
        morning_view(get_store, roster)
        return
    if view == "Morning signal diagnostics":
        funnel_view(get_store, roster)
        return
    if view == "Archive research":
        research_view(get_store, session, roster)
        return
    if not report:
        st.warning("Waiting for the first evening report.")
        return
    if (report.get("session") != session.isoformat() or report.get("target") != target.isoformat()
            or report.get("policy") != POLICY or report.get("action") != "NO_TRADE"
            or len(roster) != 500 or report.get("roster_hash") != digest(encode(roster))):
        st.warning(f"Report unavailable or out of date. Waiting for {session:%d %b %Y}.")
        return
    st.subheader(f"{target:%A, %d %b %Y}")
    st.caption(f"Based on the {session:%d %b} close · Current 500-symbol roster")
    for reason in report.get("serving_reasons", []):
        st.caption(f"Model policy · {reason}")
    if report["status"] == "DATA_BLOCKED":
        st.error("DATA_BLOCKED · " + report["reason"])
        if report.get("coverage"):
            blocked = pd.DataFrame(report["coverage"])
            st.dataframe(blocked[["symbol", *[c for c in blocked if c != "symbol"]]],
                         hide_index=True, width="stretch")
        return
    coverage = pd.DataFrame(report["coverage"])
    if (report["status"] not in ("WARMING", "WATCH_ONLY", "NO_SELECTION", "BENCHMARK_UNAVAILABLE")
            or sorted(coverage.symbol) != roster):
        st.error("Invalid report. Watchlist hidden.")
        return
    a, b, c = st.columns(3)
    a.metric("Benchmark days", f"{report['history_days']} / {WINDOW}")
    b.metric("Names scored", f"{(coverage.eligible > 0).sum()} / 500")
    c.metric("Close prices", f"{coverage.close_available.sum()} / 500")
    st.caption("Serving modes · " + ", ".join(report["modes"]))
    if report["brier"] is None:
        st.warning("No verified 15:30 labels. Close accuracy and the benchmark are unavailable. "
                   "The timing study uses separate intraday exit quotes.")
    if get_store is not None and now.date() == target:
        live_view(get_store, report)
    replay, timing_tab, calibration, quality = st.tabs(
        ["11:30 benchmark", "Session timing", "Calibration", "Coverage"], default="Session timing")
    with replay:
        if report["status"] == "BENCHMARK_UNAVAILABLE":
            st.warning("Benchmark unavailable · " + report["benchmark_error"])
        elif report["status"] == "WARMING":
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
    with timing_tab:
        timing_view(report)
    with calibration:
        st.subheader("15:30 forecast accuracy")
        st.caption("Compared to verified 15:30 quote or exact archived close labels. Grouped by hour and lower probability "
                   "band (%). Predicted and observed rates are fractions. Lower Brier scores are better.")
        if report.get("close_sources"):
            st.dataframe(pd.DataFrame(report["close_sources"].items(), columns=["Close label source", "Symbols"]),
                         hide_index=True, width="stretch")
            st.caption("Archived closes settle historical forecasts only, never live decisions or simulated fills.")
        if report["brier"] is not None:
            st.metric("Brier score", f"{report['brier']:.4f}")
            st.caption("A constant 50% forecast has Brier score 0.2500. "
                       "This is a forecast diagnostic, not evidence of profitable execution.")
            st.dataframe(pd.DataFrame(report["reliability"]), width="stretch", hide_index=True)
    with quality:
        st.subheader("Forecast coverage")
        st.caption("75 forecast slots: 09:15–15:25. The 76th capture (15:30) settles outcomes, "
                   "not a new forecast. Quote times reflect collector observations.")
        expected = sum(report["reasons"].values())
        ok = report["reasons"].get("OK", 0)
        st.metric("Settled forecast coverage", f"{ok:,} / {expected:,}",
                  help="A valid forecast with a verified closing label.")
        st.dataframe(pd.DataFrame(report["reasons"].items(), columns=["Reason", "Rows"]),
                     hide_index=True, width="stretch")
        query = st.text_input("Find a symbol").strip().upper()
        visible = coverage.loc[coverage.symbol.str.contains(query, regex=False)]
        st.dataframe(visible.reindex(columns=["symbol", "eligible", "trained", "missing", "stale",
                                              "repaired", "close_available"]), hide_index=True, width="stretch")
        details = pd.DataFrame(report.get("failure_details", []))
        if not details.empty:
            with st.expander("Why forecasts were excluded"):
                st.dataframe(details.loc[details.symbol.str.contains(query, regex=False)],
                             hide_index=True, width="stretch")
        else:
            st.caption("Detailed serving and quote errors will appear after the next report rebuild.")
        with st.expander("Report details"):
            st.json({k: report[k] for k in ("policy", "cutoff", "models", "roster_hash",
                                             "source_hash", "calibration_id")})


def page(get_store):
    try:
        report = load_report(get_store())
    except Exception:
        report = {}  # The independent archive report may still be available.
    try:
        render(report, datetime.now(IST), get_store)
    except (KeyError, TypeError, ValueError, AttributeError):
        st.error("Incomplete selection report. NO_TRADE.")
