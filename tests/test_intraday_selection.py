import json
from datetime import date, datetime, timedelta

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

import intraday_selection_audit as audit
from intraday_symbol_calibration import observations, rank, settle
from intraday_selection_ui import comparison

DAY = date(2026, 12, 18)
NOW = datetime(2026, 12, 18, 18, tzinfo=audit.IST)
SLOT = audit.slots(DAY)[27]
ROSTER = audit.authoritative_roster()
VERSION = "all_nse_intraday__v2026-12-15__abc__READY"


def pair(t=SLOT):
    snapshot = pd.DataFrame(dict(symbol=ROSTER[:2], exchange="NSE", cycle_minute_ist=t,
                                 quote_observed_at_ist=t, actual_observed_price=200.,
                                 quote_status="PASS", day_volume=2e6))
    pred = pd.DataFrame(dict(symbol=ROSTER[:2], exchange="NSE", snapshot_minute_ist=t,
                             prediction_status="PREDICTED", trained_for_symbol=True, data_limited=False,
                             decision_bar_ist=t, target_timestamp=t.replace(hour=15, minute=30),
                             prediction_horizon="session_close", model_version=VERSION,
                             model_serving_mode="HOLD", reference_price_source="ACTUAL_MARKET_VALUE",
                             reference_price=200., probability_up_session_close=[.6, .4],
                             expected_return_session_close=[.02, -.02], actual_quote_status="PASS",
                             forecast_key=[f"{sym}|{t}" for sym in ROSTER[:2]]))
    return snapshot, pred


@pytest.mark.parametrize("field,bad,reason", [
    ("reference_price_source", "PREVIOUS_PREDICTED_CLOSE", "CHAINED"),
    ("prediction_status", "PREDICTED_UNTRAINED_SYMBOL", "NOT_PREDICTED"),
    ("trained_for_symbol", False, "UNTRAINED_OR_LIMITED"),
    ("target_timestamp", SLOT, "WRONG_TARGET_OR_BAR"),
    ("model_version", "m__v2024-01-01__test", "UNKNOWN_OR_STALE_MODEL"),
    ("reference_price", 199., "REFERENCE_MISMATCH"),
])
def test_rejection(field, bad, reason):
    s, p = pair()
    p.loc[0, field] = bad
    result = audit.audit_slot(SLOT, ROSTER, s, p)
    assert len(result) == 500
    assert result.reason.tolist()[:3] == [reason, "OK", "MISSING_PREDICTION"]


def test_duplicate_late_stale():
    s, p = pair()
    with pytest.raises(ValueError, match="DUPLICATE"):
        audit.audit_slot(SLOT, ROSTER, pd.concat([s, s]), p)
    s.loc[0, "quote_observed_at_ist"] = SLOT - timedelta(minutes=1)
    frame = audit.audit_slot(SLOT, ROSTER, s, p, False)
    assert frame.quote[0] == "STALE"
    assert frame.reason[1] == "LATE_OR_REPAIRED"


@pytest.fixture(scope="module")
def panel():
    frames = []
    for t in audit.slots(DAY):
        s, p = pair(t)
        if t.strftime("%H%M") in ("1510", "1530"):
            s["actual_observed_price"] = [204., 196.]
        frames.append(audit.audit_slot(t, ROSTER, s, None if t.hour == 15 and t.minute == 30 else p))
    return audit.reconcile(frames)


def test_missing_close(panel):
    missing = panel.copy()
    missing.loc[missing.slot.eq("1530"), "price"] = None
    missing["reason"] = panel.reason
    with pytest.raises(ValueError, match="NO_SETTLED_FORECASTS"):
        audit.build(DAY, audit.reconcile([missing]), None, {})


def test_walk_forward(panel):
    today = observations(panel)
    assert list(today.side) == ["BUY", "SELL"]
    assert today.value.tolist() == [24800, 24800]
    assert today.gross.tolist() == [496, 496]
    assert (today.net5 - today.net10).tolist() == pytest.approx([12.4, 12.4])
    assert audit.diagnostics(panel)["brier"] == pytest.approx(.16)
    history = {str(i): today.to_dict("records") for i in range(30)}
    chosen, pooled = rank(history, today)
    assert len(chosen) == len(pooled) == 2
    frozen = dict(target=str(DAY), history_days=30, shortlist=chosen, pooled=pooled, random=chosen)
    before = audit.encode(frozen)
    outcome = settle(frozen, today, str(DAY))
    assert outcome["adjusted"]["result"] == "SIMULATED"
    assert outcome["captured"] == 2
    assert settle(frozen, today, "2026-12-21") is None
    today.loc[today.symbol.eq(chosen[0]["symbol"]), "net10"] = None
    failed = settle(frozen, today, str(DAY))
    assert failed["adjusted"]["result"] == "UNRESOLVED"
    assert comparison([failed]).iloc[0]["Unresolved"] == 1
    assert before == audit.encode(frozen)
    assert rank(history, today.assign(model_version="other")) == ([], [])
    assert rank({day: [dict(r, bps=-1) for r in rows] for day, rows in history.items()},
                today) == ([], [])


@pytest.fixture
def stored(monkeypatch, panel):
    data = {}

    class Store:
        def upload_or_update(self, file, path, **kwargs):
            data[path] = file.read_bytes()

    monkeypatch.setattr(audit, "_download_bytes", lambda store, path: data.get(path))
    monkeypatch.setattr(audit, "inventory", lambda *_: {"file": {"modifiedTime": NOW.isoformat()}})
    monkeypatch.setattr(audit, "read_panel", lambda *_: panel)
    monkeypatch.setattr(audit, "bootstrap", lambda *_: {})
    store = Store()
    return store, data


def test_idempotent_and_repair(monkeypatch, stored):
    store, data = stored
    normal = audit.inventory

    def partial(*_):
        raise ValueError("MISSING 1530")

    monkeypatch.setattr(audit, "inventory", partial)
    assert audit.publish(store, NOW) == "DATA_BLOCKED"
    assert not json.loads(data[audit.LATEST])["shortlist"]
    monkeypatch.setattr(audit, "inventory", normal)
    assert audit.publish(store, NOW, recovered_session="2026-12-17") == "NO_BLOCKED_SESSION_TO_RETRY"
    assert json.loads(data[audit.LATEST])["status"] == "DATA_BLOCKED"
    assert audit.publish(store, NOW, recovered_session=DAY.isoformat()) == "WARMING"
    assert audit.publish(store, NOW, recovered_session=DAY.isoformat()) == "NO_BLOCKED_SESSION_TO_RETRY"
    before = data.copy()
    assert audit.publish(store, NOW + timedelta(hours=1)) == "WARMING"
    assert before == data
    assert audit.publish(store, NOW + timedelta(days=3, hours=-8)) == "OUTSIDE_PUBLICATION_WINDOW"
    assert audit.publish(store, NOW + timedelta(days=3)) == "WARMING"
    assert json.loads(data[audit.LATEST])["history_days"] == 2


def test_readback_failure(monkeypatch, stored):
    store, data = stored
    monkeypatch.setattr(audit, "_download_bytes", lambda *_: None)
    with pytest.raises(IOError, match="READBACK_FAILED"):
        audit.publish(store, NOW)
    assert audit.LATEST not in data


def test_ui(stored):
    store, data = stored
    audit.publish(store, NOW)
    report = json.loads(data[audit.LATEST])
    app = AppTest.from_string("""
import streamlit as st
from intraday_selection_ui import render
render(st.session_state.report, st.session_state.now)
""")
    app.session_state.now = NOW
    app.session_state.report = report
    app.run()
    assert not app.exception and "NO_TRADE" in app.info[0].value
    assert app.metric[0].value == "1 / 30"
    app.text_input[0].set_value(ROSTER[0]).run()
    assert len(app.dataframe[-1].value) >= 1
    app.session_state.report = dict(report, status="DATA_BLOCKED", reason="MISSING")
    app.run()
    assert "MISSING" in app.error[0].value
    app.session_state.now = NOW + timedelta(days=3)
    app.run()
    assert app.warning and not app.dataframe


def test_cold_start_window_and_next_day_ui(monkeypatch, panel, stored):
    store, data = stored
    history = {}
    day = DAY
    for _ in range(29):
        day = audit.previous_trading_day(day)
        history[day.isoformat()] = audit.records(observations(panel))
    monkeypatch.setattr(audit, "bootstrap", lambda *_: history)
    assert audit.publish(store, NOW) == "WATCH_ONLY"
    frozen = json.loads(data[audit.LATEST])
    assert frozen["target"] == "2026-12-21"
    assert len(frozen["shortlist"]) == 2
    assert frozen["action"] == "NO_TRADE"
    assert audit.publish(store, NOW + timedelta(days=3)) == "WATCH_ONLY"
    report = json.loads(data[audit.LATEST])
    assert report["evaluation"][0]["adjusted"]["result"] == "SIMULATED"
    assert report["evaluation"][0]["liquidity"]["net10"] > 0
    app = AppTest.from_string("""
import streamlit as st
from intraday_selection_ui import render
render(st.session_state.report, st.session_state.now)
""")
    app.session_state.now = NOW + timedelta(days=3)
    app.session_state.report = report
    app.run()
    assert not app.exception and not app.error
    assert len(app.dataframe[0].value) == 2
    assert len(app.dataframe[1].value) == 4


def test_compact_archive_and_missing_slot(monkeypatch):
    import drive_all_nse_prediction_compiler as compiler

    class Archive:
        def list_folder(self, folder):
            if folder.endswith("/12"):
                return [{"id": folder + "/18", "name": "18", "mimeType": "application/vnd.google-apps.folder"}]
            is_pred = folder.startswith(audit.PREDICTIONS_ROOT)
            prefix = "predictions" if is_pred else "snapshot"
            return [dict(name=f"{prefix}_{t:%Y%m%d_%H%M}.parquet", id=t.isoformat(),
                         modifiedTime=(t + timedelta(seconds=30)).isoformat())
                    for t in audit.slots(DAY)[:75 if is_pred else 76]]

    def download(store, file_id, path):
        s, p = pair(datetime.fromisoformat(file_id))
        (s if path.name.startswith("snapshot") else p).to_parquet(path)

    monkeypatch.setattr(compiler, "_find_remote", lambda store, path: {"id": path})
    monkeypatch.setattr(compiler, "_download", download)
    store = Archive()
    files = audit.inventory(store, DAY)
    assert len(files) == 151
    compact = audit.read_panel(store, DAY, ROSTER, files, compact=True)
    assert len(compact) == 2000 and compact.valid.sum() == 2
    assert len(observations(compact)) == 2
    files["predictions_20261218_1130.parquet"]["modifiedTime"] = NOW.isoformat()
    late = audit.read_panel(store, DAY, ROSTER, files, compact=True)
    assert not late.valid.any()
    monkeypatch.setattr(store, "list_folder", lambda *_: [])
    with pytest.raises(ValueError, match="151 SLOT_ERRORS"):
        audit.inventory(store, DAY)


def test_no_future_exit_substitution(panel):
    changed = panel.copy()
    changed.loc[changed.slot.eq("1510") & changed.symbol.eq(ROSTER[0]), "price"] = None
    today = observations(changed)
    assert len(today) == 2 and today.net10.isna().sum() == 1
    assert audit.next_trading_day(date(2026, 12, 24)) == date(2026, 12, 28)


def test_session_grid_and_full_length_holds():
    from intraday_session_timing import ENTRY, EXITS, HORIZONS, PERIOD

    assert HORIZONS == (5, 10, 15, 20, 25, 30, 60)
    assert len(PERIOD) == 65 and len(EXITS) == 449
    assert PERIOD["0925"] == "0915" and PERIOD["0930"] == "0930"
    assert PERIOD["1125"] == "1030" and PERIOD["1130"] == "1130"
    assert ENTRY["0915"] == "0920" and EXITS["0915", 5] == "0925"
    assert EXITS["1405", 60] == "1510" and ("1410", 60) not in EXITS
    assert ENTRY["1435"] == "1440" and EXITS["1435", 30] == "1510"
    assert not {"1440", "1445", "1510", "1530"} & ENTRY.keys()


def test_opening_quote_only_and_live_expiry():
    from intraday_selection_ui import current_board

    t = pd.Timestamp(audit.slots(DAY)[0])
    s, _ = pair(t)
    s["previous_close"] = [199., 204.]
    s["day_volume"] = [5, 10]
    now = t + timedelta(seconds=20)
    payload = audit.timing.live_board(t, ROSTER, s, [], now)
    assert payload["action"] == "NO_TRADE"
    assert [(x["symbol"], x["side"]) for x in payload["rows"]] == [(ROSTER[1], "SELL"), (ROSTER[0], "BUY")]
    manifest = dict(selection_research=payload, status="STORED", cycle_minute_ist=t.isoformat(),
                    finished_at_utc=now.tz_convert("UTC").isoformat())
    assert current_board(manifest, now, ROSTER) == payload
    assert current_board(manifest, t + timedelta(minutes=5), ROSTER) is None
    assert current_board(manifest, now, ROSTER[:-1]) is None
    assert audit.timing.live_board(t, ROSTER, s, [], t + timedelta(minutes=5)) is None
    s.loc[0, "day_volume"] = 0
    s.loc[1, "previous_close"] = float("nan")
    assert not audit.timing.live_board(t, ROSTER, s, [], now)["rows"]


def test_current_ranks_ignore_future_and_reject_untrained(panel):
    changed = panel.copy()
    changed.loc[changed.slot.gt("1130"), "price"] = 1.
    changed.loc[changed.slot.eq("1130"), "reason"] = "MISSING_CLOSE"
    before = audit.timing.ranks(panel).query("slot <= '1130'")
    after = audit.timing.ranks(changed).query("slot <= '1130'")
    pd.testing.assert_frame_equal(before, after)
    s, p = pair()
    p.loc[0, "prediction_status"] = "PREDICTED_UNTRAINED_SYMBOL"
    p.loc[1, "reference_price_source"] = "PREVIOUS_PREDICTED_CLOSE"
    assert audit.timing.ranks(audit.audit_slot(SLOT, ROSTER, s, p)).empty
    p = p.drop(columns=["model_version", "reference_price_source", "forecast_key"])
    assert audit.timing.ranks(audit.audit_slot(SLOT, ROSTER, s, p)).empty


def test_entry_gap_missing_exit_and_costs(panel):
    from intraday_session_timing import evaluate, outcomes, ranks, summary

    tape = panel.copy()
    picks = ranks(tape).query("slot == '1130'")
    tape.loc[tape.slot.eq("1135") & tape.symbol.eq(ROSTER[1]), "price"] = 205.
    tape.loc[tape.slot.eq("1140") & tape.symbol.eq(ROSTER[0]), "price"] = None
    tape.loc[tape.slot.eq("1145") & tape.symbol.eq(ROSTER[0]), "price"] = 202.
    values = outcomes(tape, picks)
    assert len(values) == 14
    assert values.loc[values.side.eq("SELL"), "result"].eq("REJECTED").all()
    buy = values.loc[values.side.eq("BUY")].set_index("minutes")
    assert buy.loc[5, "result"] == "UNRESOLVED"
    assert buy.loc[10, "net5"] - buy.loc[10, "net10"] == pytest.approx(12.4)
    assert buy.loc[10, "net10"] == pytest.approx(248 - audit.timing.charges(24800, 25048) - 24.8)
    day = evaluate(values, [])
    audit.encode(day)
    cell = next(c for c in summary([day])["grid"]
                if c["period"] == "1130" and c["minutes"] == 5 and c["method"] == "raw")
    assert cell["5"]["net"] is None and cell["5"]["unresolved"] == 1


def test_prior_only_and_rotation(panel):
    t = audit.timing
    base = panel.copy()
    base["previous_close"] = 199.
    base.loc[base.slot.eq("0925") & base.symbol.eq(ROSTER[0]), "price"] = 202.
    base.loc[base.slot.eq("0935") & base.symbol.eq(ROSTER[1]), "price"] = 203.
    ranks = t.ranks(base)
    out = t.outcomes(base, ranks)
    history = {str(DAY - timedelta(days=i)): t.training_rows(out) for i in range(1, 11)}
    assert not t.profile(dict(list(history.items())[:-1]))
    frozen = t.profile(history)
    assert any(row["period"] == "0915" and row["minutes"] == 5 for row in frozen)
    altered = base.copy()
    altered.loc[altered.slot.eq("0925"), "price"] = 197.
    before, _, _ = t.advance(str(DAY), base, history, [])
    after, _, _ = t.advance(str(DAY), altered, history, [])
    assert before["evaluated_profile"] == after["evaluated_profile"] == frozen
    assert before["latest_rotation"]["10"][0]["decision"] == "0915"
    assert len(after["latest_rotation"]["10"]) == 1
    with pytest.raises(ValueError, match="NON_CAUSAL"):
        t.advance(str(DAY), base, {str(DAY): t.training_rows(out)}, [])
    assert t.matches(ranks.assign(model_version="new"), frozen).empty
    # A marginal first win permits a second fill only at the lower cost.
    first = out.query("slot=='0915' and minutes==5 and rank==1").copy()
    first["net5"], first["net10"] = 2., -10.
    later = out.query("slot in ['0920','0925'] and minutes==5").copy()
    rows = pd.concat([first, later], ignore_index=True)
    policy = rows[t.KEYS].drop_duplicates().assign(score=1.).to_dict("records")
    result = t.evaluate(rows, policy)["rotation"]
    assert len(result["10"]) == 1
    assert [(r["symbol"], r["decision"]) for r in result["5"]] == [(ROSTER[0], "0915"), (ROSTER[1], "0925")]


def test_timing_no_signals_and_unavailable_benchmark(panel, stored, monkeypatch):
    store, data = stored
    tape = panel.copy()
    tape.loc[tape.slot.eq("1130"), "valid"] = False
    tape.loc[tape.slot.eq("1130"), "reason"] = "NOT_PREDICTED"
    tape["volume"] = 0.
    monkeypatch.setattr(audit, "read_panel", lambda *_: tape)
    assert audit.publish(store, NOW) == "BENCHMARK_UNAVAILABLE"
    report = json.loads(data[audit.LATEST])
    assert report["timing"]["leaders"] == []
    assert report["timing"]["rotation"]["10"]["trades"] == 0
    data[report["timing"]["state_path"]] = b"changed"
    with pytest.raises(IOError, match="TIMING_CHECKSUM_FAILED"):
        audit.publish(store, NOW + timedelta(days=3))


def test_timing_streamlit_controls(stored):
    store, data = stored
    audit.publish(store, NOW)
    app = AppTest.from_string("""
import streamlit as st
from intraday_selection_ui import render
render(st.session_state.report, st.session_state.now)
""")
    app.session_state.now = NOW
    app.session_state.report = json.loads(data[audit.LATEST])
    app.run()
    assert "Session timing" in [t.label for t in app.tabs]
    assert app.dataframe[0].value.shape == (6, 8)
    app.radio[1].set_value("Calibrated").run()
    app.selectbox[0].select("Trades").run()
    app.selectbox[2].select("1435").run()
    assert not app.exception and not app.error
    assert app.dataframe[0].value["60m"].sum() == 0
    assert any("14:40" in c.value for c in app.caption)


def test_repaired_close_never_settles_but_independent_intraday_exits_survive(
        stored, panel, monkeypatch):
    store, data = stored
    slot = audit.slots(DAY)[-1]
    quotes, _ = pair(slot)
    quotes["quote_source"] = "NSE_5M_ARCHIVE_REPAIR"
    close = audit.audit_slot(slot, ROSTER, quotes, None)
    assert close.price.isna().all()
    tape = audit.reconcile([panel.loc[panel.slot.ne("1530")], close])
    monkeypatch.setattr(audit, "read_panel", lambda *_: tape)
    assert audit.publish(store, NOW) == "BENCHMARK_UNAVAILABLE"
    report = json.loads(data[audit.LATEST])
    assert report["action"] == "NO_TRADE" and not report["shortlist"]
    assert report["brier"] is None and not report["reliability"]
    assert report["benchmark_error"] == "NO_SETTLED_FORECASTS"
    assert report["timing"]["outcomes"]["1130"][0]["result"] == "SIMULATED"
    app = AppTest.from_string("""
import streamlit as st
from intraday_selection_ui import render
render(st.session_state.report, st.session_state.now)
""")
    app.session_state.now = NOW
    app.session_state.report = report
    app.run()
    assert not app.exception and any("No verified 15:30" in msg.value for msg in app.warning)
    assert all(metric.label != "Brier score" for metric in app.metric)


def test_verified_archive_close_is_label_not_price(panel):
    slot = audit.slots(DAY)[-1]
    quotes, _ = pair(slot)
    quotes["quote_source"] = audit.ARCHIVE_CLOSE_SOURCE
    quotes["quote_timestamp_basis"] = "exchange_5m_bar_close_from_archive"
    quotes["quote_freshness_status"] = "ARCHIVE_CRON_REPAIR"
    quotes["quote_observed_at_utc"] = pd.Timestamp(slot).tz_convert("UTC")
    quotes["actual_observed_price"] = [204., 196.]
    payload = quotes.to_parquet(index=False)
    manifest = {"status": "STORED", "snapshot_persisted": True, "archive_repair": True,
                "source": audit.ARCHIVE_CLOSE_SOURCE, "assembly_mode": "ARCHIVE_REPAIR",
                "cycle_minute_ist": slot.isoformat(), "snapshot_sha256": audit.digest(payload),
                "row_count": len(quotes), "expected_symbol_count": len(ROSTER)}
    close = audit.audit_slot(slot, ROSTER, quotes, None)
    audit.attach_close_label(close, slot, ROSTER, quotes, manifest, payload)
    assert close.price.isna().all()
    assert close.archived_close.notna().sum() == 2
    tape = audit.reconcile([panel.loc[panel.slot.ne("1530")], close])
    assert tape.loc[tape.slot.eq("1530"), "price"].isna().all()
    assert audit.diagnostics(tape)["close_sources"]["ARCHIVE_BAR"] == 2
    assert audit.diagnostics(tape)["brier"] == pytest.approx(.16)
    assert tape.valid.sum() == panel.valid.sum()
    # Invalid manifest, wrong slot, or a non-exact archive observation fail closed.
    assert audit.verified_archive_close(slot, ROSTER, quotes, manifest, b"tampered").empty
    assert audit.verified_archive_close(slot - timedelta(minutes=5), ROSTER, quotes, manifest, payload).empty
    wrong = quotes.copy()
    wrong["quote_observed_at_ist"] = slot - timedelta(minutes=5)
    payload2 = wrong.to_parquet(index=False)
    assert audit.verified_archive_close(slot, ROSTER, wrong, {**manifest, "snapshot_sha256": audit.digest(payload2)}, payload2).empty


def test_failure_details_distinguish_status_and_quote_errors(panel):
    s, p = pair()
    p.loc[0, ["prediction_status", "history_input_mode", "error"]] = [
        "WARMING_HISTORY", "NO_VALID_DECISION_BAR", "Feature row unavailable"]
    s.loc[1, "quote_error"] = "Symbol missing from INDstocks instrument master"
    p = p.iloc[:1]
    rows = audit.audit_slot(SLOT, ROSTER, s, p)
    assert list(rows.reason[:2]) == ["NOT_PREDICTED", "MISSING_PREDICTION"]
    tape = audit.reconcile([panel.loc[panel.slot.ne("1130")], rows])
    report = audit.diagnostics(tape)
    detail = pd.DataFrame(report["failure_details"])
    assert detail.query("symbol == @ROSTER[0] and history_input_mode == 'NO_VALID_DECISION_BAR'").rows.sum() == 1
    assert detail.query("symbol == @ROSTER[1] and reason == 'MISSING_PREDICTION'").quote_error.iloc[0].startswith("Symbol missing")
    assert report["forecast_rows"] == 37500
    assert sum(report["reasons"].values()) == 37500
    assert report["settled_forecasts"] == int(tape.valid.sum())
    assert report["baseline_brier"] == .25
    audit.encode(report)
    old = tape.drop(columns=["prediction_status", "history_input_mode", "prediction_error", "quote_error"])
    assert not audit.diagnostics(old)["failure_details"]
    assert audit.diagnostics(old)["reasons"] == report["reasons"]


def test_unresolved_timing_carries_symbol_exact_slots_and_quote_state(panel):
    t = audit.timing
    tape = panel.copy()
    condition = tape.slot.eq("1140") & tape.symbol.eq(ROSTER[0])
    tape.loc[condition, ["price", "quote"]] = [float("nan"), "STALE"]
    leader = t.ranks(tape).query("slot == '1130' and rank == 1")
    result = t.evaluate(t.outcomes(tape, leader), [])
    detail = t.summary([{"session": str(DAY), **result}])["unresolved_details"]
    fill = next(row for row in detail if row["minutes"] == 5)
    assert fill["session"] == str(DAY)
    assert (fill["symbol"], fill["decision"], fill["entry"], fill["exit"]) == (ROSTER[0], "1130", "1135", "1140")
    assert fill["issue"] == "EXIT_PRICE_UNAVAILABLE" and fill["exit_quote"] == "STALE"
    assert fill["net10"] is None
    # Legacy state still shows the date and hold, with no invented symbol.
    old = t.summary([{"session": str(DAY), "cells": [{k: fill[k] for k in
                    ("method", "period", "minutes", "result", "net5", "net10")}],
                      "rotation": {"5": [], "10": []}}])["unresolved_details"]
    assert old[0]["session"] == str(DAY) and "symbol" not in old[0]


def test_calibration_support_does_not_pool_model_versions(panel):
    t = audit.timing
    rows = t.training_rows(t.outcomes(panel, t.ranks(panel)))
    history = {"2026-12-17": rows, "2026-12-18": rows.assign(model_version="new")}
    report = t.calibration_support(history)
    assert report["model_version_days"] == {VERSION: 1, "new": 1}
    assert report["max_settled_dates_per_profile"] == 1
    assert report["profiles_at_minimum_dates"] == 0
    assert t.calibration_support({})["max_settled_dates_per_profile"] == 0


def test_current_serving_reason_survives_audit(panel):
    snapshot, prediction = pair()
    prediction["model_serving_reason"] = "STALE: model is 3 sessions behind the data"
    frame = audit.audit_slot(SLOT, ROSTER, snapshot, prediction, on_time=False)
    assert frame.reason.iloc[0] == "LATE_OR_REPAIRED"
    assert frame.serving_reason.iloc[0] == prediction.model_serving_reason.iloc[0]
    report = audit.diagnostics(panel.assign(serving_reason=frame.serving_reason.iloc[0]))
    assert report["serving_reasons"] == [frame.serving_reason.iloc[0]]
    assert audit.diagnostics(panel.drop(columns="serving_reason"))["serving_reasons"] == []
