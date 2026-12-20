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
    assert audit.publish(store, NOW) == "WARMING"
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
