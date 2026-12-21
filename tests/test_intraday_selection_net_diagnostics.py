from datetime import date

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

import intraday_selection_audit as audit
import intraday_selection_horizon as h
import intraday_selection_net_diagnostics as n
import intraday_selection_pooled as p
import intraday_session_timing as t


def candidate(symbol, *, slot="0915", strength=100., minutes=5):
    return {"period": t.PERIOD[slot], "side": "BUY", "model_version": h.POLICY+"-open",
            "minutes": minutes, "symbol": symbol, "slot": slot,
            "strength": strength, "price": 200., "rank": 1}


def grouped_history(days=15, bps=30., band="LOW"):
    dates = [f"2026-01-{i:02}" for i in range(1, days+1)]
    rows = [{**candidate(f"A{j}"), "result": "SIMULATED", "bps": bps} for j in range(8)]
    return {d: p.training_rows(pd.DataFrame(rows), d, band) for d in dates}


def test_rejection_audit_is_identical_and_stage_specific():
    good = grouped_history()
    d = []
    assert p.profiles(good, "2026-01-16", diagnostics=d) == p.profiles(good, "2026-01-16")
    assert d[0]["stage"] == "PASSED" and not d[0]["reasons"]
    d = []
    assert not p.profiles(grouped_history(2), "2026-01-16", diagnostics=d)
    assert d[0]["stage"] == "SUPPORT"
    assert {"MIN_DATES", "MIN_SYMBOL_DAYS", "MIN_LEADER_FILLS"} <= set(d[0]["reasons"])
    d = []
    assert not p.profiles(grouped_history(bps=-30.), "2026-01-16", diagnostics=d)
    assert d[0]["stage"] == "ECONOMICS"
    assert set(d[0]["reasons"]) == {
        "NONPOSITIVE_LOWER", "NONPOSITIVE_SHRUNK_SCORE", "NONPOSITIVE_FIRST_LEADER"}
    bad = pd.DataFrame([{**candidate("A0"), "result": "UNRESOLVED", "bps": np.nan}])
    good["2026-01-16"] = p.training_rows(bad, "2026-01-16", "MID")
    d = []
    assert not p.profiles(good, "2026-01-17", diagnostics=d)
    by_band = {r["regime"]: r for r in d}
    assert by_band["LOW"]["reasons"] == ["UNRESOLVED_PARENT"]
    assert "UNRESOLVED_GROUP" in by_band["MID"]["reasons"]
    assert audit.encode(d)
    with pytest.raises(ValueError, match="NON_CAUSAL"):
        p.profiles(good, "2026-01-16", diagnostics=[])
    assert not p.profiles({}, "2026-01-01", diagnostics=[])


def test_raw_net_rotation_respects_order_and_exit():
    rows = pd.DataFrame([
        {**candidate("A", strength=50), "result": "SIMULATED", "net5": -10., "net10": -20.},
        {**candidate("B", strength=40), "result": "SIMULATED", "net5": 200., "net10": 190.},
        {**candidate("C", slot="0930", strength=100), "result": "SIMULATED", "net5": 50., "net10": 40.},
        {**candidate("D", slot="0920", strength=100), "result": "SIMULATED", "net5": 90., "net10": 80.},
        {**candidate("A", slot="0930", strength=200), "result": "SIMULATED", "net5": 90., "net10": 80.},
    ])
    rows["entry_slot"] = rows.slot.map(t.ENTRY)
    rows["exit_slot"] = [t.EXITS[s,m] for s,m in zip(rows.slot, rows.minutes)]
    # Strongest *prediction* wins even though realized P&L on B was higher.
    assert [r["symbol"] for r in n.raw_rotation(rows)["10"]] == ["A"]
    assert [r["symbol"] for r in n.raw_rotation(rows, morning=True)["10"]] == ["A"]
    rows.loc[0, ["net5", "net10"]] = 10.
    assert [r["symbol"] for r in n.raw_rotation(rows)["10"]] == ["A", "C"]
    rows.loc[0, ["net5", "net10"]] = np.nan
    rows.loc[0, "result"] = "UNRESOLVED"
    assert [r["symbol"] for r in n.raw_rotation(rows)["10"]] == ["A"]
    assert n.raw_rotation(rows.iloc[:0]) == {"5": [], "10": []}


def test_prediction_ablation_same_fit_and_original_default(monkeypatch):
    # Force the return and probability heads to disagree on all rows.
    from intraday_selection_research import FEATURES
    class Fake:
        def fit(self, X, y):
            return self
        def predict(self, X):
            return np.column_stack([np.full(len(X), .02), np.full(len(X), .4)])
    monkeypatch.setattr(h, "make_pipeline", lambda *_: Fake())
    day = 30
    data = pd.DataFrame([{"day": i, "slot": "0915", "symbol": f"A{j}",
                          "price": 200., "eligible": True, **dict.fromkeys(FEATURES, .01),
                          **dict.fromkeys(h.VIX_FEATURES, 0.),
                          **{h.label_name(m): .01 for m in t.HORIZONS}}
                         for i in range(day+1) for j in range(20)])
    data["vix_prior_close"] = 14.
    _, old = h.predict(data, day)
    _, same, net = h.predict(data, day, include_net_only=True)
    pd.testing.assert_frame_equal(old, same)
    assert same.empty and not net.empty
    assert net.strength.gt(0).all() and net.side.eq("BUY").all()
    _, a, b = h.predict(data, 0, include_net_only=True)
    assert a.empty and b.empty


def test_full_short_replay_and_frozen_publication(monkeypatch):
    dates = p.session_dates(date(2026,12,18))[-18:]
    monkeypatch.setattr(p, "EARLIER_DAYS", 3)
    monkeypatch.setattr(p, "EVAL_DAYS", 6)
    monkeypatch.setattr(p.archive, "LIQUIDITY_DAYS", 0)
    monkeypatch.setattr(p.archive, "TRAIN_DAYS", 0)
    monkeypatch.setattr(t, "WINDOW", 12)
    monkeypatch.setattr(h, "BLOCK_DAYS", 3)
    monkeypatch.setattr(h, "MIN_BLOCK_TRADES", 3)
    names = [f"A{i}" for i in range(8)]
    data = pd.DataFrame([{"day": i, "symbol": name, "slot": slot, "price": price, "eligible": True}
                         for i in range(len(dates)) for name in names
                         for slot, price in [("0915", 200.),("0920", 200.),("0925", 201.),
                                             ("0930", 200.),("0935", 200.),("0940", 201.)]])
    vd = [p.previous_trading_day(dates[0]), *dates]
    vix = pd.DataFrame({"vix_source_date": vd, "vix_available_after_session": vd, "vix_close_lag": 14.})
    c = pd.DataFrame([candidate(name) for name in names])[h.COLS]
    net = pd.concat([c, pd.DataFrame([candidate(name, slot="0930") for name in names])[h.COLS]])
    def predict(panel, day, *, include_net_only=False):
        today = panel.loc[panel.day.eq(day)]
        return (today, c, net) if include_net_only else (today, c)
    monkeypatch.setattr(h, "predict", predict)
    sources = dict.fromkeys(names, "hash")
    frozen = p.replay(data.copy(), dates, names, sources, vix)
    report = n.replay(data, dates, names, sources, vix)
    for r in (frozen, report):
        r["vix"]["source_hash"] = "v"
    assert n.frozen_check(report, frozen) == "MATCH"
    assert report["complete_coverage"] and report["evaluation_days"] == 6
    assert report["comparison"]["recent"]["morning_net"]["rotation"]["10"]["trades"] == 3
    assert report["comparison"]["recent"]["morning_agreement"]["rotation"]["10"]["trades"] == 0
    assert report["diagnostics"]["agreement"]["total"]["ASSESSED"] == 6
    assert report["action"] == "NO_TRADE" and report["conditional_profiles"] == []
    assert audit.encode(report)
    assert n.frozen_check(report, {**frozen, "source_hashes": {}}) == "FROZEN_SOURCE_CHANGED"
    assert n.frozen_check(report, {**frozen, "comparison": {}}) == "FROZEN_BASELINE_MISMATCH"

    roster = [f"NAME{i}" for i in range(500)]
    frozen["roster_hash"] = audit.digest(audit.encode(roster))
    import intraday_selection_ui as ui
    monkeypatch.setattr(ui, "load_net_diagnostics",
                        lambda _: {**report, "roster_hash": frozen["roster_hash"],
                                   "frozen_baseline_check": "MATCH"})
    app = AppTest.from_string("""
from datetime import date
from intraday_selection_ui import net_diagnostics_view
net_diagnostics_view(lambda: object(), date(2026,12,18), [f"NAME{i}" for i in range(500)])
""").run()
    assert not app.exception
    assert any("Why calibration rejected groups" in r.value for r in app.markdown)
    app.radio(key="netdiag_variant").set_value("net").run()
    assert not app.exception
    app.selectbox(key="netdiag_slip").set_value("5").run()
    assert not app.exception
    writes = {audit.LATEST: b"live", h.LATEST: b"horizon", p.LATEST: audit.encode(frozen)}
    monkeypatch.setattr(audit, "authoritative_roster", lambda: roster)
    monkeypatch.setattr(audit, "_download_bytes", lambda _, path: writes.get(path))
    monkeypatch.setattr(audit, "put", lambda _, path, raw: writes.update({path: raw}))
    monkeypatch.setattr(p.archive, "load_archive", lambda *_, **__: (pd.DataFrame(), sources))
    monkeypatch.setattr(n, "replay", lambda *_: report)
    result = n.run(object())
    assert result["status"] == "FROZEN_SOURCE_CHANGED"  # absent VIX file cannot match
    assert writes[p.LATEST] == audit.encode(frozen)
    assert writes[audit.LATEST] == b"live" and writes[h.LATEST] == b"horizon"
    assert writes[n.LATEST] == audit.encode(result)
    assert len([path for path in writes if path.startswith(n.ROOT)]) == 2


def test_diagnostics_mobile_view():
    app = AppTest.from_string("""
from datetime import datetime
from market_session_guard import IST
from intraday_selection_ui import render
render({}, datetime(2026, 12, 21, 8, 0, tzinfo=IST))
""").run()
    menu = app.radio(key="selection_view")
    assert "Net-return diagnostics" in menu.options
    menu.set_value("Net-return diagnostics").run()
    assert not app.exception
    assert any("09:15" in v.value for v in app.caption)
    assert any("first net-return diagnostics workflow" in v.value for v in app.info)
