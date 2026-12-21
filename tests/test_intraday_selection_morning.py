from datetime import date

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

import intraday_selection_audit as audit
import intraday_selection_horizon as h
import intraday_selection_morning as m
import intraday_selection_pooled as p
import intraday_selection_research as a
import intraday_session_timing as t


def test_calendar_extends_without_changing_original_dates():
    dates = m.session_dates()
    assert len(dates) == 350
    assert dates[0] == date(2025,7,17)
    assert dates[50] == date(2025,9,29)
    assert dates[-150:] == p.session_dates(m.END)[-150:]
    assert m.previous_session(date(2025,10,23)) == date(2025,10,20)
    assert m.previous_session(date(2026,1,1)) == date(2025,12,31)
    assert not m.standard_day(date(2025,10,21))
    with pytest.raises(ValueError, match="UNVERIFIED"):
        m.standard_day(date(2024,12,31))
    assert m.DECISIONS == tuple(t.clock(i) for i in range(570,630,5))


def test_relative_features_causal_and_missing_support():
    data = pd.DataFrame([{"day": i, "slot": slot, "symbol": f"A{j}", "price": 200.,
                          "eligible": j < count, **{c: float(j) for c in m.RELATIVE_BASE}}
                         for i,slot,count in [(0,"0915",25),(0,"0930",21),(0,"0935",19),(1,"0930",21)]
                         for j in range(25)])
    base = m.relative_features(data.copy())
    changed = data.copy()
    changed.loc[changed.day.eq(1), list(m.RELATIVE_BASE)] = 1e6
    changed.loc[changed.slot.eq("0935"), list(m.RELATIVE_BASE)] = -1e6
    same = m.relative_features(changed)
    mask = base.day.eq(0) & base.slot.eq("0930")
    pd.testing.assert_frame_equal(base.loc[mask, list(m.RELATIVE_FEATURES)],
                                  same.loc[mask, list(m.RELATIVE_FEATURES)])
    assert base.loc[mask & base.symbol.eq("A0"),"relative_r1"].iat[0] == -10.
    assert base.loc[mask & base.eligible, "relative_missing"].eq(0).all()
    assert base.loc[mask & ~base.eligible, "relative_missing"].eq(1).all()
    assert base.loc[base.slot.eq("0935"), "relative_missing"].eq(1).all()
    assert base.loc[base.slot.eq("0935"), "relative_r1"].eq(0).all()
    assert base.loc[base.slot.eq("0915"), "relative_missing"].eq(1).all()
    assert m.relative_features(data.iloc[:0].copy()).empty


def test_exact_restricted_prediction_and_causal_feature_ablation():
    dates = m.session_dates()[-55:]
    index = pd.DatetimeIndex([f"{d} {s[:2]}:{s[2:]}" for d in dates for s in a.SLOTS], tz=audit.IST)
    prices = np.tile(np.linspace(200,250,75), len(dates))
    source = pd.DataFrame({"Open": prices, "High": prices+1, "Low": prices-1,
                           "Close": prices, "Volume":100000.}, index=index)
    # Same source and row order; restrict only the inferred horizon/window.
    full = pd.concat([h.prepare(source, f"A{i:02d}", dates) for i in range(21)],ignore_index=True)
    cropped = pd.concat([m.prepare(source, f"A{i:02d}", dates) for i in range(21)],ignore_index=True)
    vdates = [m.previous_session(dates[0]), *dates]
    vix = pd.DataFrame({"vix_source_date":vdates,"vix_available_after_session":vdates,"vix_close_lag":14.})
    for frame in (full,cropped):
        h.vix_context(frame,dates,vix)
    day = 54
    panel, all_c = h.predict(full,day)
    panel2, morning = h.predict(cropped,day,horizons=(10,),decision_slots=m.DECISIONS)
    expect = all_c.loc[all_c.minutes.eq(10) & all_c.slot.isin(m.DECISIONS)].reset_index(drop=True)
    assert not expect.empty
    pd.testing.assert_frame_equal(expect,morning)
    old = t.evaluate(t.outcomes(panel,expect),[])["cells"]
    stats = {s:t.totals(old,"net"+s) for s in ("5","10")}
    assert stats == {s:t.totals(rows,"net") for s,rows in m.one_position(t.outcomes(panel2,morning)).items()}
    m.relative_features(cropped)
    _, rel = h.predict(cropped,day,horizons=(10,),decision_slots=m.DECISIONS,
                       extra_bar_features=m.RELATIVE_FEATURES,bar_version=m.RELATIVE_VERSION)
    changed = cropped.copy()
    changed.loc[changed.day.ge(day),h.label_name(10)] = -10000.
    _, same = h.predict(changed,day,horizons=(10,),decision_slots=m.DECISIONS,
                        extra_bar_features=m.RELATIVE_FEATURES,bar_version=m.RELATIVE_VERSION)
    pd.testing.assert_frame_equal(rel,same)
    panel = cropped.loc[cropped.day.eq(day)]
    first = m.panel_fingerprint(panel,dates[-1].isoformat())
    assert first == m.panel_fingerprint(panel.sample(frac=1,random_state=1).assign(day=999),dates[-1].isoformat())
    changed_panel = panel.copy()
    changed_panel.loc[changed_panel.index[0],"price"] += 1
    assert first != m.panel_fingerprint(changed_panel,dates[-1].isoformat())


def test_short_replay_frozen_reference_and_ui(monkeypatch):
    dates = m.session_dates()[-8:]
    monkeypatch.setattr(a,"LIQUIDITY_DAYS",1)
    monkeypatch.setattr(a,"TRAIN_DAYS",1)
    monkeypatch.setattr(m,"EVAL_DAYS",6)
    monkeypatch.setattr(m,"EXTENDED_DAYS",2)
    monkeypatch.setattr(p,"EARLIER_DAYS",2)
    monkeypatch.setattr(h,"BLOCK_DAYS",2)
    monkeypatch.setattr(h,"MIN_BLOCK_TRADES",2)
    names = [f"A{i:02d}" for i in range(21)]
    data = pd.DataFrame([{"day": i,"symbol":s,"slot":slot,"price":price,"eligible":True,
                          **dict.fromkeys(a.FEATURES,.01),h.label_name(10):.01}
                         for i in range(8) for s in names
                         for slot,price in [("0915",200.),("0930",200.),("0935",200.),("0945",201.)]])
    vdates = [m.previous_session(dates[0]),*dates]
    vix = pd.DataFrame({"vix_source_date":vdates,"vix_available_after_session":vdates,"vix_close_lag":14.})
    c = pd.DataFrame([{"slot":"0930","symbol":s,"period":"0930","side":"BUY","model_version":h.POLICY+"-bar",
                       "minutes":10,"price":200.,"rank":j+1,"strength":50.}
                      for j,s in enumerate(names)])[h.COLS]
    def predict(frame,day,**kwargs):
        return frame.loc[frame.day.eq(day)], c
    monkeypatch.setattr(h,"predict",predict)
    report=m.replay(data,dates,names,dict.fromkeys(names,"hash"),vix)
    assert report["complete_coverage"] and report["historical_gates"]["frozen"]["one"]
    assert report["action"] == "NO_TRADE" and report["conditional_profiles"] == []
    assert len(report["input_window_fingerprints"]) == 8
    assert report["comparison"]["recent"]["frozen"]["one"]["rotation"]["10"]["trades"] == 2
    report["vix"]["source_hash"]="v"
    reference = {"source_hashes": report["source_hashes"],"vix":{"source_hash":"v"},
                 "morning_grid":{k:{"agreement":[{"minutes":10,**report["comparison"][k]["frozen"]["one"]["rotation"]}]}
                                 for k in ("earlier","recent")}}
    assert m.reference_check(report,reference)["status"] == "MATCH"
    changed = {**reference,"source_hashes":{**reference["source_hashes"],names[0]:"changed"}}
    assert m.reference_check(report,changed)["status"] == "METRICS_MATCH_SOURCE_CHANGED"
    changed["morning_grid"]["recent"]["agreement"][0]["10"] = {"net":0}
    assert m.reference_check(report,changed)["status"] == "METRICS_CHANGED"
    assert audit.encode(report)

    import intraday_selection_ui as ui
    roster=[f"NAME{i}" for i in range(500)]
    monkeypatch.setattr(ui,"load_morning",lambda _: {
        **report, "roster_hash":audit.digest(audit.encode(roster)),
        "reference_hash":m.FROZEN_HASH,"reference_check":m.reference_check(report,reference)})
    app = AppTest.from_string("""
from intraday_selection_ui import morning_view
morning_view(lambda: object(), [f"NAME{i}" for i in range(500)])
""").run()
    assert not app.exception
    assert any("Baseline versus" in x.value for x in app.markdown)
    app.radio(key="morning_mode").set_value("rotation").run()
    assert not app.exception
    app.selectbox(key="morning_slip").set_value("5").run()
    assert not app.exception


def test_frozen_publication_does_not_overwrite_other_reports(monkeypatch):
    roster=[f"NAME{i}" for i in range(500)]
    reference={"session":m.END.isoformat(),"policy":m.netdiag.POLICY,"action":"NO_TRADE",
               "roster_hash":audit.digest(audit.encode(roster))}
    raw=audit.encode(reference)
    monkeypatch.setattr(m,"FROZEN_HASH",audit.digest(raw))
    writes={m.FROZEN_PATH:raw,m.netdiag.LATEST:b"diagnostics",audit.LATEST:b"live"}
    monkeypatch.setattr(audit,"authoritative_roster",lambda:roster)
    monkeypatch.setattr(audit,"_download_bytes",lambda _,path:writes.get(path))
    monkeypatch.setattr(audit,"put",lambda _,path,raw:writes.update({path:raw}))
    monkeypatch.setattr(a,"load_archive",lambda *_,**__:(pd.DataFrame(),{}))
    monkeypatch.setattr(m,"replay",lambda *_:{"status":"RETROSPECTIVE_ONLY","vix":{},"complete_coverage":True})
    monkeypatch.setattr(m,"reference_check",lambda *_:{"status":"MATCH"})
    result=m.run(object())
    assert writes[m.LATEST]==audit.encode(result)
    assert writes[m.netdiag.LATEST]==b"diagnostics" and writes[audit.LATEST]==b"live"
    writes[m.FROZEN_PATH]=b"wrong"
    with pytest.raises(ValueError,match="FROZEN_NET"):
        m.run(object())
