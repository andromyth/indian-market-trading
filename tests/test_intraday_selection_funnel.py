import numpy as np
import pandas as pd
import pytest

import intraday_selection_audit as audit
import intraday_selection_funnel as f
import intraday_selection_horizon as h
import intraday_selection_morning as m
import intraday_selection_research as a
import intraday_session_timing as t


def source(dates, price=200., volume=100000.):
    index = pd.DatetimeIndex([f"{d} {s[:2]}:{s[2:]}" for d in dates for s in a.SLOTS], tz=audit.IST)
    price = np.full(len(index), price)
    return pd.DataFrame({"Open": price, "High": price+1, "Low": price-1,
                         "Close": price, "Volume": volume}, index=index)


def test_first_failure_reasons_and_prefix_causality():
    dates = m.session_dates()[-25:]
    day = dates[-1]
    slot = pd.Timestamp(f"{day} 09:30", tz=audit.IST)
    def reason(raw, stamp="0930"):
        panel = f.prepare(raw, "A", dates)
        return int(panel.loc[panel.day.eq(24) & panel.slot.eq(stamp), "eligibility_failure"].iat[0])
    raw = source(dates)
    assert reason(raw) == 0
    assert reason(source(dates, volume=1.)) == 4
    assert reason(source(dates, price=90., volume=1000000.)) == 6
    assert reason(raw.drop(slot)) == 1
    assert reason(raw.drop(slot - pd.Timedelta(minutes=5))) == 2
    assert reason(raw.drop(pd.Timestamp(f"{dates[-3]} 12:00", tz=audit.IST))) == 3
    zero = raw.copy()
    zero.loc[slot, "Volume"] = 0
    assert reason(zero) == 7
    # Future rows and future labels must not disqualify a decision.
    assert reason(raw.drop(slot + pd.Timedelta(minutes=5))) == 0
    old = m.prepare(raw, "A", dates)
    instrumented = f.prepare(raw, "A", dates)
    pd.testing.assert_frame_equal(old, instrumented.loc[instrumented.price.notna()]
                                  .drop(columns="eligibility_failure").reset_index(drop=True))


def test_exact_gates_and_no_label_filter():
    dates = m.session_dates()[-52:]
    raw = source(dates)
    # Real deterministic trending bars give some qualifying signals.
    p = np.tile(np.linspace(200,250,75), len(dates))
    raw[["Open","High","Low","Close"]] = np.column_stack([p,p+1,p-1,p])
    raw = raw.drop(pd.Timestamp(f"{dates[-1]} 09:45", tz=audit.IST))
    data = pd.concat([f.prepare(raw, f"A{i:02d}", dates) for i in range(21)], ignore_index=True)
    h.vix_context(data, dates)
    day = len(dates)-1
    obs = []
    panel, candidates = h.predict(data, day, horizons=(10,), decision_slots=m.DECISIONS,
                                  score_audit=obs.append)
    _, control = h.predict(data.loc[data.price.notna()], day, horizons=(10,), decision_slots=m.DECISIONS)
    pd.testing.assert_frame_equal(candidates, control)
    assert obs and not candidates.empty
    roster = sorted(data.symbol.unique().tolist()) + ["MISSING"]
    counts, ready = f.eligibility_counts(panel, roster)
    scores = pd.concat(obs)
    finite = f.score_counts(counts, ready, scores, candidates)
    assert counts["SOURCE_UNAVAILABLE"] == 12
    assert counts["CURRENT_BAR_INVALID"] == 21
    assert sum(counts.values()) == len(roster)*12
    assert counts["QUALIFIED"] == len(candidates)
    skill, bands = f.diagnostics(panel, finite)
    assert skill["scored"] > skill["labelled"]
    assert sum(v["rows"] for v in bands.values()) == skill["scored"]
    assert sum(v["filled"]+v["unresolved"]+v["rejected"] for v in bands.values()) == skill["scored"]
    mutated = data.copy()
    mutated.loc[mutated.day.eq(day), f.LABEL] = np.nan
    obs2 = []
    _, same = h.predict(mutated, day, horizons=(10,), decision_slots=m.DECISIONS, score_audit=obs2.append)
    pd.testing.assert_frame_equal(candidates, same)
    pd.testing.assert_frame_equal(scores, pd.concat(obs2))


def test_cost_vs_disagreement_and_no_fit():
    ready = pd.DataFrame(index=[0,1,2,3])
    scores = pd.DataFrame({"symbol":["A","B","C"], "slot":"0930",
                           "expected_bps":[9.,20.,20.], "cost_bps":[10.,10.,10.],
                           "strength":[-1.,10.,10.], "probability":[.6,.4,.6],
                           "direction_agrees":[True,False,True]})
    counts = dict.fromkeys(f.CAUSES,0)
    selected = scores.iloc[[2]]
    f.score_counts(counts, ready, scores, selected)
    assert [counts[k] for k in ("NOT_SCORED","COST_HURDLE","DIRECTION_DISAGREEMENT","QUALIFIED")] == [1,1,1,1]
    with pytest.raises(ValueError, match="CANDIDATE_MISMATCH"):
        f.score_counts(counts, ready, scores, selected.iloc[:0])
    panel = pd.DataFrame({"symbol":["A"], "slot":["0930"], "price":[200.], f.LABEL:[np.nan]})
    empty = pd.DataFrame(columns=["slot", *t.KEYS, "price", "strength", "expected_bps",
                                  "probability", "cost_bps", "direction_agrees"])
    for k in ("price","strength","expected_bps","probability","cost_bps"):
        empty[k] = empty[k].astype(float)
    empty["direction_agrees"] = empty.direction_agrees.astype(bool)
    counts = dict.fromkeys(f.CAUSES,0)
    f.score_counts(counts, ready, empty, selected.iloc[:0])
    assert counts["NOT_SCORED"] == 4
    skill, bands = f.diagnostics(panel, empty)
    assert skill["scored"] == skill["labelled"] == 0
    info = f.aggregate([{"causes":counts,"skill":skill,"bands":bands}])
    assert info["skill"]["brier"] is None
    assert audit.encode(info)


def test_isolated_report_paths(monkeypatch):
    roster = [f"X{i}" for i in range(500)]
    reference = {"policy":m.POLICY,"action":"NO_TRADE","session":m.END.isoformat(),
                 "roster_hash":audit.digest(audit.encode(roster)), "vix":{"source_hash":"none"}}
    raw = audit.encode(reference)
    monkeypatch.setattr(f,"REFERENCE_HASH",audit.digest(raw))
    writes={f.REFERENCE_PATH:raw,m.LATEST:b"frozen",audit.LATEST:b"live"}
    monkeypatch.setattr(audit,"authoritative_roster",lambda:roster)
    monkeypatch.setattr(audit,"_download_bytes",lambda _,path:writes.get(path))
    monkeypatch.setattr(audit,"put",lambda _,path,raw:writes.update({path:raw}))
    monkeypatch.setattr(a,"load_archive",lambda *_,**__:(pd.DataFrame(),{}))
    monkeypatch.setattr(f,"replay",lambda *_:{"status":"RETROSPECTIVE_DIAGNOSTICS",
                                                "reference_mismatch_days":[],"vix":{"available_days":0}})
    result=f.run(object())
    assert result["status"] == "INCOMPLETE_OR_CHANGED_CONTEXT"
    assert writes[m.LATEST]==b"frozen" and writes[audit.LATEST]==b"live"
    assert writes[f.LATEST]==audit.encode(result)
    writes[f.REFERENCE_PATH]=b"incorrect"
    with pytest.raises(ValueError,match="REFERENCE_MISSING_OR_CHANGED"):
        f.run(object())


def test_short_walk_forward_reproduces_reference_and_readonly_ui(monkeypatch):
    from streamlit.testing.v1 import AppTest
    import intraday_selection_ui as ui
    dates = m.session_dates()[-5:]
    monkeypatch.setattr(a,"LIQUIDITY_DAYS",1)
    monkeypatch.setattr(a,"TRAIN_DAYS",1)
    monkeypatch.setattr(m,"EVAL_DAYS",3)
    monkeypatch.setattr(m,"EXTENDED_DAYS",1)
    monkeypatch.setattr(m.pooled,"EARLIER_DAYS",1)
    roster = ["A","B"]
    raw = source(dates)
    data = pd.concat([f.prepare(raw,s,dates) for s in roster],ignore_index=True)
    # Flat source yields no qualifying trades; 1-day training cannot satisfy
    # the minimum fit support, but the complete decision denominator remains.
    coverage = [{"session":d.isoformat(),"frozen_candidates":0} for d in dates[2:]]
    reference = {"coverage":coverage,"daily":{"frozen":[
        {"session":d.isoformat(),"one":{"5":[],"10":[]}} for d in dates[2:]]},
                 "source_hashes":{"A":"a","B":"b"}}
    report = f.replay(data,dates,roster,{"A":"a","B":"b"},None,reference)
    assert report["reference_mismatch_days"] == []
    assert sum(report["all"]["causes"].values()) == 3*2*12
    assert report["all"]["causes"]["NOT_SCORED"] == 3*2*12
    assert report["action"] == "NO_TRADE"
    assert audit.encode(report)
    names = [f"X{i}" for i in range(500)]
    ui_report = {**report,"roster_hash":audit.digest(audit.encode(names)),"vix_match":True}
    monkeypatch.setattr(ui,"load_funnel",lambda _:ui_report)
    app = AppTest.from_string("""
from intraday_selection_ui import funnel_view
funnel_view(lambda: object(), [f"X{i}" for i in range(500)])
""").run()
    assert not app.exception
    assert any("First failed gate" in x.value for x in app.markdown)
    app.selectbox(key="funnel_cohort").set_value("recent").run()
    assert not app.exception
