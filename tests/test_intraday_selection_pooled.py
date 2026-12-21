from datetime import date

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

import intraday_selection_audit as audit
import intraday_selection_horizon as h
import intraday_selection_pooled as p
import intraday_session_timing as timing


def candidates(n=8, *, period="0915", minutes=20, bps=30., version=h.POLICY+"-open"):
    return pd.DataFrame([{"period": period, "side": "BUY", "model_version": version,
                          "minutes": minutes, "symbol": f"A{i}", "slot": period,
                          "strength": 50.-i, "price": 200., "rank": i+1,
                          "result": "SIMULATED", "bps": bps}
                         for i in range(n)])


def history(n=15, *, bps=30., band="LOW", names=8):
    return {f"2026-01-{d:02}": p.training_rows(candidates(names, bps=bps), f"2026-01-{d:02}", band)
            for d in range(1, n+1)}


def test_disjoint_calendar():
    dates = p.session_dates(date(2026, 12, 18))
    assert len(dates) == 230 and len(set(dates)) == 230
    assert dates[139] < dates[140]
    assert dates[140:] == h.session_dates(dates[-1])[-90:]


def test_pooled_support_and_current_regime():
    groups = p.profiles(history(), "2026-01-16")
    assert len(groups) == 1
    g = groups[0]
    assert audit.encode(groups)  # publication uses strict JSON, including group minutes.
    assert (g["days"], g["symbol_days"], g["symbols"], g["mean"]) == (15,120,8,30.)
    assert len(p.match_profiles(candidates(), groups, "LOW")) == 8
    assert not p.match_profiles(candidates(), groups, "MID")
    assert not p.match_profiles(candidates(minutes=60), groups, "LOW")
    assert not p.match_profiles(candidates(version=h.POLICY+"-bar"), groups, "LOW")
    assert not p.match_profiles(candidates(), groups, None)
    assert not p.profiles(history(n=11), "2026-01-16")
    assert not p.profiles(history(names=1), "2026-01-16")
    assert not p.profiles(history(bps=-1), "2026-01-16")
    with pytest.raises(ValueError, match="NON_CAUSAL"):
        p.profiles(history(), "2026-01-15")


def test_daily_clustering_and_first_opportunity():
    a = candidates(8, bps=20.)
    late = a.copy()
    late["slot"], late["bps"] = "0920", 10_000.
    one = p.training_rows(pd.concat([a, late]), "2026-01-01", "LOW")
    assert one.settled.iat[0] == 8 and one["mean"].iat[0] == 20.
    assert one.leader.iat[0] == 20.
    # Do not allow a profitable later quote to replace a failed first fill.
    a.loc[0, "result"] = "REJECTED"
    a.loc[0, "bps"] = np.nan
    rejected = p.training_rows(pd.concat([a, late]), "2026-01-01", "LOW")
    assert rejected.rejected.iat[0] == 1 and rejected.leader.iat[0] == 0
    assert rejected.settled.iat[0] == 7
    a.loc[0, "result"] = "UNRESOLVED"
    unresolved = p.training_rows(pd.concat([a, late]), "2026-01-01", "LOW")
    assert unresolved.unresolved.iat[0] == 1 and np.isnan(unresolved["mean"].iat[0])
    assert p.training_rows(a, "2026-01-01", None).empty
    assert p.training_rows(a.iloc[:0], "2026-01-01", "LOW").empty


def test_no_pseudoreplication_and_leader_guard():
    # Same 15 dates, but multiply the number of names on one adverse date.
    prior = history()
    adverse = p.training_rows(candidates(200, bps=-100.), "2026-01-01", "LOW")
    prior["2026-01-01"] = adverse
    # 14 positive days and 1 negative day, group mean equals date average,
    # not the 200-name adverse day's overweighted stock-row mean.
    groups = p.profiles(prior, "2026-01-16")
    assert groups and groups[0]["mean"] == pytest.approx((14*30-100)/15, abs=1e-5)
    # Positive cross-section but losing first leader is not eligible.
    losing = candidates(8)
    losing.loc[0, "bps"] = -30.
    bad = {d: p.training_rows(losing, d, "LOW") for d in history()}
    assert not p.profiles(bad, "2026-01-16")
    # An unresolved parent regime cannot lend support to a valid regime.
    losing.loc[0, "result"] = "UNRESOLVED"
    losing.loc[0, "bps"] = np.nan
    prior["2026-01-16"] = p.training_rows(losing, "2026-01-16", "MID")
    assert not p.profiles(prior, "2026-01-17")


def test_regime_boundaries_and_missing():
    assert [p.regime(x) for x in (None, np.nan, 0, 14.99, 15, 19.99, 20)] == [
        None, None, None, "LOW", "MID", "MID", "HIGH"]
    assert p.day_regime(pd.DataFrame({"vix_missing": [1], "vix_prior_close": [0.]})) is None


def test_gate_blocks_and_frozen_baseline():
    win = {"result": "SIMULATED", "net": 100.}
    days = [{"session": str(i), "rotation": {"10": [win]}} for i in range(30)]
    assert p.block_rows(days)[0]["passed"]
    assert not p.block_rows(days[:-1])[0]["passed"]
    days[0]["rotation"]["10"] = [{"result": "UNRESOLVED", "net": None}]
    assert not p.block_rows(days)[0]["passed"]
    report = {"session": "2026-12-18", "source_hashes": {"ABC":"x"}, "vix":{"source_hash":"v"},
              "comparison":{"recent":{"symbol":{"rotation":{"10":{"net": -135.36}}}}}}
    frozen = {"session": report["session"], "source_hashes": {"ABC":"x"}, "vix":{"source_hash":"v"},
              "rotation":{"10":{"net": -135.36}}}
    assert p.frozen_comparison(report, frozen) == "MATCH"
    assert p.frozen_comparison(report, {**frozen, "rotation":{}}) == "FROZEN_BASELINE_MISMATCH"
    assert p.frozen_comparison(report, {**frozen, "source_hashes":{}}) == "FROZEN_SOURCE_CHANGED"
    assert p.frozen_comparison(report, {}) == "FROZEN_BASELINE_UNAVAILABLE"


def test_mobile_view_and_isolated_publication(monkeypatch):
    app = AppTest.from_string("""
from datetime import datetime
from market_session_guard import IST
from intraday_selection_ui import render
render({}, datetime(2026, 12, 21, 8, 0, tzinfo=IST))
""").run()
    menu = app.radio(key="selection_view")
    assert "Pooled calibration research" in menu.options
    menu.set_value("Pooled calibration research").run()
    assert not app.exception
    assert any("09:15" in x.value for x in app.caption)
    assert any("first pooled calibration workflow" in x.value for x in app.info)
    roster = [f"A{i}" for i in range(500)]
    writes = {audit.LATEST:b"live", h.LATEST:audit.encode({"session":"2026-12-17"})}
    monkeypatch.setattr(audit,"authoritative_roster",lambda:roster)
    monkeypatch.setattr(audit,"_download_bytes",lambda _,path:writes.get(path))
    monkeypatch.setattr(audit,"put",lambda _,path,data:writes.update({path:data}))
    monkeypatch.setattr(p.archive,"load_archive",lambda *_,**__: (pd.DataFrame(),{}))
    report = {"session":"2026-12-18","action":"NO_TRADE","vix":{},"conditional_profiles":[]}
    monkeypatch.setattr(p,"replay",lambda *_:report)
    result = p.run(object(),date(2026,12,18))
    assert writes[audit.LATEST] == b"live"
    assert writes[h.LATEST] == audit.encode({"session":"2026-12-17"})
    assert writes[p.LATEST] == audit.encode(result)


def test_replay_same_forecast_and_execution_isolation(monkeypatch):
    dates = p.session_dates(date(2026, 12, 18))[-18:]
    # Short synthetic replay exercises full causal pipeline without 180 mock refits.
    monkeypatch.setattr(p, "EARLIER_DAYS", 3)
    monkeypatch.setattr(p, "RECENT_DAYS", 3)
    monkeypatch.setattr(p, "EVAL_DAYS", 6)
    monkeypatch.setattr(p.archive, "LIQUIDITY_DAYS", 0)
    monkeypatch.setattr(p.archive, "TRAIN_DAYS", 0)
    monkeypatch.setattr(timing, "WINDOW", 12)
    monkeypatch.setattr(h, "BLOCK_DAYS", 3)
    monkeypatch.setattr(h, "MIN_BLOCK_TRADES", 3)
    names = [f"A{i}" for i in range(8)]
    frames = []
    for i in range(len(dates)):
        frames.append(pd.DataFrame([{"day": i, "symbol": name, "slot": slot,
                                     "price": price, "eligible": True, "quote": "OK"}
                                    for name in names
                                    for slot, price in [("0915", 200.), ("0920", 200.), ("0940",201.)]]))
    data = pd.concat(frames, ignore_index=True)
    vix_dates = [p.previous_trading_day(dates[0]), *dates]
    vix = pd.DataFrame({"vix_source_date": vix_dates, "vix_available_after_session": vix_dates,
                        "vix_close_lag": 14.})
    def predict(panel, day):
        return panel.loc[panel.day.eq(day)], candidates()[h.COLS]
    monkeypatch.setattr(h, "predict", predict)
    report = p.replay(data, dates, names, dict.fromkeys(names, "hash"), vix)
    assert report["evaluation_days"] == 6 and report["block_gate_passed"]
    for key, n in (("earlier",3), ("recent",3)):
        stats = report["comparison"][key]
        assert stats["pooled"]["rotation"] == stats["symbol"]["rotation"]
        assert stats["pooled"]["rotation"]["10"]["trades"] == n
    assert report["action"] == "NO_TRADE" and report["conditional_profiles"] == []
    assert not report["both_cohorts_improved"] and not report["historical_gate_passed"]
    assert audit.encode(report)
