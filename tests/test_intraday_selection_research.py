from datetime import date

import numpy as np
import pandas as pd
import pytest

import intraday_selection_research as research
import intraday_selection_audit as audit


@pytest.fixture(scope="module")
def bars():
    dates = research.session_dates(date(2026, 12, 18))
    index = pd.DatetimeIndex([f"{d} {s[:2]}:{s[2:]}" for d in dates for s in research.SLOTS], tz=audit.IST)
    price = 200 + 2 * np.sin(np.arange(len(index)) / 20)
    frame = pd.DataFrame({"Open": price, "High": price + 1, "Low": price - 1,
                          "Close": price, "Volume": 100_000.}, index=index)
    return dates, frame


def test_prefix_not_selected_by_future_or_missing_close(bars):
    dates, source = bars
    day = 55
    base = research.prepare(source, "ABC", dates)
    cut = pd.Timestamp(f"{dates[day]} 12:00", tz=audit.IST)
    changed = source.drop(source.loc[cut:cut.replace(hour=15, minute=30)].index)
    rebuilt = research.prepare(changed, "ABC", dates)
    early = base.day.eq(day) & base.slot.lt("1200")
    pd.testing.assert_frame_equal(base.loc[early, research.FEATURES], rebuilt.loc[early, research.FEATURES])
    assert rebuilt.loc[early, "eligible"].all()
    assert rebuilt.loc[early, "close"].isna().all()
    assert not rebuilt.loc[base.day.eq(day) & base.slot.ge("1200"), "eligible"].any()
    assert "0915" not in base.slot.unique()
    assert base.loc[base.day.lt(research.LIQUIDITY_DAYS), "eligible"].sum() == 0


def test_exact_bar_and_missing_execution_price(bars):
    dates, source = bars
    day = 55
    t = pd.Timestamp(f"{dates[day]} 11:35", tz=audit.IST)
    changed = pd.concat([source, source.loc[[t]]])
    prepared = research.prepare(changed, "ABC", dates)
    assert prepared.loc[prepared.day.eq(day) & prepared.slot.eq("1135"), "price"].isna().all()
    assert prepared.loc[prepared.day.eq(day) & prepared.slot.eq("1130"), "eligible"].all()
    with pytest.raises(ValueError, match="UNVERIFIED_NATIVE_SCHEMA"):
        research.prepare(source.tz_localize(None), "ABC", dates)


def test_daily_fit_strict_cutoff_and_unavailable_history(bars):
    dates, source = bars
    data = research.prepare(source, "ABC", dates)
    day = 55
    first, info = research.predict(data, day)
    changed = data.copy()
    changed.loc[changed.day.ge(day), "label"] = 5000.
    changed.loc[changed.day.gt(day), research.FEATURES] = -5000.
    second, _ = research.predict(changed, day)
    pd.testing.assert_frame_equal(first[["p", "expected"]], second[["p", "expected"]])
    assert info["last_training_day"] == day - 1
    assert info["training_days"] == research.TRAIN_DAYS
    assert first.p.notna().any()
    empty, info = research.predict(data, 0)
    assert info["last_training_day"] is None
    assert empty.p.isna().all()


def test_empty_source_fails_closed(bars):
    dates, _ = bars
    with pytest.raises(ValueError, match="NO_NATIVE_BARS"):
        research.replay(pd.DataFrame(), dates, ["ABC"], {})


def test_publish_isolated_and_deduplicated(monkeypatch):
    end = date(2026, 12, 18)
    roster = [f"NAME{i}" for i in range(500)]
    monkeypatch.setattr(audit, "authoritative_roster", lambda: roster)
    writes = {audit.LATEST: b"original live report"}
    monkeypatch.setattr(audit, "_download_bytes", lambda _, path: writes.get(path))
    monkeypatch.setattr(audit, "put", lambda _, path, payload: writes.update({path: payload}))
    monkeypatch.setattr(research, "load_archive", lambda *_: (pd.DataFrame(), {}))
    report = {"policy": research.POLICY, "session": end.isoformat(), "status": "RESEARCH_ONLY",
              "roster_hash": audit.digest(audit.encode(roster))}
    monkeypatch.setattr(research, "replay", lambda *_: report)
    assert research.run(object(), end) == report
    assert writes[audit.LATEST] == b"original live report"
    assert audit.encode(report) == writes[research.LATEST]
    assert all(path.startswith(research.ROOT) for path in writes if path != audit.LATEST)
    monkeypatch.setattr(research, "load_archive", lambda *_: pytest.fail("duplicate run"))
    assert research.run(object(), end) == report
