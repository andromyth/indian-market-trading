from datetime import date

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

import intraday_selection_audit as audit
import intraday_selection_research as archive
import intraday_selection_horizon as h
import intraday_session_timing as timing
from intraday_selection_ui import agreed_profiles


@pytest.fixture(scope="module")
def bars():
    dates = h.session_dates(date(2026, 12, 18))
    index = pd.DatetimeIndex([f"{d} {s[:2]}:{s[2:]}" for d in dates for s in archive.SLOTS], tz=audit.IST)
    # Large, deterministic upward session moves; ensures nonempty scores.
    prices = np.tile(np.linspace(200, 250, 75), len(dates))
    return dates, pd.DataFrame({"Open": prices, "High": prices + 1, "Low": prices - 1,
                                "Close": prices, "Volume": 100_000.}, index=index)


def test_0915_only_accesses_open_and_prior_data(bars):
    dates, source = bars
    first = h.prepare(source, "ABC", dates)
    day = 55
    changed = source.copy()
    stamp = pd.Timestamp(f"{dates[day]} 09:20", tz=audit.IST)
    changed.loc[stamp, ["High", "Low", "Close", "Volume"]] = np.nan
    second = h.prepare(changed, "ABC", dates)
    cols = ["eligible", "price", *archive.FEATURES]
    mask = first.day.eq(day) & first.slot.eq("0915")
    pd.testing.assert_frame_equal(first.loc[mask, cols], second.loc[mask, cols])
    assert first.loc[mask, "eligible"].all()
    assert first.loc[mask, archive.FEATURES[1:]].isna().all().all()
    assert first.loc[mask, "return_5"].iat[0] == pytest.approx(
        source.loc[stamp + pd.Timedelta(minutes=5), "Close"] / source.loc[stamp, "Close"] - 1)
    assert second.loc[mask, "return_5"].isna().all()
    assert first.loc[first.slot.eq("1435"), "return_60"].isna().all()
    assert first.loc[first.slot.eq("1530"), "return_5"].isna().all()


def test_past_only_fits_and_empty_day(bars):
    dates, source = bars
    first = pd.concat([h.prepare(source, f"A{i}", dates) for i in range(8)], ignore_index=True)
    h.vix_context(first, dates)
    day = 55
    panel, candidates = h.predict(first, day)
    assert not candidates.empty and "0915" in candidates.slot.unique()
    altered = first.copy()
    labels = [h.label_name(m) for m in timing.HORIZONS]
    altered.loc[altered.day.ge(day), labels] = -1000.
    altered.loc[altered.day.gt(day), archive.FEATURES] = 1000.
    _, same = h.predict(altered, day)
    pd.testing.assert_frame_equal(candidates, same)
    # Horizon-specific merge must yield a single execution per horizon candidate.
    assert len(timing.outcomes(panel, candidates)) == len(candidates)
    empty_panel, empty = h.predict(first, 0)
    assert empty.empty
    assert timing.outcomes(empty_panel, empty).empty


def test_vix_exact_previous_session_only(bars):
    dates, _ = bars
    i = 90
    sample = pd.DataFrame({"day": [i, i+1, i+2]})
    values = pd.DataFrame({"vix_source_date": [dates[i-1], dates[i], dates[i+2]],
                           "vix_available_after_session": [dates[i-1], dates[i+1], dates[i+2]],
                           "vix_close_lag": [16., 99., 100.]})
    context = h.vix_context(sample, dates, values)
    assert context["target_prior_close"] is None
    latest = pd.DataFrame({"vix_source_date": [dates[-1]], "vix_available_after_session": [dates[-1]], "vix_close_lag": [13.39]})
    assert h.vix_context(sample.copy(), dates, latest)["target_prior_close"] == 13.39
    assert list(sample.vix_prior_close) == [16., 0., 0.]
    assert list(sample.vix_missing) == [0., 1., 1.]


def test_block_gate():
    win = {"result": "SIMULATED", "net": 100.}
    days = [{"session": str(i), "rotation": {"10": [win]}} for i in range(90)]
    blocks, passed = h.block_results(days)
    assert passed and len(blocks) == 3
    days[0]["rotation"] = {"10": [{"result": "UNRESOLVED", "net": None}]}
    assert not h.block_results(days)[1]
    assert not h.block_results(days[:89])[1]
    assert not h.block_results([])[1]


def test_current_direction_agreement_is_not_live_horizon_scoring():
    board = {"slot": "0915", "rows": [{"symbol": "ABC", "side": "BUY"}]}
    profile = {"symbol": "ABC", "side": "BUY", "period": "0915", "minutes": 25, "score": 10.,
               "model_version": h.POLICY + "-open"}
    assert agreed_profiles(board, [profile, {**profile, "side": "SELL"}]) == [profile]
    assert not agreed_profiles({**board, "slot": "1435"}, [profile])
    assert not agreed_profiles(board, [])
    assert not agreed_profiles(board, [{**profile, "model_version": h.POLICY + "-bar"}])


def test_mobile_view_visible_with_no_original_report():
    app = AppTest.from_string("""
from datetime import datetime
from market_session_guard import IST
from intraday_selection_ui import render
render({}, datetime(2026, 12, 21, 8, 0, tzinfo=IST))
""").run()
    assert not app.exception
    menu = app.radio(key="selection_view")
    assert "Archive research" in menu.options
    menu.set_value("Daily stock / time selector").run()
    assert not app.exception
    assert any("09:15" in c.value for c in app.caption)
    assert any("first horizon research report" in i.value for i in app.info)


def test_publish_no_live_mutation(monkeypatch):
    end = date(2026, 12, 18)
    roster = [f"NAME{i}" for i in range(500)]
    monkeypatch.setattr(audit, "authoritative_roster", lambda: roster)
    writes = {audit.LATEST: b"original", archive.LATEST: b"old archive"}
    monkeypatch.setattr(audit, "_download_bytes", lambda _, path: writes.get(path))
    monkeypatch.setattr(audit, "put", lambda _, path, payload: writes.update({path: payload}))
    monkeypatch.setattr(archive, "load_archive", lambda *_, **__: (pd.DataFrame(), {}))
    report = {"policy": h.POLICY, "session": end.isoformat(), "vix": {},
              "roster_hash": audit.digest(audit.encode(roster))}
    monkeypatch.setattr(h, "replay", lambda *_: report)
    assert h.run(object(), end) == report
    assert writes[audit.LATEST] == b"original" and writes[archive.LATEST] == b"old archive"
    assert writes[h.LATEST] == audit.encode(report)


@pytest.mark.parametrize("up,down,gain,loss,legacy,neutral", [
    (4, 2, .02, -.01, False, True),   # 40% up, 20% down, 40% flat
    (4, 4, .01, -.02, True, False),   # equal votes despite negative mean
    (2, 6, .01, -.02, True, True),
    (0, 0, .00, .00, False, False),
])
def test_neutral_direction_preserves_probability_and_cost(up, down, gain, loss, legacy, neutral):
    labels = [gain] * up + [loss] * down + [0.] * (10 - up - down)
    data = pd.DataFrame({"day": np.repeat(np.arange(31), 10), "slot": "0930",
                         "symbol": list("ABCDEFGHIJ") * 31, "eligible": True, "price": 200.,
                         "return_10": labels * 30 + [np.nan] * 10,
                         **dict.fromkeys([*archive.FEATURES, *h.VIX_FEATURES], 0.)})
    observed = []
    for flag, passes in [(False, legacy), (True, neutral)]:
        _, picks = h.predict(data, 30, horizons=(10,), neutral_ties=flag, score_audit=observed.append)
        assert len(picks) == (10 if passes else 0)
        assert observed[-1].model_version.str.endswith("-neutral-ties").eq(flag).all()
        np.testing.assert_allclose(observed[-1].probability, up / 10)
    cols = ["expected_bps", "probability", "cost_bps", "strength"]
    pd.testing.assert_frame_equal(observed[0][cols], observed[1][cols])
