import json

import numpy as np
import pandas as pd
import pytest
from threadpoolctl import threadpool_limits

import intraday_selection_boosted as b


def test_net_labels_delayed_fills_no_entry_and_missing_exit():
    panel = pd.DataFrame({
        "slot": ["0930", "0935", "0940", "0945"] * 3,
        "symbol": np.repeat(["A", "B", "C"], 4),
        "eligible": [True, False, False, False] * 3,
        "price": [200., 201., 205., 203., 200., 220., 205., 201., 200., 200., 206., np.nan],
    })
    rows = b.examples(panel).set_index("symbol")
    # 124 shares at next candle close, held ten minutes. Side-specific fees.
    buy, sell = 124 * 201, 124 * 203
    assert rows.at["A", "buy_net"] == pytest.approx(sell - buy - b.timing.charges(buy, sell) - buy * .001)
    assert rows.at["A", "sell_net"] == pytest.approx(buy - sell - b.timing.charges(sell, buy) - buy * .001)
    assert rows.loc["B", b.TARGETS].eq(0).all()
    assert rows.loc["C", b.TARGETS].isna().all()


def test_past_only_fit_both_sides_and_insufficient_history():
    past = pd.DataFrame({"day": np.repeat(np.arange(30), 40),
                         **dict.fromkeys(b.FEATURES, 0.)})
    past["r1"] = np.tile([-1., 1.], len(past)//2)
    past["buy_net"] = 100 * past.r1 - 35
    past["sell_net"] = -100 * past.r1 - 35
    today = past.iloc[:3].assign(day=30, symbol=["B", "A", "C"], eligible=True,
                                 price=200., slot=["0930", "0930", "1030"], return_10=np.nan)
    with threadpool_limits(limits=1):
        scores = b.predict(past, today, 30)
        changed = today.assign(buy_net=1e9, sell_net=-1e9, return_10=9.)
        extra = pd.concat([past, changed, changed.assign(day=31), changed.assign(day=-1)])
        pd.testing.assert_frame_equal(scores, b.predict(extra, changed, 30))
    assert dict(zip(scores.symbol, scores.side)) == {"A": "BUY", "B": "SELL"}
    assert len(b.select(scores)) == 2
    insufficient = past[past.day < 19]
    assert b.select(b.predict(insufficient, today, 30)).empty
    assert b.evaluate(insufficient, today, 30, "demo")["rotation"] == {"5": [], "10": []}


def test_no_trade_on_nonpositive_ambiguous_or_invalid_scores():
    scores = pd.DataFrame({"symbol": list("BADCEFG"), "slot": "0930", "price": 100.,
                           "strength": [3., 3., 0., -1., 10., np.nan, np.inf],
                           "direction_score": [2., 1., 1., 1., 0., 1., 1.],
                           "minutes": 10, "period": "0930", "model_version": b.POLICY, "side": "BUY"})
    picks = b.select(scores)
    assert picks.symbol.tolist() == ["A", "B"]
    assert picks["rank"].tolist() == [1, 2]


def test_reference_guard_and_isolated_output(monkeypatch):
    roster = [f"X{i}" for i in range(500)]
    sources = dict.fromkeys(roster, "sample")
    vix = pd.DataFrame({"test": [0]}).to_parquet()
    raw = b.audit.encode({"roster_hash": b.audit.digest(b.audit.encode(roster)),
                          "vix": {"source_hash": b.audit.digest(vix)}, "source_hashes": sources})
    monkeypatch.setattr(b.funnel, "REFERENCE_HASH", b.audit.digest(raw))
    writes = {b.funnel.REFERENCE_PATH: raw, b.horizon.VIX_PATH: vix}
    monkeypatch.setattr(b.audit, "authoritative_roster", lambda: roster)
    monkeypatch.setattr(b.audit, "_download_bytes", lambda _, path: writes[path])
    monkeypatch.setattr(b.archive, "load_archive", lambda *a, **kw: (None, sources))
    monkeypatch.setattr(b, "replay", lambda *a: {"action": "NO_TRADE"})
    monkeypatch.setattr(b.audit, "put", lambda _, path, value: writes.update({path: value}))
    b.run(object())
    outputs = [k for k in writes if k.startswith(b.ROOT + "/")]
    assert len(outputs) == 1 and len(writes) == 3
    assert json.loads(writes[outputs[0]])["action"] == "NO_TRADE"
    writes[b.horizon.VIX_PATH] = b"changed"
    with pytest.raises(ValueError, match="VIX_MISMATCH"):
        b.run(object())
    writes[b.funnel.REFERENCE_PATH] = b"changed"
    with pytest.raises(ValueError, match="REFERENCE_MISSING_OR_CHANGED"):
        b.run(object())


def test_peer_check_rejects_shared_move_and_preserves_cost_and_breadth():
    n = b.morning.MIN_BREADTH
    scores = pd.DataFrame({"symbol": [f"A{i}" for i in range(n)], "slot": "0930", "price": 200.,
                           "strength": 15., "direction_score": 100., "minutes": 10, "period": "0930",
                           "model_version": b.POLICY, "side": "BUY"})
    assert len(b.select(scores)) == n
    assert b.select(scores, peer_check=True).empty
    scores.loc[0, ["strength", "direction_score"]] = [70., 210.]
    scores.loc[1, ["strength", "direction_score", "side"]] = [-1., -68., "SELL"]
    assert b.select(scores.iloc[:-1], peer_check=True).empty
    other = scores.assign(slot="0935", direction_score=-scores.direction_score,
                          side=scores.side.map({"BUY": "SELL", "SELL": "BUY"}))
    both = pd.concat([scores, other], ignore_index=True)
    picked = b.select(both, peer_check=True)
    assert list(picked.symbol) == ["A0", "A0"]
    assert list(picked.strength) == [20., 20.]
    assert list(picked.side) == ["BUY", "SELL"]
    assert scores.strength.iat[0] == 70.


def test_replay_checks_fingerprints_and_preserves_empty_account(monkeypatch):
    dates = b.morning.session_dates()[-5:]
    monkeypatch.setattr(b.archive, "LIQUIDITY_DAYS", 1)
    monkeypatch.setattr(b.archive, "TRAIN_DAYS", 1)
    monkeypatch.setattr(b.morning, "EVAL_DAYS", 3)
    monkeypatch.setattr(b.morning, "EXTENDED_DAYS", 1)
    monkeypatch.setattr(b.morning.pooled, "EARLIER_DAYS", 1)
    index = pd.DatetimeIndex([f"{d} {s[:2]}:{s[2:]}" for d in dates for s in b.archive.SLOTS],
                             tz=b.audit.IST)
    bars = pd.DataFrame({"Open": 200., "High": 201., "Low": 199., "Close": 200., "Volume": 100000.},
                        index=index)
    data = b.morning.prepare(bars, "TEST", dates)
    previous = [b.morning.previous_session(d) for d in dates]
    vix = pd.DataFrame({"vix_source_date": previous, "vix_available_after_session": previous,
                        "vix_close_lag": 15.})
    reference = b.morning.replay(data.copy(), dates, ["TEST"], {"TEST": "hash"}, vix)
    report = b.replay(data.copy(), dates, vix, reference)
    assert report["action"] == "NO_TRADE"
    assert report["scored"] == 0 and report["mean_slot_rank_ic"] is None
    assert all(not row["passed"] for row in report["one_entry"].values())
    assert b.audit.encode(report)
    with pytest.raises(ValueError, match="INCOMPLETE_HISTORY"):
        b.replay(data.copy(), dates, vix.iloc[1:], reference)
    data.loc[data.day.eq(3), "price"] += 1
    with pytest.raises(ValueError, match="INPUT_DRIFT"):
        b.replay(data, dates, vix, reference)
