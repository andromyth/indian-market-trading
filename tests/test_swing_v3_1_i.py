from datetime import date
import json
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

import all_nse_delivery_model as adm
import swing_v3_1_i as model
import swing_v3_1_preopen_scoring as publisher


def test_replay_decision_guard_and_boundary():
    seed = pd.read_csv(model.DATA / "calibration.csv")
    rows = [dict(x=r[model.FEATURES].tolist(), target=r.target, exit=r.exit)
            for _, r in seed.dropna().iterrows()]
    x = [19.6835443038, -8.6171505793, -2.6948989329, 3.2119549819, 11.2917116724]
    d = model.choose(x, rows, "H")
    assert d["edge_pp"] == pytest.approx(.2217727062)
    assert d["completed"] == 152 and d["choice"] == "H" and d["component"] == "G"
    flat = [dict(x=x, target=0., exit="2026-12-30")] * 30
    assert model.choose([40, *x[1:]], flat, "H")["component"] == "H"
    assert model.choose([40, *x[1:]], flat[:-1], "H")["component"] == "G"
    with pytest.raises(ValueError):
        model.choose([np.nan, *x[1:]], flat, "H")


def test_maturity_and_missing_prices():
    dates = pd.bdate_range("2027-02-01", periods=11)
    op = pd.DataFrame(100., index=dates, columns=["A", "B"])
    low = op.copy()
    low.iloc[4, 0] = 95.
    op.iloc[10, 1] = 103.
    row = dict(entry="2027-02-01", baskets={"G": {"A": 100.}, "H": {"B": 100.}})
    model._settle(row, op.iloc[:-1], low)
    assert "target" not in row
    model._settle(row, op, low.drop(columns="B"))
    assert "target" not in row
    model._settle(row, op, low)
    assert row["target"] == pytest.approx(3.)  # +1pp return and 2pp dip penalty avoided
    assert row["exit"] == dates[-1].date().isoformat()


def _inputs():
    names = pd.read_csv(model.DATA / "sectors.csv").groupby("sector").head(6).symbol.tolist()
    dates = pd.bdate_range(end="2026-12-30", periods=60)
    panel = pd.MultiIndex.from_product([dates, names], names=["date", "symbol"]).to_frame(index=False)
    panel = panel.assign(open=100., close=100., high=101., low=99., volume=1e6, delivery_pct=50.)
    frame = panel.tail(len(names)).copy().assign(
        prob_up_5d=.6, prob_up_10d=.6, sigma_daily_pct=2., pred_ret_5d_pct=1., pred_ret_10d_pct=2.,
        is_tradable_swing=True, ca_review=False, is_lower_circuit=False, is_upper_circuit=False,
        adv20_inr=1e8, blend_score=np.linspace(.5, .1, len(names)), news_guard_status="PASS")
    return panel, frame.reset_index(drop=True)


def test_both_baskets_caps_and_published_order():
    panel, frame = _inputs()
    ctx = model.prepare(panel, frame, "2026-12-30", {})
    ctx["g"].iloc[-1] = 1.
    ranked = adm._rank_swing_predictions(frame)
    pair = model.baskets(ranked, ctx)
    assert frame.symbol.iloc[-1] in model.quote_pool(ranked, ctx)
    for key, weights in pair.items():
        assert len(weights) == 20
        assert ctx["sector"].loc[list(weights)].value_counts().max() <= 4
        if key == "H":
            assert max(weights.values()) <= 8.
            assert pd.Series(weights).groupby(ctx["sector"]).sum().max() <= 15.000001
        ctx["decision"]["component"] = key
        sent = model.publish_order(ranked, ctx, pair)
        restored = model.restore_order(adm._rank_swing_predictions(sent))
        assert restored.head(20).symbol.tolist() == list(weights)
    blocked = frame.assign(ca_review=True)
    assert model.baskets(adm._rank_swing_predictions(blocked), ctx) == {"G": {}, "H": {}}
    ctx["sector"][:] = "Unknown"
    limited = model.publish_order(ranked, ctx, model.baskets(ranked, ctx))
    assert limited.eligible_rank.le(20).sum() == 4


@pytest.mark.parametrize("preliminary", [True, False])
def test_publication_round_trip(monkeypatch, tmp_path, preliminary):
    panel, frame = _inputs()
    now = pd.Timestamp("2026-12-31 " + ("08:45" if preliminary else "09:17"), tz="Asia/Kolkata")

    class Clock:
        now = staticmethod(lambda *a, **kw: now)
        combine = staticmethod(pd.Timestamp.combine)

        def __new__(cls, *a, **kw):
            return pd.Timestamp(*a, **kw)

    class Pandas:
        Timestamp = Clock

        def __getattr__(self, name):
            return getattr(pd, name)

    def snapshot(expected, *, selection):
        selection["panel"] = panel
        return frame, expected.isoformat(), {}, {}

    def missing(*args):
        raise FileNotFoundError

    monkeypatch.setattr(adm, "pd", Pandas())
    monkeypatch.setattr(publisher, "datetime", Clock)
    monkeypatch.setattr(adm, "CACHE_ROOT", tmp_path)
    monkeypatch.setattr(adm, "score_swing_v3_snapshot", snapshot)
    monkeypatch.setattr(adm, "_drive_download", missing)
    monkeypatch.setattr(adm, "_morning_quotes", lambda t: {})
    monkeypatch.setattr(adm, "_yahoo_session_opens", lambda names, t: {
        n: {"open": 106 if n == frame.symbol.iloc[0] else 100} for n in names if n != frame.symbol.iloc[1]})
    news = pd.DataFrame({"symbol": ["OTHER"], "available_at_utc": [now.isoformat()]})
    monkeypatch.setattr(publisher, "load_verified_news", lambda *a, **kw: (news, now.isoformat()))
    monkeypatch.setattr(publisher, "load_outlook_history", lambda *a: pd.DataFrame())
    store = MagicMock()
    store.upload_or_update.return_value = {"status": "OK"}
    monkeypatch.setattr(publisher, "GoogleDriveStore", lambda: store)
    status = publisher.run_preopen_scoring(as_of_date=date(2026, 12, 31), output_dir=tmp_path,
                                           news_dir=tmp_path, preliminary=preliminary)
    assert status["selection_version"] == model.VERSION
    assert status["adaptive_decision"]["component"] == "G"
    picks = pd.read_csv(tmp_path / "LIVE_TOP20_SWING_PICKS_LATEST.csv")
    assert len(picks) == 20
    assert (tmp_path / model.STATE).exists() != preliminary
    if not preliminary:
        state = json.loads((tmp_path / model.STATE).read_text())
        assert len(state["2026-12-30"]["baskets"]["H"]) == 20
        assert not set(frame.symbol.iloc[:2]).intersection(picks.symbol)
        assert picks.gap_guard_status.eq("PASS").all()
    full = pd.read_parquet(tmp_path / "LIVE_SWING_V3_1_UNIVERSE_LATEST.parquet")
    monkeypatch.setattr(adm, "_load_precomputed_swing_v3_universe", lambda: (full, status))
    read = adm.predict_swing_v3_universe(as_of_date=now.date(), published_only=True)
    assert read["top_picks"].symbol.tolist() == picks.symbol.tolist()
