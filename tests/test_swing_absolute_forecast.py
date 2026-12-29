"""Point-in-time tests for the independent swing return and risk estimates."""
from datetime import date
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

import swing_absolute_forecast as outlook
import swing_v3_1_preopen_scoring as preopen


def test_entry_exit_gap_corporate_actions_and_missing_sessions(tmp_path):
    dates = pd.bdate_range("2026-01-01", periods=54)
    raw = pd.DataFrame({
        "date": dates, "symbol": "OK", "isin": "INE000A01011", "series": "EQ",
        "open": 100.0, "high": 130.0, "low": 90.0,
        "close": 100 + np.arange(len(dates)) % 4, "volume": 200_000,
    })
    raw.loc[[25, 30, 32, 35], "open"] = [110, 121, 115.5, 99]
    frames = [
        raw, raw.assign(symbol="GAP").drop(index=28), raw.assign(symbol="BONUS"),
        raw.assign(symbol="CHANGED", isin=np.where(raw.index > 27, "INE777A01011", "INE000A01011")),
        raw.assign(symbol="DUP"), raw.iloc[[28]].assign(symbol="DUP"),
    ]
    master = tmp_path / "cash.parquet"
    pd.concat(frames, ignore_index=True).to_parquet(master)
    actions = pd.DataFrame({"symbol": ["BONUS"], "subject": ["Bonus 2:1"], "ex_date": [dates[28]]})
    panel = outlook.historical_windows(master, actions, dates[-1].date())
    rows = panel.loc[panel.date == dates[24]].set_index("symbol")
    assert rows.at["OK", "ret_5"] == pytest.approx(10)
    assert rows.at["OK", "ret_7"] == pytest.approx(5)
    assert rows.at["OK", "end_7"] == dates[32]
    assert rows.at["OK", "price_factor_7"] == pytest.approx(1.155)
    assert rows.at["OK", "ret_10"] == pytest.approx(-10)
    assert rows.at["OK", "price_factor_5"] == pytest.approx(1.21)
    assert rows.drop(index="OK")[["ret_5", "ret_7", "ret_10"]].isna().all().all()
    truncated = outlook.historical_windows(master, actions, dates[29].date())
    assert truncated.date.max() == dates[29]
    assert truncated.loc[truncated.date == dates[24], ["ret_5", "ret_7", "ret_10"]].isna().all().all()
    observed = truncated[(truncated.symbol == "OK") & (truncated.date == dates[24])]
    np.testing.assert_allclose(observed[outlook.FEATURES], rows.loc[["OK"], outlook.FEATURES])


def _history():
    frame = pd.DataFrame({
        "symbol": "X", "close": 100., "date": pd.bdate_range(end="2026-12-24", periods=200),
        "log_vol": 1., "log_turnover": 1., "momentum_5": 1., "momentum_20": 1.,
    })
    for h in outlook.HORIZONS:
        frame[f"end_{h}"] = frame.date + pd.offsets.BDay(h + 1)
        frame[f"ret_{h}"] = 1.
        frame[f"price_factor_{h}"] = 1.02
        # Poison every outcome whose exit is still in the future.
        frame.loc[frame[f"end_{h}"] > frame.date.max(), [f"ret_{h}", f"price_factor_{h}"]] = 50
    return frame


def test_profit_threshold_staleness_and_insufficient_history(monkeypatch):
    monkeypatch.setattr(outlook, "NEIGHBORS", 150)
    panel = _history()
    day = date(2026, 12, 24)
    matched = outlook.matched_outlooks(panel, day, ["X"])
    assert matched.iloc[0].dates_5d == 150
    base = outlook.forecast_columns(matched, day.isoformat(), 10_000).iloc[0]
    assert base.net_return_5d_pct == pytest.approx(.62)
    assert base.price_p50_10d == pytest.approx(102)
    assert base.net_return_7d_pct == pytest.approx(.62)
    assert base.price_p50_7d == pytest.approx(102)
    assert base.prob_net_profit_7d_pct == 100
    assert base.prob_net_profit_5d_pct == 100
    assert base.net_p10_5d_pct == pytest.approx(.62)
    small_order = outlook.forecast_columns(matched, day.isoformat(), 1000).iloc[0]
    assert small_order.prob_net_profit_5d_pct == 0 and small_order.net_return_10d_pct == -.68
    assert small_order.price_p10_5d == base.price_p10_5d
    assert pd.isna(outlook.forecast_columns(matched, "2026-12-23", 10_000).iloc[0].prob_net_profit_5d_pct)
    short = outlook.matched_outlooks(panel.tail(35), day, ["X"])
    assert pd.isna(outlook.forecast_columns(short, day.isoformat(), 10_000).iloc[0].net_return_5d_pct)
    for invalid in [0, -.01, np.nan, np.inf]:
        with pytest.raises(ValueError):
            outlook.forecast_columns(matched, day.isoformat(), invalid)


def test_archived_ranking_still_available_with_no_scenarios():
    legacy = pd.DataFrame({"symbol": ["X"], "eligible_rank": [1], "close": [100.],
                           "prob_up_5d": [.56], "prob_up_10d": [.57], "pred_ret_5d_pct": [.7]})
    view = preopen.swing_prediction_table(legacy, "2026-12-24")
    assert view.iloc[0].prob_beat_median_5d_pct == 56
    assert np.isnan(view.iloc[0].prob_net_profit_5d_pct)
    assert np.isnan(view.iloc[0].price_p90_10d)
    assert np.isnan(view.iloc[0].price_p90_7d)


def test_both_filters_and_repricing_survive_preopen_roundtrip(monkeypatch, tmp_path):
    monkeypatch.setattr(outlook, "NEIGHBORS", 150)
    universe = pd.DataFrame({
        "symbol": ["Y", "X", "Z"], "close": [100., 100., 100.], "rank": [1, 2, 3],
        "eligible_rank": pd.array([None, 1, 2], dtype="Int64"), "blend_score": [.5, .4, .3],
        "prob_up_5d": [.56] * 3, "prob_up_10d": [.54] * 3, "sigma_daily_pct": [1.5] * 3,
        "delivery_pct": [None, 50., 40.], "is_tradable_swing": True, "ca_review": False,
    })
    monkeypatch.setattr(preopen, "predict_swing_v3_universe", lambda **kw: {
        "status": "READY", "universe": universe, "top_picks": universe.iloc[[1]],
        "selection_version": "v4-predictions-1", "eligible_count": 2, "session_date": "2026-12-24",
    })
    panel = _history()
    history = pd.concat([panel, panel.tail(1).assign(symbol="Y")], ignore_index=True)
    monkeypatch.setattr(preopen, "load_outlook_history", lambda *args: history)
    store = MagicMock()
    monkeypatch.setattr(preopen, "GoogleDriveStore", lambda: store)
    status = preopen.run_preopen_scoring(as_of_date=date(2026, 12, 28), top_n=1,
                                         output_dir=tmp_path, trade_inr=10_000, upload=False)
    assert status["outlook_status"] == "READY"
    assert status["outlook_7d_universe_count"] == 2
    assert 7 in status["outlook_horizons"]
    assert not store.upload_or_update.called
    published = pd.read_csv(tmp_path / "LIVE_TOP20_SWING_PICKS_LATEST.csv")
    assert published.symbol.tolist() == ["X"] and published.iloc[0].net_return_10d_pct == .62
    assert published.iloc[0].net_return_7d_pct == .62
    cached = pd.read_parquet(tmp_path / "LIVE_SWING_V3_1_UNIVERSE_LATEST.parquet")
    assert cached.symbol.tolist() == ["Y", "X", "Z"]
    repriced = preopen.swing_prediction_table(cached, status["session_date"], 1000)
    assert repriced.net_return_5d_pct.iloc[:2].tolist() == [-.68, -.68]
    assert pd.isna(repriced.net_return_5d_pct.iloc[2])
    assert not {"returns_5d", "returns_7d", "returns_10d", "v4_action"}.intersection(published)

    import all_nse_delivery_model as adm
    monkeypatch.setattr(adm, "_SWING_V3_UNIVERSE_CACHE", {})
    cached["pred_ret_5d_pct"] = cached["pred_ret_10d_pct"] = .1
    cached["rank"] = [1, 2, 3]
    status["selection_version"] = adm.SWING_SELECTION_VERSION
    snapshots = iter([(cached, dict(status, outlook_status="UNAVAILABLE")), (cached, status)])
    monkeypatch.setattr(adm, "_load_precomputed_swing_v3_universe", lambda: next(snapshots))
    day = date(2026, 12, 28)
    assert adm.predict_swing_v3_universe(day, top_n=1)["outlook_status"] == "UNAVAILABLE"
    assert adm.predict_swing_v3_universe(day, top_n=1)["outlook_status"] == "READY"


def test_bad_trade_value_stops_before_publishing(tmp_path):
    with pytest.raises(ValueError, match="Trade value"):
        preopen.run_preopen_scoring(output_dir=tmp_path, trade_inr=np.nan)
    assert not list(tmp_path.iterdir())


def test_dhan_charges_both_sides_include_single_dp_and_round_each_leg():
    # 10k buy = 10 STT + 2 stamp + .31 exchange + .01 SEBI + .06 GST.
    # Flat sale = 10 STT + .31 + .01 + .06 + (12.50 DP + 2.25 GST).
    pnl, fee = outlook.dhan_delivery_net([0., 10., -10., .3751, .3752], 10_000)
    np.testing.assert_allclose(fee, [37.51, 38.54, 36.47, 37.51, 37.51])
    np.testing.assert_allclose(pnl, [-37.51, 961.46, -1036.47, 0., .01])
    assert outlook.dhan_delivery_net(0, 1000)[1] == pytest.approx(16.83)
    assert outlook.dhan_delivery_net(0, 100_000)[1] == pytest.approx(237.23)



def test_seven_session_outlook_covers_non_top_stocks_without_changing_rank(monkeypatch):
    monkeypatch.setattr(outlook, "NEIGHBORS", 150)
    day = date(2026, 12, 24)
    universe = pd.DataFrame({
        "symbol": ["X", "OUTSIDE", "BLOCKED", "NOHISTORY"],
        "close": [100.] * 4, "blend_score": [.6, .5, .9, .1],
        "is_tradable_swing": [True] * 4, "ca_review": [False, False, True, False],
        "delivery_pct": [50.] * 4, "prob_up_5d": [.56] * 4,
        "prob_up_10d": [.55] * 4, "sigma_daily_pct": [1.5] * 4,
    })
    hist = _history()
    for sym in ("OUTSIDE", "BLOCKED"):
        hist = pd.concat([hist, _history().tail(1).assign(symbol=sym)], ignore_index=True)
    result = outlook.attach_outlooks(universe, universe.iloc[[0]], hist, day, 1)
    assert result.symbol.tolist() == universe.symbol.tolist()
    assert result.blend_score.tolist() == universe.blend_score.tolist()
    rows = outlook.forecast_columns(result, day.isoformat(), 10_000)
    assert rows.iloc[0].net_return_7d_pct == pytest.approx(.62)
    assert rows.iloc[1].net_return_7d_pct == pytest.approx(.62)
    assert pd.isna(rows.iloc[1].net_return_5d_pct)
    assert pd.isna(rows.iloc[1].net_return_10d_pct)
    assert rows.net_return_7d_pct.iloc[2:].isna().all()
    assert outlook.forecast_columns(result, "2026-12-23", 10_000).net_return_7d_pct.isna().all()
