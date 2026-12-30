"""Swing portfolio and corporate action regressions. No Drive or network required."""
from datetime import date

import numpy as np
import pandas as pd
import pytest

import all_nse_delivery_model as adm
import nse_corporate_actions_layer as ca
from delivery_swing_engine import augment_swing_features, build_swing_targets
from multifactor_data_layer_v2 import FEATURES_SWING_EXTENDED


def _quotes():
    return pd.DataFrame({
        "symbol": ["LOCKED", "NO_DATA", "WEAK", "KEEP", "ENTRY", "TIE"],
        "blend_score": [0.8, 0.7, 0.6, 0.5, 0.4, 0.4],
        "prob_up_5d": [0.6, 0.6, 0.47, 0.48, 0.51, 0.52],
        "is_tradable_swing": [False, True, True, True, True, True],
        "delivery_pct": [30.0, np.nan, 20.0, 15.0, 10.0, 10.0],
        "sigma_daily_pct": [1.0, 1.0, 1.0, 2.0, 4.0, 3.0],
    })


@pytest.mark.parametrize("cap", [2, 3])
def test_retain_by_eligible_rank_and_never_rebuy_a_dropped_holding(cap):
    rows, book, exits = adm.apply_v4_stateful_hysteresis(
        _quotes().iloc[::-1], current_holdings=["WEAK", "KEEP", "NO_DATA", "LOCKED", "MISSING"],
        top_n=2, exit_rank_cap=cap,
    )
    assert book == (["KEEP", "ENTRY"] if cap == 3 else ["KEEP"])
    assert set(exits) == {"LOCKED", "NO_DATA", "WEAK", "MISSING"}
    assert not set(book).intersection(exits)
    g = rows.set_index("symbol")
    assert g.at["KEEP", "rank"] == 4 and g.at["KEEP", "eligible_rank"] == 2
    assert g.at["KEEP", "v4_action"] == "HOLD (KEEP)"
    assert g.at["ENTRY", "eligible_rank"] == 3
    assert g.at["ENTRY", "v4_action"] == ("NEW BUY" if cap == 3 else "AVOID")
    assert g.loc[["LOCKED", "NO_DATA", "WEAK"], "inv_vol_weight_pct"].isna().all()
    assert g.inv_vol_weight_pct.sum() == pytest.approx(100)
    assert g.at["KEEP", "inv_vol_weight_pct"] == (66.67 if cap == 3 else 100)


def test_same_scores_keep_twenty_even_with_many_untradeable_higher_scores():
    q = pd.DataFrame({
        "symbol": [f"S{i}" for i in range(110)], "blend_score": np.arange(110, 0, -1),
        "prob_up_5d": 0.55, "sigma_daily_pct": np.arange(1, 111) / 10,
        "is_tradable_swing": [False] * 80 + [True] * 30, "delivery_pct": 35,
    })
    _, initial, _ = adm.apply_v4_stateful_hysteresis(q)
    result, second, exits = adm.apply_v4_stateful_hysteresis(q, current_holdings=initial)
    assert len(initial) == 20 and initial == second and not exits
    assert (result.v4_action == "HOLD (KEEP)").sum() == 20
    assert result.inv_vol_weight_pct.sum() == pytest.approx(100)


def test_empty_filtered_missing_liquidity_and_duplicate_symbols():
    q = _quotes().assign(adv20_inr=np.nan)
    rows, book, exits = adm.apply_v4_stateful_hysteresis(q, current_holdings=["KEEP"])
    assert not book and exits == ["KEEP"] and rows.inv_vol_weight_pct.isna().all()
    assert adm.apply_v4_stateful_hysteresis(q.iloc[:0], current_holdings=["KEEP"])[1:] == ([], ["KEEP"])
    with pytest.raises(ValueError, match="unique"):
        adm.apply_v4_stateful_hysteresis(pd.concat([q, q.iloc[:1]]))


def _bars(n=60):
    return pd.DataFrame({
        "date": pd.bdate_range(end="2026-12-24", periods=n), "symbol": "DEMO",
        "open": 300.0, "high": 306.0, "low": 294.0, "close": 300.0,
        "volume": 500_000, "delivery_qty": 250_000.0, "delivery_pct": 50.0,
        "market_ret_1": 0.002, "atr14": 12.0, "ret_1": 0.0,
    })


def _actions(*events):
    return pd.DataFrame([("DEMO", day, subject) for day, subject in events],
                        columns=["symbol", "ex_date", "subject"])


def test_bonus_adjusts_features_and_forward_target_without_touching_raw_quotes():
    x = _bars()
    x.loc[59, ["open", "high", "low", "close"]] = [100, 102, 98, 100]
    x.loc[59, ["volume", "delivery_qty", "ret_1", "atr14"]] = [1500000, 750000, -2/3, 25]
    x0 = x.copy()
    act = _actions(("2026-12-24", "Bonus 2:1"), ("2026-12-24", "Bonus 2:1"),
                   ("2026-12-28", "Bonus 1:1"))
    y = augment_swing_features(x, corporate_actions=act)
    pd.testing.assert_frame_equal(x, x0)
    assert y.at[58, "close"] == 300 and y.at[58, "adj_close"] == 100
    assert y.at[58, "adj_volume"] == 1500000 and y.at[58, "adj_delivery_qty"] == 750000
    assert y.at[59, "ca_split_bonus_factor"] == 3
    assert y.at[59, "adj_open"] == y.at[59, "open"] == 100
    assert y.at[59, "atr14"] == pytest.approx(4)
    assert y.at[59, "relative_ret_1"] == pytest.approx(-0.002)
    assert y.at[59, "volume_ratio"] == y.at[59, "delivery_qty_ratio20"] == 1
    for feature in ("ret_1", "ret_48", "ma50_ratio"):
        assert y.at[59, feature] == pytest.approx(0)
    assert y.at[58, "atr14"] == 12
    assert build_swing_targets(y, horizon=5).iloc[-1].target_return_swing_5d == pytest.approx(0)
    before = ca.adjust_swing_history(x.iloc[:-1], act)
    pd.testing.assert_frame_equal(before, x.iloc[:-1])


def test_simultaneous_split_bonus_and_suspension_use_first_traded_ex_bar():
    x = _bars()
    x["ISIN"] = "INE323A01026"
    x.loc[59, "ISIN"] = "INE323A01034"
    x = x.drop(index=58).iloc[::-1]
    a = _actions(("2026-12-23", "Bonus 3:1"), ("2026-12-23", "Face Value Split From Rs 10 To Rs 2"),
                 ("2026-12-23", "Bonus 3:1 / Face Value Split From Rs 10 To Rs 2"))
    y = ca.adjust_swing_history(x, a.assign(isin="INE323A01026"))
    assert y.at[59, "ca_split_bonus_factor"] == 20
    assert y.at[57, "adj_open"] == 15
    assert y.at[59, "adj_open"] == 300
    assert not y.ca_review.any()


def test_ambiguous_ratios_block_selection_and_dividend_is_not_a_split():
    x = _bars()
    a = _actions(("2026-12-24", "Bonus 1:1"), ("2026-12-24", "Bonus 3:1"))
    y = augment_swing_features(x, corporate_actions=a)
    assert y.at[59, "ca_review"] and not y.at[59, "is_tradable_swing"]
    assert not y.at[58, "ca_review"] and y.at[58, "is_tradable_swing"]
    assert y.at[58, "adj_close"] == 300
    pd.testing.assert_frame_equal(ca.adjust_swing_history(x, _actions(
        ("2026-12-24", "Dividend Rs 10 Per Share"))), x)


@pytest.mark.parametrize("blocked", [False, True])
def test_preopen_dry_run_preserves_ranked_predictions(monkeypatch, tmp_path, blocked):
    from unittest.mock import MagicMock
    import swing_v3_1_preopen_scoring as preopen

    raw = _quotes().assign(ca_review=blocked, prob_up_10d=0.57, pred_ret_5d_pct=1.25,
                           pred_ret_10d_pct=2.0, close=120.0)
    monkeypatch.setattr(adm, "_load_swing_v3_models", lambda: (
        {"features": FEATURES_SWING_EXTENDED}, {"features": FEATURES_SWING_EXTENDED}, {}))
    monkeypatch.setattr(adm, "_recent_drive_pit_snapshots", lambda *a, **k: (_bars(), "2026-12-24"))
    monkeypatch.setattr(ca, "fetch_all_nse_corporate_actions", lambda **kw: _actions(("2026-12-24", "Bonus 1:1")))
    monkeypatch.setattr(adm, "_score_swing_v3_frame", lambda *a, **k: (raw.iloc[::-1], "2026-12-24"))
    monkeypatch.setattr(adm, "_drive_download", lambda *a: pytest.fail("Unexpected holdings read"))
    store = MagicMock()
    monkeypatch.setattr(preopen, "GoogleDriveStore", lambda: store)
    monkeypatch.setattr(preopen, "load_outlook_history", lambda *args: pd.DataFrame())
    status = preopen.run_preopen_scoring(as_of_date=date(2026, 12, 28), output_dir=tmp_path, upload=False)
    assert status["selection_version"] == adm.SWING_SELECTION_VERSION
    assert status["outlook_status"] == "UNAVAILABLE"
    assert "exits" not in status
    assert status["top_5_symbols"] == ([] if blocked else ["WEAK", "KEEP", "ENTRY", "TIE"])
    assert not store.upload_or_update.called
    assert status["publication_status"] == "DRY_RUN"
    picks = pd.read_csv(tmp_path / "LIVE_TOP20_SWING_PICKS_LATEST.csv")
    universe = pd.read_parquet(tmp_path / "LIVE_SWING_V3_1_UNIVERSE_LATEST.parquet")
    assert not {"v4_action", "swing_signal", "inv_vol_weight_pct"}.intersection(picks.columns.union(universe.columns))
    assert picks.symbol.tolist() == status["top_5_symbols"]
    if not blocked:
        assert picks.eligible_rank.tolist() == [1, 2, 3, 4]
        assert picks.iloc[0].prob_beat_median_5d_pct == 47
        assert picks.iloc[0].pred_excess_5d_pp == 1.25
        assert picks.iloc[0].session_date == "2026-12-24"


def test_legacy_cache_and_missing_action_feed_cannot_publish_rankings(monkeypatch):
    adm._SWING_V3_UNIVERSE_CACHE.clear()
    monkeypatch.setattr(adm, "_load_precomputed_swing_v3_universe", lambda: (
        _quotes(), {"status": "READY", "session_date": "2026-12-24", "top_n": 20}))
    monkeypatch.setattr(adm, "_load_swing_v3_models", lambda: (
        {"features": FEATURES_SWING_EXTENDED}, {"features": FEATURES_SWING_EXTENDED}, {}))
    monkeypatch.setattr(adm, "_recent_drive_pit_snapshots", lambda *a, **k: (_bars(), "2026-12-24"))
    monkeypatch.setattr(ca, "fetch_all_nse_corporate_actions", lambda **kw: pd.DataFrame())
    res = adm.predict_swing_v3_universe(as_of_date=date(2026, 12, 28))
    assert res["status"] == "UNAVAILABLE" and "corporate actions" in res["reason"]


def test_missing_quote_and_unresolved_event_do_not_create_shifted_labels():
    x = _bars(12)
    other = x.assign(symbol="SECOND")
    missing = pd.concat([x.drop(index=4), other], ignore_index=True)
    lab = build_swing_targets(missing, horizon=5)
    assert lab.loc[lab.symbol == "DEMO", "date"].tolist() == [x.date.iloc[5]]
    a = _actions((x.date.iloc[8], "Demerger"))
    lab = build_swing_targets(augment_swing_features(x, corporate_actions=a), horizon=5)
    assert lab.date.tolist() == x.date.iloc[:2].tolist()


def test_buy_must_be_inside_retention_band_and_delivery_data_is_required():
    q = _quotes().assign(is_tradable_swing=True, delivery_pct=50)
    q.loc[:3, "prob_up_5d"] = 0.49
    _, book, _ = adm.apply_v4_stateful_hysteresis(q, top_n=2, exit_rank_cap=4)
    assert not book
    _, book, _ = adm.apply_v4_stateful_hysteresis(q.drop(columns="delivery_pct"))
    assert not book


def test_drive_pit_counts_sessions_and_refreshes_revisions(monkeypatch, tmp_path):
    from unittest.mock import MagicMock

    store = MagicMock()
    store._find_child.return_value = {"id": "daily"}
    monkeypatch.setattr("persistent_store.GoogleDriveStore", lambda: store)
    monkeypatch.setattr(adm, "CACHE_ROOT", tmp_path)
    store.service.files.return_value.get_media.side_effect = lambda fileId: fileId

    def download(fh, request):
        fh.write(pd.DataFrame({"source": [request]}).to_parquet(index=False))
        downloader = MagicMock()
        downloader.next_chunk.return_value = (None, True)
        return downloader

    monkeypatch.setattr("googleapiclient.http.MediaIoBaseDownload", download)

    def snapshot(day, key, modified):
        return {"name": f"DELIVERY_PIT_FEATURES_2026-10-{day}.parquet",
                "id": key, "modifiedTime": f"2026-10-{modified}T00:00:00.000Z"}

    recent = snapshot("05", "new", "07")
    items = [snapshot("01", "previous", "01"), recent, snapshot("05", "old", "05"),
             snapshot("06", "future", "06"), dict(snapshot("05", "empty", "08"), size="0")]
    for listing in (items, items[::-1]):
        store.list_folder.return_value = listing
        frame, latest = adm._recent_drive_pit_snapshots(date(2026, 10, 5), 2)
        assert latest == "2026-10-05"
        assert frame.source.tolist() == ["previous", "new"]

    assert store.service.files.return_value.get_media.call_count == 2
    recent["modifiedTime"] = "2026-10-09T00:00:00.000Z"
    adm._recent_drive_pit_snapshots(date(2026, 10, 5), 2)
    assert store.service.files.return_value.get_media.call_count == 3
    empty, latest = adm._recent_drive_pit_snapshots(date(2026, 9, 30), 2)
    assert empty.empty and latest is None
