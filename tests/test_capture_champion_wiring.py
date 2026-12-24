from __future__ import annotations

from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

import all_nse_minute_prediction_capture as cap

IST = ZoneInfo("Asia/Kolkata")


def test_edge_rule_holds_when_edge_below_cost():
    assert cap._apply_edge_rule("BUY", 0.0005, 0.0011) == "HOLD"
    assert cap._apply_edge_rule("SELL", -0.0005, 0.0011) == "HOLD"


def test_edge_rule_allows_clear_edge():
    assert cap._apply_edge_rule("BUY", 0.003, 0.0011) == "BUY"
    assert cap._apply_edge_rule("SELL", -0.003, 0.0011) == "SELL"


def test_edge_rule_identity_without_hurdle():
    assert cap._apply_edge_rule("BUY", None, None) == "BUY"
    assert cap._apply_edge_rule("SELL", -0.5, 0.0) == "SELL"
    assert cap._apply_edge_rule("HOLD", 0.01, 0.0011) == "HOLD"


def test_edge_rule_holds_on_missing_expected_return():
    assert cap._apply_edge_rule("BUY", float("nan"), 0.0011) == "HOLD"


def test_closed_bar_detection():
    assert cap._is_closed_5m_bar(pd.Timestamp("2026-11-20 10:35", tz=IST))
    assert not cap._is_closed_5m_bar(pd.Timestamp("2026-11-20 10:35:02", tz=IST))
    assert not cap._is_closed_5m_bar(pd.Timestamp("2026-11-20 10:36", tz=IST))


def test_model_api_helpers_read_and_fail_open():
    api = SimpleNamespace(signal_min_edge=lambda: 0.0011, serving_mode=lambda: "PAPER")
    assert cap._model_signal_min_edge(api) == 0.0011
    assert cap._model_serving_mode(api) == "PAPER"
    assert cap._model_signal_min_edge(SimpleNamespace()) is None
    assert cap._model_serving_mode(SimpleNamespace()) is None

    def boom():
        raise RuntimeError("unavailable")

    bad = SimpleNamespace(signal_min_edge=boom, serving_mode=boom)
    assert cap._model_signal_min_edge(bad) is None
    assert cap._model_serving_mode(bad) is None


def _predictor(tmp_path):
    return cap.AllNSEMinutePredictor(tmp_path)


def test_ensure_model_prefers_champion(tmp_path):
    predictor = _predictor(tmp_path)
    predictor._classifier = predictor._regressor = None
    champion = SimpleNamespace(
        __name__="champion_model_api",
        model_status=lambda: {"manifest_sha256_match": True, "training_symbols": ["aaa.ns"]},
        _models=lambda: ("champion-clf", "champion-reg"),
    )
    predictor._model_api_candidates = lambda: iter([champion])

    predictor._ensure_model()

    assert predictor._model_api is champion
    assert predictor._classifier == "champion-clf"
    assert predictor._regressor == "champion-reg"
    assert predictor._trained_symbols == {"AAA"}


def test_ensure_model_falls_back_to_legacy(tmp_path):
    predictor = _predictor(tmp_path)
    predictor._classifier = predictor._regressor = None
    champion = SimpleNamespace(
        __name__="champion_model_api",
        model_status=lambda: {"manifest_sha256_match": False, "error": "no champion"},
        _models=lambda: pytest.fail("a broken champion must not be loaded"),
    )
    legacy = SimpleNamespace(
        __name__="all_nse_intraday_model",
        model_status=lambda: {"manifest_sha256_match": True, "training_symbols": []},
        _models=lambda: ("legacy-clf", "legacy-reg"),
    )
    predictor._model_api_candidates = lambda: iter([champion, legacy])

    predictor._ensure_model()

    assert predictor._model_api is legacy
    assert predictor._classifier == "legacy-clf"


def test_ensure_model_raises_when_nothing_usable(tmp_path):
    predictor = _predictor(tmp_path)
    predictor._classifier = predictor._regressor = None
    broken = SimpleNamespace(
        __name__="broken",
        model_status=lambda: {"manifest_sha256_match": False, "error": "nope"},
        _models=lambda: None,
    )
    predictor._model_api_candidates = lambda: iter([broken])

    with pytest.raises(RuntimeError, match="No usable ALL-NSE model API"):
        predictor._ensure_model()


def test_champion_api_is_none_without_drive(tmp_path, monkeypatch):
    predictor = _predictor(tmp_path)
    monkeypatch.delenv("ALL_NSE_MODEL_API", raising=False)
    monkeypatch.setattr("persistent_store.gdrive_config", lambda: {"configured": False})
    assert predictor._champion_api() is None


def test_champion_api_respects_legacy_switch(tmp_path, monkeypatch):
    predictor = _predictor(tmp_path)
    monkeypatch.setenv("ALL_NSE_MODEL_API", "legacy")
    assert predictor._champion_api() is None


def test_champion_api_caches_serving_policy_and_matches_batch_and_prepared_market(tmp_path):
    import numpy as np
    import champion_model_api as api
    import daily_cycle as D
    import features_5m_v2 as F2
    import pretrain_pipeline as P

    idx = pd.date_range("2026-12-03 09:20", periods=75, freq="5min", tz=IST)
    for day in ("2026-12-04", "2026-12-05", "2026-12-07"):
        idx = idx.append(pd.date_range(f"{day} 09:20", periods=75, freq="5min", tz=IST))
    rng = np.random.default_rng(7)
    close = 100.0 + rng.normal(0.0, 0.2, size=len(idx)).cumsum()
    sym_df = pd.DataFrame({
        "Open": close - 0.1,
        "High": close + 0.3,
        "Low": close - 0.3,
        "Close": close,
        "Volume": rng.integers(1000, 10000, size=len(idx)).astype(float),
    }, index=idx)
    mkt_df = pd.DataFrame({
        "Open": 24000.0 + rng.normal(0.0, 1.0, size=len(idx)).cumsum(),
        "High": 24010.0 + rng.normal(0.0, 1.0, size=len(idx)).cumsum(),
        "Low": 23990.0 + rng.normal(0.0, 1.0, size=len(idx)).cumsum(),
        "Close": 24000.0 + rng.normal(0.0, 1.0, size=len(idx)).cumsum(),
        "Volume": np.zeros(len(idx)),
    }, index=idx)

    X_train = pd.DataFrame(rng.normal(size=(400, len(F2.FEATURES_5M_V2))), columns=F2.FEATURES_5M_V2).astype("float32")
    y_train = (rng.normal(size=400) > 0).astype(int)
    fr_train = rng.normal(size=400) * 0.01
    models = P.fit_models(X_train, y_train, fr_train, np.ones(len(X_train)), seed=11)
    bundle = {
        "close": {
            **models,
            "features": list(F2.FEATURES_5M_V2),
            "feature_set": "v2",
            "feature_warmup": 12,
            "ctx_columns": [],
            "calibration": {"method": "isotonic", "x": [0.1, 0.5, 0.9], "y": [0.2, 0.5, 0.8]},
        }
    }
    champ = {
        "version": "v-test",
        "trained_through": "2026-12-06",
        "bundle_path": "bundle.joblib",
        "bundle_sha256": "abc",
        "horizons": {
            "close": {
                "active": True,
                "pass_streak": 3,
                "verdict": "PASS",
                "thresholds": {"buy_p": 0.62, "sell_p": 0.38, "min_edge": 0.001},
            }
        },
    }

    class _FakeStore:
        def stamp(self, rel):
            return "stamp-1"

    store = _FakeStore()
    ledger_calls = {"count": 0}

    def fake_ledger():
        ledger_calls["count"] += 1
        return pd.DataFrame(columns=D.LEDGER_COLS)

    api.configure(
        store,
        session_dates=lambda: ["2026-12-06"],
        ledger=fake_ledger,
        max_lag_sessions=2,
        recheck_seconds=120.0,
        now=lambda: pd.Timestamp("2026-12-07 11:00", tz=IST),
    )
    api._STATE.update(stamp="stamp-1", champion=champ, bundle=bundle, error=None, checked=1e18)

    try:
        # Calling signal_thresholds 50 times must only query the ledger once.
        for _ in range(50):
            assert api.signal_thresholds() == (0.62, 0.38)
        assert ledger_calls["count"] == 1

        ts = idx[-2]
        prepared = api.prepare_market_features(mkt_df)
        f_direct = api._latest_features(sym_df, market_df=mkt_df, decision_timestamp=ts)
        f_cached = api._latest_features(sym_df, market_df=mkt_df, decision_timestamp=ts, prepared_market_features=prepared)
        assert set(f_direct) == set(f_cached)
        for key in f_direct:
            if pd.isna(f_direct[key]):
                assert pd.isna(f_cached[key])
            else:
                assert f_direct[key] == pytest.approx(f_cached[key], rel=1e-12, abs=1e-12)

        clf, reg = api._models()
        batch_df = pd.DataFrame([f_direct, f_cached], columns=F2.FEATURES_5M_V2)
        p_raw_batch, er_batch = api.predict_raw_batch(batch_df)
        p_cal_batch = api.calibrate_probabilities(p_raw_batch)
        assert p_raw_batch[0] == pytest.approx(float(clf.predict_proba(batch_df.iloc[[0]])[0, 1]), rel=1e-6)
        assert er_batch[0] == pytest.approx(float(reg.predict(batch_df.iloc[[0]])[0]), rel=1e-6)
        assert p_cal_batch[0] == pytest.approx(api.calibrate_probability(float(p_raw_batch[0])), rel=1e-12)
    finally:
        api.configure(None)


def test_execution_filters_paper_friction_and_tradability_hold_policy(monkeypatch):
    import sys
    import champion_model_api as api
    import daily_cycle as D

    class _FakeStore:
        def stamp(self, rel):
            return "stamp-exec"

    champ = {
        "version": "v-exec",
        "trained_through": "2026-12-06",
        "bundle_path": "bundle.joblib",
        "bundle_sha256": "abc",
        "execution": {
            "cost_bps": 35.0,
            "entry_lag_bars": 1,
            "min_price": 100.0,
            "min_liquidity_quantile": 0.5,
            "long_only": True,
        },
        "horizons": {
            "close": {
                "active": True,
                "pass_streak": 3,
                "verdict": "PASS",
                "tradability_passed": True,
                "thresholds": {"buy_p": 0.62, "sell_p": -0.01, "min_edge": 0.0020},
            }
        },
    }
    api.configure(
        _FakeStore(),
        session_dates=lambda: ["2026-12-06"],
        ledger=lambda: pd.DataFrame(columns=D.LEDGER_COLS),
        max_lag_sessions=1,
        recheck_seconds=120.0,
        now=lambda: pd.Timestamp("2026-12-07 11:00", tz=IST),
    )
    api._STATE.update(stamp="stamp-exec", champion=champ, bundle={"close": {"features": []}}, error=None, checked=1e18)
    fake_pt = SimpleNamespace(
        estimate_round_trip_friction_bps=lambda seg, amt: {"break_even_return": 0.0034}
    )
    monkeypatch.setitem(sys.modules, "paper_trading", fake_pt)
    try:
        assert api.serving_mode() == "PAPER"
        assert api.signal_min_edge() == pytest.approx(0.0034)
        assert api.evaluate_execution_filters(250.0, signal="SELL", bar_volume=100, bar_high=252, bar_low=248) == (False, "LONG_ONLY")
        assert api.evaluate_execution_filters(80.0, signal="BUY", bar_volume=100, bar_high=81, bar_low=79) == (False, "PRICE_BELOW_MIN")
        assert api.evaluate_execution_filters(250.0, signal="BUY", bar_volume=0, bar_high=252, bar_low=248) == (False, "ZERO_VOLUME_BAR")
        assert api.evaluate_execution_filters(250.0, signal="BUY", bar_volume=100, bar_high=250, bar_low=250) == (False, "FLAT_BAR")
        assert api.evaluate_execution_filters(250.0, signal="BUY", bar_volume=100, bar_high=252, bar_low=248) == (True, None)

        bad_champ = {
            **champ,
            "horizons": {"close": {**champ["horizons"]["close"], "tradability_passed": False, "tradability_reason": "tradability_check=FAIL"}},
        }
        pol = D.serving_policy(bad_champ, ["2026-12-06"], pd.DataFrame(columns=D.LEDGER_COLS))
        assert pol["horizons"]["close"]["mode"] == "HOLD"
        assert "tradability check failed" in pol["horizons"]["close"]["reason"]
    finally:
        api.configure(None)
