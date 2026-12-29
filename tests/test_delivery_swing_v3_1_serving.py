"""Tests for v3.1 Swing Ensemble live serving & Streamlit UI integration."""
from __future__ import annotations

import py_compile
import json
from types import SimpleNamespace

import joblib
import pytest
from pathlib import Path

import numpy as np
import pandas as pd

import all_nse_delivery_model as adm
from delivery_swing_engine import CalibratedStackedSwingEnsemble, augment_swing_features, build_swing_targets
from multifactor_data_layer_v2 import FEATURES_SWING_EXTENDED


def _synthetic_pit_panel(n_symbols: int = 8, n_days: int = 55, seed: int = 12) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2026-10-01", periods=n_days)
    rows = []
    for s_idx in range(n_symbols):
        sym = f"SYM{s_idx}"
        px = 100.0 + s_idx * 20.0
        for d_idx, dt in enumerate(dates):
            r = rng.normal(0.001, 0.018)
            o = px
            c = px * (1.0 + r)
            h = max(o, c) * 1.01
            l = min(o, c) * 0.99
            px = c
            rows.append({
                "symbol": sym,
                "date": dt,
                "open": o,
                "high": h,
                "low": l,
                "close": c,
                "volume": 200_000.0,
                "delivery_pct": np.nan if s_idx == 0 else float(rng.uniform(40.0, 75.0)),
                "fno_available": 1.0 if s_idx % 2 == 0 else 0.0,
                "ret_1": r,
                "ret_6": rng.normal(0.0, 0.03),
                "ma20_ratio": rng.normal(0.0, 0.02),
                "ma50_ratio": rng.normal(0.0, 0.03),
                "market_ret_6": rng.normal(0.0, 0.015),
                "market_stress_proxy": 0.5,
                "atr14": c * 0.02,
            })
    return pd.DataFrame(rows)


def test_v3_1_rank_forecasts_excludes_nan_delivery():
    panel = _synthetic_pit_panel(n_symbols=8, n_days=55, seed=12)
    aug = augment_swing_features(panel)
    lab5 = build_swing_targets(aug, horizon=5, name="swing_5d")
    feats = [c for c in FEATURES_SWING_EXTENDED if c in lab5.columns]

    m5 = CalibratedStackedSwingEnsemble(horizon=5, oof_folds=2, random_state=42, tree_backend="hgb")
    m5.fit(lab5[feats], lab5["target_up_swing_5d"].to_numpy(dtype=int), lab5["target_z_return_swing_5d"].to_numpy(dtype=float), dates=lab5["date"])

    b5 = {"model": m5, "features": feats, "horizon": 5}
    raw, dt_str = adm._score_swing_v3_frame(panel, b5, b5)
    scored = adm._rank_swing_predictions(raw)

    assert dt_str == str(panel["date"].max().date())
    assert "raw_blend_score" not in raw.columns  # v3.1 retains unsmoothed V4 ranking
    assert len(scored) == 8
    assert pd.isna(scored.loc[scored.symbol == "SYM0", "eligible_rank"].iloc[0])
    assert scored.blend_score.is_monotonic_decreasing
    assert not {"swing_signal", "inv_vol_weight_pct", "v4_action"}.intersection(scored)


def test_app_and_delivery_model_compile_cleanly():
    root = Path(__file__).resolve().parent.parent
    py_compile.compile(str(root / "all_nse_delivery_model.py"), doraise=True)
    py_compile.compile(str(root / "app.py"), doraise=True)


def test_precomputed_selection_toggle_and_workflow_syntax():
    root = Path(__file__).resolve().parent.parent
    py_compile.compile(str(root / "swing_v3_1_preopen_scoring.py"), doraise=True)
    wf_text = (root / ".github/workflows/nse_delivery_swing_v3_1_preopen.yml").read_text(encoding="utf-8")
    assert 'cron: "0 2 * * 1-5"' in wf_text
    assert "swing_v3_1_preopen_scoring.py" in wf_text

    sample = pd.DataFrame({
        "symbol": ["AAA", "BBB", "CCC", "DDD"],
        "close": [100.0, 200.0, 300.0, 400.0],
        "blend_score": [0.30, 0.25, 0.20, 0.05],
        "prob_up_5d": [0.56, 0.55, 0.54, 0.45],
        "pred_ret_5d_pct": [1.5, 1.2, 1.0, -0.5],
        "prob_up_10d": [0.55, 0.54, 0.53, 0.44],
        "pred_ret_10d_pct": [2.2, 1.9, 1.5, -0.8],
        "sigma_daily_pct": [2.0, 1.5, 3.0, 2.5],
        "delivery_pct": [np.nan, 60.0, 55.0, 50.0],
    })
    s_excl = adm._rank_swing_predictions(sample, require_delivery_pct=True)
    assert s_excl.loc[s_excl.eligible_rank.notna(), "symbol"].tolist() == ["BBB", "CCC", "DDD"]
    s_incl = adm._rank_swing_predictions(sample, require_delivery_pct=False)
    assert s_incl.eligible_rank.tolist() == [1, 2, 3, 4]


def test_v4_stateful_hysteresis_keeps_in_band_and_exits_below_cap():
    sample = pd.DataFrame({
        "symbol": ["S1", "S2", "S3", "S4", "S5"],
        "close": [100.0, 200.0, 300.0, 400.0, 500.0],
        "blend_score": [0.40, 0.30, 0.20, 0.10, 0.01],
        "prob_up_5d": [0.56, 0.54, 0.51, 0.50, 0.44],
        "pred_ret_5d_pct": [1.5, 1.2, 0.8, 0.4, -0.5],
        "prob_up_10d": [0.55, 0.53, 0.52, 0.49, 0.43],
        "pred_ret_10d_pct": [2.0, 1.6, 1.1, 0.5, -0.8],
        "sigma_daily_pct": [2.0, 1.5, 2.5, 2.0, 3.0],
        "delivery_pct": [np.nan, 60.0, 55.0, 50.0, 45.0],
    })
    # S3 is held and inside exit_rank_cap=3 -> stays HOLD (KEEP)
    # S5 is held and outside exit_rank_cap=3 -> EXIT
    # S1 has delivery_pct=NaN -> skipped; S2 fills open slot as NEW BUY
    out, next_h, exits = adm.apply_v4_stateful_hysteresis(
        sample, current_holdings=["S3", "S5"], top_n=2, exit_rank_cap=3, require_delivery_pct=True
    )
    act = dict(zip(out["symbol"], out["v4_action"]))
    assert act["S3"] == "HOLD (KEEP)"
    assert act["S5"] == "EXIT"
    assert act["S2"] == "NEW BUY"
    assert act["S1"] != "NEW BUY"
    assert set(next_h) == {"S2", "S3"}
    assert exits == ["S5"]
    assert abs(out["inv_vol_weight_pct"].dropna().sum() - 100.0) < 0.1


def test_precomputed_v4_reranks_without_legacy_actions_or_weights(monkeypatch):
    from datetime import date

    pre_df = pd.DataFrame({
        "rank": [1, 2, 3, 4],
        "eligible_rank": [1, 2, 3, 4],
        "symbol": ["S1", "S2", "S3", "S4"],
        "close": [100.0, 200.0, 300.0, 400.0],
        "v4_action": ["NEW BUY", "HOLD (KEEP)", "WATCH", "EXIT"],
        "swing_signal": ["BUY", "HOLD", "HOLD", "EXIT_OR_AVOID"],
        "inv_vol_weight_pct": [55.0, 45.0, np.nan, np.nan],
        # Previously unheld S3 leads even below the old 51% entry threshold.
        # S4 outranks it on score but is blocked for corporate action review.
        "blend_score": [0.40, 0.30, 0.50, 0.60],
        "is_tradable_swing": [True] * 4,
        "ca_review": [False, False, False, True],
        "prob_up_5d": [0.56, 0.54, 0.50, 0.44],
        "pred_ret_5d_pct": [1.5, 1.2, 0.4, -0.5],
        "prob_up_10d": [0.55, 0.53, 0.49, 0.43],
        "pred_ret_10d_pct": [2.0, 1.6, 0.5, -0.8],
        "sigma_daily_pct": [2.0, 2.5, 2.0, 3.0],
        "delivery_pct": [60.0, np.nan, 52.0, 45.0],
    })
    status_meta = {
        "status": "READY",
        "version": "v3.1_xgb_gpu",
        "session_date": "2026-12-24",
        "selection_version": "v4-eligible-actions-1",
        "top_n": 2,
        "exits": ["S4", "OLD1"],
    }

    monkeypatch.setattr(adm, "_SWING_V3_UNIVERSE_CACHE", {})
    monkeypatch.setattr(adm, "_load_precomputed_swing_v3_universe", lambda: (pre_df, status_meta))

    def forbidden(*args, **kwargs):
        raise AssertionError("Rankings must be independent of holdings")

    monkeypatch.setattr(adm, "_drive_download", forbidden)
    monkeypatch.setattr(adm, "apply_v4_stateful_hysteresis", forbidden)
    day = date(2026, 12, 28)
    res = adm.predict_swing_v3_universe(day, top_n=2)
    assert res["status"] == "READY"
    assert res["top_picks"].symbol.tolist() == ["S3", "S1"]
    assert res["top_picks"].eligible_rank.tolist() == [1, 2]
    assert res["by_symbol"]["S4"]["eligible_rank"] is None
    assert not {"prior_holdings", "next_holdings", "exits"}.intersection(res)
    for data in (res["universe"], res["top_picks"], res["by_symbol"]["S1"]):
        assert not {"v4_action", "inv_vol_weight_pct", "swing_signal"}.intersection(data)
    assert adm.predict_swing_v3_universe(day, top_n=1)["top_picks"].symbol.tolist() == ["S3"]
    relaxed = adm.predict_swing_v3_universe(day, top_n=20, require_delivery_pct=False)
    assert relaxed["top_picks"].symbol.tolist() == ["S3", "S1", "S2"]


def test_all_nse_symbols_scored_while_non_tradable_gated_from_top_buy():
    sample = pd.DataFrame({
        "symbol": ["ILLIQ", "LIQ1", "LIQ2"],
        "close": [12.0, 250.0, 350.0],
        "blend_score": [0.50, 0.30, 0.20],
        "prob_up_5d": [0.58, 0.55, 0.54],
        "pred_ret_5d_pct": [2.0, 1.2, 1.0],
        "prob_up_10d": [0.57, 0.54, 0.53],
        "pred_ret_10d_pct": [3.0, 1.8, 1.4],
        "sigma_daily_pct": [4.0, 1.5, 2.0],
        "delivery_pct": [65.0, 60.0, 55.0],
        "is_tradable_swing": [False, True, True],
    })
    out, next_h, exits = adm.apply_v4_stateful_hysteresis(
        sample, current_holdings=[], top_n=2, exit_rank_cap=6, require_delivery_pct=True
    )
    assert len(out) == 3  # Non-tradable symbol is still scored & visible
    act = dict(zip(out["symbol"], out["v4_action"]))
    assert act["ILLIQ"] == "FILTERED"
    assert act["LIQ1"] == "NEW BUY"
    assert act["LIQ2"] == "NEW BUY"
    assert set(next_h) == {"LIQ1", "LIQ2"}
    assert pd.isna(out.loc[out["symbol"] == "ILLIQ", "inv_vol_weight_pct"].iloc[0])


def test_v5_ranker_cpu_patch_blend_ema_and_breadth_metadata(monkeypatch):
    from datetime import date

    class _FakeXGBRanker:
        def __init__(self):
            self.device = "cuda"

        def set_params(self, **kwargs):
            if "device" in kwargs:
                self.device = kwargs["device"]

    _FakeXGBRanker.__name__ = "XGBRanker"

    class _FakeV5Model:
        def __init__(self, ranker_val: float, p_today: float, p_prev: float):
            self.ranker_ = _FakeXGBRanker()
            self.ranker_weight = 0.35
            self._ranker_val = ranker_val
            self._p_today = p_today
            self._p_prev = p_prev
            self._calls = 0

        def predict_proba(self, X):
            p = self._p_today if self._calls == 0 else self._p_prev
            self._calls += 1
            return np.column_stack([np.full(len(X), 1.0 - p), np.full(len(X), p)])

        def predict_z(self, X):
            return np.zeros(len(X))

        def predict_return(self, X, sigma_daily=0.02):
            return np.zeros(len(X))

        def predict_rank_score(self, X):
            return np.full(len(X), self._ranker_val)

    m5 = _FakeV5Model(ranker_val=2.0, p_today=0.60, p_prev=0.50)
    adm._patch_xgb_cpu_inference(m5)
    assert m5.ranker_.device == "cpu"

    # Two sessions to verify 2-day EMA smoothing (2/3 raw + 1/3 prev) and ranker blending
    dates = pd.bdate_range("2026-10-01", periods=25)
    rows = []
    for sym in ("AAA", "BBB"):
        for dt in dates:
            rows.append({
                "symbol": sym,
                "date": dt,
                "open": 100.0,
                "high": 102.0,
                "low": 98.0,
                "close": 100.0,
                "volume": 200_000.0,
                "delivery_pct": 55.0,
                "atr14": 2.0,
                "ret_6": 0.01,
                "ma20_ratio": 0.01,
                "ma50_ratio": 0.01,
            })
    panel = pd.DataFrame(rows)
    # _score_swing_v3_frame calls today (b5, b10) then prev (b5, b10)
    m5_a = _FakeV5Model(ranker_val=2.0, p_today=0.60, p_prev=0.50)
    m10_a = _FakeV5Model(ranker_val=2.0, p_today=0.60, p_prev=0.50)
    raw, dt_str = adm._score_swing_v3_frame(
        panel,
        {"model": m5_a, "features": ["ret_6"], "horizon": 5},
        {"model": m10_a, "features": ["ret_6"], "horizon": 10},
    )
    assert dt_str == str(dates[-1].date())
    assert "raw_blend_score" in raw.columns
    # Today logit(0.60)*0.5 = ~0.2027, blended with 0.35*2.0 = 0.70 -> ~0.8318; prev = 0.70
    assert raw["raw_blend_score"].iloc[0] > raw["blend_score"].iloc[0]
    expected_raw = 0.65 * (0.5 * np.log(0.60 / 0.40)) + 0.35 * 2.0
    expected_prev = 0.65 * 0.0 + 0.35 * 2.0
    expected_ema = (2.0 / 3.0) * expected_raw + (1.0 / 3.0) * expected_prev
    assert abs(raw["raw_blend_score"].iloc[0] - expected_raw) < 1e-3
    assert abs(raw["blend_score"].iloc[0] - expected_ema) < 1e-3

    # Precomputed load exposes breadth & exposure tiers without reintroducing v4_action
    pre_df = pd.DataFrame({
        "rank": [1, 2],
        "symbol": ["S1", "S2"],
        "close": [100.0, 200.0],
        "blend_score": [0.40, 0.30],
        "is_tradable_swing": [True, True],
        "ca_review": [False, False],
        "prob_up_5d": [0.56, 0.54],
        "pred_ret_5d_pct": [1.5, 1.2],
        "prob_up_10d": [0.55, 0.53],
        "pred_ret_10d_pct": [2.0, 1.6],
        "sigma_daily_pct": [2.0, 2.5],
        "delivery_pct": [60.0, 58.0],
        "market_breadth_above_ma20": [0.35, 0.35],
        "market_breadth_above_ma50": [0.35, 0.35],
    })
    status_meta = {
        "status": "READY",
        "version": "v3.1_xgb_gpu",
        "session_date": "2026-12-24",
        "selection_version": adm.SWING_SELECTION_VERSION,
        "outlook_status": "READY",
    }
    monkeypatch.setattr(adm, "_SWING_V3_UNIVERSE_CACHE", {})
    monkeypatch.setattr(adm, "_load_precomputed_swing_v3_universe", lambda: (pre_df.copy(), dict(status_meta)))
    res = adm.predict_swing_v3_universe(date(2026, 12, 28), top_n=2)
    assert res["status"] == "READY"
    assert res["version"] == "v3.1_xgb_gpu"
    assert res["market_breadth_pct"] == 35.0
    assert res["target_exposure_pct"] == 60.0
    assert not {"v4_action", "inv_vol_weight_pct", "swing_signal"}.intersection(res["universe"])

    pre_low = pre_df.assign(market_breadth_above_ma20=0.20, market_breadth_above_ma50=0.20)
    monkeypatch.setattr(adm, "_SWING_V3_UNIVERSE_CACHE", {})
    monkeypatch.setattr(adm, "_load_precomputed_swing_v3_universe", lambda: (pre_low, dict(status_meta)))
    res_low = adm.predict_swing_v3_universe(date(2026, 12, 28), top_n=2)
    assert res_low["market_breadth_pct"] == 20.0
    assert res_low["target_exposure_pct"] == 30.0


def test_production_v31_loader_ignores_v5_files_and_cache(monkeypatch, tmp_path):
    monkeypatch.setattr(adm, "CACHE_ROOT", tmp_path)
    monkeypatch.setattr(adm, "_SWING_V3_MODEL_CACHE", {
        "ready": True, "manifest": {"version": "v5_xgb_ranker_gpu"},
        "b5": "v5", "b10": "v5",
    })
    v5 = tmp_path / "swing_v5_gpu"
    v5.mkdir()
    for h in (5, 10):
        (v5 / f"swing_{h}d_v5_xgb_gpu.joblib").write_bytes(b"candidate-only")
    production = tmp_path / "swing_v3_1_gpu"
    production.mkdir()
    (production / "SWING_V3_1_MANIFEST.json").write_text(
        json.dumps({"version": "v3.1_xgb_gpu"}))
    for h in (5, 10):
        joblib.dump({"model": SimpleNamespace(horizon=h), "features": [f"f{i}" for i in range(64)]},
                    production / f"swing_{h}d_v3_1_xgb_gpu.joblib")

    def forbidden(*args):
        pytest.fail("No candidate or fallback download is permitted")

    monkeypatch.setattr(adm, "_drive_download", forbidden)
    b5, b10, manifest = adm._load_swing_v3_models()
    assert manifest["version"] == adm.SWING_DEFAULT_MODEL_VERSION
    assert b5["model"].horizon == 5 and b10["model"].horizon == 10
    assert adm._load_swing_v3_models()[0] is b5


def test_missing_production_bundle_does_not_fall_back_to_v5(monkeypatch, tmp_path):
    monkeypatch.setattr(adm, "CACHE_ROOT", tmp_path)
    monkeypatch.setattr(adm, "_SWING_V3_MODEL_CACHE", {})
    v5 = tmp_path / "swing_v5_gpu"
    v5.mkdir()
    (v5 / "swing_5d_v5_xgb_gpu.joblib").write_bytes(b"candidate-only")
    requests = []

    def missing(remote, path):
        requests.append(remote)
        raise FileNotFoundError(remote)

    monkeypatch.setattr(adm, "_drive_download", missing)
    with pytest.raises(FileNotFoundError):
        adm._load_swing_v3_models()
    assert requests == [adm.SWING_V3_1_MANIFEST_REMOTE]


@pytest.mark.parametrize("version,selection_version", [
    ("v5_xgb_ranker_gpu", adm.SWING_SELECTION_VERSION),
    (None, adm.SWING_SELECTION_VERSION),
    ("v3.1_xgb_gpu", "v4-predictions-1"),
])
def test_reject_candidate_unknown_or_old_precomputed_rankings(monkeypatch, version, selection_version):
    from datetime import date

    monkeypatch.setattr(adm, "_SWING_V3_UNIVERSE_CACHE", {})
    frame = pd.DataFrame({"symbol": ["V5"], "blend_score": [1.0],
                          "is_tradable_swing": [True], "ca_review": [False]})
    meta = {"status": "READY", "version": version, "session_date": "2026-12-24",
            "selection_version": selection_version}
    monkeypatch.setattr(adm, "_load_precomputed_swing_v3_universe", lambda: (frame, meta))

    def missing():
        raise FileNotFoundError("production v3.1 unavailable")

    monkeypatch.setattr(adm, "_load_swing_v3_models", missing)
    res = adm.predict_swing_v3_universe(date(2026, 12, 28))
    assert res["status"] == "UNAVAILABLE" and "production v3.1 unavailable" in res["reason"]
