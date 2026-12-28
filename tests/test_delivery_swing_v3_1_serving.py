"""Tests for v3.1 Swing Ensemble live serving & Streamlit UI integration."""
from __future__ import annotations

import py_compile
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


def test_v3_1_score_frame_excludes_nan_delivery_and_computes_inv_vol_weights():
    panel = _synthetic_pit_panel(n_symbols=8, n_days=55, seed=12)
    aug = augment_swing_features(panel)
    lab5 = build_swing_targets(aug, horizon=5, name="swing_5d")
    feats = [c for c in FEATURES_SWING_EXTENDED if c in lab5.columns]

    m5 = CalibratedStackedSwingEnsemble(horizon=5, oof_folds=2, random_state=42, tree_backend="hgb")
    m5.fit(lab5[feats], lab5["target_up_swing_5d"].to_numpy(dtype=int), lab5["target_z_return_swing_5d"].to_numpy(dtype=float), dates=lab5["date"])

    b5 = {"model": m5, "features": feats, "horizon": 5}
    scored, dt_str = adm._score_swing_v3_frame(panel, b5, b5, top_n=3, require_delivery_pct=True)

    assert dt_str == str(panel["date"].max().date())
    assert len(scored) == 8
    # SYM0 has delivery_pct=NaN, so it must NOT receive an inverse-vol BUY allocation
    sym0 = scored[scored["symbol"] == "SYM0"].iloc[0]
    assert pd.isna(sym0["inv_vol_weight_pct"])
    assert sym0["swing_signal"] != "BUY"
    # Remaining top 3 weights sum to ~100%
    w_sum = scored["inv_vol_weight_pct"].dropna().sum()
    assert abs(w_sum - 100.0) < 0.1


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
    s_excl = adm._apply_swing_topk_selection(sample, top_n=2, require_delivery_pct=True)
    assert pd.isna(s_excl.loc[s_excl["symbol"] == "AAA", "inv_vol_weight_pct"].iloc[0])
    assert abs(s_excl["inv_vol_weight_pct"].dropna().sum() - 100.0) < 0.1

    s_incl = adm._apply_swing_topk_selection(sample, top_n=2, require_delivery_pct=False)
    assert pd.notna(s_incl.loc[s_incl["symbol"] == "AAA", "inv_vol_weight_pct"].iloc[0])
    assert abs(s_incl["inv_vol_weight_pct"].dropna().sum() - 100.0) < 0.1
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
