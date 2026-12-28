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
