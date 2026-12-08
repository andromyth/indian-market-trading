"""Golden-row and contract verification tests for production_model."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import production_model as pm
from tests.test_production_model_adapter import (
    test_batch_vs_live_golden_row_regression,
    test_predict_enforces_freshness_coverage_and_degenerate_guards,
    test_scaler_feature_names_match_manifest_features,
)


def test_model_status_and_target_contract():
    status = pm.model_status()
    assert status["manifest_sha256_match"] is True
    assert status["feature_count"] == 137

    contract = pm.model_target_contract()
    assert contract["target"] == "target_30m"
    assert contract["classes"] == [0, 1]

    fb_status = pm.market_only_model_status()
    assert fb_status["available"] is True
    assert fb_status["manifest_sha256_match"] is True
    assert fb_status["horizon_minutes"] == 15
    assert fb_status["freshness_ok"] is True


def test_p0_golden_row_batch_vs_live_parity(monkeypatch):
    test_scaler_feature_names_match_manifest_features()
    test_batch_vs_live_golden_row_regression()
    test_predict_enforces_freshness_coverage_and_degenerate_guards(monkeypatch)


def test_p0_one_sided_above_half_is_blocked(monkeypatch):
    idx = pd.date_range("2026-12-01 09:20", periods=60, freq="5min", tz="Asia/Kolkata")
    base = np.linspace(300.0, 305.0, len(idx))
    price = pd.DataFrame(
        {"Open": base, "High": base + 1.0, "Low": base - 1.0, "Close": base + 0.2, "Volume": np.full(len(idx), 10000.0)},
        index=idx,
    )
    frame = pm.build_feature_rows([
        {
            "symbol": f"SYM{i}",
            "price_df": price,
            "market_df": price,
            "matched_news": [],
            "announcements": [],
            "event_risk": 0.0,
            "fo": {},
            "decision_ts": str(idx[-1]),
        }
        for i in range(6)
    ])

    class _MildOneSidedClf:
        def predict_proba(self, X):
            # 100% > 0.50 (between 0.51 and 0.54)
            p = np.linspace(0.51, 0.54, len(X))
            return np.column_stack([1.0 - p, p])

    bundle = pm._market_only_models()
    monkeypatch.setitem(bundle, "clf", _MildOneSidedClf())
    with pytest.raises(RuntimeError, match="one side of 0.5"):
        pm.predict(frame, allow_stale_model=True)


def test_p0_returns_hold_with_reason_when_optional_blocks_absent_and_no_fallback():
    idx = pd.date_range("2026-12-01 09:20", periods=60, freq="5min", tz="Asia/Kolkata")
    base = np.linspace(300.0, 305.0, len(idx))
    price = pd.DataFrame(
        {"Open": base, "High": base + 1.0, "Low": base - 1.0, "Close": base + 0.2, "Volume": np.full(len(idx), 10000.0)},
        index=idx,
    )
    frame = pm.build_feature_rows([
        {
            "symbol": "BPCL",
            "price_df": price,
            "market_df": price,
            "matched_news": [],
            "announcements": [],
            "event_risk": 0.0,
            "fo": {},
            "decision_ts": str(idx[-1]),
        }
    ])
    preds = pm.predict(frame, use_market_fallback=False, allow_stale_model=True)
    assert len(preds) == 1
    assert preds[0]["signal"] == "HOLD"
    assert preds[0]["reason"] == "OPTIONAL_BLOCKS_ABSENT_NO_FALLBACK"
