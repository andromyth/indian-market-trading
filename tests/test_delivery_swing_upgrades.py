"""End-to-end verification tests for P0/P1/P2 Delivery Swing-Trading upgrades."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from delivery_policy_update import optimize_cost_aware_policy
from delivery_signal_policy import SWING_DEFAULT, swing_policy_actions
from delivery_swing_engine import (
    CalibratedStackedSwingEnsemble,
    SWING_DERIVED_FEATURES,
    apply_liquidity_and_circuit_filter,
    augment_swing_features,
    build_swing_targets,
    run_purged_walkforward_cv,
    select_swing_signals_with_hysteresis,
)
from multifactor_data_layer_v2 import FEATURES_59, FEATURES_SWING_EXTENDED, build_swing_feature_matrix
from strict_delivery_walkforward_audit import run_swing_walkforward_regime_audit


def _synthetic_nse_panel(n_symbols: int = 12, n_days: int = 90, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2025-07-01", periods=n_days)
    # Benchmark returns
    mkt_ret = rng.normal(0.0005, 0.01, size=n_days)
    mkt_ret_6 = pd.Series(mkt_ret).rolling(6, min_periods=1).sum().to_numpy()
    mkt_stress = np.where(mkt_ret_6 < -0.02, 2.0, 0.5)

    rows = []
    for s_idx in range(n_symbols):
        sym = f"SYM{s_idx:02d}"
        is_fno = 1.0 if s_idx < n_symbols // 2 else 0.0
        base_px = 100.0 + 40.0 * s_idx
        # Inject a weak learnable signal: high delivery_pct + pullback predicts positive 5d drift
        deliv = np.clip(50.0 + rng.normal(0.0, 12.0, size=n_days), 10.0, 95.0)
        rets = rng.normal(0.0004, 0.016, size=n_days)
        for t in range(5, n_days):
            if deliv[t - 5] > 62.0:
                rets[t] += 0.004
        closes = base_px * np.cumprod(1.0 + rets)
        opens = closes * (1.0 + rng.normal(0.0, 0.003, size=n_days))
        highs = np.maximum(opens, closes) * (1.0 + rng.uniform(0.003, 0.018, size=n_days))
        lows = np.minimum(opens, closes) * (1.0 - rng.uniform(0.003, 0.018, size=n_days))
        vols = rng.integers(50_000, 300_000, size=n_days).astype(float)

        c_ser = pd.Series(closes)
        ret_6 = c_ser.pct_change(6).fillna(0.0).to_numpy()
        ret_24 = c_ser.pct_change(24).fillna(0.0).to_numpy()
        ret_48 = c_ser.pct_change(48).fillna(0.0).to_numpy()
        ma20 = c_ser.rolling(20, min_periods=1).mean().to_numpy()
        ma50 = c_ser.rolling(50, min_periods=1).mean().to_numpy()

        for t, dt in enumerate(dates):
            row = {
                "symbol": sym,
                "date": dt,
                "decision_timestamp": pd.Timestamp(dt).tz_localize("Asia/Kolkata") + pd.Timedelta(hours=15, minutes=30),
                "open": opens[t],
                "high": highs[t],
                "low": lows[t],
                "close": closes[t],
                "volume": vols[t],
                "ret_1": rets[t],
                "ret_3": ret_6[t] * 0.5,
                "ret_6": ret_6[t],
                "ret_12": ret_6[t] * 1.4,
                "ret_24": ret_24[t],
                "ret_48": ret_48[t],
                "rsi14": 50.0 + np.clip(ret_6[t] * 250.0, -35.0, 35.0),
                "atr14": closes[t] * 0.02,
                "ma20_ratio": closes[t] / ma20[t] - 1.0,
                "ma50_ratio": closes[t] / ma50[t] - 1.0,
                "volume_ratio": vols[t] / float(np.mean(vols)),
                "volume_z20": 0.0,
                "delivery_pct": deliv[t],
                "delivery_pct_change_1": deliv[t] - deliv[max(0, t - 1)],
                "delivery_pct_ratio20": deliv[t] / 50.0,
                "delivery_pct_z20": (deliv[t] - 50.0) / 12.0,
                "delivery_qty_ratio20": 1.0,
                "delivery_qty_z20": 0.0,
                "range_pct": (highs[t] - lows[t]) / closes[t],
                "body_pct": (closes[t] - opens[t]) / closes[t],
                "up_bar": float(closes[t] >= opens[t]),
                "market_ret_1": mkt_ret[t],
                "market_ret_3": mkt_ret_6[t] * 0.5,
                "market_ret_6": mkt_ret_6[t],
                "market_rsi14": 52.0,
                "relative_ret_1": rets[t] - mkt_ret[t],
                "relative_ret_6": ret_6[t] - mkt_ret_6[t],
                "relative_ret_12": ret_6[t] - mkt_ret_6[t],
                "market_mood_proxy": float(mkt_ret_6[t] * 10.0),
                "market_stress_proxy": float(mkt_stress[t]),
                "news_available": np.nan,  # intentionally all-NaN to test robustness
                "event_available": 0.0,
                "event_high_impact": 0.0,
                "fno_available": is_fno,
            }
            for col in FEATURES_59:
                row.setdefault(col, np.nan)
            rows.append(row)
    return pd.DataFrame(rows)


def test_p0_open_to_open_target_is_strictly_causal_and_net_of_cost():
    panel = _synthetic_nse_panel(n_symbols=2, n_days=20, seed=11)
    aug = augment_swing_features(panel)
    labeled = build_swing_targets(aug, horizon=5, name="swing_5d", round_trip_cost_bps=30.0)

    sym0_raw = aug[aug["symbol"] == "SYM00"].sort_values("date").reset_index(drop=True)
    sym0_lab = labeled[labeled["symbol"] == "SYM00"].sort_values("date").reset_index(drop=True)

    # Row 0 decision at close[0] -> entry at open[1], exit at open[6]
    expected_gross = sym0_raw.loc[6, "open"] / sym0_raw.loc[1, "open"] - 1.0
    assert np.isclose(sym0_lab.loc[0, "target_return_swing_5d"], expected_gross, rtol=1e-9)
    assert np.isclose(sym0_lab.loc[0, "target_net_return_swing_5d"], expected_gross - 0.0030, rtol=1e-9)
    assert sym0_lab.loc[0, "target_up_swing_5d"] == float((expected_gross - 0.0030) > 0.0)

    # Triple-barrier mode produces clean binary {0, 1} labels
    tb = build_swing_targets(aug, horizon=5, name="tb_5d", round_trip_cost_bps=30.0, use_triple_barrier=True)
    assert set(tb["target_up_tb_5d"].unique()).issubset({0.0, 1.0})


def test_p1_augmented_features_liquidity_and_circuit_lock_filter():
    panel = _synthetic_nse_panel(n_symbols=4, n_days=30, seed=21)
    # Inject a circuit-locked bar and a penny/illiquid bar
    panel.loc[panel.index[-1], ["open", "high", "low", "close"]] = 150.0
    panel.loc[panel.index[-2], "close"] = 10.0

    aug = augment_swing_features(panel)
    for col in SWING_DERIVED_FEATURES:
        assert col in aug.columns
    assert "news_available" not in FEATURES_SWING_EXTENDED
    assert "atr14" not in FEATURES_SWING_EXTENDED
    assert "atr14_pct" in FEATURES_SWING_EXTENDED

    # Cross-sectional ranks stay bounded in (0, 1]
    ranks = aug["cs_rank_ret_6"].dropna()
    assert (ranks > 0.0).all() and (ranks <= 1.0).all()

    filtered = apply_liquidity_and_circuit_filter(aug)
    assert not bool(filtered.loc[panel.index[-1], "is_tradable_swing"])
    assert "CIRCUIT_LOCKED" in filtered.loc[panel.index[-1], "swing_filter_reason"]
    assert not bool(filtered.loc[panel.index[-2], "is_tradable_swing"])
    assert "BELOW_MIN_PRICE" in filtered.loc[panel.index[-2], "swing_filter_reason"]

    X_ext = build_swing_feature_matrix(panel)
    assert list(X_ext.columns) == FEATURES_SWING_EXTENDED


def test_p0_dual_head_calibrated_ensemble_handles_all_nan_columns():
    panel = _synthetic_nse_panel(n_symbols=8, n_days=65, seed=31)
    aug = augment_swing_features(panel)
    labeled = build_swing_targets(aug, horizon=5, name="swing_5d", round_trip_cost_bps=30.0)
    feats = [c for c in FEATURES_SWING_EXTENDED if c in labeled.columns]

    ens = CalibratedStackedSwingEnsemble(horizon=5, oof_folds=3, random_state=42)
    ens.fit(
        labeled[feats],
        labeled["target_up_swing_5d"].to_numpy(dtype=int),
        labeled["target_z_return_swing_5d"].to_numpy(dtype=float),
        dates=labeled["date"],
    )
    proba = ens.predict_proba(labeled[feats].iloc[-20:])
    ret = ens.predict_return(labeled[feats].iloc[-20:], sigma_daily=labeled["sigma_daily"].iloc[-20:])
    assert proba.shape == (20, 2)
    assert np.all(np.isfinite(proba))
    assert np.all((proba[:, 1] >= 0.02) & (proba[:, 1] <= 0.98))
    assert np.all(np.isfinite(ret))
    assert 0.10 <= ens.z_shrinkage_ <= 1.25


def test_p1_hysteresis_asymmetric_cash_signals_and_cost_aware_policy():
    scores = pd.DataFrame({
        "symbol": ["RELIANCE", "TCS", "INFY", "SMALLCAP", "CIRCUIT"],
        "swing_score": [1.8, 0.9, 0.3, -1.5, 2.5],
        "probability_up": [0.68, 0.56, 0.51, 0.32, 0.75],
        "predicted_return": [0.032, 0.018, 0.008, -0.025, 0.040],
        "fno_available": [1.0, 1.0, 1.0, 0.0, 0.0],
        "is_tradable_swing": [True, True, True, True, False],
    })
    out = select_swing_signals_with_hysteresis(
        scores,
        current_holdings=["TCS"],
        entry_top_quantile=0.25,
        exit_top_quantile=0.60,
        min_buy_prob=0.55,
        min_expected_return=0.015,
        allow_fno_short=False,
    )
    sig_map = dict(zip(out["symbol"], out["swing_signal"]))
    assert sig_map["CIRCUIT"] == "DATA_INSUFFICIENT"
    assert sig_map["RELIANCE"] == "BUY"
    assert sig_map["TCS"] == "HOLD"  # kept via hysteresis exit buffer
    assert sig_map["SMALLCAP"] == "EXIT_OR_AVOID"  # never overnight CNC SELL

    # Asymmetric helper directly
    acts = swing_policy_actions([0.65, 0.30, 0.30], [0.025, -0.025, -0.025], is_fno=[0, 0, 1], allow_fno_short=True)
    assert list(acts) == ["BUY", "EXIT_OR_AVOID", "SELL"]
    assert SWING_DEFAULT["round_trip_cost_bps"] == 30.0

    # Cost-aware policy optimizer approves positive net-of-cost holdout
    rng = np.random.default_rng(5)
    n = 300
    p = rng.uniform(0.35, 0.78, size=n)
    r = (p - 0.48) * 0.05
    actual = np.where(p >= 0.58, 0.012, -0.004) + rng.normal(0.0, 0.003, size=n)
    df = pd.DataFrame({
        "probability_up_next_session": p,
        "predicted_return_next_session": r,
        "actual_d1_return": actual,
    })
    res = optimize_cost_aware_policy(
        df.iloc[:200],
        df.iloc[200:],
        round_trip_cost_bps=30.0,
        min_expected_return=0.0045,
        min_tuning_actions=15,
        min_holdout_actions=15,
    )
    assert res["status"] == "ADAPTIVE_COST_AWARE"
    assert res["holdout_metrics"]["mean_net_return"] > 0.0


def test_p2_multifold_purged_walkforward_cv_and_regime_audit():
    panel = _synthetic_nse_panel(n_symbols=10, n_days=95, seed=41)
    report = run_swing_walkforward_regime_audit(panel, horizon=5, n_folds=4, round_trip_cost_bps=30.0)
    assert report["folds_completed"] >= 3
    assert report["embargo_sessions"] == 6
    assert report["round_trip_cost_bps"] == 30.0
    assert report["oos_rows"] > 50
    assert report["oos_brier"] is not None
    assert "regime_breakdown" in report and len(report["regime_breakdown"]) >= 1
    for fold in report["folds"]:
        assert fold["train_max_date"] < fold["val_min_date"]
        assert fold["embargo_sessions"] == 6
def test_v2_scale_free_linear_head_excess_target_and_no_linalg_warning():
    import warnings
    from scipy.linalg import LinAlgWarning

    panel = _synthetic_nse_panel(n_symbols=10, n_days=95, seed=77)
    # Inject extreme raw rupee columns to confirm they are excluded from FEATURES_SWING_EXTENDED
    panel["fundamental_revenue"] = 1e11
    panel["fundamental_total_debt"] = 5e10
    panel["fno_fut_oi"] = 1e8
    assert "fundamental_revenue" not in FEATURES_SWING_EXTENDED
    assert "fno_fut_oi" not in FEATURES_SWING_EXTENDED
    assert "fund_revenue_growth" in FEATURES_SWING_EXTENDED

    aug = augment_swing_features(panel)
    labeled = build_swing_targets(aug, horizon=5, name="swing_5d", round_trip_cost_bps=30.0, cross_sectional_excess=True)
    assert "target_excess_return_swing_5d" in labeled.columns
    # Cross-sectional median of excess return per date should be ~0
    per_date_med = labeled.groupby("date")["target_excess_return_swing_5d"].median().abs().max()
    assert per_date_med < 1e-12

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", LinAlgWarning)
        report = run_swing_walkforward_regime_audit(panel, horizon=5, n_folds=4, round_trip_cost_bps=30.0)
    linalg_warns = [w for w in caught if issubclass(w.category, LinAlgWarning)]
    assert len(linalg_warns) == 0
    assert report["folds_completed"] >= 3
def test_v3_tree_backend_resolution_fallback_and_reporting(monkeypatch):
    import delivery_swing_engine as dse

    # Explicit hgb always resolves to hgb; invalid value raises
    assert dse._resolve_tree_backend("hgb") == "hgb"
    try:
        dse._resolve_tree_backend("invalid_backend")
        assert False, "Expected ValueError for unsupported tree_backend"
    except ValueError:
        pass

    # Auto selects xgb_gpu only when both xgboost and CUDA are available
    monkeypatch.setattr(dse, "_xgboost_available", lambda: True)
    monkeypatch.setattr(dse, "_cuda_available", lambda: True)
    assert dse._resolve_tree_backend("auto") == "xgb_gpu"
    assert dse._resolve_tree_backend("xgb_gpu") == "xgb_gpu"

    # Without CUDA, auto stays on hgb and xgb_gpu degrades to xgb_cpu
    monkeypatch.setattr(dse, "_cuda_available", lambda: False)
    assert dse._resolve_tree_backend("auto") == "hgb"
    assert dse._resolve_tree_backend("xgb_gpu") == "xgb_cpu"

    # Without xgboost, all modes safely fall back to hgb
    monkeypatch.setattr(dse, "_xgboost_available", lambda: False)
    assert dse._resolve_tree_backend("auto") == "hgb"
    assert dse._resolve_tree_backend("xgb_gpu") == "hgb"
    assert dse._resolve_tree_backend("xgb_cpu") == "hgb"

    # End-to-end audit reports active tree_backend at top level and per fold
    panel = _synthetic_nse_panel(n_symbols=10, n_days=95, seed=88)
    report = run_swing_walkforward_regime_audit(
        panel, horizon=5, n_folds=3, round_trip_cost_bps=30.0, tree_backend="hgb"
    )
    assert report["tree_backend"] == "hgb"
    assert all(f["tree_backend"] == "hgb" for f in report["folds"])
def test_v4_concentrated_portfolio_tiers_inv_vol_and_alpha_sharpe():
    panel = _synthetic_nse_panel(n_symbols=12, n_days=95, seed=99)
    report = run_swing_walkforward_regime_audit(
        panel,
        horizon=5,
        n_folds=3,
        round_trip_cost_bps=30.0,
        tree_backend="hgb",
        entry_top_quantile=0.25,
        exit_top_quantile=0.50,
        max_positions=4,
        portfolio_weighting="inv_vol",
    )
    assert report["topk_hysteresis_weighting"] == "inv_vol"
    assert report["topk_hysteresis_mean_positions"] <= 4.0
    assert "topk_hysteresis_alpha_annualized_sharpe" in report
    assert "topk_hysteresis_max_drawdown_pct" in report
    tiers = report["portfolio_tiers"]
    for key in ("top_20_inv_vol", "top_30_inv_vol", "top_5pct_inv_vol", "top_15pct_equal"):
        assert key in tiers
        assert tiers[key]["periods"] >= 1
        assert tiers[key]["mean_net_return_pct"] is not None


def test_v5_features_ranker_recency_and_regime_portfolio():
    import delivery_swing_engine as dse

    panel = _synthetic_nse_panel(n_symbols=12, n_days=95, seed=105)
    panel["sector"] = np.where(panel["symbol"].isin(["SYM00", "SYM01", "SYM02", "SYM03", "SYM04", "SYM05"]), "IT", "BANK")
    aug = dse.augment_swing_features(panel)
    for col in dse.SWING_V5_DERIVED_FEATURES:
        assert col in aug.columns
        assert aug[col].notna().any()

    report = run_swing_walkforward_regime_audit(
        panel,
        horizon=5,
        n_folds=3,
        round_trip_cost_bps=30.0,
        tree_backend="hgb",
        entry_top_quantile=0.25,
        exit_top_quantile=0.50,
        max_positions=4,
        engine_version="v5",
    )
    assert report["folds_completed"] >= 3
    tiers = report["portfolio_tiers"]
    assert "top_20_v5_smooth_only" in tiers
    assert "top_20_v5_smooth_regime" in tiers
    assert tiers["top_20_v5_smooth_regime"]["mean_exposure"] is not None
    assert 0.25 <= tiers["top_20_v5_smooth_regime"]["mean_exposure"] <= 1.0


def test_v5_sector_cap_and_breadth_regime_scaling():
    import delivery_swing_engine as dse

    dates = pd.bdate_range("2026-01-01", periods=10)
    rows = []
    for dt in dates:
        for i in range(6):
            rows.append({
                "_wf_date": dt,
                "symbol": f"S{i}",
                "sector": "IT" if i < 4 else "PHARMA",
                "swing_score": float(6 - i),
                "sigma_daily": 0.02,
                "target_return_swing_5d": 0.02,
                "market_breadth_above_ma20": 0.20,
                "market_breadth_above_ma50": 0.20,
            })
    oos = pd.DataFrame(rows)
    res = dse.simulate_topk_hysteresis_portfolio(
        oos,
        ret_col="target_return_swing_5d",
        horizon=5,
        round_trip_cost_bps=30.0,
        entry_top_quantile=0.70,
        exit_top_quantile=1.0,
        max_positions=4,
        weighting="equal",
        score_ema_span=2,
        sector_col="sector",
        max_per_sector=2,
        breadth_regime_scaling=True,
    )
    assert abs(res["mean_exposure"] - 0.30) < 1e-6
    assert res["mean_positions"] == 4.0
    assert res["mean_net_return_pct"] < 0.70
