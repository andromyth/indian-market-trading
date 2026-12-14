import pandas as pd
import numpy as np

import production_model as pm


def test_production_manifest_contract_is_137():
    assert len(pm.FEATURES) == 137
    assert len(set(pm.FEATURES)) == 137


def test_price_feature_builder_uses_defined_high_low_variables():
    idx = pd.date_range("2026-01-01", periods=80, freq="D")
    base = np.linspace(100.0, 120.0, len(idx))
    df = pd.DataFrame(
        {
            "Open": base,
            "High": base + 1.0,
            "Low": base - 1.0,
            "Close": base + 0.5,
            "Volume": np.arange(len(idx)) + 1000,
        },
        index=idx,
    )
    out = pm._price_features(df)
    assert out["high"] == float(df["High"].iloc[-1])
    assert out["low"] == float(df["Low"].iloc[-1])
    assert np.isfinite(out["atr14"])


def test_feature_row_builder_preserves_137_feature_surface():
    idx = pd.date_range("2026-01-01", periods=80, freq="D")
    base = np.linspace(100.0, 120.0, len(idx))
    price = pd.DataFrame(
        {
            "Open": base,
            "High": base + 1.0,
            "Low": base - 1.0,
            "Close": base + 0.5,
            "Volume": np.arange(len(idx)) + 1000,
        },
        index=idx,
    )
    market = price.copy()
    frame = pm.build_feature_rows(
        [{
            "symbol": "ABC",
            "price_df": price,
            "market_df": market,
            "matched_news": [],
            "announcements": [],
            "event_risk": 0.0,
            "fo": {},
            "decision_ts": str(idx[-1]),
        }]
    )
    assert list(frame.columns) == ["_symbol", "_decision_ts"] + pm.FEATURES
    assert frame.shape[1] == 139


def test_scaler_feature_names_match_manifest_features():
    model = pm._model()
    scaler = model.named_steps["scale"]
    assert list(scaler.feature_names_in_) == pm.FEATURES

    bundle = pm._market_only_models()
    fb_scaler = bundle["clf"].named_steps["scale"]
    reg_scaler = bundle["reg"].named_steps["scale"]
    assert list(fb_scaler.feature_names_in_) == bundle["features"]
    assert list(reg_scaler.feature_names_in_) == bundle["features"]


def test_normalize_price_frame_handles_raw_yfinance_close_and_adj_close():
    idx = pd.date_range("2026-12-01 09:20", periods=10, freq="5min", tz="Asia/Kolkata")
    flat = pd.DataFrame(
        {
            "Open": np.linspace(100.0, 101.0, 10),
            "High": np.linspace(100.5, 101.5, 10),
            "Low": np.linspace(99.5, 100.5, 10),
            "Close": np.linspace(100.2, 101.2, 10),
            "Adj Close": np.linspace(99.0, 100.0, 10),
            "Volume": np.full(10, 5000.0),
        },
        index=idx,
    )
    norm_flat = pm._normalize_price_frame(flat)
    assert list(norm_flat.columns).count("Close") == 1
    assert isinstance(norm_flat["Close"], pd.Series)
    assert np.allclose(norm_flat["Close"].to_numpy(), flat["Close"].to_numpy())

    mi = flat.copy()
    mi.columns = pd.MultiIndex.from_tuples([(c, "RELIANCE.NS") for c in flat.columns])
    norm_mi = pm._normalize_price_frame(mi)
    assert list(norm_mi.columns).count("Close") == 1
    assert isinstance(norm_mi["Close"], pd.Series)
    assert np.allclose(norm_mi["Close"].to_numpy(), flat["Close"].to_numpy())


def test_atr14_is_normalized_percentage():
    idx = pd.date_range("2026-12-01 09:20", periods=60, freq="5min", tz="Asia/Kolkata")
    close = np.full(60, 1000.0)
    df = pd.DataFrame(
        {
            "Open": close,
            "High": close + 2.0,
            "Low": close - 2.0,
            "Close": close,
            "Volume": np.full(60, 10000.0),
        },
        index=idx,
    )
    feats = pm._price_features(df)
    assert 0.001 < feats["atr14"] < 0.01


def test_batch_vs_live_golden_row_regression():
    import train_market_only_fallback as trainer

    idx = pd.date_range("2026-12-01 09:20", periods=80, freq="5min", tz="Asia/Kolkata")
    rng = np.random.default_rng(42)
    market_df = pd.DataFrame(
        {
            "Open": 25000.0 + np.cumsum(rng.normal(0, 5, 80)),
            "High": 25010.0 + np.cumsum(rng.normal(0, 5, 80)),
            "Low": 24990.0 + np.cumsum(rng.normal(0, 5, 80)),
            "Close": 25000.0 + np.cumsum(rng.normal(0, 5, 80)),
            "Volume": np.full(80, 100000.0),
        },
        index=idx,
    )
    market_df["High"] = np.maximum(market_df["High"], market_df[["Open", "Close"]].max(axis=1))
    market_df["Low"] = np.minimum(market_df["Low"], market_df[["Open", "Close"]].min(axis=1))

    stocks = {}
    for s_idx, sym in enumerate(["AAA", "BBB", "CCC"]):
        c = 500.0 * (s_idx + 1) + np.cumsum(rng.normal(0, 1.0, 80))
        stocks[sym] = pd.DataFrame(
            {
                "Open": c - 0.5,
                "High": c + 1.0,
                "Low": c - 1.0,
                "Close": c,
                "Volume": np.full(80, 20000.0 * (s_idx + 1)),
            },
            index=idx,
        )

    golden_ts = idx[-5]
    mkt_batch = trainer.compute_market_features_batch(market_df)
    batch_rows = [
        trainer.compute_symbol_features_batch(sym, df, mkt_batch, horizon_bars=3)
        for sym, df in stocks.items()
    ]
    batch_panel = trainer.add_cross_sectional_features(pd.concat(batch_rows, ignore_index=True))
    golden_batch = batch_panel.loc[
        (batch_panel["symbol"] == "AAA") & (batch_panel["decision_ts"] == golden_ts)
    ].iloc[0]

    live_items = [
        {
            "symbol": sym,
            "price_df": df.loc[:golden_ts],
            "market_df": market_df.loc[:golden_ts],
            "matched_news": [],
            "announcements": [],
            "event_risk": 0.0,
            "fo": {},
            "decision_ts": str(golden_ts),
        }
        for sym, df in stocks.items()
    ]
    live_frame = pm.build_feature_rows(live_items)
    golden_live = live_frame.loc[live_frame["_symbol"] == "AAA"].iloc[[0]]

    fb_features = pm._market_only_models()["features"]
    for col in fb_features:
        assert np.isclose(
            float(golden_batch[col]),
            float(golden_live[col].iloc[0]),
            rtol=1e-9,
            atol=1e-9,
            equal_nan=True,
        ), f"Batch-vs-live mismatch on {col}"

    fb_clf = pm._market_only_models()["clf"]
    p_batch = float(fb_clf.predict_proba(pd.DataFrame([golden_batch[fb_features]], columns=fb_features))[0, 1])
    pred_live = pm.predict(golden_live, now=golden_ts.tz_convert("UTC"))[0]
    assert np.isclose(p_batch, pred_live["probability_up"], atol=1e-12)
    assert pred_live["horizon_minutes"] == 15
    assert pred_live["prediction_horizon"] == "15m"
    assert pred_live["model_role"] == "market_only_fallback"
    assert pred_live["target"] == "target_15m"
    assert np.isnan(pred_live["probability_up_30m"])
    assert np.isnan(pred_live["probability_down_30m"])

    # Also verify 137-feature direct pipeline vs predict() parity with allow_stale_model=True.
    full_row = golden_live.copy()
    full_row["data_readiness_score"] = 1.0
    for flag in ("ready_news", "ready_fno", "ready_fundamentals"):
        full_row[flag] = 1.0
    p_137_direct = float(pm._model().predict_proba(full_row[pm.FEATURES])[0, 1])
    pred_137_live = pm.predict(
        full_row,
        use_market_fallback=False,
        allow_stale_model=True,
    )[0]
    assert np.isclose(p_137_direct, pred_137_live["probability_up"], atol=1e-12)
    assert pred_137_live["probability_up_30m"] == pred_137_live["probability_up"]


def test_predict_enforces_freshness_coverage_and_degenerate_guards(monkeypatch):
    import pytest

    idx = pd.date_range("2026-12-01 09:20", periods=60, freq="5min", tz="Asia/Kolkata")
    base = np.linspace(300.0, 305.0, len(idx))
    price = pd.DataFrame(
        {"Open": base, "High": base + 1.0, "Low": base - 1.0, "Close": base + 0.2, "Volume": np.full(len(idx), 10000.0)},
        index=idx,
    )
    market = price.copy()
    frame = pm.build_feature_rows([
        {
            "symbol": f"SYM{i}",
            "price_df": price,
            "market_df": market,
            "matched_news": [],
            "announcements": [],
            "event_risk": 0.0,
            "fo": {},
            "decision_ts": str(idx[-1]),
        }
        for i in range(6)
    ])

    # 1. Stale model blocked when now is > 14 days after training_end_exclusive
    with pytest.raises(RuntimeError, match="days old"):
        pm.predict(frame, now="2027-02-01T00:00:00Z")

    # 2. Insufficient live feature coverage (< 0.70) blocked
    low_cov = frame.iloc[[0]].copy()
    for col in pm._market_only_models()["features"][:12]:
        low_cov[col] = np.nan
    with pytest.raises(ValueError, match="feature coverage"):
        pm.predict(low_cov, allow_stale_model=True)

    # 3. Degenerate one-sided batch probabilities blocked
    class _DegenerateClf:
        def predict_proba(self, X):
            return np.column_stack([np.full(len(X), 0.01), np.full(len(X), 0.99)])

    bundle = pm._market_only_models()
    monkeypatch.setitem(bundle, "clf", _DegenerateClf())
    with pytest.raises(RuntimeError, match="Degenerate live probability output"):
        pm.predict(frame, allow_stale_model=True)
