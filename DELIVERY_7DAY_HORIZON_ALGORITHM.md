# 7-Day Horizon Delivery OHLC Prediction Algorithm

This document describes the Delivery-only 7-session OHLC prediction algorithm in [`delivery_7day_horizon_model.py`](delivery_7day_horizon_model.py).

## Isolation & Data Contract

- **Delivery-only:** Existing Intraday models, workers, slot tables, capture pipelines, and live 5-minute intraday UI paths (`all_nse_intraday_model.py`, `all_nse_intraday_5m_model.py`, `intraday_slot_forecast.py`, `horizon_serving.py`, `slot_curve.py`, `features_5m.py`, `features_5m_v2.py`, `pretrain_pipeline.py`, `session_table_v2.py`) are **untouched**.
- **Strictly 5-minute intraday inputs:** When completed-session intraday microstructure features are computed, only 5-minute bars (`09:20..15:30 IST` close-stamped grid; `09:15`-open-stamped sessions shifted `+5m`) are accepted. Off-grid 1-minute rows are ignored.
- **No order placement:** Outputs include `trade_eligibility = "NOT_ELIGIBLE_PAPER_TRIAL_REQUIRED"`; no broker orders are ever placed.

## Algorithmic Synthesis

### 1. Combined Feature Space (`build_delivery_feature_panel`)
- **Delivery momentum & candle structure** (from `all_nse_delivery_model.py` / `multifactor_data_layer_v2.py`):
  `ret_1..ret_48`, `rsi14`, `atr14_pct`, `ma20_ratio`, `ma50_ratio`, `overnight_gap`, `intraday_body`, `range_pct`, `body_pct`, `up_bar`, `close_location`, `volume_ratio`, `volume_z20`, `volume_change_1`.
- **Institutional NSE delivery participation** (NaN-safe when absent):
  `delivery_pct`, `delivery_pct_change_1`, `delivery_pct_ratio20`, `delivery_pct_z20`, `delivery_qty_ratio20`, `delivery_qty_z20`.
- **Benchmark context & relative strength** (`^NSEI` / `^NSEBANK`):
  `market_ret_1..12`, `market_rsi14`, `market_mood_proxy`, `market_stress_proxy`, `relative_ret_1, 6, 12`, `beta_20`.
- **Volatility & range regime** (adapted from `features_5m_v2._sigma_bar`):
  `volatility_5..50`, `mean_range_5..50`, `parkinson_vol_20`, `sigma_daily` (RMS blend of 20-day realized vol and Parkinson range vol), `sigma_gap`, `sigma_range`.
- **Completed-session 5-minute microstructure** (`aggregate_5m_session_features`):
  `intraday5m_first30_ret`, `intraday5m_or_pos`, `intraday5m_last60_ret`, `intraday5m_close_vwap_ratio`, `intraday5m_rv`, `intraday5m_close_vol_share`.
- **Optional point-in-time F&O and `daily_context` (`ctx_*`)** plus **horizon conditioning** (`forecast_horizon`, `sqrt_horizon`, `log_horizon`, `exp_move_h`).

### 2. Structural OHLC Decomposition (`h = 1..7`)
Instead of four disconnected OHLC regressors, each session `t + h` is decomposed into:
1. **Standardized close path:** `z_close = log(Close_{t+h} / Close_t) / (sigma_daily * sqrt(h))`
2. **Standardized overnight gap:** `z_gap = log(Open_{t+h} / Close_{t+h-1}) / sigma_gap` (anchored to `Close_t` for `h=1`, and to predicted `Close_{t+h-1}` for `h >= 2`)
3. **Non-negative upper wick:** `z_wick_up = log(High_{t+h} / max(Open_{t+h}, Close_{t+h})) / sigma_range >= 0`
4. **Non-negative lower wick:** `z_wick_dn = log(min(Open_{t+h}, Close_{t+h}) / Low_{t+h}) / sigma_range >= 0`

Reconstruction guarantees `Low <= min(Open, Close) <= max(Open, Close) <= High` by construction, reinforced by `_cohere_log_return_predictions` from `daily_ohlc_forecast.py`.

### 3. Dual-Head Ensembles & Purged OOF Calibration
- **Regressors:** Blend of `HistGradientBoostingRegressor` (`squared_error`) and `Ridge` (`SimpleImputer(median, add_indicator=True, keep_empty_features=True)` + `StandardScaler`).
- **Direction Classifier:** Blend of `HistGradientBoostingClassifier` and `LogisticRegression` weighted by standardized return magnitude.
- **Purged expanding OOF calibration (`n_sessions + 1` purge gap):**
  - Per-horizon slope shrinkage (`fit_horizon_shrinkage` interpolated in `log(h)` at knots `1, 2, 4, 7`)
  - 2-input logistic stacker combining `logit(p_cls)` and shrunk `z_close_hat` (`fit_direction_stacker`)
  - Bounded Platt calibration (`[0.02, 0.98]`, `fit_platt_calibration`) producing calibrated `probability_up` per day `h = 1..7`.

## Entry Points
- **Single-symbol on-demand:** `forecast_7day_ohlc(...)` (wired into `app.py` `_cached_7day_ohlc_forecast` for `Delivery · 7 sessions` and `Paper Trading (DELIVERY)`, with fallback to `daily_ohlc_forecast.forecast_next_sessions`).
- **Pooled cross-sectional offline training & inference:** `train_pooled_7day_ohlc_bundle(...)` and `forecast_with_pooled_7day_bundle(...)`.
