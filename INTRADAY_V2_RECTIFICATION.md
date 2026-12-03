# Intraday model: audit and v2 rectification (to-close and per-slot forecasts)

"Predict each 5-minute slot to the end of the session" has two readings, and both are built:

* **A. Each slot forecasts the 15:30 close.** Standing at slot s, where will the close be. This is the original table, and it is what elapsed rows show.
* **B. A separate forecast for each future slot.** Standing now, what will the price be at 13:05, 13:10 ... 15:30. This is what future rows show. It was the requested reading.

Nothing here changes scheduler timings, the champion contract, or the live champion until a v2 candidate passes its gate.

## 1. What the audit found

Evidence labels: **export** = measured in `2026-12-01T09-15_export.csv` (76 slots, snapshot about 14:45 IST), **code** = read in the repo, **synthetic** = observed on generated data, **inferred** = consistent with both but not proven.

| # | Finding | Evidence |
|---|---------|----------|
| 1 | Horizon is off the 5-minute grid in 57 of 59 predicted rows (56 by one minute, one by two). The model's own `minutes_to_close` feature is on the grid. The stored horizon was measured from the quote's observation time instead of the decision bar. | export + code |
| 2 | All 59 P(up) values are below 50% (42.62 to 48.44). 34 rows pair it with a negative expected return, 17 with a positive one, 8 with zero. The label is `future_return > 0`, so an unchanged close counts as DOWN, and a symmetric rule (BUY at p >= t, SELL at p <= 1 - t) leans toward SELL. The size of the flat share on real data was not measured. | export + code, size inferred |
| 3 | P(up) takes only 24 distinct values in 59 rows and one value (44.4636) appears 9 times: a step-function (isotonic) calibrator on a weak signal. That the file came from the champion is inferred from the first prediction at 09:35 (warmup of 3 bars). | export + code, source inferred |
| 4 | Expected return only spans -0.16% to +0.09%, so Target close is almost the current price. The return regressor used absolute-error loss on raw returns (median-seeking) with no volatility scaling. | export + code |
| 5 | 09:15 to 09:30 are blank (WARMING_HISTORY). 14:30, 14:35 and 14:40 had a price but no prediction: the writer was at least 15 minutes behind at export. Whether that is the writer or the display could not be determined. | export |
| 6 | Factors in the repo that the to-close model never reads: F&O ATM IV and IV change (dropped by the capture's context builder, which kept 5 keys), global cues, scored news, delivery share, previous-day high and low, opening range, first-30-minute return, volume profile, weekday. | code |
| 7 | Target close is the live quote at observation time times (1 + expected return), but the expected return was measured from the closed bar's price. Up to about a minute of drift between them. Not changed. | code |
| 8 | The existing future-slot forecaster (`intraday_slot_forecast.py`) trains inside each call on one symbol's last 60 sessions or fewer, with no walk-forward validation, calibration or gate. Its future rows all display the same carried predicted close; the price it computes for each slot (`projected_slot_price`) is stored but never shown. In one synthetic call it returned P(up) of 11% to 14% and a SELL at 15:30 with expected return exactly 0.0. | code + synthetic |

## 2. What changed

| File | Change |
|------|--------|
| `features_5m.py` | Allows a first-bar decision row when `warmup=0` (one line). v1 behaviour for warmup >= 1 is unchanged. |
| `features_5m_v2.py` (new) | 14 extra price-structure factors, daily context join (`ctx_*`), 09:15 open row, serving-side `open_features_from_history`, horizon features, per-session price grid, horizon training table. v1 columns come from the same v1 code. |
| `pretrain_pipeline.py` | `--feature-set v2`, `--target-mode zscore`, `--drop-flat`, `--include-open`, `--context-parquet`, `--context-include`, `--ab`, `--horizon-model`, `--horizons-per-row`. z-score return head, stacker tying P(up) to the expected return, smooth bounded Platt calibration for v2 (isotonic is also clipped to 2% to 98%), per-horizon return shrinkage fitted on out-of-fold predictions. Defaults still produce a v1 candidate. |
| `champion_model_api.py` | Serves the features the bundle declares; `predict_open` for the 09:15 slot. |
| `all_nse_minute_prediction_capture.py` | Horizon measured from the decision bar; every numeric column of the F&O row passes through; optional merge of the daily context table (only when the bundle uses `ctx_*`; failure leaves them NaN). |
| `retrain_to_close_job.py` | `--v2` switch (to-close candidate only). |
| `daily_context.py`, `build_daily_context.py` (new) | Context table format, point-in-time lookup, global-cue builder. |
| `slot_curve.py` (new) | One forecast per remaining slot from a multi-horizon bundle; the close step is left unsmoothed so the curve and the close forecast agree. |
| `session_table_v2.py`, `build_session_table.py` (new) | The full 09:15 to 15:30 table in the export's exact format. |
| `scripts/` (new) | `intraday_v2_synthetic_check.py` (to-close), `intraday_slot_ab.py` (old vs new per-slot forecasts, resumable). |

How the per-slot model works: each decision row (stock, time) is paired with several later slots, always including the close, and trained on the return to that slot divided by its one-sigma move (realised volatility blended with yesterday's range, scaled by the square root of the steps ahead). One model therefore serves every horizon. A per-horizon shrinkage, measured out of fold, pulls the forecast toward zero where a horizon carries no usable signal.

Table rows:

| Rows | Status | Meaning |
|------|--------|---------|
| 09:15 | `OPEN_PRIOR` | uses only what is known before the first bar closes |
| 09:20 to 15:25 elapsed | `PREDICTED` (stored live row) or `REPLAYED` | reading A: close forecast from that slot |
| after now, including 15:30 | `FORECAST +45m · 14:30` | reading B: Target close is the predicted price of that slot's candle; Exp. return and P(up) are measured from the latest closed bar |
| fallback for to-close-only bundles | `PROJECTED` | the latest close forecast carried with time-scaled values |

Horizon is always the exact grid value (375, 370 ... 0). Signals are forced to HOLD when the bundle failed its gate, and the status says so. A 5-minute expected move is far below any round-trip cost, so short slots will read HOLD even for a passing bundle.

## 3. How to run

```
# to-close v2 candidate through the existing job (reports the v1 baseline on the same rows)
python retrain_to_close_job.py --v2 <your usual arguments>

# per-slot (multi-horizon) candidate: a separate artifact, trained with the pipeline directly
python pretrain_pipeline.py <usual inputs> --feature-set v2 --target-mode zscore --drop-flat --include-open \
    --horizon-model --warmup-bars 0 --out out_horizon

# optional: global-cue context table, then upload to production_data/nse_official/context/daily_context.parquet
python build_daily_context.py --start 2024-06-01 --end 2026-12-02 --out daily_context.parquet

# the full table for one symbol and day
python build_session_table.py --bundle out_horizon/candidate_bundle.joblib --symbol XYZ --date 2026-12-01 --now 14:45 \
    --bars-parquet bars_5m.parquet --market-parquet nifty_5m.parquet --fno-parquet fno.parquet --out table.csv
```

Read `training_report.json`. For the per-slot bundle: `result.holdout_auc_by_horizon`, `result.holdout_calibration_by_horizon`, `result.holdout_return_ic`, `result.verdict` and `result.forecast_verdict`.

Two gates, two jobs. For a per-slot bundle, `forecast_verdict` decides whether the bundle is promoted and its forecasts are shown: finite outputs, no worse than forecasting "no change" (`result.holdout_zscore_r2` >= -0.01), and holdout AUC not significantly below chance. `verdict` is the net-of-cost trading gate and only controls BUY/SELL: a promoted bundle with a FAIL trading verdict shows every signal as HOLD. A to-close bundle is still promoted on the trading verdict alone. (An earlier version of this section said "promote only on PASS" for the per-slot bundle. That was wrong: it kept bundles that forecast fairly but could not clear costs out of the champion folder, so the dashboard had nothing to load and fell back to carried rows.)

When the dashboard cannot load a horizon bundle, carried rows now say why in the Status column, for example `LATEST · 12:05 IST · NO_INDEPENDENT_FORECAST: champion.json missing`.

## 4. What was verified

* 28 new tests (`tests/test_intraday_v2.py` 21, `tests/test_intraday_horizon.py` 7): features unchanged by future bars, training row equals the serving-window row, v1 columns identical, open-row parity (training, replay, `predict_open`), context availability rules, z-score scaling, stacker, calibration, horizon labels against raw bars, curve smoothing, table format and statuses, coherence of the last elapsed close forecast with the 15:30 row, replay causality.
* Horizon labels: 400 of 400 sampled rows match the raw bars. Serving path against the training-table path: max difference 1.2e-10.
* Synthetic to-close check (200 sessions, 16 symbols, pooled holdout):

| World | v1 features, sign | v2 features, sign | v2 features, z-score |
|-------|------------------|-------------------|----------------------|
| Strong effect | AUC 0.684, IC 0.399 | 0.721, 0.471 | 0.724 (z score), 0.467 |
| Default effect | 0.544, 0.088 | 0.563, 0.134 | 0.574 (z score), 0.141 |
| No effect | 0.478, -0.061 | 0.478, -0.024 | 0.476 (z score), -0.047 |

* Synthetic per-slot comparison, old forecaster vs new (`scripts/intraday_slot_ab.py`): 8 symbols, 10 unseen days, anchors at 10:30 and 12:30, 160 anchors and 7,680 slot forecasts. IC = rank correlation of forecast and realised return from the anchor price; R2 is against a zero forecast.

| Strong planted effect | old IC | new IC | old R2 | new R2 |
|-----------------------|--------|--------|--------|--------|
| all slots | 0.128 | 0.219 | 0.009 | 0.093 |
| 5 to 30 min ahead | -0.044 | -0.121 | -0.082 | -0.050 |
| 35 to 120 min ahead | 0.069 | 0.080 | -0.029 | -0.034 |
| over 120 min ahead | 0.167 | 0.324 | 0.021 | 0.130 |

  P(close above the anchor price): AUC 0.540 (old) vs 0.787 (new); Brier 0.292 vs 0.195; probability range 0.045 to 0.981 (old) vs 0.076 to 0.873 (new). With 160 clustered anchors an IC difference under about 0.08 is within noise, so the 5 to 30 minute gap is not evidence of harm, and neither model has skill there.

| Weak planted effect | old | new |
|---------------------|-----|-----|
| IC, all slots | 0.004 | 0.010 |
| R2, all slots | -0.055 | -0.000 |
| close P(up) AUC / Brier | 0.483 / 0.320 | 0.494 / 0.251 |
| close P(up) range | 0.024 to 0.966 | 0.477 to 0.515 |

  Where nothing can be learned, neither has skill; the old model is overconfident, the new one shrinks to about no call.
* Existing suite before the per-slot work: 832 passed, 3 failed, and the same 3 fail on untouched `main` (`test_directional_context` x2, `test_multi_model_engine` x1). After the per-slot work the full suite gives 839 passed with those same 3 deselected.

## 5. What was NOT verified or not done

* Accuracy on real NSE data. There was no access to the Drive history, so no real retrain or backtest was run. Every accuracy figure above is synthetic and speaks to mechanics only.
* The live capture and dashboard still use the old forecaster for future slots. `slot_curve.py` and `build_session_table.py` are the new path; wiring them into the Cloud Run worker and the Streamlit table is not done.
* The per-slot bundle is a separate artifact. `retrain_to_close_job.py --v2` does not train it, and no nightly promotion into the Drive champion store exists for it.
* The 09:15 slot in the live capture: `predict_open` exists and is tested, but the capture still labels 09:15 to 09:30 as warming. The table builder fills them.
* `build_daily_context.py` fetching real global series (needs yfinance and network). News and delivery factors: the context format accepts them, but no builder was written because their daily schemas were not read.
* Tick-size flats: `--drop-flat` removes exact-unchanged rows; the share it removes on real symbols is unknown until a real report is read.
