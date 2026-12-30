# Swing V3.1-I Guard

The 08:30 IST workflow publishes a provisional list after checking the news. The 09:17 IST run requests the union of the leading 60 base scores, 60 defensive scores and 20 diversified picks. It reruns selection on verified opens, including any additional quotes received from NSE. Missing opens, existing news vetoes, circuits, unresolved corporate actions and gaps at or outside −4% and +6% stay excluded. The publisher stops if it cannot fill the requested list. No order is submitted.

## What changes

The two 64-feature XGBoost models and the independent 5/7/10-session price and Dhan estimates stay in place. The EOD rebuild still records base forecasts. The morning publisher computes one selector decision from the adjusted history ending on the previous trading day. Streamlit reads the published order. The expanded stock row shows sector and model weight.

- **G** adjusts the base blend for a 36-feature boosted model, downside volatility, range, liquidity and previous G membership. It assigns 5% per stock.
- **H** diversifies the top 200 eligible base scores using 40 sessions of downside correlation. Trailing sector strength influences weights. Each name is capped at 8% and each sector at 15%. Any unallocated balance stays in cash.
- Both allow up to four names per sector. Unmapped symbols share the Unknown group.
- **I** fits a ridge regression to the difference between H and G. It averages the three horizons, uses a 30 basis point research cost and penalizes each percentage point of 5% dips by 0.02 percentage points. These are selector training assumptions. The displayed Dhan calculations remain independent. Through 29 completed examples it uses G. Thereafter it switches to H above +0.10 percentage points and G below −0.10. Inside that band it keeps the previous learned choice.
- **Guard** uses G when fewer than 40% of liquid stocks with a full moving average are above their 20-session average. This override does not reset the learned choice.

## State and provenance

The first supported signal is 28 December 2026. Earlier replays retain legacy ranking. The version in the publication status is split into base model and selection version. Check `adaptive_decision` for breadth, model choice, reason, number of completed comparisons, latest exit and estimated H minus G advantage.

The bundled G trees in `g_model.json` provide the initial release and a fallback. Training used 321,323 examples through the 9 December signal, with the last exit on 24 December. G refreshes automatically. The sector mapping still requires a separate refresh. The I regression refits at scoring time. The sector mapping was derived from [M19](https://github.com/dopawire/nse-relative-strength/blob/e69013358697ad5bf84cf3c8d3c2627756b65089/nse_stock_master.csv), [M37](https://github.com/amanreddy77/RSdash/blob/ca2a39239140c318a905f7df961d28b0bfb7f702/pipeline/master.csv) and the [earlier sector file](https://github.com/SandeepMandhan/ekdost-nse-data/blob/main/meta/industry.csv).

`calibration.csv` contains reconstructed market indicators, learned choices and 152 paired outcomes through 30 December. `replay.csv` contains the ten pending pairs of simulated baskets. These are research outputs. The historical base model may have seen some replay dates, and the 40% safeguard was chosen after reviewing results. Replay agreement does not establish future returns.

Only the open-verified publisher writes `SWING_V3_1_I_STATE.json` alongside the existing Drive artifacts. The signal date is the unique key. Reruns ignore their own entry. Both portfolios must be complete for a paired label, including observed adjusted opens and lows. Outcomes become eligible at the tenth session exit. Missing state starts from research history. Back up this file before restoring a previous revision. A malformed download or newer state stops publication.

## G retraining and rollback

The **NSE Delivery production cycle** checks G after the dated rebuild succeeds on main. The separate CPU job counts distinct regular NSE sessions since the last fit, starting after 24 December 2026. Overnight retries for the same date do not advance the count. Every ten completed sessions, the job fits a candidate from the 48 historical panel shards for January through September 2026 and daily snapshots since October. It checks the official session inventory, delivery coverage and corporate actions. Only observed 5- and 10-session returns from next-open entries train the model. The final 11 signal dates are excluded. The job verifies that exported trees reproduce fitted predictions.

Each candidate waits for ten subsequent signal sessions and their ten-session exits. The earliest review is 21 sessions after fitting. Other candidates can train while it waits. Review replays both G rankings on the same ten dates, starting each with empty prior membership. It uses archived base blends, historical opening gaps and sector caps. It does not reconstruct live news vetoes or missing opening quotes. This comparison measures ranking quality under historical execution assumptions.

Promotion requires **both** a higher mean net Top 20 return across 5 and 10 sessions after the 0.30 percentage point research cost and better average daily rank correlation of the G learner with the relative-return target. A tie, missing basket outcome or failed comparison leaves the incumbent active. Data or job failures do not rewrite the release. Check the job log for training cutoffs and comparisons, and the morning status field `adaptive_decision.g_training_exit` for the deployed training cutoff.

Drive keeps dated snapshots under `swing_v3_1_gpu/g_history/`. The job writes `SWING_V3_1_G_REGISTRY.json` last, including the active model, the previous model and pending candidates. To undo a promotion, run **NSE Delivery production cycle** on **main** with **Restore previous G model only and clear pending candidates** enabled. That run skips the production refresh and restores the previous model for subsequent scores. It does not republish an existing Top 20.

Run `python -m pytest -q tests/test_swing_g_retrain.py tests/test_swing_v3_1_i.py tests/test_delivery_swing_v3_1_serving.py tests/test_swing_action_selection.py tests/test_swing_absolute_forecast.py` from the project root.
