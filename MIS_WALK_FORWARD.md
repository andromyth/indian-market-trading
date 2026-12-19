# Liquid MIS candidate replay

Run this research job offline against a read-only mirror. It has no broker client, Drive writes, registry updates or promotion step. Use Python 3.12 with the optional research dependencies. Supply a new output directory outside the checkout.

```bash
python -m pip install -r requirements-mis.txt pytest
python -m pytest -q
python mis_walk_forward.py --drive-root /mnt/Indian_Market_Research --out /tmp/mis-evaluation
```

## Data and time

The builder reads the existing symbol archives, daily F&O and merged NIFTY benchmark in the native archive layout. Keep the original NIFTY 50 and INDIA VIX 5-minute CSVs under `Kaggle_5m_Equity_Source` with their original filenames. The CSV timestamps are bar starts. Index Opens are aligned to wall-clock fills only after checking overlapping Close stamps. No Close, proxy or forward fill replaces a missing Open. VIX uses the last completed candle and the 09:15 session Open.

Prices use completed five-minute candles in IST. A 09:30 decision enters at the Open of the candle ending 09:35. The decision cutoff is strictly before 14:45. Exit uses the 15:10 Open of the candle ending 15:15. The rolling runner rejects an earlier fallback. The separate historical trainer retains its fallback diagnostic and fails the verdict on any such fill.

Keep the PIT universe thresholds at INR 25 crore average daily turnover over 20 sessions, INR 100 prior close, at most 2% zero-volume bars and prior F&O availability. Apply the effective pre-open roster where supplied. F&O availability alone is a research proxy and cannot authorize live MIS eligibility.

## Locked comparisons

Fit expanding windows every 20 NSE sessions. The last block is shorter. Training labels must mature before the first scored session. The first 60 scored sessions span February 4 through May 6, 2026. The next 150 span May 7 through December 11. The latter period is a prequential replay of historical holdout dates. Previously scored, matured sessions can enter later fits. The frozen candidate is separate. Never choose thresholds, models or new features from these results. Use a new forward period for subsequent decisions.

Each symbol-session has equal total training weight. The arms use fixed LightGBM settings with training-only bins. The primary is A_unit. Predictions can still be scored against real stock returns during gaps in benchmark labels. Inspect each arm's last usable training date in folds.json. Incomplete benchmark coverage and delayed updates block the primary verdict.

| Arm | Model or policy |
| --- | --- |
| binary35 and directional | Regress the signed 35 bps hurdle indicator. Compare paired ranks with taking the sign at each extreme. These are rolling controls. Use the historical trainer for the separate move and direction classifier. |
| A_raw, A_unit, A_beta | Huber loss on raw, unit-NIFTY excess and prior 20-session beta-adjusted returns, in percentage points. |
| B_scaled, B_rank | Huber on return divided by ATR12, or LambdaRank on within-slot return quintiles. Warm-up uses the preceding session's trailing mean bar range divided by price. |
| B_meta | Use B_scaled scores and the preceding block's out-of-fold predictions for separate logistic barrier filters. Require both probabilities at least 0.50 for clearing 35 bps. Profit is two risk units, stop is one, with adverse gaps and stop-first ambiguity. Exits can unbalance a pair. |
| C_slots | Train and score A_unit only at 09:30, 09:45, 10:15, 11:30 and 13:15. These are decision opportunities. A full book prevents later fills. |
| D_breadth | A_unit plus contemporaneous positive-return breadth and mean session return. Require breadth between 10% and 90%. |
| D_matched, D_vix | Use identical observed VIX availability and at most 10% absolute session change. Only D_vix includes level and change in training. Missing VIX means abstain. |
| null | Reassign A_unit training labels within session and slot with a seeded stock ordering. Test labels remain intact. Read the arm name as a literal string when loading CSV. |

Choose one pair per qualified slot, highest and lowest score among unheld stocks, with deterministic symbol tie breaks. Reserve up to two pairs at 25% fixed notional per leg. No duplicate symbol or capacity recycling before session end. No outcome enters selection. The directional control can have unequal side exposure. The historical threshold option uses one prespecified validation quantile per side. No grid search runs.

## Outputs and interpretation

- input_manifest.json records hashes, settings, versions, prefix checks and future-mutation checks. The mutation test erases future observations and all unseen labels for the test day and verifies unchanged earlier features, scores and positions.
- scores_*.parquet and trades.parquet retain decisions and outcomes. Keep all run artifacts private. coverage.csv counts valid observations per day. An empty result means insufficient observations.
- summary.csv and monthly.csv show per-leg gross returns, net returns, BUY and SELL results, session-clustered t statistics and maximum drawdowns at 15, 20, 30 and 35 bps round trip. Fixed charges represent all-in scenarios, with no additional order-book fill model. Drawdown is measured in portfolio bps from daily cumulative fixed-notional P&L including initial zero. Monthly drawdowns restart each period. May is split at the evaluation boundary. Top-ten share is based on leg counts.
- daily_ic.csv, feature_ic.csv and decomposition.csv use average tied Spearman ranks across at least five stocks per timestamp, then equal slot and session weights. A common index subtraction preserves within-slot ranks on identical observations. The short-horizon columns test the same session score against different labels. They do not evaluate separately trained short models. Constant cross-sections have undefined IC.
- verdict.json includes 4,096 synchronized whole-session sign flips per cost and a one-sided max-t family correction. This diagnostic assumes sign symmetry. The deflated Sharpe diagnostic uses the observed dispersion of daily strategy Sharpes and the number of estimable arms excluding the null. It is approximate for correlated variants. The 35 bps gate remains binding. Research outputs always have live approval disabled.

## Serving

Both worker persistence paths apply a final guard after calibration. Existing close, fallback and short forecasts remain visible as advice. Short independent dashboard horizons through 30 minutes cannot inherit the close-model gate.

No research directory is scanned for approval. A future release would require a separately approved local `approved_liquid_mis/verdict.json` under the worker root and an `eligibility_YYYY-MM-DD.json` keyed by stock symbol. The gate verifies release checks, model and feature hashes, exact MIS timing, a dated pre-open liquidity and F&O record, explicit MIS and surveillance flags, and fresh news known by decision time. Any missing evidence yields HOLD or preserves ABSTAIN. No current legacy producer supplies the required session-exit release.

## Recover index execution prices without overwriting the context archive

The merged historical close-only parquet remains the reference for market features.
The execution benchmark is a separate, versioned input. Download original minute
candles from an authorized source; the recovery command accepts OHLC rows with
`Timestamp` (start-of-minute IST), `Open`, `High`, `Low`, and `Close`.
Pin the source revision and do not use a reconstructed Open.

```bash
python nifty_execution_archive.py \
  --reference /mnt/Indian_Market_Research/production_data/nse_official/intraday_seed/olo_5m_archive/symbols/symbol=__NIFTY50__/nifty50_5m_merged_close_only.parquet \
  --minute-csv /mnt/source/1min/2026/*.csv \
  --source-revision PINNED_SOURCE_REVISION \
  --through 2026-12-11 --out /tmp/nifty-execution-v1
python mis_walk_forward.py --drive-root /mnt/Indian_Market_Research \
  --execution-benchmark /tmp/nifty-execution-v1/nifty50_5m_execution_ohlc.parquet \
  --out /tmp/mis-evaluation-recovered
```

Use the actual reference path if the archive is nested differently. New OHLC bars
require all five minute candles, exact alignment with at least 30 independent
reference Closes, per-session 99th-percentile discrepancy no greater than 2 bps,
maximum discrepancy no greater than 10 bps, and no gaps through the 15:10 Open
exit. Keep `provenance.json` next to the recovered parquet and retain the original
close-only archive. The builder independently validates the sidecar and replaces
only sessions missing genuine benchmark Opens, preserving already complete
execution sessions. This is a retrospective label/data-quality repair. It does
not change features, predeclared policy, or the existing end-of-day cutoff.
The trainer also accepts `--execution-benchmark`. No daily sync or live registry
automatically consumes the sidecar. Re-run recovery in a new directory when
additional genuine source months become available.

## Secondary horizon diagnostic

```bash
python swing_horizon_research.py --cash /mnt/cash_identity_preserved.parquet \
  --delivery /mnt/delivery_history.parquet --actions /mnt/corporate_actions.parquet \
  --out /tmp/swing-horizon-v1
```

This separate fixed 70/30 delivery MA10 / trailing 60-session total-return rank
diagnostic takes the top 50 eligible EQ securities at the next exact session
Open and measures one-, three-, five- and seven-session holds, with non-overlapping
cohorts in each phase and 20/35/50/75 bps round-trip scenarios. It joins by
contemporaneous symbol/date for delivery and exact ISIN for price continuity.
Historical NSE CM calendar exceptions are checked against the cash and delivery
archives; missing sessions abort. Unresolved corporate actions, missing exact
exit observations, and full-day locked entry/exit observations remain missing,
not assumed to be filled. Outputs disclose coverage and conditional P&L.
Date-level delivery publication timing is unverified; availability before the next
session Open is an assumption. This is not a reproduction of the production
allocation or an untouched validation set. No horizon or rule is automatically
chosen, and all results remain research-only.
