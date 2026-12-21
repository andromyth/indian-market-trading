# Pooled regime calibration — isolated archive experiment

## Why

The frozen 500-symbol, 90-session horizon report through 18 December 2026
found one historical individual symbol profile and no qualified policy.
At 10 bps round-trip slippage the calibrated rotation settled 17 trades,
9 wins, −₹135.36 net and ₹854.21 drawdown; the 30-session blocks
were ₹0 (0 trades), +₹164.90 (12), −₹300.26 (5).
The raw opening-window cells all lost money. Do not pick a winning time
cell after observing these results.

The exact-symbol rule already shrank its mean toward a pool, but required
its own positive confidence bound and 10 prior distinct dates. Group-level
evidence is a different, fixed research rule, not a change to the live model.

## Predeclared design

- Same archived OHLCV, current roster, order-size and 25 crore prior ADTV floor,
  ₹25,000 account, integer shares, SBI ProZero cost estimate, 5 and 10 bps
  round-trip slippage, decision 09:15–14:35, next completed-bar close as
  delayed entry, 5/10/15/20/25/30/60 minute holds, no exit after 15:10,
  no overlapping positions, one different-symbol rotation only after a
  positive net first exit. 09:15 opening price is an archive proxy.
- Same fixed Ridge forecasts and candidates as horizon v1; no retraining
  or modification of serving predictions.
- Group liquid names by window, side, actual holding period, opening/bar
  model recipe and exact preceding-session VIX regime (fixed bands <15,
  15–<20, >=20). No missing/stale VIX group or fallback to another regime.
- On each past day retain the first candidate for each symbol and group.
  A rejected entry earns zero, not a second attempt. An unresolved price
  invalidates group evidence; a parent with unresolved evidence cannot be
  used for shrinkage. Equal weight per day to avoid treating many correlated
  names or overlapping bars as independent samples.
- Use only the preceding 30 out-of-sample calendar trading sessions.
  Require at least 12 evidence dates, 60 settled symbol-days, 8 distinct
  symbols, 10 settled first leaders, positive daily mean minus
  1.96 standard errors, positive mean realized first-leader net, and
  positive group estimate shrunk toward its horizon/window/side/model
  parent across VIX regimes (20 prior pseudo-days). No regime fallback.
  Rank current causal candidates by the accepted group estimate and
  existing forecast rank. The day-level uncertainty is descriptive, not
  adjusted for multiplicity or serial dependence.
- Compare symbol-specific vs pooled calibration on **identical** forecasts
  and execution assumptions. Earlier 60 evaluation sessions and recent
  90 are disjoint. For Dec 18 the blocks run May 14–Aug 7 and Aug 10–Dec 18.
  230 input sessions include 80 warm-up days. The frozen recent report is
  compared byte-source-wise and rotation-metric-wise when source hashes
  and session match; changed/revised data are explicitly identified.
- Positive net at 10 bps, >=10 settled trades and zero unresolved per
  each of five consecutive 30-session blocks; both cohorts must improve
  over the original symbol policy; full 500-source coverage, usable
  opening observations and VIX across all evaluation days. A successful
  retrospective gate is **not** a live selection approval, because
  earlier historical data may also have been used in other research.

## Usage

Run **Intraday pooled regime calibration (Drive only)** manually after
merging. This workflow has no Cloud Run execution and is deliberately not
scheduled until results justify another experiment. It writes only
`production_data/intraday_selection/pooled_research/` (immutable dated
report and latest pointer); original benchmark, horizon research and live
predictions remain unchanged. The mobile Streamlit View menu includes
**Pooled calibration research** with cohort results, consistency blocks,
historical group and symbol evidence, independent time/hold cells and data
coverage. No live candidate list is published, even if the gate passes.
For a promising result, freeze the recipe and validate on future unseen
archived sessions automatically, without any manual paper trading.

## Verify locally

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m pytest -q \
  tests/test_intraday_selection_pooled.py tests/test_intraday_selection_horizon.py \
  tests/test_intraday_selection.py tests/test_intraday_selection_history_backfill.py \
  tests/test_intraday_selection_research.py
```

Full 500-symbol experiment has not run; do not infer results from the
previous 500-symbol baseline or a restricted sample.
