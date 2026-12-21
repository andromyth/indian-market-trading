# Net-return diagnostics — frozen archive comparison

The successful 18 Dec 2026 pooled run read all 500 sources and all 230 VIX
dates, but generated 45,661 qualifying candidate rows and no accepted
pooled group across 150 evaluation dates. The original 17-trade symbol
baseline matched (−₹135.36 at 10 bps; +₹67.87 at 5 bps). Zero pooled trades
is abstention, not demonstrated profit. The raw 09:30–10:30 / 10-minute cell
made ₹2,699.52 from just 11 settled trades; this is exploratory, not a
validated time recommendation.

The Ridge forecasts already rank predicted signed return magnitude minus
estimated ProZero charges and 10 bps round-trip slippage. They also require
the probability head to agree with the predicted return sign. Rather than
pretend that ranking by estimated net is a new model, ablate just that
agreement condition. Fit once per decision horizon and opening/bar recipe;
both variants keep positive predicted net bps and integer-share sizing.

## Fixed comparison (no parameter search)

Use the archived session and hashes from the existing pooled report. Compare
both the symbol-specific and pooled baselines against:

- raw agreement and raw net-only: first qualifying decision from 09:15;
  within that decision, highest predicted net bps across symbols and horizons;
- pooled net-only: same original pooled evidence gates, with net-only
  candidate history/calibration (no reused agreement-only calibration);
- morning agreement and morning net-only: same raw rules limited to
  09:30–10:30, a separately identified exploratory window, not a new holdout.

Reproduce both baseline cohorts exactly (May 14–Aug 7 and Aug 10–Dec 18
2026 for the frozen report). Display the five 30-session blocks, 5/10 bps,
trades/wins/net/drawdown/rejected/unresolved and morning independent holds.
Do not sum independent cells. For each policy the single ₹25,000 account
uses one position and only one rotation into a different name after a
profitable exit. Entry lag and 14:35/15:10 cutoffs unchanged. Rejected
entries remain cash, unresolved results remain unknown.

Calibration diagnostics report overlapping reasons per group × prior-session
cutoff in ordered stages: minimum dates, settled symbol-days, distinct
symbols, first-leader fills and missing/unresolved group outcomes; then
parent validity; then positive lower bound, shrunk mean and first-leader
mean. Counts reflect how often a gate was encountered, not independent
observations. Latest prior-window evidence is included separately.
Diagnostic collection does not alter the qualification rules.

## Execution

Manually dispatch **Intraday net-return diagnostics (Drive only)** from main.
Uses the existing pooled/latest.json as anchor; never silently moves the
evaluation dates. Source or baseline mismatch is explicit and disqualifies
comparability. Publishes only immutable and latest artifacts in
production_data/intraday_selection/net_diagnostics/. In Streamlit choose
**Net-return diagnostics**. No schedules, Cloud Run, live predictions,
broker integrations or live watchlists change. All publications are NO_TRADE
regardless of historical performance.

For any encouraging result, freeze the exact recipe and evaluate the next
unseen archived trading sessions automatically rather than requiring manual
paper trading. The present history is not an independent future holdout.
