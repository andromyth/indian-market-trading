# Daily stock / time research selector

The original 11:30 benchmark and independent 30-session archive report are unchanged.
The mobile-friendly View selector exposes the new report separately, including when
production forecasts are blocked. It does not change production signals or submit orders.

## Timing and data

- 09:15 IST first decision, next eligible decision every five minutes through 14:35.
- For 09:15 only, the first complete native bar's **Open** is the retrospective opening-price
  proxy. The later high, low, close, volume and completeness do not determine that decision.
  For 09:20 onward use only completed-bar prefixes.
- Holding periods: 5/10/15/20/25/30/60 minutes, entry at the next five-minute close proxy.
  Exclude exits later than 15:10. Fixed ₹25,000 capital, integer shares sized at decision,
  reject over-capital entries, estimated ProZero charges and 5/10 bps round-trip slippage.
  One position at a time, at most one rotation to another symbol after a positive net exit.
- Prior complete 20-session ADTV >= ₹25 crore, decision price >= ₹100. Fixed Ridge models
  for each horizon and opening/completed-bar recipe trained only on preceding 30 sessions;
  target = delayed entry-to-exit return. 30 prior out-of-sample sessions populate
  exact symbol/side/window/horizon/model-recipe calibration. No same-session settlement
  or future feature can enter a decision. All cost-positive direction-consistent candidates
  contribute calibration rather than the original top-five only.
- India VIX artifact: `VIX_RESEARCH_20261220/vix_eod_features.parquet`. Exact preceding NSE
  session, available before decision date; no same-day closing VIX, no forward fill.
  Missing data encoded separately and imputed with the prior training median. Missing
  target-session VIX blocks the conditional list. Refresh this external file as newer VIX history becomes
  available; the selector neither downloads from NSE nor implies current VIX availability.

## Evaluation and publication

Evaluate 90 sessions (170 input dates including ADTV, training and calibration warm-up).
Gate research watchlist on all 500 archive symbols, opening eligibility every evaluation
day, latest candidate availability and three consecutive 30-session blocks each with
at least 10 simulated trades, net positive at 10 bps, zero unresolved, plus positive
prior profile evidence. These are predeclared research checks rather than a guarantee
of profitability; the archive and current roster may have revision/survivorship bias.
The evaluation overlaps prior research; not a new untouched holdout.

GitHub Actions **Intraday selection archive research (Drive only)** runs at 20:30 IST
on weekdays, then publishes a separate checksummed dated report and
`production_data/intraday_selection/horizon_research/latest.json` (under the existing
selection audit root, not the active model or live selection paths). Same-session reports
are reused in scheduled runs; manual workflow dispatch refreshes them. No Cloud Run jobs.

The read-only dashboard shows historical symbol-level cell P&L (separate accounts:
never sum cells), actual one-account rotation, data coverage, and conditional profiles
only when the gate passes and the report targets the correct session. Starting at 09:15,
the current-slot comparison requires a fresh production manifest, exact roster and
session; matches direction only. Opening profiles can match the 09:15 slot only, bar
profiles can match later slots. The new horizon Ridge models are **not** served live.
All output stays NO_TRADE; neither archive prices nor direction agreement authorizes any
order, and broker eligibility and fills are unverified.

## Local validation

52 roster-matched native archive symbol files through 18 Dec 2026, 170 input sessions
with 170 preceding VIX values, 90 evaluated sessions: 13 calibrated rotation trades,
8 wins, +₹109.69 net at 10 bps (drawdown ₹369.84); +₹267.96 at 5 bps.
First and second 30-session blocks had zero trades; third had 13. The gate failed.
09:15 generated 8,154 candidate/horizon rows across 82 of the 90 dates. This subset
cannot qualify the 500-name policy. No full-universe horizon replay has yet been run.

Run unit and integration tests:
`python -m pytest -q tests/test_intraday_selection.py tests/test_intraday_selection_history_backfill.py tests/test_intraday_selection_research.py tests/test_intraday_selection_horizon.py`.
