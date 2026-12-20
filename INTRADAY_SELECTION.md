# Intraday selection

Open **Terminal Mode → Selection** in the existing Streamlit app. The view reads one verified Drive report. It never starts a model fit, opens a paper account, submits a broker order or changes the live serving policy. All lists are research only. The actionable state stays `NO_TRADE`, including when a watchlist is present.

## Nightly operation

The evening compilation workflow runs the selection job after successful compilation. Its existing concurrency group serializes scheduled and manual runs. A deduplicated fallback can retry a blocked report. Recovery runs skip publication. The job checks the NSE session calendar and refuses to publish a previous session's list after the target open. Calendar coverage depends on the dates maintained in `nse_trading_calendar.py`.

- The audit requires all 76 quote and 75 pre-close prediction files. It records one row per slot per roster symbol. Missing, stale, chained, wrong-target, untrained and late inputs are excluded. Drive modification times proxy availability and collector timestamps proxy observation time. A delayed or rewritten file can therefore be conservatively excluded. Unknown model dates and versions more than 30 calendar days old are excluded.
- The initial run checks up to 29 consecutive earlier sessions. It checks file inventory and reads just the four relevant snapshots and one decision forecast for each. It stops at a gap. Only subsequently frozen lists get next-session performance results. A missed session starts a new contiguous window.
- Under `production_data/intraday_selection/YYYY/MM/DD`, a source metadata hash identifies the audited parquet. The dated report references a checksum-verified 30-session history. Verified reports are frozen. Retries can repair a blocked date before the next open. The UI checks the date, policy, roster and target of `latest.json`. A blocked report is a data warning. Storage and readback failures fail the job.
- Run `python -m pytest -q tests/test_intraday_selection.py tests/test_market_session_guard.py tests/test_prediction_universe.py` locally. Running `python intraday_selection_audit.py` with configured Drive credentials publishes data. Use the scheduled workflow as the single writer.

## Research protocol

The 15:30 forecast is scored against the 15:30 quote for Brier score and hourly reliability. The economic experiment separately tests a fixed 11:30 signal with 11:35 and 15:10 snapshot prices. This is a new fixed-clock test. It does not reproduce the earlier dynamic MIS rotation or use the rejected historical winner list.

1. Require a price from ₹100 to the ₹25,000 cash limit less a 0.2% reserve. Use cumulative volume times current price of at least ₹25 crore as an intraday liquidity proxy. Require probability direction and expected return to agree. A neutral forecast is skipped. Use one whole-share position without leverage, at most once per session.
2. Estimate net rupees from the prior ProZero research assumptions. Subtract 0.025% of sell value, 0.003% of buy value, and 1.18 times (0.00317% of combined value plus ₹0.02), then 5 or 10 bps of entry value. Subscription, forced exit, rounding and actual fills are unverified. Missing outcomes stay unresolved.
3. Within each exact model version, side and five-percentage-point probability band, shrink the symbol mean at 10 bps toward the pooled mean with 20 prior observations. Require complete outcomes for that symbol, version and side, at least ten qualifying dates in 30 sessions, a positive score and a positive lower descriptive bound (mean minus 1.96 standard errors). Weight mean estimates by qualifying date frequency. Keep up to five unique names with current coverage. These exploratory bounds do not correct for selection, dependence or multiple comparisons.
4. The next session must independently produce a matching symbol, direction and version. Simulate the first match and compare with pooled scores, a deterministic random list matching list length and side counts, and the strongest absolute expected return among eligible intraday names. Missing trade outcomes suppress performance totals. Cash has zero return. The report keeps up to 250 evaluation sessions.

This is a current-roster sensitivity study. Historical MIS permissions, fills and full point-in-time membership are unverified. The previous ₹1,408.37 historical reference and rejected −₹960.10 comparison use different universes or rules. Neither is a profit estimate for this policy.
