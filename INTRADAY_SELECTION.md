# Intraday selection

Open **Terminal Mode → Selection** in the existing Streamlit app. The default **Session timing** tab reads the evening report. During the next session it also checks the latest prediction manifest every minute while the page is open. It never starts a model fit, opens a paper account, submits a broker order or changes the live serving policy. All lists are research only. The actionable state stays `NO_TRADE`, including when a watchlist is present.

## Nightly operation

The evening compilation workflow runs the selection job after successful compilation. Its existing concurrency group serializes scheduled and manual runs. A deduplicated fallback can retry a blocked report. Recovery runs skip publication. The job checks the NSE session calendar and refuses to publish a previous session's list after the target open. Calendar coverage depends on the dates maintained in `nse_trading_calendar.py`.

- The audit requires all 76 quote and 75 pre-close prediction files. It records one row per slot per roster symbol. Missing, stale, chained, wrong-target, untrained and late inputs are excluded. Drive modification times proxy availability and collector timestamps proxy observation time. A delayed or rewritten file can therefore be conservatively excluded. Unknown model dates and versions more than 30 calendar days old are excluded.
- The 11:30 benchmark initially checks up to 29 consecutive earlier sessions. It checks file inventory and reads just the four relevant snapshots and one decision forecast for each. It stops at a gap. Only subsequently frozen lists get next-session performance results. A missed session starts a new contiguous window.
- Under `production_data/intraday_selection/YYYY/MM/DD`, a source metadata hash identifies the audited parquet. The dated report references a checksum-verified 30-session history. Verified reports are frozen. Retries can repair a blocked date before the next open. The UI checks the date, policy, roster and target of `latest.json`. A blocked report is a data warning. Storage and readback failures fail the job.
- Run `python -m pytest -q tests/test_intraday_selection.py tests/test_market_session_guard.py tests/test_prediction_universe.py` locally. Running `python intraday_selection_audit.py` with configured Drive credentials publishes data. Use the scheduled workflow as the single writer.

## Session timing

The existing worker adds `selection_research` to each current prediction manifest. This is a list of up to five research candidates calculated in memory. A ranking error leaves forecast persistence operational. The dashboard hides past or mismatched manifests. Each evening the audit independently reconstructs all decisions from the saved source files, even if nobody opened Streamlit. Deploy the updated worker for the current-slot display. The historical view works with the original snapshot and prediction formats.

| Decision window in IST | Input |
| --- | --- |
| 09:15–09:25 | Fresh quote relative to the provider's previous close. A rise tests BUY, a fall tests SELL. Require positive observed volume. |
| 09:30–10:25, 10:30–11:25, 11:30–12:55, 13:00–13:55, 14:00–14:35 | Eligible 15:30 forecasts with consistent return and probability direction. |
| 14:40–15:10 | Fills and exits only. No new decisions. |
| 15:15–15:30 | Quote and forecast audit only. |

- At each of 65 decision times, rank by absolute opening move or forecast return, then symbol. The minimum price is ₹100. Require cumulative volume times price to reach ₹25 crore scaled by the elapsed fraction of the 375-minute session. This is a research liquidity proxy. Opening ranks do not rely on model readiness. The opening gap can reflect corporate actions and stale previous closes.
- Size whole shares using 99.5% of ₹25,000 at the decision quote. Enter at the next five-minute observation. Reject an entry above 99.8% of capital. Hold for exactly 5, 10, 15, 20, 25, 30 or 60 minutes after entry. Only 449 slot and duration combinations fit before or at 15:10. Apply the same estimated charges as the benchmark. Missing quotes never trigger a substitute trade or a shorter hold.
- For each symbol, side, decision window, model version and duration, take the first ranked observation each day. Use up to 30 prior sessions with at least ten distinct qualifying dates and complete outcomes. Shrink 10-bps net returns toward their group's pooled mean with 20 prior observations. Require a positive estimate and a positive lower descriptive bound of mean minus 1.96 standard errors. The next-session list is conditional on renewed top-five membership and a matching version and direction. These are exploratory comparisons across many hypotheses.
- The raw and calibrated tables simulate one independent first attempt per cell per day. The calibrated table uses only the previous profile. The rotation simulation shares one ₹25,000 budget, takes the first qualifying decision ordered by estimated return, rank and shortest duration, and allows one further attempt in a different symbol after a net win. The two slippage scenarios are evaluated independently. A missing outcome suppresses totals. Summaries retain up to 150 consecutive sessions.
- The timing history is stored in a separate checksummed gzip file. On initial use, the job can reuse up to 29 complete consecutive audited daily partitions. Older panels without a previous close contribute only to later windows. Compact 11:30 history never seeds the timing experiment. Missing benchmark inputs in an otherwise complete panel suspend the benchmark independently. Late quote observations cannot settle forecasts. A checksum-verified archive repair containing an exact 15:30 bar may settle the historical forecast label only; its price is never used for live rankings or simulated fills. If all close labels fail, the timing study can still use timely pre-close forecasts with independent intraday exits. The benchmark and Brier score remain unavailable. Missing source files and days without any usable forecasts block the report.

## Fixed 11:30 benchmark

The 15:30 forecast is scored against the verified 15:30 quote or exact archived bar close (with source counts reported) for Brier score and hourly reliability. The economic experiment separately tests a fixed 11:30 signal with 11:35 and 15:10 snapshot prices. This is a new fixed-clock test. It does not reproduce the earlier dynamic MIS rotation or use the rejected historical winner list.

1. Require a price from ₹100 to the ₹25,000 cash limit less a 0.2% reserve. Use cumulative volume times current price of at least ₹25 crore as an intraday liquidity proxy. Require probability direction and expected return to agree. A neutral forecast is skipped. Use one whole-share position without leverage, at most once per session.
2. Estimate net rupees from the prior ProZero research assumptions. Subtract 0.025% of sell value, 0.003% of buy value, and 1.18 times (0.00317% of combined value plus ₹0.02), then 5 or 10 bps of entry value. Subscription, forced exit, rounding and actual fills are unverified. Missing outcomes stay unresolved.
3. Within each exact model version, side and five-percentage-point probability band, shrink the symbol mean at 10 bps toward the pooled mean with 20 prior observations. Require complete outcomes for that symbol, version and side, at least ten qualifying dates in 30 sessions, a positive score and a positive lower descriptive bound (mean minus 1.96 standard errors). Weight mean estimates by qualifying date frequency. Keep up to five unique names with current coverage. These exploratory bounds do not correct for selection, dependence or multiple comparisons.
4. The next session must independently produce a matching symbol, direction and version. Simulate the first match and compare with pooled scores, a deterministic random list matching list length and side counts, and the strongest absolute expected return among eligible intraday names. Missing trade outcomes suppress performance totals. Cash has zero return. The report keeps up to 250 evaluation sessions.

This is a current-roster sensitivity study. Historical MIS permissions, fills and full point-in-time membership are unverified. The previous ₹1,408.37 historical reference and rejected −₹960.10 comparison use different universes or rules. Neither is a profit estimate for this policy.

## Initial historical timing backfill (manual, Drive only)

Run the existing **[2/3] 6 PM IST — Compile ALL-NSE Drive predictions** workflow
with `mode=selection_history`. Only the historical research job runs; it neither
compiles new predictions nor starts a Cloud Run job or model training. The script
requires the current verified pre-open report and replays the 30 exchange dates in
chronological order. It considers all duplicate day folders without moving or
deleting anything; ambiguous same-slot files are excluded. Late/repaired decision
quotes and forecasts remain excluded. The opening period uses original quotes
only; subsequent windows require all scheduled decision-slot snapshot and
forecast files to be available on time. An incomplete window cannot substitute a
later signal. Missing fill/exit prices stay unresolved. Rotation is evaluated
only on dates with all decision windows complete.

The primary profile retains snapshot-only outcomes and the existing exact
model-version, minimum-date, and cost gates. The independently reconstructed
native OHLCV close-price sensitivity uses exact completed 5-minute bar times
with OHLCV checks, not forward fills. The native archive merges provider and live
bars without per-row provenance and is not proof of an executable fill; these
outcomes are never added to the primary calibration. Each date, exclusions,
source file fingerprints, coverage and the separate sensitivity results are
recorded in an immutable research JSON. The previous report is preserved.
Publication updates timing research within the same verified report
before the next open, under the existing pipeline concurrency group. An unavailable
or warming benchmark may be rebuilt from verified close labels and usable historical
dates; NO_TRADE and earlier evaluations are retained. The usable-date count cannot
regress during a replay. Existing qualified benchmarks are left unchanged. The checksum-verified timing state then
rolls into the next session's normal report. A non-publishing run can use
`python backfill_intraday_selection.py` with configured Drive credentials.

### Closing snapshot reliability and historical settlement

The 15:30 tick prioritizes universe capture over model prefetch, watchlist inference
and ledger hydration. The existing 15:32 finalizer may retry a missing close within
the configured slot grace, but must preserve a stored canonical close. After that
window, missing closes remain missing as live quotes. No new scheduler or retrain
job is required; deploying the worker change requires a separate reviewed release.

An archive repair is accepted as a closing **label only** when the unique canonical
manifest is stored, matches the exact 15:30 slot, roster size and row count, and its
SHA-256 matches the parquet bytes. Each eligible row needs the exact archive source,
timestamp basis, UTC/IST close stamp, PASS status and positive finite price.
Missing or ambiguous provenance remains unresolved. Replaying the existing 30
sessions in `selection_history` can repair an unavailable or warming benchmark and seed only
usable historical benchmark dates. It preserves the original report and maintains
the 30-session timing history separately. The coverage view reports exact model
version support and the maximum settled dates per profile; no model versions are
combined merely to reach the ten-date threshold.
