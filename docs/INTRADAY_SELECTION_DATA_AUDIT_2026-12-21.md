# Intraday selection audit — 18 December 2026 close

Research only; no signal, eligibility, forecast, fee or promotion threshold changes.
The audited replay is the 30-session report for 21 December with timing-state
SHA-256 `88dce5e7bd1b1335ff376a7683d56e0049e4cb4a9f89af27dc7f8f9eaa3a000f`.
No historical missing prices were substituted as executable quotes.

## Missing data

- 28,830/37,500 settled forecast rows, 8,520 NOT_PREDICTED,
  150 MISSING_PREDICTION. The 75 pre-close forecast slots are correct;
  15:30 is the separate 76th capture.
- At 11:30 there were 391 PREDICTED rows, 102 WARMING_HISTORY rows,
  five PREDICTED_UNTRAINED_SYMBOL rows and two absent prediction rows.
  Of the warming rows, 96 had NO_VALID_DECISION_BAR and six had
  NO_CLOSED_DECISION_BAR.
- Sampled merged OHLCV archive before 11:30: 3BBLACKBIO and ABAN first
  candle 09:25, AHLADA 09:35, ADL 11:00. ACEINTEG, AHLWEST and AMJLAND
  had no same-session candles. The feature contract requires an opening
  candle no later than 09:20. Archive samples do not prove whether the
  provider omitted those candles, or the collector failed to obtain them.
- A 90-minute lookback cannot recover a missed opening candle after the
  rolling start has moved past it. Retry the full elapsed session for
  affected existing broker batches on hourly slots; archive newly recovered
  earlier bars. No extra broker calls or synthetic candles. If the provider
  has no genuine candle, the symbol remains warming. Live benefit unverified.
- LAL and ROML were absent from the INDstocks instrument master; their
  merged archives end on 26 November and 7 December respectively.
  FELDVR, LAL and ROML lacked an exact 15:30 outcome label. Do not substitute
  tickers or infer corporate-action identity; reconcile the instrument
  master by exchange/ISIN before altering the pinned roster.
- Benchmark: 7 usable/30 requested dates. Timing: 26/30 sessions with ranks,
  only 7 complete for rotation. The maximum settled dates for one exact
  symbol/side/window/version/hold profile was five (10 required).
  Different fitted model versions are not pooled. A historical replay cannot
  recreate a forecast as if it had been served earlier.

## Prior-session India VIX sensitivity (exploratory, not a filter)

Use the existing NSE-based VIX research parquet, with the strict as-of join
`vix_source_date < session`. Split at its trailing 20-session percentile
of 0.5 (below vs at/above). All 30 replay dates matched, 18 below and 12
at/above. Use the published raw first-qualified-per-window simulations,
₹25,000 independent account per cell, estimated ProZero costs and 10 bps
round-trip slippage. Do not sum cells.

| Window and hold | Below: complete days / fills | Below net INR | At/above: complete days / fills | At/above net INR |
|---|---:|---:|---:|---:|
| 09:30–10:30, 5m | 8 / 5 | 184.41 | 2 / 0 | 0 |
| 09:30–10:30, 20m | 8 / 5 | 721.06 | 2 / 0 | 0 |
| 09:30–10:30, 30m | 8 / 5 | 988.03 | 2 / 0 | 0 |
| 09:30–10:30, 60m | 8 / 5 | 1,292.50 | 2 / 0 | 0 |

The below-median group had two rejected entries per shown cell. At/above
median had no fills, so zero is cash, not evidence of profitability. The
09:15–09:30 below-median 5m and 60m cells were negative (16 fills each,
-3,088.11 and -4,285.99 respectively); some other cells remain unresolved.
The five morning fills are far too few to establish a VIX effect or select
a holding period. Keep VIX out of the live selector until a pre-specified,
causal, out-of-sample comparison has enough independent sessions.

## Deployment checks

- Merge after CI; only deploy the worker through the normal deployment path
  if the live opening-recovery change is required. No retraining required.
- Refresh Streamlit. Previous verified reports preserve the existing
  grid; unresolved dates can be shown from the checksummed timing state.
  Exact failed prices/symbols and per-symbol serving errors require a
  newly built audit or historical replay.
- Inspect the next session's opening-recovery count and missing-opening
  coverage, and compare model/quote failures to 18 December. Quality gates,
  feature parity and archived-close vs executable-quote separation remain.
