# Independent archive-based intraday selection research

The live 11:30 benchmark counts only verified, original session-close forecasts and timely
execution snapshots. Archived candles cannot restore a forecast that was never issued.
The archive research report is intentionally separate: `production_data/intraday_selection/historical_research/latest.json`.
It never writes live selection, prediction, history, serving, promotion or order paths.

## Fixed baseline

- Use the existing authoritative 500-name roster intersected with unambiguous native
  `indstocks_5m_completed_close_ist_v2` partitions; report actual coverage and source hashes.
  This is **not** a point-in-time constituent list. Merged OHLCV may have later revisions.
- Read 110 calendar trading sessions: 20 for strictly lagged average daily turnover,
  30 for model fitting, 30 for prior out-of-sample calibration, 30 for evaluation.
  Require at least 20 actual training dates; never train on the decision day's close.
- Fit a deterministic standardized Ridge baseline daily on at most 30 prior dates,
  predicting return to 15:30 and a clipped linear up-probability. This is not the current
  champion and probabilities are not assumed calibrated. No VIX or later close enters features.
- Exact completed candles, from 09:20, not reconstructed 09:15 observations; prefix-only
  features, prior ADTV ≥ ₹25 crore, price ≥ ₹100. No future-bar completeness filter on
  ranking. Invalid/duplicate/zero-volume execution candles do not become simulated fills.
- Use existing timing and benchmark rules: ₹25,000, 11:30 → 11:35 → 15:10 benchmark,
  six windows, 5/10/15/20/25/30/60-minute holds, next-slot close proxy, estimated ProZero
  charges, 5/10 bps round-trip slippage, one position and one possible rotation only
  after profitable exit. Each timing cell has its own independent account.
- Calibration uses only earlier reconstructed sessions and pools only this fixed recipe
  across daily fits. It is not an original-model calibration or a live recommendation.
  Missing slots can hide opportunities, and current-roster survivorship and retrospective
  source revisions prevent interpreting the report as live trading evidence.

## Operation

The independent GitHub workflow runs weekdays at 20:30 IST, after archive consolidation,
and can be dispatched manually to refresh the latest completed session. Same-session
successful scheduled reports are reused. It uses GitHub CPU and Drive only; no Cloud Run
retraining or model promotion. Immutable dated artifacts plus a checksummed readback
precede replacement of the independent latest report.

Run locally (requires the configured Drive credentials):

```sh
python -m pytest -q tests/test_intraday_selection_research.py
python -u intraday_selection_research.py --refresh
```

The Streamlit **Archive research** tab shows coverage, benchmark results and rotation
separately. Original forecast coverage and all NO_TRADE gates remain unchanged.

## Initial local verification (cutoff 18 December 2026)

Using 52 archived stocks matching the pinned roster (not the full Drive universe), all
30 evaluation sessions had reconstructed 11:30 forecasts. At 10 bps round-trip
slippage, raw benchmark: 30 trades, −₹566.47; symbol-adjusted benchmark: one trade,
−₹160.96; pooled: no trade; calibrated timing rotation: one trade, +₹94.23.
At 5 bps the corresponding totals were −₹200.13, −₹148.71, ₹0, +₹106.38.
This is a small-subset feasibility check, not evidence for profitable live deployment.
