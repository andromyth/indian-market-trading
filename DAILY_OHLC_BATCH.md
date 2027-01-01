# Daily OHLC forecast batch

This independent price-estimation model is not the V3.1-I swing ranking model. The production ranking, brokerage/news guards, Top 20 publication and G retraining are unchanged.

- After a successful **NSE Delivery production cycle**, the new **NSE Daily OHLC forecast batch** workflow resolves the latest completed NSE session. It can also be run manually with an optional completed-session date. A dated published file makes subsequent triggers no-ops.
- The existing swing EOD scoring and ranking eligibility gate selects the full dynamic EOD-eligible universe. There is no 500, 2,579, or Top 20 cap. Morning news and actual-open checks are deliberately not run or anticipated overnight; the UI continues to consume the existing morning publication for trade-status context. An unverified open is not a new buy signal.
- Historical OHLCV is read in bulk from the existing official NSE daily archive, with the existing canonical cash master filling missing days if available. Confirmed splits and bonuses are put on the current share basis; unresolved events are withheld. Missing, stale or insufficient history produces a per-symbol unavailable status, not fabricated prices.
- Eight parallel GitHub jobs fit the unchanged independent OHLC model for 11 horizons. The merger requires exactly one result per eligible symbol and validates dates, horizon count, price coherence, and schema. Only after all shards succeed does it publish one compressed dated Parquet to `predictions/daily_ohlc/DAILY_OHLC_YYYY-MM-DD_v1.parquet` in the configured research Drive. Staging stays in private Drive rather than public GitHub artifacts; successful staging is moved to Trash, failed staging remains for troubleshooting.
- In Streamlit, **Open forecast** offers 7 or 10 sessions. It reads the dated Parquet and never fits locally in this live view. The existing date/market-open guard aligns sessions and removes the active +1 session. Missing data does not fall back to local training or yesterday’s file. The hidden legacy research/paper-trading code is retained.
- These are estimates, not validated trading signals; the existing validation status is preserved. Full Drive coverage, runtime and GitHub runner throughput must be checked on the first real run. The batch cannot promise prices for symbols whose data fails the model's 160-row minimum or other safeguards.

Manual start after merge: Actions → NSE Daily OHLC forecast batch → Run workflow (main).

Local verification:
```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python tests/test_daily_ohlc_batch.py
python -m py_compile app.py daily_ohlc_batch.py
```
