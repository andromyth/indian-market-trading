# Intraday Stack Paused (2026-12-28)

All intraday / Cloud Run compute automation has been paused to keep Google Cloud billing within free quota.
**No code was deleted** — every workflow still supports manual `workflow_dispatch`, and original cron lines are preserved inline as comments.

## What was paused / retired

### GCP (`indian-market-trading`, `asia-south1`)
- **Cloud Run service `indian-market-intraday-worker`**: set to scale-to-zero (`--min=0`), request-based billing (`--cpu-throttling`), `--max=1`.
- **Cloud Run jobs deleted**:
  - `intraday-5m-backtest` (was 8 vCPU / 32 GiB)
  - `to-close-retrain` (was 8 vCPU / 32 GiB)
- **Cloud Run jobs kept (idle, unscheduled)**: `daily-snapshot-backfill`, `native-5m-backfill`, `nifty-5m-context`.
- **Artifact Registry deleted**: `cloud-run-source-deploy` (was 60.66 GB).
- **Cloud Scheduler jobs deleted (kept 3 free-tier jobs)**:
  - Deleted: `native-5m-backfill-daily`, `intraday-worker-0915-0959`, `intraday-worker-1000-1459`, `intraday-worker-1500-1530`, `intraday-worker-finalize-1532`.
  - Kept: `gh-actions-daily-pipeline-stage1` (**paused**), `gh-actions-daily-pipeline-stage2`, `gh-actions-daily-pipeline-stage3`.
- **Secret Manager**: cleaned up to **6 enabled versions** (1 latest version per secret — within the 6-version free quota).

### GitHub Actions workflows (manual `workflow_dispatch` only)
Commit `47f95e1` (triggers removed; check git history to restore):
- `.github/workflows/backtest_cutoff_autorun.yml`
- `.github/workflows/deploy_intraday_5m_backtest_job.yml`
- `.github/workflows/retrain_to_close.yml`

Paused with original `schedule:` (and `workflow_run:`) commented out inline:
- `.github/workflows/autonomous_intraday_outcomes_audit.yml`
- `.github/workflows/compile_all_nse_predictions_from_drive.yml`
- `.github/workflows/consolidate_live_5m_into_archive.yml`
- `.github/workflows/daily_snapshot_backfill_pipeline.yml`
- `.github/workflows/intraday_selection_research.yml`
- `.github/workflows/monitor_backfill_job.yml`
- `.github/workflows/prediction_schedule_watchdog.yml`
- `.github/workflows/recover_missing_prediction_slots.yml`
- `.github/workflows/same_day_gap_backfill.yml`
- `.github/workflows/session_prediction_dispatcher.yml`
- `.github/workflows/sync_nifty_5m_context.yml`
- Validation step inside `.github/workflows/nse_delivery_production_cycle.yml` (`Validate matured 30-minute Intraday predictions against target bars`, commit `28c1ee4`)

## What remains active (no Cloud Run intraday cost)
Delivery, swing, EOD, F&O, news, OAuth sync, and Stage 2/3 Drive-only pipelines remain active on their existing schedules.

## Streamlit display pause (29 December 2026)

`INTRADAY_UI_PAUSED = True` in [ui_charts.py](ui_charts.py) opens the dashboard on Swing forecasts. The Top 20 table and its 1D, 5D, 7D and 10D rank changes are unchanged.

- Market overview, Stock Finder, Prediction history and delivery Paper trading remain available.
- Selection, five-minute snapshots, intraday forecasts, Champion Predictions and the mixed Research & Dev Tools menu are hidden. Old workspace selections are ignored when they point to a paused screen. The Champion page also stops on standalone launch.
- Paper trading shows the delivery book only. Existing fills, account valuation, quote feeds and allocations are preserved, including the separate ₹5,000 default reserve. Reset and wipe controls still affect the entire paper account, including hidden books.

To restore the original screens, set `INTRADAY_UI_PAUSED = False` in `ui_charts.py` and `showSidebarNavigation = true` under `[client]` in [.streamlit/config.toml](.streamlit/config.toml). Restart the Streamlit process with `streamlit run app.py` and open a fresh session. Check that Selection and Champion Predictions are visible again. Resume automation separately only if needed.

### Swing Trading dashboard (29 December 2026)

The home page and browser tab are named **Swing Trading**. The links at the top are **Swing Trading**, **History** (prediction history) and **Paper trading**. The home page keeps Swing forecasts, Stock Finder and Market overview together.

The `showSidebarNavigation = false` setting in `.streamlit/config.toml` prevents Streamlit from briefly listing the old pages at startup. The app registers the active routes with `st.navigation(position="hidden")` and uses `st.page_link` above the content so a phone screen does not move the links into a left sidebar. No sidebar arrow is needed.

The two hidden pages serve separate strategies. Neither supplies the Swing v3.1 Top 20 rankings.

- **Champion Predictions** ranks intraday moves to the same session's close. Its charts and manual retraining and promotion controls stay hidden during the intraday pause.
- **Delivery Momentum Basket** manages a separate Top 50 portfolio based on delivery strength and 60-session momentum. Its rebalance controls and benchmark charts stay hidden while `SWING_ONLY_UI` is active.

Both pages are excluded from navigation and stop on standalone launch. The display changes preserve their code, data and existing workflow settings.

### Swing data in the dashboard

- Stock Finder reads the published Swing v3.1 Top 20 or all eligible stocks. Search and CSV export preserve the published ranks.
- Paper trading shows Swing ranks on positions and supports 5, 7 and 10 sessions. The order ticket uses the same historical estimates as the dashboard. The optional friction check uses the mean gross return as a fraction, then applies paper costs. A missing estimate or excluded stock supplies no expected return. A rank or a probability of beating the median is never treated as a probability of profit.
- Existing holdings remain accessible. Old strategy metadata remains in the stored fills and the complete ledger CSV.

To bring back just the basket page and its Stock Finder and Paper Trading views, keep `INTRADAY_UI_PAUSED = True`, set `SWING_ONLY_UI = False` in `ui_charts.py` and restart Streamlit. By default the swing-only setting follows the intraday display pause.

### Trading-only V3.1-I display (31 December 2026)

With `SWING_ONLY_UI` enabled, the dashboard labels the actual frozen publication as V3.1-I Guard (or legacy V3.1), shows the session and preliminary/open-verified state, G/H mode, market breadth and indicative cash allocation. One Top 20 table retains rank arrows, 5/7/10-session forecasts, cost-adjusted estimates, stock-level checks and CSV export. Stock Finder shows prices, opening/news checks and basket weights. Paper Trading uses the same publication.

The old 59-feature historical reconstruction page (History), rolling-origin research audit, relative-score view and training/research diagnostics are hidden in swing-only mode; their model and replay implementations are retained. Disabling `SWING_ONLY_UI` restores these legacy UI entry points. Neither the selected stock list nor any scoring, publication, retraining or scheduled workflow is changed by the display update.

## How to resume intraday later
1. **Recreate Artifact Registry** (automatically created by `gcloud run deploy --source`, or explicitly):
   ```bash
   gcloud artifacts repositories create cloud-run-source-deploy \
     --project=indian-market-trading --location=asia-south1 --repository-format=docker
   ```
   Set a cleanup policy immediately so images don't accumulate (e.g., keep 1–2 latest versions per package; previously reached 60.66 GB / 216 images).
2. **Redeploy Cloud Run worker & jobs** from the existing GitHub Actions deploy workflows:
   - `deploy_intraday_worker_recovery.yml` (worker service) — **keep `--min=0 --cpu-throttling`** (always-on `minScale: 1` with CPU always allocated was `₹10,475/month` gross in Dec 2026!).
   - `deploy_snapshot_backfill_job.yml`, `deploy_backfill_job.yml`, `deploy_intraday_5m_backtest_job.yml` (manual dispatch — only deploy the ones you need).
3. **Uncomment `schedule:`** blocks in the paused workflows above (and the intraday validation step in `nse_delivery_production_cycle.yml`). Restore commit `47f95e1` if you want nightly backtest/retrain back.
4. **Resume Stage 1 Scheduler** (or re-run `activate_intraday_cloud_scheduler.yml` only if you want in-session ticks; keeping >3 Scheduler jobs costs ~\$0.10/job/month):
   ```bash
   gcloud scheduler jobs resume gh-actions-daily-pipeline-stage1 \
     --project=indian-market-trading --location=asia-south1
   ```
5. **Keep Secret Manager within free quota**: periodically destroy old versions after rotating `google-oauth-token-json` so total enabled versions stay ≤ 6.
6. **Set a Cloud Billing Budget alert** (e.g. ₹100 / ₹500) at `https://console.cloud.google.com/billing/01AE27-32DA76-F62C23/budgets` before re-enabling intraday.
