# Reliable scheduling (Cloud Scheduler → workflow_dispatch)

## Why

GitHub Actions `schedule` events are best effort. In this repository they are
regularly delayed by hours or dropped before a run is created (the `*/10`
watchdog, for example, produces only a handful of runs per day). On
2026-12-03 none of the post-close crons fired at all — including both the
primary and the fallback entries of all three pipeline stages.

The fix is an external, reliable scheduler that still runs every stage as a
GitHub Actions workflow:

```
Cloud Scheduler (Asia/Kolkata)
  → GitHub REST: POST /repos/andromyth/indian-market-trading/actions/workflows/<file>/dispatches
  → GitHub Actions workflow (unchanged) → Cloud Run Job / Drive steps
```

No Cloud Run dispatcher service is involved. Cloud Scheduler authenticates to
GitHub with a PAT supplied in the job's HTTP headers. Cloud Scheduler is already
used for the intraday worker in this project, so the same GCP project
(`indian-market-trading`) and region (`asia-south1`) are reused.

## One-time setup

1. Create a fine-grained GitHub personal access token for
   `andromyth/indian-market-trading` with **Actions: read and write** (a classic
   token with `repo` also works).
2. Add it as a repository Actions secret named **`ACTIONS_DISPATCH_PAT`**
   (Settings → Secrets and variables → Actions → New repository secret).
3. Run the workflow **Deploy Cloud Scheduler → GitHub Actions dispatch jobs** on
   `main`. It creates/updates four Cloud Scheduler jobs:

   | job | schedule (Asia/Kolkata) | dispatches |
   |---|---|---|
   | `gh-actions-daily-pipeline-stage1` | `0 16 * * *` | `daily_snapshot_backfill_pipeline.yml` |
   | `gh-actions-daily-pipeline-stage2` | `0 18 * * *` | `compile_nse_predictions_pipeline.yml` |
   | `gh-actions-daily-pipeline-stage3` | `0 22 * * *` | `model_retraining_pipeline.yml` |
   | `gh-actions-prediction-watchdog` | `*/10 9-15 * * 1-5` | `prediction_schedule_watchdog.yml` |

   The watchdog workflow gates execution to `09:15–15:30 IST` on NSE trading
   days and triggers recovery only when the prediction pointer is stale
   (`> 15 min`) or **2 or more** slots are missing (so the single in-progress
   5-minute slot on a healthy session does not trigger redundant compiles).

Each existing workflow keeps its own `workflow_dispatch` inputs and its dedupe
gate, so a late GitHub cron run or a manual re-run cannot cause a duplicate
Cloud Run backfill or retrain. Callers should not dispatch these stages
manually more than once per trading day.

> Note: the PAT is stored in the Cloud Scheduler job's HTTP headers. Anyone
> with `cloudscheduler.jobs.get` in the GCP project can read it. Rotate the
> token if that matters, and re-run the deploy workflow after rotation.

## Verify

```bash
gcloud scheduler jobs list --project=indian-market-trading --location=asia-south1 \
  --format='table(name,schedule,timeZone,state,lastAttemptTime)'
gcloud scheduler jobs describe gh-actions-daily-pipeline-stage1 \
  --project=indian-market-trading --location=asia-south1 \
  --format='yaml(schedule,timeZone,state,status,httpTarget.uri)'
```

GitHub-side confirmation:

```bash
gh api repos/andromyth/indian-market-trading/actions/workflows/daily_snapshot_backfill_pipeline.yml/runs \
  -q '.workflow_runs[0] | [.created_at,.event,.status,.conclusion] | @tsv'
```

A healthy job has `state: ENABLED`, and the first run after 16:00 IST shows
`event: workflow_dispatch`. If a job reports HTTP 401/403, the PAT is expired or
lacks Actions write access — update `ACTIONS_DISPATCH_PAT` and re-run the deploy
workflow.

## Rollback

Pause the jobs rather than deleting them:

```bash
for job in gh-actions-daily-pipeline-stage1 gh-actions-daily-pipeline-stage2 gh-actions-daily-pipeline-stage3 gh-actions-prediction-watchdog; do
  gcloud scheduler jobs pause "$job" --project=indian-market-trading --location=asia-south1
done
```

The original `on.schedule` crons in the three workflow files remain as a
fallback while the new path is validated. They should eventually be removed so
the same stage cannot be triggered twice by two schedulers (the dedupe gates
already make that harmless, but it adds noise).
