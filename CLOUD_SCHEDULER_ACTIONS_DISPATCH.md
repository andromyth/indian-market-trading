# Reliable after-market scheduling (Cloud Scheduler → GitHub Actions)

## Why

GitHub Actions `schedule` events are best effort. In this repository they are
regularly delayed by hours or dropped before a run is created (see the
`*/10` watchdog, which produces only a handful of runs per day). On
2026-12-03 none of the post-close crons fired at all — including both the
primary and the fallback entries of all three pipeline stages.

The fix is an external, reliable scheduler:

```
Cloud Scheduler (Asia/Kolkata, OIDC)
  → private Cloud Run service `actions-dispatcher`
  → GitHub REST: POST /repos/.../actions/workflows/<file>/dispatches
```

Cloud Scheduler is already used for the intraday worker in this project, so this
uses the same GCP project (`indian-market-trading`), region (`asia-south1`) and
scheduler identity (`indian-market-scheduler@...`). Cloud Run IAM enforces the
OIDC caller; the service itself only needs a GitHub token stored in Secret
Manager.

## One-time setup

1. Create a fine-grained GitHub personal access token for
   `andromyth/indian-market-trading` with **Actions: read and write** (a classic
   token with `repo` also works).
2. Add it as a repository Actions secret named **`ACTIONS_DISPATCH_PAT`**
   (Settings → Secrets and variables → Actions → New repository secret).
3. Run the workflow **Deploy Cloud Scheduler → GitHub Actions dispatcher** on
   `main` with `update_token=true`. It:
   - stores the token as Secret Manager secret `github-actions-dispatch-token`
     and grants the scheduler service account access to it;
   - builds `actions_dispatcher.py` via `cloudbuild-actions-dispatcher.yaml`;
   - deploys the private Cloud Run service `actions-dispatcher`;
   - creates/updates three Cloud Scheduler jobs:

   | job | schedule (Asia/Kolkata) | dispatches |
   |---|---|---|
   | `gh-actions-daily-pipeline-stage1` | `0 16 * * *` | `daily_snapshot_backfill_pipeline.yml` |
   | `gh-actions-daily-pipeline-stage2` | `0 18 * * *` | `compile_nse_predictions_pipeline.yml` |
   | `gh-actions-daily-pipeline-stage3` | `0 22 * * *` | `model_retraining_pipeline.yml` |

   Each existing workflow keeps its own `workflow_dispatch` inputs and its
   dedupe gate, so a late GitHub cron run or a manual re-run does not cause a
   second Cloud Run backfill or retrain. The dispatcher additionally skips a
   dispatch when a successful run of that workflow already exists since 15:30
   IST on the current trading day.

   To redeploy code without rotating the token, run the same workflow with
   `update_token=false`.

## Verify

```bash
gcloud scheduler jobs list --project=indian-market-trading --location=asia-south1 \
  --format='table(name,schedule,timeZone,state,lastAttemptTime)'
gcloud run services describe actions-dispatcher \
  --project=indian-market-trading --region=asia-south1 \
  --format='yaml(status.url,spec.template.spec.serviceAccountName)'
```

Logs after a scheduled firing:

```bash
gcloud logging read \
  'resource.type="cloud_run_revision" AND resource.labels.service_name="actions-dispatcher"' \
  --project=indian-market-trading --limit=50 --order=desc
```

Successful lines look like `DISPATCH_RESULT workflow=... result=dispatched` or
`result=skipped_already_succeeded`. `502` means GitHub rejected the dispatch —
usually an expired or insufficiently scoped token; rotate `ACTIONS_DISPATCH_PAT`
and re-run the deploy with `update_token=true`.

## Rollback

Pause the jobs rather than deleting them:

```bash
for job in gh-actions-daily-pipeline-stage1 gh-actions-daily-pipeline-stage2 gh-actions-daily-pipeline-stage3; do
  gcloud scheduler jobs pause "$job" --project=indian-market-trading --location=asia-south1
done
```

The original `on.schedule` crons in the three workflow files remain as a
fallback while the new path is being validated. They should eventually be
removed so the same stage cannot be triggered twice by two schedulers (the
dedupe gates already make that harmless, but it adds noise).

## Local checks

```bash
python -m pytest tests/test_actions_dispatcher.py -q
```
