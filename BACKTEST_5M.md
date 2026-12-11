# Drive-only 5m backtest

Replays a **frozen** horizon bundle over the stored 5-minute archive and reports
instability + cost-adjusted P&L. It never fetches a bar, never trains, and never imports
the INDstocks backfill path.

## Invariants

- **Drive read-only.** Inputs are the 5m archive, the NIFTY 50 5m frame, the F&O daily
  parquet and (optionally) the daily context parquet. The only write is the report under
  `production_data/backtests/intraday_5m/`.
- **Frozen bundle.** The bundle is a retrain candidate whose `retrain_horizon_status.json`
  reports `trained_through` strictly before the holdout start. Nightly runs reuse the same
  `bundle_sha256`; retraining is never part of the backtest.
- **Point-in-time ledger.** One row per symbol × decision slot × horizon
  (`k ∈ {1, 3, 6, left}`), emitted only when `bar_completed` is true. `left` always means
  the 15:30 close; fixed `k` rows exist only where `left > k`.
- **Finished sessions only.** A session counts only if it reaches the 15:25 close-stamped
  bar. A parquet refreshed mid-session would otherwise slide the fixed window by one
  session and put a partial day into the replay.
- **Holdout-only evaluation.** AUC, calibration, P&L, flips and lead time are all computed
  on the last `holdout_sessions` of the window. Rows before that are warm-up/replay only.
- **No look-ahead, measured.** Before replaying, the job tampers future inputs on a few
  symbols and requires earlier decisions to be unchanged (see *Trust audit* below). A
  measured leak fails the verdict (`lookahead_detected`).

## Trust audit

The report is only evidence if a decision at *t* could be made with the information
available at *t*. `audit_5m_leakage.py` proves that on the real archive instead of
trusting the feature code, and writes `leakage.json` next to the report:

| check | what it tampers | what must not change |
| --- | --- | --- |
| `cross_session` | every input from session *S* onward (bars, NIFTY, F&O, daily context) | every decision before *S* |
| `intra_session` | one session's bars after 11:30 | that session's decisions before 11:30 |
| `labels` | nothing - re-derives the join | reference = decision close, target strictly later, close rows at 15:30 |

A mismatch names the offending **feature column**, so a leak is fixable rather than
just visible. A deliberately leaky feature makes the audit fail, so the check has power.

`_compare` also reports the mismatch dates. That matters: the real archive once failed
`cross_session` with exactly one session (the one before the tamper boundary) and every
context column changed. The cause was the audit, not the pipeline — `_naive_day` turned
an IST midnight into 18:30 UTC the previous day, so the F&O/context tamper boundary
moved back one session. It now drops the zone with `tz_localize(None)` and keeps the
wall-clock date. Use `--audit-only` on a few symbols to re-check in minutes without a
full replay.

`universe.json` carries the survivorship disclosure: per-symbol first/last session, a
`stable` flag (the symbol existed for the whole window), the late-listed list, and
`pnl_stable` in `summary.json` (P&L on stable names only). The archive cannot contain
names delisted before it was built, so this **bounds** survivorship bias; it does not
remove it. Late-listed names are still reported, just not used for the stable split.

## Stages

| Stage | Module | Output |
| --- | --- | --- |
| 1 hydrate | `backtest_5m_hydrate.py` | `hydration.json` (calendar, per-symbol audit, excluded partial days) |
| audit | `audit_5m_leakage.py` | `leakage.json` (no-look-ahead proof) |
| 2 replay | `replay_5m_predictions.py` | `ledger/symbol=<SYM>.parquet` + `ledger.json` |
| 3 analyse | `analyse_5m_stability.py` | `summary.json`, `verdict.json`, `calendar.json`, `universe.json`, `equity/calibration/flip_matrix/lead_time.parquet` |

`backtest_5m_offline.py` orchestrates the three stages and uploads the report.

### Manual run

```bash
gh workflow run deploy_intraday_5m_backtest_job.yml --ref main \
  -f start=true -f bundle_prefix=models/horizon -f bundle_run=<RUN_ID> \
  -f sessions=500 -f holdout_sessions=150 -f max_symbols=500 \
  -f universe=pinned -f cost_bps=30 -f auto=false
```

`auto=true` (used by the nightly schedule and the autorun) skips instead of starting
when an execution is already active. A manual `auto=false` dispatch never cancels a live
execution; it only builds the image and starts a new one.

### Nightly chain

1. `retrain_to_close_job.py` finishes a run and writes
   `models/horizon/runs/<id>/retrain_horizon_status.json`.
2. `backtest_cutoff_autorun.yml` picks the newest candidate with
   `trained_through == vars.BACKTEST_CUTOFF`, skips if a clean report for that cutoff is
   younger than 18 h (`AUTORUN_ALREADY_FRESH`), otherwise dispatches the backtest and arms
   `INTRADAY_5M_BACKTEST_SCHEDULE`.
3. The backtest runs at 16:00 UTC (21:30 IST).

## Verified run — 2026-12-10

- Report: `production_data/backtests/intraday_5m/runs/20261210T091330Z/`
- Bundle: `models/horizon/runs/20261209T104136Z`, `sha256 7d40a1e1…453a`,
  `trained_through=2026-04-30`, gate `PASS`, 120 features, policy active.
- Window: 500 sessions per symbol ending 2026-12-09; holdout `2026-05-05 … 2026-12-09`
  (150 sessions), `holdout_clean=true`.
- 54,270,842 ledger rows; 54,151,064 labelled; 15,841,774 holdout rows; mean feature
  coverage 0.885 (4.1 % of rows below 0.70); 500 symbols replayed.
- Execution: `intraday-5m-backtest-mqnp7`, 1 h 25 m.

### Holdout AUC / Brier

| horizon | rows | AUC | Brier | baseline | up-rate |
| --- | --- | --- | --- | --- | --- |
| k=1 | 4,071,668 | 0.5760 | 0.2445 | 0.2482 | 0.457 |
| k=3 | 3,961,589 | 0.5956 | 0.2427 | 0.2482 | 0.458 |
| k=6 | 3,796,470 | 0.5994 | 0.2418 | 0.2479 | 0.454 |
| close | 4,006,951 | 0.5736 | 0.2435 | 0.2478 | 0.454 |

### Holdout P&L per trade (flat round-trip cost)

`gated` is the bundle's policy gate (judged); `raw` is the 0.60/0.40 rule on `p_up`.

| variant | horizon | trades | hit | gross bps | net 20 | net 30 | net 40 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| gated | close | 48,520 | 69.5 % | 163.5 | 143.5 | 133.5 | 123.5 |
| gated | k=6 | 38,126 | 70.9 % | 125.6 | 105.6 | 95.6 | 85.6 |
| gated | k=3 | 35,790 | 67.5 % | 110.0 | 90.0 | 80.0 | 70.0 |
| gated | k=1 | 32,503 | 60.7 % | 75.0 | 55.0 | 45.0 | 35.0 |
| raw | close | 441,717 | 65.2 % | 88.0 | 68.0 | 58.0 | 48.0 |
| raw | k=6 | 356,944 | 67.3 % | 62.9 | 42.9 | 32.9 | 22.9 |
| raw | k=3 | 349,290 | 64.2 % | 53.5 | 33.5 | 23.5 | 13.5 |
| raw | k=1 | 332,797 | 57.7 % | 34.8 | 14.8 | 4.8 | **-5.2** |

All 150 holdout sessions traded at every horizon. Close-signal stability: gated flip rate
1.24 % (direction flips 52.4 %), raw 7.69 %; mean |Δp| 0.025. Median lead time 375 min.

`verdict.json`: PASS — `auc_close_above_chance`, `coverage_ok`,
`flip_rate_close_within_budget`, `holdout_rows_sufficient`, `net_positive_after_40bps`.

## Caveats

- Costs are a flat bps per trade; no slippage, impact, sizing or compounding. `net_*` is the
  average per-trade return, so it is not a portfolio return.
- The hydration calendar is the union across symbols (683 dates), while each symbol replays
  its own latest 500 finished sessions; the holdout is the last 150 dates of that union.
- Sessions that never reach the 15:25 close are dropped and listed in
  `calendar.json` → `partial_sessions_excluded` (2026-07-07 in this run).
- The 350/150 split only guarantees `trained_through < holdout_start`; the replay window
  ending on a later session moves the holdout later in calendar time (2026-05-05 here).
