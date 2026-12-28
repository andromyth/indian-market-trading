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
- **Finished sessions only.** A session counts only if it has a valid 15:30 close-stamped
  bar. A full 75-bar 09:15–15:25 grid shifts forward five minutes. A 74-bar
  09:20–15:25 grid lacks the exit and is excluded before selecting the window.
  Check `calendar.json` for `open_stamped_sessions_shifted` and
  `missing_1530_symbol_sessions` across the audited archive. P&L skips unlabelled trades.
- **Holdout-only evaluation.** AUC, calibration, P&L, flips and lead time are all computed
  on the last `holdout_sessions` of the window. Rows before that are warm-up/replay only.
- **No look-ahead, measured.** Before replaying, the job tampers future inputs on a few
  symbols and requires earlier decisions to be unchanged (see *Trust audit* below). A
  measured leak fails the verdict (`lookahead_detected`).

## Manual to-close candidate

In `retrain_to_close.yml` keep the pinned 500 and set `cost=0.0035` (or `cost_bps=35`),
`entry_lag_bars=1`, `min_price=50`, and `min_liquidity_quantile=0.50`. Set `long_only`
to suppress SELL trades. These execution options write only a single-target candidate
under `models/to_close_tradable` and disable the extra horizon run.

The price floor uses the decision close or the 09:15 opening print. Liquidity ranks
each symbol by the median of daily median bar volumes over up to 20 previous sessions.
Symbols without history are ineligible. A lagged fill requires the exact next five-minute
stamp before 15:30 and a valid Open. The model sees the original decision features.
`training_report.json` records the settings in `result.execution` and each side's
threshold, holdout trade count and mean net basis points per trade in `result.by_side`.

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

## Verified run — 2026-12-11

- Report: `production_data/backtests/intraday_5m/runs/20261211T062811Z/`
- Bundle: `models/horizon/runs/20261209T104136Z`, `sha256 7d40a1e1…453a`,
  `trained_through=2026-04-30`, gate `PASS`, 120 features, policy active.
- Window: 500 sessions per symbol ending 2026-12-10; holdout `2026-05-06 … 2026-12-10`
  (150 sessions), `holdout_clean=true`.
- 54,282,732 ledger rows; 54,133,104 labelled; 15,822,074 holdout rows; mean feature
  coverage 0.885 (4.1 % of rows below 0.70); 500 symbols replayed.
- Execution: `intraday-5m-backtest-ll69n`, 1 h 25 m.

### Trust audit (real archive)

`leakage.json`: `ok=true`. On the three deepest-history symbols the cross-session check
compared 4,930 / 4,930 / 4,350 pre-boundary decisions and the intra-session check 108
apiece — **0 mismatches** in every check, labels clean. This is the run that clears
`no_lookahead` after the tz-boundary fix above.

### Holdout AUC / Brier

| horizon | rows | AUC | Brier | up-rate |
| --- | --- | --- | --- | --- |
| k=1 | 4,074,271 | 0.5760 | 0.2445 | 0.4570 |
| k=3 | 3,964,122 | 0.5957 | 0.2426 | 0.4577 |
| k=6 | 3,798,898 | 0.5995 | 0.2418 | 0.4539 |
| close | 3,979,739 | 0.5733 | 0.2434 | 0.4533 |

### Holdout P&L per trade (flat round-trip cost)

`gated` is the bundle's policy gate (judged); `raw` is the 0.60/0.40 rule on `p_up`.

| variant | horizon | trades | hit | gross bps | net 20 | net 30 | net 40 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| gated | close | 49,130 | 68.5 % | 160.9 | 140.9 | 130.9 | 120.9 |
| gated | k=6 | 38,568 | 70.8 % | 125.4 | 105.4 | 95.4 | 85.4 |
| gated | k=3 | 36,227 | 67.5 % | 109.9 | 89.9 | 79.9 | 69.9 |
| gated | k=1 | 32,934 | 60.6 % | 74.6 | 54.6 | 44.6 | 34.6 |
| raw | close | 443,921 | 64.6 % | 87.1 | 67.1 | 57.1 | 47.1 |
| raw | k=6 | 358,791 | 67.3 % | 63.0 | 43.0 | 33.0 | 23.0 |
| raw | k=3 | 351,119 | 64.2 % | 53.5 | 33.5 | 23.5 | 13.5 |
| raw | k=1 | 334,585 | 57.7 % | 34.8 | 14.8 | 4.8 | **-5.2** |

All 150 holdout sessions traded at every horizon. Close-signal stability: gated flip rate
1.25 % (direction flips 52.3 %), raw 7.70 % (69.4 %); mean |Δp| 0.025 / 0.023. Mean lead
336 min, median 375 min.

### Survivorship split

`universe.json`: 500 symbols, but only **1** spans the whole window (`stable_symbols=1`,
`late_listed_share=0.998`), and just 0.07 % of holdout close rows come from it. So
`pnl_stable` (gated close: 334 trades, 78.4 % hit, +294.5 bps net @30) and the stable
AUCs are **single-name evidence**, not a second independent sample. They bound the
survivorship question; they do not settle it.

`verdict.json`: PASS — `auc_close_above_chance`, `coverage_ok`,
`flip_rate_close_within_budget`, `holdout_rows_sufficient`, `net_positive_after_40bps`,
and `no_lookahead`.

## Caveats

- Costs are a flat bps per trade; no slippage, impact, sizing or compounding. `net_*` is the
  average per-trade return, so it is not a portfolio return.
- The hydration calendar is the union across symbols (684 dates), while each symbol replays
  its own latest 500 finished sessions; the holdout is the last 150 dates of that union.
- In this historical run, sessions ending before 15:25 were dropped and listed in
  `calendar.json` → `partial_sessions_excluded` (2026-07-07 and 2026-12-10 here). The
  2026-07-07 truncation is an upstream archive gap, not a replay choice.
- The 350/150 split only guarantees `trained_through < holdout_start`; the replay window
  ending on a later session moves the holdout later in calendar time (2026-05-06 here).

## Liquid MIS candidate

With Drive mounted in Colab, run this from the repository checkout. It reads the
native equity archive, daily F&O and NIFTY context. Each invocation writes a
new directory under `models/intraday_liquid_mis/candidates/`.

```bash
python train_intraday_liquid_mis.py \
  --drive-root /content/drive/MyDrive/Indian_Market_Research \
  --universe-mode liquid_mis --min-adtv-cr 25 --min-price 100 \
  --last-entry-time 14:45 --session-exit-time 15:10 \
  --target-mode raw --cost-hurdle-bps 35 --max-concurrent-positions 5 \
  --holdout-start 2026-05-07 --holdout-end 2026-12-11 --holdout-sessions 150
```

The optional `--mis-roster PATH` accepts CSV or parquet with one row per
`symbol,session`, effective before that session opens. The default lookup is
`production_data/nse_official/context/pit_mis_roster.parquet`. Supply boolean
`is_mis_eligible`, or `is_fno` and/or `is_nifty200`, with optional
`is_asm,is_gsm,is_t2t` exclusion flags. A roster omitting a symbol for a date
excludes it that day. Without a dated membership source the candidate requires
prior-session F&O feature availability. The manifests identify the source and
coverage. Current undated lists would introduce survivorship bias.

The decision clock is the completed candle stamp. A 14:40 decision fills at the
Open of the next contiguous candle (archive stamp 14:45). Decisions from 14:45
onwards are excluded. The 15:10 wall-clock Open is the Open of the candle
stamped 15:15. Only a missing exit candle can use the observed 15:05 Open.
`exit_bar_fallback_count` counts distinct holdout symbol-sessions using it.
Benchmark excess uses observed NIFTY prints at those same wall-clock times
and a beta estimated on the previous 20 daily returns.

Each horizon has two probability heads. The last 30 observed pre-holdout
sessions calibrate them, with earlier sessions used for model fitting. The
default side thresholds are 0.50. Each horizon has its own five-position replay.
Only the session-exit strategy in liquid mode can pass the verdict. The 15-
and 30-minute results are reported alongside the advisory 5-minute result.
Use `--threshold-mode validation` for per-horizon BUY and SELL thresholds.
The default in this mode reserves the last 60 pre-holdout sessions for
threshold selection, preceded by 30 sessions for calibration. The simulator
evaluates a grid of directional score quantiles for each side. It selects the
pair with the highest mean net return after 35 bps among pairs with positive
net return and at least 50 executed trades on each side, plus complete trade
outcomes. If no pair qualifies, the horizon abstains. The holdout uses the
frozen pair. The summary records the split dates and selection results, and
the candidate bundle records the thresholds or abstention. The advisory
5-minute horizon keeps its fixed thresholds.

An `all` ablation uses the same labels, split and simulator. The trade ledgers
record probabilities and gross executed returns. The summary deducts round-trip
costs of 20, 30, 35 and 40 bps and reports a trade-weighted, session-clustered
one-sided 99% lower bound at 35 bps.
