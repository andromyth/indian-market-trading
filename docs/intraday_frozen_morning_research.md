# Frozen morning candidate and relative-feature ablation

## Evidence and fixed design

The Dec 18 diagnostics found no qualified calibration group and a 10-minute
09:30–10:30 independent raw cell with ₹2,699.52 net on only 11 completed
trades at 10 bps (₹1,934.57 / 7 earlier, ₹764.95 / 4 recent). The multi-horizon
morning policy lost money in the recent period. The report's immutable
SHA-256 is 51a42dc2e0f42a9f6870ca61624c9c4f531db51cabc0904cd62a697a7699ee2d;
the new workflow reads exactly that dated report and verifies its bytes.

- Freeze the exact original agreement rule, 10-minute hold, first qualifying
  decision 09:30–10:25, next completed candle close as entry and exit ten
  minutes later. The first ranked symbol is selected, not the best realized
  outcome. One first entry reproduces the independent cell. Separately,
  test the same single-position account with at most one different-name
  rotation after a profitable exit and before the decision window ends.
- Preserve ₹25,000 capital, same integer share and 5/10 bps round-trip
  slippage accounting, estimated ProZero fees, liquidity/price filters,
  and 09:15 opening monitoring coverage. No new live strategy.
- Fit the existing 10-minute Ridge estimator on **all eligible past
  completed-bar slots** in the same rolling 30-day fit, not only morning
  samples; restricting prediction decisions does not change the baseline
  fit. No other horizon model is needed. Baseline retains the probability
  agreement gate and positive estimated net hurdle.
- One alternative: add 1-bar/3-bar/session return relative to the
  contemporaneous liquid universe median plus relative cumulative turnover
  divided by prior ADTV (a volume/turnover proxy). Only eligible observed
  peers at the same decision are used; not actual NIFTY. Minimum 20 peers;
  otherwise relative values are neutral zero and missingness is explicit.
  Both variants retain the same costs, target, rows, direction check and
  fit parameters. No retrospective hyperparameter or window search.
- 350 standard sessions from 17 July 2025 through 18 Dec 2026, 50
  initialization sessions and 300 evaluation sessions. Extend with 150
  earlier sessions (29 Sep 2025 onward), keeping the prior May 14–Aug 7
  and Aug 10–Dec 18 cohorts exactly. Calendar 2025 standard weekday
  closures from NSE capital-market circular
  [NSE/CMTR/65587](https://nsearchives.nseindia.com/content/circulars/CMTR65587.pdf);
  exclude shortened Muhurat and weekend special sessions. The known 2026
  production calendar is unchanged; VIX exact previous *standard* session
  only (350/350 verified against the local VIX feature file).
- Reproduce both old independent cell cohorts at each slippage. Distinguish
  source-file changes from metric drift; no claim of immutable source equality
  if entire archive files changed. Record normalized input-window per-day
  hashes and pandas version as an added reproducibility anchor. Counts are
  coverage, not evidence of complete bars for every current roster symbol.
- Show win count/net/drawdown/unresolved/rejected, 30-session blocks and
  coverage for each combination. Each block gate requires 10 settled trades,
  positive net at 10 bps and zero unresolved; all ten blocks must meet it.
  These are retrospective comparisons including the window discovery period;
  no live policy can qualify from them alone.

## Workflow

Run **Frozen morning relative-feature research (Drive only)** manually from
main. Writes only research/immutable and latest reports beneath
`production_data/intraday_selection/morning_research/`. Streamlit menu
**Frozen morning research** displays paired results, account rules, cost
sensitivity, consistency, and observation coverage. No Cloud Run, schedule,
production signal, broker or order changes. Future archive validation of a
frozen promising rule will need genuinely unseen sessions.

Local dependency-matched tests:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m pytest -q \
  tests/test_intraday_selection_morning.py tests/test_intraday_selection_net_diagnostics.py \
  tests/test_intraday_selection_horizon.py tests/test_intraday_selection_pooled.py
```
