# Delivery Swing v3.1 guard replay

**Keep positive scoring off.** The candidate reduced mean net returns at both horizons in the publication-time sensitivity test. The available data also cannot establish 150 sessions of genuinely out-of-sample, first-seen performance.

## Frozen-model results

150 consecutive panel dates from 6 May to 10 December 2026, 3,000 picks per variant, no missing selected outcomes. The news rows below include **publication-time proxies**. All returns, P10, maximum drawdowns and filtered shares are percentages. Each pair is 5D / 10D.

| Cumulative filters | Mean net | P10 net | Maximum drawdown | Mean daily Spearman IC | Baseline picks excluded |
| --- | --- | --- | --- | --- | --- |
| Original v3.1 | 0.7069 / 1.4713 | −4.1669 / −6.2529 | −4.3689 / −3.9176 | 0.118283 / 0.127740 | 0 |
| Circuit and shock | 0.6843 / 1.4100 | −4.1558 / −6.2282 | −4.9451 / −4.2667 | 0.116683 / 0.126052 | 42 (1.40%) |
| Plus gap at −4% or +6% | 0.6918 / 1.4135 | −4.1401 / −6.2078 | −4.9540 / −4.3146 | 0.116340 / 0.125799 | 54 (1.80%) |
| Plus Tier-1 veto | 0.6818 / 1.4015 | −4.1595 / −6.2282 | −4.9696 / −4.3288 | 0.116311 / 0.125937 | 64 (2.13%) |
| Plus candidate boost | 0.6664 / 1.3854 | −4.1669 / −6.2078 | −5.0704 / −4.3722 | 0.116339 / 0.125976 | 64 (2.13%) |

The boost slightly increased IC relative to veto alone but reduced mean net return by 1.54 and 1.61 basis points. The veto remains enabled as a requested risk exclusion. This replay provides no evidence of a return improvement.

### First-seen archive alone

The available website archive has first-seen timestamps from 30 November through 25 December. Of 56 matched directional events across the archive, only a short interval overlaps the decision window. Seven symbol-session rows were vetoed, and seven received a research boost. Neither changed the gap-filtered Top 20. Mean returns, P10, drawdowns and the 54 exclusions match the gap row. IC was 0.116341 / 0.125799 with the veto and 0.116344 / 0.125803 with the boost. Missing news coverage cannot be interpreted as a neutral market.

### Internet supplement

[publication_sample.csv](publication_sample.csv) contains 598 derived directional observations across 201 tickers from 50 dated NDTV Profit brokerage roundups, with a source URL for each observation. This is a partial, search-selected sample. Publication time is a proxy for earliest availability. It cannot establish when the collector received a note. The sample is isolated from production. Source coverage, alias mapping, articles updated after initial publication and selection bias limit interpretation.

The direction field encodes the research rule. −1 includes sell, reduce, underweight, underperform, downgrade or a target cut. +1 includes buy, overweight, outperform, upgrade or a target increase. Negative cues take precedence, including target cuts paired with a retained buy. These are derived signs and do not quote the brokers' ratings. The combined sample produced 703 vetoed and 807 boosted symbol-session rows before eligibility filtering.

## Method and limits

- Production 64-feature 5D and 10D bundles from commit `64a4efb` were saved on 28 December. Their fit may overlap the evaluation period. No retraining, model edits or live score promotions occurred. A separate 28 December check matched 2,561 of 2,561 published blend scores. CYIENTDLM closed at ₹745 versus ₹931.20, down 19.9957%, and triggered the lower guard.
- The replay reads the 48 original panel shards, then switches to the latest distinct daily PIT files on 1 October. The archived action file and corrected security list are retrospective snapshots. Each score uses the prior 60 sessions through that close, including the deployed 30-session feature window. The same stateless delivery and corporate-action eligibility rules apply throughout.
- Each decision uses the following session's open and a 09:15 IST news cutoff. The lookback starts just after the same time five NSE sessions earlier. Assuming execution at the observed open is optimistic. Pre-open depth, slippage beyond the fixed cost and fills are untested.
- Net return uses split/bonus-adjusted open to open after 5 or 10 sessions, less 30 bps round trip. P10 is the pooled tenth percentile of pick returns. IC averages daily rank correlations across each variant's eligible universe. Exclusions count baseline picks rendered ineligible before backfill, excluding pure reordering.
- Drawdown uses equal initial capital in five or ten staggered portfolios. Each invests equally in its 20 picks, marks to each subsequent adjusted open, pays costs at exit and reinvests at maturity. Unstarted portfolios sit in cash. The last exits run through 28 December.
- A valid promotion would require 150 as-of model sessions with non-overlapping training cutoffs, first-seen news coverage and no deterioration in either net Top-20 return or IC for either horizon.

## Reproduction

Use a private working directory with the two production bundles and manifest under `swing_v3_1_gpu/`. Place the panel shards, daily PIT snapshots from 1 October to 28 December (one newest revision per session), `nse_corporate_actions_2016_20261215.parquet`, `nse_stock_universe_2016_2026_CORRECTED.csv` and `website_news_articles_2026.parquet` in its root. Run from the repository. The first command creates local scores and the adjusted price matrix. Use the second command only with the same inputs and version.

```sh
python swing_guard_ablation.py "$RESEARCH_DIR"
python swing_guard_ablation.py "$RESEARCH_DIR" --reuse-scores --publication-sample docs/swing_guards/publication_sample.csv
```

## Production rebuild and serving

- The existing 21:45, 01:45 and 06:45 IST production cycle checkpoints fetch and verify NSE EOD/delivery data, rebuild the shared 59-base-feature PIT snapshots, and repair missing recent PIT sessions. They now score the locked V3.1 5D and 10D models (64 inputs per model) using the same corporate-action-adjusted history and feature augmentation as morning serving.
- Dated model inputs and scores are saved under the Drive V3.1 model directory in `rebuilds/SWING_V3_1_REBUILD_<reference-session>.parquet` with a matching JSON manifest. They are explicitly not published rankings; no live file is overwritten. Historical 59-feature ledger maintenance remains available, but no new legacy forecast batch is generated.
- The 08:30 IST workflow collects fresh news, scores V3.1 again from current PIT snapshots, and publishes the news-cleared preliminary Top 20 before 09:15. The 09:17 IST run verifies actual same-day opens (polling until enough are available) and replaces the preliminary list with a verified batch. A missing quote remains explicitly unchecked; it cannot enter the open-verified Top 20. The full guarded parquet retains the excluded rows.
