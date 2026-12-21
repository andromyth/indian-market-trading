# Morning signal funnel audit (research only)

Keep the frozen morning strategy and its existing Streamlit view intact. This
independent audit replays the unchanged frozen 10-minute model, using the same
300 retrospective evaluation sessions and 50 warm-up sessions, 500-symbol
current roster, ₹25,000 integer sizing, prior-session VIX, assumed ProZero
charges, and 10 bps round-trip slippage. The 09:15 monitor is unchanged; the
fixed candidate window has 12 decision slots (09:30–10:25).

## Why only 16 trades?

The previous report read all 500 sources but only had a median 88 eligible
morning symbols and 21 qualifying stock-slot predictions in 300 sessions.
This is not proof of missing data or a miscalibrated model. Inspect the exact
ordered first failure for every roster × decision slot × session (1.8M rows):

1. Missing/unusable source, current invalid bar, earlier invalid bar.
2. Incomplete 20 prior standard sessions, ADTV below ₹25 crore, previous close
   missing, price below ₹100, zero current volume, non-finite feature.
3. Unaffordable integer share, eligible but not scored, non-finite model score.
4. Predicted absolute gross move not exceeding identical cost hurdle;
   direction head disagrees; otherwise qualifies.

Counts are mutually exclusive and conserved. Missing future prices cannot
exclude a present-day score; execution outcomes and labels are joined only
after scoring. Reference candidate counts and exact one-entry trade results
are checked per day against the immutable PR #266 report. Source-hash drift
is separately disclosed, rather than treating metric reproduction as input
identity.

## Model diagnosis

Measure pre-filter score magnitude, estimated cost, Brier score versus a
constant 0.5 baseline, signed hit rate, mean equal-weight within-session-slot
Spearman IC and ROC-AUC, and post-hoc actual net bps in fixed **predicted**
net-edge bands. Missing labels are counted, never charged as losses. Bands
describe independent counterfactual fills, not portfolio returns or candidate
thresholds. Treat the observations as correlated and the analysis as
retrospective; do not run significance tests pretending rows are independent.

Run **Morning eligibility and signal diagnostics (Drive only)** manually.
Outputs only to `production_data/intraday_selection/morning_funnel_research/`
with immutable checksum-named and latest reports. New Streamlit **Morning
signal diagnostics** view exposes cause totals, cohort breakdown, scores and
the bands. No changes to selection, costs, thresholds, broker execution,
production paths or live signals; no Cloud Run.
