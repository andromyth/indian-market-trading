"""Offline, frozen-bundle diagnostics. Never promotes a model or a news boost."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import all_nse_delivery_model as adm
from nse_corporate_actions_layer import adjust_swing_history


def score_panel(root: Path, output: Path):
    """Read the original panel shards and supersede overlapping dates with daily PIT snapshots."""
    import duckdb

    adm.CACHE_ROOT = root
    b5, b10, manifest = adm._load_swing_v3_models()
    if manifest.get("commit") != "64a4efb":
        raise ValueError("Expected the fixed production pair from 64a4efb")
    actions = pd.read_parquet(root / "nse_corporate_actions_2016_20261215.parquet")
    keep = set(b5["features"] + b10["features"]) | {
        "date", "symbol", "open", "high", "low", "close", "volume", "delivery_qty",
        "atr14", "security_isin", "market_ret_12", "ma20_ratio", "ma50_ratio",
    }
    import pyarrow.parquet as pq
    available = set(pq.read_schema(next(root.glob("panel_part_*.parquet"))).names) | {"security_isin"}
    columns = ", ".join(f'"{c}"' for c in sorted(keep & available))
    with duckdb.connect(config={"threads": 2}) as db:
        panel = db.execute(f"""
            WITH daily AS (
                SELECT *, ISIN as security_isin FROM read_parquet(?, union_by_name=true)
            ), combined AS (
                SELECT *, isin as security_isin FROM read_parquet(?, union_by_name=true)
                WHERE date >= DATE '2026-01-01' AND date < (SELECT min(date) FROM daily)
                UNION ALL BY NAME SELECT * FROM daily
            )
            SELECT {columns} FROM combined ORDER BY date, symbol
        """, [str(root / "DELIVERY_PIT_FEATURES_????-??-??.parquet"), str(root / "panel_part_*.parquet")]).df()
    panel = panel.rename(columns={"security_isin": "isin"})
    panel["date"] = pd.to_datetime(panel.date).dt.normalize()
    if panel.duplicated(["date", "symbol"]).any():
        raise ValueError("Use one latest revision per PIT session")
    dates = panel.date.drop_duplicates().tolist()
    if len(dates) < 220:
        raise ValueError("Need 60 warmup bars, 150 decisions and 11 forward bars")
    # Only labels use future corporate actions. Decision features see the trailing 60 sessions.
    adjusted = adjust_swing_history(panel, actions)
    opens = adjusted.pivot(index="date", columns="symbol", values="adj_open")
    raw = panel.pivot(index="date", columns="symbol", values="open")
    del adjusted
    start = panel.date.searchsorted(dates)
    output.mkdir(exist_ok=True, parents=True)
    opens.to_parquet(output / "adjusted_opens.parquet")
    for i in range(len(dates) - 161, len(dates) - 11):
        decision = dates[i]
        path = output / f"{decision.date()}.parquet"
        recent = panel.iloc[start[i - 59]:start[i + 1]]
        frame, session = adm._score_swing_v3_frame(recent, b5, b10, corporate_actions=actions)
        assert session == decision.date().isoformat()
        frame["entry_date"] = dates[i + 1]
        frame["next_open"] = frame.symbol.map(raw.iloc[i + 1])
        for h in (5, 10):
            entry = opens.iloc[i + 1]
            exit_px = opens.iloc[i + h + 1]
            net = (exit_px / entry - 1) * 100 - .30
            frame[f"net_{h}"] = frame.symbol.map(net.where(entry.gt(0) & exit_px.gt(0)))
        frame.to_parquet(path, index=False)
        print(session, len(frame), flush=True)


def archive_calls(root: Path) -> pd.DataFrame:
    """Preserve actual first-seen times. Do not infer historical availability from today's feeds."""
    from market_news_pit_collector import _HOUSE, build_pit_layer
    from market_watchlist import build_alias_map

    articles = pd.read_parquet(root / "website_news_articles_2026.parquet")
    texts = articles.title.fillna("") + " " + articles.summary.fillna("")
    articles = articles[texts.str.contains(_HOUSE)].copy()
    universe = pd.read_csv(root / "nse_stock_universe_2016_2026_CORRECTED.csv")
    actions = pd.read_parquet(root / "nse_corporate_actions_2016_20261215.parquet")
    names = actions[["symbol", "company"]].drop_duplicates("symbol", keep="last")
    aliases = build_alias_map(universe.merge(names, how="left").rename(columns={"company": "NAME"}).fillna(""))
    chunks = []
    for _, group in articles.groupby(pd.to_datetime(articles.available_at_utc, utc=True).dt.date):
        cutoff = pd.to_datetime(group.available_at_utc, utc=True).max()
        chunks.append(build_pit_layer(group, aliases, now_utc=cutoff))
    if not chunks:
        return pd.DataFrame()
    pit = pd.concat(chunks, ignore_index=True)
    return pit[pit.giant_house_signal.ne(0)].copy()


def evaluate(path: Path, news: pd.DataFrame):
    """Daily cross-sectional IC, pick-level tails and overlapping equal-capital sleeves."""
    rows = []
    files = sorted(path.glob("????-??-??.parquet"))
    if len(files) != 150:
        raise ValueError("Need exactly 150 decision sessions")
    for file in files:
        frame = pd.read_parquet(file)
        cutoff = frame.entry_date.iloc[0].tz_localize("Asia/Kolkata") + pd.Timedelta(hours=9, minutes=15)
        # Original hygiene rejected flat bars, low price/ADV, zero volume and unresolved actions.
        from delivery_swing_engine import MIN_PRICE_INR_DEFAULT, MIN_ADV20_INR_DEFAULT
        baseline = frame.drop(columns=["is_lower_circuit", "is_upper_circuit"]).assign(
            is_tradable_swing=(frame.high.gt(frame.low) & frame.close.ge(MIN_PRICE_INR_DEFAULT)
                               & frame.adv20_inr.ge(MIN_ADV20_INR_DEFAULT) & frame.volume.gt(0)
                               & ~frame.ca_review))
        gaps = adm.apply_morning_gap_guard(frame, dict(zip(frame.symbol, frame.next_open)))
        variants = {
            "baseline": baseline, "circuit": frame, "gap": gaps,
            "veto": adm.apply_giant_house_guard(gaps, news, cutoff),
            "candidate": adm.apply_giant_house_guard(gaps, news, cutoff, enable_giant_house_boost=True),
        }
        for variant, data in variants.items():
            ranked = adm._rank_swing_predictions(data)
            eligible = ranked[ranked.eligible_rank.notna()]
            picks = eligible.head(20)
            if variant == "baseline":
                original = set(picks.symbol)
            for h in (5, 10):
                label = f"net_{h}"
                rows.append(dict(date=file.stem, variant=variant, horizon=h,
                                 filtered=len(original - set(eligible.symbol)),
                                 vetoes=int(data.news_guard_status.eq(adm.VETO).sum()) if "news_guard_status" in data else 0,
                                 boosts=int(data.giant_house_boost.gt(0).sum()) if "giant_house_boost" in data else 0,
                                 ic=eligible.blend_score.corr(eligible[label], method="spearman"),
                                 net=picks[label].tolist(), symbols=picks.symbol.tolist()))
    return pd.DataFrame(rows)


def summarize(results: pd.DataFrame, opens: pd.DataFrame):
    for (variant, h), daily in results.groupby(["variant", "horizon"], sort=False):
        returns = np.array(daily.net.tolist(), dtype=float)
        # Mark h staggered sleeves at each open, paying the full 30 bps at exit.
        values = np.ones((len(daily) + h, h))
        for i, row in enumerate(daily.itertuples()):
            start = opens.index.get_loc(pd.Timestamp(row.date)) + 1
            prices = opens.iloc[start:start + h + 1][row.symbols].ffill()
            relative = (prices / prices.iloc[0]).mean(axis=1).to_numpy()
            relative[-1] -= .003
            np.testing.assert_allclose(relative[-1], 1 + np.mean(row.net) / 100)
            sleeve = i % h
            values[i:i + h + 1, sleeve] = values[i, sleeve] * relative
            values[i + h + 1:, sleeve] = values[i + h, sleeve]
        equity = values.mean(axis=1)
        drawdown = 100 * (equity / np.maximum.accumulate(equity) - 1)
        yield dict(variant=variant, horizon=h, mean_pct=np.nanmean(returns),
                   p10_pct=np.nanpercentile(returns, 10), max_dd_pct=drawdown.min(),
                   ic=daily.ic.mean(), filtered_pct=100 * daily.filtered.sum() / returns.size,
                   missing=np.isnan(returns).sum(), veto_rows=daily.vetoes.sum(), boost_rows=daily.boosts.sum())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--reuse-scores", action="store_true")
    parser.add_argument("--publication-sample", type=Path)
    args = parser.parse_args()
    directory = args.root / "scored"
    if not args.reuse_scores:
        score_panel(args.root, directory)
    events = archive_calls(args.root)
    print("First-seen calls:", len(events))
    if args.publication_sample:
        from market_news_pit_collector import TIER1_BROKERAGE_HOUSES
        public = pd.read_csv(args.publication_sample)
        public["available_at_utc"] = pd.to_datetime(public.published_ist).dt.tz_localize("Asia/Kolkata").dt.tz_convert("UTC")
        public["brokerage_tier"] = public.brokerage_house.map(lambda name: TIER1_BROKERAGE_HOUSES[name][0])
        public["brokerage_action"] = public.direction.map({1: "UPGRADE_OR_BUY", -1: "DOWNGRADE_OR_SELL"})
        public["news_title"] = ""
        events = pd.concat([events, public], ignore_index=True)
        print("Additional publication proxies:", len(public))
    print("Frozen-model diagnostic only. Not valid for promotion.")
    opens = pd.read_parquet(directory / "adjusted_opens.parquet")
    print(pd.DataFrame(summarize(evaluate(directory, events), opens)).round(6).to_string(index=False))
