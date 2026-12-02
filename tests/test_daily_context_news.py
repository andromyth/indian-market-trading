"""Tests for feeding live RSS news, NSE announcements/events, and global cues into daily_context."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import build_daily_context as BDC  # noqa: E402
import daily_context as DC  # noqa: E402
import features_5m_v2 as F2  # noqa: E402


def test_news_context_respects_pit_cutoff_and_live_intraday_window():
    sessions = list(pd.bdate_range("2026-11-25", "2026-12-02"))
    # Item 1: published 2026-11-30 11:00 IST -> after 09:15, so invisible on 2026-11-30; visible on 2026-12-01.
    # Item 2: published 2026-12-02 10:30 IST -> visible on 2026-12-02 only while live session is open (now=11:00 IST),
    #         but NOT on 2026-12-02 when built post-close (now=18:00 IST) for nightly retraining.
    pit = pd.DataFrame(
        [
            {
                "symbol": "INFY",
                "decision_timestamp": pd.Timestamp("2026-11-30 11:00:00", tz="Asia/Kolkata").tz_convert("UTC"),
                "news_direction_score": 0.6,
                "news_sentiment": 0.6,
                "event_impact_score": 0.8,
                "news_signal_strength": 0.7,
                "news_article_count": 1,
            },
            {
                "symbol": "MARKET",
                "decision_timestamp": pd.Timestamp("2026-11-30 08:30:00", tz="Asia/Kolkata").tz_convert("UTC"),
                "news_direction_score": -0.4,
                "news_sentiment": -0.4,
                "event_impact_score": 0.5,
                "news_signal_strength": 0.5,
                "news_article_count": 1,
            },
            {
                "symbol": "INFY",
                "decision_timestamp": pd.Timestamp("2026-12-02 10:30:00", tz="Asia/Kolkata").tz_convert("UTC"),
                "news_direction_score": -0.8,
                "news_sentiment": -0.8,
                "event_impact_score": 0.9,
                "news_signal_strength": 0.85,
                "news_article_count": 2,
            },
        ]
    )

    live_now = pd.Timestamp("2026-12-02 11:00:00", tz="Asia/Kolkata")
    live_ctx = DC.news_context_from_pit(pit, sessions, ["INFY", "TCS"], now_ist=live_now)
    infy_live = live_ctx.loc[live_ctx["symbol"] == "INFY"].set_index("date")
    # Pre-archive dates (before 2026-11-30) are absent -> NaN in ctx_asof
    assert pd.Timestamp("2026-11-27") not in infy_live.index
    assert infy_live.loc[pd.Timestamp("2026-11-30"), "news_cnt_1d"] == 0.0
    assert infy_live.loc[pd.Timestamp("2026-12-01"), "news_cnt_1d"] == 1.0
    assert infy_live.loc[pd.Timestamp("2026-12-01"), "news_sent_1d"] == 0.6
    assert infy_live.loc[pd.Timestamp("2026-12-02"), "news_cnt_1d"] == 2.0
    assert infy_live.loc[pd.Timestamp("2026-12-02"), "news_sent_1d"] == -0.8

    mkt_live = live_ctx.loc[live_ctx["symbol"] == "*"].set_index("date")
    assert mkt_live.loc[pd.Timestamp("2026-11-30"), "mkt_news_sent_1d"] == -0.4

    # Post-close rebuild for nightly retrain must NOT leak 2026-12-02 10:30 news onto 2026-12-02
    post_close = pd.Timestamp("2026-12-02 18:00:00", tz="Asia/Kolkata")
    train_ctx = DC.news_context_from_pit(pit, sessions, ["INFY", "TCS"], now_ist=post_close)
    infy_train = train_ctx.loc[train_ctx["symbol"] == "INFY"].set_index("date")
    assert infy_train.loc[pd.Timestamp("2026-12-02"), "news_cnt_1d"] == 0.0


def test_latest_completed_context_preserves_global_cues_when_stock_rows_present():
    merged = DC.merge_context(
        pd.DataFrame({"date": [pd.Timestamp("2026-12-02")], "symbol": ["*"], "g_spx_ret_1d": [0.012]}),
        pd.DataFrame({"date": [pd.Timestamp("2026-12-02")], "symbol": ["INFY"], "news_sent_ewm": [0.45]}),
    )
    glob, per = DC.latest_completed_context(merged, pd.Timestamp("2026-12-02"))
    assert glob["ctx_g_spx_ret_1d"] == 0.012
    # Stock dict must not contain NaN for global columns (otherwise entry.update overwrites glob)
    assert "ctx_g_spx_ret_1d" not in per["INFY"]
    assert per["INFY"]["ctx_news_sent_ewm"] == 0.45


def test_discover_ctx_columns_keeps_global_and_recent_news_columns():
    dates = pd.bdate_range("2026-01-01", periods=60)
    glob = pd.DataFrame({"date": dates, "symbol": ["*"] * len(dates), "g_spx_ret_1d": np.linspace(-0.01, 0.01, len(dates))})
    recent_dates = dates[-5:]
    stock = pd.DataFrame(
        {
            "date": np.repeat(recent_dates, 50),
            "symbol": np.tile([f"S{i:02d}" for i in range(50)], len(recent_dates)),
            "news_sent_ewm": 0.2,
            "news_cnt_1d": 1.0,
        }
    )
    merged = DC.merge_context(glob, stock)
    include = [c for c in merged.columns if c not in ("date", "symbol")]
    cols = F2.discover_ctx_columns([merged], min_share=0.2, include=include)
    assert "ctx_g_spx_ret_1d" in cols
    assert "ctx_news_sent_ewm" in cols
    assert "ctx_news_cnt_1d" in cols


def test_build_daily_context_cli_combines_live_news_and_nse_events(tmp_path):
    news_pit = tmp_path / "website_news_pit_2026.parquet"
    nse_news = tmp_path / "NEWS_ENRICHED_PIT_REPLAY_2026.parquet"
    nse_events = tmp_path / "EVENTS_FUNDAMENTALS_PIT_REPLAY_2026.parquet"
    out_pq = tmp_path / "daily_context.parquet"

    pd.DataFrame(
        [
            {
                "symbol": "SBIN",
                "decision_timestamp": pd.Timestamp("2026-11-28 08:30:00", tz="Asia/Kolkata").tz_convert("UTC"),
                "news_direction_score": 0.5,
                "news_sentiment": 0.5,
                "event_impact_score": 0.6,
                "news_signal_strength": 0.65,
                "news_article_count": 1,
            },
            {
                "symbol": "MARKET",
                "decision_timestamp": pd.Timestamp("2026-11-28 08:30:00", tz="Asia/Kolkata").tz_convert("UTC"),
                "news_direction_score": 0.25,
                "news_sentiment": 0.25,
                "event_impact_score": 0.3,
                "news_signal_strength": 0.3,
                "news_article_count": 1,
            },
        ]
    ).to_parquet(news_pit, index=False)

    pd.DataFrame(
        [
            {
                "symbol": "SBIN",
                "decision_timestamp": pd.Timestamp("2026-11-27 17:00:00", tz="Asia/Kolkata").tz_convert("UTC"),
                "news_available": 1,
            }
        ]
    ).to_parquet(nse_news, index=False)

    pd.DataFrame(
        [
            {
                "symbol": "SBIN",
                "decision_timestamp": pd.Timestamp("2026-11-27 17:00:00", tz="Asia/Kolkata").tz_convert("UTC"),
                "event_available": 1,
                "event_high_impact": 1,
            }
        ]
    ).to_parquet(nse_events, index=False)

    rc = BDC.main(
        [
            "--start", "2026-11-25",
            "--end", "2026-12-02",
            "--no-global",
            "--news-pit-parquet", str(news_pit),
            "--nse-news-parquet", str(nse_news),
            "--nse-events-parquet", str(nse_events),
            "--out", str(out_pq),
        ]
    )
    assert rc == 0
    df = pd.read_parquet(out_pq)
    assert {"news_cnt_1d", "news_sent_ewm", "mkt_news_sent_ewm", "nse_ann_cnt_1d", "nse_high_impact_1d"}.issubset(df.columns)
    glob, per = DC.latest_completed_context(df, pd.Timestamp("2026-12-01"))
    assert "ctx_mkt_news_sent_ewm" in glob
    assert per["SBIN"]["ctx_nse_high_impact_1d"] >= 0.0
