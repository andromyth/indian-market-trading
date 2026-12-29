from datetime import datetime, timedelta, timezone

import json as jsonlib

import pandas as pd

from market_news_pit_collector import (
    build_pit_layer,
    collect_sources,
    merge_article_archive,
)


class _FakeAnalyzer:
    def polarity_scores(self, _text):
        return {"compound": 0.42}


def _article(now):
    published = now - timedelta(minutes=20)
    return {
        "article_id": "article-1",
        "title": "State Bank of India announces quarterly performance",
        "summary": "The lender reported business updates.",
        "url": "https://example.com/sbin-story",
        "publisher": "Economic Times",
        "source_id": "economic_times_stocks",
        "source_domain": "economictimes.indiatimes.com",
        "source_method": "publisher_rss",
        "source_weight": 0.95,
        "published_at_utc": published.isoformat(),
        "publication_time_quality": "FEED_TIMESTAMP",
    }


def test_news_availability_is_not_backdated_before_first_seen():
    now = datetime(2026, 10, 16, 4, 0, tzinfo=timezone.utc)
    article = _article(now)
    archive = merge_article_archive(
        pd.DataFrame(), [article], now, analyzer=_FakeAnalyzer()
    )

    published = pd.Timestamp(article["published_at_utc"])
    available = pd.to_datetime(archive.iloc[0]["available_at_utc"], utc=True)
    assert published < available
    assert available == pd.Timestamp(now)
    assert archive.iloc[0]["sentiment_compound"] == 0.42


def test_pit_layer_matches_verified_nse_symbol_and_keeps_market_context():
    now = datetime(2026, 10, 16, 4, 0, tzinfo=timezone.utc)
    article = _article(now)
    archive = merge_article_archive(
        pd.DataFrame(), [article], now, analyzer=_FakeAnalyzer()
    )
    aliases = {
        "STATE BANK OF INDIA": {
            "symbol": "SBIN",
            "alias": "STATE BANK OF INDIA",
        },
        "SBIN": {"symbol": "SBIN", "alias": "SBIN"},
    }

    pit = build_pit_layer(archive, aliases, now_utc=now)
    row = pit.loc[pit["symbol"].eq("SBIN")].iloc[0]

    assert row["news_available"] == 1.0
    assert row["news_sentiment"] == 0.42
    assert pd.Timestamp(row["decision_timestamp"]) == pd.Timestamp(now)
    assert set(pit["symbol"]) == {"SBIN"}


def test_collect_sources_reports_each_feed_without_failing_the_batch():
    now = datetime(2026, 10, 16, 4, 0, tzinfo=timezone.utc)
    configured = (
        {
            "source_id": "good", "publisher": "Good Publisher",
            "domain": "good.example", "url": "https://good.example/rss",
            "method": "publisher_rss", "source_weight": 0.9, "required": True,
        },
        {
            "source_id": "bad", "publisher": "Bad Publisher",
            "domain": "bad.example", "url": "https://bad.example/rss",
            "method": "publisher_rss", "source_weight": 0.8, "required": False,
        },
    )

    def fake_fetch(source, _now):
        if source["source_id"] == "bad":
            raise RuntimeError("source unavailable")
        return {
            "source_id": source["source_id"],
            "publisher": source["publisher"],
            "domain": source["domain"],
            "url": source["url"],
            "method": source["method"],
            "required": source["required"],
            "status": "PASS",
            "article_count": 1,
            "error": None,
            "articles": [{"article_id": "good-1", "title": "headline"}],
        }

    articles, status = collect_sources(configured, now_utc=now, fetcher=fake_fetch)

    assert len(articles) == 1
    assert status[0]["source_id"] == "good"
    assert status[0]["status"] == "PASS"
    assert status[1]["source_id"] == "bad"
    assert status[1]["status"] == "ERROR"


def test_financial_news_classifier_uses_finance_context_and_impact():
    from market_news_pit_collector import classify_financial_news

    positive = classify_financial_news(
        "SBIN wins order contract and beats estimates in strong results",
        sentiment_score=0.0,
        source_weight=0.95,
    )
    negative = classify_financial_news(
        "Regulator imposes penalty after accounting fraud investigation",
        sentiment_score=0.0,
        source_weight=0.95,
    )

    assert positive["news_signal"] == "NEWS_BUY_BIAS"
    assert positive["news_event_category"] in {"ORDER_CONTRACT", "EARNINGS_RESULTS"}
    assert positive["news_direction_score"] > 0
    assert negative["news_signal"] == "NEWS_SELL_BIAS"
    assert negative["news_event_category"] == "FRAUD_REGULATORY"
    assert negative["event_impact_score"] >= 0.95


def test_financial_news_classifier_does_not_treat_cleared_fraud_allegation_as_bearish():
    from market_news_pit_collector import classify_financial_news

    result = classify_financial_news(
        "Company cleared of fraud allegations after regulator closes probe",
        sentiment_score=0.0,
        source_weight=0.9,
    )

    assert result["news_signal"] != "NEWS_SELL_BIAS"
    assert "negation_or_exoneration_detected" in result["news_signal_reason"]


def test_semantic_news_analysis_uses_validated_gemini_signal_in_pit_layer():
    from market_news_pit_collector import analyze_pending_articles_with_gemini

    now = datetime(2026, 10, 16, 4, 0, tzinfo=timezone.utc)
    article = _article(now)
    article["title"] = "State Bank of India faces a major regulatory penalty after fraud investigation"
    article["summary"] = "Regulator imposed a fine following an accounting investigation."
    archive = merge_article_archive(
        pd.DataFrame(), [article], now, analyzer=_FakeAnalyzer()
    )

    class _Response:
        def raise_for_status(self):
            return None

        def json(self):
            return {
                "candidates": [{
                    "content": {
                        "parts": [{
                            "text": jsonlib.dumps({
                                "articles": [{
                                    "article_id": "article-1",
                                    "event_category": "FRAUD_REGULATORY",
                                    "direction_score": -0.82,
                                    "impact_score": 0.96,
                                    "confidence": 0.91,
                                    "relevance_score": 0.98,
                                    "summary": "A serious regulatory event could weigh on the bank.",
                                    "rationale": "The headline describes a penalty and fraud investigation.",
                                    "evidence": ["regulatory penalty", "fraud investigation"],
                                }]
                            })
                        }]
                    }
                }]
            }

    def fake_post(url, headers, json, timeout):
        assert "models/gemini-2.5-flash:generateContent" in url
        assert headers["x-goog-api-key"] == "test-key"
        assert timeout == (5, 45)
        submitted = jsonlib.loads(json["contents"][0]["parts"][0]["text"].split("\n\n", 1)[1])
        assert submitted["articles"][0]["article_id"] == "article-1"
        return _Response()

    enriched, stats = analyze_pending_articles_with_gemini(
        archive, api_key="test-key", request_fn=fake_post, max_articles=10, batch_size=20
    )
    aliases = {
        "STATE BANK OF INDIA": {"symbol": "SBIN", "alias": "STATE BANK OF INDIA"},
        "SBIN": {"symbol": "SBIN", "alias": "SBIN"},
    }
    pit = build_pit_layer(enriched, aliases, now_utc=now)
    row = pit.loc[pit["symbol"].eq("SBIN")].iloc[0]

    assert stats["mode"] == "GEMINI_SEMANTIC_WITH_HEURISTIC_FALLBACK"
    assert stats["analyzed_count"] == 1
    assert enriched.iloc[0]["semantic_analysis_status"] == "PASS"
    assert row["news_analysis_method"] == "GEMINI_SEMANTIC"
    assert row["news_signal"] == "NEWS_SELL_BIAS"
    assert row["news_direction_score"] == -0.82
    assert row["news_event_category"] == "FRAUD_REGULATORY"
    assert row["news_semantic_confidence"] == 0.91


def test_semantic_news_analysis_falls_back_cleanly_without_api_key(monkeypatch):
    from market_news_pit_collector import analyze_pending_articles_with_gemini

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    frame = pd.DataFrame([{
        "article_id": "article-no-key",
        "title": "Company announces quarterly results",
        "summary": "Results were in line with expectations.",
    }])
    enriched, stats = analyze_pending_articles_with_gemini(frame, api_key="")

    assert stats["mode"] == "HEURISTIC_FALLBACK_NO_API_KEY"
    assert stats["api_key_configured"] is False
    assert enriched.loc[0, "semantic_analysis_status"] == ""


def test_collector_includes_regional_open_web_and_nse_announcement_sources():
    from market_news_pit_collector import SOURCES, fetch_source

    methods = {s["method"] for s in SOURCES}
    source_ids = {s["source_id"] for s in SOURCES}
    assert "open_web_event_rss" in methods
    assert "niche_portal_rss" in methods
    assert "regional_portal_rss" in methods
    assert "nse_corporate_announcements" in source_ids

    nse_src = next(s for s in SOURCES if s["source_id"] == "nse_corporate_announcements")
    assert nse_src["required"] is False
    assert nse_src["method"] == "nse_api"
    # Verify custom non-live failure doesn't raise
    res = fetch_source({**nse_src, "url": "http://127.0.0.1:9/unreachable"}, now_utc=datetime(2026, 10, 16, 4, 0, tzinfo=timezone.utc))
    assert res["status"] in {"ERROR", "NO_RECENT_ARTICLES"}


def test_tier_one_calls_and_strict_pit_veto():
    from market_news_pit_collector import classify_financial_news
    from all_nse_delivery_model import apply_giant_house_guard

    now = datetime(2026, 12, 28, 4, tzinfo=timezone.utc)
    aliases = {"STATE BANK OF INDIA": {"symbol": "SBIN"}, "INFOSYS": {"symbol": "INFY"}}
    headlines = [
        "JPMorgan maintains Underweight on State Bank of India, target price of ₹1,200.50",
        "Kotak Securities maintains Sell rating on Infosys, cuts target to Rs 980",
        "UBS upgrades to buy State Bank of India, target ₹1,500",
        "Goldman Sachs downgrades Infosys, target ₹800",
    ]
    articles = pd.DataFrame([dict(_article(now), title=h, article_id=str(i), close=1000,
                                  first_seen_at_utc=now, available_at_utc=now + timedelta(seconds=int(i == 3)))
                             for i, h in enumerate(headlines)])
    pit = build_pit_layer(articles, aliases, now_utc=now)
    assert len(pit) == 2
    stocks = pd.DataFrame({"symbol": ["SBIN", "INFY"], "close": [1000, 1000], "blend_score": [.1, .2]})
    checked = apply_giant_house_guard(stocks, pit, now)
    assert checked.brokerage_house.tolist() == ["JPMorgan", "Kotak Securities"]
    assert checked.brokerage_tier.tolist() == ["GIANT_GLOBAL", "GIANT_DOMESTIC"]
    assert checked.brokerage_target_price.tolist() == [1200.5, 980]
    assert checked.giant_house_signal.tolist() == [-1, -1]
    assert checked.news_guard_status.tolist() == ["VETO_GIANT_HOUSE_NEG"] * 2
    assert apply_giant_house_guard(stocks, pit, now - timedelta(seconds=1)).brokerage_house.eq("").all()
    assert build_pit_layer(articles.assign(first_seen_at_utc=now + timedelta(seconds=1)),
                           aliases, now_utc=now).empty
    assert classify_financial_news("Citi cuts revenue guidance")["giant_house_signal"] == -1
    assert classify_financial_news("CLSA flags ED search")["giant_house_signal"] == -1
    assert classify_financial_news("Nomura issues profit warning")["giant_house_signal"] == -1
    assert classify_financial_news("New cities report fraud")["brokerage_tier"] == "NONE"
    assert classify_financial_news("JP Morgan overweight, target Rs. 1,150", close=1000)[
        "brokerage_implied_upside_pct"] > 14.99


def test_news_window_holidays_conflicts_bounds_and_future():
    from all_nse_delivery_model import apply_giant_house_guard

    now = pd.Timestamp("2026-12-28T04:00:00Z")
    stocks = pd.DataFrame({"symbol": list("ABCD"), "close": 100, "blend_score": [.1, .11, .12, .14]})
    # Dec 25 is a holiday. Dec 18 after 04:00 UTC is still inside the rolling window.
    news = pd.DataFrame({
        "symbol": list("AABCDE"),
        "news_title": ["HSBC sell", "BofA upgrades to buy target ₹150", "Bank of America buy target ₹115",
                       "ICICI Securities buy target ₹125", "UBS buy target ₹114.99", "Citi sell"],
        "available_at_utc": [pd.Timestamp("2026-12-18T05:00Z")] + [now] * 5,
    })
    news.loc[5, "symbol"] = "B"
    news.loc[5, "available_at_utc"] = now + pd.Timedelta(seconds=1)
    base = apply_giant_house_guard(stocks, news, now)
    assert base.blend_score.equals(stocks.blend_score)
    assert base.loc[0, "brokerage_house"] == "HSBC"
    assert base.loc[1, "brokerage_house"] == "BofA"
    enhanced = apply_giant_house_guard(stocks, news, now, enable_giant_house_boost=True)
    import numpy as np
    np.testing.assert_allclose(enhanced.giant_house_boost, [0, .004, .0034, 0])
    wide = apply_giant_house_guard(stocks.assign(blend_score=[0., 1., 2., 3.]), news, now,
                                   enable_giant_house_boost=True)
    assert wide.giant_house_boost.max() == .015
    tied = apply_giant_house_guard(stocks.assign(blend_score=.2), news, now, enable_giant_house_boost=True)
    assert tied.giant_house_boost.eq(0).all()
    news.loc[0, "available_at_utc"] = pd.Timestamp("2026-12-18T03:59Z")
    assert apply_giant_house_guard(stocks, news, now).loc[0, "giant_house_signal"] == 1


def test_brokerage_target_and_neutral_examples():
    from market_news_pit_collector import classify_financial_news

    assert classify_financial_news("Kotak Sell rating on Infy")["brokerage_tier"] == "GIANT_DOMESTIC"
    assert classify_financial_news("Kotak Mahindra Bank reports results")["brokerage_tier"] == "NONE"
    assert classify_financial_news("Citi cuts target from ₹1,700 to ₹1,300.")["brokerage_target_price"] == 1300
    assert pd.isna(classify_financial_news("CLSA guidance cut, growth target 15%")["brokerage_target_price"])
    assert classify_financial_news("HSBC no evidence of fraud")["giant_house_signal"] == 0


def test_issuer_denial_and_block_sale_do_not_trigger_legacy_veto():
    from all_nse_delivery_model import apply_giant_house_guard

    now = pd.Timestamp("2026-12-29 09:15", tz="Asia/Kolkata")
    stocks = pd.DataFrame({"symbol": ["IIFL", "PAYTM"], "close": 100., "blend_score": .1})
    news = pd.DataFrame({
        "symbol": stocks.symbol, "decision_timestamp": now,
        "news_title": ["No income-tax order imposing any penalty, clarifies IIFL Finance",
                       "Investors sell shares in Paytm block deal. Morgan Stanley participates"],
        "news_event_category": ["FRAUD_REGULATORY", "GENERAL_MARKET"],
    })
    result = apply_giant_house_guard(stocks, news, now)
    assert result.news_guard_status.eq("PASS").all()
    assert result.giant_house_signal.eq(0).all()
