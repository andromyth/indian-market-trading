from __future__ import annotations

from datetime import date, datetime, timezone
import pandas as pd

from market_watchlist import (
    build_alias_map,
    build_stock_watchlist,
    extract_mentions,
    normalize_text,
    target_session_date,
)


def _universe() -> pd.DataFrame:
    return pd.DataFrame({
        "SYMBOL": ["RELIANCE", "TCS", "INFY", "SBIN"],
        "NAME OF COMPANY": [
            "Reliance Industries Limited",
            "Tata Consultancy Services Limited",
            "Infosys Limited",
            "State Bank of India",
        ],
    })


def test_alias_map_matches_official_symbols_and_company_names():
    aliases = build_alias_map(_universe())
    assert "RELIANCE INDUSTRIES" in aliases
    assert aliases["RELIANCE INDUSTRIES"]["symbol"] == "RELIANCE"
    assert "TATA CONSULTANCY SERVICES" in aliases
    assert aliases["TATA CONSULTANCY SERVICES"]["symbol"] == "TCS"
    assert extract_mentions("TCS and Reliance Industries in focus", aliases) == [
        "RELIANCE", "TCS"
    ]


def test_normalization_removes_markup_and_punctuation():
    assert normalize_text("Tata Consultancy Services Ltd.") == "TATA CONSULTANCY SERVICES LTD"


def test_watchlist_ranks_by_independent_publisher_support_and_links_articles():
    universe = _universe()
    articles = [
        {
            "title": "TCS, Reliance Industries among stocks to watch",
            "text": "TCS, Reliance Industries among stocks to watch",
            "url": "https://example.com/a",
            "publisher": "Moneycontrol",
            "domain": "moneycontrol.com",
            "published_utc": "2026-10-10T09:00:00+00:00",
            "published_at": datetime(2026, 10, 10, 9, 0, tzinfo=timezone.utc),
        },
        {
            "title": "Tata Consultancy Services in focus before results",
            "text": "Tata Consultancy Services in focus before results",
            "url": "https://example.org/b",
            "publisher": "Economic Times",
            "domain": "economictimes.indiatimes.com",
            "published_utc": "2026-10-10T10:00:00+00:00",
            "published_at": datetime(2026, 10, 10, 10, 0, tzinfo=timezone.utc),
        },
    ]
    result = build_stock_watchlist(
        universe,
        {"articles": articles, "sources": [], "checked_at_utc": "2026-10-10T10:01:00+00:00"},
        max_stocks=5,
    )
    assert result["status"] == "PASS"
    assert result["stocks"][0]["symbol"] == "TCS"
    assert result["stocks"][0]["source_count"] == 2
    assert result["stocks"][0]["mention_count"] == 2
    assert {a["url"] for a in result["stocks"][0]["headlines"]} == {
        "https://example.com/a", "https://example.org/b"
    }


def test_no_source_mentions_does_not_invent_default_stocks():
    result = build_stock_watchlist(
        _universe(),
        {"articles": [], "sources": [], "checked_at_utc": "2026-10-10T10:01:00+00:00"},
    )
    assert result["status"] == "NO_SOURCE_MATCHES"
    assert result["stocks"] == []
    assert "No fallback stocks were invented" in result["message"]


def test_target_session_respects_weekends_and_exchange_holidays():
    saturday = datetime(2026, 10, 10, 11, 0, tzinfo=timezone.utc)
    assert target_session_date(saturday).isoformat() == "2026-10-12"

    # Monday is explicitly holiday; the next watchlist target becomes Tuesday.
    assert target_session_date(
        saturday, holidays={date(2026, 10, 12)}
    ).isoformat() == "2026-10-13"

    monday_preopen = datetime(2026, 10, 12, 1, 0, tzinfo=timezone.utc)
    assert target_session_date(monday_preopen).isoformat() == "2026-10-12"


def test_alias_map_matches_exchange_context_and_smallcap_names():
    small_universe = pd.DataFrame({
        "SYMBOL": ["BEL", "FOCUS", "KTKBANK"],
        "NAME OF COMPANY": [
            "Bharat Electronics Limited",
            "Focus Lighting and Fixtures Limited",
            "Karnataka Bank Limited",
        ],
    })
    aliases = build_alias_map(small_universe)
    assert extract_mentions("NSE: BEL bags defence order reported by regional portal", aliases) == ["BEL"]
    assert extract_mentions("BEL shares gain 4% after work order announcement", aliases) == ["BEL"]
    assert extract_mentions("Focus Lighting and Fixtures wins retail contract", aliases) == ["FOCUS"]
    # Generic 3-letter words without exchange/share context do not trigger false positives.
    assert extract_mentions("Markets are open for business today", aliases) == []


def test_watchlist_includes_regional_and_open_web_sources():
    from market_watchlist import WATCHLIST_SOURCES

    domains = {src[1] for src in WATCHLIST_SOURCES}
    assert "*" in domains
    assert "tradebrains.in" in domains
    assert "goodreturns.in" in domains
    assert "thehindubusinessline.com" in domains


def test_recent_news_merges_sources_and_rejects_stale_future_and_invalid():
    from market_watchlist import merge_recent_news
    now = datetime(2026, 12, 30, 4, tzinfo=timezone.utc)
    def article(title, url, stamp, publisher="Reuters"):
        return dict(title=title, url=url, published_utc=stamp, publisher=publisher)
    rows = [
        article("TCS wins contract - Reuters", "https://example.com/1", "2026-12-30T03:00:00Z"),
        article("TCS wins contract", "https://example.com/2", "2026-12-29T03:00:00Z"),
        article("TCS announces results", "https://example.com/3", "2026-12-29T03:00:00Z"),
        article("Future", "https://example.com/4", "2026-12-31T00:00:00Z"),
        article("Old", "https://example.com/5", "2026-11-01T00:00:00Z"),
        article("Broken", "javascript:alert(1)", "2026-12-30T03:00:00Z"),
        article("Undated", "https://example.com/6", ""),
    ]
    assert [row["url"] for row in merge_recent_news(rows, now=now)] == [
        "https://example.com/1", "https://example.com/3"]
    assert len(merge_recent_news(rows, now=now, dedupe_titles=False)) == 3
    assert merge_recent_news([], now=now) == []


def test_archive_news_conversion_filters_and_keeps_company_text():
    from market_watchlist import archive_news_articles
    now = datetime(2026, 12, 30, 4, tzinfo=timezone.utc)
    frame = pd.DataFrame({
        "title": ["Contract notice", "Old notice", "Invalid"],
        "summary": ["Tata Consultancy Services lands a contract", None, None],
        "url": ["https://example.com/a", "https://example.com/b", None],
        "publisher": ["NSE", "NSE", None],
        "published_at_utc": pd.to_datetime(["2026-12-29", "2026-11-01", "2026-12-30"], utc=True),
    })
    rows = archive_news_articles(frame, now=now)
    assert len(rows) == 1 and rows[0]["publisher"] == "NSE"
    assert extract_mentions(rows[0]["text"], build_alias_map(_universe())) == ["TCS"]
    assert archive_news_articles(pd.DataFrame(), now=now) == []


def test_symbol_news_multiple_queries_dedup_and_stock_verification(monkeypatch):
    from types import SimpleNamespace
    from market_watchlist import fetch_symbol_news_articles
    import market_watchlist as mw
    now = datetime(2026, 12, 30, 4, tzinfo=timezone.utc)
    stamp = now.utctimetuple()
    queries = []
    class Response:
        content = b"rss"
        def raise_for_status(self):
            return None
    def get(url, **kwargs):
        queries.append(url)
        return Response()
    entries = [
        {"title": "TCS wins contract", "link": "https://example.com/a", "published_parsed": stamp},
        {"title": "Tata Consultancy Services announces results", "link": "https://example.com/b", "published_parsed": stamp},
        {"title": "Infosys announces results", "link": "https://example.com/c", "published_parsed": stamp},
        {"title": "TCS old undated news", "link": "https://example.com/d"},
    ]
    monkeypatch.setattr(mw.requests, "get", get)
    monkeypatch.setattr(mw.feedparser, "parse", lambda _: SimpleNamespace(entries=entries))
    rows = fetch_symbol_news_articles("TCS", "Tata Consultancy Services Limited", now, max_items=60)
    assert len(queries) == 3
    assert {row["url"] for row in rows} == {"https://example.com/a", "https://example.com/b"}
    assert fetch_symbol_news_articles("", now=now) == []


def test_watchlist_expanded_headline_limit():
    now = datetime(2026, 12, 30, 4, tzinfo=timezone.utc)
    articles = [{"title": f"TCS company update {i}", "text": "TCS",
                 "url": f"https://example.com/{i}", "publisher": "NSE",
                 "published_utc": now.isoformat(), "published_at": now} for i in range(12)]
    result = build_stock_watchlist(_universe(), {"articles": articles}, max_headlines=25)
    assert len(result["stocks"][0]["headlines"]) == 12
    assert len(build_stock_watchlist(_universe(), {"articles": articles})["stocks"][0]["headlines"]) == 3
