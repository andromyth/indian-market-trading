"""Market/news data adapters used by the dashboard.

NSE is the primary data layer for NSE-listed equities. Dhan may be used for
execution-grade live fields only when configured, while public providers are
reference-only fallbacks and are never silently labelled as NSE data.

No order execution is included.
"""
from __future__ import annotations

import os
import datetime as dt
from zoneinfo import ZoneInfo

try:
    from nse_data_layer import (
    fetch_equity_history,
    fetch_intraday_1m_current,
    fetch_quote,
    fetch_nse_bulk_symbol_history,
    fetch_index_history,
    nse_last_diagnostic,
    resolve_symbol_alias,
)
except Exception:
    fetch_equity_history = fetch_intraday_1m_current = fetch_quote = nse_last_diagnostic = None
    _FALLBACK_RENAME_MAP = {"ZOMATO": "ETERNAL", "TATAMOTORS": "TMPV"}

    def resolve_symbol_alias(symbol: str) -> str:
        raw = str(symbol or "").strip().upper()
        for suffix in (".NS", ".BO"):
            if raw.endswith(suffix):
                root = raw[: -len(suffix)]
                return f"{_FALLBACK_RENAME_MAP.get(root, root)}{suffix}"
        return _FALLBACK_RENAME_MAP.get(raw, raw)

import feedparser
import requests
import pandas as pd

try:
    from dhan_client import DhanConfig, historical_daily, historical_intraday, resolve_equity_symbol, get_access_token
except Exception:
    DhanConfig = None
    historical_daily = historical_intraday = resolve_equity_symbol = get_access_token = None

try:
    from indstocks_client import (
        configured as indstocks_configured,
        historical as indstocks_historical,
        historical_1m as indstocks_historical_1m,
        latest_price as indstocks_latest_price,
    )
except Exception:
    indstocks_configured = indstocks_historical = None
    indstocks_historical_1m = indstocks_latest_price = None

NEWS_FEEDS = [
    "https://economictimes.indiatimes.com/markets/stocks/rssfeeds/2146842.cms",
    "https://www.livemint.com/rss/markets",
    "https://www.business-standard.com/rss/markets-106.rss",
    "https://news.google.com/rss/search?q=(NSE+OR+BSE)+(shares+OR+order+OR+results+OR+dividend+OR+smallcap+OR+midcap)+India+when:4d&hl=en-IN&gl=IN&ceid=IN:en",
]

IST = ZoneInfo("Asia/Kolkata")
MARKET_OPEN = dt.time(9, 15)
MARKET_CLOSE = dt.time(15, 30)
BENCHMARK_TICKER = "^NSEI"

INDEX_TICKER_MAP = {
    "^NSEI": "NIFTY",
    "^NSEBANK": "BANKNIFTY",
}

# Generic aliases help stock-news matching when publishers use the company name
# instead of the exchange ticker. Extend this map as needed.
SYMBOL_ALIASES = {
    "BHARTIARTL": ["bharti airtel", "airtel", "bharti airtel ltd", "bharti airtel limited"],
    "RELIANCE": ["reliance industries", "reliance industries ltd", "ril"],
    "TCS": ["tata consultancy services", "tcs ltd", "tcs"],
    "INFY": ["infosys", "infosys ltd"],
    "HDFCBANK": ["hdfc bank", "hdfc bank ltd"],
    "ICICIBANK": ["icici bank", "icici bank ltd"],
    "SBIN": ["state bank of india", "sbi", "sbi bank"],
    "ITC": ["itc ltd", "itc limited", "itc"],
}

NSE_BASE = "https://www.nseindia.com"
_NSE_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
    "Accept": "*/*",
    "Referer": "https://www.nseindia.com/option-chain",
}
_nse_session: requests.Session | None = None


def market_is_open(now: dt.datetime | None = None) -> bool:
    """Rough NSE cash-market hours check in IST; holidays are not checked."""
    local = now.astimezone(IST) if now and now.tzinfo else (now or dt.datetime.now(IST))
    if local.weekday() >= 5:
        return False
    return MARKET_OPEN <= local.time() <= MARKET_CLOSE


def _dhan_configured() -> bool:
    try:
        cfg = DhanConfig.from_env()
        return bool(cfg.client_id and get_access_token(cfg))
    except Exception:
        return False


def _period_days(period: str) -> int:
    p = str(period).lower().strip()
    if p.endswith("y"):
        return int(float(p[:-1]) * 365)
    if p.endswith("mo"):
        return int(float(p[:-2]) * 30)
    if p.endswith("d"):
        return int(float(p[:-1]))
    return 365


def _dhan_history(symbol: str, period: str, interval: str):
    cfg = DhanConfig.from_env()
    info = resolve_equity_symbol(symbol)
    end = dt.datetime.now(IST)
    start = end - dt.timedelta(days=_period_days(period))
    if interval in {"1d", "1D", "day", "D"}:
        df = historical_daily(cfg, info["security_id"], start.date().isoformat(), (end.date() + dt.timedelta(days=1)).isoformat())
    else:
        # Dashboard intraday uses 1m/5m; a normal intraday request is limited by Dhan to a 90-day window.
        minutes = {"1m": 1, "5m": 5, "15m": 15, "25m": 25, "60m": 60}
        iv = minutes.get(str(interval).lower(), 5)
        try:
            from dhan_client import historical_intraday_range
            df = historical_intraday_range(cfg, info["security_id"], iv, start, end)
        except Exception:
            df = historical_intraday(cfg, info["security_id"], iv, start.strftime("%Y-%m-%d %H:%M:%S"), end.strftime("%Y-%m-%d %H:%M:%S"))
    return df


def _normalize_historical_frame(df):
    """Normalize provider-specific OHLC(V) shapes for all dashboard callers.

    Defensive boundary: provider frames may be flat, MultiIndex, or contain
    lower-case/alternate field names. This function must never depend on an
    external variable named ``x`` and must return either a valid canonical
    frame or an empty frame.
    """
    if df is None or getattr(df, "empty", True):
        return pd.DataFrame()

    frame = df.copy()

    # Flatten Yahoo-style MultiIndex columns deterministically.  Some Yahoo
    # responses use (field, ticker), others (ticker, field).
    try:
        columns = frame.columns
        if isinstance(columns, pd.MultiIndex):
            field_names = {
                "open", "high", "low", "close", "adj close",
                "adj_close", "volume", "ltp", "vol"
            }
            chosen_level = None
            for level in range(columns.nlevels):
                values = {
                    str(v).strip().lower()
                    for v in columns.get_level_values(level)
                }
                if values & field_names:
                    chosen_level = level
                    break

            if chosen_level is not None:
                frame.columns = [
                    str(v).strip()
                    for v in columns.get_level_values(chosen_level)
                ]
            else:
                frame.columns = [
                    "_".join(
                        str(v).strip()
                        for v in tup
                        if str(v).strip()
                    )
                    for tup in columns.to_list()
                ]
        else:
            frame.columns = [str(c).strip() for c in columns]
    except Exception:
        # Final conservative fallback: stringified columns. Never let a
        # provider column-shape problem crash the dashboard.
        frame.columns = [str(c).strip() for c in frame.columns]

    column_keys = {str(column).strip().lower() for column in frame.columns}
    aliases = {
        "open": "Open",
        "open price": "Open",
        "high": "High",
        "high price": "High",
        "low": "Low",
        "low price": "Low",
        "close": "Close",
        "close price": "Close",
        "adj close": "Close",
        "adj_close": "Close",
        "ltp": "Close",
        "last price": "Close",
        "lastprice": "Close",
        "volume": "Volume",
        "vol": "Volume",
        "total traded quantity": "Volume",
        "traded quantity": "Volume",
    }
    # The official NSE security-wise report contains both "Last Price" and
    # "Close Price". Prefer the authoritative "Close Price" field where both
    # are present; otherwise retain the existing Last Price fallback.
    if "close price" in column_keys:
        aliases.pop("last price", None)
        aliases.pop("lastprice", None)

    rename = {}
    for column in frame.columns:
        key = str(column).strip().lower()
        if key in aliases:
            rename[column] = aliases[key]
    frame = frame.rename(columns=rename)

    # Yahoo can return both Close and Adj Close. Once both are renamed,
    # remove duplicate canonical labels after choosing the first finite value
    # per row, so callers always receive scalar OHLCV columns.
    for field in ["Open", "High", "Low", "Close", "Volume"]:
        positions = [i for i, name in enumerate(frame.columns) if str(name) == field]
        if positions:
            candidates = pd.concat(
                [pd.to_numeric(frame.iloc[:, i], errors="coerce") for i in positions],
                axis=1,
            ).replace([float("inf"), float("-inf")], float("nan"))
            resolved = candidates.bfill(axis=1).iloc[:, 0]
            keep_positions = [
                i for i, name in enumerate(frame.columns) if str(name) != field
            ]
            frame = frame.iloc[:, keep_positions].copy()
            frame[field] = resolved
    frame = frame.loc[:, ~frame.columns.duplicated(keep="first")]
    lower_names = pd.Index([str(col).strip().lower() for col in frame.columns])
    if lower_names.duplicated().any():
        frame = frame.loc[:, ~lower_names.duplicated(keep="first")].copy()

    if "Close" not in frame.columns:
        # Handle any remaining case where Adj Close survived under its original
        # spelling after an unusual provider response.
        for candidate in list(frame.columns):
            if str(candidate).strip().lower() in {"adj close", "adj_close"}:
                value = frame[candidate]
                if isinstance(value, pd.DataFrame):
                    value = value.iloc[:, 0]
                frame["Close"] = pd.to_numeric(value, errors="coerce")
                break

    if "Volume" not in frame.columns:
        frame["Volume"] = float("nan")

    required = ["Open", "High", "Low", "Close"]
    if any(column not in frame.columns for column in required):
        return pd.DataFrame()

    try:
        index = pd.to_datetime(frame.index, errors="coerce")
        frame.index = index
        frame = frame[~frame.index.isna()]
    except Exception:
        # Keep the frame if the provider uses a non-datetime index.
        pass

    return frame.sort_index()


def _local_persistent_history(symbol: str, period: str, interval: str):
    """Best-effort local/Drive-backed history before public-provider fallback."""
    try:
        from free_data import local_history_provider
        df = local_history_provider(symbol, period=period, interval=interval)
        if df is not None and not df.empty:
            return _normalize_historical_frame(df)
    except Exception:
        pass
    return pd.DataFrame()


def _yahoo_period_bounds(period: str, interval: str):
    """Return epoch bounds for Yahoo's public chart endpoint."""
    end = dt.datetime.now(dt.timezone.utc)
    days = _period_days(period)
    # Yahoo limits 1m intraday history; keep the requested period but cap it
    # conservatively so the endpoint responds quickly instead of retrying.
    if str(interval).lower() in {"1m", "1min"}:
        days = min(days, 7)
    elif str(interval).lower() in {"2m", "5m", "15m", "30m", "60m", "90m", "1h"}:
        days = min(days, 60)
    start = end - dt.timedelta(days=days)
    return int(start.timestamp()), int(end.timestamp())


def _yahoo_chart_history(symbol: str, period: str, interval: str):
    """Fetch Yahoo Finance chart data with dual-host fallback.

    Yahoo's chart service is used only as the non-NSE fallback. query2 is
    attempted first because some hosted environments route query1 poorly.
    """
    symbol = resolve_symbol_alias(symbol)
    period1, period2 = _yahoo_period_bounds(period, interval)
    params = {
        "period1": period1,
        "period2": period2,
        "interval": str(interval).lower().replace("min", "m"),
        "events": "history",
        "includeAdjustedClose": "true",
    }
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (X11; Linux x86_64) "
            "AppleWebKit/537.36 Chrome/140 Safari/537.36"
        ),
        "Accept": "application/json,text/plain,*/*",
    }

    for host in ("query2.finance.yahoo.com", "query1.finance.yahoo.com"):
        url = f"https://{host}/v8/finance/chart/{symbol}"
        try:
            response = requests.get(
                url,
                params=params,
                headers=headers,
                timeout=(5, 15),
            )
            response.raise_for_status()
            payload = response.json()
            result = (payload.get("chart") or {}).get("result") or []
            if not result:
                continue

            result0 = result[0]
            timestamps = result0.get("timestamp") or []
            indicators = result0.get("indicators") or {}
            quote_list = indicators.get("quote") or []
            if not timestamps or not quote_list:
                continue

            quote = quote_list[0]
            frame = pd.DataFrame(
                {
                    "Open": quote.get("open", []),
                    "High": quote.get("high", []),
                    "Low": quote.get("low", []),
                    "Close": quote.get("close", []),
                    "Volume": quote.get("volume", []),
                },
                index=pd.to_datetime(timestamps, unit="s", utc=True),
            )

            adj_list = indicators.get("adjclose") or []
            adj = adj_list[0].get("adjclose", []) if adj_list else []
            if len(adj) == len(frame):
                frame["Adj Close"] = adj

            frame.index.name = "Datetime"
            normalized = _normalize_historical_frame(frame)
            if not normalized.empty:
                return normalized
        except Exception:
            continue

    return pd.DataFrame()


def fetch_live_intraday_1m(symbol: str, days: int = 3) -> tuple[pd.DataFrame, str]:
    """Return the fastest available live 1-minute NSE-equity frame and provenance.

    Dhan is tried first when configured, then Yahoo Finance. NSE is handled
    separately by the primary caller so its provenance remains distinct.
    """
    ticker = resolve_symbol_alias(str(symbol).strip().upper())
    if not ticker.endswith(".NS"):
        ticker = f"{ticker}.NS"

    # INDstocks broker API is preferred for authenticated one-minute candles
    # when configured. Public NSE/yfinance sources remain fallback paths.
    if indstocks_configured is not None and indstocks_historical_1m is not None:
        try:
            if indstocks_configured():
                broker_frame = indstocks_historical_1m(ticker, days=days)
                broker_frame = _normalize_historical_frame(broker_frame)
                if not broker_frame.empty:
                    return broker_frame, "INDSTOCKS_API"
        except Exception:
            pass

    if _dhan_configured() and DhanConfig is not None and historical_intraday is not None:
        try:
            cfg = DhanConfig.from_env()
            info = resolve_equity_symbol(ticker)
            end_dt = dt.datetime.now(IST)
            start_dt = end_dt - dt.timedelta(days=max(1, min(int(days), 7)))
            df = historical_intraday(
                cfg,
                info["security_id"],
                1,
                start_dt.strftime("%Y-%m-%d %H:%M:%S"),
                end_dt.strftime("%Y-%m-%d %H:%M:%S"),
            )
            normalized = _normalize_historical_frame(df)
            if not normalized.empty:
                return normalized, "DHAN"
        except Exception:
            pass

    normalized = fetch_yahoo_intraday_1m(ticker, days=days)
    if normalized is not None and not normalized.empty:
        return normalized, "YAHOO_FINANCE"

    try:
        import yfinance as yf
        frame = yf.download(
            ticker,
            period=f"{max(1, min(int(days), 7))}d",
            interval="1m",
            auto_adjust=False,
            progress=False,
            threads=False,
            timeout=10,
        )
        normalized = _normalize_historical_frame(frame)
        if not normalized.empty:
            return normalized, "YFINANCE"
    except Exception:
        pass

    return pd.DataFrame(), "NO_LIVE_1M_DATA"

def fetch_yahoo_intraday_1m(symbol: str, days: int = 3) -> pd.DataFrame:
    """Public non-NSE fallback for current 1-minute NSE-equity data."""
    try:
        days = max(1, min(int(days), 7))
    except Exception:
        days = 3
    ticker = resolve_symbol_alias(str(symbol).strip().upper())
    if not ticker.endswith(".NS"):
        ticker = f"{ticker}.NS"
    return _yahoo_chart_history(ticker, f"{days}d", "1m")
def _yahoo_history(symbol: str, period: str, interval: str):
    """Yahoo reference fallback with yfinance backup when chart endpoint rate-limits."""
    resolved = resolve_symbol_alias(symbol)
    frame = _yahoo_chart_history(resolved, period, interval)
    if frame is not None and not frame.empty:
        return frame
    try:
        import yfinance as yf

        iv = str(interval).lower().replace("min", "m")
        days = _period_days(period)
        if iv == "1m":
            p = f"{min(days, 7)}d"
        elif iv in {"2m", "5m", "15m", "30m", "60m", "90m", "1h"}:
            p = f"{min(days, 60)}d"
        else:
            p = period
        raw = yf.download(
            resolved,
            period=p,
            interval=iv,
            auto_adjust=False,
            progress=False,
            threads=False,
            timeout=15,
        )
        normalized = _normalize_historical_frame(raw)
        if not normalized.empty:
            return normalized
    except Exception:
        pass
    return pd.DataFrame()

def source_diagnostics() -> dict:
    """Return safe, compact diagnostics for the most recent official NSE attempt."""
    try:
        return nse_last_diagnostic() if nse_last_diagnostic else {}
    except Exception:
        return {}

def get_historical(symbol: str, period: str = "1y", interval: str = "1d", force_refresh: bool = False):
    """NSE-first historical provider with explicit source precedence.

    For NSE-listed daily equities the preferred path is:
      1. cached official NSE bulk CM-UDiFF data;
      2. one bounded official NSE security-wise request;
      3. persistent/local archive;
      4. optional Dhan;
      5. Yahoo reference fallback.

    The UI never makes the NSE quote endpoint a prerequisite for history.
    """
    symbol = resolve_symbol_alias(symbol)
    is_nse = str(symbol).upper().endswith(".NS")
    root = str(symbol).upper().replace(".NS", "").replace(".BO", "")
    iv = str(interval).lower()

    if str(symbol).upper() in {"^NSEI", "^NSEBANK"} and iv in {"1d", "d", "day", "daily"}:
        days = _period_days(period)
        end = dt.datetime.now(IST).date()
        start = end - dt.timedelta(days=days)
        # Official NSE historical index data is the primary market-context source.
        try:
            index_df = fetch_index_history(symbol, start, end, sync_drive=True)
            if not index_df.empty and len(index_df) >= 2:
                return _normalize_historical_frame(
                    index_df.rename(
                        columns={
                            "open": "Open", "high": "High", "low": "Low",
                            "close": "Close", "volume": "Volume",
                        }
                    ).set_index("date")
                )
        except Exception:
            pass

    if is_nse and iv in {"1d", "d", "day", "daily"}:
        days = _period_days(period)
        end = dt.datetime.now(IST).date()
        start = end - dt.timedelta(days=days)
        # First use already-downloaded official NSE bulk days. Only backfill
        # missing history from NSE when explicitly requested or when there is no
        # usable local official archive. A bounded security-wise request remains
        # available for a fast path on environments where it is reachable.
        try:
            bulk = fetch_nse_bulk_symbol_history(root, start, end, sync_drive=False, max_days=min(days + 10, 150), download_missing=False)
            if not bulk.empty and len(bulk) >= 2:
                return _normalize_historical_frame(bulk.rename(columns={"open":"Open","high":"High","low":"Low","close":"Close","volume":"Volume"}).set_index("date"))
        except Exception:
            pass
        try:
            nse_df = fetch_equity_history(root, start, end, sync_drive=False)
            if not nse_df.empty:
                nse_df = nse_df.rename(columns={"open":"Open","high":"High","low":"Low","close":"Close","volume":"Volume"})
                if "date" in nse_df.columns:
                    nse_df = nse_df.set_index("date")
                normalized = _normalize_historical_frame(nse_df)
                if not normalized.empty and len(normalized) >= 2:
                    return normalized
        except Exception:
            pass

    # Persistent/local archive is the cached copy of prior official ingestion.
    if not force_refresh:
        local = _local_persistent_history(symbol, period, interval)
        if not local.empty:
            return local

    if is_nse and iv in {"1m", "1min"} and fetch_intraday_1m_current is not None:
        try:
            nse_1m = fetch_intraday_1m_current(root, sync_drive=False)
            if not nse_1m.empty:
                normalized = _normalize_historical_frame(nse_1m)
                if not normalized.empty:
                    return normalized
        except Exception:
            pass

    if indstocks_configured is not None and indstocks_historical is not None and is_nse:
        try:
            if indstocks_configured():
                days = _period_days(period)
                end_dt = dt.datetime.now(IST)
                if iv in {"1m", "1min", "1minute"}:
                    days = min(days, 7)
                elif iv in {"2m", "3m", "4m", "5m", "10m", "15m", "30m", "60m", "1h", "120m", "180m", "240m"}:
                    days = min(days, 15 if iv in {"60m", "1h", "120m", "180m", "240m"} else 7)
                else:
                    days = min(days, 365)
                broker_start = end_dt - dt.timedelta(days=max(1, days))
                broker_frame = indstocks_historical(
                    symbol, broker_start, end_dt, interval=iv, max_calls=2
                )
                broker_frame = _normalize_historical_frame(broker_frame)
                if not broker_frame.empty:
                    return broker_frame
        except Exception:
            pass

    if _dhan_configured() and is_nse:
        try:
            df = _dhan_history(symbol, period, interval)
            if not df.empty:
                normalized = _normalize_historical_frame(df)
                if not normalized.empty:
                    return normalized
        except Exception:
            pass

    return _yahoo_history(symbol, period, interval)


def broker_adapter_status() -> dict:
    """Report whether an authenticated real-time broker adapter is configured."""
    ind_ok = False
    try:
        ind_ok = bool(indstocks_configured is not None and indstocks_configured())
    except Exception:
        ind_ok = False
    dhan_ok = _dhan_configured()
    active = "INDSTOCKS" if ind_ok else ("DHAN" if dhan_ok else None)
    return {
        "indstocks_configured": ind_ok,
        "dhan_configured": dhan_ok,
        "broker_ready": ind_ok or dhan_ok,
        "active_broker": active,
    }


def download_universe_histories(
    symbols: list[str],
    period: str = "60d",
    interval: str = "5m",
    *,
    fail_on_missing: bool = True,
) -> dict[str, pd.DataFrame]:
    """Download historical bars for a symbol universe; fail closed on missing data."""
    frames: dict[str, pd.DataFrame] = {}
    missing: list[str] = []
    for raw_symbol in symbols:
        resolved = resolve_symbol_alias(raw_symbol)
        ticker = resolved if resolved.startswith("^") or resolved.endswith((".NS", ".BO")) else f"{resolved}.NS"
        df = get_historical(ticker, period=period, interval=interval)
        if df is None or df.empty:
            missing.append(str(raw_symbol))
        else:
            frames[resolved.replace(".NS", "").replace(".BO", "")] = df
    if fail_on_missing and missing:
        raise RuntimeError(
            f"Missing market data download for {len(missing)} universe symbol(s): {', '.join(missing[:15])}"
        )
    return frames


def get_intraday(
    symbol: str,
    interval: str = "1m",
    *,
    broker_first: bool = True,
    allow_delayed_fallback: bool = True,
):
    resolved = resolve_symbol_alias(symbol)
    is_nse = str(resolved).upper().endswith(".NS")
    iv = str(interval).lower()

    if broker_first and is_nse:
        if indstocks_configured is not None and indstocks_historical is not None:
            try:
                if indstocks_configured():
                    end_dt = dt.datetime.now(IST)
                    start_dt = end_dt - dt.timedelta(days=5)
                    df = indstocks_historical(resolved, start_dt, end_dt, interval=iv, max_calls=2)
                    norm = _normalize_historical_frame(df)
                    if not norm.empty:
                        return norm
            except Exception:
                pass
        if _dhan_configured():
            try:
                df = _dhan_history(resolved, "5d", interval)
                if not df.empty:
                    return _normalize_historical_frame(df)
            except Exception:
                pass

    if is_nse and iv in {"1m", "1min"} and fetch_intraday_1m_current is not None:
        try:
            nse_1m = fetch_intraday_1m_current(str(resolved).upper().replace(".NS", ""), sync_drive=False)
            if not nse_1m.empty:
                return _normalize_historical_frame(nse_1m)
        except Exception:
            pass

    if not broker_first and _dhan_configured() and is_nse:
        try:
            df = _dhan_history(resolved, "5d", interval)
            if not df.empty:
                return _normalize_historical_frame(df)
        except Exception:
            pass

    if not allow_delayed_fallback:
        raise RuntimeError(
            f"Live broker/NSE intraday bars unavailable for {resolved}; delayed Yahoo fallback disabled."
        )
    return _yahoo_chart_history(resolved, "5d", interval)


def get_latest_quote_with_source(
    symbol: str,
    *,
    broker_first: bool = True,
    allow_delayed_fallback: bool = True,
) -> dict:
    """Fetch latest price using broker-first precedence with explicit provenance."""
    resolved = resolve_symbol_alias(symbol)
    is_nse = str(resolved).upper().endswith(".NS")
    nse_error: str | None = None

    def _try_brokers() -> dict | None:
        if indstocks_configured is not None and indstocks_latest_price is not None:
            try:
                if indstocks_configured():
                    broker_price = indstocks_latest_price(resolved)
                    if broker_price is not None:
                        return {
                            "symbol": resolved,
                            "price": float(broker_price),
                            "source": "INDSTOCKS_API",
                            "delayed": False,
                            "broker_authenticated": True,
                        }
            except Exception:
                pass
        if _dhan_configured() and is_nse:
            try:
                cfg = DhanConfig.from_env()
                info = resolve_equity_symbol(resolved)
                from dhan_client import ltp
                vals = ltp(cfg, [info["security_id"]])
                value = vals.get(info["security_id"])
                if value is not None:
                    return {
                        "symbol": resolved,
                        "price": float(value),
                        "source": "DHAN_API",
                        "delayed": False,
                        "broker_authenticated": True,
                    }
            except Exception:
                pass
        return None

    def _try_nse() -> dict | None:
        nonlocal nse_error
        if is_nse and fetch_quote is not None:
            try:
                quote = fetch_quote(str(resolved).upper().replace(".NS", ""))
                value = quote.get("priceInfo", {}).get("lastPrice")
                if value is not None:
                    return {
                        "symbol": resolved,
                        "price": float(value),
                        "source": "NSE_OFFICIAL_QUOTE",
                        "delayed": False,
                        "broker_authenticated": False,
                    }
            except Exception as exc:
                nse_error = f"{type(exc).__name__}: {exc}"
        return None

    if broker_first:
        hit = _try_brokers() or _try_nse()
    else:
        hit = _try_nse() or _try_brokers()
    if hit is not None:
        return hit

    if not allow_delayed_fallback:
        raise RuntimeError(
            f"Live quote unavailable for {resolved} (NSE error: {nse_error or 'unavailable'}); "
            "configure Dhan or INDstocks broker credentials for live quotes."
        )

    df = _yahoo_chart_history(resolved, "1d", "1m")
    if df.empty or "Close" not in df.columns:
        return {
            "symbol": resolved,
            "price": None,
            "source": "UNAVAILABLE",
            "delayed": True,
            "broker_authenticated": False,
            "nse_error": nse_error,
        }
    value = pd.to_numeric(df["Close"], errors="coerce").dropna()
    return {
        "symbol": resolved,
        "price": float(value.iloc[-1]) if not value.empty else None,
        "source": "YAHOO_DELAYED_1M",
        "delayed": True,
        "broker_authenticated": False,
        "nse_error": nse_error,
    }


def get_latest_price(
    symbol: str,
    *,
    broker_first: bool = True,
    allow_delayed_fallback: bool = True,
) -> float | None:
    quote = get_latest_quote_with_source(
        symbol,
        broker_first=broker_first,
        allow_delayed_fallback=allow_delayed_fallback,
    )
    return quote.get("price")


def benchmark_for_symbol(symbol: str) -> str:
    """Use NIFTY as the broad benchmark; Bank Nifty for obvious banking stocks."""
    root = symbol.upper().replace(".NS", "").replace(".BO", "")
    banking = {"HDFCBANK", "ICICIBANK", "SBIN", "AXISBANK", "KOTAKBANK", "INDUSINDBK", "BANKBARODA", "PNB"}
    return "^NSEBANK" if root in banking else BENCHMARK_TICKER


def stock_news_keywords(symbol: str, company_name: str | None = None) -> list[str]:
    root = symbol.upper().replace(".NS", "").replace(".BO", "")
    vals = [root.lower()]
    vals.extend(x.lower() for x in SYMBOL_ALIASES.get(root, []))
    if company_name:
        vals.append(company_name.lower())
    # Deduplicate while preserving order.
    return list(dict.fromkeys(v for v in vals if v.strip()))


# -------------------------------------------------------------------- NSE ---
def _get_nse_session() -> requests.Session:
    global _nse_session
    s = requests.Session()
    s.headers.update(_NSE_HEADERS)
    try:
        s.get(NSE_BASE, timeout=6)
        s.get(f"{NSE_BASE}/option-chain", timeout=6)
    except requests.RequestException:
        pass
    _nse_session = s
    return s


def _nse_get(path: str, params: dict | None = None, retries: int = 1):
    global _nse_session
    if _nse_session is None:
        _get_nse_session()
    url = f"{NSE_BASE}{path}"
    for attempt in range(retries + 1):
        try:
            resp = _nse_session.get(url, params=params, timeout=10)
            if resp.status_code == 200:
                try:
                    return resp.json()
                except ValueError:
                    return None
        except requests.RequestException:
            pass
        if attempt < retries:
            _get_nse_session()
    return None


def get_option_chain(symbol: str, is_index: bool = False):
    path = "/api/option-chain-indices" if is_index else "/api/option-chain-equities"
    return _nse_get(path, params={"symbol": symbol})


def get_corporate_announcements(symbol: str) -> list[dict]:
    data = _nse_get("/api/corporate-announcements", params={"index": "equities", "symbol": symbol})
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        payload = data.get("data", [])
        return payload if isinstance(payload, list) else []
    return []


# ------------------------------------------------------------------ news ---
def get_news(max_items: int = 80) -> list[dict]:
    items = []
    for url in NEWS_FEEDS:
        try:
            feed = feedparser.parse(url)
            for entry in feed.entries[:30]:
                items.append(
                    {
                        "title": entry.get("title", "").strip(),
                        "summary": entry.get("summary", ""),
                        "link": entry.get("link", ""),
                        "published": entry.get("published", "") or entry.get("updated", ""),
                        "source": feed.feed.get("title", url),
                    }
                )
        except Exception:
            continue

    # Deduplicate identical headlines collected from multiple feeds.
    seen = set()
    out = []
    for item in items:
        key = item["title"].strip().lower()
        if not key or key in seen:
            continue
        seen.add(key)
        out.append(item)
    return out[:max_items]


def news_for_symbol(company_keywords: list[str], news_items: list[dict]) -> list[dict]:
    keywords = [k.lower() for k in company_keywords if k]
    matches = []
    for item in news_items:
        text = (item.get("title", "") + " " + item.get("summary", "")).lower()
        if any(kw in text for kw in keywords):
            matches.append(item)
    return matches
