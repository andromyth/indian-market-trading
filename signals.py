"""Evidence-weighted stock signal engine for Indian cash-equity use.

The engine remains rule-based. It does not claim to forecast the future with
certainty. It combines:

* price/trend/momentum/volatility/volume evidence
* market-regime context (NIFTY/BANKNIFTY)
* stock-specific news sentiment and high-impact event tags
* trigger/event risk flags

The live signal is deliberately separated from the backtest. Backtests use
only information available on or before the decision bar and enter on the
next bar, avoiding the old same-close look-ahead bias.
"""
from __future__ import annotations

from datetime import datetime, timezone
import math

import pandas as pd
try:
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    _analyzer = SentimentIntensityAnalyzer()
except Exception:
    _analyzer = None

_FALLBACK_POSITIVE = {
    "beat", "beats", "strong", "growth", "profit", "profits", "surge",
    "upgrade", "raised", "record", "order win", "contract win", "buyback",
    "bonus", "dividend", "acquisition", "positive", "recovery",
}
_FALLBACK_NEGATIVE = {
    "miss", "misses", "weak", "loss", "losses", "decline", "fall", "falls",
    "downgrade", "cut", "penalty", "probe", "fraud", "resign", "warning",
    "default", "litigation", "negative",
}

BULLISH_TRIGGER_WORDS = {
    "order win", "contract win", "guidance raised", "upgrade", "buyback",
    "bonus issue", "dividend", "acquisition", "merger", "stake increase",
    "profit rises", "profit growth", "record profit", "strong results",
    "beats estimates", "beats expectations",
}
BEARISH_TRIGGER_WORDS = {
    "guidance cut", "downgrade", "penalty", "fraud", "probe", "raid",
    "show cause", "resignation", "steps down", "profit warning",
    "profit falls", "loss widens", "stake sale", "default", "litigation",
    "regulatory action", "weak results", "misses estimates", "misses expectations",
}


def _rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0, float("nan"))
    return 100 - (100 / (1 + rs))


_OHLCV_ALIASES = {
    "open": "Open", "opening": "Open",
    "high": "High", "low": "Low",
    "close": "Close", "adj close": "Close", "adj_close": "Close", "ltp": "Close",
    "volume": "Volume", "vol": "Volume",
}


def normalize_ohlcv_frame(df: pd.DataFrame, require_volume: bool = False) -> pd.DataFrame:
    """Return a flat, numeric OHLC(V) frame from Yahoo/NSE-style inputs.

    Yahoo Finance can return MultiIndex columns (especially for single-symbol
    requests), while NSE/Dhan adapters may return lower-case names. Indicators
    should not crash merely because the provider used a different column shape.
    Missing Volume is preserved as NaN unless explicitly required.
    """
    if df is None or df.empty:
        return pd.DataFrame()
    x = df.copy()
    if isinstance(x.columns, pd.MultiIndex):
        # Prefer the level containing canonical OHLCV field names. For a
        # one-symbol frame this removes the ticker level without data loss.
        fields = {"open", "high", "low", "close", "adj close", "volume", "ltp", "vol"}
        chosen = None
        for level in range(x.columns.nlevels):
            vals = {str(v).strip().lower() for v in x.columns.get_level_values(level)}
            if vals & fields:
                chosen = level
                break
        if chosen is not None:
            x.columns = [str(v).strip() for v in x.columns.get_level_values(chosen)]
        else:
            x.columns = ["_".join(str(v) for v in tup if str(v) != "") for tup in x.columns]
    else:
        x.columns = [str(c).strip() for c in x.columns]

    ren = {}
    for c in x.columns:
        key = str(c).strip().lower()
        if key in _OHLCV_ALIASES:
            ren[c] = _OHLCV_ALIASES[key]
    x = x.rename(columns=ren)

    # Several provider columns can collapse to the same canonical name
    # (notably Yahoo's Close and Adj Close). Merge duplicate fields row-wise,
    # preferring the first finite numeric value. Remove the old duplicate
    # labels before assigning the resolved series so pandas cannot broadcast
    # the first column back across every duplicate.
    for field in ["Open", "High", "Low", "Close", "Volume"]:
        positions = [i for i, name in enumerate(x.columns) if str(name) == field]
        if positions:
            candidates = pd.concat(
                [pd.to_numeric(x.iloc[:, i], errors="coerce") for i in positions],
                axis=1,
            ).replace([float("inf"), float("-inf")], float("nan"))
            resolved = candidates.bfill(axis=1).iloc[:, 0]
            keep_positions = [
                i for i, name in enumerate(x.columns) if str(name) != field
            ]
            x = x.iloc[:, keep_positions].copy()
            x[field] = resolved
    x = x.loc[:, ~x.columns.duplicated(keep="first")]

    missing = [c for c in ["Open", "High", "Low", "Close"] if c not in x.columns]
    if missing:
        raise ValueError(f"History is missing required OHLC columns: {missing}; available columns: {list(x.columns)}")
    if "Volume" not in x.columns:
        x["Volume"] = pd.Series(float("nan"), index=x.index)
    if require_volume and x["Volume"].notna().sum() == 0:
        raise ValueError(f"History is missing usable Volume data; available columns: {list(x.columns)}")

    try:
        idx = pd.to_datetime(x.index, errors="coerce")
        x.index = idx
    except Exception:
        pass
    x = x[~pd.isna(x.index)]
    return x.sort_index()


def add_indicators(
    df: pd.DataFrame,
    fast: int = 20,
    slow: int = 50,
    rsi_period: int = 14,
    atr_period: int = 14,
    *,
    intraday: bool | None = None,
) -> pd.DataFrame:
    """Add causal indicators. Current-row indicators use current/past data only."""
    df = normalize_ohlcv_frame(df)
    if df.empty:
        return df
    if isinstance(df.index, pd.DatetimeIndex):
        index = df.index if df.index.tz is None else df.index.tz_convert("Asia/Kolkata")
        sessions = index.normalize()
        intraday = sessions.has_duplicates if intraday is None else intraday
        if intraday and sessions.nunique() > 1:
            return pd.concat(
                [add_indicators(day, fast, slow, rsi_period, atr_period, intraday=False)
                 for _, day in df.groupby(sessions, sort=False)]
            )

    df[f"SMA{fast}"] = df["Close"].rolling(fast, min_periods=fast).mean()
    df[f"SMA{slow}"] = df["Close"].rolling(slow, min_periods=slow).mean()
    df[f"EMA{fast}"] = df["Close"].ewm(span=fast, adjust=False).mean()
    df[f"EMA{slow}"] = df["Close"].ewm(span=slow, adjust=False).mean()
    df[f"RSI{rsi_period}"] = _rsi(df["Close"], rsi_period)

    prev_close = df["Close"].shift(1)
    tr = pd.concat(
        [
            df["High"] - df["Low"],
            (df["High"] - prev_close).abs(),
            (df["Low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    df[f"ATR{atr_period}"] = tr.ewm(alpha=1 / atr_period, adjust=False, min_periods=atr_period).mean()

    ema12 = df["Close"].ewm(span=12, adjust=False).mean()
    ema26 = df["Close"].ewm(span=26, adjust=False).mean()
    df["MACD"] = ema12 - ema26
    df["MACD_signal"] = df["MACD"].ewm(span=9, adjust=False).mean()
    df["MACD_hist"] = df["MACD"] - df["MACD_signal"]

    vol_window = max(20, fast)
    df["VolAvg"] = df["Volume"].rolling(vol_window, min_periods=vol_window).mean()
    df["VolumeRatio"] = df["Volume"] / df["VolAvg"].replace(0, float("nan"))

    breakout_window = max(slow, fast * 2)
    df["RollingHigh"] = df["High"].rolling(breakout_window, min_periods=breakout_window).max().shift(1)
    df["RollingLow"] = df["Low"].rolling(breakout_window, min_periods=breakout_window).min().shift(1)
    df["Return1"] = df["Close"].pct_change()
    df["Return5"] = df["Close"].pct_change(5)
    df["TrendSlope"] = df[f"EMA{fast}"].pct_change(5)
    return df


def market_regime_score(market_df: pd.DataFrame, fast: int = 20, slow: int = 50, *,
                        intraday: bool | None = None) -> float:
    """Score broad-market regime from -1 to +1, using the latest completed bar."""
    if market_df is None or market_df.empty:
        return 0.0
    m = add_indicators(market_df, fast=fast, slow=slow, intraday=intraday)
    if m.empty:
        return 0.0
    last = m.iloc[-1]
    needed = [f"SMA{slow}", f"RSI14", "MACD_hist"]
    if any(pd.isna(last.get(c)) for c in needed):
        return 0.0

    score = 0.0
    if last["Close"] > last[f"SMA{slow}"]:
        score += 0.35
    else:
        score -= 0.35
    if last[f"SMA{fast}"] > last[f"SMA{slow}"]:
        score += 0.30
    else:
        score -= 0.30
    if last["MACD_hist"] > 0:
        score += 0.20
    else:
        score -= 0.20
    rsi = float(last["RSI14"])
    if rsi > 55:
        score += 0.15
    elif rsi < 45:
        score -= 0.15
    return max(-1.0, min(1.0, score))


def technical_components(df: pd.DataFrame, fast: int = 20, slow: int = 50, rsi_period: int = 14) -> dict:
    """Return interpretable technical components, each scaled roughly -1..+1.

    If indicators have not been precomputed on ``df``, this normalizes the
    OHLCV frame and computes causal indicators internally instead of returning
    a silent zero vector.
    """
    if df is None or df.empty:
        raise ValueError("Cannot compute technical components on an empty price DataFrame.")
    needed = [
        f"SMA{fast}", f"SMA{slow}", f"RSI{rsi_period}",
        "VolumeRatio", "MACD_hist", "ATR14", "RollingHigh", "RollingLow", "TrendSlope",
    ]
    if any(c not in df.columns for c in needed):
        df = add_indicators(df, fast=fast, slow=slow, rsi_period=rsi_period)
    if df.empty:
        raise ValueError("No valid OHLCV rows remain after normalization.")
    last = df.iloc[-1]
    if pd.isna(last[f"SMA{slow}"]) or pd.isna(last[f"RSI{rsi_period}"]):
        return {"trend": 0.0, "momentum": 0.0, "volume": 0.0, "breakout": 0.0, "volatility": 0.0}

    trend = 0.5 if last[f"SMA{fast}"] > last[f"SMA{slow}"] else -0.5
    if last["MACD_hist"] > 0:
        trend += 0.25
    else:
        trend -= 0.25
    if last["TrendSlope"] > 0:
        trend += 0.25
    else:
        trend -= 0.25

    rsi = float(last[f"RSI{rsi_period}"])
    momentum = max(-1.0, min(1.0, (rsi - 50.0) / 20.0))
    # Avoid treating extreme overbought as a blind sell; just reduce long bias.
    if rsi > 72:
        momentum *= 0.35
    elif rsi < 28:
        momentum *= 0.35

    vr = float(last["VolumeRatio"]) if pd.notna(last["VolumeRatio"]) else 1.0
    volume = 0.0
    if vr >= 1.8:
        volume = 0.8 if momentum >= 0 else -0.8
    elif vr >= 1.3:
        volume = 0.4 if momentum >= 0 else -0.4

    breakout = 0.0
    if pd.notna(last["RollingHigh"]) and last["Close"] > last["RollingHigh"]:
        breakout = 1.0
    elif pd.notna(last["RollingLow"]) and last["Close"] < last["RollingLow"]:
        breakout = -1.0

    atr = float(last["ATR14"]) if pd.notna(last["ATR14"]) else 0.0
    volatility = 0.0
    if atr > 0 and pd.notna(last.get("Return1")):
        # Very large bars are risk warnings rather than automatically bullish/bearish.
        bar_atr = abs(float(last["Return1"])) * float(last["Close"]) / atr
        if bar_atr >= 2.0:
            volatility = -0.5

    return {
        "trend": max(-1.0, min(1.0, trend)),
        "momentum": momentum,
        "volume": volume,
        "breakout": breakout,
        "volatility": volatility,
    }


def technical_score(df: pd.DataFrame, fast: int = 20, slow: int = 50, rsi_period: int = 14) -> float:
    c = technical_components(df, fast, slow, rsi_period)
    score = 0.40 * c["trend"] + 0.25 * c["momentum"] + 0.15 * c["volume"] + 0.15 * c["breakout"] + 0.05 * c["volatility"]
    return round(max(-1.0, min(1.0, score)), 4)


def _parse_published(value) -> datetime | None:
    if not value:
        return None
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    try:
        ts = pd.Timestamp(value)
        if ts.tzinfo is None:
            ts = ts.tz_localize("UTC")
        return ts.to_pydatetime()
    except Exception:
        return None


def _keyword_bias(text: str) -> float:
    t = text.lower()
    bull = sum(1 for k in BULLISH_TRIGGER_WORDS if k in t)
    bear = sum(1 for k in BEARISH_TRIGGER_WORDS if k in t)
    if bull == bear == 0:
        return 0.0
    return max(-1.0, min(1.0, (bull - bear) / max(1, bull + bear)))


def news_metrics(news_items: list[dict], now: datetime | None = None) -> dict:
    """Recency/impact-weighted news score plus trigger and freshness metrics.

    All timestamps are normalized to timezone-aware UTC before subtraction so
    historical and live news with mixed naive/aware timestamp representations
    cannot crash the directional engine.
    """
    if not news_items:
        return {
            "score": 0.0,
            "impact": 0.0,
            "count": 0,
            "high_impact": 0,
            "fresh_hours": None,
        }

    now_dt = now or datetime.now(timezone.utc)

    try:
        now_ts = pd.Timestamp(now_dt)

        if now_ts.tzinfo is None:
            now_ts = now_ts.tz_localize("UTC")
        else:
            now_ts = now_ts.tz_convert("UTC")

    except Exception:
        now_ts = pd.Timestamp.now(
            tz="UTC"
        )

    weighted_sum = 0.0
    weights = 0.0
    impact_sum = 0.0
    freshest = None
    high_impact = 0

    for item in news_items:

        title = item.get(
            "title",
            "",
        )

        summary = item.get(
            "summary",
            "",
        )

        text = (
            f"{title} {summary}"
        ).strip()

        if _analyzer is not None:
            sent = _analyzer.polarity_scores(
                title
            )["compound"]

        else:
            words = set(
                title.lower()
                .replace(",", " ")
                .replace(".", " ")
                .split()
            )

            pos = sum(
                1
                for w in _FALLBACK_POSITIVE
                if w in title.lower()
                or w in words
            )

            neg = sum(
                1
                for w in _FALLBACK_NEGATIVE
                if w in title.lower()
                or w in words
            )

            sent = max(
                -1.0,
                min(
                    1.0,
                    (pos - neg)
                    / max(
                        2.0,
                        pos + neg,
                    ),
                ),
            )

        kw = _keyword_bias(
            text
        )

        base = (
            0.65 * sent
            + 0.35 * kw
        )

        tags = item.get(
            "tags",
            [],
        )

        impact = (
            1.75
            if item.get(
                "high_impact"
            )
            else 1.0
        )

        if tags and len(tags) >= 2:
            impact = 2.0

        published = _parse_published(
            item.get(
                "published"
            )
        )

        age_hours = 48.0

        if published is not None:

            try:
                published_ts = pd.Timestamp(
                    published
                )

                if published_ts.tzinfo is None:
                    published_ts = published_ts.tz_localize(
                        "UTC"
                    )

                else:
                    published_ts = published_ts.tz_convert(
                        "UTC"
                    )

                age_hours = max(
                    0.0,
                    (
                        now_ts
                        - published_ts
                    ).total_seconds()
                    / 3600.0,
                )

            except Exception:
                age_hours = 48.0

            if (
                freshest is None
                or age_hours < freshest
            ):
                freshest = age_hours

        recency = math.exp(
            -age_hours / 24.0
        )

        w = (
            impact
            * max(
                0.12,
                recency,
            )
        )

        weighted_sum += (
            base * w
        )

        weights += w

        impact_sum += (
            1.0
            if item.get(
                "high_impact"
            )
            else 0.0
        )

        high_impact += (
            1
            if item.get(
                "high_impact"
            )
            else 0
        )

    score = (
        weighted_sum / weights
        if weights
        else 0.0
    )

    impact_score = min(
        1.0,
        impact_sum
        / max(
            3.0,
            len(news_items) * 0.5,
        ),
    )

    return {
        "score": round(
            max(
                -1.0,
                min(
                    1.0,
                    score,
                ),
            ),
            4,
        ),
        "impact": round(
            impact_score,
            4,
        ),
        "count": len(
            news_items
        ),
        "high_impact": high_impact,
        "fresh_hours": (
            round(
                freshest,
                1,
            )
            if freshest is not None
            else None
        ),
    }

def sentiment_score(news_items: list[dict]) -> float:
    return news_metrics(news_items)["score"]


def combined_signal(
    tech_score_value: float,
    news_score: float | None,
    market_score: float | None = 0.0,
    event_risk: float = 0.0,
    tech_weight: float = 0.55,
    news_weight: float = 0.25,
    market_weight: float = 0.20,
) -> tuple[str, float]:
    """Blend independent evidence streams into a directional flag.

    event_risk reduces confidence; it is not automatically directional.
    """
    evidence = [(score, weight) for score, weight in
                ((tech_score_value, tech_weight), (news_score, news_weight), (market_score, market_weight))
                if score is not None and math.isfinite(score)]
    denom = max(1e-9, sum(weight for _, weight in evidence))
    combined = sum(score * weight for score, weight in evidence) / denom
    # High event risk dampens conviction rather than inventing a direction.
    combined *= (1.0 - 0.35 * max(0.0, min(1.0, event_risk)))
    if combined >= 0.25:
        label = "BUY"
    elif combined <= -0.25:
        label = "SELL"
    else:
        label = "HOLD"
    return label, round(max(-1.0, min(1.0, combined)), 4)
