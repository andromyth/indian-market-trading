"""Verified production-model adapter for the Streamlit dashboard.

The bundled model is the exact production LogisticRegression pipeline whose
manifest declares target_30m and 137 features.  This adapter constructs the
same named feature surface from the dashboard's live inputs.  Missing optional
information is represented explicitly with NaN/missing flags so the model's
trained imputer handles it; no values are fabricated.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import joblib

from live_signal_guards import (
    DEFAULT_MAX_MODEL_AGE_DAYS,
    MIN_LIVE_FEATURE_COVERAGE,
    check_degenerate_probabilities,
    check_model_freshness,
    feature_coverage_fraction,
)

MODEL_DIR = Path(__file__).resolve().parent / "production_model"
MANIFEST_PATH = MODEL_DIR / "DEPLOYMENT_MODEL_MANIFEST_2026.json"
MODEL_PATH = MODEL_DIR / "deployment_classifier_logistic_regression_2026.joblib"
MARKET_ONLY_MANIFEST_PATH = MODEL_DIR / "MARKET_ONLY_MODEL_MANIFEST_2026.json"
CAPITAL_PLAN_PATH = Path(__file__).resolve().parent / "capital_plan.json"


def _load_manifest() -> dict[str, Any]:
    with MANIFEST_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


def _load_market_only_manifest() -> dict[str, Any]:
    if not MARKET_ONLY_MANIFEST_PATH.exists():
        return {}
    with MARKET_ONLY_MANIFEST_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


def _configured_max_model_age_days() -> int:
    try:
        if CAPITAL_PLAN_PATH.exists():
            plan = json.loads(CAPITAL_PLAN_PATH.read_text(encoding="utf-8"))
            val = plan.get("manifest_max_age_days")
            if val is not None:
                return max(1, int(val))
    except Exception:
        pass
    return DEFAULT_MAX_MODEL_AGE_DAYS


_MANIFEST = _load_manifest()
FEATURES = list(_MANIFEST["features"])
_MARKET_ONLY_MANIFEST = _load_market_only_manifest()
MARKET_ONLY_FEATURES = list(_MARKET_ONLY_MANIFEST.get("features") or [])


def model_status() -> dict[str, Any]:
    sha = hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest() if MODEL_PATH.exists() else None
    training_end = _MANIFEST.get("training_end_exclusive")
    model_age_days = None
    try:
        end_ts = pd.Timestamp(training_end)
        if end_ts.tzinfo is None:
            end_ts = end_ts.tz_localize("UTC")
        model_age_days = max(0, int((pd.Timestamp.now(tz="UTC") - end_ts).total_seconds() // 86400))
    except Exception:
        pass
    return {
        "model_family": _MANIFEST.get("model_family"),
        "target": _MANIFEST.get("target"),
        "feature_count": len(FEATURES),
        "manifest_feature_count": int(_MANIFEST.get("feature_count", 0) or 0),
        "manifest_sha256_match": MODEL_PATH.exists() and sha == _MANIFEST.get("model_sha256"),
        "model_path": str(MODEL_PATH),
        "training_rows": _MANIFEST.get("training_rows"),
        "training_end_exclusive": training_end,
        "model_age_days": model_age_days,
    }


_MODEL = None


def _assert_scaler_named_columns(pipeline: Any, expected_features: list[str], label: str) -> None:
    """Verify the pipeline's StandardScaler preserves exact named feature alignment."""
    scaler = getattr(pipeline, "named_steps", {}).get("scale")
    if scaler is None:
        raise RuntimeError(f"{label} pipeline is missing the 'scale' StandardScaler step")
    scaler_names = getattr(scaler, "feature_names_in_", None)
    if scaler_names is None or list(scaler_names) != list(expected_features):
        raise RuntimeError(
            f"{label} scaler feature_names_in_ does not match the manifest feature contract"
        )


def _model():
    global _MODEL
    if _MODEL is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"Production model missing: {MODEL_PATH}")
        status = model_status()
        if not status["manifest_sha256_match"]:
            raise RuntimeError("Production model SHA-256 does not match the certified manifest")
        _MODEL = joblib.load(MODEL_PATH)
        # The certified artifact was trained with scikit-learn 1.6.1.
        # Newer sklearn releases renamed an internal SimpleImputer attribute;
        # keep a compatibility fallback without altering the trained model.
        try:
            imp = _MODEL.named_steps.get("imputer")
            if imp is not None and not hasattr(imp, "_fill_dtype") and hasattr(imp, "_fit_dtype"):
                imp._fill_dtype = imp._fit_dtype
        except Exception:
            pass
        _assert_scaler_named_columns(_MODEL, FEATURES, "Production")
    return _MODEL


_MARKET_ONLY_MODELS: dict[str, Any] = {}


def market_only_model_status() -> dict[str, Any]:
    manifest = _load_market_only_manifest()
    if not manifest:
        return {"available": False, "manifest_sha256_match": False}
    clf_path = MODEL_DIR / str(manifest.get("classifier_path") or "market_only_classifier_2026.joblib")
    reg_path = MODEL_DIR / str(manifest.get("regressor_path") or "market_only_regressor_2026.joblib")
    clf_sha = hashlib.sha256(clf_path.read_bytes()).hexdigest() if clf_path.exists() else None
    reg_sha = hashlib.sha256(reg_path.read_bytes()).hexdigest() if reg_path.exists() else None
    freshness = check_model_freshness(
        manifest.get("training_end_exclusive"),
        max_age_days=_configured_max_model_age_days(),
    )
    return {
        "available": clf_path.exists() and reg_path.exists(),
        "model_family": manifest.get("model_family"),
        "model_role": manifest.get("model_role", "market_only_fallback"),
        "target": manifest.get("target"),
        "horizon_minutes": int(manifest.get("horizon_minutes") or 15),
        "feature_count": len(manifest.get("features") or []),
        "manifest_sha256_match": (
            clf_path.exists()
            and reg_path.exists()
            and clf_sha == manifest.get("classifier_sha256")
            and reg_sha == manifest.get("regressor_sha256")
        ),
        "training_end_exclusive": manifest.get("training_end_exclusive"),
        "model_age_days": freshness.get("age_days"),
        "freshness_ok": bool(freshness.get("ok")),
    }


def _market_only_models():
    if not _MARKET_ONLY_MODELS:
        manifest = _load_market_only_manifest()
        if not manifest:
            raise FileNotFoundError(f"Market-only fallback manifest missing: {MARKET_ONLY_MANIFEST_PATH}")
        status = market_only_model_status()
        if not status["manifest_sha256_match"]:
            raise RuntimeError("Market-only fallback model SHA-256 does not match its manifest")
        clf_path = MODEL_DIR / str(manifest["classifier_path"])
        reg_path = MODEL_DIR / str(manifest["regressor_path"])
        clf = joblib.load(clf_path)
        reg = joblib.load(reg_path)
        expected = list(manifest["features"])
        _assert_scaler_named_columns(clf, expected, "Market-only fallback classifier")
        _assert_scaler_named_columns(reg, expected, "Market-only fallback regressor")
        _MARKET_ONLY_MODELS.update({"manifest": manifest, "features": expected, "clf": clf, "reg": reg})
    return _MARKET_ONLY_MODELS



def model_target_contract() -> dict[str, Any]:
    """Return the verified binary-class semantics for the certified model.

    The production target is target_30m. The training runner defines class 1 as
    future 30-minute return > 0, i.e. UP, and class 0 as non-positive/down.
    This check prevents an accidental BUY/SELL inversion in the dashboard layer.
    """
    if int(_MANIFEST.get("feature_count", 0) or 0) != len(FEATURES):
        raise RuntimeError(
            f"Manifest feature_count={_MANIFEST.get('feature_count')!r} "
            f"does not match the checked-in 137-feature contract."
        )
    if _MANIFEST.get("target") != "target_30m":
        raise RuntimeError(
            f"Unexpected production target: {_MANIFEST.get('target')!r}; expected target_30m"
        )
    model = _model()
    classes = list(getattr(model.named_steps.get("model"), "classes_", []))
    if classes != [0, 1]:
        raise RuntimeError(f"Unexpected production model classes: {classes}; expected [0, 1]")
    return {
        "target": _MANIFEST.get("target"),
        "positive_class": 1,
        "positive_class_meaning": "UP: future 30-minute return > 0",
        "negative_class": 0,
        "negative_class_meaning": "DOWN/FLAT: future 30-minute return <= 0",
        "probability_column": "probability_up_30m",
        "signal_policy": "BUY if p>=0.55, SELL if p<=0.45, otherwise HOLD",
        "classes": [int(x) for x in classes],
    }

def _normalize_price_frame(df: pd.DataFrame | None) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    x = df.copy()
    if isinstance(x.columns, pd.MultiIndex):
        fields = {"open", "high", "low", "close", "adj close", "adj_close", "volume", "ltp", "vol"}
        chosen = None
        for level in range(x.columns.nlevels):
            vals = {str(v).strip().lower() for v in x.columns.get_level_values(level)}
            if vals & fields:
                chosen = level
                break
        if chosen is not None:
            x.columns = [str(v).strip() for v in x.columns.get_level_values(chosen)]
        else:
            x.columns = ["_".join(str(v).strip() for v in tup if str(v).strip()) for tup in x.columns]
    else:
        x.columns = [str(c).strip() for c in x.columns]

    # Prefer raw Close over Adj Close when both exist (e.g. raw yfinance frames)
    # and resolve duplicate canonical labels before numeric coercion so pandas
    # never produces a 2-column DataFrame under x["Close"].
    aliases = {
        "open": "Open",
        "high": "High",
        "low": "Low",
        "close": "Close",
        "adj close": "Close",
        "adj_close": "Close",
        "ltp": "Close",
        "volume": "Volume",
        "vol": "Volume",
    }
    raw_names = [str(c).strip() for c in x.columns]
    resolved_cols: dict[str, pd.Series] = {}
    for canonical in ["Open", "High", "Low", "Close", "Volume"]:
        # Put exact canonical / "close" matches ahead of "adj close" so bfill prefers Close.
        positions = [
            i for i, name in enumerate(raw_names)
            if aliases.get(name.lower(), name) == canonical
        ]
        positions.sort(key=lambda idx: 1 if raw_names[idx].lower() in {"adj close", "adj_close"} else 0)
        if positions:
            candidates = pd.concat(
                [pd.to_numeric(x.iloc[:, i], errors="coerce") for i in positions],
                axis=1,
            ).replace([float("inf"), float("-inf")], float("nan"))
            resolved_cols[canonical] = candidates.bfill(axis=1).iloc[:, 0]

    keep_indices = [
        i for i, name in enumerate(raw_names)
        if aliases.get(name.lower(), name) not in {"Open", "High", "Low", "Close", "Volume"}
    ]
    out = x.iloc[:, keep_indices].copy()
    out = out.loc[:, ~out.columns.duplicated(keep="first")]
    for canonical, series in resolved_cols.items():
        out[canonical] = series
    if "Volume" not in out.columns:
        out["Volume"] = np.nan
    if any(c not in out.columns for c in ["Open", "High", "Low", "Close"]):
        return pd.DataFrame()
    return out.sort_index()


def _safe_float(v):
    try:
        x = float(v)
        return x if np.isfinite(x) else np.nan
    except Exception:
        return np.nan


def _rsi(s: pd.Series, period: int = 14) -> float:
    x = pd.to_numeric(s, errors="coerce")
    d = x.diff()
    gain = d.clip(lower=0).ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    loss = (-d.clip(upper=0)).ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    if len(x) == 0 or pd.isna(gain.iloc[-1]) or pd.isna(loss.iloc[-1]):
        return np.nan
    if loss.iloc[-1] == 0:
        return 100.0
    rs = gain.iloc[-1] / loss.iloc[-1]
    return float(100 - 100 / (1 + rs))


def _returns(s: pd.Series, n: int) -> float:
    x = pd.to_numeric(s, errors="coerce").dropna()
    if len(x) <= n:
        return np.nan
    return _safe_float(x.iloc[-1] / x.iloc[-1 - n] - 1.0)


def _atr(df: pd.DataFrame, period: int = 14) -> float:
    h = pd.to_numeric(df.get("High"), errors="coerce")
    l = pd.to_numeric(df.get("Low"), errors="coerce")
    c = pd.to_numeric(df.get("Close"), errors="coerce")
    pc = c.shift(1)
    tr = pd.concat([(h - l), (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    v = tr.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    return _safe_float(v.iloc[-1]) if len(v) else np.nan


def _price_features(df: pd.DataFrame) -> dict[str, float]:
    c = pd.to_numeric(df["Close"], errors="coerce")
    h = pd.to_numeric(df["High"], errors="coerce")
    l = pd.to_numeric(df["Low"], errors="coerce")
    o = pd.to_numeric(df["Open"], errors="coerce")
    v = pd.to_numeric(df["Volume"], errors="coerce")

    close = _safe_float(c.iloc[-1])
    open_ = _safe_float(o.iloc[-1])
    high = _safe_float(h.iloc[-1])
    low = _safe_float(l.iloc[-1])
    vol = _safe_float(v.iloc[-1])

    ma20 = _safe_float(
        c.rolling(
            20,
            min_periods=20,
        ).mean().iloc[-1]
    )

    ma50 = _safe_float(
        c.rolling(
            50,
            min_periods=50,
        ).mean().iloc[-1]
    )

    vma20 = _safe_float(
        v.rolling(
            20,
            min_periods=20,
        ).mean().iloc[-1]
    )

    market_vol20 = _safe_float(
        c.pct_change()
        .rolling(
            20,
            min_periods=20,
        )
        .std()
        .iloc[-1]
    )

    atr_raw = _atr(df)
    atr_pct = _safe_float(atr_raw / close) if np.isfinite(atr_raw) and np.isfinite(close) and close else np.nan

    return {
        "open": open_,
        "high": high,
        "low": low,
        "close": close,
        "volume": vol,
        "volume_ma20": vma20,
        "ret_1": _returns(c, 1),
        "ret_3": _returns(c, 3),
        "ret_6": _returns(c, 6),
        "ret_12": _returns(c, 12),
        "ret_24": _returns(c, 24),
        "rsi14": _rsi(c),
        "atr14": atr_pct,
        "ma20_ratio": (
            close / ma20 - 1
            if np.isfinite(close)
            and np.isfinite(ma20)
            and ma20
            else np.nan
        ),
        "ma50_ratio": (
            close / ma50 - 1
            if np.isfinite(close)
            and np.isfinite(ma50)
            and ma50
            else np.nan
        ),
        "volume_ratio": (
            vol / vma20
            if np.isfinite(vol)
            and np.isfinite(vma20)
            and vma20
            else np.nan
        ),
        "range_pct": (
            (high - low) / close
            if np.isfinite(high)
            and np.isfinite(low)
            and np.isfinite(close)
            and close
            else np.nan
        ),
        "body_pct": (
            (close - open_) / open_
            if np.isfinite(close)
            and np.isfinite(open_)
            and open_
            else np.nan
        ),
        "market_vol_20": market_vol20,
    }



def _market_features(market_df: pd.DataFrame | None) -> dict[str, float]:
    keys = [
        "nifty_close",
        "market_ret_1",
        "market_ret_3",
        "market_ret_6",
        "market_ret_12",
        "market_rsi14",
        "market_vol_20",
        "nifty_ma20_ratio",
        "nifty_ma50_ratio",
    ]

    if (
        market_df is None
        or market_df.empty
    ):
        return {
            key: np.nan
            for key in keys
        }

    market_df = _normalize_price_frame(
        market_df
    )

    if (
        market_df.empty
        or "Close" not in market_df.columns
    ):
        return {
            key: np.nan
            for key in keys
        }

    c = pd.to_numeric(
        market_df["Close"],
        errors="coerce",
    )

    ma20 = _safe_float(
        c.rolling(
            20,
            min_periods=20,
        ).mean().iloc[-1]
    )

    ma50 = _safe_float(
        c.rolling(
            50,
            min_periods=50,
        ).mean().iloc[-1]
    )

    vol20 = _safe_float(
        c.pct_change()
        .rolling(
            20,
            min_periods=20,
        )
        .std()
        .iloc[-1]
    )

    close = _safe_float(
        c.iloc[-1]
    )

    return {
        "nifty_close": close,
        "market_ret_1": _returns(c, 1),
        "market_ret_3": _returns(c, 3),
        "market_ret_6": _returns(c, 6),
        "market_ret_12": _returns(c, 12),
        "market_rsi14": _rsi(c),
        "market_vol_20": vol20,
        "nifty_ma20_ratio": (
            close / ma20 - 1
            if np.isfinite(close)
            and np.isfinite(ma20)
            and ma20
            else np.nan
        ),
        "nifty_ma50_ratio": (
            close / ma50 - 1
            if np.isfinite(close)
            and np.isfinite(ma50)
            and ma50
            else np.nan
        ),
    }



def _cross_sectional(rows: list[dict[str, Any]]) -> None:
    frame = pd.DataFrame(rows)
    for source, out in [("ret_1", "xs_ret_1_rank"), ("ret_6", "xs_ret_6_rank"),
                        ("ret_12", "xs_ret_12_rank"), ("volume_ratio", "xs_volume_ratio_rank")]:
        if source in frame:
            frame[out] = frame[source].rank(pct=True)
    valid = pd.to_numeric(frame.get("ret_1"), errors="coerce")
    breadth = float((valid > 0).mean()) if valid.notna().any() else np.nan
    for i, row in enumerate(rows):
        for col in ["xs_ret_1_rank","xs_ret_6_rank","xs_ret_12_rank","xs_volume_ratio_rank"]:
            rows[i][col] = _safe_float(frame.iloc[i].get(col))
        rows[i]["xs_breadth_up_pct"] = breadth


def build_feature_rows(items: list[dict[str, Any]]) -> pd.DataFrame:
    """Build one certified-feature row per live symbol.

    Each item must contain: symbol, price_df, market_df, news_items,
    matched_news, announcements, event_risk, and optional fo dict.
    """
    rows: list[dict[str, Any]] = []
    session_rows: list[dict[str, Any]] = []
    session_features = bool(_load_market_only_manifest().get("session_reset_features"))
    for item in items:
        price_df = _normalize_price_frame(item["price_df"])
        if price_df.empty:
            continue
        pf = _price_features(price_df)
        mf = _market_features(item.get("market_df"))
        row: dict[str, Any] = {**pf, **mf}
        row["relative_ret_1"] = pf["ret_1"] - mf["market_ret_1"] if np.isfinite(pf["ret_1"]) and np.isfinite(mf["market_ret_1"]) else np.nan
        row["relative_ret_6"] = pf["ret_6"] - mf["market_ret_6"] if np.isfinite(pf["ret_6"]) and np.isfinite(mf["market_ret_6"]) else np.nan
        row["relative_ret_12"] = pf["ret_12"] - mf["market_ret_12"] if np.isfinite(pf["ret_12"]) and np.isfinite(mf["market_ret_12"]) else np.nan
        if session_features:
            session_day = price_df.index[-1].date()
            stock_today = price_df.loc[price_df.index.date == session_day]
            market = _normalize_price_frame(item.get("market_df"))
            last_stock_bar = price_df.index[-1]
            market_today = market.loc[(market.index.date == session_day) & (market.index <= last_stock_bar)] if not market.empty else market
            if not market_today.empty and last_stock_bar - market_today.index[-1] > pd.Timedelta(minutes=5):
                market_today = market_today.iloc[:0]
            session_row = {**_price_features(stock_today), **_market_features(market_today)}
            for bars in (1, 6, 12):
                session_row[f"relative_ret_{bars}"] = session_row[f"ret_{bars}"] - session_row[f"market_ret_{bars}"]
            session_rows.append(session_row)
        row["fundamentals_available"] = 0.0
        row["price_market_ready"] = float(all(np.isfinite(row.get(k, np.nan)) for k in ["close","volume","nifty_close"]))

        # News/event fields. The dashboard's current RSS pull is the authoritative
        # live input here; missing windows remain explicitly missing.
        matched = item.get("matched_news") or []
        decision_ts = item.get("decision_ts")
        try:
            now = pd.Timestamp(decision_ts) if decision_ts is not None else pd.Timestamp.now(tz="UTC")
            if now.tzinfo is None:
                now = now.tz_localize("Asia/Kolkata")
            now = now.tz_convert("UTC")
        except Exception:
            now = pd.Timestamp.now(tz="UTC")
        scores = {"1h": [], "6h": [], "24h": []}
        for n in matched:
            try:
                ts = pd.Timestamp(n.get("published"))
                if ts.tzinfo is None: ts = ts.tz_localize("UTC")
                age = (now - ts).total_seconds() / 3600
            except Exception:
                age = np.inf
            text = (n.get("title", "") + " " + n.get("summary", "")).lower()
            pos = sum(w in text for w in ("beat", "growth", "upgrade", "profit", "order", "strong"))
            neg = sum(w in text for w in ("miss", "downgrade", "loss", "probe", "penalty", "weak"))
            sent = (pos - neg) / max(2, pos + neg)
            for window, hours in [("1h",1),("6h",6),("24h",24)]:
                if age <= hours: scores[window].append((sent, age))
        for window in scores:
            vals = scores[window]
            row[f"news_sentiment_{window}"] = float(np.mean([v[0] for v in vals])) if vals else np.nan
            row[f"news_intensity_{window}"] = float(len(vals))
        row["news_sentiment_missing"] = float(pd.isna(row["news_sentiment_24h"]))
        row["news_intensity_missing"] = float(pd.isna(row["news_intensity_24h"]))
        row["news_novelty_missing"] = 1.0
        row["news_novelty_24h"] = np.nan
        row["news_impact_24h"] = float(sum(1 for n in matched if n.get("high_impact")))
        row["news_available"] = float(bool(matched))
        for w in ("1h","6h","24h"):
            row[f"missing_news_sentiment_{w}"] = float(pd.isna(row[f"news_sentiment_{w}"]))
        row["missing_news_novelty_24h"] = 1.0
        row["news_mood_score"] = row["news_sentiment_24h"]
        row["news_event_pressure"] = float(item.get("event_risk", np.nan))
        row["event_available"] = float(bool(item.get("announcements")))
        row["event_high_impact"] = float(bool(item.get("announcements")))
        row["event_age_minutes"] = np.nan

        fo = item.get("fo") or {}
        row["fno_pcr"] = _safe_float(fo.get("pcr")); row["fno_available"] = float(bool(fo))
        row["fno_oi_change"] = np.nan; row["fno_iv_change"] = np.nan
        row["fno_pcr_missing"] = float(pd.isna(row["fno_pcr"]))
        row["fno_oi_change_missing"] = 1.0; row["fno_iv_change_missing"] = 1.0
        for k in ["fno_fut_close","fno_fut_return","fno_fut_oi","fno_fut_oi_change","fno_fut_oi_z20","fno_basis_pct","fno_pcr_oi","fno_pcr_volume","fno_call_oi","fno_put_oi","fno_call_volume","fno_put_volume","fno_max_pain","fno_underlying","fno_expiry_days"]:
            row[k] = np.nan
        row["fno_near_expiry"] = np.nan

        for k in ["fundamental_revenue","fundamental_ebitda","fundamental_ebit","fundamental_pat","fundamental_eps","fundamental_operating_cash_flow","fundamental_free_cash_flow","fundamental_total_debt","fundamental_cash","fundamental_equity","fundamental_finance_cost","fundamental_total_equity","fundamental_age_days"]:
            row[k] = np.nan
        row["step43_certified"] = 1.0 if item.get("symbol", "").replace(".NS","") in {"BHARTIARTL","RELIANCE","SBIN"} else 0.0
        row["ready_market_price"] = row["price_market_ready"]
        row["ready_market_context"] = float(np.isfinite(row["nifty_close"]))
        row["ready_news"] = row["news_available"]
        row["ready_events"] = row["event_available"]
        row["ready_fno"] = row["fno_available"]
        row["ready_fundamentals"] = row["fundamentals_available"]
        row["information_groups_available"] = sum(bool(row[k]) for k in ["ready_market_price","ready_market_context","ready_news","ready_events","ready_fno","ready_fundamentals"])
        row["multi_factor_partial_ready"] = float(row["information_groups_available"] >= 2)
        row["multi_factor_full_ready"] = float(row["information_groups_available"] == 6)
        row["data_readiness_score"] = row["information_groups_available"] / 6.0
        row["_symbol"] = item.get("symbol", "")
        row["_decision_ts"] = str(price_df.index[-1]) if hasattr(price_df.index[-1], "__str__") else ""
        rows.append(row)

    if not rows:
        return pd.DataFrame(columns=["_symbol", "_decision_ts", *FEATURES])
    _cross_sectional(rows)
    frame = pd.DataFrame(rows)
    # Production training included a second suffixed feature surface. The
    # suffix values are copies of the corresponding live base inputs; this is
    # deterministic and does not introduce target-derived information.
    for base in [c for c in FEATURES if c.endswith("_extra")]:
        src = base[:-6]
        frame[base] = frame[src] if src in frame.columns else np.nan
    for c in FEATURES:
        if c not in frame.columns: frame[c] = np.nan
    frame = frame[["_symbol","_decision_ts"] + FEATURES]
    if session_rows:
        _cross_sectional(session_rows)
        frame = pd.concat([frame, pd.DataFrame(session_rows).add_prefix("session_")], axis=1)
    return frame


def audit_input_frame(feature_df: pd.DataFrame) -> dict[str, Any]:
    """Audit the actual live feature row without changing model inference."""
    missing_contract = [c for c in FEATURES if c not in feature_df.columns]
    x = feature_df.reindex(columns=FEATURES).copy()
    missing_values = [
        c for c in FEATURES
        if c not in x.columns or pd.isna(x.iloc[0][c])
    ] if len(x) else list(FEATURES)

    model_empty_statistics = []
    try:
        imp = _model().named_steps.get("imputer")
        stats = getattr(imp, "statistics_", None)
        if stats is not None:
            model_empty_statistics = [
                FEATURES[i]
                for i, v in enumerate(stats)
                if pd.isna(v)
            ]
    except Exception:
        pass

    return {
        "feature_count": len(FEATURES),
        "missing_contract_columns": missing_contract,
        "missing_input_feature_count": len(missing_values),
        "missing_input_features": missing_values,
        "model_fit_empty_feature_count": len(model_empty_statistics),
        "model_fit_empty_features": model_empty_statistics,
    }


def _optional_blocks_absent(feature_df: pd.DataFrame) -> bool:
    if feature_df.empty:
        return False
    readiness = pd.to_numeric(feature_df.get("data_readiness_score", np.nan), errors="coerce")
    if readiness.isna().any() or float(readiness.min()) < 0.70:
        return True
    for flag in ("ready_news", "ready_fno", "ready_fundamentals"):
        if flag in feature_df.columns:
            vals = pd.to_numeric(feature_df[flag], errors="coerce").fillna(0.0)
            if float(vals.min()) < 1.0:
                return True
    return False


def predict(
    feature_df: pd.DataFrame,
    *,
    use_market_fallback: bool = True,
    max_age_days: int | None = None,
    allow_stale_model: bool = False,
    min_feature_coverage: float = MIN_LIVE_FEATURE_COVERAGE,
    check_degenerate: bool = True,
    buy_threshold: float = 0.55,
    sell_threshold: float = 0.45,
    now: Any = None,
) -> list[dict[str, Any]]:
    if feature_df is None or feature_df.empty:
        return []

    optional_absent = _optional_blocks_absent(feature_df)
    use_fallback = bool(use_market_fallback and optional_absent and MARKET_ONLY_MANIFEST_PATH.exists())
    if optional_absent and not use_fallback:
        out = []
        for i in range(len(feature_df)):
            row = feature_df.iloc[i]
            decision_ts = pd.Timestamp(row["_decision_ts"])
            if decision_ts.tzinfo is None:
                decision_ts = decision_ts.tz_localize("Asia/Kolkata")
            else:
                decision_ts = decision_ts.tz_convert("Asia/Kolkata")
            out.append({
                "symbol": row["_symbol"],
                "decision_timestamp": str(decision_ts),
                "probability_up": np.nan,
                "probability_down": np.nan,
                "probability_up_15m": np.nan,
                "probability_up_30m": np.nan,
                "probability_down_30m": np.nan,
                "expected_return": np.nan,
                "signal": "HOLD",
                "reason": "OPTIONAL_BLOCKS_ABSENT_NO_FALLBACK",
                "horizon_minutes": None,
                "prediction_horizon": None,
                "signal_horizon_end": None,
                "signal_price_reference": _safe_float(row.get("close", np.nan)),
                "confidence": "LOW",
                "feature_count": len(FEATURES),
                "feature_coverage": float(feature_coverage_fraction(feature_df.iloc[[i]], FEATURES)),
                "data_readiness_score": float(row.get("data_readiness_score", np.nan)),
                "input_audit": audit_input_frame(feature_df.iloc[[i]]),
                "model_role": "none_optional_blocks_absent",
                "model_age_days": None,
                "model_family": _MANIFEST.get("model_family"),
                "target": None,
                "positive_class": 1,
                "positive_class_meaning": "UP",
            })
        return out

    if use_fallback:
        bundle = _market_only_models()
        active_manifest = bundle["manifest"]
        active_features = bundle["features"]
        clf = bundle["clf"]
        reg = bundle["reg"]
        model_role = str(active_manifest.get("model_role", "market_only_fallback"))
        horizon_minutes = int(active_manifest["horizon_minutes"])
        if horizon_minutes <= 0 or not active_manifest.get("target"):
            raise ValueError("Market-only fallback must declare its forecast horizon and target")
        positive_meaning = f"UP: future {horizon_minutes}-minute return > 0"
        positive_class = 1
    else:
        contract = model_target_contract()
        active_manifest = _MANIFEST
        active_features = FEATURES
        clf = _model()
        reg = None
        model_role = "full_multifactor"
        horizon_minutes = 30
        positive_meaning = contract["positive_class_meaning"]
        positive_class = contract["positive_class"]

    if use_fallback and active_manifest.get("session_reset_features"):
        model_frame = feature_df.filter(regex="^session_").rename(columns=lambda col: col.removeprefix("session_"))
    else:
        model_frame = feature_df
    missing = [c for c in active_features if c not in model_frame.columns]
    if missing:
        raise ValueError(f"Production feature contract missing columns: {missing}")

    age_limit = _configured_max_model_age_days() if max_age_days is None else int(max_age_days)
    freshness = check_model_freshness(
        active_manifest.get("training_end_exclusive"),
        now=now,
        max_age_days=age_limit,
    )
    if not freshness["ok"] and not allow_stale_model:
        raise RuntimeError(str(freshness["reason"]))

    coverages = [
        feature_coverage_fraction(model_frame.iloc[[i]], active_features)
        for i in range(len(feature_df))
    ]
    low_cov = [
        (str(feature_df.iloc[i].get("_symbol") or i), cov)
        for i, cov in enumerate(coverages)
        if cov < float(min_feature_coverage)
    ]
    if low_cov:
        sample = ", ".join(f"{sym}={cov:.1%}" for sym, cov in low_cov[:5])
        raise ValueError(
            f"Live feature coverage below required {min_feature_coverage:.0%} for {model_role}: {sample}"
        )

    X = model_frame[active_features].copy()
    probs = np.clip(clf.predict_proba(X)[:, 1], 0.0, 1.0)
    if check_degenerate:
        deg = check_degenerate_probabilities(
            probs,
            buy_threshold=buy_threshold,
            sell_threshold=sell_threshold,
        )
        if not deg["ok"]:
            raise RuntimeError(str(deg["reason"]))

    exp_returns = reg.predict(X) if reg is not None else np.full(len(X), np.nan, dtype=float)

    out = []
    for i, p_raw in enumerate(probs):
        p = float(np.clip(p_raw, 0.0, 1.0))
        signal = "BUY" if p >= buy_threshold else ("SELL" if p <= sell_threshold else "HOLD")
        row = feature_df.iloc[i]
        audit = audit_input_frame(feature_df.iloc[[i]])
        decision_ts = pd.Timestamp(row["_decision_ts"])
        if decision_ts.tzinfo is None:
            decision_ts = decision_ts.tz_localize("Asia/Kolkata")
        else:
            decision_ts = decision_ts.tz_convert("Asia/Kolkata")
        exp_ret = _safe_float(exp_returns[i])
        out.append({
            "symbol": row["_symbol"],
            "decision_timestamp": str(decision_ts),
            "probability_up": p,
            "probability_down": float(1.0 - p),
            "probability_up_15m": p if horizon_minutes == 15 else np.nan,
            "probability_up_30m": p if horizon_minutes == 30 else np.nan,
            "probability_down_30m": float(1.0 - p) if horizon_minutes == 30 else np.nan,
            "expected_return": exp_ret,
            "signal": signal,
            "horizon_minutes": horizon_minutes,
            "prediction_horizon": f"{horizon_minutes}m",
            "signal_horizon_end": str(decision_ts + pd.Timedelta(minutes=horizon_minutes)),
            "signal_price_reference": _safe_float(row.get("close", np.nan)),
            "confidence": "HIGH" if abs(p - 0.5) >= 0.25 else ("MEDIUM" if abs(p - 0.5) >= 0.12 else "LOW"),
            "feature_count": len(active_features),
            "feature_coverage": float(coverages[i]),
            "data_readiness_score": float(row.get("data_readiness_score", np.nan)),
            "input_audit": audit,
            "model_role": model_role,
            "model_age_days": freshness.get("age_days"),
            "model_family": active_manifest.get("model_family"),
            "target": active_manifest.get("target"),
            "positive_class": positive_class,
            "positive_class_meaning": positive_meaning,
        })
    return out
