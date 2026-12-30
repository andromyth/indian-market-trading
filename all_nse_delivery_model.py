"""Live ALL-NSE Delivery model adapter.

This module promotes the already-built ALL-NSE 59-feature Delivery candidate to
the live Delivery path without retraining it.

Design:
- Candidate artifacts remain in Google Drive, not GitHub.
- The branch replacement manifest hashes are verified before use.
- The current official NSE security-wise historical interface supplies the
  point-in-time OHLCV + delivery inputs for the selected symbol.
- Official NSE NIFTY 50 / NIFTY BANK history supplies market context.
- Optional information remains explicit and point-in-time; current/future values are not silently substituted.
- Any current NSE equity with the required clean history can be scored; the build-time trainable list remains provenance.
- No order-placement code exists here.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
from datetime import date, timedelta, datetime, time
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from nse_data_layer import (
    fetch_equity_history,
    fetch_index_history,
    fetch_nse_drive_bulk_symbol_history,
    fetch_nse_equity_universe,
)
from delivery_training_universe import benchmark_for_symbol
from delivery_signal_policy import BUY_P, SELL_P, MIN_EXPECTED_RETURN, fallback_policy, resolve_policy
from multifactor_data_layer_v2 import build_feature_matrix


DRIVE_MODEL_ROOT = (
    "models/all_nse_delivery_multifactor_replacement_2026"
)

REMOTE_MANIFEST = (
    f"{DRIVE_MODEL_ROOT}/ALL_NSE_MULTIFACTOR_59_MODEL_MANIFEST_2026.json"
)

REMOTE_CLASSIFIER = (
    f"{DRIVE_MODEL_ROOT}/deployment_all_nse_next_session_multifactor59_classifier_2026.joblib"
)

REMOTE_REGRESSOR = (
    f"{DRIVE_MODEL_ROOT}/deployment_all_nse_next_session_multifactor59_regressor_2026.joblib"
)

CACHE_ROOT = (
    Path(__file__).resolve().parent
    / "data"
    / "all_nse_delivery_replacement"
)

LOCAL_MANIFEST = CACHE_ROOT / "ALL_NSE_MULTIFACTOR_59_MODEL_MANIFEST_2026.json"
LOCAL_CLASSIFIER = CACHE_ROOT / "deployment_all_nse_next_session_multifactor59_classifier_2026.joblib"
LOCAL_REGRESSOR = CACHE_ROOT / "deployment_all_nse_next_session_multifactor59_regressor_2026.joblib"

EXPECTED_ENGINE_VERSIONS = {
    "2026-all-nse-delivery-multifactor-59-replacement-v1",
    # Compatibility with the replacement artifact set already built before
    # the branch version string was normalized. No model data is changed.
    "2026-all-nse-delivery-multifactor-59-candidate-v2",
    # Current candidate builder emits this version; all feature-contract and
    # classifier/regressor SHA-256 checks below still apply unchanged.
    "2026-all-nse-delivery-multifactor-59-replacement-v2",
}

BANK_SYMBOLS = {
    "HDFCBANK",
    "ICICIBANK",
    "SBIN",
    "AXISBANK",
    "KOTAKBANK",
    "INDUSINDBK",
    "BANKBARODA",
    "PNB",
}

POLICY_REMOTE = f"{DRIVE_MODEL_ROOT}/ACTIVE_SIGNAL_POLICY.json"
LOCAL_POLICY = CACHE_ROOT / "ACTIVE_SIGNAL_POLICY.json"

_manifest_cache: dict[str, Any] | None = None
_classifier = None
_regressor = None
_signal_policy_cache: dict[str, Any] | None = None
_current_nse_symbol_cache: set[str] | None = None
_current_nse_symbol_cache_at: float = 0.0


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _normalize_symbol(symbol: str) -> str:
    s = str(symbol or "").strip().upper()
    if s.endswith(".NS") or s.endswith(".BO"):
        s = s.rsplit(".", 1)[0]
    return s


def _safe_float(value: Any) -> float:
    try:
        x = float(value)
        return x if np.isfinite(x) else np.nan
    except Exception:
        return np.nan


def _drive_download(remote_relative_path: str, local_path: Path) -> None:
    """Download one small release artifact from the configured Google Drive."""
    from persistent_store import GoogleDriveStore
    from googleapiclient.http import MediaIoBaseDownload

    store = GoogleDriveStore()

    parts = remote_relative_path.strip("/").split("/")
    parent = store.root_id

    for part in parts[:-1]:
        found = store._find_child(parent, part)
        if not found:
            raise FileNotFoundError(
                f"Google Drive path component not found: {part}"
            )
        parent = found["id"]

    name = parts[-1]
    found = store._find_child(parent, name)

    if not found:
        raise FileNotFoundError(
            f"Google Drive artifact not found: {remote_relative_path}"
        )

    request = store.service.files().get_media(fileId=found["id"])
    buf = io.BytesIO()
    downloader = MediaIoBaseDownload(buf, request)

    done = False
    while not done:
        _, done = downloader.next_chunk()

    local_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    local_path.write_bytes(buf.getvalue())


def _ensure_artifacts() -> None:
    CACHE_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    needed = [
        (REMOTE_MANIFEST, LOCAL_MANIFEST),
        (REMOTE_CLASSIFIER, LOCAL_CLASSIFIER),
        (REMOTE_REGRESSOR, LOCAL_REGRESSOR),
    ]

    for remote, local in needed:
        if not local.exists() or local.stat().st_size == 0:
            _drive_download(remote, local)


def _signal_policy() -> dict[str, Any]:
    global _signal_policy_cache
    if _signal_policy_cache is not None:
        return _signal_policy_cache
    try:
        if not LOCAL_POLICY.exists() or LOCAL_POLICY.stat().st_size == 0:
            _drive_download(POLICY_REMOTE, LOCAL_POLICY)
        policy = resolve_policy(json.loads(LOCAL_POLICY.read_text(encoding="utf-8")))
    except Exception as exc:
        policy = fallback_policy(f"cannot load ACTIVE_SIGNAL_POLICY.json ({type(exc).__name__})")
    _signal_policy_cache = policy
    return policy


def _current_nse_symbol_set() -> set[str]:
    global _current_nse_symbol_cache, _current_nse_symbol_cache_at
    now = datetime.now().timestamp()
    if _current_nse_symbol_cache is not None and (now - _current_nse_symbol_cache_at) < 900:
        return _current_nse_symbol_cache
    try:
        frame = fetch_nse_equity_universe(force_refresh=False)
        if frame is None or frame.empty:
            return set()
        col = next((c for c in frame.columns if str(c).strip().upper() in {"SYMBOL","CH_SYMBOL","SYMBOL_NAME"}), None)
        if col is None:
            return set()
        values = {_normalize_symbol(v) for v in frame[col].dropna().astype(str) if str(v).strip()}
        _current_nse_symbol_cache = {x for x in values if x}
        _current_nse_symbol_cache_at = now
        return _current_nse_symbol_cache
    except Exception:
        return set()


def _dynamic_history_eligibility(symbol: str, as_of_date: date, minimum_history: int) -> bool:
    root = _normalize_symbol(symbol)
    try:
        history = fetch_equity_history(
            root,
            as_of_date - timedelta(days=370),
            as_of_date,
            series="ALL",
            sync_drive=True,
        )
    except Exception:
        return False
    if history is None or history.empty:
        return False
    x = history.copy()
    required = ("date","open","high","low","close")
    if any(c not in x.columns for c in required):
        return False
    x["date"] = pd.to_datetime(x["date"], errors="coerce").dt.normalize()
    for c in ("open","high","low","close"):
        x[c] = pd.to_numeric(x[c], errors="coerce")
    x = x.dropna(subset=list(required)).sort_values("date").drop_duplicates("date", keep="last")
    return int(x["date"].nunique()) >= int(minimum_history)


def _load_manifest() -> dict[str, Any]:
    global _manifest_cache

    if _manifest_cache is not None:
        return _manifest_cache

    _ensure_artifacts()

    with LOCAL_MANIFEST.open(
        "r",
        encoding="utf-8",
    ) as fh:
        manifest = json.load(fh)

    if manifest.get("engine_version") not in EXPECTED_ENGINE_VERSIONS:
        raise RuntimeError(
            "Unexpected ALL-NSE Delivery replacement engine version: "
            f"{manifest.get('engine_version')!r}"
        )

    if int(manifest.get("feature_count", 0)) != 59:
        raise RuntimeError(
            "ALL-NSE Delivery candidate must expose exactly 59 features."
        )

    universe = manifest.get("universe", {})
    universe_symbol_count = int(manifest.get("universe_symbol_count", universe.get("universe_symbol_count", 0)))
    trainable_symbol_count = int(manifest.get("trainable_symbol_count", universe.get("trainable_symbol_count", 0)))
    if universe_symbol_count < 1:
        raise RuntimeError("ALL-NSE replacement manifest has an invalid universe size.")
    if trainable_symbol_count < 1 or trainable_symbol_count > universe_symbol_count:
        raise RuntimeError("ALL-NSE replacement manifest has an invalid trainable-symbol count.")

    _manifest_cache = manifest
    return manifest


def _patch_sklearn_compat(model):
    try:
        for step_name in ("imputer",):
            step = getattr(
                model,
                "named_steps",
                {},
            ).get(step_name)

            if (
                step is not None
                and not hasattr(step, "_fill_dtype")
                and hasattr(step, "_fit_dtype")
            ):
                step._fill_dtype = step._fit_dtype
    except Exception:
        pass

    return model


def _load_models():
    global _classifier, _regressor

    manifest = _load_manifest()
    _ensure_artifacts()

    next_session = manifest.get("artifacts", {}).get("next_session", {})
    expected_classifier_sha = next_session.get("classifier_sha256")
    expected_regressor_sha = next_session.get("regressor_sha256")
    if expected_classifier_sha and _sha256(LOCAL_CLASSIFIER) != expected_classifier_sha:
        raise RuntimeError("ALL-NSE replacement classifier SHA-256 does not match its branch manifest.")
    if expected_regressor_sha and _sha256(LOCAL_REGRESSOR) != expected_regressor_sha:
        raise RuntimeError("ALL-NSE replacement regressor SHA-256 does not match its branch manifest.")

    if _classifier is None:
        _classifier = _patch_sklearn_compat(
            joblib.load(LOCAL_CLASSIFIER)
        )

    if _regressor is None:
        _regressor = _patch_sklearn_compat(
            joblib.load(LOCAL_REGRESSOR)
        )

    for label, model in (
        ("classifier", _classifier),
        ("regressor", _regressor),
    ):
        count = int(
            getattr(
                model,
                "n_features_in_",
                0,
            )
        )

        if count != 59:
            raise RuntimeError(
                f"ALL-NSE Delivery {label} exposes "
                f"{count} features, expected 59."
            )

    classifier_features = list(
        getattr(
            _classifier,
            "feature_names_in_",
            [],
        )
    )

    manifest_features = list(
        manifest.get("features", [])
    )

    if (
        len(classifier_features) != 59
        or classifier_features != manifest_features
    ):
        raise RuntimeError(
            "ALL-NSE Delivery classifier feature contract "
            "does not exactly match its locked manifest."
        )

    return _classifier, _regressor, manifest


def model_status() -> dict[str, Any]:
    clf, reg, manifest = _load_models()

    return {
        "status": "READY",
        "engine_version": manifest.get("engine_version"),
        "feature_count": int(
            manifest.get("feature_count", 0)
        ),
        "universe_symbol_count": int(
            manifest.get("universe_symbol_count", 0)
        ),
        "trainable_symbol_count": int(
            manifest.get("trainable_symbol_count", 0)
        ),
        "excluded_symbol_count": int(
            manifest.get("excluded_symbol_count", 0)
        ),
        "minimum_history_sessions": int(
            manifest.get("minimum_history_sessions", 60)
        ),
        "classifier_sha256": _sha256(LOCAL_CLASSIFIER),
        "regressor_sha256": _sha256(LOCAL_REGRESSOR),
        "manifest_sha256": _sha256(LOCAL_MANIFEST),
        "classifier_n_features": int(
            getattr(clf, "n_features_in_", 0)
        ),
        "regressor_n_features": int(
            getattr(reg, "n_features_in_", 0)
        ),
        "promotion_status_at_build": manifest.get(
            "promotion_status",
            "UNKNOWN",
        ),
        "live_status": "ACTIVE_ALL_NSE_DELIVERY_REPLACEMENT_BRANCH",
        "production_artifacts_originally_changed": bool(
            manifest.get(
                "production_artifacts_changed",
                False,
            )
        ),
    }


def supported_symbol(symbol: str) -> bool:
    root = _normalize_symbol(symbol)
    manifest = _load_manifest()
    trainable = {_normalize_symbol(x) for x in manifest.get("trainable_symbols", [])}
    if root in trainable:
        return True

    today = datetime.now().astimezone().date()
    minimum_history = int(manifest.get("minimum_history_sessions", 60))

    # The daily PIT builder is authoritative for newly eligible IPOs. This
    # avoids waiting for the next model rebuild after session 60 is reached.
    try:
        pit, _ = _latest_drive_pit_features(today)
        if pit is not None and not pit.empty and "symbol" in pit.columns:
            hit = pit[pit["symbol"].astype(str).str.upper().eq(root)]
            if not hit.empty:
                return True
    except Exception:
        pass

    if root not in _current_nse_symbol_set():
        return False
    return _dynamic_history_eligibility(root, today, minimum_history)


def universe_status() -> dict[str, Any]:
    manifest = _load_manifest()

    return {
        "universe_symbol_count": int(
            manifest.get("universe_symbol_count", 0)
        ),
        "trainable_symbol_count": int(
            manifest.get("trainable_symbol_count", 0)
        ),
        "excluded_symbol_count": int(
            manifest.get("excluded_symbol_count", 0)
        ),
        "minimum_history_sessions": int(
            manifest.get("minimum_history_sessions", 60)
        ),
        "engine_version": manifest.get(
            "engine_version"
        ),
    }


def _series(frame: pd.DataFrame, column: str) -> pd.Series:
    if column not in frame.columns:
        return pd.Series(
            index=frame.index,
            dtype="float64",
        )

    return pd.to_numeric(
        frame[column],
        errors="coerce",
    )


def _ret(series: pd.Series, n: int) -> float:
    x = series.dropna()

    if len(x) <= n:
        return np.nan

    return _safe_float(
        x.iloc[-1] / x.iloc[-1 - n] - 1.0
    )


def _rsi(series: pd.Series, n: int = 14) -> float:
    x = series.dropna()

    if len(x) < n + 1:
        return np.nan

    d = x.diff()

    gain = (
        d.clip(lower=0)
        .rolling(n)
        .mean()
        .iloc[-1]
    )

    loss = (
        (-d.clip(upper=0))
        .rolling(n)
        .mean()
        .iloc[-1]
    )

    if not np.isfinite(gain) or not np.isfinite(loss):
        return np.nan

    if loss == 0:
        return 100.0

    rs = gain / loss

    return float(
        100.0
        - 100.0 / (1.0 + rs)
    )


def _atr(frame: pd.DataFrame, n: int = 14) -> float:
    c = _series(frame, "close")
    h = _series(frame, "high")
    l = _series(frame, "low")

    prev = c.shift(1)

    tr = pd.concat(
        [
            h - l,
            (h - prev).abs(),
            (l - prev).abs(),
        ],
        axis=1,
    ).max(axis=1)

    value = (
        tr.ewm(
            alpha=1 / n,
            adjust=False,
            min_periods=n,
        )
        .mean()
        .iloc[-1]
    )

    return _safe_float(value)


def _market_features(market: pd.DataFrame) -> pd.DataFrame:
    if market is None or market.empty:
        return pd.DataFrame()

    x = market.copy()

    x.columns = [
        str(c).strip().lower()
        for c in x.columns
    ]

    if "date" not in x.columns or "close" not in x.columns:
        raise RuntimeError(
            "NSE benchmark history lacks date/close columns."
        )

    x["date"] = pd.to_datetime(
        x["date"],
        errors="coerce",
    ).dt.normalize()

    x["close"] = pd.to_numeric(
        x["close"],
        errors="coerce",
    )

    x = (
        x.dropna(
            subset=[
                "date",
                "close",
            ]
        )
        .sort_values("date")
        .drop_duplicates(
            "date",
            keep="last",
        )
        .reset_index(drop=True)
    )

    c = x["close"]

    d = c.diff()

    gain = (
        d.clip(lower=0)
        .rolling(14)
        .mean()
    )

    loss = (
        (-d.clip(upper=0))
        .rolling(14)
        .mean()
    )

    market_rsi = (
        100.0
        - 100.0 / (
            1.0 + gain / loss
        )
    )

    market_rsi = market_rsi.where(
        loss != 0,
        100.0,
    )

    ret = c.pct_change()

    out = pd.DataFrame({
        "date": x["date"],
        "market_ret_1": c.pct_change(1),
        "market_ret_3": c.pct_change(3),
        "market_ret_6": c.pct_change(6),
        "market_ret_12": c.pct_change(12),
        "market_rsi14": market_rsi,
    })

    out["market_mood_proxy"] = (
        out["market_ret_1"]
    )

    out["market_stress_proxy"] = (
        ret.rolling(20).std()
    )

    return out


def _dedupe_dataframe_columns(
    frame: pd.DataFrame,
) -> pd.DataFrame:
    """Make duplicate column names deterministic by keeping the first."""
    if frame is None or frame.empty:
        return pd.DataFrame()

    x = frame.copy()

    # Normalize labels first.
    x.columns = [
        str(col).strip().lower()
        for col in x.columns
    ]

    if x.columns.duplicated().any():
        x = x.loc[
            :,
            ~x.columns.duplicated(
                keep="first"
            ),
        ].copy()

    return x


def _build_latest_features(
    history: pd.DataFrame,
    market: pd.DataFrame,
) -> pd.DataFrame:

    x = _dedupe_dataframe_columns(
        history
    )

    if x.empty:
        raise RuntimeError(
            "Historical NSE frame is empty after column normalization."
        )

    required = [
        "date",
        "open",
        "high",
        "low",
        "close",
        "volume",
    ]

    for col in required:
        if col not in x.columns:
            x[col] = np.nan

    x["date"] = pd.to_datetime(
        x["date"],
        errors="coerce",
    ).dt.normalize()

    for col in [
        "open",
        "high",
        "low",
        "close",
        "volume",
        "delivery_qty",
        "delivery_pct",
    ]:
        if col not in x.columns:
            # Historical compact files may omit delivery fields. Preserve that
            # as explicit missing information so the trained model's imputation
            # policy can handle it; never fabricate delivery values.
            x[col] = np.nan

        x[col] = pd.to_numeric(
            x[col],
            errors="coerce",
        )

    x = (
        x.dropna(
            subset=[
                "date",
                "open",
                "high",
                "low",
                "close",
            ]
        )
        .sort_values("date")
        .drop_duplicates(
            "date",
            keep="last",
        )
        .reset_index(drop=True)
    )

    if len(x) < 60:
        raise RuntimeError(
            f"Only {len(x)} clean NSE EOD sessions are available; "
            "60 are required by the locked candidate."
        )

    c = x["close"]
    v = x["volume"]
    dp = x["delivery_pct"]
    dq = x["delivery_qty"]

    features = {}

    for n in [
        1,
        3,
        6,
        12,
        24,
        48,
    ]:
        features[f"ret_{n}"] = _ret(
            c,
            n,
        )

    ma20 = (
        c.rolling(
            20,
            min_periods=20,
        )
        .mean()
        .iloc[-1]
    )

    ma50 = (
        c.rolling(
            50,
            min_periods=50,
        )
        .mean()
        .iloc[-1]
    )

    vma20 = (
        v.rolling(
            20,
            min_periods=20,
        )
        .mean()
        .iloc[-1]
    )

    vstd20 = (
        v.rolling(
            20,
            min_periods=20,
        )
        .std()
        .iloc[-1]
    )

    last = _safe_float(
        c.iloc[-1]
    )

    last_open = _safe_float(
        x["open"].iloc[-1]
    )

    last_high = _safe_float(
        x["high"].iloc[-1]
    )

    last_low = _safe_float(
        x["low"].iloc[-1]
    )

    last_volume = _safe_float(
        v.iloc[-1]
    )

    features["rsi14"] = _rsi(
        c,
        14,
    )

    features["atr14"] = _atr(
        x,
        14,
    )

    features["ma20_ratio"] = (
        last / ma20 - 1.0
        if np.isfinite(ma20)
        and ma20 != 0
        else np.nan
    )

    features["ma50_ratio"] = (
        last / ma50 - 1.0
        if np.isfinite(ma50)
        and ma50 != 0
        else np.nan
    )

    features["volume_ratio"] = (
        last_volume / vma20
        if np.isfinite(last_volume)
        and np.isfinite(vma20)
        and vma20 != 0
        else np.nan
    )

    features["volume_z20"] = (
        (last_volume - vma20)
        / vstd20
        if np.isfinite(last_volume)
        and np.isfinite(vma20)
        and np.isfinite(vstd20)
        and vstd20 != 0
        else np.nan
    )

    # -------------------------------------------------------------------------
    # Point-in-time NSE delivery features
    # -------------------------------------------------------------------------

    delivery_pct = _safe_float(
        dp.iloc[-1]
        if len(dp)
        else np.nan
    )

    delivery_pct_prev = _safe_float(
        dp.iloc[-2]
        if len(dp) >= 2
        else np.nan
    )

    delivery_pct_ma20 = (
        dp.rolling(
            20,
            min_periods=10,
        )
        .mean()
        .iloc[-1]
        if len(dp) >= 10
        else np.nan
    )

    delivery_pct_std20 = (
        dp.rolling(
            20,
            min_periods=10,
        )
        .std()
        .iloc[-1]
        if len(dp) >= 10
        else np.nan
    )

    delivery_qty_ma20 = (
        dq.rolling(
            20,
            min_periods=10,
        )
        .mean()
        .iloc[-1]
        if len(dq) >= 10
        else np.nan
    )

    delivery_qty_std20 = (
        dq.rolling(
            20,
            min_periods=10,
        )
        .std()
        .iloc[-1]
        if len(dq) >= 10
        else np.nan
    )

    delivery_qty = _safe_float(
        dq.iloc[-1]
        if len(dq)
        else np.nan
    )

    features["delivery_pct"] = (
        delivery_pct
    )

    features["delivery_pct_change_1"] = (
        delivery_pct - delivery_pct_prev
        if np.isfinite(delivery_pct)
        and np.isfinite(delivery_pct_prev)
        else np.nan
    )

    features["delivery_pct_ratio20"] = (
        delivery_pct / delivery_pct_ma20
        if np.isfinite(delivery_pct)
        and np.isfinite(delivery_pct_ma20)
        and delivery_pct_ma20 != 0
        else np.nan
    )

    features["delivery_pct_z20"] = (
        (delivery_pct - delivery_pct_ma20)
        / delivery_pct_std20
        if np.isfinite(delivery_pct)
        and np.isfinite(delivery_pct_ma20)
        and np.isfinite(delivery_pct_std20)
        and delivery_pct_std20 != 0
        else np.nan
    )

    features["delivery_qty_ratio20"] = (
        delivery_qty / delivery_qty_ma20
        if np.isfinite(delivery_qty)
        and np.isfinite(delivery_qty_ma20)
        and delivery_qty_ma20 != 0
        else np.nan
    )

    features["delivery_qty_z20"] = (
        (delivery_qty - delivery_qty_ma20)
        / delivery_qty_std20
        if np.isfinite(delivery_qty)
        and np.isfinite(delivery_qty_ma20)
        and np.isfinite(delivery_qty_std20)
        and delivery_qty_std20 != 0
        else np.nan
    )

    # -------------------------------------------------------------------------
    # Candle features
    # -------------------------------------------------------------------------

    features["range_pct"] = (
        (last_high - last_low) / last
        if np.isfinite(last_high)
        and np.isfinite(last_low)
        and np.isfinite(last)
        and last != 0
        else np.nan
    )

    features["body_pct"] = (
        (last - last_open) / last_open
        if np.isfinite(last)
        and np.isfinite(last_open)
        and last_open != 0
        else np.nan
    )

    features["up_bar"] = (
        1.0
        if np.isfinite(last)
        and np.isfinite(last_open)
        and last > last_open
        else 0.0
        if np.isfinite(last)
        and np.isfinite(last_open)
        else np.nan
    )

    # -------------------------------------------------------------------------
    # Official NSE market-context features
    # -------------------------------------------------------------------------

    market_features = _market_features(
        market
    )

    latest_market = (
        market_features[
            market_features["date"]
            <= x["date"].iloc[-1]
        ]
        .tail(1)
    )

    for col in [
        "market_ret_1",
        "market_ret_3",
        "market_ret_6",
        "market_ret_12",
        "market_rsi14",
        "market_mood_proxy",
        "market_stress_proxy",
    ]:

        if latest_market.empty:
            value = np.nan
        else:
            value = latest_market[
                col
            ].iloc[0]

        features[col] = _safe_float(
            value
        )

    for n in [
        1,
        6,
        12,
    ]:

        stock_value = features[
            f"ret_{n}"
        ]

        market_value = features[
            f"market_ret_{n}"
        ]

        features[
            f"relative_ret_{n}"
        ] = (
            stock_value - market_value
            if np.isfinite(stock_value)
            and np.isfinite(market_value)
            else np.nan
        )

    # -------------------------------------------------------------------------
    # Optional information layers.
    #
    # The locked candidate was trained with these fields explicitly missing in
    # the current research run. Leave them NaN rather than injecting current
    # information into a trained distribution that did not contain it.
    # -------------------------------------------------------------------------

    optional_features = [
        "news_available",
        "event_available",
        "event_high_impact",
        "fno_pcr",
        "fno_oi_change",
        "fno_iv_change",
        "fno_available",
        "fno_fut_close",
        "fno_fut_return",
        "fno_fut_oi",
        "fundamental_revenue",
        "fundamental_pat",
        "fundamental_eps",
        "fundamental_ebitda",
        "fundamental_finance_cost",
        "fundamental_total_equity",
        "fundamental_total_debt",
        "fundamental_cash",
        "fund_revenue_growth",
        "fund_pat_growth",
        "fund_eps_growth",
        "fund_ebitda_growth",
        "fund_pat_margin",
        "fund_debt_to_equity",
        "fund_cash_to_debt",
        "fundamental_age_days",
        "fundamental_stale_90d",
        "fundamental_stale_180d",
    ]

    for col in optional_features:
        features[col] = np.nan

    manifest = _load_manifest()
    feature_list = list(
        manifest["features"]
    )

    frame = pd.DataFrame(
        [
            features
        ]
    )

    for col in feature_list:
        if col not in frame.columns:
            frame[col] = np.nan

    frame = frame[
        feature_list
    ].apply(
        pd.to_numeric,
        errors="coerce",
    )

    return frame


# Cache the downloaded PIT snapshot by as-of date. Individual symbol
# predictions reuse the same in-memory frame instead of repeatedly listing and
# downloading the same Google Drive object during one Streamlit interaction.
@lru_cache(maxsize=3)
def _latest_drive_pit_features(as_of_date: date) -> tuple[pd.DataFrame, str | None]:
    """Load the latest persisted ALL-NSE Delivery PIT snapshot on/before date."""
    cache_dir = CACHE_ROOT / "pit"
    cache_dir.mkdir(parents=True, exist_ok=True)

    try:
        from persistent_store import GoogleDriveStore
        from googleapiclient.http import MediaIoBaseDownload

        store = GoogleDriveStore()

        features_folder = store._find_child(
            store.root_id,
            "features",
            "application/vnd.google-apps.folder",
        )
        if not features_folder:
            return pd.DataFrame(), None

        daily_folder = store._find_child(
            features_folder["id"],
            "daily",
            "application/vnd.google-apps.folder",
        )
        if not daily_folder:
            return pd.DataFrame(), None

        resp = store.service.files().list(
            q=(
                f"'{daily_folder['id']}' in parents "
                "and name contains 'DELIVERY_PIT_FEATURES_' "
                "and trashed = false"
            ),
            spaces="drive",
            fields="files(id,name)",
            pageSize=100,
            includeItemsFromAllDrives=True,
            supportsAllDrives=True,
        ).execute()

        candidates = []

        for item in resp.get("files", []):
            name = str(item.get("name", ""))
            m = re.search(
                r"DELIVERY_PIT_FEATURES_(20\d{2}-\d{2}-\d{2})\.parquet$",
                name,
            )
            if not m:
                continue

            try:
                d = pd.Timestamp(m.group(1)).date()
            except Exception:
                continue

            if d <= as_of_date:
                candidates.append((d, item["id"], name))

        if not candidates:
            return pd.DataFrame(), None

        target_date, file_id, name = max(
            candidates,
            key=lambda x: x[0],
        )

        local = cache_dir / name

        if not local.exists() or local.stat().st_size == 0:
            request = store.service.files().get_media(fileId=file_id)
            temp = local.with_suffix(".tmp")

            with temp.open("wb") as fh:
                downloader = MediaIoBaseDownload(
                    fh,
                    request,
                )
                done = False
                while not done:
                    _, done = downloader.next_chunk()

            temp.replace(local)

        frame = pd.read_parquet(local)

        if frame.empty:
            return pd.DataFrame(), str(target_date)

        return frame, str(target_date)

    except Exception:
        return pd.DataFrame(), None


def _pit_row_for_symbol(
    symbol: str,
    as_of_date: date,
) -> tuple[pd.DataFrame, str | None]:

    frame, snapshot_date = _latest_drive_pit_features(
        as_of_date
    )

    if frame.empty or "symbol" not in frame.columns:
        return pd.DataFrame(), snapshot_date

    x = frame.copy()

    x["symbol"] = (
        x["symbol"]
        .astype(str)
        .str.strip()
        .str.upper()
    )

    hit = x[
        x["symbol"] == _normalize_symbol(symbol)
    ].copy()

    if hit.empty:
        return pd.DataFrame(), snapshot_date

    for date_col in (
        "date",
        "prediction_date",
        "as_of_date",
        "feature_date",
    ):
        if date_col in hit.columns:
            parsed = pd.to_datetime(
                hit[date_col],
                errors="coerce",
            ).dt.normalize()

            hit["_pit_date"] = parsed

            hit = hit[
                hit["_pit_date"] <= pd.Timestamp(as_of_date)
            ]

            if not hit.empty:
                hit = hit.sort_values(
                    "_pit_date"
                ).tail(1)

            break

    return hit, snapshot_date


def _official_history(
    symbol: str,
    end_iso: str,
) -> pd.DataFrame:

    end = pd.Timestamp(end_iso).date()

    # Fast path: the project already maintains official NSE CM-UDiFF day files
    # in Google Drive. Read those persisted official rows first so an
    # interactive prediction does not spend minutes making repeated hosted-NSE
    # historical HTTP requests.
    fast_start = end - timedelta(days=180)
    try:
        history = fetch_nse_drive_bulk_symbol_history(
            symbol,
            fast_start,
            end,
            max_calendar_days=180,
        )
        if history is not None and not history.empty:
            clean = history.copy()
            if "date" in clean.columns:
                clean["date"] = pd.to_datetime(
                    clean["date"], errors="coerce"
                ).dt.normalize()
                clean = (
                    clean.dropna(subset=["date"])
                    .sort_values("date")
                    .drop_duplicates("date", keep="last")
                )
            if len(clean) >= 60:
                return clean.reset_index(drop=True)
    except Exception:
        pass

    # Fallback to the official security-wise NSE history endpoint only when
    # the persisted official archive does not contain enough sessions.
    start = end - timedelta(days=365)
    history = fetch_equity_history(
        symbol,
        start,
        end,
        series="EQ",
        sync_drive=True,
    )

    if history is None or history.empty:
        raise RuntimeError(
            f"NSE official EOD history unavailable for {symbol}; "
            "persisted official Drive archive also lacked the required history."
        )

    return history


@lru_cache(maxsize=32)
def _official_market_history(
    benchmark: str,
    end_iso: str,
) -> pd.DataFrame:

    end = pd.Timestamp(
        end_iso
    ).date()

    start = (
        end
        - timedelta(days=365)
    )

    market = fetch_index_history(
        benchmark,
        start,
        end,
        sync_drive=True,
    )

    if market is None or market.empty:
        raise RuntimeError(
            f"NSE official benchmark history unavailable for {benchmark}."
        )

    return market


def predict_symbol(
    symbol: str,
    decision_timestamp: Any = None,
    market_override: pd.DataFrame | None = None,
) -> dict[str, Any]:

    root = _normalize_symbol(
        symbol
    )

    if not supported_symbol(root):
        universe = universe_status()

        return {
            "symbol": root,
            "prediction_status": "BLOCKED",
            "reason": "symbol_not_in_current_all_nse_trainable_roster",
            "universe_symbol_count": universe[
                "universe_symbol_count"
            ],
            "trainable_symbol_count": universe[
                "trainable_symbol_count"
            ],
            "excluded_symbol_count": universe[
                "excluded_symbol_count"
            ],
        }

    # Prefer the exact persisted PIT feature snapshot from the candidate
    # builder. This avoids feature-definition drift between Colab and Streamlit.
    now_ist = (
        pd.Timestamp.now(
            tz="Asia/Kolkata"
        )
    )

    if decision_timestamp is not None:
        try:
            ts0 = pd.Timestamp(
                decision_timestamp
            )
            if ts0.tzinfo is None:
                ts0 = ts0.tz_localize(
                    "Asia/Kolkata"
                )
            now_ist = ts0.tz_convert(
                "Asia/Kolkata"
            )
        except Exception:
            pass

    pit_row, pit_date = _pit_row_for_symbol(
        root,
        now_ist.date(),
    )

    clf, reg, manifest = _load_models()
    expected_features = list(
        manifest["features"]
    )

    if not pit_row.empty:

        # Do not synthesize missing schema columns here. The snapshot builder
        # owns the 59-column contract; a missing column indicates a broken
        # artifact/schema and must fail visibly.
        feature_frame = build_feature_matrix(
            pit_row.iloc[[0]],
            expected_features,
        )

        if list(feature_frame.columns) != expected_features:
            raise RuntimeError(
                "Persisted PIT feature order does not match the "
                "locked 59-feature model contract."
            )

        p_up_raw = float(
            np.clip(
                clf.predict_proba(
                    feature_frame
                )[0, 1],
                0.0,
                1.0,
            )
        )
        cal_spec = (
            manifest.get("probability_calibration")
            or (_signal_policy().get("probability_calibration") if isinstance(_signal_policy(), dict) else None)
        )
        if cal_spec:
            from probability_calibration import apply_probability_calibration
            p_up = float(np.clip(apply_probability_calibration([p_up_raw], cal_spec)[0], 0.0, 1.0))
        else:
            p_up = p_up_raw

        expected_return = float(
            reg.predict(
                feature_frame
            )[0]
        )

        # Numeric price outputs are derived directly from the locked model's
        # predicted next-session return and the causal PIT reference close.
        # The production model itself remains unchanged.
        reference_close = _safe_float(
            pit_row.iloc[0].get("close", np.nan)
        )
        reference_open = _safe_float(
            pit_row.iloc[0].get("open", np.nan)
        )
        reference_high = _safe_float(
            pit_row.iloc[0].get("high", np.nan)
        )
        reference_low = _safe_float(
            pit_row.iloc[0].get("low", np.nan)
        )
        predicted_price_next_session = (
            reference_close * (1.0 + expected_return)
            if np.isfinite(reference_close)
            and np.isfinite(expected_return)
            else np.nan
        )
        predicted_price_change_next_session = (
            predicted_price_next_session - reference_close
            if np.isfinite(predicted_price_next_session)
            and np.isfinite(reference_close)
            else np.nan
        )

        policy = _signal_policy()
        buy_p = float(policy["buy_probability_threshold"])
        sell_p = float(policy["sell_probability_threshold"])
        min_expected_return = float(policy["min_expected_return"])

        if p_up >= buy_p and expected_return > min_expected_return:
            signal = "BUY"
        elif p_up <= sell_p and expected_return < -min_expected_return:
            signal = "SELL"
        else:
            signal = "HOLD"

        raw_gate = pit_row.iloc[0].get("production_data_quality_gate", np.nan)
        data_gate = bool(raw_gate) if pd.notna(raw_gate) else False

        # Explain a blocked signal instead of exposing only a generic BLOCKED
        # label. Optional source flags use 0 to mean a known no-data/not-
        # applicable state; only NaN means that the source state itself is unknown.
        gate_reasons = []
        market_price_ready = pit_row.iloc[0].get("ready_market_price", np.nan)
        market_context_ready = pit_row.iloc[0].get("ready_market_context", np.nan)
        if pd.isna(market_price_ready) or not bool(pd.to_numeric(market_price_ready, errors="coerce") == 1):
            gate_reasons.append("MARKET_PRICE_NOT_READY")
        if pd.isna(market_context_ready) or not bool(pd.to_numeric(market_context_ready, errors="coerce") == 1):
            gate_reasons.append("MARKET_CONTEXT_NOT_READY")
        for label, flag in (
            ("NEWS_STATE_UNKNOWN", "ready_news"),
            ("EVENT_STATE_UNKNOWN", "ready_events"),
            ("FNO_STATE_UNKNOWN", "ready_fno"),
            ("FUNDAMENTALS_STATE_UNKNOWN", "ready_fundamentals"),
        ):
            value = pit_row.iloc[0].get(flag, np.nan)
            if pd.isna(value):
                gate_reasons.append(label)

        data_gate_reason = "PASS" if data_gate else (
            "BLOCKED: " + ", ".join(gate_reasons)
            if gate_reasons else "BLOCKED: production_data_quality_gate=false"
        )

        if not data_gate and signal in {"BUY", "SELL"}:
            signal = "HOLD"

        non_missing = int(
            feature_frame.notna()
            .sum(axis=1)
            .iloc[0]
        )

        # The locked ALL-NSE model is the production prediction path.
        # Auxiliary legacy-model ensemble scoring is intentionally excluded from
        # the live path so unrelated joblib artifacts and additional sklearn
        # pipelines are not loaded during production prediction.
        # This does not alter the 59-feature production classifier/regressor,
        # signal policy, data-quality gate, or prediction itself.
        auxiliary_models = {
            "status": "NOT_RUN",
            "reason": "production_path_primary_model_only",
        }
        auxiliary_horizons = {
            "status": "NOT_RUN",
            "reason": "production_path_primary_model_only",
        }
        return {
            "symbol": root,
            "prediction_status": "PASS",
            "mode": "Delivery",
            "prediction_horizon": "next_session",
            "model_version": manifest.get("engine_version"),
            "model_family": manifest.get(
                "model_family",
                "logistic_regression + hgb_return_regressor",
            ),
            "engine_version": manifest.get(
                "engine_version"
            ),
            "decision_timestamp": (
                f"{pit_date}T15:30:00+05:30"
                if pit_date
                else now_ist.isoformat()
            ),
            "reference_session": pit_date,
            "probability_up_next_session": p_up,
            "probability_down_next_session": 1.0 - p_up,
            "predicted_return_next_session": expected_return,
            "reference_open": reference_open,
            "reference_high": reference_high,
            "reference_low": reference_low,
            "reference_close": reference_close,
            "predicted_price_next_session": predicted_price_next_session,
            "predicted_price_change_next_session": predicted_price_change_next_session,
            "signal": signal,
            "cash_delivery_action": ("EXIT_OR_AVOID" if signal == "SELL" else signal),
            "probability_up_raw": p_up_raw,
            "probability_calibrated": bool(cal_spec),
            "is_circuit_locked": bool(
                np.isfinite(reference_open)
                and np.isfinite(reference_high)
                and np.isfinite(reference_low)
                and np.isfinite(reference_close)
                and (
                    reference_high <= reference_low
                    or (reference_open == reference_high == reference_low == reference_close)
                )
            ),
            "confidence": (
                "HIGH"
                if abs(p_up - 0.5) >= 0.25
                else "MEDIUM"
                if abs(p_up - 0.5) >= 0.12
                else "LOW"
            ),
            "feature_count": len(expected_features),
            "non_missing_feature_count": non_missing,
            "feature_non_missing_fraction": (
                non_missing / float(len(expected_features))
            ),
            "data_readiness_score": (
                non_missing / float(len(expected_features))
            ),
            "feature_source": "PERSISTED_PIT_SNAPSHOT",
            "pit_snapshot_date": pit_date,
            "optional_information_status": {
                "news": "KNOWN" if pd.notna(feature_frame.iloc[0].get("news_available")) else "UNKNOWN",
                "fno": "KNOWN" if pd.notna(feature_frame.iloc[0].get("fno_available")) else "UNKNOWN",
                "fundamentals": "KNOWN" if pd.notna(feature_frame.iloc[0].get("fundamental_age_days")) else "UNKNOWN",
            },
            "production_data_quality_gate": data_gate,
            "data_gate_reason": data_gate_reason,
            "production_data_quality_score": _safe_float(pit_row.iloc[0].get("production_data_quality_score", np.nan)),
            "signal_policy": policy,
            "auxiliary_model_ensemble": auxiliary_models,
            "auxiliary_multi_horizon_evidence": auxiliary_horizons,
            "auxiliary_model_consensus_p_up": (
                auxiliary_models.get("consensus_p_up")
                if isinstance(auxiliary_models, dict)
                else None
            ),
            "auxiliary_model_consensus_direction": (
                auxiliary_models.get("consensus_direction", "UNKNOWN")
                if isinstance(auxiliary_models, dict)
                else "UNKNOWN"
            ),
            "universe_symbol_count": int(
                manifest.get("universe_symbol_count", 2593)
            ),
            "trainable_symbol_count": int(
                manifest.get("trainable_symbol_count", 2372)
            ),
            "excluded_symbol_count": int(
                manifest.get("excluded_symbol_count", 221)
            ),
            "minimum_history_sessions": int(
                manifest.get("minimum_history_sessions", 60)
            ),
            "swing_v3_1": _safe_swing_v3_symbol(root),
        }

    # Fallback: build the current feature row from official NSE history when
    # no persisted PIT snapshot is available.
    # Use the latest completed official NSE session available.
    now_ist = (
        pd.Timestamp.now(
            tz="Asia/Kolkata"
        )
    )

    if decision_timestamp is not None:
        try:
            ts = pd.Timestamp(
                decision_timestamp
            )
            if ts.tzinfo is None:
                ts = ts.tz_localize(
                    "Asia/Kolkata"
                )
            now_ist = ts.tz_convert(
                "Asia/Kolkata"
            )
        except Exception:
            pass

    request_end = now_ist.date()

    history = _official_history(
        root,
        str(request_end),
    )

    history["date"] = pd.to_datetime(
        history["date"],
        errors="coerce",
    ).dt.normalize()

    history = (
        history[
            history["date"]
            <= pd.Timestamp(request_end)
        ]
        .sort_values("date")
        .drop_duplicates(
            "date",
            keep="last",
        )
        .reset_index(drop=True)
    )

    if history.empty:
        raise RuntimeError(
            f"No completed official NSE EOD history available for {root}."
        )

    latest_date = pd.Timestamp(
        history["date"].iloc[-1]
    ).normalize()

    benchmark = benchmark_for_symbol(
        root
    )

    if (
        market_override is not None
        and not market_override.empty
    ):
        market = market_override.copy()
        market_source = "INJECTED_REPLAY_BENCHMARK"
    else:
        market = _official_market_history(
            benchmark,
            str(latest_date.date()),
        )
        market_source = "OFFICIAL_NSE"

    feature_frame = _build_latest_features(
        history,
        market,
    )

    # This legacy fallback intentionally calculates only price/volume and
    # market-context features. Until it is enriched with the same persisted
    # PIT layers as the production snapshot, it cannot honestly represent a
    # complete 59-factor input. Never emit a model probability from this partial
    # fallback; direct the caller to rebuild/serve the authoritative PIT row.
    missing_optional_states = [
        column for column in ("news_available", "event_available", "fno_available")
        if column not in feature_frame.columns or pd.isna(feature_frame.iloc[0].get(column))
    ]
    fundamental_columns = [
        "fundamental_revenue", "fundamental_pat", "fundamental_eps",
        "fundamental_ebitda", "fundamental_finance_cost", "fundamental_total_equity",
        "fundamental_total_debt", "fundamental_cash", "fund_revenue_growth",
        "fund_pat_growth", "fund_eps_growth", "fund_ebitda_growth",
        "fund_pat_margin", "fund_debt_to_equity", "fund_cash_to_debt",
    ]
    if not any(
        column in feature_frame.columns and pd.notna(feature_frame.iloc[0].get(column))
        for column in fundamental_columns
    ):
        missing_optional_states.append("fundamentals")
    if missing_optional_states:
        missing_features = [
            column for column in feature_frame.columns
            if pd.isna(pd.to_numeric(feature_frame.iloc[0].get(column), errors="coerce"))
        ]
        non_missing = int(feature_frame.notna().sum(axis=1).iloc[0])
        return {
            "symbol": root,
            "prediction_status": "BLOCKED",
            "reason": "PERSISTED_59_FEATURE_PIT_ROW_REQUIRED",
            "signal": "HOLD",
            "model_version": EXPECTED_ENGINE_VERSION,
            "reference_session": str(pd.Timestamp(latest_date).date()),
            "feature_source": "LIVE_CORE_FALLBACK_INCOMPLETE",
            "feature_count": len(feature_frame.columns),
            "non_missing_feature_count": non_missing,
            "feature_non_missing_fraction": non_missing / float(max(1, len(feature_frame.columns))),
            "missing_feature_names": missing_features,
            "unknown_optional_sources": sorted(set(missing_optional_states)),
            "production_data_quality_gate": False,
            "probability_up_next_session": None,
            "probability_down_next_session": None,
            "predicted_return_next_session": None,
        }

    clf, reg, manifest = _load_models()

    expected_features = list(
        manifest["features"]
    )

    if list(feature_frame.columns) != expected_features:
        raise RuntimeError(
            "Live ALL-NSE Delivery feature order/contract "
            "does not exactly match the locked 59-feature model."
        )

    p_up = float(
        np.clip(
            clf.predict_proba(
                feature_frame
            )[0, 1],
            0.0,
            1.0,
        )
    )

    expected_return = float(
        reg.predict(
            feature_frame
        )[0]
    )

    policy = _signal_policy()
    buy_p = float(policy["buy_probability_threshold"])
    sell_p = float(policy["sell_probability_threshold"])
    min_expected_return = float(policy["min_expected_return"])

    if p_up >= buy_p and expected_return > min_expected_return:
        signal = "BUY"
    elif p_up <= sell_p and expected_return < -min_expected_return:
        signal = "SELL"
    else:
        signal = "HOLD"

    # Direct live fallback does not contain the persisted production readiness
    # state for news, events, F&O, and fundamentals; fail closed to HOLD.
    signal = "HOLD"

    non_missing = int(
        feature_frame.notna()
        .sum(axis=1)
        .iloc[0]
    )

    try:
        from directional_ensemble import (
            model_ensemble_direction,
            multi_horizon_model_evidence,
        )

        auxiliary_models = model_ensemble_direction(
            root,
            feature_frame,
            horizon="next_session",
            fno_available=False,
        )

        auxiliary_horizons = multi_horizon_model_evidence(
            root,
            feature_frame,
            fno_available=False,
        )

    except Exception as exc:
        auxiliary_models = {
            "status": "ERROR",
            "error": f"{type(exc).__name__}: {exc}",
        }
        auxiliary_horizons = {
            "status": "ERROR",
            "error": f"{type(exc).__name__}: {exc}",
        }

    feature_count = int(
        len(expected_features)
    )

    # Core readiness is intentionally based on the price/technical,
    # NSE-delivery and market-context features actually available to this
    # candidate; optional news/F&O/fundamentals remain explicitly absent.
    core_features = [
        "ret_1",
        "ret_3",
        "ret_6",
        "ret_12",
        "ret_24",
        "ret_48",
        "rsi14",
        "atr14",
        "ma20_ratio",
        "ma50_ratio",
        "volume_ratio",
        "volume_z20",
        "delivery_pct",
        "delivery_pct_change_1",
        "delivery_pct_ratio20",
        "delivery_pct_z20",
        "delivery_qty_ratio20",
        "delivery_qty_z20",
        "range_pct",
        "body_pct",
        "up_bar",
        "market_ret_1",
        "market_ret_3",
        "market_ret_6",
        "market_ret_12",
        "market_rsi14",
        "relative_ret_1",
        "relative_ret_6",
        "relative_ret_12",
        "market_mood_proxy",
        "market_stress_proxy",
    ]

    core_available = int(
        feature_frame[
            core_features
        ]
        .notna()
        .sum(axis=1)
        .iloc[0]
    )

    core_readiness = (
        core_available
        / float(len(core_features))
    )

    decision_ts = pd.Timestamp(
        latest_date.date()
    ).tz_localize(
        "Asia/Kolkata"
    ) + pd.Timedelta(
        hours=15,
        minutes=30,
    )

    return {
        "symbol": root,
        "prediction_status": "PASS",
        "mode": "Delivery",
        "prediction_horizon": "next_session",
        "model_version": EXPECTED_ENGINE_VERSION,
        "model_family": manifest.get(
            "model_family",
            "logistic_regression + hgb_return_regressor",
        ),
        "engine_version": manifest.get(
            "engine_version"
        ),
        "decision_timestamp": decision_ts.isoformat(),
        "reference_session": str(
            latest_date.date()
        ),
        "market_context_source": market_source,
        "probability_up_next_session": p_up,
        "probability_down_next_session": 1.0 - p_up,
        "predicted_return_next_session": expected_return,
        "signal": signal,
        "confidence": (
            "HIGH"
            if abs(p_up - 0.5) >= 0.25
            else "MEDIUM"
            if abs(p_up - 0.5) >= 0.12
            else "LOW"
        ),
        "feature_count": feature_count,
        "non_missing_feature_count": non_missing,
        "feature_non_missing_fraction": (
            non_missing / float(feature_count)
        ),
        "data_readiness_score": float(
            core_readiness
        ),
        "auxiliary_model_ensemble": auxiliary_models,
        "auxiliary_multi_horizon_evidence": auxiliary_horizons,
        "auxiliary_model_consensus_p_up": (
            auxiliary_models.get("consensus_p_up")
            if isinstance(auxiliary_models, dict)
            else None
        ),
        "auxiliary_model_consensus_direction": (
            auxiliary_models.get("consensus_direction", "UNKNOWN")
            if isinstance(auxiliary_models, dict)
            else "UNKNOWN"
        ),
        "optional_information_status": {
            "news": "UNKNOWN_IN_FALLBACK",
            "fno": "UNKNOWN_IN_FALLBACK",
            "fundamentals": "UNKNOWN_IN_FALLBACK",
        },
        "production_data_quality_gate": False,
        "production_data_quality_score": float(core_readiness),
        "signal_policy": policy,
        "universe_symbol_count": int(
            manifest.get(
                "universe_symbol_count",
                2593,
            )
        ),
        "trainable_symbol_count": int(
            manifest.get(
                "trainable_symbol_count",
                2372,
            )
        ),
        "excluded_symbol_count": int(
            manifest.get(
                "excluded_symbol_count",
                221,
            )
        ),
        "minimum_history_sessions": int(
            manifest.get(
                "minimum_history_sessions",
                60,
            )
        ),
    }
# ---------------------------------------------------------------------------
# v3.1 Swing Ensemble (5D & 10D Dual-Head XGBoost) Live Serving Layer
# ---------------------------------------------------------------------------
SWING_V3_1_DRIVE_DIR = f"{DRIVE_MODEL_ROOT}/swing_v3_1_gpu"
SWING_V3_1_5D_REMOTE = f"{SWING_V3_1_DRIVE_DIR}/swing_5d_v3_1_xgb_gpu.joblib"
SWING_V3_1_10D_REMOTE = f"{SWING_V3_1_DRIVE_DIR}/swing_10d_v3_1_xgb_gpu.joblib"
SWING_V3_1_MANIFEST_REMOTE = f"{SWING_V3_1_DRIVE_DIR}/SWING_V3_1_MANIFEST.json"
SWING_V3_1_PRECOMPUTED_UNIVERSE_REMOTE = f"{SWING_V3_1_DRIVE_DIR}/LIVE_SWING_V3_1_UNIVERSE_LATEST.parquet"
SWING_V3_1_PRECOMPUTED_STATUS_REMOTE = f"{SWING_V3_1_DRIVE_DIR}/LIVE_SWING_V3_1_STATUS.json"
SWING_DEFAULT_MODEL_VERSION = "v3.1_xgb_gpu"
SWING_SELECTION_VERSION = "v4-predictions-1"

_SWING_V3_MODEL_CACHE: dict[str, Any] = {}
_SWING_V3_UNIVERSE_CACHE: dict[str, Any] = {}


def _patch_xgb_cpu_inference(obj: Any) -> Any:
    """Force CPU inference on GPU-trained XGBoost estimators so Streamlit Cloud CPU serves cleanly."""
    if obj is None:
        return obj
    cls_name = type(obj).__name__
    if cls_name.startswith("XGB") and hasattr(obj, "set_params"):
        try:
            obj.set_params(device="cpu")
        except Exception:
            pass
    for attr in ("classifier_", "regressor_", "hgb_", "linear_"):
        sub = getattr(obj, attr, None)
        if sub is not None and sub is not obj:
            _patch_xgb_cpu_inference(sub)
            try:
                _patch_sklearn_compat(sub)
            except Exception:
                pass
    return obj


def _load_swing_v3_models() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Load only the production v3.1 model pair; v5 remains research-only."""
    if (_SWING_V3_MODEL_CACHE.get("ready")
            and _SWING_V3_MODEL_CACHE.get("manifest", {}).get("version") == SWING_DEFAULT_MODEL_VERSION):
        return (
            _SWING_V3_MODEL_CACHE["b5"],
            _SWING_V3_MODEL_CACHE["b10"],
            _SWING_V3_MODEL_CACHE["manifest"],
        )

    local_dir = CACHE_ROOT / "swing_v3_1_gpu"
    local_dir.mkdir(parents=True, exist_ok=True)
    p5 = local_dir / "swing_5d_v3_1_xgb_gpu.joblib"
    p10 = local_dir / "swing_10d_v3_1_xgb_gpu.joblib"
    p_man = local_dir / "SWING_V3_1_MANIFEST.json"
    for remote, path in ((SWING_V3_1_MANIFEST_REMOTE, p_man),
                         (SWING_V3_1_5D_REMOTE, p5),
                         (SWING_V3_1_10D_REMOTE, p10)):
        if not path.exists() or path.stat().st_size == 0:
            _drive_download(remote, path)
    manifest = json.loads(p_man.read_text(encoding="utf-8"))
    if manifest.get("version") != SWING_DEFAULT_MODEL_VERSION:
        raise ValueError("Production swing manifest is not v3.1")

    b5 = joblib.load(p5)
    b10 = joblib.load(p10)
    for bundle, horizon in ((b5, 5), (b10, 10)):
        if (not isinstance(bundle, dict) or "model" not in bundle
                or len(bundle.get("features", [])) != 64
                or getattr(bundle["model"], "horizon", None) != horizon
                or getattr(bundle["model"], "ranker_", None) is not None):
            raise ValueError(f"Invalid v3.1 production bundle for {horizon}D")
        _patch_xgb_cpu_inference(bundle["model"])

    _SWING_V3_MODEL_CACHE.update({"ready": True, "b5": b5, "b10": b10, "manifest": manifest})
    return b5, b10, manifest


def _recent_drive_pit_snapshots(as_of_date: date, n_days: int = 30) -> tuple[pd.DataFrame, str | None]:
    """Load the newest Drive revision for each of the last n_days distinct PIT sessions."""
    cache_dir = CACHE_ROOT / "pit"
    cache_dir.mkdir(parents=True, exist_ok=True)
    try:
        from persistent_store import GoogleDriveStore
        from googleapiclient.http import MediaIoBaseDownload

        store = GoogleDriveStore()
        features_folder = store._find_child(store.root_id, "features", "application/vnd.google-apps.folder")
        if not features_folder:
            return pd.DataFrame(), None
        daily_folder = store._find_child(features_folder["id"], "daily", "application/vnd.google-apps.folder")
        if not daily_folder:
            return pd.DataFrame(), None

        # Drive permits multiple files with the same name. Resolve revisions
        # before slicing so repeats cannot displace a session from the window.
        candidates: dict[date, tuple[str, str]] = {}
        for item in store.list_folder(daily_folder["id"]):
            name = str(item.get("name", ""))
            m = re.fullmatch(r"DELIVERY_PIT_FEATURES_(20\d{2}-\d{2}-\d{2})\.parquet", name)
            if not m or item.get("size") in (0, "0"):
                continue
            try:
                d = date.fromisoformat(m.group(1))
            except ValueError:
                continue
            revision = (item.get("modifiedTime") or "", item["id"])
            if d <= as_of_date and (d not in candidates or revision > candidates[d]):
                candidates[d] = revision

        if not candidates:
            return pd.DataFrame(), None

        selected = sorted(candidates)[-max(1, int(n_days)):]
        frames = []
        for d in selected:
            modified, file_id = candidates[d]
            version = hashlib.sha256(f"{file_id}:{modified}".encode()).hexdigest()[:16]
            local = cache_dir / f"DELIVERY_PIT_FEATURES_{d}_{version}.parquet"
            if not local.exists() or local.stat().st_size == 0:
                request = store.service.files().get_media(fileId=file_id)
                temp = local.with_suffix(".tmp")
                with open(temp, "wb") as fh:
                    downloader = MediaIoBaseDownload(fh, request)
                    done = False
                    while not done:
                        _, done = downloader.next_chunk()
                temp.replace(local)
            frames.append(pd.read_parquet(local))
        return pd.concat(frames, ignore_index=True), selected[-1].isoformat()
    except Exception:
        return pd.DataFrame(), None


def _score_swing_v3_frame(
    recent_pit: pd.DataFrame,
    b5: dict[str, Any],
    b10: dict[str, Any],
    *,
    corporate_actions: pd.DataFrame | None = None,
    selection: dict | None = None,
) -> tuple[pd.DataFrame, str | None]:
    """Score the latest session in a multi-day PIT frame using v3.1 5D & 10D bundles."""
    from delivery_swing_engine import SIGMA_DAILY_FLOOR, augment_swing_features
    from probability_calibration import logit

    if recent_pit.empty:
        return pd.DataFrame(), None

    if corporate_actions is not None:
        from nse_corporate_actions_layer import adjust_swing_history
        recent_pit = adjust_swing_history(recent_pit, corporate_actions)
        if selection is not None:
            selection["panel"] = recent_pit
        # Warm up the 48-day return and 50-day moving average before
        # retaining the deployed model's 30-session EMA window.
        recent_dates = pd.to_datetime(recent_pit["date"]).dt.normalize()
        recent_pit = recent_pit[recent_dates.isin(sorted(recent_dates.unique())[-30:])]
    aug = augment_swing_features(recent_pit)
    dcol = "date" if "date" in aug.columns else "decision_timestamp"
    aug["_dt"] = pd.to_datetime(aug[dcol], errors="coerce").dt.normalize()
    latest_dt = aug["_dt"].max()
    if pd.isna(latest_dt):
        return pd.DataFrame(), None

    # Compute 20-session rolling low support on corporate-action-adjusted lows
    # when available, keeping the locked 64-feature model inputs unchanged.
    low_src = pd.to_numeric(aug["low"], errors="coerce") if "low" in aug.columns else pd.Series(np.nan, index=aug.index, dtype=float)
    if "adj_low" in aug.columns:
        low_src = pd.to_numeric(aug["adj_low"], errors="coerce").combine_first(low_src)
    aug["_support_low_src"] = low_src.where(np.isfinite(low_src) & low_src.gt(0))
    if "symbol" in aug.columns:
        aug = aug.sort_values(["symbol", "_dt"], kind="stable")
        support_20d = aug.groupby(aug["symbol"].astype(str).str.strip().str.upper(), sort=False)["_support_low_src"].transform(
            lambda s: s.rolling(20, min_periods=20).min()
        )
    else:
        aug = aug.sort_values("_dt", kind="stable")
        support_20d = aug["_support_low_src"].rolling(20, min_periods=20).min()
    aug["support_price_20d"] = np.round(support_20d, 2)
    aug = aug.drop(columns=["_support_low_src"])

    today = aug[aug["_dt"] == latest_dt].copy().reset_index(drop=True)
    if today.empty:
        return pd.DataFrame(), str(latest_dt.date())

    sig = (
        pd.to_numeric(today["sigma_daily"], errors="coerce")
        .clip(lower=SIGMA_DAILY_FLOOR, upper=0.15)
        .fillna(0.02)
        .to_numpy(dtype=float)
    )
    X5 = today.reindex(columns=b5["features"])
    X10 = today.reindex(columns=b10["features"])

    p5 = b5["model"].predict_proba(X5)[:, 1]
    z5 = b5["model"].predict_z(X5)
    r5 = b5["model"].predict_return(X5, sigma_daily=sig)

    p10 = b10["model"].predict_proba(X10)[:, 1]
    z10 = b10["model"].predict_z(X10)
    r10 = b10["model"].predict_return(X10, sigma_daily=sig)

    today["symbol"] = today["symbol"].astype(str).str.strip().str.upper()
    if corporate_actions is not None and "ca_review" not in today:
        # A successful feed with no matching events leaves the input unchanged.
        today["ca_review"] = False
    if "ca_review" in today:
        today.loc[today["ca_review"].fillna(False).astype(bool), "support_price_20d"] = np.nan
    for col in ("open", "low", "close", "volume"):
        if col in today.columns:
            vals = pd.to_numeric(today[col], errors="coerce")
            valid = np.isfinite(vals) & (vals.ge(0) if col == "volume" else vals.gt(0))
            today[col] = vals.where(valid)
    today["prob_up_5d"] = np.round(p5, 4)
    today["pred_ret_5d_pct"] = np.round(r5 * 100.0, 2)
    today["score_5d"] = 0.5 * logit(p5) + 0.5 * np.clip(z5, -4.0, 4.0)
    today["prob_up_10d"] = np.round(p10, 4)
    today["pred_ret_10d_pct"] = np.round(r10 * 100.0, 2)
    today["score_10d"] = 0.5 * logit(p10) + 0.5 * np.clip(z10, -4.0, 4.0)
    today["blend_score"] = np.round(0.60 * today["score_5d"] + 0.40 * today["score_10d"], 4)
    today["sigma_daily_pct"] = np.round(sig * 100.0, 2)
    return today, str(latest_dt.date())


def score_swing_v3_snapshot(
    expected: date, *, selection: dict | None = None,
) -> tuple[pd.DataFrame, str, dict[str, Any], dict[int, list[str]]]:
    """Rebuild and score the exact EOD session using the locked production pair.

    News and opening-price guards are intentionally applied by the separate
    morning publisher, never by this shared EOD scoring stage.
    """
    from nse_corporate_actions_layer import fetch_all_nse_corporate_actions

    b5, b10, manifest = _load_swing_v3_models()
    recent_pit, latest_iso = _recent_drive_pit_snapshots(expected, n_days=60)
    if recent_pit.empty or latest_iso != expected.isoformat():
        raise RuntimeError(f"Missing swing snapshot for {expected}")
    dates = pd.to_datetime(recent_pit["date"]).dt.normalize()
    if dates.max().date() != expected or dates.nunique() < 50:
        raise RuntimeError("Incomplete swing history")
    actions = fetch_all_nse_corporate_actions(start=dates.min().date(), end=expected)
    if actions.empty:
        raise RuntimeError("Empty NSE corporate actions response")
    options = {"selection": selection} if selection is not None else {}
    scored, scored_date = _score_swing_v3_frame(recent_pit, b5, b10, corporate_actions=actions, **options)
    if scored.empty or scored_date != expected.isoformat():
        raise RuntimeError(f"No scored swing rows for target session {expected}")
    return scored, scored_date, manifest, {5: list(b5["features"]), 10: list(b10["features"])}


# Research may exercise the candidate independently. Production requires reviewed
# 150-session PIT evidence for both return and IC before this gate can be opened.
GIANT_HOUSE_BOOST_VALIDATED = False
VETO = "VETO_GIANT_HOUSE_NEG"


def apply_morning_gap_guard(scored: pd.DataFrame, live_quotes: dict | None = None, *,
                            max_gap_down_pct: float = -4., max_gap_up_pct: float = 6.,
                            require_actual_open: bool = False) -> pd.DataFrame:
    """Use only supplied session quotes. The EOD bar's open/ltp is never a live price."""
    if not (np.isfinite([max_gap_down_pct, max_gap_up_pct]).all() and max_gap_down_pct < 0 < max_gap_up_pct):
        raise ValueError("Gap limits must be finite and straddle zero")
    out = scored.copy()
    if out.empty:
        return out.assign(live_open_price=np.nan, live_price_source="", live_open_provider="", live_gap_pct=np.nan,
                          gap_guard_status="NO_LIVE_QUOTE", price_band_status="UNVERIFIED")
    prices, sources, providers = {}, {}, {}
    for symbol, raw in (live_quotes or {}).items():
        quote = raw if isinstance(raw, dict) else {"open": raw}
        for field in (("open",) if require_actual_open else ("open", "pre_open", "ltp")):
            price = _safe_float(quote.get(field))
            if price > 0:
                prices[_normalize_symbol(symbol)], sources[_normalize_symbol(symbol)] = price, field.upper()
                providers[_normalize_symbol(symbol)] = quote.get("provider", "")
                break
    close = pd.to_numeric(out["close"], errors="coerce").astype(float)
    out["live_open_price"] = out.symbol.map(prices).astype(float)
    out["live_price_source"] = out.symbol.map(sources).fillna("")
    out["live_open_provider"] = out.symbol.map(providers).fillna("")
    gap = ((out.live_open_price / close.where(close.gt(0) & np.isfinite(close)) - 1) * 100).round(8)
    out["live_gap_pct"] = gap
    out["gap_guard_status"] = np.select(
        [gap.isna(), gap.le(max_gap_down_pct), gap.ge(max_gap_up_pct)],
        ["NO_LIVE_QUOTE", "BLOCKED_GAP_DOWN", "BLOCKED_GAP_UP"], default="PASS")
    out["price_band_status"] = np.select([gap.isna(), gap.abs().ge(2)],
                                         ["UNVERIFIED", "STALE_EOD"], default="EOD")
    return out


def _morning_quotes(now: pd.Timestamp) -> dict:
    """Read timestamped NSE bulk quotes, rejecting prior sessions and future ticks."""
    from nse_data_layer import _request
    from requests import RequestException

    quotes = {}
    if now.hour < 9:
        return quotes
    feeds = [("/api/market-data-pre-open", {"key": "ALL"})]
    if now.time() >= time(9, 15):
        feeds.append(("/api/equity-stockIndices", {"index": "NIFTY TOTAL MARKET"}))
    for path, params in feeds:
        try:
            payload = _request(path, params=params, retries=1).json()
            for row in payload.get("data", []):
                meta = row.get("metadata", row)
                book = row.get("detail", {}).get("preOpenMarket", {})
                stamp = (book.get("lastUpdateTime") or meta.get("lastUpdateTime")
                         or payload.get("timestamp") or payload.get("lastUpdateTime"))
                ts = pd.to_datetime(stamp, errors="coerce", dayfirst=True)
                if pd.isna(ts):
                    continue
                ts = ts.tz_localize("Asia/Kolkata") if ts.tz is None else ts.tz_convert("Asia/Kolkata")
                if ts.date() != now.date() or ts > now or ts.hour < 9:
                    continue
                symbol = _normalize_symbol(meta.get("symbol"))
                quote = quotes.setdefault(symbol, {})
                if "metadata" in row:
                    quote["pre_open"] = meta.get("iep") or book.get("IEP") or meta.get("finalPrice")
                elif ts.time() >= time(9, 15):
                    quote.update(open=meta.get("open"), ltp=meta.get("lastPrice"), provider="NSE")
        except (ValueError, RuntimeError, KeyError, TypeError, AttributeError, RequestException):
            continue
    return quotes



def _yahoo_session_opens(symbols: list[str], now: pd.Timestamp) -> dict:
    """Unadjusted current-session daily Open; never substitute a prior bar or LTP."""
    if not symbols or now.time() < time(9, 15):
        return {}
    import yfinance as yf

    tickers = [f"{s}.NS" for s in symbols]
    try:
        bars = yf.download(tickers, start=now.date().isoformat(),
                           end=(now.date() + timedelta(days=1)).isoformat(),
                           interval="1d", auto_adjust=False, group_by="ticker",
                           progress=False, threads=True, timeout=10)
    except Exception:
        return {}
    result = {}
    for symbol, ticker in zip(symbols, tickers):
        try:
            frame = bars[ticker] if isinstance(bars.columns, pd.MultiIndex) else bars
            if not isinstance(bars.columns, pd.MultiIndex) and len(tickers) != 1:
                continue
            for stamp, row in frame.iterrows():
                ts = pd.Timestamp(stamp)
                if ts.tz is not None:
                    ts = ts.tz_convert("Asia/Kolkata")
                price = _safe_float(row.get("Open"))
                if ts.date() == now.date() and price > 0 and _safe_float(row.get("Volume")) > 0:
                    result[symbol] = {"open": price, "provider": "YAHOO_FINANCE"}
        except (KeyError, ValueError, TypeError):
            continue
    return result


def _swing_news() -> pd.DataFrame | None:
    from market_news_pit_collector import PIT_REMOTE, _download_remote, _drive
    from tempfile import TemporaryDirectory

    try:
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "news.parquet"
            if not _download_remote(_drive(), PIT_REMOTE, path):
                return None
            return pd.read_parquet(path)
    except Exception:
        return None


def apply_giant_house_guard(scored: pd.DataFrame, news: pd.DataFrame | None, decision_timestamp,
                            *, enable_giant_house_boost: bool = False) -> pd.DataFrame:
    """Resolve all calls as of one decision. Negative calls outrank later positive ones."""
    from market_news_pit_collector import BROKERAGE_COLUMNS, TIER1_BROKERAGE_HOUSES, classify_financial_news
    from nse_trading_calendar import previous_trading_day

    cutoff = pd.Timestamp(decision_timestamp)
    if cutoff.tz is None:
        raise ValueError("A timezone-aware decision timestamp is required")
    local = cutoff.tz_convert("Asia/Kolkata")
    first = local.date()
    for _ in range(5):
        first = previous_trading_day(first)
    start = local - pd.Timedelta(days=(local.date() - first).days)
    out = scored.copy()
    defaults = {"brokerage_house": "", "brokerage_tier": "NONE", "brokerage_action": "NEUTRAL",
                "brokerage_target_price": np.nan, "brokerage_implied_upside_pct": np.nan,
                "giant_house_signal": 0, "brokerage_headline": "", "brokerage_available_at_utc": ""}
    # A stored call remains subject to the same clock if a refresh fails.
    unavailable = news is None or news.empty
    if unavailable and set(defaults).issubset(out):
        news = out[["symbol", *defaults]].rename(columns={
            "brokerage_available_at_utc": "available_at_utc", "brokerage_headline": "news_title"})
    for key, value in defaults.items():
        out[key] = value
    out["news_guard_status"] = "NO_PIT_NEWS" if unavailable else "PASS"
    out["giant_house_boost"] = 0.
    if news is None or news.empty:
        return out
    news = news.reset_index(drop=True)
    ts = pd.to_datetime(news.get("available_at_utc", news.get("decision_timestamp")),
                        utc=True, errors="coerce", format="mixed")
    if ts is None:
        out["news_guard_status"] = "NO_PIT_NEWS"
        return out
    valid = ts.gt(start) & ts.le(cutoff)
    for key in ("first_seen_at_utc", "published_at_utc", "decision_timestamp"):
        if key in news:
            other = pd.to_datetime(news[key], utc=True, errors="coerce", format="mixed")
            valid &= news[key].isna() | other.le(cutoff)
    events = news.loc[valid & news.symbol.isin(out.symbol)].copy()
    if not valid.any():
        out["news_guard_status"] = "NO_PIT_NEWS"
    if events.empty:
        return out
    events["brokerage_available_at_utc"] = ts.loc[events.index].astype(str)
    events["brokerage_headline"] = events.get("news_title", "")
    if not {"brokerage_house", "brokerage_tier", "brokerage_action"}.issubset(events):
        calls = pd.DataFrame([classify_financial_news(t) for t in events.brokerage_headline], index=events.index)
        events[list(BROKERAGE_COLUMNS)] = calls[list(BROKERAGE_COLUMNS)]
        # Legacy rows may aggregate several stories. Only the matching headline
        # can supply the category and negation evidence for this call.
        events["news_event_category"] = calls.news_event_category
        events["news_signal_reason"] = calls.news_signal_reason
    events = events[events.brokerage_tier.isin(["GIANT_GLOBAL", "GIANT_DOMESTIC"])].copy()
    if events.empty:
        return out
    neg = events.brokerage_action.eq("DOWNGRADE_OR_SELL")
    if "news_event_category" in events:
        neg |= (events.news_event_category.eq("FRAUD_REGULATORY")
                & ~events.get("news_signal_reason", pd.Series("", index=events.index))
                .str.contains("negation_or_exoneration", na=False))
    neg |= events.brokerage_headline.str.contains(
        r"\b(?:profit warning|guidance cut|(?:cuts?|lowers?) (?:\w+ ){0,3}guidance)\b", case=False, na=False)
    events["giant_house_signal"] = np.select([neg, events.brokerage_action.eq("UPGRADE_OR_BUY")],
                                              [-1, 1], default=0)
    events["brokerage_target_price"] = pd.to_numeric(events.get("brokerage_target_price"), errors="coerce")
    close = events.symbol.map(out.set_index("symbol").close)
    events["brokerage_implied_upside_pct"] = ((events.brokerage_target_price / close.where(close.gt(0)) - 1) * 100).round(8)
    qualifies = events.giant_house_signal.eq(1) & events.brokerage_implied_upside_pct.ge(15)
    events["_priority"] = np.select([neg, qualifies, events.giant_house_signal.eq(1)], [3, 2, 1], default=0)
    events["_time"] = ts.loc[events.index]
    chosen = events.sort_values(["_priority", "_time"], kind="stable").drop_duplicates("symbol", keep="last").set_index("symbol")
    for key, default in defaults.items():
        out[key] = out.symbol.map(chosen[key]).fillna(default)
    out.loc[out.giant_house_signal.eq(-1), "news_guard_status"] = VETO
    if enable_giant_house_boost and not unavailable:
        scores = out.blend_score.where(np.isfinite(out.blend_score))
        cap = min(.015, .10 * (scores.max() - scores.min())) if scores.count() else 0.
        boost = out.giant_house_signal.eq(1) & out.brokerage_implied_upside_pct.ge(15)
        weights = {name: weight for name, (_, weight) in TIER1_BROKERAGE_HOUSES.items()}
        out.loc[boost, "giant_house_boost"] = cap * out.loc[boost, "brokerage_house"].map(weights).fillna(0)
        out["blend_score"] += out.giant_house_boost
    return out


def _rank_swing_predictions(scored: pd.DataFrame, *, require_delivery_pct: bool = True,
                            require_actual_open: bool = False) -> pd.DataFrame:
    """Rank eligible forecasts by the 60/40 blend, independent of any portfolio."""
    # Also accept the corporate-action-adjusted universe published before the
    # switch to predictions. Its portfolio columns must never reach live users.
    df = scored.drop(columns=["v4_action", "swing_signal", "inv_vol_weight_pct"], errors="ignore")
    df["symbol"] = df["symbol"].fillna("").astype(str).str.strip().str.upper()
    if df["symbol"].eq("").any() or df["symbol"].duplicated().any():
        raise ValueError("Each swing symbol must be nonempty and unique")
    df = df.sort_values(["blend_score", "symbol"], ascending=[False, True]).reset_index(drop=True)
    df["rank"] = np.arange(1, len(df) + 1)
    df["rank_pct"] = df["rank"] / len(df)

    if "delivery_pct" in df:
        df["has_delivery_pct"] = np.isfinite(pd.to_numeric(df["delivery_pct"], errors="coerce"))
    elif "has_delivery_pct" not in df:
        df["has_delivery_pct"] = False
    prob = pd.to_numeric(df["prob_up_5d"], errors="coerce")
    sigma = pd.to_numeric(df["sigma_daily_pct"], errors="coerce")
    eligible = np.isfinite(df["blend_score"]) & prob.between(0, 1) & np.isfinite(sigma) & sigma.gt(0)
    if "prob_up_10d" in df:
        eligible &= pd.to_numeric(df["prob_up_10d"], errors="coerce").between(0, 1)
    for col in ("pred_ret_5d_pct", "pred_ret_10d_pct"):
        if col in df:
            eligible &= np.isfinite(pd.to_numeric(df[col], errors="coerce"))
    if "is_tradable_swing" in df:
        eligible &= df["is_tradable_swing"].eq(True)
    for flag in ("is_lower_circuit", "is_upper_circuit"):
        if flag in df:
            eligible &= ~df[flag].eq(True)
    if "gap_guard_status" in df:
        eligible &= ~df.gap_guard_status.isin(["BLOCKED_GAP_DOWN", "BLOCKED_GAP_UP"])
    if require_actual_open:
        eligible &= (df.gap_guard_status.eq("PASS") & df.live_price_source.eq("OPEN")
                     & df.news_guard_status.eq("PASS"))
    if "news_guard_status" in df:
        eligible &= df.news_guard_status.ne(VETO)
    if "adv20_inr" in df:
        eligible &= np.isfinite(df["adv20_inr"])
    if "ca_review" in df:
        eligible &= df["ca_review"].eq(False)
    if require_delivery_pct:
        eligible &= df["has_delivery_pct"].eq(True)
    eligible = eligible.fillna(False)
    df["eligible_rank"] = eligible.cumsum().where(eligible).astype("Int64")
    return df


def apply_v4_stateful_hysteresis(
    scored: pd.DataFrame,
    *,
    current_holdings: list[str] | tuple[str, ...] = (),
    top_n: int = 20,
    exit_rank_cap: int = 60,
    require_delivery_pct: bool = True,
) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Simulate a portfolio for research only. Live predictions do not use this policy."""
    from delivery_swing_engine import SIGMA_DAILY_FLOOR

    if top_n < 1:
        raise ValueError("top_n must be positive")
    held = {str(s).strip().upper() for s in current_holdings if str(s).strip()}
    if scored.empty:
        return scored.copy(), [], sorted(held)
    df = _rank_swing_predictions(scored, require_delivery_pct=require_delivery_pct)
    eligible = df["eligible_rank"].notna()
    prob = pd.to_numeric(df["prob_up_5d"], errors="coerce")
    sigma = pd.to_numeric(df["sigma_daily_pct"], errors="coerce")
    within_band = df["eligible_rank"].le(max(top_n, exit_rank_cap)).fillna(False)
    prior = df["symbol"].isin(held)
    kept = df.index[prior & within_band & prob.ge(0.48)][:top_n]
    # A prior holding may be retained or exited, never re-entered on the same decision.
    buys = df.index[~prior & within_band & prob.ge(0.51)][:top_n - len(kept)]
    active = df.index.isin(kept.union(buys))
    exiting = prior & ~active
    exits = df.loc[exiting, "symbol"].tolist() + sorted(held - set(df["symbol"]))
    avoid = df["eligible_rank"].ge(0.75 * eligible.sum()).fillna(False)
    df["v4_action"] = "WATCH"
    df.loc[avoid, "v4_action"] = "AVOID"
    df.loc[~eligible, "v4_action"] = "FILTERED"
    df.loc[kept, "v4_action"] = "HOLD (KEEP)"
    df.loc[exiting, "v4_action"] = "EXIT"
    df.loc[buys, "v4_action"] = "NEW BUY"
    df["swing_signal"] = df["v4_action"].map({
        "WATCH": "HOLD", "AVOID": "EXIT_OR_AVOID", "FILTERED": "DATA_INSUFFICIENT",
        "HOLD (KEEP)": "HOLD", "EXIT": "EXIT_OR_AVOID", "NEW BUY": "BUY",
    })
    df["inv_vol_weight_pct"] = np.nan
    if active.any():
        inv = 1.0 / (sigma[active] / 100).clip(SIGMA_DAILY_FLOOR, 0.15)
        weights = (100 * inv / inv.sum()).round(2)
        weights.loc[weights.idxmax()] += round(100.0 - weights.sum(), 2)
        df.loc[active, "inv_vol_weight_pct"] = weights.round(2)
    return df, df.loc[active, "symbol"].tolist(), exits


def _load_precomputed_swing_v3_universe() -> tuple[pd.DataFrame, dict[str, Any]]:
    """Fast path: download pre-computed daily universe parquet published by the pre-open workflow."""
    local_dir = CACHE_ROOT / "swing_v3_1_gpu"
    local_dir.mkdir(parents=True, exist_ok=True)
    univ_local = local_dir / "LIVE_SWING_V3_1_UNIVERSE_LATEST.parquet"
    status_local = local_dir / "LIVE_SWING_V3_1_STATUS.json"
    _drive_download(SWING_V3_1_PRECOMPUTED_UNIVERSE_REMOTE, univ_local)
    status: dict[str, Any] = {}
    try:
        _drive_download(SWING_V3_1_PRECOMPUTED_STATUS_REMOTE, status_local)
        status = json.loads(status_local.read_text(encoding="utf-8"))
    except Exception:
        status = {}
    if status.get("universe_sha256") and hashlib.sha256(univ_local.read_bytes()).hexdigest() != status["universe_sha256"]:
        raise ValueError("Swing publication revision mismatch")
    return pd.read_parquet(univ_local), status


def _verify_swing_session_opens(
    scored: pd.DataFrame, live_quotes: dict | None, now: pd.Timestamp, *,
    top_n: int, require_delivery_pct: bool, max_gap_down_pct: float,
    max_gap_up_pct: float, open_wait_seconds: int = 0, selection: dict | None = None,
) -> pd.DataFrame:
    """Poll only missing current-session opens, retaining already verified quotes."""
    import time as clock
    import swing_v3_1_i as adaptive

    quotes = dict(live_quotes or {})
    session = now.date()
    deadline = clock.monotonic() + max(0, open_wait_seconds)
    while True:
        guarded = apply_morning_gap_guard(scored, quotes, max_gap_down_pct=max_gap_down_pct,
                                           max_gap_up_pct=max_gap_up_pct, require_actual_open=True)
        candidates = _rank_swing_predictions(guarded, require_delivery_pct=require_delivery_pct)
        candidates = candidates.loc[candidates.eligible_rank.notna() & candidates.news_guard_status.eq("PASS")]
        if selection is not None:
            pool = adaptive.quote_pool(candidates, selection)
            missing = set(candidates.loc[candidates.gap_guard_status.eq("NO_LIVE_QUOTE"), "symbol"])
            pending = [name for name in pool if name in missing]
            # If the first pool is exhausted, look beyond it for verified replacements.
            if not pending and missing:
                known = candidates.loc[candidates.gap_guard_status.eq("PASS")]
                if len(adaptive.baskets(known, selection)[selection["decision"]["component"]]) < top_n:
                    pending = candidates.loc[candidates.symbol.isin(missing), "symbol"].head(60).tolist()
        else:
            pending = []
            verified = 0
            for row in candidates.itertuples():
                if row.gap_guard_status == "PASS":
                    verified += 1
                elif row.gap_guard_status == "NO_LIVE_QUOTE":
                    pending.append(row.symbol)
                if verified >= top_n + 10 or len(pending) >= 60:
                    break
        quotes.update(_yahoo_session_opens(pending, now))
        guarded = apply_morning_gap_guard(scored, quotes, max_gap_down_pct=max_gap_down_pct,
                                           max_gap_up_pct=max_gap_up_pct, require_actual_open=True)
        ranked = _rank_swing_predictions(guarded, require_delivery_pct=require_delivery_pct,
                                         require_actual_open=True)
        ready = int(ranked.eligible_rank.notna().sum())
        if selection is not None:
            pair = adaptive.baskets(ranked, selection)
            ready = len(pair[selection["decision"]["component"]])
        if ready >= top_n:
            return ranked
        remaining = deadline - clock.monotonic()
        unresolved = (candidates.gap_guard_status.eq("NO_LIVE_QUOTE") &
                      candidates.symbol.isin(ranked.loc[ranked.gap_guard_status.eq("NO_LIVE_QUOTE"), "symbol"])).any()
        if remaining <= 0 or not unresolved:
            return ranked
        print(f"Waiting for actual session opens: {ready}/{top_n} eligible; retrying in up to 45 seconds", flush=True)
        clock.sleep(min(45, remaining))
        now = pd.Timestamp.now(tz="Asia/Kolkata")
        if now.date() != session:
            return ranked
        # Prefer the official NSE open when it arrives, but don't erase a valid
        # earlier quote with an incomplete/pre-open-only snapshot.
        for symbol, quote in _morning_quotes(now).items():
            if _safe_float(quote.get("open")) > 0:
                quotes[symbol] = quote


def predict_swing_v3_universe(
    as_of_date: date | None = None,
    *,
    top_n: int = 20,
    require_delivery_pct: bool = True,
    prefer_precomputed: bool = True,
    max_gap_down_pct: float = -4.,
    max_gap_up_pct: float = 6.,
    enable_giant_house_boost: bool = False,
    live_quotes: dict | None = None,
    pit_news: pd.DataFrame | None = None,
    require_actual_open: bool = False,
    published_only: bool = False,
    open_wait_seconds: int = 0,
) -> dict[str, Any]:
    """Return all swing forecasts and the highest-ranked eligible predictions."""
    import swing_v3_1_i as adaptive
    from market_session_guard import latest_completed_nse_session
    from nse_trading_calendar import previous_trading_day, next_trading_day

    expected = (
        previous_trading_day(as_of_date) if as_of_date is not None
        else latest_completed_nse_session(pd.Timestamp.now(tz="Asia/Kolkata").to_pydatetime())
    )
    if top_n < 1:
        return {"status": "UNAVAILABLE", "reason": "top_n must be positive"}
    if expected.isoformat() >= adaptive.FIRST_SIGNAL:
        top_n = min(top_n, 20)
    now = pd.Timestamp.now(tz="Asia/Kolkata")
    entry = next_trading_day(expected)
    cutoff = min(now, pd.Timestamp.combine(entry, time(9, 15)).tz_localize("Asia/Kolkata"))
    if entry == now.date():
        cutoff = now
    cache_key = f"{SWING_DEFAULT_MODEL_VERSION}:{SWING_SELECTION_VERSION}:{expected}"
    if require_actual_open and (entry != now.date() or now.time() < time(9, 15)):
        return {"status": "UNAVAILABLE", "reason": "Awaiting current-session actual opening prices"}

    try:
        scored = pd.DataFrame()
        scored_date = None
        manifest: dict[str, Any] = {}

        selection = None
        state = {}
        if prefer_precomputed:
            try:
                cached = None if published_only else _SWING_V3_UNIVERSE_CACHE.get(cache_key)
                pre_df, status_meta = cached or _load_precomputed_swing_v3_universe()
                if (not pre_df.empty and status_meta.get("status") == "READY"
                        and status_meta.get("session_date") == expected.isoformat()
                        and status_meta.get("version") == SWING_DEFAULT_MODEL_VERSION
                        and status_meta.get("selection_version") in (SWING_SELECTION_VERSION, adaptive.VERSION, "v4-eligible-actions-1")
                        and not {"raw_blend_score", "target_exposure_pct", "market_breadth_pct"}.intersection(status_meta)
                        and "raw_blend_score" not in pre_df.columns
                        and (entry < now.date() or {"is_lower_circuit", "is_upper_circuit"}.issubset(pre_df))
                        and {"blend_score", "is_tradable_swing", "ca_review"}.issubset(pre_df.columns)):
                    scored = pre_df
                    scored_date = status_meta["session_date"]
                    manifest = status_meta
                    if status_meta.get("outlook_status") == "READY" and "returns_7d" in scored:
                        # Cache only frozen EOD inputs. Always refresh live vetoes.
                        _SWING_V3_UNIVERSE_CACHE[cache_key] = (pre_df, status_meta)
            except Exception:
                scored = pd.DataFrame()

        publication_status = manifest.get("publication_status")
        if published_only and (scored.empty or publication_status not in {"PRELIMINARY", "OPEN_VERIFIED"}
                               or not manifest.get("news_checked_at_utc") or not manifest.get("universe_sha256")
                               or manifest.get("entry_session_date") != entry.isoformat()
                               or entry != now.date()):
            return {"status": "UNAVAILABLE", "reason": "Awaiting today’s news-cleared preliminary predictions"}
        if scored.empty:
            if expected.isoformat() >= adaptive.FIRST_SIGNAL:
                selection = {}
                scored, scored_date, manifest, _ = score_swing_v3_snapshot(expected, selection=selection)
                path = CACHE_ROOT / "swing_v3_1_gpu" / adaptive.STATE
                path.parent.mkdir(parents=True, exist_ok=True)
                try:
                    _drive_download(f"{SWING_V3_1_DRIVE_DIR}/{adaptive.STATE}", path)
                    state = json.loads(path.read_text())
                except FileNotFoundError:
                    print("Bootstrapping V3.1-I from dated research history")
                if any(k > scored_date for k in state):
                    raise ValueError("Refusing to overwrite newer V3.1-I history")
                def load_registry():
                    registry = path.with_name(adaptive.G_REGISTRY)
                    _drive_download(f"{SWING_V3_1_DRIVE_DIR}/{registry.name}", registry)
                    return json.loads(registry.read_text())

                model = adaptive.serving_g(scored_date, load_registry)
                selection = adaptive.prepare(selection.pop("panel"), scored, scored_date, state, model)
            else:
                scored, scored_date, manifest, _ = score_swing_v3_snapshot(expected)
        if scored.empty:
            return {"status": "UNAVAILABLE", "reason": "no_tradable_pit_rows"}

        if published_only:
            # Keep the published decision frozen, including the pending-open preliminary phase.
            cutoff = pd.Timestamp(manifest["decision_timestamp"])
            if (cutoff.tz is None or cutoff > now or cutoff.tz_convert("Asia/Kolkata").date() != entry
                    or (cutoff.tz_convert("Asia/Kolkata").time() < time(9, 15)) != (publication_status == "PRELIMINARY")):
                return {"status": "UNAVAILABLE", "reason": "Invalid publication decision timestamp"}
            top_n = min(top_n, int(manifest["top_n"]))
            scored = _rank_swing_predictions(scored, require_delivery_pct=require_delivery_pct,
                                             require_actual_open=publication_status == "OPEN_VERIFIED")
        else:
            if pit_news is None:
                pit_news = _swing_news()
            scored = apply_giant_house_guard(
                scored, pit_news, cutoff,
                enable_giant_house_boost=enable_giant_house_boost and GIANT_HOUSE_BOOST_VALIDATED)
            if require_actual_open:
                now = pd.Timestamp.now(tz="Asia/Kolkata")
            if live_quotes is None and entry == now.date():
                live_quotes = _morning_quotes(now)
                # The runner may have observed the open even when the UI feed is down.
                observed = pd.to_datetime(manifest.get("decision_timestamp"), errors="coerce", utc=True)
                if (pd.notna(observed) and observed <= now and observed.tz_convert("Asia/Kolkata").date() == entry
                        and {"live_open_price", "live_price_source"}.issubset(scored)):
                    for row in scored.loc[scored.live_open_price.notna()].itertuples():
                        source = row.live_price_source.lower()
                        if source in ("open", "pre_open", "ltp"):
                            live_quotes.setdefault(row.symbol, {}).setdefault(source, row.live_open_price)
            if require_actual_open:
                scored = _verify_swing_session_opens(
                    scored, live_quotes, now, top_n=top_n, require_delivery_pct=require_delivery_pct,
                    max_gap_down_pct=max_gap_down_pct, max_gap_up_pct=max_gap_up_pct,
                    open_wait_seconds=open_wait_seconds, selection=selection,
                )
                cutoff = pd.Timestamp.now(tz="Asia/Kolkata")
            else:
                scored = apply_morning_gap_guard(scored, live_quotes, max_gap_down_pct=max_gap_down_pct,
                                                 max_gap_up_pct=max_gap_up_pct, require_actual_open=False)
                scored = _rank_swing_predictions(scored, require_delivery_pct=require_delivery_pct)
        decision = manifest.get("adaptive_decision")
        version = SWING_SELECTION_VERSION
        if selection is not None:
            decision = selection["decision"]
            version = adaptive.VERSION
            pair = adaptive.baskets(scored, selection)
            scored = adaptive.publish_order(scored, selection, pair)
            if require_actual_open:
                complete = all(len(v) == 20 for v in pair.values())
                state[scored_date] = dict(entry=entry.isoformat(), x=selection["x"], choice=decision["choice"],
                                          baskets=pair if complete else {})
                decision["both_complete"] = complete
        elif manifest.get("selection_version") == adaptive.VERSION:
            if not decision or not set(adaptive.COLUMNS).issubset(scored):
                raise ValueError("Missing V3.1-I publication fields")
            version = adaptive.VERSION
            scored = adaptive.restore_order(scored)
        suppressed = (scored.gap_guard_status.str.startswith("BLOCKED_") | scored.news_guard_status.eq(VETO))
        if require_actual_open or (published_only and publication_status == "OPEN_VERIFIED"):
            suppressed |= scored.gap_guard_status.eq("NO_LIVE_QUOTE")
        for flag in ("is_lower_circuit", "is_upper_circuit"):
            if flag in scored:
                suppressed |= scored[flag].eq(True)
        top_df = scored.loc[scored["eligible_rank"].le(top_n)].copy()
        eligible_count = int(scored["eligible_rank"].notna().sum())
        tradable_count = int(scored["is_tradable_swing"].sum()) if "is_tradable_swing" in scored else eligible_count
        out = {
            "status": "READY",
            "version": manifest.get("version", "v3.1_xgb_gpu"),
            "commit": manifest.get("commit", "64a4efb"),
            "session_date": scored_date,
            "tradable_count": tradable_count,
            "universe_count": len(scored),
            "eligible_count": eligible_count,
            "selection_version": version,
            "adaptive_decision": decision,
            "adaptive_state": state if selection is not None and require_actual_open else None,
            "publication_status": publication_status,
            "outlook_status": manifest.get("outlook_status", "UNAVAILABLE"),
            "dhan_entry_inr": manifest.get("dhan_entry_inr"),
            "universe": scored,
            "top_picks": top_df,
            "suppressed": scored.loc[suppressed].copy(),
            "decision_timestamp": cutoff.isoformat(),
            "by_symbol": {
                row["symbol"]: {
                    "version": manifest.get("version", "v3.1_xgb_gpu"),
                    "session_date": scored_date,
                    "rank": int(row["rank"]),
                    "eligible_count": eligible_count,
                    "news_guard_status": row["news_guard_status"],
                    "gap_guard_status": row["gap_guard_status"],
                    "eligible_rank": int(row["eligible_rank"]) if pd.notna(row["eligible_rank"]) else None,
                    "ca_last_ex_date": str(row["ca_last_ex_date"])[:10] if pd.notna(row.get("ca_last_ex_date")) else None,
                    "ca_review": bool(row.get("ca_review", False)),
                    "tradable_count": tradable_count,
                    "blend_score": float(row["blend_score"]),
                    "open": float(row["open"]) if pd.notna(row.get("open")) and np.isfinite(float(row["open"])) else None,
                    "low": float(row["low"]) if pd.notna(row.get("low")) and np.isfinite(float(row["low"])) else None,
                    "close": float(row["close"]) if pd.notna(row.get("close")) and np.isfinite(float(row["close"])) else None,
                    "volume": float(row["volume"]) if pd.notna(row.get("volume")) and np.isfinite(float(row["volume"])) else None,
                    "support_price_20d": (
                        float(row["support_price_20d"])
                        if pd.notna(row.get("support_price_20d")) and np.isfinite(float(row["support_price_20d"]))
                        else None
                    ),
                    "prob_up_5d": float(row["prob_up_5d"]),
                    "pred_ret_5d_pct": float(row["pred_ret_5d_pct"]),
                    "prob_up_10d": float(row["prob_up_10d"]),
                    "pred_ret_10d_pct": float(row["pred_ret_10d_pct"]),
                    "sigma_daily_pct": float(row["sigma_daily_pct"]),
                }
                for _, row in scored.iterrows()
            },
        }
        return out
    except Exception as exc:
        return {"status": "UNAVAILABLE", "reason": f"{type(exc).__name__}: {exc}"}


def predict_swing_v3_symbol(symbol: str, as_of_date: date | None = None) -> dict[str, Any] | None:
    """Return v3.1 5D & 10D swing prediction for a single NSE symbol."""
    root = _normalize_symbol(symbol)
    res = predict_swing_v3_universe(as_of_date=as_of_date)
    if res.get("status") != "READY":
        return None
    return res.get("by_symbol", {}).get(root)


def _safe_swing_v3_symbol(root: str) -> dict[str, Any] | None:
    try:
        return predict_swing_v3_symbol(root)
    except Exception:
        return None
