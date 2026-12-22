"""Live ALL-NSE Intraday session-close model adapter.

The model is pooled across the NSE equity universe and predicts the regular
session close (15:30 IST) from every completed five-minute decision bar. The
forecast horizon therefore shrinks through the day instead of being a fixed
30 minutes. Training artifacts live in Google Drive; GitHub contains only the
adapter. The adapter never places orders. Missing F&O/context inputs remain NaN
and are surfaced through readiness fields.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from probability_calibration import apply_probability_calibration

FEATURES = [
    "ret_1","ret_3","ret_5","ret_10","ret_15","ret_30",
    "rsi14","atr14_pct","ma5_ratio","ma10_ratio","ma20_ratio","ma50_ratio",
    "range_pct","body_pct","volume_ratio","volume_z20","tod_sin","tod_cos",
    "minutes_to_close",
    "market_ret_1","market_ret_3","market_ret_5","market_ret_10","market_ret_15","market_ret_30",
    "market_rsi14","relative_ret_1","relative_ret_5","relative_ret_15",
    "fno_pcr","fno_oi_change","fno_fut_return","fno_fut_oi","fno_basis","fno_available",
]

DRIVE_MODEL_ROOT = "models/all_nse_intraday_session_close_multifactor_2026"
REMOTE_MANIFEST = f"{DRIVE_MODEL_ROOT}/ALL_NSE_INTRADAY_SESSION_CLOSE_MULTIFACTOR_2026_MODEL_MANIFEST.json"
REMOTE_CLASSIFIER = f"{DRIVE_MODEL_ROOT}/deployment_all_nse_intraday_session_close_multifactor_classifier_2026.joblib"
REMOTE_REGRESSOR = f"{DRIVE_MODEL_ROOT}/deployment_all_nse_intraday_session_close_multifactor_regressor_2026.joblib"

CACHE_ROOT = Path(__file__).resolve().parent / "data" / "all_nse_intraday_session_close_replacement"
LOCAL_MANIFEST = CACHE_ROOT / "ALL_NSE_INTRADAY_SESSION_CLOSE_MULTIFACTOR_2026_MODEL_MANIFEST.json"
LOCAL_CLASSIFIER = CACHE_ROOT / "deployment_all_nse_intraday_session_close_multifactor_classifier_2026.joblib"
LOCAL_REGRESSOR = CACHE_ROOT / "deployment_all_nse_intraday_session_close_multifactor_regressor_2026.joblib"

SESSION_CLOSE_HOUR = 15
SESSION_CLOSE_MINUTE = 30
TARGET_NAME = "target_session_close"
RETURN_NAME = "future_return_session_close"
HORIZON_NAME = "session_close"
# Canonical horizon key used by calibration profiles. The real horizon shrinks
# every five minutes; this constant keeps every close-target row in one
# calibration bucket instead of creating dozens of per-minute buckets.
CALIBRATION_HORIZON_MINUTES = 390

BUY_P = 0.60
SELL_P = 0.40


def _safe(v: Any) -> float:
    try:
        x = float(v)
        return x if np.isfinite(x) else np.nan
    except Exception:
        return np.nan


def _as_ist_timestamp(value: Any) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    if ts.tzinfo is None:
        return ts.tz_localize("Asia/Kolkata")
    return ts.tz_convert("Asia/Kolkata")


def session_close_timestamp(decision_ts: Any) -> pd.Timestamp:
    """Return the regular-session close (15:30 IST) for the decision date."""
    ts = _as_ist_timestamp(decision_ts)
    return ts.normalize() + pd.Timedelta(
        hours=SESSION_CLOSE_HOUR, minutes=SESSION_CLOSE_MINUTE
    )


def minutes_to_close(decision_ts: Any) -> int:
    """Minutes from the decision bar to the same-session 15:30 close."""
    ts = _as_ist_timestamp(decision_ts)
    target = session_close_timestamp(ts)
    return int(round((target - ts).total_seconds() / 60.0))



def _norm(df: pd.DataFrame | None) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    x = df.copy()
    if isinstance(x.columns, pd.MultiIndex):
        x.columns = [str(v).strip() for v in x.columns.get_level_values(-1)]
    else:
        x.columns = [str(c).strip() for c in x.columns]
    aliases = {"open":"Open","high":"High","low":"Low","close":"Close","adj close":"Close","ltp":"Close",
               "volume":"Volume","vol":"Volume","timestamp":"Timestamp","datetime":"Timestamp","date":"Timestamp","time":"Timestamp"}
    x = x.rename(columns={c: aliases.get(str(c).strip().lower(), c) for c in x.columns})
    if "Timestamp" in x.columns:
        idx = pd.to_datetime(x.pop("Timestamp"), errors="coerce")
    else:
        idx = pd.to_datetime(x.index, errors="coerce")
    # The historical seed source provides no timezone field and documents its
    # timestamps as source-local; the project convention treats these as IST.
    # Official NSE live data may already be timezone-aware, so preserve an
    # existing timezone and only localize naive timestamps.
    idx = pd.DatetimeIndex(idx)
    if idx.tz is None:
        idx = idx.tz_localize("Asia/Kolkata")
    else:
        idx = idx.tz_convert("Asia/Kolkata")
    x.index = idx
    for c in ("Open","High","Low","Close","Volume"):
        if c not in x.columns:
            x[c] = np.nan
        x[c] = pd.to_numeric(x[c], errors="coerce")
    x = x[~x.index.isna()].sort_index()
    return x[~x.index.duplicated(keep="last")]


def _returns(c: pd.Series, n: int) -> float:
    x = pd.to_numeric(c, errors="coerce").dropna()
    if len(x) <= n:
        return np.nan
    return _safe(x.iloc[-1] / x.iloc[-1-n] - 1)


def _session_aware_returns(c: pd.Series, n: int) -> float:
    """Calculate returns within a session; use prior-session bars during warm-up."""
    if c is None or c.empty:
        return np.nan
    values = pd.to_numeric(c, errors="coerce")
    index = pd.DatetimeIndex(values.index)
    index = index.tz_localize("Asia/Kolkata") if index.tz is None else index.tz_convert("Asia/Kolkata")
    session_dates = pd.Index(index.date)
    current_date = session_dates[-1]
    current = values.loc[session_dates == current_date].dropna()
    if len(current) > n:
        return _returns(current, n)
    previous_dates = sorted({day for day in session_dates if day < current_date})
    if previous_dates:
        previous = values.loc[session_dates == previous_dates[-1]].dropna()
        if len(previous) > n:
            return _returns(previous, n)
    return np.nan


def _rsi(c: pd.Series, n: int=14) -> float:
    x = pd.to_numeric(c, errors="coerce")
    d = x.diff()
    up = d.clip(lower=0).ewm(alpha=1/n, adjust=False, min_periods=n).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1/n, adjust=False, min_periods=n).mean()
    if len(x) < n or pd.isna(up.iloc[-1]) or pd.isna(dn.iloc[-1]):
        return np.nan
    if dn.iloc[-1] == 0:
        return 100.0
    return _safe(100 - 100/(1 + up.iloc[-1]/dn.iloc[-1]))


def _atr_pct(x: pd.DataFrame, n: int=14) -> float:
    h,l,c = x["High"],x["Low"],x["Close"]
    pc = c.shift(1)
    tr = pd.concat([(h-l),(h-pc).abs(),(l-pc).abs()],axis=1).max(axis=1)
    atr = tr.ewm(alpha=1/n,adjust=False,min_periods=n).mean().iloc[-1]
    close = c.iloc[-1]
    return _safe(atr/close) if np.isfinite(close) and close else np.nan


def _market_series(market_df: pd.DataFrame | None) -> pd.Series:
    m = _norm(market_df)
    return pd.to_numeric(m["Close"], errors="coerce") if not m.empty else pd.Series(dtype=float)


def _latest_features(price_df: pd.DataFrame, market_df: pd.DataFrame | None = None,
                     fno: dict[str, Any] | None = None,
                     decision_timestamp: Any = None,
                     feature_names: list[str] | None = None) -> dict[str, float]:
    x = _norm(price_df)
    if x.empty or x["Close"].dropna().empty:
        raise ValueError("No usable intraday OHLC data")
    c,h,l,o,v = x["Close"],x["High"],x["Low"],x["Open"],x["Volume"]
    close = _safe(c.iloc[-1]); open_ = _safe(o.iloc[-1])
    vals = {
        "ret_1":_session_aware_returns(c,1),"ret_3":_session_aware_returns(c,3),"ret_5":_session_aware_returns(c,5),
        "ret_10":_session_aware_returns(c,10),"ret_15":_session_aware_returns(c,15),"ret_30":_session_aware_returns(c,30),
        "rsi14":_rsi(c),"atr14_pct":_atr_pct(x),
        "ma5_ratio":_safe(close/c.rolling(5,min_periods=5).mean().iloc[-1]-1) if np.isfinite(close) and c.rolling(5,min_periods=5).mean().iloc[-1] else np.nan,
        "ma10_ratio":_safe(close/c.rolling(10,min_periods=10).mean().iloc[-1]-1) if np.isfinite(close) and c.rolling(10,min_periods=10).mean().iloc[-1] else np.nan,
        "ma20_ratio":_safe(close/c.rolling(20,min_periods=20).mean().iloc[-1]-1) if np.isfinite(close) and c.rolling(20,min_periods=20).mean().iloc[-1] else np.nan,
        "ma50_ratio":_safe(close/c.rolling(50,min_periods=50).mean().iloc[-1]-1) if np.isfinite(close) and c.rolling(50,min_periods=50).mean().iloc[-1] else np.nan,
        "range_pct":_safe((h.iloc[-1]-l.iloc[-1])/close) if np.isfinite(close) and close else np.nan,
        "body_pct":_safe((close-open_)/open_) if np.isfinite(close) and np.isfinite(open_) and open_ else np.nan,
    }
    vma = v.rolling(20,min_periods=20).mean().iloc[-1]
    vsd = v.rolling(20,min_periods=20).std().iloc[-1]
    vals["volume_ratio"] = _safe(v.iloc[-1]/vma) if np.isfinite(v.iloc[-1]) and np.isfinite(vma) and vma else np.nan
    vals["volume_z20"] = _safe((v.iloc[-1]-vma)/vsd) if np.isfinite(v.iloc[-1]) and np.isfinite(vma) and np.isfinite(vsd) and vsd else np.nan
    ts = x.index[-1]
    if decision_timestamp is not None:
        q = pd.Timestamp(decision_timestamp)
        if q.tzinfo is None: q=q.tz_localize("Asia/Kolkata")
        ts=q.tz_convert("Asia/Kolkata")
    minutes = ts.hour*60+ts.minute
    vals["tod_sin"]=float(np.sin(2*np.pi*minutes/390.0))
    vals["tod_cos"]=float(np.cos(2*np.pi*minutes/390.0))
    # The target is always the same-session 15:30 close. Expose the remaining
    # horizon explicitly so the model can separate a 375-minute open signal
    # from a 5-minute close signal instead of relying on time-of-day alone.
    vals["minutes_to_close"]=float(minutes_to_close(ts))

    mc = _market_series(market_df)
    vals["market_ret_1"]=_session_aware_returns(mc,1)
    vals["market_ret_3"]=_session_aware_returns(mc,3)
    vals["market_ret_5"]=_session_aware_returns(mc,5)
    vals["market_ret_10"]=_session_aware_returns(mc,10)
    vals["market_ret_15"]=_session_aware_returns(mc,15)
    vals["market_ret_30"]=_session_aware_returns(mc,30)
    vals["market_rsi14"]=_rsi(mc)
    vals["relative_ret_1"] = _safe(vals["ret_1"]-vals["market_ret_1"]) if np.isfinite(vals["ret_1"]) and np.isfinite(vals["market_ret_1"]) else np.nan
    vals["relative_ret_5"] = _safe(vals["ret_5"]-vals["market_ret_5"]) if np.isfinite(vals["ret_5"]) and np.isfinite(vals["market_ret_5"]) else np.nan
    vals["relative_ret_15"] = _safe(vals["ret_15"]-vals["market_ret_15"]) if np.isfinite(vals["ret_15"]) and np.isfinite(vals["market_ret_15"]) else np.nan

    fno = fno or {}
    vals["fno_pcr"]=_safe(fno.get("pcr", fno.get("fno_pcr")))
    vals["fno_oi_change"]=_safe(fno.get("oi_change", fno.get("fno_oi_change")))
    vals["fno_fut_return"]=_safe(fno.get("fut_return", fno.get("fno_fut_return")))
    vals["fno_fut_oi"]=_safe(fno.get("fut_oi", fno.get("fno_fut_oi")))
    vals["fno_basis"]=_safe(fno.get("basis", fno.get("fno_basis")))
    vals["fno_available"]=1.0 if any(pd.notna(vals[k]) for k in ["fno_pcr","fno_oi_change","fno_fut_return","fno_fut_oi","fno_basis"]) else 0.0
    # Older deployed artifacts declare 34 features and must keep loading. The
    # manifest remains the source of truth for the frame columns.
    active = list(feature_names) if feature_names else list(FEATURES)
    return {k:_safe(vals.get(k)) for k in active}


MODEL_FOLDER_NAME = DRIVE_MODEL_ROOT.rsplit("/", 1)[-1]
MODEL_BUNDLE_FILES = (
    Path(REMOTE_MANIFEST).name,
    Path(REMOTE_CLASSIFIER).name,
    Path(REMOTE_REGRESSOR).name,
)


def _discover_model_bundle_folder(store: Any, models_id: str) -> str:
    """Resolve one exact five-minute bundle anywhere in the bounded models tree."""
    query_template = (
        "'{parent_id}' in parents and "
        "mimeType = 'application/vnd.google-apps.folder' and trashed = false"
    )
    max_depth = 6
    max_folders = 2000
    candidates = [{"id": models_id, "name": "models"}]
    queue = [(models_id, 0)]
    seen = {models_id}

    while queue:
        parent_id, depth = queue.pop(0)
        if depth >= max_depth:
            continue
        page_token = None
        while True:
            params = {
                "q": query_template.format(parent_id=parent_id),
                "spaces": "drive",
                "fields": "nextPageToken,files(id,name,mimeType)",
                "pageSize": 100,
                "includeItemsFromAllDrives": True,
                "supportsAllDrives": True,
            }
            if page_token:
                params["pageToken"] = page_token
            response = store.service.files().list(**params).execute()
            for item in response.get("files") or []:
                folder_id = str(item.get("id") or "")
                if not folder_id or folder_id in seen:
                    continue
                seen.add(folder_id)
                candidates.append(item)
                if len(candidates) > max_folders:
                    raise RuntimeError(
                        f"Model bundle discovery exceeded the safe folder limit ({max_folders}); "
                        "refusing to select a partial search result."
                    )
                queue.append((folder_id, depth + 1))
            page_token = response.get("nextPageToken")
            if not page_token:
                break

    complete = [
        item for item in candidates
        if all(store._find_child(item["id"], name) for name in MODEL_BUNDLE_FILES)
    ]
    if len(complete) == 1:
        return complete[0]["id"]
    if len(complete) > 1:
        names = ", ".join(sorted(item["name"] for item in complete)[:8])
        raise RuntimeError(
            f"Multiple complete five-minute model bundles found under models: {names}; "
            "refusing ambiguous selection."
        )

    relevant = sorted(
        item["name"] for item in candidates[1:]
        if any(term in str(item.get("name", "")).lower() for term in ("intraday", "5m", "multifactor", "model", "bundle"))
    )
    detail = ", ".join(relevant[:12]) or "none"
    raise FileNotFoundError(
        f"Google Drive model folder '{MODEL_FOLDER_NAME}' is missing under models; "
        f"no sibling contains the exact manifest and both estimator files within {max_depth} folder levels "
        f"(candidate folders: {detail})."
    )

def _drive_download(remote: str, local: Path) -> None:
    from persistent_store import GoogleDriveStore
    from googleapiclient.http import MediaIoBaseDownload
    store = GoogleDriveStore()
    parent = store.root_id
    parts = remote.strip("/").split("/")
    for index, part in enumerate(parts[:-1]):
        found = store._find_child(parent, part)
        if not found and parts[:index] == ["models"] and part == MODEL_FOLDER_NAME:
            parent = _discover_model_bundle_folder(store, parent)
            continue
        if not found: raise FileNotFoundError(f"Google Drive path component not found: {part}")
        parent = found["id"]
    found = store._find_child(parent, parts[-1])
    if not found: raise FileNotFoundError(f"Google Drive artifact not found: {remote}")
    buf=io.BytesIO(); request=store.service.files().get_media(fileId=found["id"]); dl=MediaIoBaseDownload(buf,request)
    done=False
    while not done: _,done=dl.next_chunk()
    local.parent.mkdir(parents=True,exist_ok=True); local.write_bytes(buf.getvalue())


def _download_artifact_atomically(remote: str, local: Path) -> None:
    """Refresh one cached artifact without leaving a half-written model file."""
    local.parent.mkdir(parents=True, exist_ok=True)
    staging = local.with_name(local.name + ".download")
    try:
        staging.unlink(missing_ok=True)
        _drive_download(remote, staging)
        if not staging.is_file() or staging.stat().st_size == 0:
            raise RuntimeError(f"Downloaded model artifact is empty: {remote}")
        staging.replace(local)
    finally:
        staging.unlink(missing_ok=True)


def _artifact_hashes_match(manifest: dict[str, Any]) -> bool:
    if int(manifest.get("bar_interval_minutes") or 0) != 5:
        return False
    expected_classifier = str(manifest.get("classifier_sha256") or "")
    expected_regressor = str(manifest.get("regressor_sha256") or "")
    return bool(
        expected_classifier
        and expected_regressor
        and LOCAL_CLASSIFIER.is_file()
        and LOCAL_REGRESSOR.is_file()
        and _sha256(LOCAL_CLASSIFIER) == expected_classifier
        and _sha256(LOCAL_REGRESSOR) == expected_regressor
    )


def _ensure_artifacts(force_refresh: bool = False) -> None:
    """Download missing artifacts, or atomically refresh all when hashes disagree."""
    CACHE_ROOT.mkdir(parents=True, exist_ok=True)
    artifacts = [
        (REMOTE_MANIFEST, LOCAL_MANIFEST),
        (REMOTE_CLASSIFIER, LOCAL_CLASSIFIER),
        (REMOTE_REGRESSOR, LOCAL_REGRESSOR),
    ]
    for remote, local in artifacts:
        if force_refresh or not local.exists() or local.stat().st_size == 0:
            _download_artifact_atomically(remote, local)


_MANIFEST_REFRESH_COOLDOWN_SECONDS = max(
    0.0, float(os.getenv("ALL_NSE_LEGACY_REFRESH_COOLDOWN_SECONDS") or 900.0)
)
_MANIFEST_LAST_FAILED_REFRESH_AT: float | None = None
_MANIFEST_LAST_REFRESH_ERROR: Exception | None = None


def _manifest() -> dict[str, Any]:
    global _MANIFEST_LAST_FAILED_REFRESH_AT, _MANIFEST_LAST_REFRESH_ERROR
    now_mono = time.monotonic()
    in_cooldown = (
        _MANIFEST_LAST_FAILED_REFRESH_AT is not None
        and _MANIFEST_REFRESH_COOLDOWN_SECONDS > 0.0
        and (now_mono - _MANIFEST_LAST_FAILED_REFRESH_AT) < _MANIFEST_REFRESH_COOLDOWN_SECONDS
    )
    if not LOCAL_MANIFEST.is_file() or LOCAL_MANIFEST.stat().st_size == 0:
        if in_cooldown and _MANIFEST_LAST_REFRESH_ERROR is not None:
            raise _MANIFEST_LAST_REFRESH_ERROR
        try:
            _ensure_artifacts()
        except Exception as exc:
            _MANIFEST_LAST_FAILED_REFRESH_AT = time.monotonic()
            _MANIFEST_LAST_REFRESH_ERROR = exc
            raise
    else:
        if not in_cooldown:
            try:
                _ensure_artifacts()
            except Exception as exc:
                _MANIFEST_LAST_FAILED_REFRESH_AT = time.monotonic()
                _MANIFEST_LAST_REFRESH_ERROR = exc
                if not LOCAL_MANIFEST.is_file():
                    raise
    manifest = json.loads(LOCAL_MANIFEST.read_text(encoding="utf-8"))
    # A container image can contain older local model files while Drive already
    # has a newer manifest. Previously these cached files were never refreshed,
    # so valid forecasts could be blocked indefinitely by a hash mismatch.
    # Refresh the manifest and both estimators at most once per cooldown window;
    # never bypass the hash gate.
    if not _artifact_hashes_match(manifest):
        if not in_cooldown:
            try:
                _ensure_artifacts(force_refresh=True)
                manifest = json.loads(LOCAL_MANIFEST.read_text(encoding="utf-8"))
            except Exception as exc:
                _MANIFEST_LAST_FAILED_REFRESH_AT = time.monotonic()
                _MANIFEST_LAST_REFRESH_ERROR = exc
                raise
            if not _artifact_hashes_match(manifest):
                _MANIFEST_LAST_FAILED_REFRESH_AT = time.monotonic()
                _MANIFEST_LAST_REFRESH_ERROR = None
            else:
                _MANIFEST_LAST_FAILED_REFRESH_AT = None
                _MANIFEST_LAST_REFRESH_ERROR = None
    else:
        _MANIFEST_LAST_FAILED_REFRESH_AT = None
        _MANIFEST_LAST_REFRESH_ERROR = None
    return manifest

_MODEL_CACHE = {}


def _declared_features(manifest: dict[str, Any]) -> list[str]:
    """Return the feature contract declared by the deployed manifest.

    Newer artifacts add ``minutes_to_close``. Older 34-feature artifacts keep
    working because the adapter builds the frame from this list instead of the
    module-level default.
    """
    declared = [str(name) for name in (manifest.get("features") or [])]
    if not declared:
        return list(FEATURES)
    unknown = [name for name in declared if name not in FEATURES]
    if unknown:
        raise RuntimeError(
            "Model manifest declares features this adapter cannot construct: "
            + ", ".join(unknown[:10])
        )
    return declared


def _model_context() -> dict[str, Any]:
    if not _MODEL_CACHE.get("ready"):
        status = model_status()
        if not status.get("manifest_sha256_match"):
            raise RuntimeError(
                "ALL-NSE session-close model is unavailable or its target "
                "contract/artifact hashes do not match the manifest"
            )
        manifest = _manifest()
        features = _declared_features(manifest)
        classifier = joblib.load(LOCAL_CLASSIFIER)
        regressor = joblib.load(LOCAL_REGRESSOR)
        _MODEL_CACHE.update({
            "ready": True,
            "manifest": manifest,
            "features": features,
            "classifier": classifier,
            "regressor": regressor,
            "calibration": manifest.get("probability_calibration") or None,
            "signal_policy": manifest.get("signal_policy") or {},
        })
    return _MODEL_CACHE


def active_feature_names() -> list[str]:
    """Feature columns the deployed estimator was actually trained on."""
    return list(_model_context()["features"])


def calibrate_probability(probability: float) -> float:
    """Apply the manifest-documented probability calibrator, if any."""
    spec = _model_context().get("calibration")
    try:
        return float(apply_probability_calibration([probability], spec)[0])
    except Exception:
        # A malformed calibrator must never take the capture down; the raw
        # probability is still usable and is recorded alongside the signal.
        return float(probability)


def signal_thresholds() -> tuple[float, float]:
    """Return the deployed BUY/SELL probability thresholds."""
    policy = _model_context().get("signal_policy") or {}
    buy = policy.get("buy_probability_threshold", policy.get("buy_probability_minimum", BUY_P))
    sell = policy.get("sell_probability_threshold", policy.get("sell_probability_maximum", SELL_P))
    try:
        buy = float(buy)
        sell = float(sell)
    except (TypeError, ValueError):
        return BUY_P, SELL_P
    if not (0.50 <= buy <= 0.95) or not (0.05 <= sell <= 0.50) or buy <= sell:
        return BUY_P, SELL_P
    return buy, sell


def model_target_contract() -> dict[str, Any]:
    return {
        "bar_interval_minutes": 5,
        "target": TARGET_NAME,
        "prediction_horizon": HORIZON_NAME,
        "positive_class": 1,
        "positive_class_meaning": "UP: price at the 15:30 IST session close is above the decision price",
        "negative_class": 0,
        "negative_class_meaning": "DOWN/FLAT: price at the 15:30 IST session close is not above the decision price",
        "probability_column": "probability_up_session_close",
        "signal_policy": (
            "BUY if calibrated p >= manifest signal_policy.buy_probability_threshold "
            "(fallback 0.60), SELL if <= sell_probability_threshold (fallback 0.40), "
            "otherwise HOLD"
        ),
        "feature_count": len(FEATURES),
        "features": FEATURES,
        "session_close_ist": "15:30",
    }


def model_status() -> dict[str,Any]:
    try:
        m=_manifest()
    except Exception as exc:
        return {"status":"MODEL_ARTIFACT_UNAVAILABLE","error_type":type(exc).__name__,"error":str(exc)}
    classifier_sha = str(m.get("classifier_sha256") or "")
    regressor_sha = str(m.get("regressor_sha256") or "")
    contract = model_target_contract()
    try:
        declared_features = _declared_features(m)
        feature_contract_match = bool(
            not m.get("feature_count")
            or int(m.get("feature_count")) == len(declared_features)
        )
    except Exception:
        declared_features = list(FEATURES)
        feature_contract_match = False
    # Profile identity must change when either deployed estimator changes, even
    # when two builds share the same training cutoff timestamp.
    artifact_version = (
        f"{m.get('model_version') or m.get('trained_until') or 'unknown'}__{classifier_sha[:12]}_{regressor_sha[:12]}"
        if classifier_sha and regressor_sha else (
            str(m.get("model_version") or m.get("trained_until") or "unversioned")
        )
    )
    target_contract_match = (
        m.get("target") == contract["target"]
        and str(m.get("prediction_horizon") or "") == HORIZON_NAME
    )
    artifact_hashes_match = all([
        LOCAL_CLASSIFIER.exists() and _sha256(LOCAL_CLASSIFIER)==m.get("classifier_sha256"),
        LOCAL_REGRESSOR.exists() and _sha256(LOCAL_REGRESSOR)==m.get("regressor_sha256"),
    ])
    return {
        "status":m.get("status","REPLACEMENT"),
        "model_family":m.get("model_family"),
        "target":m.get("target"),
        "prediction_horizon":m.get("prediction_horizon"),
        "model_version":str(artifact_version or "unversioned"),
        "feature_count":len(declared_features),
        "manifest_feature_count":int(m.get("feature_count") or len(declared_features)),
        "features":declared_features,
        "feature_contract_match":bool(feature_contract_match),
        "probability_calibration_method":(
            (m.get("probability_calibration") or {}).get("method")
            if isinstance(m.get("probability_calibration"), dict) else None
        ),
        "signal_policy":m.get("signal_policy") or {},
        "bar_interval_minutes":m.get("bar_interval_minutes"),
        "training_symbols":m.get("training_symbols",[]),
        "training_symbol_count":m.get("training_symbol_count"),
        "universe_size":m.get("universe_size"),
        "coverage_pct":m.get("coverage_pct"),
        "trained_until":m.get("trained_until"),
        "classifier_sha256":classifier_sha or None,
        "regressor_sha256":regressor_sha or None,
        "target_contract_match":bool(target_contract_match),
        "manifest_sha256_match": bool(
            int(m.get("bar_interval_minutes") or 0) == 5
            and target_contract_match
            and feature_contract_match
            and artifact_hashes_match
        ),
        "model_path_classifier":str(LOCAL_CLASSIFIER),
        "model_path_regressor":str(LOCAL_REGRESSOR),
    }


def _sha256(path: Path)->str:
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""): h.update(b)
    return h.hexdigest()


def _models():
    context = _model_context()
    return context["classifier"], context["regressor"]


def predict_symbol(symbol: str, price_df: pd.DataFrame, market_df: pd.DataFrame | None=None,
                   fno: dict[str,Any] | None=None, decision_timestamp: Any=None) -> dict[str,Any]:
    context = _model_context()
    clf, reg = context["classifier"], context["regressor"]
    features = context["features"]
    decision = _as_ist_timestamp(
        decision_timestamp
        if decision_timestamp is not None
        else (price_df.index[-1] if price_df is not None and len(price_df) else pd.Timestamp.now(tz="Asia/Kolkata"))
    )
    target = session_close_timestamp(decision)
    horizon = minutes_to_close(decision)
    if horizon <= 0:
        raise RuntimeError(
            "Session-close prediction is unavailable at or after the 15:30 IST close"
        )
    row=_latest_features(price_df,market_df,fno,decision,feature_names=features)
    frame=pd.DataFrame([row],columns=features)
    p_raw=float(np.clip(clf.predict_proba(frame)[:,1][0],0,1))
    p=float(apply_probability_calibration([p_raw], context.get("calibration"))[0])
    expected=_safe(reg.predict(frame)[0])
    buy_threshold, sell_threshold = signal_thresholds()
    signal=(
        "BUY" if p>=buy_threshold
        else ("SELL" if p<=sell_threshold else "HOLD")
    )
    readiness=float(frame.notna().mean(axis=1).iloc[0])
    return {
        "prediction_status":"PASS",
        "symbol":str(symbol),
        "decision_timestamp":str(decision),
        "prediction_horizon":HORIZON_NAME,
        "horizon_minutes":horizon,
        "target_timestamp":str(target),
        "signal_horizon_end":str(target),
        "forecast_target_timestamp_utc":target.tz_convert("UTC").isoformat(),
        "probability_up_session_close":p,
        "probability_up_session_close_raw":p_raw,
        "signal":signal,
        "signal_thresholds":{
            "buy":buy_threshold,
            "sell":sell_threshold,
        },
        "probability_calibration_applied":bool(context.get("calibration")),
        "expected_return_session_close":expected,
        "confidence":"HIGH" if abs(p-.5)>=.25 else ("MEDIUM" if abs(p-.5)>=.12 else "LOW"),
        "feature_count":len(features),
        "non_missing_feature_count":int(frame.notna().sum(axis=1).iloc[0]),
        "data_readiness_score":readiness,
        "model_family":"logistic_regression+ridge",
        "target":TARGET_NAME,
        "positive_class":1,
        "positive_class_meaning":"UP: price at the 15:30 IST session close is above the decision price",
        "model_coverage_symbols":int(context["manifest"].get("training_symbol_count") or 0),
        "data_limited":readiness < 0.70,
    }
