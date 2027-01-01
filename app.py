"""Indian-market stock signal dashboard: delivery, intraday and F&O context.

The dashboard produces decision-support signals only. It does not place orders.

Live data is refreshed with sectional ``st.fragment`` reruns: the desk header,
each workspace panel, paper trading, replay results and other views update
independently. Only deliberate navigation (instrument, workspace, mode or the
global Refresh button) re-runs the whole script.
"""
from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import html
import inspect
import io
import json
import os
from pathlib import Path
import re
import threading
from datetime import timedelta

import pandas as pd
import numpy as np
import pyarrow.parquet as pq
import streamlit as st
import subprocess
import sys

from forecast_identity import (
    dedupe_exact_prediction_identity,
    normalize_ist_timestamp,
    normalize_prediction_frame,
    parse_horizon_label,
)
from prediction_ledger import ledger_file_cache_key, load_canonical_records
from ui_charts import (
    INTRADAY_UI_PAUSED,
    SWING_ONLY_UI,
    build_horizon_forecast_vs_actual_chart,
    build_intraday_price_chart,
    build_market_breadth_chart,
    build_watchlist_buzz_chart,
    inject_terminal_theme_css,
    render_probability_gauge_html,
    render_slot_predictions_table,
    render_slot_predictions_head,
    render_slot_predictions_grid,
    signal_pill_html,
)

from slot_table import (
    build_live_action_rows,
    build_revision_audit_rows,
    carry_reason,
)
from intraday_slot_forecast import (
    forecast_unpredicted_slots,
    normalize_5m_ohlcv,
)
from horizon_serving import (
    ensure_close_stamped_5m,
    forecast_slots_with_horizon_bundle,
    load_horizon_bundle_from_drive,
)

# INDstocks credentials and API access are reserved for the singleton Cloud Run worker.
os.environ["INDSTOCKS_AUTH_MODE"] = "disabled"

from intraday_prediction_cycle import (
    DEFAULT_MAX_LOOKBACK_SLOTS as PREDICTION_CYCLE_LOOKBACK_SLOTS,
    LIVE_DELAYED,
    LIVE_STALE,
    NO_CYCLE_FOR_SESSION,
    SESSION_FINAL,
    classify_cycle_status,
    select_prediction_complete_cycles,
    slots_between,
)
from slot_window import (
    is_slot_lagging,
    resolve_intraday_display_session,
    session_slot_window,
)
from prediction_readiness import stored_prediction_is_ready as _stored_prediction_is_ready
from data_fetcher import (
    INDEX_TICKER_MAP,
    benchmark_for_symbol,
    get_corporate_announcements,
    get_historical,
    get_news,
    get_option_chain,
    market_is_open,
    news_for_symbol,
    stock_news_keywords,
    source_diagnostics,
    get_latest_price,
    fetch_yahoo_intraday_1m,
    fetch_live_intraday_1m,
)
from signals import (
    add_indicators,
    combined_signal,
    market_regime_score,
    news_metrics,
    technical_components,
    technical_score,
)
from backtest import backtest, holdout_backtest, random_baseline
from audit import AuditConfig, DEFAULT_AUDIT_UNIVERSE, run_universe_audit
from fo_analysis import summarize as fo_summarize
from triggers import announcement_to_news, event_risk_score, tag_news_items
from data_quality import online_source_check, source_provenance_table
from research_readiness import (
    STEP52_AUDIT, STEP52_JOINED_ROWS, STEP52_LAST_TEST_DATE, STEP52_PREDICTORS,
    STEP52_SYMBOLS, news_perception,
)
from dhan_client import DhanConfig, status as dhan_status
from dhan_download import download_symbol as dhan_download_symbol
from free_data import (
    CORE_SYMBOLS, discover_repo_symbols, download_equity_universe, download_fno_archive,
    scan_coverage, scan_quality, storage_summary, local_history_provider, ensure_dirs as ensure_data_dirs,
)
from selfdriving.sd_v2_runtime import (
    beta_delivery_predict,
    beta_status,
)
from selfdriving.stepwise_forecast import stepwise_horizon_path
from live_signal_guards import (
    latest_completed_bar_status,
    target_session_is_underway,
)

from prediction_validation import validate_ledger, rolling_7day_scorecard
from model_health import assess_delivery_health
from historical_replay import (
    historical_price, historical_benchmark, historical_news, historical_announcements,
    actual_outcome, replay_rule_delivery, _entry_exit_metrics,
)
from prediction_history_ui import render_delivery_forecast, render_prediction_history
from daily_ohlc_forecast import forecast_next_sessions, guard_daily_forecast_for_display
from delivery_7day_horizon_model import forecast_7day_ohlc
from rolling_daily_ohlc_audit import run_rolling_origin_audit
from nse_data_layer import (
    fetch_equity_history as nse_fetch_equity_history,
    fetch_intraday_1m_current as nse_fetch_intraday_1m_current,
    fetch_corporate_actions as nse_fetch_corporate_actions,
    fetch_nse_drive_bulk_symbol_history,
    fetch_nse_equity_universe,
    nse_equity_symbols,
    nse_last_diagnostic,
)
from persistent_store import (
    drive_status as persistent_drive_status,
    persist_1m_frame,
    scan_coverage as persistent_scan_coverage,
    storage_summary as persistent_storage_summary,
    sync_pending as persistent_sync_pending,
    load_persistent_1m,
)
from market_session_guard import (
    latest_completed_nse_session,
    nse_session_label,
    parse_reference_date,
)

from market_watchlist import (
    archive_news_articles,
    build_alias_map,
    build_stock_watchlist,
    extract_mentions,
    fetch_watchlist_articles,
    merge_recent_news,
    target_session_date as resolve_watch_target_session,
)


_CACHE_DATA_SUPPORTS_REFRESH_MODE = (
    "refresh_mode" in inspect.signature(st.cache_data).parameters
)
_BG_CACHE_KWARGS: dict[str, object] = (
    {"refresh_mode": "background"} if _CACHE_DATA_SUPPORTS_REFRESH_MODE else {}
)

_SNAPSHOT_QUOTE_COLUMNS: tuple[str, ...] = (
    "symbol",
    "instrument_code",
    "quote_status",
    "actual_observed_price",
    "quote_observed_at_utc",
    "quote_observed_at_ist",
)

_SNAPSHOT_PREDICTION_COLUMNS: tuple[str, ...] = (
    "symbol",
    "prediction_status",
    "signal",
    "probability_up_session_close",
    "probability_up_30m",
    "expected_return_session_close",
    "expected_return_30m",
    "horizon_minutes",
    "minutes_to_close",
    "target_timestamp",
    "target_ts",
    "snapshot_minute_ist",
    "decision_bar_ist",
    "decision_timestamp",
    "issued_at",
    "horizon",
    "horizon_min",
    "confidence",
    "data_readiness_score",
    "model_version",
    "model_target",
    "prediction_horizon",
    "forecast_target_timestamp_utc",
    "actual_market_value",
    "actual_observed_at_utc",
    "actual_quote_status",
    "actual_quote_age_seconds",
    "reference_price",
    "reference_price_source",
    "predicted_price_session_close",
    "predicted_price_session_close_calibrated",
    "source_snapshot_drive_path",
    "error",
)

_SLOT_PREDICTION_COLUMNS: tuple[str, ...] = (
    "symbol",
    "prediction_status",
    "signal",
    "probability_up_session_close",
    "probability_up_30m",
    "expected_return_session_close",
    "expected_return_30m",
    "horizon_minutes",
    "minutes_to_close",
    "target_timestamp",
    "target_ts",
    "snapshot_minute_ist",
    "decision_bar_ist",
    "decision_timestamp",
    "issued_at",
    "horizon",
    "horizon_min",
    "prediction_horizon",
    "model_target",
    "model_version",
    "data_readiness_score",
    "actual_market_value",
    "reference_price",
    "reference_price_source",
    "predicted_price_session_close",
    "predicted_price_session_close_calibrated",
)


_DRIVE_BYTES_LOCK = threading.Lock()
_DRIVE_BYTES_CACHE: OrderedDict[tuple[str, str], bytes] = OrderedDict()
_DRIVE_RETRYABLE_MARKERS = (
    "SSL",
    "RECORD_LAYER_FAILURE",
    "EOF",
    "RESET",
    "BROKEN PIPE",
    "CONNECTION ABORTED",
    "TIMEOUT",
    "TIMED OUT",
    "INCOMPLETEREAD",
)


@st.cache_resource(ttl=300)
def _drive_store_resource():
    from persistent_store import GoogleDriveStore

    return GoogleDriveStore()


def _drive_execute(fn):
    """Execute a Drive request with thread-local socket reset retry on TLS/socket errors."""
    store = _drive_store_resource()
    try:
        return fn(store)
    except Exception as exc:
        detail = f"{type(exc).__name__}: {exc}".upper()
        if any(marker in detail for marker in _DRIVE_RETRYABLE_MARKERS):
            if hasattr(store, "reset_thread_service"):
                store.reset_thread_service()
            return fn(store)
        raise


def _download_drive_bytes_raw(file_id: str, modified_time: str = "") -> bytes:
    """Thread-safe immutable Drive file byte cache without calling Streamlit inside workers."""
    key = (str(file_id), str(modified_time))
    with _DRIVE_BYTES_LOCK:
        cached = _DRIVE_BYTES_CACHE.get(key)
        if cached is not None:
            _DRIVE_BYTES_CACHE.move_to_end(key)
            return cached

    def _fetch(store) -> bytes:
        raw = store.service.files().get_media(fileId=file_id).execute()
        return raw.read() if hasattr(raw, "read") else bytes(raw)

    payload = _drive_execute(_fetch)
    with _DRIVE_BYTES_LOCK:
        _DRIVE_BYTES_CACHE[key] = payload
        _DRIVE_BYTES_CACHE.move_to_end(key)
        while len(_DRIVE_BYTES_CACHE) > 512:
            _DRIVE_BYTES_CACHE.popitem(last=False)
    return payload


@st.cache_data(ttl=120, max_entries=128, show_spinner=False, **_BG_CACHE_KWARGS)
def _cached_drive_folder_id(parts: tuple[str, ...]) -> str | None:
    def _resolve(store) -> str | None:
        parent = store.root_id
        for part in parts:
            hit = store._find_child(parent, part, "application/vnd.google-apps.folder")
            if not hit:
                return None
            parent = hit["id"]
        return parent

    return _drive_execute(_resolve)


@st.cache_data(ttl=45, max_entries=64, show_spinner=False, **_BG_CACHE_KWARGS)
def _cached_drive_children(parent_id: str, refresh_revision: int = 0) -> list[dict]:
    del refresh_revision

    def _list(store) -> list[dict]:
        items: list[dict] = []
        page_token = None
        while True:
            params = {
                "q": f"'{parent_id}' in parents and trashed = false",
                "spaces": "drive",
                "fields": "nextPageToken,files(id,name,mimeType,modifiedTime,size)",
                "pageSize": 1000,
                "includeItemsFromAllDrives": True,
                "supportsAllDrives": True,
            }
            if page_token:
                params["pageToken"] = page_token
            response = store.service.files().list(**params).execute()
            items.extend(response.get("files") or [])
            page_token = response.get("nextPageToken")
            if not page_token:
                return items

    return _drive_execute(_list)


@st.cache_data(ttl=1800, max_entries=512, show_spinner=False, **_BG_CACHE_KWARGS)
def _cached_drive_file_bytes(file_id: str, modified_time: str = "") -> bytes:
    """Download an immutable Drive file revision keyed by ``(file_id, modified_time)``."""
    return _download_drive_bytes_raw(file_id, modified_time)


@st.cache_data(ttl=1800, max_entries=512, show_spinner=False, **_BG_CACHE_KWARGS)
def _cached_drive_parquet_columns(
    file_id: str,
    modified_time: str = "",
    columns: tuple[str, ...] | None = None,
) -> pd.DataFrame:
    """Download & project required parquet columns once per ``(file_id, modified_time)``."""
    payload = _download_drive_bytes_raw(file_id, modified_time)
    if not payload:
        return pd.DataFrame()
    buf = io.BytesIO(payload)
    if columns:
        try:
            available = set(pq.read_schema(buf).names)
            selected = [col for col in columns if col in available]
            buf.seek(0)
            return pd.read_parquet(buf, columns=selected or None)
        except Exception:
            buf.seek(0)
    return pd.read_parquet(buf)


@st.cache_data(ttl=60, max_entries=32, show_spinner=False, **_BG_CACHE_KWARGS)
def _cached_local_ledger_history(
    path_str: str, cache_key: tuple[str, int, int]
) -> pd.DataFrame:
    """Load local JSONL/CSV ledger invalidated automatically on ``(mtime_ns, size)``."""
    del cache_key
    p = Path(path_str)
    if not p.is_file():
        return pd.DataFrame()
    return load_canonical_records(p, include_out_of_session=True)


def _load_active_local_prediction_history(symbol_root: str) -> pd.DataFrame:
    """Collect append-only local ledger predictions for the active session/symbol."""
    canon = str(symbol_root or "").strip().upper().replace(".NS", "").replace(".BO", "")
    if not canon:
        return pd.DataFrame()
    base = Path(__file__).resolve().parent / "data"
    candidates: list[Path] = []
    for sub in (
        base / "intraday_worker",
        base / "prediction_ledger",
    ):
        if sub.is_dir():
            for ext in ("*.jsonl", "*.csv"):
                for p in sorted(sub.glob(ext)):
                    if "validation" in p.name.lower() or "scorecard" in p.name.lower():
                        continue
                    candidates.append(p)
    frames: list[pd.DataFrame] = []
    for p in candidates[:12]:
        try:
            df = _cached_local_ledger_history(str(p), ledger_file_cache_key(p))
            if not df.empty and "symbol" in df.columns:
                sym_df = df.loc[df["symbol"].astype(str).str.upper().eq(canon)]
                if not sym_df.empty:
                    frames.append(sym_df)
        except Exception:
            continue
    if not frames:
        return pd.DataFrame()
    return dedupe_exact_prediction_identity(pd.concat(frames, ignore_index=True, sort=False))


@st.cache_data(ttl=300, max_entries=128, show_spinner=False, **_BG_CACHE_KWARGS)
def _cached_target_session_close(symbol_root: str, target_date_iso: str) -> pd.DataFrame:
    target_ts = pd.Timestamp(target_date_iso)
    return nse_fetch_equity_history(
        symbol_root,
        target_ts - pd.Timedelta(days=2),
        target_ts + pd.Timedelta(days=1),
        sync_drive=False,
    )


def _live_refresh_every(seconds: int, market_open: bool | None = None) -> str | None:
    """Return a fragment refresh interval only while the NSE cash market is open.

    Auto-refreshing a closed market only re-paints cached data, so fragments
    fall back to on-demand reruns outside trading hours.
    """
    if market_open is None:
        market_open = market_is_open()
    return f"{seconds}s" if market_open else None


def _count_ready_prediction_rows(view: pd.DataFrame) -> int:
    """Count rows that satisfy the shared prediction-readiness contract."""
    if view is None or not isinstance(view, pd.DataFrame) or view.empty:
        return 0
    try:
        return int(view.apply(_stored_prediction_is_ready, axis=1).sum())
    except Exception:
        return 0


def _prediction_status_counts(view: pd.DataFrame) -> dict[str, int]:
    """Per-status row counts for the selected cycle (e.g. WARMING_HISTORY)."""
    if view is None or not isinstance(view, pd.DataFrame) or view.empty:
        return {}
    if "prediction_status" not in view.columns:
        return {}
    counts = view["prediction_status"].astype(str).value_counts().to_dict()
    return {str(key): int(value) for key, value in counts.items()}


def _list_recent_drive_sessions(root_parts: tuple[str, ...], refresh_revision: int = 0, limit: int = 10) -> list[tuple[pd.Timestamp, str]]:
    """Find newest YYYY/MM/DD session folders on Drive with minimal API round trips."""
    base_id = _cached_drive_folder_id(root_parts)
    if not base_id:
        return []
    sessions: list[tuple[pd.Timestamp, str]] = []
    years = sorted(
        (
            f for f in _cached_drive_children(base_id, refresh_revision)
            if f.get("mimeType") == "application/vnd.google-apps.folder"
            and str(f.get("name") or "").isdigit()
            and len(str(f.get("name") or "")) == 4
        ),
        key=lambda f: str(f.get("name")),
        reverse=True,
    )
    for y_item in years[:2]:
        months = sorted(
            (
                f for f in _cached_drive_children(y_item["id"], refresh_revision)
                if f.get("mimeType") == "application/vnd.google-apps.folder"
                and str(f.get("name") or "").isdigit()
            ),
            key=lambda f: str(f.get("name")),
            reverse=True,
        )
        for m_item in months:
            days = sorted(
                (
                    f for f in _cached_drive_children(m_item["id"], refresh_revision)
                    if f.get("mimeType") == "application/vnd.google-apps.folder"
                    and str(f.get("name") or "").isdigit()
                ),
                key=lambda f: str(f.get("name")),
                reverse=True,
            )
            for d_item in days:
                try:
                    dt = pd.Timestamp(
                        f"{y_item['name']}-{int(m_item['name']):02d}-{int(d_item['name']):02d}"
                    )
                    sessions.append((dt, d_item["id"]))
                except Exception:
                    continue
                if len(sessions) >= limit:
                    return sessions
    return sessions


@st.cache_data(ttl=60, show_spinner=False, **_BG_CACHE_KWARGS)
def _cached_latest_all_nse_5m_snapshot(
    refresh_revision: int = 0,
    prefer_ready_cycles: bool = True,
) -> dict:
    """Read the newest durable five-minute quote snapshot and its matching predictions.

    When ``prefer_ready_cycles`` is true, the newest cycle that actually carries
    at least one ready prediction row is returned, falling back to the newest
    complete cycle when every cycle is still warming. This keeps the live desk
    from showing an empty prediction panel while a newer, warming-only cycle is
    selected purely because its prediction file exists.
    """
    try:
        drive = persistent_drive_status()
        if not drive.get("configured") or drive.get("reachable") is False:
            try:
                from local_capture import load_latest_local_capture

                local_payload = load_latest_local_capture()
                if local_payload is not None:
                    return local_payload
            except Exception:
                pass
            return {
                "status": "DRIVE_UNAVAILABLE",
                "reason": drive.get("reason") or "Google Drive is not configured or reachable.",
            }

        def normalize_symbols(frame: pd.DataFrame) -> pd.DataFrame:
            x = frame.copy()
            x["symbol"] = (
                x["symbol"].astype(str).str.strip().str.upper()
                .str.replace(".NS", "", regex=False)
                .str.replace(".BO", "", regex=False)
            )
            return x

        session_folders = _list_recent_drive_sessions(
            ("production_data", "all_universe_minute_snapshots"),
            refresh_revision=refresh_revision,
            limit=12,
        )
        for session_dt, quote_folder in session_folders:
            session = session_dt.date()
            quote_files = _cached_drive_children(quote_folder, refresh_revision)
            quote_by_name = {item.get("name"): item for item in quote_files}
            manifests = sorted(
                (
                    item for item in quote_files
                    if re.fullmatch(r"manifest_\d{8}_\d{4}\.json", str(item.get("name") or ""))
                ),
                key=lambda item: str(item.get("name") or ""),
                reverse=True,
            )
            if not manifests:
                continue
            prediction_folder = _cached_drive_folder_id((
                "production_data", "all_nse_minute_predictions",
                f"{session:%Y}", f"{session:%m}", f"{session:%d}",
            ))
            prediction_files = (
                {item.get("name"): item for item in _cached_drive_children(prediction_folder, refresh_revision)}
                if prediction_folder
                else {}
            )

            top_manifests = manifests[:PREDICTION_CYCLE_LOOKBACK_SLOTS]

            def _prefetch_manifest(item: dict) -> tuple[str, dict | None, str | None]:
                m_id = str(item.get("id") or "")
                m_mod = str(item.get("modifiedTime") or "")
                try:
                    cap_manifest = json.loads(_download_drive_bytes_raw(m_id, m_mod).decode("utf-8"))
                except Exception:
                    return ("", None, None)
                minute_key = str(item["name"])[9:22]
                pred_mf = prediction_files.get(f"manifest_{minute_key}.json")
                pred_status = None
                if pred_mf and pred_mf.get("id"):
                    try:
                        pred_status = json.loads(
                            _download_drive_bytes_raw(
                                str(pred_mf["id"]), str(pred_mf.get("modifiedTime") or "")
                            ).decode("utf-8")
                        ).get("status")
                    except Exception:
                        pred_status = None
                return (minute_key, cap_manifest, pred_status)

            manifest_results: list[tuple[dict, tuple[str, dict | None, str | None]]] = []
            if len(top_manifests) <= 2:
                for m_item in top_manifests:
                    manifest_results.append((m_item, _prefetch_manifest(m_item)))
            else:
                with ThreadPoolExecutor(max_workers=min(4, len(top_manifests))) as pool:
                    manifest_results = list(zip(top_manifests, pool.map(_prefetch_manifest, top_manifests)))

            candidates: list[dict] = []
            for _manifest_file, (minute_key, capture_manifest, prediction_manifest_status) in manifest_results:
                if not capture_manifest or not minute_key:
                    continue
                snapshot_path = str(
                    capture_manifest.get("snapshot_drive_path")
                    or capture_manifest.get("remote_snapshot_path")
                    or ""
                )
                snapshot_name = snapshot_path.rsplit("/", 1)[-1]
                snapshot_file = quote_by_name.get(snapshot_name)
                snapshot_stored = bool(
                    snapshot_file
                    and (
                        capture_manifest.get("snapshot_persisted") is True
                        or str(capture_manifest.get("status") or "").upper()
                        in {"STORED", "OK", "PARTIAL"}
                    )
                )
                if not snapshot_stored:
                    continue
                candidates.append({
                    "minute_key": minute_key,
                    "capture_manifest": capture_manifest,
                    "snapshot_file": snapshot_file,
                    "prediction_file": prediction_files.get(f"predictions_{minute_key}.parquet"),
                    "prediction_manifest_status": prediction_manifest_status,
                    "snapshot_stored": True,
                    "prediction_file_stored": (
                        f"predictions_{minute_key}.parquet" in prediction_files
                    ),
                })

            complete_cycles, skipped_prediction_minutes = select_prediction_complete_cycles(
                candidates, max_lookback_slots=PREDICTION_CYCLE_LOOKBACK_SLOTS
            )
            chosen_cycles = complete_cycles + [
                candidate for candidate in candidates if candidate not in complete_cycles
            ]
            fallback_payload: dict | None = None
            for candidate in chosen_cycles:
                capture_manifest = candidate["capture_manifest"]
                minute_key = candidate["minute_key"]
                snap_item = candidate["snapshot_file"]
                try:
                    quote_frame = _cached_drive_parquet_columns(
                        str(snap_item["id"]),
                        str(snap_item.get("modifiedTime") or ""),
                        _SNAPSHOT_QUOTE_COLUMNS,
                    )
                except Exception:
                    continue
                if quote_frame.empty or "symbol" not in quote_frame.columns:
                    continue
                quote_frame = normalize_symbols(quote_frame)

                cycle_minute = pd.to_datetime(
                    capture_manifest.get("cycle_minute_ist"), errors="coerce"
                )
                if pd.isna(cycle_minute):
                    cycle_minute = pd.to_datetime(
                        minute_key, format="%Y%m%d_%H%M", errors="coerce"
                    )

                prediction_manifest = {}
                prediction_frame = pd.DataFrame()
                prediction_file_stored = False
                prediction_manifest_file = prediction_files.get(f"manifest_{minute_key}.json")
                if prediction_manifest_file and prediction_manifest_file.get("id"):
                    try:
                        prediction_manifest = json.loads(
                            _cached_drive_file_bytes(
                                str(prediction_manifest_file["id"]),
                                str(prediction_manifest_file.get("modifiedTime") or ""),
                            ).decode("utf-8")
                        )
                    except Exception:
                        prediction_manifest = {}
                prediction_file = candidate["prediction_file"]
                if prediction_file and prediction_file.get("id"):
                    try:
                        prediction_frame = _cached_drive_parquet_columns(
                            str(prediction_file["id"]),
                            str(prediction_file.get("modifiedTime") or ""),
                            _SNAPSHOT_PREDICTION_COLUMNS,
                        )
                        prediction_file_stored = True
                    except Exception:
                        prediction_frame = pd.DataFrame()

                prediction_history = pd.DataFrame()
                if not prediction_frame.empty and "symbol" in prediction_frame.columns:
                    prediction_frame = normalize_symbols(prediction_frame)
                    prediction_history = dedupe_exact_prediction_identity(prediction_frame)
                    # For the point-in-time screener row per symbol, pick latest issued_at
                    # while preserving full composite prediction_history alongside it.
                    if "issued_at" in prediction_history.columns and not prediction_history.empty:
                        live_latest = prediction_history.sort_values(
                            ["symbol", "issued_at", "horizon_min"], kind="mergesort"
                        )
                        dedup_frame = live_latest.drop_duplicates("symbol", keep="last").copy()
                    else:
                        dedup_frame = prediction_frame.copy()
                    keep = [
                        column for column in _SNAPSHOT_PREDICTION_COLUMNS
                        if column in dedup_frame.columns
                    ]
                    prediction_frame = dedup_frame[keep].drop_duplicates("symbol", keep="last")
                    prediction_frame["_prediction_row_stored"] = True
                    view = quote_frame.merge(prediction_frame, on="symbol", how="left")
                else:
                    view = quote_frame.copy()
                    view["_prediction_row_stored"] = False

                if "_prediction_row_stored" not in view.columns:
                    view["_prediction_row_stored"] = False
                view["_prediction_row_stored"] = view["_prediction_row_stored"].fillna(False).astype(bool)
                if "quote_status" not in view:
                    view["quote_status"] = "UNKNOWN"
                view["quote_status"] = view["quote_status"].fillna("UNKNOWN").astype(str).str.upper()
                if "actual_observed_price" in view:
                    price = pd.to_numeric(view["actual_observed_price"], errors="coerce")
                else:
                    price = pd.Series(np.nan, index=view.index)
                instrument = view.get("instrument_code", pd.Series("", index=view.index)).fillna("").astype(str).str.strip()
                quote_time = pd.to_datetime(
                    view.get("quote_observed_at_utc", pd.Series(pd.NaT, index=view.index)),
                    errors="coerce", utc=True,
                )
                symbol_counts = view["symbol"].map(view["symbol"].value_counts())
                view["capture_complete"] = (
                    view["quote_status"].eq("PASS")
                    & instrument.ne("")
                    & price.gt(0)
                    & quote_time.notna()
                    & symbol_counts.eq(1)
                )
                view["snapshot_stored"] = True
                view["prediction_stored"] = view["_prediction_row_stored"]
                view["prediction_status"] = (
                    view.get("prediction_status", pd.Series("", index=view.index))
                    .fillna("PREDICTION_NOT_WRITTEN").astype(str)
                )
                view["prediction_snapshot_link_status"] = "NOT_PREDICTED"
                if "actual_market_value" in view and "actual_observed_at_utc" in view:
                    prediction_price = pd.to_numeric(view["actual_market_value"], errors="coerce")
                    quote_price = pd.to_numeric(view["actual_observed_price"], errors="coerce")
                    price_match = pd.Series(
                        np.isclose(
                            prediction_price.fillna(-1).to_numpy(dtype=float),
                            quote_price.fillna(-2).to_numpy(dtype=float),
                            rtol=1e-7,
                            atol=1e-4,
                        ),
                        index=view.index,
                    )
                    prediction_time = pd.to_datetime(
                        view["actual_observed_at_utc"], errors="coerce", utc=True
                    )
                    quote_time_utc = pd.to_datetime(
                        view.get("quote_observed_at_utc", pd.Series(pd.NaT, index=view.index)),
                        errors="coerce", utc=True,
                    )
                    time_match = (
                        prediction_time.notna()
                        & quote_time_utc.notna()
                        & (prediction_time - quote_time_utc).dt.total_seconds().abs().le(2.0)
                    )
                    linked = view["_prediction_row_stored"] & price_match & time_match
                    view.loc[view["_prediction_row_stored"], "prediction_snapshot_link_status"] = "MISMATCH_OR_UNVERIFIED"
                    view.loc[linked, "prediction_snapshot_link_status"] = "MATCHED_TO_SNAPSHOT_QUOTE"
                    if "reference_price_source" in view.columns:
                        chained = (
                            view["reference_price_source"].astype(str).str.upper()
                            .eq("PREVIOUS_PREDICTED_CLOSE")
                        )
                        view.loc[
                            chained & view["_prediction_row_stored"],
                            "prediction_snapshot_link_status",
                        ] = "CHAINED_REFERENCE_NO_CURRENT_QUOTE"
                if "quote_observed_at_ist" not in view:
                    view["quote_observed_at_ist"] = view.get("quote_observed_at_utc")
                view = view.sort_values(
                    ["capture_complete", "symbol"], ascending=[False, True]
                ).reset_index(drop=True)
                newest_candidate = candidates[0] if candidates else None
                ready_prediction_count = _count_ready_prediction_rows(view)
                payload = {
                    "status": "OK",
                    "cycle_minute_ist": capture_manifest.get("cycle_minute_ist") or str(cycle_minute),
                    "session_date": session.isoformat(),
                    "capture_manifest": capture_manifest,
                    "prediction_manifest": prediction_manifest,
                    "prediction_file_stored": prediction_file_stored,
                    "prediction_cycle_minute": minute_key,
                    "newest_snapshot_cycle_minute": (
                        (
                            newest_candidate["capture_manifest"].get("cycle_minute_ist")
                            or newest_candidate["minute_key"]
                        )
                        if newest_candidate
                        else minute_key
                    ),
                    "slots_behind": slots_between(
                        newest_candidate["minute_key"] if newest_candidate else minute_key,
                        minute_key,
                    ),
                    "missing_prediction_minutes": skipped_prediction_minutes,
                    "ready_prediction_count": ready_prediction_count,
                    "prediction_status_counts": _prediction_status_counts(view),
                    "selected_cycle_reason": (
                        "NEWEST_CYCLE_WITH_READY_PREDICTIONS"
                        if ready_prediction_count > 0
                        else "NO_READY_PREDICTIONS_IN_THIS_CYCLE"
                    ),
                    "rows": view,
                    "prediction_history": prediction_history,
                }
                if ready_prediction_count > 0 or not prefer_ready_cycles:
                    return payload
                if fallback_payload is None:
                    fallback_payload = payload
            if fallback_payload is not None:
                return fallback_payload

        return {
            "status": "NO_STORED_SNAPSHOT",
            "reason": "No persisted five-minute NSE quote snapshot was found in the last 22 calendar days.",
        }
    except Exception as exc:
        return {
            "status": "ERROR",
            "reason": f"{type(exc).__name__}: {str(exc)[:240]}",
        }




@st.cache_data(ttl=1800, show_spinner=False, **_BG_CACHE_KWARGS)
def _cached_drive_5m_parquet(remote_parts: tuple[str, ...]) -> pd.DataFrame:
    """Download and normalize one 5-minute OHLCV parquet from Google Drive."""
    try:
        parent = _cached_drive_folder_id(tuple(remote_parts[:-1]))
        if not parent:
            return pd.DataFrame()
        file_item = _drive_store_resource()._find_child(parent, remote_parts[-1])
        if not file_item:
            return pd.DataFrame()
        df = _cached_drive_parquet_columns(
            str(file_item["id"]),
            str(file_item.get("modifiedTime") or ""),
            None,
        )
        return normalize_5m_ohlcv(df)
    except Exception:
        return pd.DataFrame()


@st.cache_data(ttl=1800, show_spinner=False)
def _cached_symbol_5m_archive(canonical_symbol: str) -> pd.DataFrame:
    """Load 60-day historical 5-minute OHLCV archive for one symbol from Drive + history."""
    sym = str(canonical_symbol or "").strip().upper().replace(".NS", "").replace(".BO", "")
    if not sym:
        return pd.DataFrame()
    parts: list[pd.DataFrame] = []
    drive_df = _cached_drive_5m_parquet((
        "production_data",
        "nse_official",
        "intraday_seed",
        "olo_5m_archive",
        "symbols",
        f"symbol={sym}",
        f"{sym}.parquet",
    ))
    if not drive_df.empty:
        parts.append(drive_df)
    try:
        recent_df = ensure_close_stamped_5m(get_historical(f"{sym}.NS", period="60d", interval="5m"))
        if not recent_df.empty:
            parts.append(recent_df)
    except Exception:
        pass
    if not parts:
        return pd.DataFrame()
    combined = pd.concat(parts).sort_index()
    return combined.loc[~combined.index.duplicated(keep="last")].tail(60 * 78)


@st.cache_data(ttl=1800, show_spinner=False)
def _cached_nifty_5m_archive() -> pd.DataFrame:
    """Load 60-day historical 5-minute NIFTY 50 context from Drive or history."""
    parts: list[pd.DataFrame] = []
    drive_df = _cached_drive_5m_parquet((
        "production_data",
        "nse_official",
        "intraday_seed",
        "olo_5m_archive",
        "symbols",
        "symbol=__NIFTY50__",
        "nifty50_5m_merged_close_only.parquet",
    ))
    if not drive_df.empty:
        parts.append(drive_df)
    try:
        recent_df = ensure_close_stamped_5m(get_historical("^NSEI", period="60d", interval="5m"))
        if not recent_df.empty:
            parts.append(recent_df)
    except Exception:
        pass
    if not parts:
        return pd.DataFrame()
    combined = pd.concat(parts).sort_index()
    return combined.loc[~combined.index.duplicated(keep="last")].tail(60 * 78)


@st.cache_data(ttl=60, show_spinner=False)
def _cached_live_5m_recent(ticker: str, refresh_revision: int = 0) -> pd.DataFrame:
    """Fetch fresh 5-minute intraday bars (short 60s TTL) so today's bars stay current."""
    del refresh_revision
    try:
        return ensure_close_stamped_5m(
            get_historical(ticker, period="5d", interval="5m", force_refresh=True)
        )
    except Exception:
        return pd.DataFrame()


def _cached_symbol_5m_history(canonical_symbol: str, refresh_revision: int = 0) -> pd.DataFrame:
    """Combine cached 60-day 5m archive with fresh intraday 5m bars for one symbol."""
    sym = str(canonical_symbol or "").strip().upper().replace(".NS", "").replace(".BO", "")
    if not sym:
        return pd.DataFrame()
    parts: list[pd.DataFrame] = []
    archive_df = _cached_symbol_5m_archive(sym)
    if not archive_df.empty:
        parts.append(archive_df)
    live_df = _cached_live_5m_recent(f"{sym}.NS", refresh_revision)
    if not live_df.empty:
        parts.append(live_df)
    if not parts:
        return pd.DataFrame()
    combined = pd.concat(parts).sort_index()
    return combined.loc[~combined.index.duplicated(keep="last")].tail(60 * 78)


def _cached_nifty_5m_history(refresh_revision: int = 0) -> pd.DataFrame:
    """Combine cached NIFTY 50 5m archive with fresh intraday 5m bars."""
    parts: list[pd.DataFrame] = []
    archive_df = _cached_nifty_5m_archive()
    if not archive_df.empty:
        parts.append(archive_df)
    live_df = _cached_live_5m_recent("^NSEI", refresh_revision)
    if not live_df.empty:
        parts.append(live_df)
    if not parts:
        return pd.DataFrame()
    combined = pd.concat(parts).sort_index()
    return combined.loc[~combined.index.duplicated(keep="last")].tail(60 * 78)


@st.cache_data(ttl=300, show_spinner=False)
def _cached_horizon_champion_bundle(refresh_revision: int = 0) -> tuple[dict[str, Any] | None, dict[str, Any] | None, str]:
    """Load the promoted pooled multi-horizon v2 bundle from Drive when available."""
    del refresh_revision
    return load_horizon_bundle_from_drive()


@st.cache_data(ttl=1800, show_spinner=False, **_BG_CACHE_KWARGS)
def _cached_drive_raw_parquet(remote_parts: tuple[str, ...]) -> pd.DataFrame | None:
    """Best-effort download of an auxiliary parquet table (F&O or daily_context) from Drive."""
    try:
        parent = _cached_drive_folder_id(tuple(remote_parts[:-1]))
        if not parent:
            return None
        file_item = _drive_store_resource()._find_child(parent, remote_parts[-1])
        if not file_item:
            return None
        return _cached_drive_parquet_columns(
            str(file_item["id"]),
            str(file_item.get("modifiedTime") or ""),
            None,
        )
    except Exception:
        return None


@st.cache_data(ttl=900, show_spinner=False)
def _cached_v2_auxiliary_context() -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
    """Optional F&O + daily_context tables used by v2 horizon bundles."""
    ctx_df = _cached_drive_raw_parquet(("production_data", "nse_official", "context", "daily_context.parquet"))
    fno_df = None
    for name in (
        "fno_daily_features_2026.parquet",
        "fno_daily_features_2024_2026.parquet",
        "fno_daily_features_2025_2026.parquet",
    ):
        fno_df = _cached_drive_raw_parquet(("production_data", "nse_official", "fno", name))
        if fno_df is not None and not fno_df.empty:
            break
    return fno_df, ctx_df


@st.cache_data(ttl=60, show_spinner=False, **_BG_CACHE_KWARGS)
def _cached_all_nse_session_close_predictions(
    selected_symbol: str, refresh_revision: int = 0
) -> dict[str, Any]:
    """Return per-slot predictions and composite ``prediction_history`` for ``selected_symbol``.

    Uses per-file ``(file_id, modifiedTime)`` caching + Parquet column projection so
    switching symbols or reruns do not re-download Drive parquets, and preserves every
    issued ``(symbol, issued_at, horizon, target_ts)`` record in ``Asia/Kolkata``.
    """
    from forecast_identity import extract_prediction_history_from_slots

    drive = persistent_drive_status()
    if not drive.get("configured") or drive.get("reachable") is False:
        try:
            from local_capture import load_local_session_slots

            local_slots = load_local_session_slots(selected_symbol)
            if local_slots is not None:
                slot_hist = extract_prediction_history_from_slots(
                    local_slots.get("slots") or [], symbol=selected_symbol
                )
                local_ledger_hist = _load_active_local_prediction_history(selected_symbol)
                combined_hist = dedupe_exact_prediction_identity(
                    pd.concat([slot_hist, local_ledger_hist], ignore_index=True, sort=False)
                )
                local_slots["prediction_history"] = combined_hist
                return local_slots
        except Exception:
            pass
        return {
            "status": "DRIVE_UNAVAILABLE",
            "reason": drive.get("reason") or "Google Drive is not configured or reachable.",
        }

    def normalize_symbols(frame: pd.DataFrame) -> pd.DataFrame:
        x = frame.copy()
        x["symbol"] = (
            x["symbol"].astype(str).str.strip().str.upper()
            .str.replace(".NS", "", regex=False)
            .str.replace(".BO", "", regex=False)
        )
        return x

    now_ist = pd.Timestamp.now(tz="Asia/Kolkata")
    display_session = resolve_intraday_display_session(now_ist)

    if display_session.is_reset:
        return {
            "status": "PRE_OPEN_RESET",
            "session_date": None,
            "slots": [],
            "prediction_history": pd.DataFrame(),
            "reason": (
                "The intraday prediction table resets two hours before the "
                "next NSE open."
            ),
            "next_open": (
                display_session.next_open.isoformat()
                if display_session.next_open is not None
                else None
            ),
            "retention_until": (
                display_session.retention_until.isoformat()
                if display_session.retention_until is not None
                else None
            ),
        }

    session_date = display_session.session_date
    retained_after_close = bool(display_session.retained_after_close)

    window_start, window_end, current, close_ts = session_slot_window(
        now_ist, session_day=session_date
    )

    try:
        prediction_folder = _cached_drive_folder_id((
            "production_data", "all_nse_minute_predictions",
            f"{session_date:%Y}", f"{session_date:%m}", f"{session_date:%d}",
        ))
        prediction_files: dict[str, Any] = {}
        if prediction_folder:
            prediction_files = {
                item.get("name"): item for item in _cached_drive_children(prediction_folder, refresh_revision)
            }

        quote_folder = _cached_drive_folder_id((
            "production_data", "all_universe_minute_snapshots",
            f"{session_date:%Y}", f"{session_date:%m}", f"{session_date:%d}",
        ))
        quote_files: dict[str, Any] = {}
        if quote_folder:
            quote_files = {
                item.get("name"): item
                for item in _cached_drive_children(quote_folder, refresh_revision)
                if str(item.get("name") or "").startswith("snapshot_")
            }
    except Exception as exc:
        return {
            "status": "ERROR",
            "reason": f"{type(exc).__name__}: {str(exc)[:240]}",
        }

    canonical = str(selected_symbol or "").strip().upper()
    canonical = canonical.replace(".NS", "").replace(".BO", "")

    slot_times: list[pd.Timestamp] = []
    cur_slot = window_start
    while cur_slot <= window_end:
        slot_times.append(cur_slot)
        cur_slot += pd.Timedelta(minutes=5)

    # Pre-warm Drive raw byte cache concurrently across the window using isolated
    # per-thread TLS clients (no st.cache_* calls inside worker threads).
    fetch_jobs: list[tuple[str, dict[str, Any]]] = []
    for stime in slot_times:
        mkey = stime.strftime("%Y%m%d_%H%M")
        pf = prediction_files.get(f"predictions_{mkey}.parquet")
        mf = prediction_files.get(f"manifest_{mkey}.json")
        qf = quote_files.get(f"snapshot_{mkey}.parquet")
        if pf and pf.get("id"):
            fetch_jobs.append(("pred", pf))
            if mf and mf.get("id"):
                fetch_jobs.append(("manifest", mf))
        if qf and qf.get("id"):
            fetch_jobs.append(("quote", qf))

    if len(fetch_jobs) > 2:
        def _warm_drive_item(job: tuple[str, dict[str, Any]]) -> None:
            _kind, meta = job
            fid = str(meta["id"])
            mod = str(meta.get("modifiedTime") or "")
            try:
                _download_drive_bytes_raw(fid, mod)
            except Exception:
                pass

        with ThreadPoolExecutor(max_workers=6) as pool:
            list(pool.map(_warm_drive_item, fetch_jobs))

    slots: list[dict[str, Any]] = []
    for slot in slot_times:
        minute_key = slot.strftime("%Y%m%d_%H%M")
        prediction_file = prediction_files.get(f"predictions_{minute_key}.parquet")
        prediction_manifest_file = prediction_files.get(f"manifest_{minute_key}.json")
        quote_file = quote_files.get(f"snapshot_{minute_key}.parquet")

        manifest_status = None
        if prediction_file and prediction_manifest_file and prediction_manifest_file.get("id"):
            try:
                manifest_status = json.loads(
                    _cached_drive_file_bytes(
                        str(prediction_manifest_file["id"]),
                        str(prediction_manifest_file.get("modifiedTime") or ""),
                    ).decode("utf-8")
                ).get("status")
            except Exception:
                manifest_status = None

        row_data: dict[str, Any] | None = None
        file_stored = bool(prediction_file)
        if prediction_file and prediction_file.get("id"):
            try:
                frame = _cached_drive_parquet_columns(
                    str(prediction_file["id"]),
                    str(prediction_file.get("modifiedTime") or ""),
                    _SLOT_PREDICTION_COLUMNS,
                )
                if not frame.empty and "symbol" in frame.columns:
                    frame = normalize_symbols(frame)
                    sym_rows = frame.loc[frame["symbol"].eq(canonical)]
                    if not sym_rows.empty:
                        r = sym_rows.iloc[-1]
                        issued_val = normalize_ist_timestamp(
                            r.get("issued_at") or r.get("decision_timestamp") or r.get("snapshot_minute_ist") or slot
                        )
                        target_val = normalize_ist_timestamp(
                            r.get("target_ts") or r.get("target_timestamp") or close_ts
                        )
                        h_label, _ = parse_horizon_label(
                            r.get("horizon") or r.get("prediction_horizon") or r.get("model_target") or "session_close",
                            r.get("horizon_min") or r.get("horizon_minutes"),
                            issued_at=issued_val,
                            target_ts=target_val,
                        )
                        row_data = {
                            "symbol": str(r.get("symbol") or canonical),
                            "issued_at": issued_val.isoformat() if pd.notna(issued_val) else slot.isoformat(),
                            "horizon": h_label,
                            "target_ts": target_val.isoformat() if pd.notna(target_val) else close_ts.isoformat(),
                            "prediction_status": str(r.get("prediction_status") or ""),
                            "signal": str(r.get("signal") or "HOLD"),
                            "probability_up": pd.to_numeric(
                                r.get("probability_up_session_close")
                                if r.get("probability_up_session_close") is not None
                                else r.get("probability_up_30m"),
                                errors="coerce",
                            ),
                            "expected_return": pd.to_numeric(
                                r.get("expected_return_session_close")
                                if r.get("expected_return_session_close") is not None
                                else r.get("expected_return_30m"),
                                errors="coerce",
                            ),
                            "horizon_minutes": pd.to_numeric(
                                r.get("horizon_minutes"), errors="coerce"
                            ),
                            "minutes_to_close": pd.to_numeric(
                                r.get("minutes_to_close"), errors="coerce"
                            ),
                            "target_timestamp": str(r.get("target_timestamp") or target_val.isoformat()),
                            "model_version": str(r.get("model_version") or ""),
                            "data_readiness_score": r.get("data_readiness_score"),
                            "actual_market_value": pd.to_numeric(
                                r.get("actual_market_value"), errors="coerce"
                            ),
                            "reference_price": pd.to_numeric(
                                r.get("reference_price"), errors="coerce"
                            ),
                            "reference_price_source": str(
                                r.get("reference_price_source") or ""
                            ),
                            "predicted_price": pd.to_numeric(
                                r.get("predicted_price_session_close"),
                                errors="coerce",
                            ),
                        }
            except Exception:
                pass

        actual_price: float | None = None
        if quote_file and quote_file.get("id"):
            try:
                quote_frame = _cached_drive_parquet_columns(
                    str(quote_file["id"]),
                    str(quote_file.get("modifiedTime") or ""),
                    ("symbol", "actual_observed_price"),
                )
                if not quote_frame.empty and "symbol" in quote_frame.columns:
                    quote_frame = normalize_symbols(quote_frame)
                    sym_rows = quote_frame.loc[quote_frame["symbol"].eq(canonical)]
                    if not sym_rows.empty:
                        actual_price = pd.to_numeric(
                            sym_rows.iloc[-1].get("actual_observed_price"), errors="coerce"
                        )
            except Exception:
                actual_price = None

        slots.append({
            "slot_ist": slot.isoformat(),
            "minute_key": minute_key,
            "slot_label": slot.strftime("%H:%M IST"),
            "horizon_minutes": int((close_ts - slot).total_seconds() // 60),
            "is_upcoming": False if retained_after_close else bool(slot >= current),
            "is_lagging": (
                False if retained_after_close else is_slot_lagging(slot, current)
            ),
            "prediction": row_data,
            "actual_price": actual_price,
            "manifest_status": manifest_status,
            "prediction_file_stored": file_stored,
        })

    if retained_after_close:
        slot_hist = extract_prediction_history_from_slots(slots, symbol=canonical)
        local_ledger_hist = _load_active_local_prediction_history(canonical)
        combined_hist = dedupe_exact_prediction_identity(
            pd.concat([slot_hist, local_ledger_hist], ignore_index=True, sort=False)
        )
        return {
            "status": "OK",
            "session_date": session_date.isoformat(),
            "slots": slots,
            "total_slots": len(slots),
            "retained_after_close": True,
            "prediction_history": combined_hist,
            "next_open": (
                display_session.next_open.isoformat()
                if display_session.next_open is not None
                else None
            ),
            "retention_until": (
                display_session.retention_until.isoformat()
                if display_session.retention_until is not None
                else None
            ),
            "forecast_meta": {"status": "RETAINED_AFTER_CLOSE"},
        }

    forecast_meta: dict[str, Any] = {}
    try:
        symbol_5m = _cached_symbol_5m_history(canonical, refresh_revision=refresh_revision)
        nifty_5m = _cached_nifty_5m_history(refresh_revision=refresh_revision)
        champ_meta, horizon_bundle, hz_reason = _cached_horizon_champion_bundle(refresh_revision)
        if horizon_bundle is not None:
            fno_df, ctx_df = _cached_v2_auxiliary_context()
            forecast_meta = forecast_slots_with_horizon_bundle(
                horizon_bundle,
                symbol_5m,
                slots,
                champion_meta=champ_meta,
                symbol=canonical,
                market_df=nifty_5m if not nifty_5m.empty else None,
                fno_df=fno_df,
                ctx_df=ctx_df,
                now_ist=now_ist,
            )
        if forecast_meta.get("status") != "OK" or int(forecast_meta.get("forecast_count") or 0) == 0:
            hz_meta_reason = forecast_meta.get("reason")
            fallback_meta = forecast_unpredicted_slots(
                symbol_5m,
                slots,
                market_df=nifty_5m if not nifty_5m.empty else None,
                now_ist=now_ist,
            )
            if horizon_bundle is None:
                fallback_meta["horizon_bundle_reason"] = hz_reason
            elif hz_meta_reason:
                fallback_meta["horizon_bundle_reason"] = hz_meta_reason
            forecast_meta = fallback_meta
    except Exception as exc:
        forecast_meta = {"status": "ERROR", "reason": f"{type(exc).__name__}: {str(exc)[:180]}"}

    stored_slots = [item for item in slots if item.get("prediction")]
    latest_stored = stored_slots[-1] if stored_slots else None
    if latest_stored is not None:
        for item in slots:
            if (
                item["slot_ist"] > latest_stored["slot_ist"]
                and not item.get("prediction")
                and not item.get("forecast_prediction")
            ):
                item["carried_prediction"] = latest_stored["prediction"]
                item["carried_from_label"] = latest_stored["slot_label"]
                item["carried_reason"] = carry_reason(forecast_meta)

    slot_hist = extract_prediction_history_from_slots(slots, symbol=canonical)
    local_ledger_hist = _load_active_local_prediction_history(canonical)
    combined_hist = dedupe_exact_prediction_identity(
        pd.concat([slot_hist, local_ledger_hist], ignore_index=True, sort=False)
    )

    return {
        "status": "OK",
        "session_date": session_date.isoformat(),
        "slots": slots,
        "total_slots": len(slots),
        "retained_after_close": False,
        "prediction_history": combined_hist,
        "forecast_meta": forecast_meta,
    }


try:
    from indstocks_client import (
        configured as _indstocks_configured,
        historical_1m as _indstocks_historical_1m,
        latest_quote as _indstocks_latest_quote,
        historical_1m as _indstocks_test_history,
        profile as _indstocks_profile,
    )
except Exception:
    _indstocks_configured = _indstocks_historical_1m = None
    _indstocks_latest_quote = _indstocks_test_history = _indstocks_profile = None

st.set_page_config(
    page_title="Swing Trading" if INTRADAY_UI_PAUSED else "NSE Terminal · Live & Paper Trading",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="collapsed" if SWING_ONLY_UI else "expanded",
)
inject_terminal_theme_css()

if INTRADAY_UI_PAUSED:
    # Old widget values and pending links must not reopen a paused workspace.
    _primary_nav = "Live Desk"
    _show_research_tools = False
    st.session_state.pop("_pending_nav_target", None)
    _delivery_workspaces = ["Delivery · 7 sessions", "Stock Finder", "Market overview"]
    if SWING_ONLY_UI:
        _delivery_workspaces.insert(2, "Open forecast")
    if st.session_state.get("trading_workspace") not in _delivery_workspaces:
        st.session_state.pop("trading_workspace", None)
else:
    with st.sidebar:
        st.markdown(
            """
            <div style="padding:0.25rem 0 0.6rem;">
              <div style="font-size:0.72rem;letter-spacing:0.14em;text-transform:uppercase;color:#0f766e;font-weight:800;">NSE Cash Equity</div>
              <div style="font-size:1.25rem;font-weight:800;color:#0f172a;letter-spacing:-0.02em;">Trading Terminal</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        _pending_nav = st.session_state.pop("_pending_nav_target", None)
        if isinstance(_pending_nav, tuple) and len(_pending_nav) in (2, 3):
            _target_mode = _pending_nav[0]
            _target_root = _pending_nav[1]
            _target_ws = _pending_nav[2] if len(_pending_nav) == 3 else None
            st.session_state["terminal_primary_nav"] = _target_mode
            if _target_root:
                st.session_state["trading_selected_root"] = str(_target_root).strip().upper()
            if _target_ws:
                st.session_state["trading_workspace"] = _target_ws
        _primary_nav = st.segmented_control(
            "Terminal Mode",
            ["Live Desk", "Paper Trading", "Selection"],
            default="Live Desk",
            key="terminal_primary_nav",
            label_visibility="collapsed",
            width="stretch",
        )
        st.divider()
        _show_research_tools = st.toggle(
            "Research & Dev Tools",
            value=False,
            key="terminal_dev_mode",
        )

if _primary_nav == "Selection":
    from intraday_selection_ui import page

    page(_drive_store_resource)
    st.stop()

if _show_research_tools:
    interface_mode = "Research / Diagnostics"
elif _primary_nav == "Paper Trading":
    interface_mode = "Paper Trading"
else:
    interface_mode = "Live Test"

if interface_mode == "Research / Diagnostics":
    st.title("Research & Diagnostics")
    st.caption("Internal replay, data archive controls, and historical audits.")

INDEX_SYMBOLS = {"NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY"}

@st.cache_data(ttl=24 * 3600, show_spinner=False, **_BG_CACHE_KWARGS)
def _searchable_nse_universe() -> pd.DataFrame:
    """Load the official NSE securities list for symbol/company search."""
    frame = fetch_nse_equity_universe(force_refresh=False)
    if frame is None or frame.empty:
        return pd.DataFrame()
    x = frame.copy()
    x.columns = [str(col).strip() for col in x.columns]
    symbol_col = next(
        (col for col in x.columns if str(col).strip().upper() in {"SYMBOL", "CH_SYMBOL"}),
        None,
    )
    if symbol_col is None:
        return pd.DataFrame()
    company_col = next(
        (
            col for col in x.columns
            if str(col).strip().upper() in {
                "NAME OF COMPANY", "COMPANY NAME", "NAME", "COMPANYNAME"
            }
        ),
        None,
    )
    series_col = next(
        (col for col in x.columns if str(col).strip().upper() in {"SERIES", "CH_SERIES"}),
        None,
    )
    out = pd.DataFrame({
        "symbol": x[symbol_col].astype(str).str.strip().str.upper(),
        "company": (
            x[company_col].astype(str).str.strip()
            if company_col is not None
            else ""
        ),
    })
    if series_col is not None:
        series = x[series_col].astype(str).str.strip().str.upper()
        # Prefer ordinary equity listings in search results while retaining
        # other current NSE securities if the source does not expose SERIES.
        out["series"] = series
        eq = out[out["series"].eq("EQ")].copy()
        if not eq.empty:
            out = eq
    out = out[
        out["symbol"].ne("")
        & ~out["symbol"].isin({"NAN", "NONE", "SYMBOL"})
    ].drop_duplicates("symbol", keep="first")
    return out.sort_values(["company", "symbol"], na_position="last").reset_index(drop=True)


default_watchlist = ""


def normalize_symbol(value: str) -> str:
    """Normalize user input for Yahoo Finance. Bare Indian symbols default to NSE."""
    s = value.strip().upper()
    if not s:
        return s
    if s.startswith("^"):
        return s
    if s.endswith((".NS", ".BO")):
        return s
    return f"{s}.NS"


@st.cache_data(ttl=300, show_spinner=False)
def _pinned_roster_symbols() -> list[str]:
    """Return the owner-selected 500-symbol roster from backfill_universe.json."""
    try:
        from prediction_universe import authoritative_roster

        return authoritative_roster()
    except Exception:
        return []


@st.cache_data(ttl=300, max_entries=8, show_spinner=False)
def _cached_overview_news_archive(refresh_revision: int = 0) -> list[dict]:
    """Read existing stored news; no collector/model changes or paid API."""
    try:
        folder = _cached_drive_folder_id(("processed", "live_news"))
        if not folder:
            return []
        item = next((f for f in _cached_drive_children(folder, refresh_revision)
                     if f.get("name") == "website_news_articles_2026.parquet"), None)
        if not item:
            return []
        frame = _cached_drive_parquet_columns(
            item["id"], item.get("modifiedTime", ""),
            ("title", "url", "publisher", "source_domain", "summary", "published_at_utc"),
        )
        return archive_news_articles(frame)
    except Exception:
        return []


@st.cache_data(ttl=300, show_spinner=False, **_BG_CACHE_KWARGS)
def _today_stock_watchlist() -> dict:
    """Cache the internet-sourced, source-attributed daily watchlist for the 500 roster."""
    try:
        universe = _searchable_nse_universe()
        roster_set = set(_pinned_roster_symbols())
        if roster_set and isinstance(universe, pd.DataFrame) and not universe.empty and "symbol" in universe.columns:
            universe = universe.loc[
                universe["symbol"].astype(str).str.strip().str.upper().isin(roster_set)
            ].copy()
    except Exception:
        universe = pd.DataFrame()
    sources = fetch_watchlist_articles()
    archive = _cached_overview_news_archive()
    # The UI universe calls the name column "company"; the existing matcher expects
    # the official NSE header. Preserve company-name matches, not just tickers.
    universe = universe.rename(columns={"company": "NAME OF COMPANY"})
    sources["articles"] = merge_recent_news(sources.get("articles", []), archive, max_age_days=4, dedupe_titles=False)
    result = build_stock_watchlist(universe, sources, max_stocks=500, max_headlines=25)
    result["archive_count"] = len(archive)
    return result


@st.cache_data(ttl=600, show_spinner=False)
def _cached_symbol_news(symbol: str, company: str, refresh_revision: int = 0) -> list[dict]:
    """Fetch broad & local-portal news stories specifically mentioning the selected stock."""
    del refresh_revision
    try:
        from market_watchlist import fetch_symbol_news_articles

        return fetch_symbol_news_articles(symbol, company=company, max_items=60)
    except Exception:
        return []


if "watchlist_revision" not in st.session_state:
    st.session_state["watchlist_revision"] = 0
if "active_watchlist" not in st.session_state:
    st.session_state["active_watchlist"] = ""
# Clear the former built-in three-stock starter list from existing sessions.
if st.session_state.get("active_watchlist", "").strip().upper() == "BHARTIARTL.NS, RELIANCE.NS, SBIN.NS":
    st.session_state["active_watchlist"] = ""

_search_df = pd.DataFrame()
if interface_mode == "Research / Diagnostics":
    st.sidebar.subheader("Manual research universe")
    st.sidebar.caption("Live Test uses the automatically sourced daily watchlist. Manual symbols are only for research tools.")
    try:
        _search_df = _searchable_nse_universe()
    except Exception:
        _search_df = pd.DataFrame()

    if not _search_df.empty:
        search_text = st.sidebar.text_input(
            "Find NSE stock",
            key="nse_stock_search",
            placeholder="Company name or NSE symbol",
        ).strip().lower()
        search_results = _search_df
        if search_text:
            mask = (
                search_results["symbol"].str.lower().str.contains(search_text, regex=False, na=False)
                | search_results["company"].str.lower().str.contains(search_text, regex=False, na=False)
            )
            search_results = search_results.loc[mask].head(40)

        if not search_results.empty:
            options = [
                f"{row.symbol} — {row.company}" if row.company and row.company.lower() != "nan"
                else row.symbol
                for row in search_results.itertuples()
            ]
            selected_search = st.sidebar.selectbox("Matching stocks", options, key="nse_stock_search_result")
            selected_symbol = selected_search.split(" — ", 1)[0].strip().upper()
            if st.sidebar.button("Add to research symbols", width="stretch"):
                current = [
                    value.strip().upper()
                    for value in st.session_state.get("active_watchlist", "").split(",")
                    if value.strip()
                ]
                selected_ns = f"{selected_symbol}.NS"
                if selected_ns not in current:
                    current.append(selected_ns)
                st.session_state["active_watchlist"] = ", ".join(current)
                st.session_state["watchlist_input"] = st.session_state["active_watchlist"]
                st.session_state["watchlist_revision"] += 1
                st.rerun()

    with st.sidebar.form("watchlist_form", clear_on_submit=False, border=False):
        watchlist_input = st.text_area(
            "Research symbols (comma-separated)",
            st.session_state.get("active_watchlist", ""),
            key="watchlist_input",
            height=78,
            placeholder="Example: TCS, INFY, HDFCBANK",
        )
        analyze_watchlist = st.form_submit_button("Apply research symbols", width="stretch")

    if analyze_watchlist:
        cleaned = ", ".join(part.strip() for part in watchlist_input.split(",") if part.strip())
        st.session_state["active_watchlist"] = cleaned
        st.session_state["watchlist_revision"] += 1

raw_symbols = st.session_state.get("active_watchlist", "") if interface_mode == "Research / Diagnostics" else ""
symbols = [normalize_symbol(s) for s in raw_symbols.split(",") if s.strip()]


@st.cache_data(ttl=21600, show_spinner=False)
def _delivery_opening_stats(
    symbol: str,
    reference_date: str,
    reference_close: float,
    predicted_close: float = np.nan,
) -> dict:
    """Statistical next-session OHLC projection for display; never modifies the ML model."""
    try:
        end = pd.Timestamp(reference_date).date()
        start = end - pd.Timedelta(days=450)
        # Use the persistent official NSE CM-UDiFF archive first.
        # This keeps the OHLC projection fast and avoids a second burst of
        # hosted NSE HTTP requests.
        hist = fetch_nse_drive_bulk_symbol_history(
            symbol,
            max(start, end - pd.Timedelta(days=180)),
            end,
            max_calendar_days=180,
        )
        if hist is None or hist.empty:
            hist = get_historical(
                f"{symbol}.NS",
                period="450d",
                interval="1d",
                force_refresh=False,
            )
        if hist is None or hist.empty:
            hist = nse_fetch_equity_history(
                symbol,
                start,
                end,
                sync_drive=False,
            )
        if hist is None or hist.empty:
            return {"status": "NO_DATA"}

        x = hist.copy()
        if "date" not in x.columns:
            x["date"] = pd.to_datetime(x.index, errors="coerce")
        x.columns = [str(col).strip().lower() for col in x.columns]
        required = {"date", "open", "high", "low", "close"}
        if not required.issubset(x.columns):
            return {"status": "NO_DATA"}
        x["date"] = pd.to_datetime(x["date"], errors="coerce").dt.normalize()
        for col in ("open", "high", "low", "close"):
            x[col] = pd.to_numeric(x[col], errors="coerce")
        x = (
            x.dropna(subset=["date", "open", "high", "low", "close"])
             .sort_values("date")
             .drop_duplicates("date", keep="last")
        )
        if len(x) < 20:
            return {"status": "INSUFFICIENT_HISTORY"}

        x["prev_close"] = x["close"].shift(1)
        x["gap"] = x["open"] / x["prev_close"] - 1.0
        ref_ts = pd.Timestamp(reference_date)
        recent = x.loc[x["date"] < ref_ts].copy().tail(60)
        gaps = recent["gap"].dropna()
        if gaps.empty or not np.isfinite(reference_close):
            return {"status": "NO_DATA"}

        median_gap = float(gaps.median())
        mean_gap = float(gaps.mean())
        gap_std = float(gaps.std(ddof=1)) if len(gaps) >= 2 else np.nan
        expected_open = reference_close * (1.0 + median_gap)
        open_low = (
            reference_close * (1.0 + median_gap - gap_std)
            if np.isfinite(gap_std) else np.nan
        )
        open_high = (
            reference_close * (1.0 + median_gap + gap_std)
            if np.isfinite(gap_std) else np.nan
        )

        upper_base = recent[["open", "close"]].max(axis=1)
        lower_base = recent[["open", "close"]].min(axis=1)
        up_excursion = (
            recent["high"] / upper_base - 1.0
        ).replace([np.inf, -np.inf], np.nan).dropna()
        down_excursion = (
            1.0 - recent["low"] / lower_base
        ).replace([np.inf, -np.inf], np.nan).dropna()

        median_up_excursion = (
            float(up_excursion.median()) if not up_excursion.empty else np.nan
        )
        median_down_excursion = (
            float(down_excursion.median()) if not down_excursion.empty else np.nan
        )

        pc_num = pd.to_numeric(predicted_close, errors="coerce")
        pc = float(predicted_close) if np.isfinite(pc_num) else np.nan
        anchor_high = max(expected_open, pc) if np.isfinite(pc) else expected_open
        anchor_low = min(expected_open, pc) if np.isfinite(pc) else expected_open

        expected_high = (
            anchor_high * (1.0 + median_up_excursion)
            if np.isfinite(median_up_excursion) else np.nan
        )
        expected_low = (
            anchor_low * (1.0 - median_down_excursion)
            if np.isfinite(median_down_excursion) else np.nan
        )

        if np.isfinite(expected_high):
            expected_high = max(
                expected_high,
                expected_open,
                pc if np.isfinite(pc) else expected_open,
            )
        if np.isfinite(expected_low):
            expected_low = min(
                expected_low,
                expected_open,
                pc if np.isfinite(pc) else expected_open,
            )

        return {
            "status": "PASS",
            "samples": int(len(recent)),
            "median_gap": median_gap,
            "mean_gap": mean_gap,
            "gap_std": gap_std,
            "expected_open": float(expected_open),
            "open_low": float(open_low) if np.isfinite(open_low) else np.nan,
            "open_high": float(open_high) if np.isfinite(open_high) else np.nan,
            "expected_high": float(expected_high) if np.isfinite(expected_high) else np.nan,
            "expected_low": float(expected_low) if np.isfinite(expected_low) else np.nan,
            "method": "60-session median gap + empirical daily high/low excursion around model close",
        }
    except Exception as exc:
        return {"status": "ERROR", "error": f"{type(exc).__name__}: {exc}"}


@st.cache_data(ttl=30, show_spinner=False)
def _cached_nse_ltp(symbol: str):
    """Fresh official NSE quote snapshot for display only; never feeds the locked Delivery model."""
    try:
        return get_latest_price(symbol)
    except Exception:
        return None


def _intraday_price_envelope(price_df: pd.DataFrame, decision_ts, minutes: int = 30) -> pd.DataFrame:
    """Create a numeric realized-volatility envelope, not an invented ML price path."""
    if price_df is None or price_df.empty:
        return pd.DataFrame()

    x = price_df.copy()
    x.columns = [str(col).strip().lower() for col in x.columns]
    aliases = {"ltp": "close", "adj close": "close", "adj_close": "close", "vol": "volume"}
    x = x.rename(columns=aliases)
    for col in ("high", "low", "close"):
        if col not in x.columns:
            return pd.DataFrame()
        x[col] = pd.to_numeric(x[col], errors="coerce")
    x = x.dropna(subset=["high", "low", "close"])
    if x.empty:
        return pd.DataFrame()

    prev_close = x["close"].shift(1)
    tr = pd.concat(
        [
            x["high"] - x["low"],
            (x["high"] - prev_close).abs(),
            (x["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_1m = float(
        tr.ewm(alpha=1.0 / 14.0, adjust=False, min_periods=14).mean().iloc[-1]
    ) if len(tr) >= 14 else np.nan
    last_price = float(x["close"].iloc[-1])

    if not np.isfinite(atr_1m) or atr_1m <= 0 or not np.isfinite(last_price):
        return pd.DataFrame()

    ts = pd.Timestamp(decision_ts)
    if ts.tzinfo is None:
        ts = ts.tz_localize("Asia/Kolkata")
    else:
        ts = ts.tz_convert("Asia/Kolkata")

    rows = []
    for minute in range(1, minutes + 1):
        distance = atr_1m * np.sqrt(minute)
        rows.append({
            "minute_ahead": minute,
            "time_IST": (ts + pd.Timedelta(minutes=minute)).strftime("%H:%M"),
            "current_price_reference": last_price,
            "lower_price": max(0.0, last_price - distance),
            "upper_price": last_price + distance,
        })
    return pd.DataFrame(rows)


@st.cache_data(ttl=45, show_spinner=False)
def _cached_live_news() -> list[dict]:
    try:
        return tag_news_items(get_news())
    except Exception:
        return []



@st.cache_data(ttl=60, show_spinner=False)
def _cached_live_benchmark_summary(benchmark_symbol: str) -> dict:
    """Display-only live benchmark context; it does not alter the locked model."""
    try:
        frame = _cached_live_market_context(benchmark_symbol)
        if frame is None or frame.empty:
            return {"status": "NO_DATA"}
        x = frame.copy()
        x.columns = [str(col).strip().lower() for col in x.columns]
        if "close" not in x.columns:
            return {"status": "NO_DATA"}
        x["close"] = pd.to_numeric(x["close"], errors="coerce")
        x = x.dropna(subset=["close"])
        if x.empty:
            return {"status": "NO_DATA"}
        last = float(x["close"].iloc[-1])
        baseline = float(x["close"].iloc[max(0, len(x) - 31)])
        return {
            "status": "PASS",
            "last": last,
            "change_30m": last / baseline - 1.0 if baseline else np.nan,
            "benchmark": benchmark_symbol,
        }
    except Exception:
        return {"status": "ERROR"}

def _usable_ohlcv_bars(frame: pd.DataFrame | None) -> pd.DataFrame:
    """Keep only candles with finite, positive OHLC values before freshness checks."""
    from signals import normalize_ohlcv_frame

    try:
        normalized = normalize_ohlcv_frame(frame)
        if normalized is None or normalized.empty:
            return pd.DataFrame()
        required = ["Open", "High", "Low", "Close"]
        numeric = normalized.loc[:, required].apply(pd.to_numeric, errors="coerce")
        numeric = numeric.replace([np.inf, -np.inf], np.nan)
        valid = numeric.notna().all(axis=1) & numeric.gt(0).all(axis=1)
        return normalized.loc[valid].copy()
    except (KeyError, TypeError, ValueError):
        return pd.DataFrame()


@st.cache_data(ttl=30, show_spinner=False)
def _cached_live_market_context(benchmark_symbol: str) -> pd.DataFrame:
    """Fetch fresh intraday benchmark candles, with explicit source diagnostics.

    The old implementation swallowed every exception and returned an empty
    frame. For index tickers such as ^NSEI, the generic historical adapter may
    have no local archive and its first Yahoo chart path can return no candles.
    Try the primary path first, then yfinance directly; keep the freshness guard
    fail-closed if neither source yields completed current-session candles.
    """
    import json
    import time

    started = time.perf_counter()
    now = pd.Timestamp.now(tz="Asia/Kolkata")
    attempts: list[dict[str, object]] = []
    primary_frame = pd.DataFrame()

    def _freshness(frame: pd.DataFrame) -> dict:
        return latest_completed_bar_status(
            frame,
            now,
            bar_minutes=int(frame.attrs.get("bar_interval_minutes", 1)),
            max_age_seconds=5 * 60,
            require_current_session=True,
        )

    try:
        candidate = get_historical(
            benchmark_symbol,
            period="5d",
            interval="1m",
            force_refresh=True,
        )
        if candidate is not None:
            primary_frame = _usable_ohlcv_bars(candidate)
        state = _freshness(primary_frame)
        attempts.append({
            "source": "get_historical",
            "rows": int(len(primary_frame)),
            "status": state.get("status"),
            "reason": state.get("reason"),
            "latest_candle_ist": state.get("latest_candle_ist"),
        })
        if not primary_frame.empty and state.get("ok"):
            primary_frame.attrs["market_context_source"] = "get_historical"
            print("[MARKET_CONTEXT_FETCH] " + json.dumps({
                "benchmark": benchmark_symbol,
                "selected_source": "get_historical",
                "rows": int(len(primary_frame)),
                "freshness": state,
                "elapsed_seconds": round(time.perf_counter() - started, 4),
            }, default=str, sort_keys=True))
            return primary_frame
    except Exception as exc:
        attempts.append({
            "source": "get_historical",
            "status": "EXCEPTION",
            "error": f"{type(exc).__name__}: {exc}",
        })

    fallback_frame = pd.DataFrame()
    try:
        import yfinance as yf
        raw = yf.download(
            str(benchmark_symbol).strip(),
            period="1d",
            interval="1m",
            auto_adjust=False,
            progress=False,
            threads=False,
            timeout=10,
        )
        fallback_frame = _usable_ohlcv_bars(raw)
        state = _freshness(fallback_frame)
        attempts.append({
            "source": "yfinance_direct",
            "rows": int(len(fallback_frame)),
            "status": state.get("status"),
            "reason": state.get("reason"),
            "latest_candle_ist": state.get("latest_candle_ist"),
        })
        if not fallback_frame.empty and state.get("ok"):
            fallback_frame.attrs["market_context_source"] = "yfinance_direct"
            print("[MARKET_CONTEXT_FETCH] " + json.dumps({
                "benchmark": benchmark_symbol,
                "selected_source": "yfinance_direct",
                "rows": int(len(fallback_frame)),
                "freshness": state,
                "attempts": attempts,
                "elapsed_seconds": round(time.perf_counter() - started, 4),
            }, default=str, sort_keys=True))
            return fallback_frame
    except Exception as exc:
        attempts.append({
            "source": "yfinance_direct",
            "status": "EXCEPTION",
            "error": f"{type(exc).__name__}: {exc}",
        })

    # Preserve a stale primary frame when available so the UI can explain that
    # its timestamps are stale, rather than disguising it as a successful fetch.
    selected = primary_frame if not primary_frame.empty else fallback_frame
    selected_state = _freshness(selected)
    print("[MARKET_CONTEXT_FETCH] " + json.dumps({
        "benchmark": benchmark_symbol,
        "selected_source": (
            selected.attrs.get("market_context_source", "stale_or_unverified")
            if not selected.empty else "none"
        ),
        "rows": int(len(selected)),
        "freshness": selected_state,
        "attempts": attempts,
        "elapsed_seconds": round(time.perf_counter() - started, 4),
        "action": "fail_closed_no_fresh_benchmark_context",
    }, default=str, sort_keys=True))
    return selected



@st.cache_data(ttl=20, show_spinner=False)
def _live_5m_price_frame(symbol: str, force_refresh: bool = False) -> tuple[pd.DataFrame, str]:
    """Get live 1-minute bars with broker-first routing when INDstocks is configured."""
    root = str(symbol).replace(".NS", "").replace(".BO", "").upper()

    # Prefer the authenticated broker feed for live model input when configured.
    # The official NSE chart and persistent cache remain fallbacks if the broker
    # cannot authenticate or return usable candles.
    if _indstocks_configured is not None and _indstocks_historical_1m is not None:
        try:
            if _indstocks_configured():
                broker_frame = _indstocks_historical_1m(root, days=3)
                if broker_frame is not None and not broker_frame.empty:
                    persist_needed = True
                    try:
                        now = pd.Timestamp.now(tz="Asia/Kolkata")
                        existing = load_persistent_1m(
                            root,
                            start=(now - pd.Timedelta(days=3)),
                            end=now,
                        )
                        if existing is not None and not existing.empty:
                            existing_last = pd.Timestamp(existing.index.max())
                            broker_last = pd.Timestamp(broker_frame.index.max())
                            if existing_last.tzinfo is None:
                                existing_last = existing_last.tz_localize("Asia/Kolkata")
                            else:
                                existing_last = existing_last.tz_convert("Asia/Kolkata")
                            if broker_last.tzinfo is None:
                                broker_last = broker_last.tz_localize("Asia/Kolkata")
                            else:
                                broker_last = broker_last.tz_convert("Asia/Kolkata")
                            persist_needed = (
                                broker_last > existing_last + pd.Timedelta(seconds=30)
                                or len(broker_frame) > len(existing)
                            )
                    except Exception:
                        persist_needed = True
                    if persist_needed:
                        try:
                            persist_1m_frame(
                                root,
                                broker_frame,
                                source="INDstocks API live 1m",
                                sync_drive=True,
                            )
                        except Exception:
                            # A failed archive write must not discard good live model input.
                            pass
                    return broker_frame, "INDSTOCKS_API"
        except Exception:
            pass

    try:
        now = pd.Timestamp.now(tz="Asia/Kolkata")
        cached = load_persistent_1m(
            root,
            start=(now - pd.Timedelta(days=3)),
            end=now,
        )
        if cached is not None and not cached.empty:
            latest_cached = pd.Timestamp(cached.index.max())
            if latest_cached.tzinfo is None:
                latest_cached = latest_cached.tz_localize("Asia/Kolkata")
            else:
                latest_cached = latest_cached.tz_convert("Asia/Kolkata")
            # Only use the local cache as a live source when it is today's data
            # and is recent enough to represent the current session.
            age_minutes = (now - latest_cached).total_seconds() / 60.0
            if latest_cached.date() == now.date() and age_minutes <= 5.0:
                return cached, "PERSISTENT_LOCAL_CACHE"
    except Exception:
        pass

    try:
        frame = nse_fetch_intraday_1m_current(
            root,
            sync_drive=False,
            retries=1,
        )
        if frame is not None and not frame.empty:
            return frame, "NSE_OFFICIAL_CHART"
    except Exception:
        pass

    try:
        fallback, source = fetch_live_intraday_1m(root, days=3)
        if fallback is not None and not fallback.empty:
            # Persist authenticated broker candles when INDstocks is the
            # selected fallback, preserving daily partitions and Drive copies.
            if source == "INDSTOCKS_API":
                try:
                    persist_1m_frame(
                        root,
                        fallback,
                        source="INDstocks API historical 1m",
                        sync_drive=True,
                    )
                except Exception:
                    # Persistence failure must not invalidate a usable live frame.
                    pass
            return fallback, source
    except Exception:
        pass

    return pd.DataFrame(), "NO_LIVE_1M_DATA"
@st.cache_data(ttl=30, show_spinner=False)
def _cached_live_announcements(symbol: str) -> list[dict]:
    try:
        return get_corporate_announcements(symbol) or []
    except Exception:
        return []


@st.cache_data(ttl=20, show_spinner=False)
def _cached_live_option_chain(symbol: str):
    try:
        raw = get_option_chain(symbol, is_index=False)
        return fo_summarize(raw) if raw else {}
    except Exception:
        return {}


@st.cache_data(ttl=60, show_spinner=False)
def _cached_beta_status() -> dict:
    """Return the current Beta V2 training/manifest state for UI diagnostics."""
    return beta_status()


@st.cache_data(ttl=60, show_spinner=False)
def _cached_swing_v3_1_universe(refresh_rev: int, require_delivery_pct: bool = True) -> dict[str, Any]:
    """Cache published swing rankings and per-symbol predictions."""
    _ = refresh_rev
    from all_nse_delivery_model import predict_swing_v3_universe
    return predict_swing_v3_universe(as_of_date=pd.Timestamp.now(tz="Asia/Kolkata").date(),
                                     top_n=20, require_delivery_pct=True, published_only=True)


_SWING_RANK_SESSIONS = (1, 5, 7, 10)


def _swing_rank_movement(top_df: pd.DataFrame, session_date: str, horizon: int,
                        refresh_rev: int) -> dict[str, str]:
    """Compare current eligible ranks with the published Top 20 from N sessions earlier."""
    from all_nse_delivery_model import SWING_V3_1_DRIVE_DIR
    from nse_trading_calendar import previous_trading_day

    current = {}
    for row in top_df[["symbol", "eligible_rank"]].itertuples(index=False):
        try:
            if pd.notna(row.eligible_rank):
                current[str(row.symbol).upper()] = int(row.eligible_rank)
        except (TypeError, ValueError):
            continue
    if not current:
        return {}

    target = pd.Timestamp(session_date).date()
    for _ in range(horizon):
        target = previous_trading_day(target)
    archive_name = "LIVE_TOP20_SWING_PICKS_{}.csv".format(target.isoformat())
    folder = _cached_drive_folder_id(tuple(SWING_V3_1_DRIVE_DIR.split("/")))
    if not folder:
        return {}
    files = _cached_drive_children(folder, refresh_rev)
    archived = next((item for item in files if item.get("name") == archive_name), None)
    if not archived:
        return {}
    try:
        payload = _cached_drive_file_bytes(archived["id"], archived.get("modifiedTime", ""))
        prior_df = pd.read_csv(io.BytesIO(payload), usecols=["symbol", "eligible_rank"])
    except Exception:
        return {}

    prior = {}
    for row in prior_df.itertuples(index=False):
        try:
            if pd.notna(row.eligible_rank):
                prior[str(row.symbol).upper()] = int(row.eligible_rank)
        except (TypeError, ValueError):
            continue
    movement = {}
    for symbol, rank in current.items():
        if symbol not in prior:
            movement[symbol] = "NEW"
            continue
        change = prior[symbol] - rank
        movement[symbol] = "↑ {}".format(change) if change > 0 else "↓ {}".format(abs(change)) if change < 0 else "→ 0"
    return movement


def _swing_table_html(table: pd.DataFrame, pairs: list, details: list) -> str:
    """One disclosure per stock. The browser expands it without rerunning the dashboard."""
    style = """
    <style>
    .swing-picks {container-type:inline-size; font-variant-numeric:tabular-nums; font-size:.89rem}
    .swing-picks table {width:100%; table-layout:fixed; border-collapse:collapse; color:inherit}
    .swing-picks td, .swing-picks th {padding:0; border:0; text-align:left; font-size:inherit}
    .swing-picks .line {display:grid; grid-template-columns: minmax(16rem,2.2fr) repeat(4,minmax(0,1fr));
        align-items:center; gap:.5rem; padding:.48rem .65rem; overflow-wrap:anywhere}
    .swing-picks .line > span:not(:first-child) {text-align:right}
    .swing-picks .line small {display:block; font-size:.77rem; opacity:.82}
    .swing-picks .line em {display:none; font-style:normal; font-size:.75rem}
    .swing-picks summary {cursor:pointer; list-style:none; border-top:1px solid #94a3b842}
    .swing-picks summary::-webkit-details-marker {display:none}
    .swing-picks th, .swing-picks summary:hover, .swing-picks details[open] {background:#7997b515}
    .swing-picks summary:focus-visible {outline:2px solid #0d9488; outline-offset:-2px}
    .swing-picks summary b:before {content:"▸ "; color:#0d9488}
    .swing-picks details[open] summary b:before {content:"▾ "}
    .swing-picks .moves {display:flex; white-space:nowrap; gap:.4rem; font-size:.77rem}
    .swing-picks .moves strong {font-size:1.1em; font-weight:800}
    .swing-picks .moves strong span {font-size:1.6em; line-height:0; vertical-align:-.08em}
    .swing-picks .up {color:#159447}
    .swing-picks .down {color:#dc3843}
    .swing-picks .fields {display:grid; grid-template-columns:repeat(auto-fit,minmax(min(10rem,100%),1fr));
        gap:.65rem; padding:.6rem .85rem .9rem; overflow-wrap:anywhere}
    .swing-picks .fields span:last-child {grid-column:1/-1}
    .swing-picks .fields small {display:block; opacity:.76}
    @container (max-width: 44rem) {
        .swing-picks thead {display:none}
        .swing-picks .line {grid-template-columns:repeat(4,minmax(0,1fr))}
        .swing-picks .line > span:first-child {grid-column:1/-1; display:flex; flex-wrap:wrap; gap:.3rem 1rem}
        .swing-picks .line > span:not(:first-child) {text-align:left}
        .swing-picks .line em {display:inline; opacity:.8}
        .swing-picks .line small {opacity:1}
    }
    @container (max-width: 33rem) {
        .swing-picks .line {grid-template-columns:repeat(2,minmax(0,1fr))}
        .swing-picks .moves {flex-basis:100%}
    }
    @container (max-width: 18rem) {
        .swing-picks .moves {font-size:4.2cqi; gap:1cqi}
    }
    </style>
    """
    header = "".join(f"<span>{html.escape(first[1])}<small>{html.escape(second[1])}</small></span>"
                     for first, second in pairs)

    def value(row, field):
        key, _, fmt = field
        raw = row.get(key)
        if pd.isna(raw) or not str(raw).strip():
            return "—"
        return html.escape(fmt.format(raw))

    rows = []
    for row in table.to_dict("records"):
        moves = []
        for days in _SWING_RANK_SESSIONS:
            move = html.escape(row[f"rank_move_{days}d"])
            if move.startswith(("↑", "↓")):
                tone = "up" if move[0] == "↑" else "down"
                move = f'<strong class="{tone}"><span>{move[0]}</span>{move[1:]}</strong>'
            moves.append(f"<span>{days}D {move}</span>")
        stock = (f'<b>#{int(row["eligible_rank"])} {html.escape(str(row["symbol"]))}</b> '
                 f'<strong title="Opening price source">{html.escape(row["open_source_code"])}</strong>'
                 f'<span class="moves">{"".join(moves)}</span>')
        cells = "".join(
            f"<span><em>{html.escape(first[1])} </em>{value(row, first)}"
            f"<small><em>{html.escape(second[1])} </em>{value(row, second)}</small></span>"
            for first, second in pairs
        )
        fields = "".join(f"<span><small>{html.escape(field[1])}</small>{value(row, field)}</span>"
                         for field in details)
        rows.append(f'<tr><td colspan="5"><details><summary class="line"><span>{stock}</span>{cells}'
                    f'</summary><div class="fields">{fields}</div></details></td></tr>')
    return (style + '<div class="swing-picks"><table aria-label="Swing delivery predictions">'
            '<thead><tr><th colspan="5"><div class="line"><span>Stock · Source<small>Rank change</small></span>'
            f'{header}</div></th></tr></thead><tbody>{"".join(rows)}</tbody></table></div>')


def _render_swing_v3_1_panel(selected_root: str, refresh_rev: int) -> None:
    """Show the highest-ranked swing forecasts before the selected symbol's outlook."""
    from swing_v3_1_preopen_scoring import DEFAULT_TRADE_INR, swing_prediction_table
    from swing_v3_1_i import VERSION
    from swing_ui import (swing_model_label, swing_decision_label, swing_publication_label,
                          swing_allocation_label, swing_stock_allocation)

    st.markdown("#### Top 20 swing delivery predictions")
    try:
        res = _cached_swing_v3_1_universe(refresh_rev)
    except Exception as exc:
        st.caption(f"V3.1-I Guard unavailable: {type(exc).__name__}")
        return

    if res.get("status") != "READY":
        st.info(f"V3.1-I Guard · {res.get('reason', 'Awaiting today’s publication')}")
        return

    sym_key = str(selected_root).strip().upper().replace(".NS", "")
    sym_pred = (res.get("by_symbol") or {}).get(sym_key)
    session_dt = res.get("session_date") or "—"
    eligible_n = int(res.get("eligible_count") or 0)

    preliminary = res.get("publication_status") == "PRELIMINARY"
    adaptive = res.get("selection_version") == VERSION
    st.markdown(f"**{swing_model_label(res)}**")
    st.caption(f"{swing_publication_label(res)} · Data through {session_dt}")
    if adaptive:
        status = swing_decision_label(res)
        allocation = swing_allocation_label(res.get("top_picks"))
        st.caption(" · ".join(filter(None, (status, allocation))))
    else:
        st.caption(f"{eligible_n:,} eligible stocks")
    amount = st.session_state.get("swing_entry_value") or res.get("dhan_entry_inr") or DEFAULT_TRADE_INR
    top_df = res.get("top_picks")
    # Each field has a data key, display label and format shared by the row and its details.
    opening = (("live_open_price", "Open", "₹{:,.2f}"), ("live_gap_pct", "Gap", "{:+.2f}%"))
    checks = [
        ("close", "Previous close", "₹{:,.2f}"),
        ("live_open_provider", "Opening source", "{}"),
        ("gap_guard_status", "Gap check", "{}"),
        ("price_band_status", "EOD price bands", "{}"),
        ("news_guard_status", "News check", "{}"),
        ("brokerage_house", "Brokerage", "{}"),
        ("brokerage_action", "Call", "{}"),
        ("brokerage_target_price", "Broker target", "₹{:,.2f}"),
        ("brokerage_headline", "Headline", "{}"),
    ]
    suppressed = res.get("suppressed")
    if isinstance(suppressed, pd.DataFrame) and not suppressed.empty:
        with st.expander(f"{len(suppressed):,} suppressed stocks · View warnings"):
            st.caption("Eligible replacements fill the Top 20. Select an excluded stock for its checks.")
            symbol = st.selectbox("Suppressed stock", suppressed["symbol"].tolist(), key="swing_excluded")
            excluded = suppressed.loc[suppressed["symbol"].eq(symbol)].iloc[0]
            warnings = [("rank", "Original rank", "{}"), ("swing_filter_reason", "EOD filter", "{}"),
                        ("ret_1d_pct", "EOD move", "{:+.2f}%"), *opening, *checks]
            st.html("<div style='overflow-wrap:anywhere'>" + "<br>".join(
                f"{label} · {html.escape(fmt.format(excluded[key])) if pd.notna(excluded.get(key)) else '—'}"
                for key, label, fmt in warnings
            ) + "</div>")
    if isinstance(top_df, pd.DataFrame) and not top_df.empty:
        if not preliminary and top_df.gap_guard_status.eq("NO_LIVE_QUOTE").any():
            st.warning("Opening prices are missing for some stocks. Verify the session open before using these rows.")
        if top_df.news_guard_status.eq("NO_PIT_NEWS").any():
            st.warning("Point-in-time news unavailable for this window. The brokerage check is incomplete.")
        if top_df.price_band_status.eq("STALE_EOD").any():
            st.warning("STALE_EOD marks gaps of 2% or more. All 5D, 7D and 10D price bands still use the previous close.")
        mode = "Relative ranking"
        if res.get("outlook_status") in {"READY", "PARTIAL"}:
            view, fees = st.columns([2, 1])
            forecast_modes = ["5 sessions", "7 sessions", "10 sessions"]
            if not SWING_ONLY_UI:
                forecast_modes.append("Relative ranking")
            if st.session_state.get("swing_outlook_view") not in forecast_modes:
                st.session_state.pop("swing_outlook_view", None)
            mode = view.radio("Forecast", forecast_modes, horizontal=True, key="swing_outlook_view")
            amount = fees.number_input(
                "Dhan · Entry value per stock (₹)", min_value=1.0, value=float(amount),
                step=500.0, format="%.2f", key="swing_dhan_entry",
                help="Purchase turnover before charges. Changing it leaves all ranks and price estimates unchanged.",
            )
            st.session_state["swing_entry_value"] = amount
        else:
            st.info("Absolute estimates unavailable. The next successful pre-open history update will refresh them.")
        if adaptive:
            checks.extend([("i_sector", "Sector", "{}"), ("i_weight_pct", "Model weight", "{:.2f}%")])
        table = swing_prediction_table(top_df, session_dt, amount)
        for horizon in _SWING_RANK_SESSIONS:
            try:
                movement = _swing_rank_movement(top_df, session_dt, horizon, refresh_rev)
            except Exception:
                # A Drive listing failure must not hide the published picks.
                movement = {}
            values = table["symbol"].astype(str).str.upper().map(movement).astype("string").fillna("—")
            table["rank_move_{}d".format(horizon)] = values
            def movement_label(value, period=horizon):
                if value == "NEW" or value == "—":
                    return "{} {}D".format(value, period)
                direction, count = value.split(maxsplit=1)
                return "{}{}D {}".format(direction, period, count)
            table["rank_label_{}d".format(horizon)] = values.map(movement_label)
        table["stock_display"] = table["symbol"].astype(str) + "\n" + table[
            [f"rank_label_{days}d" for days in _SWING_RANK_SESSIONS]
        ].agg(" · ".join, axis=1)
        provider = top_df.get("live_open_provider", pd.Series(index=top_df.index, dtype=object))
        provider = provider.fillna("").astype(str).str.lower()
        table["open_source_code"] = np.select(
            [provider.str.contains("nse").to_numpy(dtype=bool),
             provider.str.contains("yahoo|yfinance").to_numpy(dtype=bool)],
            ["N", "Y"], default="—",
        )

        if mode == "Relative ranking":
            pairs = [
                opening,
                (("blend_score", "Score", "{:.4f}"), ("delivery_pct", "Delivery", "{:.2f}%")),
                *[((f"prob_beat_median_{d}d_pct", f"{d}D beat", "{:.2f}%"),
                   (f"pred_excess_{d}d_pp", f"{d}D excess (pp)", "{:+.2f}")) for d in (5, 10)],
            ]
            details = [("sigma_daily_pct", "Daily volatility", "{:.2f}%"),
                       ("ca_last_ex_date", "Last adjustment", "{}"), *checks]
            if SWING_ONLY_UI:
                pairs = [opening, (("close", "Prev close", "₹{:,.2f}"), ("delivery_pct", "Delivery", "{:.2f}%")),
                         (("price_p50_7d", "Median price", "₹{:,.2f}"), ("net_return_7d_pct", "Mean net", "{:+.2f}%")),
                         (("prob_net_profit_7d_pct", "P(profit)", "{:.1f}%"), ("net_p10_7d_pct", "Net P10", "{:+.2f}%"))]
                details = checks
        else:
            h = int(mode.split()[0])
            pairs = [
                opening,
                ((f"price_p50_{h}d", "Median price", "₹{:,.2f}"),
                 (f"gross_return_{h}d_pct", "Mean return", "{:+.2f}%")),
                ((f"net_return_{h}d_pct", "Mean net", "{:+.2f}%"),
                 (f"mean_pnl_inr_{h}d", "Mean net P&L", "₹{:,.2f}")),
                ((f"prob_net_profit_{h}d_pct", "P(profit)", "{:.1f}%"),
                 (f"net_p10_{h}d_pct", "Net P10", "{:+.2f}%")),
            ]
            details = [(f"price_p10_{h}d", "Price P10", "₹{:,.2f}"),
                       (f"price_p90_{h}d", "Price P90", "₹{:,.2f}"),
                       (f"mean_fees_inr_{h}d", "Mean fees", "₹{:,.2f}"),
                       *checks]
            if not SWING_ONLY_UI:
                details.insert(3, (f"dates_{h}d", "Sample dates", "{:.0f}"))
            if h == 10:
                st.caption("10-session estimates are less reliable; estimated profit probabilities may be too optimistic.")

        with st.popover("Sort & table key"):
            st.markdown("**N** = NSE · **Y** = Yahoo Finance · **—** = unavailable or unidentified. "
                        "Open a stock for the full source and checks.")
            st.write("1D compares with the previous NSE session. 5D, 7D and 10D compare with "
                     "the rank that many trading sessions ago. "
                     "↑ 3 means up three places, ↓ 3 means down three, → 0 means unchanged. "
                     "NEW means absent from that day's Top 20. A dash means no usable archive.")
            if adaptive:
                st.write("Market breadth: share of screened stocks above their 20-session average. "
                         "Below 40%, defensive mode G is used. Model weights are indicative, not orders.")
            sort_fields = {"Rank": "eligible_rank", "Symbol": "symbol"}
            sort_fields.update({label: key for pair in pairs for key, label, _ in pair})
            sort_fields.update({label: key for key, label, _ in details})
            sort_key = f"swing_sort_{mode}"
            if st.session_state.get(sort_key) not in sort_fields:
                st.session_state.pop(sort_key, None)
            sort_by = st.selectbox("Sort by", list(sort_fields), key=sort_key)
            descending = st.checkbox("Descending", key=f"swing_desc_{mode}")
        ordered = table.sort_values(sort_fields[sort_by], ascending=not descending, kind="stable")
        st.html(_swing_table_html(ordered, pairs, details))
        if mode != "Relative ranking":
            st.caption(f"Estimates: next open to the open {h} sessions later, after Dhan fees. "
                       "P(profit) is historical, not guaranteed; losses can exceed P10. Slippage is excluded.")
        elif not SWING_ONLY_UI:
            st.caption("Beat is the probability of beating the median stock return. Excess is in "
                       "percentage points (pp). A stock can beat the median and still lose value.")
        st.download_button(
            "Download all horizons and ranking", table.to_csv(index=False).encode("utf-8"),
            file_name=f"Swing_{'V3.1-I' if adaptive else 'V3.1'}_predictions_{session_dt}.csv", mime="text/csv",
        )
    else:
        st.info("No stocks meet the eligibility filters for this session.")

    if sym_pred:
        rank = sym_pred.get("eligible_rank")
        if SWING_ONLY_UI:
            st.markdown(f"#### {sym_key} · {'Rank #' + str(rank) if rank else 'Excluded'}")
        else:
            s1, s2, s3, s4 = st.columns(4)
            s1.metric(f"{sym_key} · Eligible rank", f"#{rank:,} / {eligible_n:,}" if rank else "Excluded")
            s2.metric("Blend score", f"{sym_pred['blend_score']:+.4f}")
            s3.metric("5D P(beat median) / Excess", f"{sym_pred['prob_up_5d']:.2%}", f"{sym_pred['pred_ret_5d_pct']:+.2f} pp")
            s4.metric("10D P(beat median) / Excess", f"{sym_pred['prob_up_10d']:.2%}", f"{sym_pred['pred_ret_10d_pct']:+.2f} pp")
        if sym_pred.get("ca_review"):
            st.warning("Excluded pending review of an unresolved corporate action.")
        elif sym_pred.get("ca_last_ex_date"):
            st.caption(f"Price and volume history adjusted for share changes through {sym_pred['ca_last_ex_date']}.")
        st.caption(f"Previous session · {session_dt}")
        e1, e2, e3, e4, e5 = st.columns(5)

        def _valid_metric(val: Any) -> float | None:
            if val is None or pd.isna(val):
                return None
            num = float(val)
            return num if np.isfinite(num) else None

        eod_open = _valid_metric(sym_pred.get("open"))
        eod_low = _valid_metric(sym_pred.get("low"))
        eod_close = _valid_metric(sym_pred.get("close"))
        eod_vol = _valid_metric(sym_pred.get("volume"))
        support_20d = None if sym_pred.get("ca_review") else _valid_metric(sym_pred.get("support_price_20d"))
        e1.metric("Open", f"₹{eod_open:,.2f}" if eod_open is not None else "—")
        e2.metric("Low", f"₹{eod_low:,.2f}" if eod_low is not None else "—")
        e3.metric("Close", f"₹{eod_close:,.2f}" if eod_close is not None else "—")
        e4.metric("Volume", f"{eod_vol:,.0f}" if eod_vol is not None else "—")
        support_delta = (
            f"{((support_20d / eod_close) - 1.0) * 100.0:+.2f}% vs close"
            if support_20d is not None and eod_close is not None and eod_close > 0
            else None
        )
        e5.metric("20D support", f"₹{support_20d:,.2f}" if support_20d is not None else "—", support_delta)
        st.markdown("##### 7-session price estimate")
        universe = res.get("universe")
        selected = (universe.loc[universe["symbol"].eq(sym_key)]
                    if isinstance(universe, pd.DataFrame) else pd.DataFrame())
        if selected.empty or sym_pred.get("ca_review"):
            st.info("Seven-session price estimate unavailable for this stock.")
        else:
            row = swing_prediction_table(selected, session_dt, amount).iloc[0]
            if adaptive:
                allocation = swing_stock_allocation(row.to_dict())
                if allocation:
                    st.caption(allocation)
            if row["price_band_status"] == "STALE_EOD":
                st.warning(f"Stale EOD bands · {row['live_gap_pct']:+.2f}% gap vs {session_dt} close.")
            target = row["price_p50_7d"]
            if pd.isna(target):
                st.info("Seven-session estimate unavailable: awaiting matching, completed historical outcomes.")
            else:
                change = 100.0 * (target / row["close"] - 1.0)
                c1, c2, c3, c4 = st.columns(4)
                c1.metric(f"Prev Close ({session_dt})", f"₹{row['close']:,.2f}")
                c2.metric("7D median exit price", f"₹{target:,.2f}", f"{change:+.2f}% vs close")
                c3.metric("Mean net return", f"{row['net_return_7d_pct']:+.2f}%",
                          f"₹{row['mean_pnl_inr_7d']:+,.2f}")
                c4.metric("P(net profit)", f"{row['prob_net_profit_7d_pct']:.1f}%")
                st.caption(
                    f"Historical exit price range (P10–P90): ₹{row['price_p10_7d']:,.2f}–₹{row['price_p90_7d']:,.2f} · "
                    f"Net downside P10: {row['net_p10_7d_pct']:+.2f}%."
                )
                st.caption(
                    f"Dhan fees included on ₹{amount:,.2f} per stock. Estimated exit after seven sessions; slippage excluded."
                )
    elif sym_key:
        st.caption(f"No swing prediction for {sym_key} in the {session_dt} snapshot.")


@st.cache_data(ttl=180, show_spinner=False)
def _cached_watch_delivery_prediction(symbol: str, refresh_revision: int) -> dict:
    """Delivery result for one internet-sourced stock; cache briefly between dashboard ticks."""
    try:
        result = dict(beta_delivery_predict(symbol, None, None, None))
        if str(result.get("prediction_status", "")).upper() == "PASS":
            now = pd.Timestamp.now(tz="Asia/Kolkata")
            expected_reference = latest_completed_nse_session(now.to_pydatetime())
            observed_reference = parse_reference_date(result.get("date"))
            if expected_reference is not None and observed_reference != expected_reference:
                result["prediction_status"] = "STALE"
                result["signal"] = "STALE"
                result["signal_reason"] = (
                    f"Reference snapshot {observed_reference or 'missing'}; "
                    f"expected latest completed NSE session {expected_reference}."
                )
            else:
                try:
                    from production_data_freshness_gate import HOLIDAYS as _delivery_holidays
                    known_delivery_holidays = set(_delivery_holidays)
                except Exception:
                    known_delivery_holidays = set()
                if target_session_is_underway(
                    result.get("target_session_date"),
                    now,
                    known_delivery_holidays,
                ):
                    # Preserve what the previous-close model actually forecast.
                    # The machine status remains IN_PROGRESS so clients cannot
                    # mistake it for a newly calculated intraday signal.
                    result["prior_close_forecast_signal"] = result.get("signal")
                    result["prior_close_probability_up"] = result.get("p")
                    result["target_session_underway"] = True
                    result["prediction_status"] = "IN_PROGRESS"
                    result["signal"] = "IN_PROGRESS"
                    result["signal_reason"] = (
                        "TARGET_SESSION_UNDERWAY: showing the prior-close Delivery forecast "
                        "for this active session. It is not recalculated from current-session "
                        "price action; use the separate intraday forecast for live decisions."
                    )
        return result
    except Exception as exc:
        return {
            "prediction_status": "ERROR",
            "signal": "UNAVAILABLE",
            "reason": f"{type(exc).__name__}: {exc}",
        }



@st.cache_data(ttl=3600, show_spinner=False)
def _cached_daily_ohlc_history(symbol: str, refresh_revision: int = 0, session_key=None) -> pd.DataFrame:
    """Load daily OHLCV history for one selected stock, never for the whole watchlist."""
    root = str(symbol).replace(".NS", "").replace(".BO", "").strip().upper()
    period = "450d"
    try:
        frame = get_historical(
            f"{root}.NS",
            period=period,
            interval="1d",
            force_refresh=bool(refresh_revision),
        )
        if frame is not None and not frame.empty and len(frame) >= 160:
            return frame
    except Exception:
        pass

    now = pd.Timestamp.now(tz="Asia/Kolkata")
    start = (now - pd.Timedelta(days=450)).date()
    end = now.date()
    try:
        frame = nse_fetch_equity_history(root, start, end, sync_drive=False)
        if frame is not None and not frame.empty:
            return frame
    except Exception:
        pass

    try:
        frame = fetch_nse_drive_bulk_symbol_history(
            root,
            start,
            end,
            max_calendar_days=240,
        )
        if frame is not None and not frame.empty:
            return frame
    except Exception:
        pass
    return pd.DataFrame()


@st.cache_data(ttl=300, show_spinner=False)
def _cached_daily_ohlc_batch(as_of, refresh_revision: int) -> pd.DataFrame:
    from daily_ohlc_batch import DRIVE_FOLDER, filename
    folder = _cached_drive_folder_id(tuple(DRIVE_FOLDER.split("/")))
    if not folder:
        return pd.DataFrame()
    match = next((item for item in _cached_drive_children(folder, refresh_revision)
                  if item["name"] == filename(str(as_of))), None)
    if not match:
        return pd.DataFrame()
    return _cached_drive_parquet_columns(match["id"], match.get("modifiedTime", ""))


@st.cache_data(ttl=300, show_spinner=False)
def _cached_open_forecast(symbol: str, refresh_revision: int, as_of) -> dict:
    from daily_ohlc_batch import read_symbol
    return read_symbol(_cached_daily_ohlc_batch(as_of, refresh_revision), symbol, str(as_of))


def _render_open_forecast(symbol: str, refresh_revision: int) -> None:
    if not symbol:
        return
    st.markdown(f"#### {symbol} · Daily OHLC outlook")
    horizon = st.segmented_control("Sessions", [7, 10], default=10, key="open_forecast_horizon", label_visibility="collapsed") or 10
    now = pd.Timestamp.now(tz="Asia/Kolkata")
    as_of = latest_completed_nse_session(now.to_pydatetime())
    try:
        publication = _cached_swing_v3_1_universe(refresh_revision)
        stock = (publication.get("by_symbol") or {}).get(symbol) or {}
        if stock.get("ca_review"):
            st.info("Daily prices withheld pending corporate action review.")
            return
        if stock and stock.get("eligible_rank") is None:
            st.caption("Not currently trade-eligible or opening quote unverified; these are independent EOD price estimates.")
        result = _cached_open_forecast(symbol, refresh_revision, as_of)
    except Exception as exc:
        st.warning(f"Daily OHLC forecast unavailable ({type(exc).__name__}). Try Refresh.")
        return

    # Recheck the clock even on cache hits. At 09:15 IST the guard removes
    # the first horizon and its date together, leaving horizons 2 through 11.
    guarded = guard_daily_forecast_for_display(
        result, expected_latest_session=as_of, now_ist=pd.Timestamp.now(tz="Asia/Kolkata"),
        target_sessions=_next_nse_session_dates(as_of, 11),
    )
    rows = guarded.get("forecasts", [])[:horizon]
    if guarded.get("status") != "CALCULATED" or len(rows) != horizon:
        st.info(guarded.get("reason") or "Daily estimates are unavailable. Await the GitHub batch, then Refresh.")
        return
    st.caption(f"Daily OHLC model · Precomputed on GitHub · Data through {as_of:%d %b %Y} · Independent of V3.1-I rankings")
    if any(row["validation_status"] == "LOW_VALIDATION_SKILL" for row in rows):
        st.caption("Some estimates did not beat the historical baseline. Use these prices as estimates only.")
    prices = pd.DataFrame(rows, columns=["open", "close", "high", "low"])
    prices.columns = ["Open", "Close", "High", "Low"]
    formats = {name: st.column_config.NumberColumn(format="₹%.2f") for name in prices}
    prices.insert(0, "Session", pd.to_datetime(guarded["target_sessions"][:horizon]).date)
    st.dataframe(prices, hide_index=True, width="stretch", height=395, column_config={
        "Session": st.column_config.DateColumn(format="ddd, DD MMM YYYY"), **formats,
    })


@st.cache_data(ttl=1800, show_spinner=False)
def _cached_7day_ohlc_forecast(symbol: str, refresh_revision: int = 0) -> dict:
    """Fit/evaluate the Delivery-only 7-session hybrid OHLC horizon model once per cache key."""
    frame = _cached_daily_ohlc_history(symbol, refresh_revision)
    root = str(symbol).replace(".NS", "").replace(".BO", "").strip().upper()
    market_frame = None
    try:
        benchmark = benchmark_for_symbol(symbol)
        if benchmark:
            market_frame = get_historical(
                benchmark,
                period="450d",
                interval="1d",
                force_refresh=bool(refresh_revision),
            )
    except Exception:
        market_frame = None

    bars_5m = None
    try:
        bars_5m = _cached_symbol_5m_history(root)
    except Exception:
        bars_5m = None

    fno_df = None
    ctx_df = None
    try:
        fno_df, ctx_df = _cached_v2_auxiliary_context()
    except Exception:
        fno_df, ctx_df = None, None

    d1_delivery = None
    try:
        d1_delivery = _cached_watch_delivery_prediction(symbol, refresh_revision)
    except Exception:
        d1_delivery = None

    try:
        return forecast_7day_ohlc(
            frame,
            n_sessions=7,
            symbol=root,
            market_frame=market_frame,
            bars_5m=bars_5m,
            context_frame=ctx_df,
            fno_frame=fno_df,
            delivery_prediction=d1_delivery,
        )
    except Exception:
        return forecast_next_sessions(frame, n_sessions=7)


@st.cache_data(ttl=1800, show_spinner=False)
def _cached_paper_trading_7day_forecast(symbol: str, refresh_revision: int = 0) -> dict:
    """Return the guarded seven-session OHLC forecast used by the Delivery paper book."""
    result = _cached_7day_ohlc_forecast(symbol, refresh_revision)
    now = pd.Timestamp.now(tz="Asia/Kolkata")
    as_of = result.get("as_of_date")
    candidate_dates = (
        _next_nse_session_dates(as_of, len(result.get("forecasts", []) or []) or 7)
        if as_of else []
    )
    return guard_daily_forecast_for_display(
        result,
        expected_latest_session=latest_completed_nse_session(now.to_pydatetime()),
        now_ist=now,
        target_sessions=candidate_dates,
    )


def _next_nse_session_dates(as_of_date, count: int = 7) -> list:
    """Return future weekdays excluding the project's known NSE holiday dates."""
    try:
        from production_data_freshness_gate import HOLIDAYS
        holidays = set()
        for item in HOLIDAYS:
            try:
                holidays.add(pd.Timestamp(item).date())
            except Exception:
                continue
    except Exception:
        holidays = set()

    cursor = pd.Timestamp(as_of_date).date()
    out = []
    while len(out) < count:
        cursor += pd.Timedelta(days=1)
        if cursor.weekday() < 5 and cursor not in holidays:
            out.append(cursor)
    return out


def _auto_watch_intraday(symbol: str) -> dict:
    """Use only fresh, completed one-minute candles for intraday watchlist forecasts."""
    now = pd.Timestamp.now(tz="Asia/Kolkata")
    try:
        raw, source = _live_5m_price_frame(symbol)
    except Exception as exc:
        return {"status": "ERROR", "reason": f"{type(exc).__name__}: {exc}"}
    if raw is None or raw.empty:
        return {"status": "NO_LIVE_DATA", "reason": "No live one-minute candles returned."}

    frame = raw.copy()
    try:
        idx = pd.DatetimeIndex(pd.to_datetime(frame.index, errors="coerce"))
        valid = ~idx.isna()
        frame = frame.loc[valid].copy()
        idx = idx[valid]
        idx = idx.tz_localize("Asia/Kolkata") if idx.tz is None else idx.tz_convert("Asia/Kolkata")
        frame.index = idx
        frame = frame.sort_index()
        frame = frame[~frame.index.duplicated(keep="last")]
    except Exception as exc:
        return {"status": "INVALID_TIMESTAMPS", "reason": f"{type(exc).__name__}: {exc}"}

    # Never call a delayed archive a live feed. A completed candle older than
    # five minutes is stale during regular trading hours and cannot issue a signal.
    duration = pd.Timedelta(minutes=int(raw.attrs.get("bar_interval_minutes", 1)))
    completed = frame.loc[frame.index + duration <= now].copy()
    if completed.empty:
        return {"status": "WAITING_FOR_BAR", "reason": "Waiting for first completed one-minute candle."}
    latest_ts = pd.Timestamp(completed.index[-1])
    age_seconds = max(0.0, (now - latest_ts).total_seconds())
    if age_seconds > 4 * 60 + duration.total_seconds():
        return {
            "status": "STALE",
            "reason": f"Latest candle is {age_seconds / 60:.1f} minutes old.",
            "latest_candle_ist": latest_ts.isoformat(),
            "source": source,
        }
    if len(completed) < 80:
        return {
            "status": "WARMING_UP",
            "reason": f"{len(completed)}/80 completed one-minute rows available.",
            "latest_candle_ist": latest_ts.isoformat(),
            "source": source,
        }

    root = symbol.replace(".NS", "").replace(".BO", "").upper()
    state_key = f"auto_watch_intraday::{root}"

    try:
        benchmark = benchmark_for_symbol(symbol)
        market_frame = _cached_live_market_context(benchmark)
        market_freshness = latest_completed_bar_status(
            market_frame,
            now,
            bar_minutes=int(market_frame.attrs.get("bar_interval_minutes", 1)),
            max_age_seconds=5 * 60,
            require_current_session=True,
        )
        if not market_freshness.get("ok"):
            return {
                "status": "STALE_MARKET_CONTEXT",
                "reason": (
                    f"{benchmark} benchmark context is not fresh enough: "
                    f"{market_freshness.get('reason', market_freshness.get('status'))}"
                ),
                "latest_candle_ist": latest_ts.isoformat(),
                "market_latest_candle_ist": market_freshness.get("latest_candle_ist"),
                "source": source,
            }

        market_latest_ts = market_freshness.get("latest_candle_ist")
        refresh_revision = int(st.session_state.get("watchlist_refresh_revision", 0))
        cached = st.session_state.get(state_key)
        if (
            isinstance(cached, dict)
            and cached.get("latest_candle_ist") == latest_ts.isoformat()
            and cached.get("market_latest_candle_ist") == market_latest_ts
            and cached.get("refresh_revision") == refresh_revision
        ):
            return cached

        row = _latest_stored_prediction_for_symbol(symbol)
        if row is None:
            out = {
                "status": "NO_STORED_PREDICTION",
                "reason": "No stored ALL-NSE session-close prediction is available for this symbol.",
                "latest_candle_ist": latest_ts.isoformat(),
                "market_latest_candle_ist": market_latest_ts,
                "source": source,
                "age_seconds": age_seconds,
                "refresh_revision": refresh_revision,
                "horizons": {},
                "session_close_prediction": None,
            }
        else:
            horizon_min = row.get("horizon_minutes")
            out = {
                "status": "OK" if _stored_prediction_is_ready(row) else "PREDICTION_NOT_READY",
                "reason": row.get("error") or "",
                "latest_candle_ist": latest_ts.isoformat(),
                "market_latest_candle_ist": market_latest_ts,
                "source": source,
                "age_seconds": age_seconds,
                "refresh_revision": refresh_revision,
                "horizons": {int(horizon_min): row} if horizon_min is not None else {},
                "session_close_prediction": row,
            }
        st.session_state[state_key] = out
        return out
    except Exception as exc:
        return {
            "status": "ERROR",
            "reason": f"{type(exc).__name__}: {exc}",
            "latest_candle_ist": latest_ts.isoformat(),
            "source": source,
        }


def _last_completed_nse_session(now_ist: Any) -> Any:
    """Return the most recent finished NSE session date for ``now_ist``.

    After the 15:30 IST close on a trading day the completed session is today;
    otherwise (pre-open, weekend, holiday) it is the previous trading day.
    """
    from production_data_freshness_gate import previous_trading_day

    now = pd.Timestamp(now_ist)
    today = now.date()
    try:
        from nse_trading_calendar import is_nse_trading_day
    except Exception:
        is_nse_trading_day = lambda value: value.weekday() < 5  # noqa: E731
    if is_nse_trading_day(today) and now.time() >= pd.Timestamp("15:30").time():
        return today
    return previous_trading_day(today)


def _latest_stored_prediction_for_symbol(symbol: str) -> dict[str, Any] | None:
    """Read the latest stored ALL-NSE session-close prediction for one symbol.

    Returns the raw Drive row dict, or None when the latest snapshot has no
    stored prediction row for that symbol.
    """
    try:
        snapshot = _cached_latest_all_nse_5m_snapshot()
    except Exception:
        return None
    if snapshot.get("status") != "OK":
        return None
    rows = snapshot.get("rows")
    if rows is None or getattr(rows, "empty", True):
        return None
    root = str(symbol).strip().upper().replace(".NS", "").replace(".BO", "")
    match = rows.loc[rows["symbol"].astype(str).str.upper() == root]
    if match.empty:
        return None
    if "_prediction_row_stored" in match.columns:
        match = match.loc[match["_prediction_row_stored"].astype(bool)]
    if match.empty:
        return None
    row = match.iloc[0].to_dict()
    row["_snapshot_cycle_minute_ist"] = snapshot.get("cycle_minute_ist")
    return row


@st.cache_data(ttl=20, show_spinner=False)
def _cached_paper_trading_snapshot(
    symbol: str,
    refresh_revision: int = 0,
    include_predictions: bool = True,
) -> dict:
    """Use the same broker-first current-session bars and freshness gates as Live Test."""
    root = str(symbol).strip().upper().replace(".NS", "").replace(".BO", "")
    canonical = f"{root}.NS"
    try:
        raw, source = _live_5m_price_frame(canonical)
        if raw is None or raw.empty:
            return {
                "symbol": root,
                "source": "Unavailable" if INTRADAY_UI_PAUSED else source,
                "price": None,
                "price_fresh": False,
                "price_freshness_status": "NO_LIVE_DATA",
                "price_freshness_reason": "No intraday bars returned by the repository market-data adapter.",
                "predictions": [],
                "prediction_ready": False,
            }

        frame = _usable_ohlcv_bars(raw)
        if frame.empty:
            reason = "The market-data source returned candles, but none contains finite, positive Open, High, Low and Close values."
            return {
                "symbol": root,
                "source": source,
                "price": None,
                "price_fresh": False,
                "price_freshness_status": "NO_USABLE_PRICE",
                "price_freshness_reason": reason,
                "predictions": [],
                "prediction_ready": False,
                "prediction_freshness_reason": reason,
            }
        index = pd.DatetimeIndex(pd.to_datetime(frame.index, errors="coerce"))
        valid = ~index.isna()
        frame = frame.loc[valid].copy()
        index = index[valid]
        index = index.tz_localize("Asia/Kolkata") if index.tz is None else index.tz_convert("Asia/Kolkata")
        frame.index = index
        frame = frame.sort_index()
        frame = frame[~frame.index.duplicated(keep="last")]
        now = pd.Timestamp.now(tz="Asia/Kolkata")
        bar_minutes = int(raw.attrs.get("bar_interval_minutes", 1))
        completed = frame.loc[frame.index + pd.Timedelta(minutes=bar_minutes) <= now].copy()
        if completed.empty:
            return {
                "symbol": root,
                "source": source,
                "price": None,
                "price_fresh": False,
                "price_freshness_status": "WAITING_FOR_COMPLETED_BAR",
                "price_freshness_reason": "No completed intraday bar is available yet.",
                "predictions": [],
                "prediction_ready": False,
            }

        latest = completed.iloc[-1]
        price = pd.to_numeric(pd.Series([latest.get("Close")]), errors="coerce").iloc[0]
        if pd.isna(price) or not np.isfinite(float(price)) or float(price) <= 0:
            price = None
        quote_timestamp = pd.Timestamp(completed.index[-1]).isoformat()
        price_guard = latest_completed_bar_status(
            completed,
            now,
            bar_minutes=bar_minutes,
            max_age_seconds=5 * 60,
            require_current_session=True,
        )
        if price is None:
            price_guard = {
                "ok": False,
                "status": "NO_USABLE_PRICE",
                "reason": "The latest usable stock candle has no finite, positive Close price.",
            }
        output = {
            "symbol": root,
            "source": str(source or "UNKNOWN"),
            "price": float(price) if price is not None else None,
            "quote_timestamp": quote_timestamp,
            "price_fresh": bool(price_guard.get("ok")) and price is not None,
            "price_freshness_status": str(price_guard.get("status") or "UNKNOWN"),
            "price_freshness_reason": str(price_guard.get("reason") or ""),
            "predictions": [],
            "prediction_ready": False,
        }

        # Keep the order quote independent from model eligibility. If the
        # bar feed is unavailable, use a separate quote adapter for display
        # and manual paper fills; do not pass that quote into model features.
        if price is None:
            quote_price = _finite_or_none(get_latest_price(canonical))
            if quote_price is not None and quote_price > 0:
                output["price"] = float(quote_price)
                output["quote_timestamp"] = pd.Timestamp.now(tz="Asia/Kolkata").isoformat()
                output["price_source"] = "NSE/BROKER/YAHOO_QUOTE_FALLBACK"
                output["price_fresh"] = False
                output["price_freshness_status"] = "QUOTE_ONLY_UNVERIFIED"
                output["price_freshness_reason"] = (
                    "A standalone quote was returned, but no fresh completed OHLC candle "
                    "is available for model inference."
                )
            else:
                output["price_source"] = "UNAVAILABLE"

        if not include_predictions:
            return output

        benchmark = benchmark_for_symbol(canonical)
        market_frame = _cached_live_market_context(benchmark)
        market_guard = latest_completed_bar_status(
            market_frame,
            now,
            bar_minutes=int(market_frame.attrs.get("bar_interval_minutes", 1)),
            max_age_seconds=5 * 60,
            require_current_session=True,
        )
        output["market_context_freshness_status"] = str(market_guard.get("status") or "UNKNOWN")
        output["prediction_freshness_reason"] = ""

        # The session-close prediction is a stored artifact from the ALL-NSE
        # capture. Reading it must not depend on local quote freshness and must
        # never trigger a second on-demand inference.
        row = _latest_stored_prediction_for_symbol(canonical)
        prediction_row = {}
        if row is not None:
            horizon_min = row.get("horizon_minutes")
            prediction_row = {
                "horizon_min": int(horizon_min) if horizon_min is not None else None,
                "signal": str(row.get("signal") or "HOLD"),
                "probability_up": row.get("probability_up_session_close"),
                "expected_return": row.get("expected_return_session_close"),
                "confidence": row.get("confidence"),
                "data_readiness_score": row.get("data_readiness_score"),
                "model_version": row.get("model_version"),
                "decision_timestamp": row.get("snapshot_minute_ist") or row.get("forecast_target_timestamp_utc"),
                "reason": row.get("error") or "",
                "prediction_status": row.get("prediction_status"),
                "model_target": row.get("model_target"),
                "model_serving_mode": row.get("model_serving_mode"),
                "prediction_horizon": row.get("prediction_horizon"),
                "minutes_to_close": row.get("minutes_to_close"),
                "target_timestamp": row.get("target_timestamp"),
                "snapshot_link_status": row.get("prediction_snapshot_link_status"),
            }
        cycle_age_seconds = None
        if row is not None:
            cycle_ts = pd.to_datetime(row.get("_snapshot_cycle_minute_ist"), errors="coerce")
            if pd.notna(cycle_ts):
                cycle_ts = (
                    cycle_ts.tz_localize("Asia/Kolkata")
                    if cycle_ts.tzinfo is None else cycle_ts.tz_convert("Asia/Kolkata")
                )
                cycle_age_seconds = max(0.0, (now - cycle_ts).total_seconds())

        stored_ready = _stored_prediction_is_ready(row)
        stale_cycle = cycle_age_seconds is not None and cycle_age_seconds > 12 * 60
        output["predictions"] = [prediction_row] if prediction_row else []
        output["prediction"] = prediction_row
        output["prediction_ready"] = bool(stored_ready and not stale_cycle)
        output["prediction_horizon_min"] = prediction_row.get("horizon_min")
        output["prediction_horizons_returned"] = ([prediction_row.get("horizon_min")] if prediction_row.get("horizon_min") is not None else [])
        output["prediction_cycle_age_seconds"] = cycle_age_seconds
        if not output["prediction_ready"]:
            status = str(prediction_row.get("prediction_status") or "").upper()
            if stale_cycle:
                reason = (
                    f"The stored prediction cycle is {cycle_age_seconds / 60:.1f} minutes old "
                    "(maximum 12 minutes)."
                )
            elif prediction_row:
                reason = prediction_row.get("reason") or (
                    f"Stored session-close prediction is not live-ready (status {status})."
                )
            else:
                reason = "No stored ALL-NSE session-close prediction is available for this symbol."
            output["prediction_freshness_reason"] = reason
        return output
    except Exception as exc:
        return {
            "symbol": root,
            "error": f"{type(exc).__name__}: {str(exc)[:240]}",
            "price": None,
            "price_fresh": False,
            "price_freshness_status": "ERROR",
            "price_freshness_reason": str(exc)[:240],
            "predictions": [],
            "prediction_ready": False,
        }


def _render_paper_desk():
    from paper_trading import render_paper_trading

    paper_symbols: list[str] | None = _pinned_roster_symbols() or None

    def _paper_intraday_chart_loader(sym: str, rev: int) -> pd.DataFrame:
        try:
            frame, _ = _live_5m_price_frame(sym, force_refresh=bool(rev))
            return frame if isinstance(frame, pd.DataFrame) else pd.DataFrame()
        except Exception:
            return pd.DataFrame()

    render_paper_trading(
        _cached_paper_trading_snapshot,
        delivery_prediction_loader=None if SWING_ONLY_UI else _cached_paper_trading_7day_forecast,
        swing_loader=_cached_swing_v3_1_universe if SWING_ONLY_UI else None,
        available_symbols=paper_symbols,
        intraday_chart_loader=_paper_intraday_chart_loader,
        daily_history_loader=_cached_daily_ohlc_history,
        intraday_slot_prediction_loader=_cached_all_nse_session_close_predictions,
        delivery_only=INTRADAY_UI_PAUSED,
    )


if interface_mode == "Paper Trading":
    _render_paper_desk()
    st.stop()


def _render_slot_predictions_table(slot_predictions: dict[str, Any], selected_symbol: str) -> None:
    """Render interactive slot trajectory chart and formatted 5-min session-close predictions."""
    render_slot_predictions_table(slot_predictions, selected_symbol)

def _render_slot_predictions_head(slot_predictions: dict[str, Any], selected_symbol: str) -> None:
    """Render the slower-moving slot section title, captions and chart."""
    render_slot_predictions_head(slot_predictions, selected_symbol)


def _render_slot_predictions_grid(slot_predictions: dict[str, Any], selected_symbol: str) -> None:
    """Render only the slot grid; safe for the 60-second auto-refresh."""
    render_slot_predictions_grid(slot_predictions, selected_symbol)


if interface_mode == "Live Test":
    now_ist = pd.Timestamp.now(tz="Asia/Kolkata")
    try:
        from production_data_freshness_gate import HOLIDAYS as _ui_holidays
        known_holidays = {pd.Timestamp(x).date() for x in _ui_holidays}
    except Exception:
        known_holidays = set()
    market_open = (
        now_ist.weekday() < 5
        and now_ist.date() not in known_holidays
        and pd.Timestamp("09:15").time() <= now_ist.time() < pd.Timestamp("15:30").time()
    )
    target_session = resolve_watch_target_session(now_ist.to_pydatetime(), known_holidays)
    status_dot_cls = "status-dot-live" if market_open else "status-dot-closed"
    status_label = "NSE LIVE" if market_open else "MARKET CLOSED"

    live_polling_paused = bool(st.session_state.get("desk_live_polling_paused", False))
    morning_window = (SWING_ONLY_UI and now_ist.weekday() < 5 and now_ist.date() not in known_holidays
                      and pd.Timestamp("08:00").time() <= now_ist.time() < pd.Timestamp("09:15").time())
    header_every = _live_refresh_every(30, (market_open or morning_window) and not live_polling_paused)

    @st.fragment(run_every=header_every, key="desk_status_header")
    def _render_desk_status():
        # Recompute the clock inside the fragment so a 30-second tick updates
        # only the header, not the sidebar, watchlist, or workspace panels.
        live_now = pd.Timestamp.now(tz="Asia/Kolkata")
        live_market_open = (live_now.weekday() < 5 and live_now.date() not in known_holidays
                            and pd.Timestamp("09:15").time() <= live_now.time() < pd.Timestamp("15:30").time())
        live_dot_cls = "status-dot-live" if live_market_open else "status-dot-closed"
        live_label = "NSE LIVE" if live_market_open else "MARKET CLOSED"
        if INTRADAY_UI_PAUSED:
            st.markdown(
                f"""
                <div class="trading-hero">
                  <div>
                    <div class="trading-eyebrow">NSE · Cash equities</div>
                    <div class="trading-title">Swing Trading</div>
                  </div>
                  <span class="hero-status-chip"><span class="{live_dot_cls}"></span>
                    {live_label} · {live_now.strftime('%d %b · %H:%M IST')}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
            return
        st.markdown(
            f"""
            <div class="trading-hero">
              <div>
                <div class="trading-eyebrow">NSE · Live Market Desk</div>
                <div class="trading-title">Indian Market <span style="color:#5eead4">Trading Desk</span></div>
                <div class="trading-subtitle">7-session Delivery OHLC outlook · 5-minute Intraday signals</div>
              </div>
              <div style="display:flex;gap:.55rem;align-items:center;flex-wrap:wrap;">
                <span class="hero-status-chip"><span class="{live_dot_cls}"></span>{live_label}</span>
                <span class="hero-status-chip">Next Session: {target_session.strftime('%d %b %Y')}</span>
                <span class="hero-status-chip">{live_now.strftime('%H:%M IST')}</span>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if INTRADAY_UI_PAUSED:
        # Explicit routes also exclude the auto-discovered Champion page and its URL.
        home = st.Page(_render_desk_status, title="Swing Trading", default=True)
        history = st.Page(render_prediction_history, title="Prediction history", url_path="delivery-history")
        paper = st.Page(st.fragment(_render_paper_desk), title="Paper trading", url_path="delivery-paper")
        pages = [
            home,
            *([] if SWING_ONLY_UI else [
                st.Page("pages/2_Delivery_Momentum_Basket.py", title="Momentum basket"),
            ]),
            *([] if SWING_ONLY_UI else [history]),
            paper,
        ]
        # Native top navigation moves into a sidebar on narrow screens.
        page = st.navigation(pages, position="hidden")
        with st.container(horizontal=True, gap="small"):
            for entry in pages:
                st.page_link(entry, label="History" if entry is history else entry.title)
        page.run()
        if page.url_path != home.url_path:
            st.stop()
    else:
        _render_desk_status()

    refresh_revision = int(st.session_state.get("trading_refresh_revision", 0))
    if INTRADAY_UI_PAUSED:
        workspace = st.segmented_control(
            "Workspace", _delivery_workspaces, default=_delivery_workspaces[0],
            format_func=lambda name: "Swing forecasts" if name == _delivery_workspaces[0] else name,
            key="trading_workspace", label_visibility="collapsed", width="stretch",
        ) or _delivery_workspaces[0]
        if workspace == "Stock Finder":
            if SWING_ONLY_UI:
                from stock_finder import render_swing_finder
                render_swing_finder(_cached_swing_v3_1_universe, refresh_revision)
            else:
                from stock_finder import render_delivery_finder
                render_delivery_finder(_drive_store_resource, refresh_revision)
            st.stop()
        active_workspace = workspace
    else:
        active_workspace = str(
            st.session_state.get("trading_workspace") or "Stock Finder"
        )
    pinned_roster = _pinned_roster_symbols()
    roster_set = set(pinned_roster)

    # Gate heavy RSS news scraping and full NSE CSV loading so Intraday and
    # 5-minute snapshot startup/reruns do zero HTTP watchlist network I/O unless
    # the user opens "Market overview" or no pinned roster is present.
    is_delivery_workspace = active_workspace in {"Delivery · 7 sessions", "Open forecast"}
    if SWING_ONLY_UI and is_delivery_workspace:
        watch_data = {"stocks": [], "sources": []}
        try:
            universe = _searchable_nse_universe()
        except Exception:
            universe = pd.DataFrame()
    elif active_workspace == "Market overview" or not pinned_roster:
        watch_data = _today_stock_watchlist()
        try:
            universe = _searchable_nse_universe()
        except Exception:
            universe = pd.DataFrame()
    elif is_delivery_workspace:
        watch_data = {"stocks": [], "sources": []}
        try:
            universe = _searchable_nse_universe()
        except Exception:
            universe = pd.DataFrame()
    else:
        watch_data = {"stocks": [], "sources": []}
        universe = pd.DataFrame()

    raw_stocks = watch_data.get("stocks", []) or []
    stocks = (
        [
            item
            for item in raw_stocks
            if str(item.get("symbol") or "").strip().upper().replace(".NS", "") in roster_set
        ]
        if roster_set
        else raw_stocks
    )
    sources = watch_data.get("sources", []) or []

    company_by_symbol: dict[str, str] = {}
    if universe is not None and not universe.empty:
        company_by_symbol = {
            str(row.symbol).strip().upper(): str(row.company).strip()
            for row in universe.itertuples(index=False)
            if str(getattr(row, "symbol", "")).strip()
            and (is_delivery_workspace or not roster_set or str(row.symbol).strip().upper() in roster_set)
        }
    watch_symbols: list[str] = []
    for stock in stocks:
        root = str(stock.get("symbol") or "").strip().upper().replace(".NS", "")
        if root and (is_delivery_workspace or not roster_set or root in roster_set) and root not in watch_symbols:
            watch_symbols.append(root)
    if is_delivery_workspace:
        ranked_symbols = []
        if SWING_ONLY_UI:
            try:
                published = _cached_swing_v3_1_universe(refresh_revision)
                if published.get("status") == "READY":
                    picks = published.get("top_picks")
                    if isinstance(picks, pd.DataFrame) and "symbol" in picks:
                        ranked_symbols = picks["symbol"].astype(str).tolist()
                    ranked_symbols.extend((published.get("by_symbol") or {}).keys())
            except Exception:
                pass
        all_symbols = list(dict.fromkeys(ranked_symbols + watch_symbols + pinned_roster + list(company_by_symbol))) or watch_symbols
    else:
        all_symbols = (
            list(dict.fromkeys(watch_symbols + pinned_roster))
            if pinned_roster
            else (list(dict.fromkeys(watch_symbols + list(company_by_symbol))) or watch_symbols)
        )

    def _stock_label(root: str) -> str:
        company = company_by_symbol.get(root, "")
        return f"{root} — {company}" if company and company.lower() != "nan" else root

    labels = [_stock_label(root) for root in all_symbols]
    stored_root = str(st.session_state.get("trading_selected_root", "")).strip().upper()
    if stored_root not in all_symbols:
        stored_root = ""
    default_root = (
        stored_root
        or (watch_symbols[0] if watch_symbols else (all_symbols[0] if all_symbols else ""))
    )
    default_label = _stock_label(default_root) if default_root in all_symbols else (labels[0] if labels else None)

    # Instrument/workspace navigation and the global Refresh stay outside the
    # fragments below: changing them is a deliberate full rerun that rebinds
    # every panel to the new symbol/revision. Routine updates only rerun the
    # affected fragment (see @st.fragment blocks below).
    sel_col, poll_col, ref_col = st.columns([2.9, 1.3, 1.1])
    with sel_col:
        if labels:
            selected_label = st.selectbox(
                "Instrument",
                labels,
                index=labels.index(default_label) if default_label in labels else 0,
                key="trading_stock_selector",
                label_visibility="collapsed",
            )
            selected_root = selected_label.split(" — ", 1)[0].strip().upper()
            st.session_state["trading_selected_root"] = selected_root
            selected_symbol = f"{selected_root}.NS"
        else:
            selected_root = ""
            selected_symbol = ""
            st.warning("NSE symbol list unavailable.")
    with poll_col:
        live_polling_on = st.toggle(
            "Auto-refresh" if INTRADAY_UI_PAUSED else "Live polling",
            value=not live_polling_paused,
            key="desk_live_polling_toggle",
            help="Pause or resume background auto-refresh polling across live fragments.",
        )
        st.session_state["desk_live_polling_paused"] = not live_polling_on
    with ref_col:
        if st.button("↻ Refresh", type="primary", use_container_width=True):
            st.session_state["trading_refresh_revision"] = (
                int(st.session_state.get("trading_refresh_revision", 0)) + 1
            )
            with _DRIVE_BYTES_LOCK:
                _DRIVE_BYTES_CACHE.clear()
            for cache_owner in (
                _today_stock_watchlist,
                _cached_overview_news_archive,
                _cached_symbol_news,
                _cached_live_announcements,
                _cached_drive_children,
                _cached_latest_all_nse_5m_snapshot,
                _cached_all_nse_session_close_predictions,
                _cached_watch_delivery_prediction,
                _cached_swing_v3_1_universe,
                _cached_daily_ohlc_history,
                _cached_daily_ohlc_batch,
                _cached_open_forecast,
                _cached_7day_ohlc_forecast,
                _live_5m_price_frame,
                _cached_live_market_context,
            ):
                try:
                    cache_owner.clear()
                except Exception:
                    pass
            st.rerun()

    if not INTRADAY_UI_PAUSED:
        workspace = st.segmented_control(
            "Workspace",
            ["Stock Finder", "Market overview", "5-minute NSE snapshots", "Delivery · 7 sessions", "Intraday · 5 minute"],
            default="Stock Finder",
            key="trading_workspace",
            label_visibility="collapsed",
            width="stretch",
        ) or "Stock Finder"

    poll_active = bool((market_open or morning_window) and live_polling_on)

    if not INTRADAY_UI_PAUSED and workspace == "Stock Finder":
        from stock_finder import render_stock_finder

        def _sf_refresh() -> None:
            st.session_state["trading_refresh_revision"] = (
                int(st.session_state.get("trading_refresh_revision", 0)) + 1
            )
            _cached_latest_all_nse_5m_snapshot.clear()
            st.rerun()

        def _sf_open_in_live_desk(symbol_root: str, target_workspace: str = "Intraday · 5 minute") -> None:
            st.session_state["_pending_nav_target"] = ("Live Desk", symbol_root, target_workspace)
            st.rerun()

        render_stock_finder(
            get_intraday_snapshot=_cached_latest_all_nse_5m_snapshot,
            get_drive_store=_drive_store_resource,
            pinned_roster=pinned_roster,
            refresh_revision=refresh_revision,
            on_refresh=_sf_refresh,
            on_open_in_live_desk=_sf_open_in_live_desk,
        )

    elif workspace == "Market overview":
        @st.fragment(run_every=_live_refresh_every(60, poll_active), key="desk_market_overview")
        def _render_market_overview_panel():
            from market_news_pit_collector import classify_financial_news

            # Fragment refreshes must read the current cached data instead of
            # capturing the old startup list until a full rerun.
            overview = _today_stock_watchlist()
            radar = [item for item in overview.get("stocks", [])
                     if not roster_set or item.get("symbol") in roster_set]
            ov_left, ov_right = st.columns([1.0, 1.6], gap="medium")
            with ov_left:
                st.markdown("#### Active stock radar")
                st.caption(f'{len(radar)} stocks with recent media coverage · Last 4 days')
                if radar:
                    if not SWING_ONLY_UI:
                        buzz_chart = build_watchlist_buzz_chart(radar)
                        if buzz_chart is not None:
                            st.altair_chart(buzz_chart, width="stretch")
                    watch_rows = [
                        {"Stock": item["symbol"], "Company": company_by_symbol.get(item["symbol"], "—"),
                         "Publishers": int(item.get("source_count", 0)),
                         "Mentions": int(item.get("mention_count", 0))}
                        for item in radar
                    ]
                    st.dataframe(pd.DataFrame(watch_rows), width="stretch", hide_index=True,
                                 height=min(420, 44 + 34 * len(watch_rows)))
                else:
                    st.info(overview.get("message") or "No broad radar matches yet.")
            with ov_right:
                st.markdown("#### Stock news & updates")
                news_scope = st.radio("News scope", ["Selected stock", "All monitored stocks"],
                                      horizontal=True, key="overview_news_scope", label_visibility="collapsed")
                period, category, limit_col = st.columns([1, 1.5, 1])
                all_roster = news_scope == "All monitored stocks"
                days = period.selectbox("Period", [1, 3, 4] if all_roster else [1, 3, 7, 14],
                                        index=2, format_func=lambda n: f"{n} day(s)",
                                        key="overview_news_days_all" if all_roster else "overview_news_days_stock")
                categories = {
                    "All": None, "Results": "EARNINGS_RESULTS", "Orders & contracts": "ORDER_CONTRACT",
                    "Brokerage": "RATING_BROKERAGE", "Corporate actions": "CORPORATE_ACTION",
                    "Regulatory & risk": "FRAUD_REGULATORY", "Financing": "FINANCING_CREDIT",
                    "Operations": "OPERATIONS_MANAGEMENT", "Other / market": "OTHER",
                }
                chosen_category = category.selectbox("Topic", list(categories), key="overview_news_topic")
                limit = limit_col.selectbox("Show", [20, 40, 60, 100], index=1, key="overview_news_limit")
                now = pd.Timestamp.now(tz="UTC")
                if news_scope == "Selected stock":
                    st.caption(f"{selected_root or 'No stock selected'} · {company_by_symbol.get(selected_root, '')}")
                    selected_watch = next((item for item in radar if item["symbol"] == selected_root), {})
                    aliases = build_alias_map(pd.DataFrame({
                        "SYMBOL": [selected_root], "NAME OF COMPANY": [company_by_symbol.get(selected_root, "")],
                    })) if selected_root else {}
                    archive = [
                        item for item in _cached_overview_news_archive(refresh_revision)
                        if selected_root and selected_root in extract_mentions(item.get("text", ""), aliases)
                    ]
                    direct = _cached_symbol_news(selected_root, company_by_symbol.get(selected_root, ""),
                                                 refresh_revision) if selected_root else []
                    headlines = merge_recent_news(selected_watch.get("headlines", []), direct, archive,
                                                  now=now.to_pydatetime(), max_age_days=days)
                else:
                    # Keep the same feed, but group matching stock symbols on each article.
                    watch_articles = {}
                    for item in radar:
                        for article in item.get("headlines", []):
                            url = article.get("url")
                            if not url:
                                continue
                            row = watch_articles.setdefault(url, {**article, "symbols": []})
                            if item["symbol"] not in row["symbols"]:
                                row["symbols"].append(item["symbol"])
                    headlines = merge_recent_news(list(watch_articles.values()),
                                                  now=now.to_pydatetime(), max_age_days=min(days, 4))
                    st.caption("Latest 4-day stock radar coverage across the monitored NSE roster.")
                labeled = []
                for article in headlines:
                    result = classify_financial_news(article.get("text") or article["title"])
                    topic = result.get("news_event_category", "GENERAL_MARKET")
                    label = next((name for name, code in categories.items() if code == topic), "Other / market")
                    if chosen_category == "All" or chosen_category == label:
                        labeled.append((article, label, result))
                st.caption(f"{len(labeled)} matching headlines · newest first · headline-derived topics, not trading signals")
                for article, label, result in labeled[:limit]:
                    title = html.escape(article["title"])
                    url = html.escape(article["url"], quote=True)
                    publisher = html.escape(str(article.get("publisher") or "News"))
                    stamp = pd.Timestamp(article["published_utc"]).tz_convert("Asia/Kolkata")
                    published = stamp.strftime("%d %b · %I:%M %p IST")
                    symbols = html.escape(", ".join(article.get("symbols", [])))
                    house = str(result.get("brokerage_house") or "")
                    action = str(result.get("brokerage_action") or "")
                    brokerage = f" · {html.escape(house)} · {html.escape(action.replace('_', ' '))}" if house else ""
                    stock_line = f" · {symbols}" if symbols else ""
                    st.markdown(
                        f'<div class="terminal-card" style="padding:.65rem .8rem;margin-bottom:.45rem;">'
                        f'<a href="{url}" target="_blank" rel="noopener noreferrer" style="color:inherit;font-weight:650;">{title}</a>'
                        f'<div class="terminal-sub">{publisher} · {published} · {html.escape(label)}{stock_line}{brokerage}</div></div>',
                        unsafe_allow_html=True,
                    )
                if not labeled:
                    st.info("No verified recent matching headlines for this selection. Try a longer period or all topics.")

                if selected_root and news_scope == "Selected stock":
                    filings = _cached_live_announcements(selected_root)
                    with st.expander(f"Official NSE announcements ({len(filings)})", expanded=bool(filings)):
                        for filing in filings[:20]:
                            subj = html.escape(str(filing.get("desc") or filing.get("attchmntText") or "Corporate filing")[:240])
                            dt_str = html.escape(str(filing.get("an_dt") or filing.get("exchdisstime") or ""))
                            attachment = str(filing.get("attchmntFile") or "")
                            link = (f'<a href="{html.escape(attachment, quote=True)}" target="_blank" rel="noopener noreferrer">Open filing</a>'
                                    if attachment.startswith(("https://", "http://")) else "")
                            st.markdown(
                                f'<div class="terminal-card" style="padding:.55rem .85rem;margin-bottom:.4rem;border-left:3px solid #0f766e;">'
                                f'<div style="font-weight:650;font-size:.88rem;">{subj}</div>'
                                f'<div class="terminal-sub">NSE Filing · {dt_str} {link}</div></div>',
                                unsafe_allow_html=True,
                            )
                        if not filings:
                            st.info("No current NSE announcements returned.")
            with st.expander("Publisher feed health", expanded=False):
                st.caption(f'{overview.get("archive_count", 0)} recent archived articles available; feed status below.')
                st.dataframe(pd.DataFrame(overview.get("sources", [])), width="stretch", hide_index=True)

        _render_market_overview_panel()

    elif not INTRADAY_UI_PAUSED and workspace == "5-minute NSE snapshots":
        # Keep the screener's live data body sectional: KPIs/breadth update on a
        # five-minute cadence, while the grid and its filters update every 60s.

        def _load_5m_snapshot():
            return _cached_latest_all_nse_5m_snapshot(
                refresh_revision, prefer_ready_cycles=False
            )

        def _roster_5m_rows(stored_view):
            rows_5m = stored_view["rows"].copy()
            if roster_set and "symbol" in rows_5m.columns:
                rows_5m = rows_5m.loc[
                    rows_5m["symbol"]
                    .astype(str)
                    .str.strip()
                    .str.upper()
                    .str.replace(".NS", "", regex=False)
                    .isin(roster_set)
                ].copy()
            return rows_5m

        @st.fragment(run_every=_live_refresh_every(300, poll_active), key="desk_5m_summary")
        def _render_5m_summary():
            stored_view = _load_5m_snapshot()
            if stored_view.get("status") != "OK":
                return
            rows_5m = _roster_5m_rows(stored_view)
            capture_manifest = stored_view.get("capture_manifest") or {}
            prediction_manifest = stored_view.get("prediction_manifest") or {}
            captured_count = int(rows_5m["capture_complete"].sum()) if "capture_complete" in rows_5m else 0
            sig_series = rows_5m["signal"].astype(str).str.upper() if "signal" in rows_5m else pd.Series(dtype=str)
            buy_count = int((sig_series == "BUY").sum())
            sell_count = int((sig_series == "SELL").sum())

            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Universe Scanned", f"{len(rows_5m):,}")
            k2.metric("Live Quotes", f"{captured_count:,}")
            k3.metric("BUY Signals", f"{buy_count:,}")
            k4.metric("SELL Signals", f"{sell_count:,}")

            breadth = build_market_breadth_chart(rows_5m)
            if breadth is not None:
                st.altair_chart(breadth, width="stretch")
            with st.expander("Technical slot & manifest metadata", expanded=False):
                st.json({"capture": capture_manifest, "prediction": prediction_manifest})

        @st.fragment(run_every=_live_refresh_every(60, poll_active), key="desk_5m_table")
        def _render_5m_table():
            h1, h2 = st.columns([4.2, 1.0])
            h1.markdown("#### Full-NSE 5-Minute Screener")
            if h2.button("↻ Refresh 5m", key="refresh_all_nse_5m", use_container_width=True):
                # A widget inside this fragment already triggers a fragment-only
                # rerun on click; clearing the cache here refreshes just the grid.
                _cached_drive_children.clear()
                _cached_latest_all_nse_5m_snapshot.clear()

            stored_view = _load_5m_snapshot()
            if stored_view.get("status") != "OK":
                st.info(stored_view.get("reason") or "No 5-minute persisted records available.")
                return
            rows_5m = _roster_5m_rows(stored_view)
            cycle_minute = str(stored_view.get("cycle_minute_ist") or "Unknown")
            st.caption(f"Slot: {cycle_minute} · Session: {stored_view.get('session_date')}")

            f1, f2 = st.columns([1.4, 2.2])
            search_symbol = f1.text_input("Filter ticker", key="all_nse_5m_symbol_filter", placeholder="e.g. RELIANCE, TCS").strip().upper()
            view_filter = f2.segmented_control(
                "Signal filter",
                ["All", "BUY", "SELL", "HOLD", "Flagged"],
                default="All",
                key="all_nse_5m_status_filter",
                label_visibility="collapsed",
                width="stretch",
            ) or "All"

            filtered = rows_5m.copy()
            if search_symbol:
                filtered = filtered.loc[filtered["symbol"].astype(str).str.upper().str.contains(search_symbol, regex=False)]
            prob_col = "probability_up_session_close" if "probability_up_session_close" in filtered else ("probability_up_30m" if "probability_up_30m" in filtered else None)
            exp_col = "expected_return_session_close" if "expected_return_session_close" in filtered else ("expected_return_30m" if "expected_return_30m" in filtered else None)
            if view_filter in {"BUY", "SELL", "HOLD"} and "signal" in filtered:
                filtered = filtered.loc[filtered["signal"].astype(str).str.upper() == view_filter]
            elif view_filter == "Flagged":
                has_pred = pd.to_numeric(filtered[prob_col], errors="coerce").notna() if prob_col else pd.Series(False, index=filtered.index)
                filtered = filtered.loc[~filtered["capture_complete"] | ~has_pred]

            norm_5m = normalize_prediction_frame(filtered) if not filtered.empty else pd.DataFrame()
            clean_df = pd.DataFrame({"Symbol": filtered["symbol"]})
            if not norm_5m.empty and "issued_at" in norm_5m and norm_5m["issued_at"].notna().any():
                clean_df["Issued At (IST)"] = norm_5m["issued_at"].dt.strftime("%Y-%m-%d %H:%M IST")
                clean_df["Horizon"] = norm_5m["horizon"]
                clean_df["Target (IST)"] = norm_5m["target_ts"].dt.strftime("%Y-%m-%d %H:%M IST")
            ltp_src = filtered["actual_market_value"] if "actual_market_value" in filtered else filtered.get("actual_observed_price")
            if ltp_src is not None:
                clean_df["LTP (₹)"] = pd.to_numeric(ltp_src, errors="coerce")
            if "signal" in filtered:
                clean_df["Signal"] = filtered["signal"]
            if prob_col:
                clean_df["P(up)"] = pd.to_numeric(filtered[prob_col], errors="coerce") * 100.0
            if exp_col:
                clean_df["Exp. Move (%)"] = pd.to_numeric(filtered[exp_col], errors="coerce") * 100.0
            if "data_readiness_score" in filtered:
                clean_df["Readiness (%)"] = pd.to_numeric(filtered["data_readiness_score"], errors="coerce") * 100.0
            if "prediction_status" in filtered:
                clean_df["Status"] = filtered["prediction_status"]
            if "model_version" in filtered:
                clean_df["Model"] = filtered["model_version"]
            if "Exp. Move (%)" in clean_df:
                clean_df = clean_df.sort_values("Exp. Move (%)", ascending=False, na_position="last")

            st.dataframe(
                clean_df,
                width="stretch",
                hide_index=True,
                height=540,
                column_config={
                    "LTP (₹)": st.column_config.NumberColumn(format="₹%.2f"),
                    "P(up)": st.column_config.ProgressColumn("P(up)", format="%.1f%%", min_value=0, max_value=100),
                    "Exp. Move (%)": st.column_config.NumberColumn(format="%+.2f%%"),
                    "Readiness (%)": st.column_config.ProgressColumn("Readiness", format="%.0f%%", min_value=0, max_value=100),
                },
            )

        _render_5m_summary()
        _render_5m_table()

    elif workspace == "Open forecast":
        @st.fragment(run_every=_live_refresh_every(300, poll_active), key="desk_daily_ohlc")
        def _render_daily_panel():
            _render_open_forecast(selected_root, refresh_revision)

        _render_daily_panel()

    elif workspace == "Delivery · 7 sessions":
        @st.fragment(run_every=_live_refresh_every(300, poll_active), key="desk_delivery_7day")
        def _render_delivery_7day_panel():
            _render_swing_v3_1_panel(selected_root, refresh_revision)
            if SWING_ONLY_UI or not selected_symbol:
                return

            with st.expander("Legacy OHLC research audit (not used for live forecasts)", expanded=False):
                st.caption("Independent rolling-origin research; does not affect the published swing rank or seven-session price estimate.")
                if st.button("Run rolling-origin OHLC audit", key=f"run_rolling_ohlc_audit::{selected_root}"):
                    with st.spinner(f"Running rolling-origin audit for {selected_root}..."):
                        try:
                            audit_history = _cached_daily_ohlc_history(selected_symbol, refresh_revision)
                            from cross_sectional_daily_ohlc_audit import load_daily_history
                            calendar_frame, calendar_source = load_daily_history("^NSEI", "900d")
                            if calendar_frame is None or calendar_frame.empty:
                                raise RuntimeError("Could not load NIFTY session calendar.")
                            calendar = pd.DatetimeIndex(calendar_frame.index).normalize().unique().sort_values()
                            audit_report, audit_predictions, audit_metrics = run_rolling_origin_audit(
                                audit_history, calendar, symbol=selected_root,
                                min_train_origins=160, step_sessions=5, max_origins=24,
                                min_evaluation_origins=10,
                            )
                            audit_report["calendar_source"] = calendar_source
                            st.session_state["rolling_ohlc_audit_result"] = {
                                "symbol": selected_root,
                                "report": audit_report,
                                "predictions": audit_predictions,
                                "metrics": audit_metrics,
                            }
                        except Exception as exc:
                            st.session_state["rolling_ohlc_audit_result"] = {
                                "symbol": selected_root,
                                "report": {"status": "AUDIT_ERROR", "reason": f"{type(exc).__name__}: {exc}"},
                                "predictions": pd.DataFrame(),
                                "metrics": pd.DataFrame(),
                            }

                audit_state = st.session_state.get("rolling_ohlc_audit_result", {})
                if isinstance(audit_state, dict) and audit_state.get("symbol") == selected_root:
                    rolling_report = audit_state.get("report", {}) or {}
                    rolling_predictions = audit_state.get("predictions", pd.DataFrame())
                    rolling_metrics = audit_state.get("metrics", pd.DataFrame())
                    if rolling_report.get("status") == "COMPLETE":
                        summary = rolling_report.get("aggregate_close_metric", {}) or {}
                        a1, a2, a3, a4 = st.columns(4)
                        a1.metric("Origins", str(rolling_report.get("rolling_origin_count", 0)))
                        a2.metric("Model MAE", f"{float(summary.get('coherent_mae_bps', float('nan'))):.1f} bps")
                        a3.metric("Baseline MAE", f"{float(summary.get('median_baseline_mae_bps', float('nan'))):.1f} bps")
                        a4.metric("Dir Accuracy", f"{float(summary.get('coherent_directional_accuracy_pct', float('nan'))):.1f}%")
                    elif rolling_report.get("status"):
                        st.warning(f"Audit status: {rolling_report.get('status')} — {rolling_report.get('reason', '')}")
                    if not rolling_metrics.empty:
                        st.dataframe(rolling_metrics, width="stretch", hide_index=True, height=280)
                    if not rolling_predictions.empty:
                        st.download_button(
                            "Download audit CSV",
                            data=rolling_predictions.to_csv(index=False).encode("utf-8"),
                            file_name=f"{selected_root.lower()}_rolling_ohlc_predictions.csv",
                            mime="text/csv",
                            key=f"download_rolling_ohlc_predictions::{selected_root}",
                        )

        _render_delivery_7day_panel()

    elif not INTRADAY_UI_PAUSED:
        if not selected_symbol:
            st.stop()
        top_l, top_r = st.columns([3.0, 1.2])
        top_l.markdown(f"#### {selected_root} · Intraday 5-Minute Desk")
        auto_refresh = top_r.toggle(
            "Auto-refresh table (60s)",
            value=True,
            key=f"intraday_auto_refresh::{selected_root or 'none'}",
        )

        intraday_poll = bool(poll_active and auto_refresh)
        summary_every = _live_refresh_every(300, intraday_poll)
        table_every = _live_refresh_every(60, intraday_poll)

        @st.fragment(run_every=summary_every, key="intraday_live_summary")
        def _render_intraday_live_summary():
            summary_now = pd.Timestamp.now(tz="Asia/Kolkata")
            snapshot = _cached_latest_all_nse_5m_snapshot(refresh_revision)
            if snapshot.get("status") != "OK":
                st.warning(str(snapshot.get("reason") or snapshot.get("status")))
                return
            rows = snapshot.get("rows")
            if not isinstance(rows, pd.DataFrame) or rows.empty:
                st.warning("Latest 5-minute snapshot has no symbol rows.")
                return
            symbol_rows = rows.loc[rows["symbol"].astype(str).str.upper().eq(selected_root.upper())]
            if symbol_rows.empty:
                st.info(f"{selected_root} is not in the latest 5-minute universe snapshot.")
                return

            row = symbol_rows.iloc[0]
            cycle_ts = pd.to_datetime(snapshot.get("cycle_minute_ist"), errors="coerce")
            if pd.isna(cycle_ts):
                st.warning("Prediction cycle timestamp missing.")
                return
            cycle_ts = cycle_ts.tz_localize("Asia/Kolkata") if cycle_ts.tzinfo is None else cycle_ts.tz_convert("Asia/Kolkata")
            slots_behind = int(snapshot.get("slots_behind") or 0)
            freshness = classify_cycle_status(
                summary_now, cycle_ts, slots_behind,
                _last_completed_nse_session(summary_now),
            )
            if freshness.status in {LIVE_STALE, NO_CYCLE_FOR_SESSION}:
                st.warning(f"Intraday pipeline status: {freshness.status.replace('_', ' ')}")
                return

            newest_cycle = str(snapshot.get("newest_snapshot_cycle_minute") or "")
            if slots_behind > 0:
                newest_label = newest_cycle[11:16] if len(newest_cycle) >= 16 else newest_cycle
                st.caption(
                    f"Showing the {cycle_ts:%H:%M} cycle — {slots_behind} slot(s) behind "
                    f"the newest {newest_label or 'stored'} snapshot while newer slots "
                    "finish warming/draining."
                )
            if int(snapshot.get("ready_prediction_count") or 0) == 0:
                status_counts = snapshot.get("prediction_status_counts") or {}
                detail = ", ".join(f"{k}: {v}" for k, v in status_counts.items())
                st.caption(
                    "No ready prediction rows in this cycle yet"
                    + (f" ({detail})" if detail else "")
                    + ". The first predictions normally appear after the model warmup (~09:35 IST)."
                )

            signal = str(row.get("signal") or "HOLD").upper()
            probability = pd.to_numeric(
                row.get("probability_up_session_close") if row.get("probability_up_session_close") is not None else row.get("probability_up_30m"),
                errors="coerce",
            )
            expected_return = pd.to_numeric(
                row.get("expected_return_session_close") if row.get("expected_return_session_close") is not None else row.get("expected_return_30m"),
                errors="coerce",
            )
            reference_price = pd.to_numeric(row.get("reference_price"), errors="coerce")
            if pd.isna(reference_price):
                reference_price = pd.to_numeric(row.get("actual_market_value"), errors="coerce")
            predicted_price = pd.to_numeric(row.get("predicted_price_session_close"), errors="coerce")
            if pd.isna(predicted_price):
                predicted_price = (
                    float(reference_price) * (1.0 + float(expected_return))
                    if pd.notna(reference_price) and pd.notna(expected_return) else np.nan
                )
            reference_source = str(row.get("reference_price_source") or "").upper()
            reference_label = "Chained close" if reference_source == "PREVIOUS_PREDICTED_CLOSE" else "Snapshot LTP"
            freshness_badge_cls = "pill-live" if market_open and not freshness.is_final else "pill-closed"
            freshness_badge_text = "FINAL CYCLE" if freshness.is_final else str(freshness.status).replace("_", " ")
            exp_ret_str = f"{float(expected_return):+.2%}" if pd.notna(expected_return) else "—"
            exp_ret_cls = "text-pos" if (pd.notna(expected_return) and float(expected_return) > 0) else ("text-neg" if (pd.notna(expected_return) and float(expected_return) < 0) else "text-muted")

            st.markdown(
                f"""
                <div class="terminal-card {'terminal-card-pos' if signal == 'BUY' else ('terminal-card-neg' if signal == 'SELL' else 'terminal-card-info')}" style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:.75rem;">
                  <div>
                    <div class="terminal-label">{html.escape(selected_root)} · 5-Minute Session-Close Signal</div>
                    <div style="display:flex;align-items:center;gap:.55rem;flex-wrap:wrap;">
                      {signal_pill_html(signal)}
                      <span class="pill {freshness_badge_cls}">{freshness_badge_text}</span>
                      <span class="terminal-sub">{cycle_ts.strftime('%d %b %Y %H:%M IST')} · {html.escape(str(row.get('model_version') or 'champion'))}</span>
                    </div>
                  </div>
                  <div style="min-width:210px;">
                    {render_probability_gauge_html(float(probability) if pd.notna(probability) else None, "P(up) to 15:30 Close")}
                  </div>
                  <div style="text-align:right;">
                    <div class="terminal-label">Expected Close Move</div>
                    <div class="terminal-value {exp_ret_cls}">{exp_ret_str}</div>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            p1, p2, p3, p4 = st.columns(4)
            p1.metric(reference_label, f"₹{float(reference_price):,.2f}" if pd.notna(reference_price) else "—")
            p2.metric("Target Close", f"₹{predicted_price:,.2f}" if pd.notna(predicted_price) else "—", delta=exp_ret_str if pd.notna(expected_return) else None)
            p3.metric("P(up) · Close", f"{float(probability):.1%}" if pd.notna(probability) else "—")
            readiness_v = pd.to_numeric(row.get("data_readiness_score"), errors="coerce")
            p4.metric("Data Readiness", f"{float(readiness_v):.0%}" if pd.notna(readiness_v) else "—")

            try:
                intraday_bars, _ = _live_5m_price_frame(selected_symbol, force_refresh=bool(refresh_revision))
            except Exception:
                intraday_bars = pd.DataFrame()
            px_chart = build_intraday_price_chart(
                intraday_bars,
                target_close=float(predicted_price) if pd.notna(predicted_price) else None,
                signal=signal,
            )
            if px_chart is not None:
                st.markdown("#### Live Price Action vs Session Target")
                st.altair_chart(px_chart, width="stretch")

            target_ts = pd.to_datetime(row.get("forecast_target_timestamp_utc"), errors="coerce", utc=True)
            target_reached = pd.notna(target_ts) and target_ts.tz_convert("Asia/Kolkata") < summary_now
            if target_reached and pd.notna(reference_price) and reference_price > 0:
                target_date = target_ts.tz_convert("Asia/Kolkata").date()
                try:
                    hist = _cached_target_session_close(selected_root, target_date.isoformat())
                    if hist is not None and not hist.empty and "close" in hist.columns:
                        hist = hist.copy()
                        hist.index = pd.to_datetime(hist.index, errors="coerce")
                        on_or_before = hist[hist.index.date <= target_date]
                        if not on_or_before.empty:
                            actual_close = float(on_or_before["close"].iloc[-1])
                            actual_return = (actual_close - reference_price) / reference_price
                            pred_return = float(expected_return) if pd.notna(expected_return) else np.nan
                            abs_error = (actual_return - pred_return) if pd.notna(pred_return) else np.nan
                            direction_correct = ((actual_return > 0) == (pred_return > 0)) if pd.notna(pred_return) else None
                            st.markdown("#### Completed Session Accuracy")
                            a1, a2, a3, a4 = st.columns(4)
                            a1.metric("Actual Close", f"₹{actual_close:,.2f}")
                            a2.metric("Actual Return", f"{actual_return:+.2%}")
                            a3.metric("Return Error", f"{abs_error:+.2%}" if pd.notna(abs_error) else "—")
                            a4.metric("Direction", "✓ Hit" if direction_correct else ("✗ Miss" if direction_correct is False else "—"))
                except Exception:
                    pass

        @st.fragment(run_every=table_every, key="intraday_views_panel")
        def _render_intraday_views():
            intraday_view = (
                st.segmented_control(
                    "Forecast View",
                    ["Live Action & Horizon Chart", "Session-Close Slots", "Revision / Audit"],
                    default="Live Action & Horizon Chart",
                    key=f"intraday_view_mode::{selected_root or 'none'}",
                    width="stretch",
                )
                or "Live Action & Horizon Chart"
            )
            slot_predictions = _cached_all_nse_session_close_predictions(selected_root, refresh_revision)
            pred_history = slot_predictions.get("prediction_history")
            if not isinstance(pred_history, pd.DataFrame):
                pred_history = pd.DataFrame()

            if intraday_view == "Live Action & Horizon Chart":
                st.markdown(f"#### {selected_root} · Live Action Table (Latest Issued per Horizon)")
                live_action = build_live_action_rows(pred_history, symbols=[selected_root])
                if not live_action.empty:
                    st.dataframe(
                        live_action,
                        width="stretch",
                        hide_index=True,
                        height=min(320, 44 + 34 * len(live_action)),
                        column_config={
                            "P(up)": st.column_config.ProgressColumn(
                                "P(up)", format="%.1f%%", min_value=0, max_value=100
                            ),
                        },
                    )
                else:
                    st.info("No canonical horizon predictions recorded for this symbol yet.")

                avail_horizons = (
                    sorted(pred_history["horizon"].dropna().astype(str).unique().tolist())
                    if not pred_history.empty and "horizon" in pred_history.columns
                    else ["session_close"]
                )
                default_hz = "h5" if "h5" in avail_horizons else avail_horizons[0]
                chosen_horizon = (
                    st.segmented_control(
                        "Locked Horizon Series",
                        avail_horizons,
                        default=default_hz,
                        key=f"intraday_locked_horizon::{selected_root or 'none'}",
                    )
                    or default_hz
                )
                try:
                    bars_5m, _ = _live_5m_price_frame(selected_symbol, force_refresh=False)
                except Exception:
                    bars_5m = pd.DataFrame()
                hz_chart = build_horizon_forecast_vs_actual_chart(
                    pred_history,
                    symbol=selected_root,
                    horizon=chosen_horizon,
                    actual_bars=bars_5m,
                )
                if hz_chart is not None:
                    st.markdown(f"#### {selected_root} · Locked Horizon Chart ({chosen_horizon}, Asia/Kolkata)")
                    st.altair_chart(hz_chart, width="stretch")

                st.divider()
                _render_slot_predictions_head(slot_predictions, selected_root)
                _render_slot_predictions_grid(slot_predictions, selected_root)

            elif intraday_view == "Session-Close Slots":
                _render_slot_predictions_head(slot_predictions, selected_root)
                _render_slot_predictions_grid(slot_predictions, selected_root)

            else:
                st.markdown(f"#### {selected_root} · Append-Only Forecast Revision Audit")
                if pred_history.empty:
                    st.info("No forecast revisions captured for this symbol yet.")
                else:
                    targets = sorted(
                        pred_history["target_ts"]
                        .dropna()
                        .dt.strftime("%Y-%m-%d %H:%M IST")
                        .unique()
                        .tolist(),
                        reverse=True,
                    )
                    target_filter = st.selectbox(
                        "Target Bar (Asia/Kolkata)",
                        ["All targets", *targets],
                        key=f"intraday_audit_target::{selected_root or 'none'}",
                    )
                    audit_df = build_revision_audit_rows(
                        pred_history,
                        symbol=selected_root,
                        target_ts=None if target_filter == "All targets" else target_filter.replace(" IST", ""),
                    )
                    st.dataframe(
                        audit_df,
                        width="stretch",
                        hide_index=True,
                        height=min(420, 44 + 34 * max(1, len(audit_df))),
                        column_config={
                            "P(up)": st.column_config.ProgressColumn(
                                "P(up)", format="%.1f%%", min_value=0, max_value=100
                            ),
                        },
                    )

        _render_intraday_live_summary()
        _render_intraday_views()

    st.stop()






# These are populated later by the NSE official-universe section. Initialize
    st.stop()






# These are populated later by the NSE official-universe section. Initialize
# them before the early input validation so first app render cannot raise
# NameError before the NSE universe has been fetched.
_nse_symbol_count = 0
_nse_symbol_col = None
_nse_universe = pd.DataFrame()

# Validate NSE symbols against the official securities universe when the
# universe file is available. This is an eligibility/provenance check only; it
# does not pretend that every NSE-listed security already has a validated ML model.
if _nse_symbol_count and _nse_symbol_col:
    _known_nse = set(_nse_universe[_nse_symbol_col].astype(str).str.strip().str.upper())
    _unknown_nse_inputs = [s for s in symbols if s.endswith(".NS") and s[:-3] not in _known_nse]
    if _unknown_nse_inputs:
        st.sidebar.warning("Not found in the current NSE securities file: " + ", ".join(_unknown_nse_inputs))

st.caption(f"Active watchlist: {', '.join(symbols)} · Analysis refresh {int(st.session_state.get('watchlist_revision', 0))}")

analysis_view = st.sidebar.radio(
    "View", ["Live Dashboard", "Historical Replay", "Prediction History"], index=0,
    help="Historical Replay reconstructs a past timestamp and compares the model/rule prediction with subsequent actual prices."
)

if analysis_view == "Historical Replay":
    st.markdown("## Historical Prediction Replay & Audit — Research Only")
    st.caption(
        "Pick a past date/time. The replay uses only information available up to that timestamp, then compares the prediction with what actually happened afterward. "
        "Unavailable historical news/F&O sources are shown as missing rather than replaced with current data."
    )
    with st.expander("Beta V2 runtime status", expanded=False):
        try:
            st.json(_cached_beta_status())
            st.caption(
                "Historical replay remains a research-only screen. Live prediction routing "
                "is handled exclusively by the Beta V2 runtime adapters."
            )
        except Exception as exc:
            st.error(f"Beta V2 status check failed: {type(exc).__name__}: {exc}")

    # The 30-minute batch audit was removed. Live and replay predictions now
    # use the same-session 15:30 close contract only.

    replay_mode = st.sidebar.radio("Replay mode", ["Delivery", "Intraday", "F&O (underlying replay)"], index=1)
    replay_symbol = normalize_symbol(st.sidebar.text_input("Replay stock", symbols[0] if symbols else "BHARTIARTL.NS"))
    replay_date = st.sidebar.date_input(
        "Historical date", value=pd.Timestamp("2026-09-25").date(),
        min_value=pd.Timestamp("2018-01-01").date(), max_value=pd.Timestamp.now().date(),
    )
    if replay_mode == "Intraday" or replay_mode.startswith("F&O"):
        replay_time = st.sidebar.time_input("Historical time (IST)", value=pd.Timestamp("10:30").time(), step=60)
        replay_horizon = 30  # internal price-fetch window; target is the same-session 15:30 close
        st.sidebar.caption("Target: same-session 15:30 close")
    else:
        replay_time = pd.Timestamp("15:30").time()
        replay_horizon = st.sidebar.selectbox("Holding horizon", [1, 3, 5, 10, 20], index=2, format_func=lambda x: f"{x} trading day(s)")

    replay_run = st.sidebar.button("Run Historical Replay", type="primary")

    @st.fragment(key="historical_replay_results")
    def _render_historical_replay_results(
        replay_run, replay_mode, replay_symbol, replay_date, replay_time,
        replay_horizon, tech_weight, news_weight, market_weight,
    ):
        if replay_run:
            from datetime import time as _time
            decision_ts = pd.Timestamp.combine(pd.Timestamp(replay_date).date(), replay_time)
            if replay_mode == "Delivery":
                with st.spinner("Reconstructing the historical daily information set and checking forward actuals..."):
                    # Pull several calendar years around the target date; local 1-minute archives are preferred.
                    price_df = historical_price(replay_symbol, decision_ts - pd.Timedelta(days=420), decision_ts + pd.Timedelta(days=45), interval="1m")
                    benchmark_symbol = benchmark_for_symbol(replay_symbol)
                    try:
                        benchmark_df = get_historical(benchmark_symbol, period="10y", interval="1d")
                    except Exception:
                        # Historical replay must remain usable when a benchmark
                        # provider is temporarily unavailable; missing context is
                        # surfaced in the readiness panel instead of crashing.
                        benchmark_df = pd.DataFrame()
                    hist_news = historical_news(replay_symbol, decision_ts)
                    hist_ann = historical_announcements(replay_symbol, decision_ts)
                    ann_news = announcement_to_news(hist_ann)
                    all_hist_news = tag_news_items(hist_news) + ann_news
                    try:
                        delivery_parts = replay_rule_delivery(
                            replay_symbol, price_df, benchmark_df, decision_ts,
                            tech_weight=tech_weight, news_weight=news_weight, market_weight=market_weight,
                            horizon_days=int(replay_horizon),
                        )
                        hist = price_df[price_df.index <= decision_ts]
                        hist_daily = __import__("free_data").resample_daily(hist)
                        mkt_hist = benchmark_df[benchmark_df.index <= decision_ts] if not benchmark_df.empty else benchmark_df
                        t_score = delivery_parts["t_score"]
                        m_score = delivery_parts["m_score"]
                        n_score = news_metrics(all_hist_news)["score"] if all_hist_news else None
                        ev_risk = event_risk_score(hist_news, hist_ann)
                        label, combined = combined_signal(t_score, n_score, m_score, ev_risk, tech_weight, news_weight, market_weight)
                        entry_info = _entry_exit_metrics(hist_daily, decision_ts, "Delivery", int(replay_horizon))
                        outcome = actual_outcome(price_df, decision_ts, label, "Delivery", int(replay_horizon), entry_info)
                        readiness_groups = {
                            "price/market": bool(not hist.empty and not mkt_hist.empty),
                            "historical news": bool(hist_news),
                            "corporate announcements": bool(hist_ann),
                            "F&O historical chain": False,
                        }
                        st.markdown(f"### {replay_symbol} — Delivery replay")
                        st.write(f"**Decision timestamp:** {decision_ts} IST")
                        a,b,c,d = st.columns(4)
                        a.metric("Prediction", label)
                        b.metric("Rule score", f"{combined:+.2f}")
                        c.metric("Decision price", f"₹{entry_info.get('entry_reference', float('nan')):,.2f}")
                        d.metric("Data readiness", f"{sum(readiness_groups.values())}/{len(readiness_groups)} groups")
                        e1,e2,e3,e4 = st.columns(4)
                        e1.metric("Buy zone", f"₹{entry_info.get('buy_zone_low', float('nan')):,.2f}–₹{entry_info.get('buy_zone_high', float('nan')):,.2f}")
                        e2.metric("Target", f"₹{entry_info.get('entry_reference', 0)+entry_info.get('target_distance', 0):,.2f}" if label == "BUY" else f"₹{entry_info.get('entry_reference', 0)-entry_info.get('target_distance', 0):,.2f}")
                        e3.metric("Stop", f"₹{entry_info.get('entry_reference', 0)-entry_info.get('stop_distance', 0):,.2f}" if label == "BUY" else f"₹{entry_info.get('entry_reference', 0)+entry_info.get('stop_distance', 0):,.2f}")
                        e4.metric("Historical news", "Available" if hist_news else "Not available")
                        st.markdown("#### Prediction vs actual")
                        if outcome.get("status") == "OK":
                            o1,o2,o3,o4 = st.columns(4)
                            o1.metric("Actual price", f"₹{outcome['actual_price']:,.2f}")
                            o2.metric("Actual move", f"{outcome['actual_move_pct']:+.2f}%")
                            o3.metric("Actual direction", outcome["actual_direction"])
                            o4.metric("Direction match", "YES" if outcome.get("correct_direction") else "NO" if outcome.get("correct_direction") is not None else "N/A")
                            st.write({
                                "target_hit": outcome.get("target_hit"), "stop_hit": outcome.get("stop_hit"),
                                "first_touch": outcome.get("first_touch"), "horizon": outcome.get("horizon_label"),
                                "actual_entry": outcome.get("actual_entry"),
                            })
                        else:
                            st.warning(outcome.get("status", "Future data unavailable."))
                        st.markdown("#### Information available at the replay timestamp")
                        st.dataframe(pd.DataFrame([{
                            "group": k, "available": v
                        } for k,v in readiness_groups.items()]), width="stretch", hide_index=True)
                        if hist_news:
                            st.markdown("#### Historical news found")
                            for n in hist_news[:15]:
                                st.write(f"**{n.get('title','')}** — {n.get('published','')} — {n.get('source','')}")
                                if n.get("link"): st.caption(n["link"])
                        else:
                            st.info("No timestamped historical news was retrieved for this date from the public RSS search source.")
                        if hist_ann:
                            st.markdown("#### Historical corporate announcements")
                            for a in hist_ann[:15]: st.write(f"{a['date']}: {a['subject']}")
                        st.caption("Research only. Note: the current Delivery replay path uses the legacy rule-based replay function; it is not the active ALL-NSE 59-feature production Delivery model. Use the persistent production ledger for live-model validation.")
                        ledger = {
                            "timestamp": str(decision_ts), "symbol": replay_symbol, "mode": "Delivery",
                            "prediction": label, "score": combined, "decision_price": entry_info.get("entry_reference"),
                            "target": (entry_info.get("entry_reference", 0)+entry_info.get("target_distance", 0)) if label == "BUY" else (entry_info.get("entry_reference", 0)-entry_info.get("target_distance", 0)),
                            "stop": (entry_info.get("entry_reference", 0)-entry_info.get("stop_distance", 0)) if label == "BUY" else (entry_info.get("entry_reference", 0)+entry_info.get("stop_distance", 0)),
                            "actual_move_pct": outcome.get("actual_move_pct"), "correct": outcome.get("correct_direction"),
                            "news_available": bool(hist_news), "announcements_available": bool(hist_ann), "fo_historical_available": False,
                        }
                        st.session_state.setdefault("replay_ledger", []).append(ledger)
                        st.download_button("Export replay record", pd.DataFrame(st.session_state["replay_ledger"]).to_csv(index=False).encode("utf-8"), file_name="historical_replay_ledger.csv", mime="text/csv")
                    except Exception as exc:
                        st.error(f"Historical Delivery replay failed: {type(exc).__name__}: {exc}")

            else:
                with st.spinner("Reconstructing minute-level history and running the session-close model..."):
                    start = decision_ts - pd.Timedelta(days=20)
                    end = decision_ts + pd.Timedelta(minutes=int(replay_horizon) + 5)
                    price_df = historical_price(replay_symbol, start, end, interval="1m")
                    if price_df.empty or len(price_df) < 60:
                        st.error("Historical minute data could not be loaded for this symbol/date. Download the relevant 1-minute archive in the Free Historical Data manager or choose a date covered by the public archive.")
                    else:
                        benchmark_symbol = benchmark_for_symbol(replay_symbol)
                        # NIFTY 5-minute index data is optional; if unavailable the production model explicitly receives missing market context.
                        benchmark_df = historical_benchmark(benchmark_symbol, decision_ts)
                        if not benchmark_df.empty:
                            benchmark_df = benchmark_df[benchmark_df.index <= decision_ts]
                        hist_news = tag_news_items(historical_news(replay_symbol, decision_ts))
                        hist_ann = historical_announcements(replay_symbol, decision_ts)
                        ann_news = announcement_to_news(hist_ann)
                        item = [{
                            "symbol": replay_symbol, "price_df": price_df[price_df.index <= decision_ts],
                            "market_df": benchmark_df, "matched_news": hist_news, "announcements": hist_ann,
                            "event_risk": event_risk_score(hist_news, hist_ann), "fo": {}, "decision_ts": decision_ts,
                        }]
                        try:
                            st.info(
                                "Beta V2 historical Intraday replay is not connected to a "
                                "point-in-time historical inference adapter in this screen."
                            )
                            st.write({
                                "decision_timestamp": str(decision_ts),
                                "symbol": replay_symbol,
                                "status": "BETA_V2_HISTORICAL_REPLAY_NOT_CONNECTED",
                                "historical_rows_available": int(
                                    len(price_df[price_df.index <= decision_ts])
                                ),
                                "market_rows_available": int(len(benchmark_df)),
                                "historical_news_available": bool(hist_news),
                                "historical_announcements_available": bool(hist_ann),
                            })
                        except Exception as exc:
                            st.error(f"Historical {replay_mode} replay failed: {type(exc).__name__}: {exc}")

        if "replay_ledger" in st.session_state and st.session_state["replay_ledger"]:
            with st.expander("Replay ledger from this session", expanded=False):
                st.dataframe(pd.DataFrame(st.session_state["replay_ledger"]), width="stretch", hide_index=True)
    _render_historical_replay_results(
        replay_run, replay_mode, replay_symbol, replay_date, replay_time,
        replay_horizon, tech_weight, news_weight, market_weight,
    )

    st.stop()

if analysis_view == "Prediction History":
    @st.fragment(run_every=_live_refresh_every(300), key="prediction_history_view")
    def _render_prediction_history_view():
        render_prediction_history()

    _render_prediction_history_view()
    st.stop()

style = st.sidebar.radio("Mode", ["Delivery", "Intraday"], index=0)
if style == "Delivery":
    # The next-session model needs roughly 50+ trading bars. 120 calendar
    # days gives sufficient warm-up without repeatedly downloading a full year
    # during an interactive stock search.
    interval, period, fast, slow = "1d", "120d", 20, 50
    stop_atr, target_atr, max_hold = 1.8, 3.0, 20
else:
    interval, period, fast, slow = "1m", "5d", 9, 21
    stop_atr, target_atr, max_hold = 1.2, 2.0, 30

st.sidebar.subheader("Signal weights")
tech_weight = st.sidebar.slider("Price/technical evidence", 0.30, 0.75, 0.55, 0.05)
news_weight = st.sidebar.slider("Stock-specific news", 0.05, 0.40, 0.25, 0.05)
market_weight = st.sidebar.slider("Market regime", 0.10, 0.35, 0.20, 0.05)

st.sidebar.subheader("Risk model")
cost_bps = st.sidebar.number_input("Estimated round-trip cost (bps)", min_value=0.0, max_value=100.0, value=15.0, step=1.0,
                                   help="Modeling assumption, not your broker's exact fee schedule.")
slippage_bps = st.sidebar.number_input("Slippage per side (bps)", min_value=0.0, max_value=50.0, value=5.0, step=1.0)

if st.sidebar.button("Refresh now"):
    st.cache_data.clear()
    st.session_state["watchlist_revision"] = int(st.session_state.get("watchlist_revision", 0)) + 1

status = "Market OPEN" if market_is_open() else "Market CLOSED (last available data)"
st.sidebar.info(status)

# ------------------------------------------------ Persistent historical store ---
@st.cache_data(ttl=300, show_spinner=False)
def cached_persistent_storage_summary():
    return persistent_storage_summary()

pstore = cached_persistent_storage_summary()
st.sidebar.subheader("Permanent historical store")
drive_info = pstore.get("google_drive", {}) or {}
if drive_info.get("configured") and drive_info.get("reachable", True) is not False:
    st.sidebar.success("Google Drive persistent store configured")
    if drive_info.get("root_name"):
        st.sidebar.caption(f"Drive folder: {drive_info['root_name']}")
elif drive_info.get("configured"):
    st.sidebar.warning("Google Drive configured but not reachable from this deployment")
    st.sidebar.caption(str(drive_info.get("reason", "Drive check failed")))
else:
    st.sidebar.info("Local persistent store active. Add Google Drive secrets for durable cloud storage.")
st.sidebar.caption(f"Local persistent 1m: {pstore.get('local_files', 0)} partitions · {pstore.get('local_gb', 0):.4f} GB")

if st.sidebar.button("Capture current 1-minute data", help="Fetch the latest official NSE 1-minute chart data for the current watchlist and persist it. Reported volume is never fabricated."):
    capture_results = []
    with st.spinner("Capturing latest official NSE 1-minute bars..."):
        for symbol in symbols:
            try:
                company_root = symbol.replace(".NS", "").replace(".BO", "").upper()
                df_1m = nse_fetch_intraday_1m_current(company_root, sync_drive=True)
                capture_results.append({"symbol": symbol, "status": "OK" if df_1m is not None and not df_1m.empty else "NO_DATA", "rows_returned": 0 if df_1m is None else int(len(df_1m)), "source": "NSE_OFFICIAL_CHART_1M"})
            except Exception as exc:
                capture_results.append({"symbol": symbol, "status": "ERROR", "error": f"{type(exc).__name__}: {exc}", "source": "NSE_OFFICIAL_CHART_1M"})
    st.session_state["persistent_capture_results"] = pd.DataFrame(capture_results)
    cached_persistent_storage_summary.clear()

if st.sidebar.button("Sync local 1-minute archive to Google Drive"):
    with st.spinner("Syncing persistent 1-minute partitions to Google Drive..."):
        st.session_state["persistent_sync_result"] = persistent_sync_pending(max_files=500)
    cached_persistent_storage_summary.clear()

if st.sidebar.button("Scan permanent 1-minute archive"):
    st.session_state["persistent_coverage"] = persistent_scan_coverage(symbols)

if "persistent_capture_results" in st.session_state:
    with st.expander("Latest 1-minute capture", expanded=False):
        st.dataframe(st.session_state["persistent_capture_results"], width="stretch", hide_index=True)
if "persistent_sync_result" in st.session_state:
    with st.expander("Google Drive sync result", expanded=False):
        st.write(st.session_state["persistent_sync_result"])
if "persistent_coverage" in st.session_state and not st.session_state["persistent_coverage"].empty:
    with st.expander("Permanent 1-minute archive coverage", expanded=False):
        st.dataframe(st.session_state["persistent_coverage"], width="stretch", hide_index=True)

# --------------------------------------------------------------- DhanHQ ---
# --------------------------------------------------------------- NSE official data layer ---
st.sidebar.subheader("NSE official data layer")

@st.cache_data(ttl=24 * 3600, show_spinner=False)
def cached_nse_universe():
    return fetch_nse_equity_universe(force_refresh=False)

try:
    _nse_universe = cached_nse_universe()
    _nse_symbol_col = next((c for c in _nse_universe.columns if str(c).strip().upper() in {"SYMBOL", "CH_SYMBOL"}), None)
    _nse_symbol_count = int(_nse_universe[_nse_symbol_col].astype(str).str.strip().replace({"nan":""}).loc[lambda x: x.ne("")].nunique()) if _nse_symbol_col else 0
    st.sidebar.success(f"NSE official equity universe: {_nse_symbol_count:,} symbols")
    st.sidebar.caption("Universe source: NSE Securities available for Equity segment")
except Exception as exc:
    _nse_universe = pd.DataFrame()
    _nse_symbol_col = None
    _nse_symbol_count = 0
    st.sidebar.warning(f"NSE equity-universe file unavailable: {type(exc).__name__}")

nse_col1, nse_col2 = st.sidebar.columns(2)
if nse_col1.button("Pull NSE EOD"):
    nse_rows = []
    with st.spinner("Pulling official NSE EOD data..."):
        for sym in symbols:
            try:
                root = sym.replace(".NS", "").replace(".BO", "")
                end = pd.Timestamp.now(tz="Asia/Kolkata").date()
                start = end - pd.Timedelta(days=365)
                df_nse = nse_fetch_equity_history(root, start.date() if hasattr(start, 'date') else start, end, sync_drive=True)
                nse_rows.append({"symbol":root,"status":"OK","rows":len(df_nse),"source":"NSE_OFFICIAL"})
            except Exception as exc:
                nse_rows.append({"symbol":root,"status":"ERROR","error":f"{type(exc).__name__}: {exc}"})
    st.session_state["nse_pull_result"] = pd.DataFrame(nse_rows)

if nse_col2.button("Capture NSE 1-minute"):
    nse_rows = []
    with st.spinner("Capturing current NSE quote-chart data..."):
        for sym in symbols:
            try:
                root = sym.replace(".NS", "").replace(".BO", "")
                df_nse = nse_fetch_intraday_1m_current(root, sync_drive=True)
                nse_rows.append({"symbol":root,"status":"OK","rows":len(df_nse),"source":"NSE_OFFICIAL_CHART"})
            except Exception as exc:
                nse_rows.append({"symbol":root,"status":"ERROR","error":f"{type(exc).__name__}: {exc}"})
    st.session_state["nse_1m_result"] = pd.DataFrame(nse_rows)

if "nse_pull_result" in st.session_state:
    with st.expander("NSE EOD pull", expanded=False):
        st.dataframe(st.session_state["nse_pull_result"], width="stretch", hide_index=True)
if "nse_1m_result" in st.session_state:
    with st.expander("NSE 1-minute capture", expanded=False):
        st.dataframe(st.session_state["nse_1m_result"], width="stretch", hide_index=True)

st.sidebar.caption("NSE is primary for official exchange data. The public chart path is LTP-based; missing minute volume is never fabricated. Historical data and normalized archives are mirrored to Google Drive when configured.")

st.sidebar.subheader("DhanHQ data provider")
dhan_cfg = DhanConfig.from_env()
dhan_stat = dhan_status(dhan_cfg)
if dhan_stat.get("profile"):
    prof = dhan_stat["profile"]
    data_plan = prof.get("dataPlan", "Unknown")
    data_valid = prof.get("dataValidity", "")
    st.sidebar.success(f"Dhan connected · Data plan: {data_plan}")
    if data_valid:
        st.sidebar.caption(f"Data validity: {data_valid}")
elif dhan_stat.get("configured"):
    st.sidebar.warning("Dhan credentials detected, but no valid access token/profile response is available.")
else:
    st.sidebar.info("Dhan is not configured. The dashboard will use the existing free fallback sources.")

# Remote/cloud deployments cannot complete Dhan's localhost OAuth callback because
# the callback would terminate on the cloud server rather than on the user's device.
# For browser deployment, configure DHAN_ACCESS_TOKEN (and DHAN_CLIENT_ID for
# profile/quote endpoints) in Streamlit Secrets. Local .env/OAuth remains available
# when running this project on a laptop.
if dhan_cfg.has_api_key_flow() and not dhan_stat.get("access_token_loaded"):
    st.sidebar.info(
        "Remote deployment: set DHAN_ACCESS_TOKEN in Streamlit Secrets to use Dhan live data. "
        "The local OAuth callback is intentionally not launched from the hosted dashboard."
    )

# Dhan historical download controls
dhan_interval = st.sidebar.selectbox("Dhan historical interval", ["1m", "5m", "15m", "60m", "1d"], index=1)
dhan_days = st.sidebar.number_input("Dhan history days", min_value=1, max_value=1825, value=365, step=30)
dhan_oi = st.sidebar.checkbox("Include OI where applicable", value=False)
if st.sidebar.button("Download selected history from Dhan"):
    if not dhan_stat.get("access_token_loaded"):
        st.sidebar.error("Authenticate with Dhan first.")
    else:
        from datetime import datetime, timedelta
        end_dt = datetime.now()
        start_dt = end_dt - timedelta(days=int(dhan_days))
        selected_roots = [normalize_symbol(x).replace(".NS", "") for x in raw_symbols.split(",") if x.strip()]
        results = []
        with st.spinner(f"Downloading Dhan {dhan_interval} history for {len(selected_roots)} symbols..."):
            for root in selected_roots:
                try:
                    results.append(dhan_download_symbol(root, start_dt.strftime("%Y-%m-%d %H:%M:%S"), end_dt.strftime("%Y-%m-%d %H:%M:%S"), dhan_interval, overwrite=False, oi=dhan_oi))
                except Exception as exc:
                    results.append({"symbol": root, "status": "ERROR", "error": f"{type(exc).__name__}: {exc}"})
        ok_count = sum(r.get("status") == "OK" for r in results)
        st.sidebar.success(f"Dhan download complete: {ok_count}/{len(results)} symbols")
        st.session_state["dhan_download_results"] = pd.DataFrame(results)

if "dhan_download_results" in st.session_state:
    with st.expander("Dhan download results", expanded=False):
        st.dataframe(st.session_state["dhan_download_results"], width="stretch")

# ------------------------------------------------------------------ audit ---
st.sidebar.subheader("1-Year Prediction Audit")
default_audit_text = ", ".join(s for s, _ in DEFAULT_AUDIT_UNIVERSE)
audit_text = st.sidebar.text_area(
    "Audit universe (NSE symbols)",
    default_audit_text,
    help="Tests each symbol over roughly the last year. Bare symbols are treated as NSE. The audit uses price + market history only because the free RSS feeds do not provide a timestamped historical news archive.",
)
audit_horizon = st.sidebar.selectbox("Primary audit horizon", [1, 3, 5, 10, 20], index=2)
audit_run = st.sidebar.button("Run 1-Year Prediction Audit")

@st.cache_data(ttl=6 * 3600, show_spinner=False)
def cached_universe_audit(symbol_text, audit_days, tech_w, news_w, market_w, threshold):
    symbols_for_audit = []
    for value in symbol_text.split(","):
        v = normalize_symbol(value)
        if v:
            symbols_for_audit.append(v)
    cfg = AuditConfig(
        audit_days=int(audit_days),
        tech_weight=float(tech_w),
        news_weight=float(news_w),
        market_weight=float(market_w),
        signal_threshold=float(threshold),
    )
    return run_universe_audit(symbols=symbols_for_audit, config=cfg, fetcher=local_history_provider)

if audit_run:
    with st.spinner("Downloading roughly two years of daily history and replaying the model causally..."):
        st.session_state["audit_result"] = cached_universe_audit(
            audit_text, 365, 0.60, 0.20, 0.20, 0.25
        )

@st.fragment(key="legacy_audit_results")
def _render_audit_results(audit_horizon):
    if "audit_result" in st.session_state:
        result = st.session_state["audit_result"]
        overall_all = result.get("overall", {})
        records_all = result.get("records")
        stocks_all = result.get("stocks")
        sens_all = result.get("threshold_sensitivity")

        st.markdown("# 1-Year Prediction Audit")
        st.caption(
            "Causal replay: signal at day T close → entry at day T+1 open. "
            "BUY is counted correct when the forward return is positive; SELL when it is negative. "
            "HOLD is excluded from directional hit rate."
        )
        a1, a2, a3, a4, a5 = st.columns(5)
        a1.metric("Stocks tested", len(result.get("symbols_tested", [])))
        a2.metric("Actionable signals", overall_all.get("actionable", 0))
        a3.metric(f"{audit_horizon}D hit rate", f"{overall_all.get(f'hit_rate_{audit_horizon}d_pct', 0):.1f}%")
        a4.metric(f"{audit_horizon}D signed edge", f"{overall_all.get(f'avg_signed_edge_{audit_horizon}d_pct', 0):+.3f}%")
        a5.metric("Score Spearman", f"{overall_all.get(f'score_corr_{audit_horizon}d', 0):+.2f}")

        if result.get("diagnostics"):
            with st.expander("What the audit is saying", expanded=True):
                for note in result["diagnostics"]:
                    st.write("• " + note)

        if result.get("errors"):
            with st.expander(f"Data errors / unavailable symbols ({len(result['errors'])})"):
                st.write(result["errors"])

        if records_all is not None and not records_all.empty:
            horizon_cols = []
            for h in [1, 3, 5, 10, 20]:
                horizon_cols += [f"fwd_{h}d_pct", f"correct_{h}d"]
            display_cols = ["symbol", "decision_date", "signal", "combined_score", "technical_score", "market_score"] + horizon_cols
            with st.expander("All individual prediction dates", expanded=False):
                st.dataframe(records_all[display_cols], width="stretch")
                st.download_button(
                    "Download prediction replay CSV",
                    records_all.to_csv(index=False).encode("utf-8"),
                    file_name="stock_prediction_audit_replay.csv",
                    mime="text/csv",
                )

        if stocks_all is not None and not stocks_all.empty:
            st.markdown("### Stock-by-stock results")
            stock_display = ["symbol", "size_bucket", "decision_bars", "buy_signals", "sell_signals"]
            stock_display += [f"hit_rate_{h}d_pct" for h in [1, 3, 5, 10, 20]]
            stock_display += [f"avg_signed_edge_{h}d_pct" for h in [1, 3, 5, 10, 20]]
            st.dataframe(stocks_all[stock_display], width="stretch")

            bucket = stocks_all.groupby("size_bucket", dropna=False).agg(
                stocks=("symbol", "count"),
                signals=("actionable", "sum"),
                hit_rate_5d=("hit_rate_5d_pct", "mean"),
                edge_5d=("avg_signed_edge_5d_pct", "mean"),
            ).reset_index()
            st.markdown("### Results by universe bucket")
            st.dataframe(bucket.round(3), width="stretch")

        if sens_all is not None and not sens_all.empty:
            st.markdown("### Signal-threshold sensitivity")
            st.dataframe(sens_all.round(3), width="stretch")
            st.line_chart(sens_all.set_index("threshold")[["hit_rate_pct", "avg_signed_edge_pct"]])

        st.info(
            "This audit deliberately does not inject today's RSS news into historical dates. "
            "It therefore validates the causal price + market model, not the full live-news model. "
            "Use the results to decide what to test next, not as a guarantee of future returns."
        )

_render_audit_results(audit_horizon)

# --------------------------------------------------------- free data manager
st.sidebar.subheader("Legacy Third-party Research Archive")
st.sidebar.caption("Optional research-only archives. They are not the primary exchange data layer; NSE official data is primary.")
data_choice = st.sidebar.selectbox(
    "Download universe",
    ["Current watchlist", "19-stock audit core", "NIFTY 500"],
    index=1,
)
data_sources = st.sidebar.multiselect(
    "Equity 1-minute archives",
    ["2018-2025 (long archive)", "2026 (YTD/current repository)"],
    default=["2026 (YTD/current repository)"],
    help="The 2018-2025 archive contains 1-minute history from 2018 through 31 Dec 2025. The 2026 repository is a separate current-year archive.",
)
allow_big = st.sidebar.checkbox(
    "I understand NIFTY 500 can require substantial disk space",
    value=False,
)
col_dl1, col_dl2 = st.sidebar.columns(2)
if col_dl1.button("Download equity"):
    if data_choice == "NIFTY 500" and not allow_big:
        st.sidebar.error("Tick the disk-space confirmation before downloading NIFTY 500.")
    else:
        if data_choice == "Current watchlist":
            selected_syms = [normalize_symbol(x) for x in raw_symbols.split(",") if x.strip()]
        elif data_choice == "19-stock audit core":
            selected_syms = [f"{x}.NS" for x in CORE_SYMBOLS]
        else:
            try:
                selected_syms = [f"{x}.NS" for x in discover_repo_symbols("2026") if not str(x).startswith("NIFTY") and not str(x).startswith("BANKNIFTY") and not str(x).startswith("FINNIFTY") and not str(x).startswith("MIDCAP")][:600]
            except Exception as exc:
                st.sidebar.error(f"Could not discover NIFTY 500 file list: {exc}")
                selected_syms = []
        sources = []
        if "2018-2025 (long archive)" in data_sources:
            sources.append("2018_2025")
        if "2026 (YTD/current repository)" in data_sources:
            sources.append("2026")
        if not sources:
            st.sidebar.warning("Select at least one archive.")
        elif selected_syms:
            with st.spinner(f"Downloading {len(selected_syms)} symbol file(s)..."):
                result_rows = download_equity_universe(selected_syms, sources=sources, workers=4)
            ok_count = sum(1 for r in result_rows if r.get("status") == "ok")
            st.sidebar.success(f"Equity downloads complete: {ok_count}/{len(result_rows)} files ready.")

if col_dl2.button("Download F&O"):
    with st.spinner("Downloading and extracting the free F&O 1-minute archive (~464 MB compressed)..."):
        fo_result = download_fno_archive()
    if fo_result.get("status") == "ok":
        st.sidebar.success(f"F&O archive ready: {fo_result.get('extracted_files', 0)} files extracted.")
    else:
        st.sidebar.error(fo_result.get("message", "F&O download failed"))

if st.sidebar.button("Scan local archive"):
    ensure_data_dirs()
    st.session_state["coverage"] = scan_coverage()
    st.session_state["storage"] = storage_summary()

if st.sidebar.button("Check source availability"):
    with st.spinner("Checking public source/repository availability..."):
        st.session_state["source_check"] = online_source_check()

if st.sidebar.button("Validate local data"):
    ensure_data_dirs()
    with st.spinner("Checking OHLCV integrity of local archives..."):
        st.session_state["quality"] = scan_quality()

if st.sidebar.button("Reconcile to NSE (recent window)"):
    ensure_data_dirs()
    with st.spinner("Comparing local daily aggregates with official NSE history..."):
        st.session_state["quality"] = scan_quality(symbols=CORE_SYMBOLS, reconcile=True, sample_days=30)

if "storage" in st.session_state:
    st.sidebar.write(st.session_state["storage"])

@st.fragment(key="legacy_research_archive")
def _render_legacy_research_archive():
    with st.expander("Legacy research archive & NSE authenticity check", expanded=False):
        st.write(
            "NSE is the primary exchange-data source. Cached NSE bulk/EOD files are treated as the persisted exchange layer; "
            "direct NSE requests are used when available. Other public providers remain explicit fallbacks and are never labelled as NSE."
        )
        st.markdown("### Source provenance")
        st.dataframe(source_provenance_table(), width="stretch", hide_index=True)
        if "source_check" in st.session_state:
            st.markdown("### Online source availability")
            st.dataframe(st.session_state["source_check"], width="stretch", hide_index=True)
            st.download_button("Export source-availability check", st.session_state["source_check"].to_csv(index=False).encode("utf-8"), file_name="source_availability_check.csv", mime="text/csv")
        if "coverage" in st.session_state and not st.session_state["coverage"].empty:
            st.markdown("### Local coverage")
            st.dataframe(st.session_state["coverage"], width="stretch")
            st.download_button("Export local-data manifest", pd.DataFrame(st.session_state["coverage"]).to_csv(index=False).encode("utf-8"), file_name="local_historical_coverage.csv", mime="text/csv")
        else:
            st.info("Use 'Scan local archive' in the sidebar after your first download.")
        if "quality" in st.session_state and not st.session_state["quality"].empty:
            st.markdown("### Data-quality / NSE reconciliation")
            st.dataframe(st.session_state["quality"], width="stretch")
            st.download_button("Export data-quality report", st.session_state["quality"].to_csv(index=False).encode("utf-8"), file_name="historical_data_quality.csv", mime="text/csv")

_render_legacy_research_archive()

st.sidebar.caption(
    "Build: 2026-09-29-NSE-FIRST11"
)
st.sidebar.caption(
    "NSE official data is the primary exchange-data layer. Dhan is optional for live/broker-specific fields; other public providers are fallbacks only and their provenance is preserved. No order APIs are used."
)

@st.cache_data(ttl=60)
def load_news():
    return get_news()

@st.cache_data(ttl=120, show_spinner=False)
def load_history(symbol, period, interval, revision=0):
    try:
        return get_historical(symbol, period=period, interval=interval)
    except Exception as exc:
        st.warning(f"{symbol}: historical data could not be loaded ({type(exc).__name__}: {exc})")
        return pd.DataFrame()

@st.cache_data(ttl=120, show_spinner=False)
def load_benchmark(symbol, period, interval, revision=0):
    try:
        return get_historical(symbol, period=period, interval=interval)
    except Exception:
        return pd.DataFrame()

@st.cache_data(ttl=90)
def load_option_chain(nse_symbol, is_index):
    return get_option_chain(nse_symbol, is_index=is_index)

@st.cache_data(ttl=180)
def load_announcements(symbol):
    return get_corporate_announcements(symbol)

# News is not part of the live 5-minute model path. Keep it lazy so a
# Delivery or Intraday-5-minute page load does not wait on RSS/network I/O.
news_items = []

@st.cache_data(ttl=60, show_spinner=False)
def cached_delivery_validation():
    """Read persisted Delivery validation results without fresh per-symbol NSE calls."""
    records = [
        r for r in load_records()
        if str(r.get("mode", "")).lower() == "delivery"
    ][-100:]

    if not records:
        return pd.DataFrame(), {"status": "NO_DATA"}, {
            "status": "NO_DATA",
            "retraining_candidate": False,
        }

    ids = {str(r.get("prediction_id")) for r in records if r.get("prediction_id")}
    validation_rows = [
        r for r in load_validation_records()
        if str(r.get("prediction_id")) in ids
    ]

    validated = pd.DataFrame(validation_rows)
    if validated.empty:
        return validated, {
            "status": "NO_DATA",
            "pending_predictions": len(records),
        }, {
            "status": "INSUFFICIENT_HISTORY",
            "sample_count": 0,
            "retraining_candidate": False,
            "reason": "No completed D+1 Delivery validations are available yet.",
        }

    return (
        validated,
        rolling_7day_scorecard(validated),
        assess_delivery_health(validated),
    )

# ---------------------------------------------------------------- Research context
# No legacy production-model routing remains in Research / Diagnostics.
# The existing renderer continues to show non-ML analytical context only.
live_records = []
beta_delivery_results = {}
beta_intraday_results = {}
direct_delivery_results = {}
direct_delivery_errors = {}
direct_delivery_runtime = None
production_results = {}
delivery_results = {}

for rec in live_records:
    symbol = rec["symbol"]
    st.markdown(f"## {symbol}")
    raw_df = rec["raw_df"]
    df = rec["df"]
    market_df = rec["market_df"]
    benchmark_symbol = rec["benchmark_symbol"]
    matched_news = rec["matched_news"]
    news_stat = rec["news_stat"]
    news_perception_label = rec["news_perception_label"]
    news_freshness = rec["news_freshness"]
    announcements = rec["announcements"]
    event_risk = rec["event_risk"]
    live_news_score = rec["live_news_score"]
    fo = rec["fo"]
    t_score = rec["t_score"]
    m_score = rec["m_score"]

    # The legacy technical/chart frame can legitimately be empty even when
    # the dedicated ALL-NSE Delivery model has produced a valid prediction.
    # Never let that optional UI context crash or suppress the ML result.
    if df is None or df.empty or "Close" not in df.columns:

        if style == "Delivery":

            dlv = (
                direct_delivery_results.get(symbol)
                or delivery_results.get(symbol)
            )

            st.markdown(
                f"## {symbol}"
            )

            st.markdown(
                "### Live ALL-NSE Delivery ML — next-session signal"
            )

            if dlv and dlv.get("prediction_status") == "PASS":

                d1, d2, d3, d4, d5 = st.columns(5)

                d1.metric(
                    "Delivery Signal",
                    dlv.get("signal", "HOLD"),
                )

                d2.metric(
                    "P(up) next session",
                    f"{dlv.get('probability_up_next_session', np.nan):.1%}",
                )

                d3.metric(
                    "Expected move",
                    f"{dlv.get('predicted_return_next_session', np.nan):+.2%}",
                )

                d4.metric(
                    "Confidence",
                    dlv.get("confidence", "UNKNOWN"),
                )

                d5.metric(
                    "Model inputs",
                    str(dlv.get("feature_count", 59)),
                )

                st.write({
                    "model_version":
                        dlv.get("model_version"),
                    "reference_session":
                        dlv.get("reference_session"),
                    "feature_source":
                        dlv.get("feature_source"),
                    "PIT_snapshot_date":
                        dlv.get("pit_snapshot_date"),
                    "data_readiness":
                        dlv.get("data_readiness_score"),
                    "non_missing_features":
                        f"{dlv.get('non_missing_feature_count', 0)}/{dlv.get('feature_count', 59)}",
                    "trainable_NSE_symbols":
                        dlv.get("trainable_symbol_count"),
                    "NSE_universe_symbols":
                        dlv.get("universe_symbol_count"),
                })

                st.info(
                    "The live ALL-NSE Delivery prediction is valid. "
                    "The optional legacy technical/chart context was unavailable "
                    "for this request and was skipped."
                )

            elif dlv and dlv.get("prediction_status") == "BLOCKED":

                st.error(
                    f"Delivery prediction blocked: "
                    f"{dlv.get('reason', 'unknown')}"
                )

            else:

                st.warning(
                    "Delivery ML prediction is unavailable for this symbol."
                )

        else:

            st.warning(
                "The technical history needed for the legacy dashboard "
                "context is unavailable for this symbol."
            )

        # Never execute df.iloc[-1], technical_components(), line_chart(),
        # or the legacy backtest blocks on an empty frame.
        continue

    label, combined = combined_signal(
        t_score, live_news_score if matched_news or announcements else None, m_score, event_risk,
        tech_weight, news_weight, market_weight,
    )
    last = df.iloc[-1]
    latest_close = float(last["Close"])
    previous_close = float(df["Close"].iloc[-2])
    pct_change = (latest_close - previous_close) / previous_close * 100 if previous_close else 0.0

    primary = (
        direct_delivery_results.get(symbol)
        if style == "Delivery"
        else production_results.get(symbol)
    )
    primary_signal = primary.get("signal") if primary else "UNAVAILABLE"
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Primary Signal", primary_signal)
    c2.metric("Last", f"₹{latest_close:,.2f}", f"bar {pct_change:+.2f}%")
    c3.metric("Technical context", f"{t_score:+.2f}")
    c4.metric("News perception", news_perception_label, f"{news_stat['count']} RSS matches · {news_freshness}")
    c5.metric("Market regime", f"{m_score:+.2f}", benchmark_symbol.replace("^", ""))

    ml = production_results.get(symbol)
    if style == "Intraday":
        st.markdown("### Production ML — session-close direction")
        if ml:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("ML Signal", ml.get("signal", "HOLD"))
            p_up = ml.get("probability_up_session_close") or ml.get("probability_up_30m")
            m2.metric("P(up) · close", f"{float(p_up):.1%}" if p_up is not None else "—")
            m3.metric("Confidence", ml.get("confidence", "—"))
            m4.metric("Data readiness", f"{float(ml.get('data_readiness_score', 0)):.0%}")
            st.caption(
                "Session-close model · target_session_close. "
                "The probability is the model output, not a guarantee of profit."
            )
        else:
            st.warning("Production ML prediction unavailable for this symbol; the rule-based context remains available.")
    else:
        dlv = direct_delivery_results.get(symbol) or delivery_results.get(symbol)
        st.markdown("### Live ALL-NSE Delivery ML — next-session signal")
        if dlv and dlv.get("prediction_status") == "PASS":
            d1, d2, d3, d4, d5 = st.columns(5)
            d1.metric("Delivery Signal", dlv["signal"])
            d2.metric("P(up) next session", f"{dlv['probability_up_next_session']:.1%}")
            d3.metric("Expected move", f"{dlv['predicted_return_next_session']:+.2%}")
            d4.metric("Confidence", dlv["confidence"])
            d5.metric("Model inputs", f"{dlv['feature_count']}")
            sw = dlv.get("swing_v3_1") if isinstance(dlv, dict) else None
            if isinstance(sw, dict):
                sw1, sw2, sw3, sw4 = st.columns(4)
                sw1.metric("Swing blend score", f"{sw['blend_score']:+.4f}")
                sw2.metric("5D P(beat median) / Excess", f"{sw['prob_up_5d']:.1%}", f"{sw['pred_ret_5d_pct']:+.2f} pp")
                sw3.metric("10D P(beat median) / Excess", f"{sw['prob_up_10d']:.1%}", f"{sw['pred_ret_10d_pct']:+.2f} pp")
                rank = sw.get("eligible_rank")
                sw4.metric("Eligible rank", f"#{rank:,} / {sw['eligible_count']:,}" if rank else "Excluded")
            st.caption(
                "LIVE ALL-NSE Delivery candidate · 59-feature point-in-time NSE contract · "
                f"{int(dlv.get('trainable_symbol_count', 0)):,} trainable stocks from the "
                f"{int(dlv.get('universe_symbol_count', 0)):,}-stock official NSE equity universe. "
                "Prediction is stored automatically for actual-vs-predicted validation."
            )
        elif dlv and dlv.get("prediction_status") == "BLOCKED":
            st.error(
                f"Delivery prediction blocked: {dlv.get('reason', 'unknown')}"
            )
            st.caption(
                f"ALL-NSE Delivery roster: "
                f"{int(dlv.get('trainable_symbol_count', 0)):,} trainable / "
                f"{int(dlv.get('universe_symbol_count', 0)):,} NSE universe "
                f"with a {int(dlv.get('minimum_history_sessions', 60))}-session minimum-history gate."
            )
        else:
            st.warning("Delivery production prediction unavailable for this symbol.")

    if style == "Delivery":
        with st.expander("Continuous 7-day prediction validation", expanded=True):
            try:
                vdf, vscore, vhealth = cached_delivery_validation()
                st.write({
                    "rolling_7_completed_predictions": vscore.get("completed_predictions", 0),
                    "rolling_7_directional_accuracy": vscore.get("directional_accuracy_7_predictions"),
                    "mean_absolute_price_error_pct": vscore.get("mean_absolute_percentage_price_error"),
                    "model_health": vhealth.get("status"),
                    "retraining_candidate": vhealth.get("retraining_candidate", False),
                })
                root = symbol.replace(".NS", "").replace(".BO", "").upper()
                if not vdf.empty and "symbol" in vdf.columns:
                    sub = vdf[vdf["symbol"].astype(str).str.upper() == root].sort_values("decision_timestamp", ascending=False).head(7)
                    if not sub.empty:
                        st.dataframe(sub, width="stretch", hide_index=True)
                st.caption("D+1 is the target-aligned next-session validation. D+2 through D+7 are preserved as follow-through observations, not counted as extra next-session targets.")
            except Exception as exc:
                st.warning(f"Continuous validation unavailable: {type(exc).__name__}: {exc}")

    if event_risk > 0:
        st.warning(f"Trigger/event risk is elevated ({event_risk:.2f}). The engine reduces conviction when material events are present; it does not assume those events are bullish or bearish.")
    if abs(pct_change) >= 3.0:
        st.warning(f"Large move: {pct_change:+.2f}% on the latest bar. Check the trigger/news section before acting.")

    comp = technical_components(df, fast=fast, slow=slow)
    with st.expander("Why the rule-based signal looks this way", expanded=True):
        st.write({k: round(v, 3) for k, v in comp.items()})
        st.write({
            "technical_weighted": round(tech_weight * t_score, 3),
            "news_weighted": round(news_weight * live_news_score, 3),
            "market_weighted": round(market_weight * m_score, 3),
            "event_risk": round(event_risk, 3),
        })
        st.caption("News perception is a headline-level VADER/keyword score. The Production ML probability is shown separately and is not blended into this legacy rule score.")

    st.line_chart(df[["Close", f"SMA{fast}", f"SMA{slow}"]].tail(300))

    with st.expander("Stock-specific news & triggers"):
        if matched_news:
            for n in matched_news[:15]:
                tags = ", ".join(n.get("tags", [])) or "routine"
                st.write(f"**{n['title']}** — `{tags}` — {n.get('source', '')}")
                if n.get("link"):
                    st.caption(n["link"])
        else:
            st.info("No stock-specific headlines were found in the current RSS pull.")
        if announcements:
            st.markdown("**Recent NSE corporate announcements**")
            for a in announcements:
                st.write(f"- {a['date']}: {a['subject']}")
        else:
            st.caption("No corporate announcements were returned by NSE's endpoint in this pull.")

    with st.expander("Historical validation / backtest"):
        trades_df, summary = backtest(
            raw_df, style=style, market_df=market_df, fast=fast, slow=slow,
            stop_atr=stop_atr, target_atr=target_atr, max_hold=max_hold,
            cost_bps=cost_bps, slippage_bps=slippage_bps,
        )
        st.write(summary)
        if summary.get("trades", 0):
            baseline = random_baseline(raw_df, trade_durations=trades_df["holding_bars"].tolist(), cost_bps=cost_bps, slippage_bps=slippage_bps)
            holdout = holdout_backtest(raw_df, style, market_df=market_df, fast=fast, slow=slow, stop_atr=stop_atr, target_atr=target_atr, max_hold=max_hold, cost_bps=cost_bps, slippage_bps=slippage_bps)
            st.write("Matched-duration random benchmark:", baseline)
            st.write("Last 30% holdout period:", holdout["summary"])
            st.caption("Validation uses price/market data only. Reliable historical news archives are not included in this free build, so the live news component is not falsely presented as historically validated.")
            st.dataframe(trades_df, width="stretch")

    with st.expander("F&O context"):
        if not fo:
            st.info("No F&O snapshot was returned. NSE may have rate-limited the request or the security may not have a listed derivative.")
        else:
            a, b, c, d = st.columns(4)
            a.metric("Spot", fo.get("spot")); b.metric("PCR", fo.get("pcr")); c.metric("Max pain", fo.get("max_pain")); d.metric("Expiry", str(fo.get("expiry")))
            st.write(f"ATM call OI read: **{fo.get('call_read') or 'not available'}**")
            st.write(f"ATM put OI read: **{fo.get('put_read') or 'not available'}**")
            st.caption("F&O figures are contextual inputs; PCR/Max Pain are not treated as validated directional predictors.")
            near_atm = fo.get("near_atm_chain")
            if near_atm is not None and not near_atm.empty:
                st.dataframe(near_atm, width="stretch")
