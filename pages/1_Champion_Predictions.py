"""Streamlit page: to-close champion predictions for the authoritative 500 symbols.

Open with ``streamlit run app.py`` (auto-discovered under pages/) or
``streamlit run pages/1_Champion_Predictions.py``.
"""
from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import inspect
import io
import json
import os
import threading
from typing import Any

import pandas as pd
import pyarrow.parquet as pq
import requests
import streamlit as st

from forecast_identity import dedupe_exact_prediction_identity
from market_session_guard import CLOSE, OPEN, is_nse_trading_day
from persistent_store import GoogleDriveStore
from prediction_universe import authoritative_roster
from ui_charts import INTRADAY_UI_PAUSED, build_market_breadth_chart, inject_terminal_theme_css, signal_pill_html

GITHUB_REPO = os.getenv("GITHUB_REPO", "andromyth/indian-market-trading")
RETRAIN_WORKFLOW = "retrain_to_close.yml"
PROMOTE_WORKFLOW = "promote_to_close_champion.yml"

PREDICTION_ROOT = ["production_data", "all_nse_minute_predictions"]
CHAMPION_ROOT = "production_data/all_nse_champion"
FOLDER_MIME = "application/vnd.google-apps.folder"
_CHAMPION_PARQUET_COLUMNS = (
    "symbol",
    "signal",
    "prediction_status",
    "probability_up_session_close",
    "expected_return_session_close",
    "predicted_price_session_close",
    "predicted_price_session_close_calibrated",
    "data_readiness_score",
    "horizon_minutes",
    "minutes_to_close",
    "prediction_horizon",
    "model_target",
    "snapshot_minute_ist",
    "target_timestamp",
    "actual_market_value",
    "reference_price",
    "model_version",
)

_CACHE_DATA_SUPPORTS_REFRESH_MODE = "refresh_mode" in inspect.signature(st.cache_data).parameters
_CHAMPION_BG_CACHE_KWARGS: dict[str, Any] = (
    {"refresh_mode": "background"} if _CACHE_DATA_SUPPORTS_REFRESH_MODE else {}
)


@st.cache_resource(ttl=300)
def _drive_store() -> GoogleDriveStore:
    return GoogleDriveStore()


def _store_or_none() -> GoogleDriveStore | None:
    try:
        return _drive_store()
    except Exception:
        return None


def _folder_id(store: GoogleDriveStore, parts: list[str]) -> str | None:
    parent = store.root_id
    for part in parts:
        hit = store._find_child(parent, part, FOLDER_MIME)
        if not hit:
            return None
        parent = hit["id"]
    return parent


_CHAMPION_BYTES_LOCK = threading.Lock()
_CHAMPION_BYTES_CACHE: OrderedDict[tuple[str, str], bytes] = OrderedDict()


def _drive_call_safe(store: GoogleDriveStore, fn):
    try:
        return fn()
    except Exception as exc:
        detail = f"{type(exc).__name__}: {exc}".upper()
        if any(m in detail for m in ("SSL", "RESET", "BROKEN PIPE", "EOF", "TIMEOUT")):
            if hasattr(store, "reset_thread_service"):
                store.reset_thread_service()
            return fn()
        raise


def _children(store: GoogleDriveStore, parent: str) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    page_token = None
    while True:
        params = {
            "q": f"'{parent}' in parents and trashed = false",
            "spaces": "drive",
            "fields": "nextPageToken,files(id,name,mimeType,modifiedTime,size)",
            "pageSize": 1000,
            "includeItemsFromAllDrives": True,
            "supportsAllDrives": True,
        }
        if page_token:
            params["pageToken"] = page_token
        response = _drive_call_safe(store, lambda p=params: store.service.files().list(**p).execute())
        items.extend(response.get("files") or [])
        page_token = response.get("nextPageToken")
        if not page_token:
            return items


def _read_bytes(store: GoogleDriveStore, file_id: str, modified_time: str = "") -> bytes:
    key = (str(file_id), str(modified_time))
    with _CHAMPION_BYTES_LOCK:
        cached = _CHAMPION_BYTES_CACHE.get(key)
        if cached is not None:
            _CHAMPION_BYTES_CACHE.move_to_end(key)
            return cached

    def _download() -> bytes:
        raw = store.service.files().get_media(fileId=file_id).execute()
        return raw.read() if hasattr(raw, "read") else bytes(raw)

    data = _drive_call_safe(store, _download)
    with _CHAMPION_BYTES_LOCK:
        _CHAMPION_BYTES_CACHE[key] = data
        _CHAMPION_BYTES_CACHE.move_to_end(key)
        while len(_CHAMPION_BYTES_CACHE) > 256:
            _CHAMPION_BYTES_CACHE.popitem(last=False)
    return data


def _read_parquet_projected(raw_bytes: bytes, columns: tuple[str, ...]) -> pd.DataFrame:
    buf = io.BytesIO(raw_bytes)
    try:
        available = set(pq.read_schema(buf).names)
        selected = [c for c in columns if c in available]
        buf.seek(0)
        return pd.read_parquet(buf, columns=selected or None)
    except Exception:
        buf.seek(0)
        return pd.read_parquet(buf)


@st.cache_data(ttl=60, show_spinner=False, **_CHAMPION_BG_CACHE_KWARGS)
def _cached_latest_session_listing(refresh_revision: int = 0) -> list[dict[str, Any]]:
    del refresh_revision
    store = _store_or_none()
    if store is None:
        return []
    session_folder = _latest_session_folder(store)
    if not session_folder:
        return []
    files = [
        {
            "id": str(f.get("id") or ""),
            "name": str(f.get("name") or ""),
            "modifiedTime": str(f.get("modifiedTime") or ""),
            "size": str(f.get("size") or ""),
        }
        for f in _children(store, session_folder)
        if str(f.get("name") or "").startswith("predictions_")
        and str(f.get("name") or "").endswith(".parquet")
        and f.get("id")
    ]
    return sorted(files, key=lambda f: f["name"], reverse=True)


def _read_slot_frame_raw(
    store: GoogleDriveStore,
    file_id: str,
    modified_time: str,
    file_name: str,
    columns: tuple[str, ...] = _CHAMPION_PARQUET_COLUMNS,
) -> pd.DataFrame:
    raw_bytes = _read_bytes(store, file_id, modified_time)
    frame = _read_parquet_projected(raw_bytes, columns)
    if frame.empty or "symbol" not in frame.columns:
        return pd.DataFrame()
    frame = frame.copy()
    frame["symbol"] = (
        frame["symbol"].astype(str).str.strip().str.upper().str.replace(".NS", "", regex=False)
    )
    frame["slot"] = file_name[len("predictions_"):-len(".parquet")]
    return frame


@st.cache_data(ttl=1800, max_entries=96, show_spinner=False, **_CHAMPION_BG_CACHE_KWARGS)
def _cached_slot_parquet_bytes(
    file_id: str,
    modified_time: str,
    file_name: str,
    columns: tuple[str, ...] = _CHAMPION_PARQUET_COLUMNS,
) -> pd.DataFrame:
    """Cache individual slot prediction parquet keyed by Drive ``(file_id, modifiedTime)``."""
    store = _store_or_none()
    if store is None:
        return pd.DataFrame()
    return _read_slot_frame_raw(store, file_id, modified_time, file_name, columns)


def _latest_session_folder(store: GoogleDriveStore) -> str | None:
    root = _folder_id(store, PREDICTION_ROOT)
    if not root:
        return None
    for _depth in range(3):
        folders = [f for f in _children(store, root) if f.get("mimeType") == FOLDER_MIME]
        folders = [f for f in folders if str(f.get("name") or "").isdigit()]
        if not folders:
            return None
        root = sorted(folders, key=lambda f: str(f.get("name")))[-1]["id"]
    return root


@st.cache_data(ttl=120, show_spinner=False, **_CHAMPION_BG_CACHE_KWARGS)
def _load_predictions(slots: int, refresh_revision: int = 0) -> pd.DataFrame:
    listing = _cached_latest_session_listing(refresh_revision=refresh_revision)
    if not listing:
        return pd.DataFrame()
    store = _store_or_none()
    if store is None:
        return pd.DataFrame()
    roster = set(authoritative_roster())
    selected = listing[: max(1, int(slots))]

    # Warm Drive byte cache concurrently using isolated per-thread sockets
    # without calling st.cache_data inside worker threads.
    if len(selected) > 2:
        def _warm(item: dict[str, Any]) -> None:
            try:
                _read_bytes(store, item["id"], item.get("modifiedTime", ""))
            except Exception:
                pass

        with ThreadPoolExecutor(max_workers=min(4, len(selected))) as pool:
            list(pool.map(_warm, selected))

    frames: list[pd.DataFrame] = []
    for item in selected:
        try:
            frame = _cached_slot_parquet_bytes(
                item["id"], item.get("modifiedTime", ""), item["name"], _CHAMPION_PARQUET_COLUMNS
            )
            if not frame.empty:
                frames.append(frame.loc[frame["symbol"].isin(roster)].copy())
        except Exception:
            continue

    if not frames:
        return pd.DataFrame()
    combined = pd.concat(frames, ignore_index=True, sort=False)
    combined = dedupe_exact_prediction_identity(combined)
    for column in ("expected_return_session_close", "probability_up_session_close", "data_readiness_score"):
        if column in combined:
            combined[column] = pd.to_numeric(combined[column], errors="coerce")
    return combined


@st.cache_data(ttl=300, show_spinner=False)
def _load_champion(refresh_revision: int = 0) -> dict:
    del refresh_revision
    store = _store_or_none()
    if store is None:
        return {}
    parts = CHAMPION_ROOT.strip("/").split("/")
    parent = store.root_id
    for part in parts:
        hit = store._find_child(parent, part, FOLDER_MIME)
        if not hit:
            return {}
        parent = hit["id"]
    pointer = next((f for f in _children(store, parent) if f.get("name") == "champion.json"), None)
    if not pointer:
        return {}
    try:
        return json.loads(_read_bytes(store, pointer["id"]).decode("utf-8"))
    except Exception:
        return {}


def _github_token() -> str | None:
    """GitHub PAT with ``repo`` and ``workflow`` scope, from env or Streamlit secrets."""
    token = os.getenv("GITHUB_PAT") or os.getenv("GH_TOKEN")
    if token:
        return token
    try:
        return st.secrets.get("GITHUB_PAT") or st.secrets.get("GH_TOKEN")  # type: ignore[attr-defined]
    except Exception:
        return None


def _dispatch_github_workflow(workflow_file: str, inputs: dict[str, str]) -> tuple[bool, str | None]:
    """Trigger a GitHub Actions workflow_dispatch. Returns (ok, run_url_or_error)."""
    token = _github_token()
    if not token:
        return False, "GitHub PAT not configured (set GITHUB_PAT env var or [secrets] GITHUB_PAT)."
    url = f"https://api.github.com/repos/{GITHUB_REPO}/actions/workflows/{workflow_file}/dispatches"
    headers = {
        "Accept": "application/vnd.github+json",
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
    }
    payload = {"ref": "main", "inputs": inputs}
    try:
        resp = requests.post(url, headers=headers, json=payload, timeout=30)
    except Exception as exc:  # noqa: BLE001 - surface the error to the user
        return False, f"Request failed: {type(exc).__name__}: {exc}"
    if resp.status_code == 204:
        return True, f"https://github.com/{GITHUB_REPO}/actions"
    return False, f"HTTP {resp.status_code}: {resp.text[:300]}"


if INTRADAY_UI_PAUSED:
    # Also guard a standalone launch of this file, before any reads or admin controls.
    st.stop()

st.set_page_config(page_title="Champion Screener · NSE", page_icon="⚡", layout="wide")
inject_terminal_theme_css()
st.markdown(
    """
    <div class="trading-hero">
      <div>
        <div class="trading-eyebrow">ALL-NSE 500-Symbol Screener</div>
        <div class="trading-title">To-Close <span style="color:#5eead4">Champion Signals</span></div>
        <div class="trading-subtitle">Nightly champion predictions ranked by expected session-close move</div>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

refresh_col, slots_col, live_col = st.columns([1, 2.2, 1.2])
with refresh_col:
    if st.button("↻ Refresh", key="champion_prediction_refresh", type="primary", use_container_width=True):
        _cached_latest_session_listing.clear()
        _load_predictions.clear()
        _load_champion.clear()
        # Both cached Drive reads feed the results fragment below; clearing them
        # requires a genuine full-app rerun, not a fragment-only refresh.
        st.rerun()
with slots_col:
    slots = st.slider("5-minute slots", 1, 24, 6)
with live_col:
    _champion_live_polling = st.toggle(
        "Live auto-refresh",
        value=True,
        key="champion_live_polling_enabled",
        help="Pause or resume automatic 60-second polling during market hours.",
    )

with st.expander("Admin: Retrain & Promote", expanded=False):
    op_col1, op_col2 = st.columns([1, 1])
    with op_col1:
        retrain_pressed = st.button("Run manual retrain", key="champion_manual_retrain", use_container_width=True)
    with op_col2:
        promote_pressed = st.button("Promote latest candidate", key="champion_manual_promote", use_container_width=True)

    drive_only = st.checkbox("Drive-only retrain", value=True, key="champion_retrain_drive_only")
    allow_stale = st.checkbox("Allow incomplete 5m archive", value=True, key="champion_retrain_allow_stale")

    if retrain_pressed or promote_pressed:
        workflow = PROMOTE_WORKFLOW if promote_pressed else RETRAIN_WORKFLOW
        label = "Promote" if promote_pressed else "Retrain"
        inputs = (
            {"dry_run": "false", "force": "false"}
            if promote_pressed
            else {
                "universe": "all",
                "sessions": "500",
                "max_symbols": "500",
                "cost": "0.0011",
                "warmup_bars": "3",
                "consolidate_live_days": "5",
                "skip_gap_backfill": "true" if drive_only else "false",
                "allow_stale_archive": "true" if allow_stale else "false",
            }
        )
        ok, info = _dispatch_github_workflow(workflow, inputs)
        if ok:
            st.success(f"{label} dispatched: {info}")
        else:
            st.error(f"{label} failed: {info}")

# Tick the results section once a minute only while NSE cash is open. The
# interval is chosen on every full app run (same pattern as app.py).
_now_ist = pd.Timestamp.now(tz="Asia/Kolkata")
_market_open = is_nse_trading_day(_now_ist.date()) and OPEN <= _now_ist.time() < CLOSE


@st.fragment(
    run_every="60s" if (_market_open and _champion_live_polling) else None,
    key="champion_results",
)
def _render_champion_results(slots: int) -> None:
    """Render champion metrics, screener and charts as one sectional view."""
    from forecast_identity import build_live_action_table

    champion = _load_champion()
    if champion:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Champion Version", str(champion.get("version") or "—"))
        c2.metric("Trained Through", str(champion.get("trained_through") or "—"))
        c3.metric("Pass Streak", str(champion.get("pass_streak") or "—"))
        c4.metric("Serving", "ACTIVE" if champion.get("active") else "HOLD")
    else:
        st.info("No champion pointer found in Drive yet.")

    with st.spinner("Loading predictions..."):
        predictions = _load_predictions(slots)

    if predictions.empty:
        st.info("No to-close prediction rows available in Drive yet.")
        return  # Sectional stop: nothing is rendered after this section.

    available_horizons = sorted(predictions["horizon"].dropna().astype(str).unique().tolist()) if "horizon" in predictions else ["session_close"]
    selected_horizon = available_horizons[0]
    if len(available_horizons) > 1:
        selected_horizon = (
            st.segmented_control(
                "Horizon",
                available_horizons,
                default=selected_horizon,
                key="champion_horizon_select",
            )
            or selected_horizon
        )

    horizon_df = predictions.loc[predictions["horizon"] == selected_horizon].copy() if "horizon" in predictions else predictions.copy()
    latest = build_live_action_table(horizon_df)
    latest_slot = str(horizon_df["slot"].astype(str).max()) if "slot" in horizon_df and not horizon_df.empty else "—"

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Latest Slot", latest_slot)
    m2.metric("Symbols Scanned", f"{len(latest):,}")
    m3.metric("BUY Signals", int((latest.get("signal", pd.Series(dtype=str)) == "BUY").sum()))
    m4.metric("SELL Signals", int((latest.get("signal", pd.Series(dtype=str)) == "SELL").sum()))

    breadth = build_market_breadth_chart(latest)
    if breadth is not None:
        st.altair_chart(breadth, width="stretch")

    f1, f2 = st.columns([1.4, 2.0])
    search = f1.text_input("Search symbol", key="champion_pred_search", placeholder="e.g. RELIANCE, SBIN").strip().upper()
    signal_filter = f2.segmented_control(
        "Signal filter", ["All", "BUY", "SELL", "HOLD"], default="All", key="champion_signal_filter", label_visibility="collapsed", width="stretch"
    ) or "All"

    view = latest.copy()
    if search:
        view = view.loc[view["symbol"].astype(str).str.contains(search, regex=False)]
    if signal_filter != "All" and "signal" in view:
        view = view.loc[view["signal"] == signal_filter]

    screener = pd.DataFrame({"Symbol": view["symbol"]})
    if "issued_at_ist" in view:
        screener["Issued At (IST)"] = view["issued_at_ist"]
    if "horizon" in view:
        screener["Horizon"] = view["horizon"]
    if "target_ts_ist" in view:
        screener["Target (IST)"] = view["target_ts_ist"]
    if "signal" in view:
        screener["Signal"] = view["signal"]
    if "probability_up" in view:
        screener["P(up)"] = pd.to_numeric(view["probability_up"], errors="coerce") * 100.0
    if "expected_return" in view:
        screener["Exp. Move (%)"] = pd.to_numeric(view["expected_return"], errors="coerce") * 100.0
    if "data_readiness_score" in view:
        screener["Readiness (%)"] = pd.to_numeric(view["data_readiness_score"], errors="coerce") * 100.0
    if "prediction_status" in view:
        screener["Status"] = view["prediction_status"]
    if "Exp. Move (%)" in screener:
        screener = screener.sort_values("Exp. Move (%)", ascending=False, na_position="last")

    st.dataframe(
        screener,
        width="stretch",
        hide_index=True,
        height=560,
        column_config={
            "P(up)": st.column_config.ProgressColumn("P(up)", format="%.1f%%", min_value=0, max_value=100),
            "Exp. Move (%)": st.column_config.NumberColumn(format="%+.2f%%"),
            "Readiness (%)": st.column_config.ProgressColumn("Readiness", format="%.0f%%", min_value=0, max_value=100),
        },
    )

    if "expected_return" in horizon_df and "symbol" in horizon_df and not horizon_df.empty:
        st.markdown(f"#### Multi-Slot Expected Move (%) · {selected_horizon}")
        chart_symbols = sorted(horizon_df["symbol"].unique().tolist())
        default_symbols = [s for s in ["RELIANCE", "INFY", "TATASTEEL", "SBIN"] if s in chart_symbols]
        selected = st.multiselect("Compare tickers", chart_symbols, default=default_symbols, key="champion_chart_symbols")
        if selected:
            chart = (
                horizon_df.loc[horizon_df["symbol"].isin(selected)]
                .sort_values("issued_at")
                .pivot_table(index="issued_at", columns="symbol", values="expected_return", aggfunc="last")
            )
            st.line_chart(chart * 100)

    with st.expander("Technical metadata", expanded=False):
        st.json({
            "champion": champion,
            "horizon": selected_horizon,
            "slot": latest_slot,
            "rows": int(len(latest)),
            "status_counts": latest.get("prediction_status", pd.Series(dtype=str)).value_counts().to_dict(),
            "signal_counts": latest.get("signal", pd.Series(dtype=str)).value_counts().to_dict(),
        })


_render_champion_results(slots)
