"""Streamlit page: to-close champion predictions for the authoritative 500 symbols.

Open with ``streamlit run app.py`` (auto-discovered under pages/) or
``streamlit run pages/1_Champion_Predictions.py``.
"""
from __future__ import annotations

import io
import json
import os
from typing import Any

import pandas as pd
import requests
import streamlit as st

from market_session_guard import CLOSE, OPEN, is_nse_trading_day
from persistent_store import GoogleDriveStore
from prediction_universe import authoritative_roster
from ui_charts import build_market_breadth_chart, inject_terminal_theme_css, signal_pill_html

GITHUB_REPO = os.getenv("GITHUB_REPO", "andromyth/indian-market-trading")
RETRAIN_WORKFLOW = "retrain_to_close.yml"
PROMOTE_WORKFLOW = "promote_to_close_champion.yml"

PREDICTION_ROOT = ["production_data", "all_nse_minute_predictions"]
CHAMPION_ROOT = "production_data/all_nse_champion"
FOLDER_MIME = "application/vnd.google-apps.folder"


@st.cache_data(ttl=300, show_spinner=False)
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


def _children(store: GoogleDriveStore, parent: str) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    page_token = None
    while True:
        params = {
            "q": f"'{parent}' in parents and trashed = false",
            "spaces": "drive",
            "fields": "nextPageToken,files(id,name,mimeType,modifiedTime)",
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


def _read_bytes(store: GoogleDriveStore, file_id: str) -> bytes:
    raw = store.service.files().get_media(fileId=file_id).execute()
    return raw.read() if hasattr(raw, "read") else bytes(raw)


def _latest_session_folder(store: GoogleDriveStore) -> str | None:
    root = _folder_id(store, PREDICTION_ROOT)
    if not root:
        return None
    for depth in range(3):
        folders = [f for f in _children(store, root) if f.get("mimeType") == FOLDER_MIME]
        folders = [f for f in folders if str(f.get("name") or "").isdigit()]
        if not folders:
            return None
        parent = sorted(folders, key=lambda f: str(f.get("name")))[-1]["id"]
        root = parent
    return root


@st.cache_data(ttl=300, show_spinner=False)
def _load_predictions(slots: int, refresh_revision: int = 0) -> pd.DataFrame:
    del refresh_revision
    store = _store_or_none()
    if store is None:
        return pd.DataFrame()
    session_folder = _latest_session_folder(store)
    if not session_folder:
        return pd.DataFrame()
    roster = set(authoritative_roster())
    files = [
        f for f in _children(store, session_folder)
        if str(f.get("name") or "").startswith("predictions_")
        and str(f.get("name") or "").endswith(".parquet")
    ]
    files = sorted(files, key=lambda f: str(f.get("name")), reverse=True)[: max(1, int(slots))]
    frames: list[pd.DataFrame] = []
    for item in files:
        name = str(item.get("name") or "")
        try:
            frame = pd.read_parquet(io.BytesIO(_read_bytes(store, item["id"])))
        except Exception:
            continue
        if frame.empty or "symbol" not in frame.columns:
            continue
        frame["symbol"] = frame["symbol"].astype(str).str.strip().str.upper().str.replace(".NS", "", regex=False)
        frame = frame.loc[frame["symbol"].isin(roster)].copy()
        frame["slot"] = name[len("predictions_"):-len(".parquet")]
        frames.append(frame)
    if not frames:
        return pd.DataFrame()
    combined = pd.concat(frames, ignore_index=True, sort=False)
    combined = combined.drop_duplicates(["slot", "symbol"], keep="last")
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

refresh_col, slots_col = st.columns([1, 3])
with refresh_col:
    if st.button("↻ Refresh", key="champion_prediction_refresh", type="primary", use_container_width=True):
        _load_predictions.clear()
        _load_champion.clear()
        # Both cached Drive reads feed the results fragment below; clearing them
        # requires a genuine full-app rerun, not a fragment-only refresh.
        st.rerun()
with slots_col:
    slots = st.slider("5-minute slots", 1, 24, 6)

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


@st.fragment(run_every="60s" if _market_open else None, key="champion_results")
def _render_champion_results(slots: int) -> None:
    """Render champion metrics, screener and charts as one sectional view."""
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

    latest_slot = sorted(predictions["slot"].astype(str).unique())[-1]
    latest = predictions.loc[predictions["slot"] == latest_slot].copy()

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
    if "signal" in view:
        screener["Signal"] = view["signal"]
    if "probability_up_session_close" in view:
        screener["P(up)"] = pd.to_numeric(view["probability_up_session_close"], errors="coerce") * 100.0
    if "expected_return_session_close" in view:
        screener["Exp. Move (%)"] = pd.to_numeric(view["expected_return_session_close"], errors="coerce") * 100.0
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

    if "expected_return_session_close" in predictions and "symbol" in predictions:
        st.markdown("#### Multi-Slot Expected Move (%)")
        chart_symbols = sorted(predictions["symbol"].unique().tolist())
        default_symbols = [s for s in ["RELIANCE", "INFY", "TATASTEEL", "SBIN"] if s in chart_symbols]
        selected = st.multiselect("Compare tickers", chart_symbols, default=default_symbols, key="champion_chart_symbols")
        if selected:
            chart = (
                predictions.loc[predictions["symbol"].isin(selected)]
                .sort_values("slot")
                .pivot_table(index="slot", columns="symbol", values="expected_return_session_close")
            )
            st.line_chart(chart * 100)

    with st.expander("Technical metadata", expanded=False):
        st.json({
            "champion": champion,
            "slot": latest_slot,
            "rows": int(len(latest)),
            "status_counts": latest.get("prediction_status", pd.Series(dtype=str)).value_counts().to_dict(),
            "signal_counts": latest.get("signal", pd.Series(dtype=str)).value_counts().to_dict(),
        })


_render_champion_results(slots)
