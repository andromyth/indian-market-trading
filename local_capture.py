"""Local on-demand and fixture ALL-NSE 5m capture store.

Provides a local Drive-compatible snapshot + prediction store so a fresh clone
without Google Drive credentials can run an on-demand 5-minute capture or load
a clearly labelled local fixture capture for Live Desk and Paper Trading.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import production_model as pm

REPO_ROOT = Path(__file__).resolve().parent
LOCAL_CAPTURE_DIR = REPO_ROOT / "data" / "local_capture"
FIXTURE_CAPTURE_DIR = REPO_ROOT / "fixtures" / "all_nse_capture"

DEFAULT_CAPTURE_SYMBOLS = [
    "RELIANCE",
    "TCS",
    "HDFCBANK",
    "INFY",
    "ICICIBANK",
    "SBIN",
    "BHARTIARTL",
    "BPCL",
    "BANKBARODA",
    "ADANIENT",
    "INDUSINDBK",
    "TMPV",
    "ETERNAL",
]


def _normalize_symbols_list(symbols: list[str] | None) -> list[str]:
    base = symbols or list(DEFAULT_CAPTURE_SYMBOLS)
    out = []
    seen = set()
    for s in base:
        clean = str(s or "").strip().upper().replace(".NS", "").replace(".BO", "")
        if clean and clean not in seen:
            seen.add(clean)
            out.append(clean)
    return out


def run_local_capture(
    symbols: list[str] | None = None,
    *,
    out_dir: Path = LOCAL_CAPTURE_DIR,
    period: str = "10d",
    interval: str = "5m",
    allow_stale_model: bool = False,
    price_frames: dict[str, pd.DataFrame] | None = None,
    market_df: pd.DataFrame | None = None,
    as_of: Any = None,
    is_fixture: bool = False,
) -> dict[str, Any]:
    """Run an on-demand 5m capture + model inference and persist Drive-schema files locally."""
    from data_fetcher import _normalize_historical_frame, get_historical
    from nse_data_layer import resolve_symbol_alias

    target_symbols = _normalize_symbols_list(symbols)
    batch_frames: dict[str, pd.DataFrame] = {}
    if price_frames is None or market_df is None:
        try:
            import yfinance as yf

            tickers = [
                f"{resolve_symbol_alias(s)}.NS" for s in target_symbols
            ] + (["^NSEI"] if market_df is None else [])
            raw = yf.download(
                tickers,
                period=period,
                interval=interval,
                auto_adjust=False,
                progress=False,
                group_by="ticker",
                threads=True,
            )
            if raw is not None and not raw.empty:
                if isinstance(raw.columns, pd.MultiIndex):
                    level0 = set(map(str, raw.columns.get_level_values(0)))
                    for s in target_symbols:
                        t = f"{resolve_symbol_alias(s)}.NS"
                        if t in level0:
                            batch_frames[s] = _normalize_historical_frame(raw[t].dropna(how="all"))
                    if market_df is None and "^NSEI" in level0:
                        market_df = _normalize_historical_frame(raw["^NSEI"].dropna(how="all"))
                elif len(tickers) == 1:
                    batch_frames[target_symbols[0]] = _normalize_historical_frame(raw)
        except Exception:
            pass

    if market_df is None or (isinstance(market_df, pd.DataFrame) and market_df.empty):
        market_df = get_historical("^NSEI", period=period, interval=interval)

    items: list[dict[str, Any]] = []
    latest_prices: dict[str, float] = {}
    latest_ts_by_sym: dict[str, pd.Timestamp] = {}

    for sym in target_symbols:
        if price_frames is not None:
            df = price_frames.get(sym, pd.DataFrame())
        elif sym in batch_frames and not batch_frames[sym].empty:
            df = batch_frames[sym]
        else:
            df = get_historical(f"{sym}.NS", period=period, interval=interval)
        norm = pm._normalize_price_frame(df)
        if norm.empty or len(norm) < 25:
            continue
        idx = pd.DatetimeIndex(pd.to_datetime(norm.index, errors="coerce"))
        if idx.tz is None:
            idx = idx.tz_localize("Asia/Kolkata")
        else:
            idx = idx.tz_convert("Asia/Kolkata")
        norm.index = idx
        if as_of is not None:
            cutoff = pd.Timestamp(as_of)
            cutoff = cutoff.tz_localize("Asia/Kolkata") if cutoff.tzinfo is None else cutoff.tz_convert("Asia/Kolkata")
            norm = norm.loc[norm.index <= cutoff]
        if norm.empty:
            continue
        close_val = pd.to_numeric(norm["Close"], errors="coerce").dropna()
        if close_val.empty:
            continue
        latest_prices[sym] = float(close_val.iloc[-1])
        latest_ts_by_sym[sym] = pd.Timestamp(norm.index[-1])
        items.append({
            "symbol": sym,
            "price_df": norm,
            "market_df": market_df,
            "matched_news": [],
            "announcements": [],
            "event_risk": 0.0,
            "fo": {},
            "decision_ts": str(norm.index[-1]),
        })

    if not items:
        raise RuntimeError("No usable 5m bars available for any requested symbol.")

    cycle_ts = max(latest_ts_by_sym.values())
    if as_of is not None:
        cycle_ts = pd.Timestamp(as_of)
        cycle_ts = cycle_ts.tz_localize("Asia/Kolkata") if cycle_ts.tzinfo is None else cycle_ts.tz_convert("Asia/Kolkata")
    minute_key = cycle_ts.strftime("%Y%m%d_%H%M")
    day_parts = (cycle_ts.strftime("%Y"), cycle_ts.strftime("%m"), cycle_ts.strftime("%d"))

    feature_frame = pm.build_feature_rows(items)
    preds = pm.predict(
        feature_frame,
        allow_stale_model=allow_stale_model,
        now=cycle_ts.tz_convert("UTC"),
    )

    snap_dir = Path(out_dir) / "all_universe_minute_snapshots" / day_parts[0] / day_parts[1] / day_parts[2]
    pred_dir = Path(out_dir) / "all_nse_minute_predictions" / day_parts[0] / day_parts[1] / day_parts[2]
    snap_dir.mkdir(parents=True, exist_ok=True)
    pred_dir.mkdir(parents=True, exist_ok=True)

    snap_path = snap_dir / f"snapshot_{minute_key}.parquet"
    snap_manifest_path = snap_dir / f"manifest_{minute_key}.json"
    pred_path = pred_dir / f"predictions_{minute_key}.parquet"
    pred_manifest_path = pred_dir / f"manifest_{minute_key}.json"

    source_tag = "LOCAL_FIXTURE" if is_fixture else "LOCAL_ON_DEMAND_CAPTURE"

    snap_rows = []
    pred_rows = []
    for p in preds:
        sym = str(p["symbol"])
        obs_ts = latest_ts_by_sym[sym]
        obs_utc = obs_ts.tz_convert("UTC").isoformat()
        price = latest_prices[sym]
        horizon_min = int(p.get("horizon_minutes") or 15)
        exp_ret = p.get("expected_return")
        pred_close = (
            float(price * (1.0 + float(exp_ret)))
            if exp_ret is not None and np.isfinite(float(exp_ret))
            else np.nan
        )
        snap_rows.append({
            "symbol": sym,
            "instrument_code": f"NSE_LOCAL_{sym}",
            "quote_status": "PASS",
            "actual_observed_price": price,
            "quote_observed_at_utc": obs_utc,
            "cycle_minute_ist": cycle_ts.isoformat(),
            "source": source_tag,
        })
        pred_rows.append({
            "symbol": sym,
            "prediction_status": "PREDICTED",
            "signal": p["signal"],
            "probability_up_session_close": p["probability_up"],
            "probability_up_30m": p["probability_up"],
            "expected_return_session_close": exp_ret,
            "expected_return_30m": exp_ret,
            "horizon_minutes": horizon_min,
            "minutes_to_close": horizon_min,
            "target_timestamp": p["signal_horizon_end"],
            "snapshot_minute_ist": obs_ts.isoformat(),
            "confidence": p["confidence"],
            "data_readiness_score": p["data_readiness_score"],
            "model_version": f"{p['model_role']}_{p['prediction_horizon']}",
            "model_target": p["target"],
            "prediction_horizon": p["prediction_horizon"],
            "forecast_target_timestamp_utc": pd.Timestamp(p["signal_horizon_end"]).tz_convert("UTC").isoformat(),
            "actual_market_value": price,
            "actual_observed_at_utc": obs_utc,
            "actual_quote_status": "PASS",
            "actual_quote_age_seconds": 0.0,
            "reference_price": price,
            "reference_price_source": "ACTUAL_MARKET_VALUE",
            "predicted_price_session_close": pred_close,
            "predicted_price_session_close_calibrated": pred_close,
            "source_snapshot_drive_path": str(snap_path),
            "error": "",
        })

    import os

    tmp_snap = snap_path.with_name(f".{snap_path.name}.{os.getpid()}.tmp.parquet")
    tmp_pred = pred_path.with_name(f".{pred_path.name}.{os.getpid()}.tmp.parquet")
    pd.DataFrame(snap_rows).to_parquet(tmp_snap, index=False)
    os.replace(tmp_snap, snap_path)
    pd.DataFrame(pred_rows).to_parquet(tmp_pred, index=False)
    os.replace(tmp_pred, pred_path)

    snap_manifest = {
        "status": "STORED",
        "snapshot_persisted": True,
        "cycle_minute_ist": cycle_ts.isoformat(),
        "snapshot_drive_path": str(snap_path),
        "expected_symbol_count": len(target_symbols),
        "symbol_count": len(snap_rows),
        "source": source_tag,
        "is_fixture": bool(is_fixture),
    }
    pred_manifest = {
        "status": "STORED",
        "cycle_minute_ist": cycle_ts.isoformat(),
        "prediction_count": len(pred_rows),
        "model_role": preds[0]["model_role"],
        "prediction_horizon": preds[0]["prediction_horizon"],
        "source": source_tag,
        "is_fixture": bool(is_fixture),
    }
    tmp_snap_manifest = snap_manifest_path.with_name(f".{snap_manifest_path.name}.{os.getpid()}.tmp")
    tmp_snap_manifest.write_text(json.dumps(snap_manifest, indent=2), encoding="utf-8")
    os.replace(tmp_snap_manifest, snap_manifest_path)
    tmp_pred_manifest = pred_manifest_path.with_name(f".{pred_manifest_path.name}.{os.getpid()}.tmp")
    tmp_pred_manifest.write_text(json.dumps(pred_manifest, indent=2), encoding="utf-8")
    os.replace(tmp_pred_manifest, pred_manifest_path)

    return {
        "status": "STORED",
        "cycle_minute_ist": cycle_ts.isoformat(),
        "minute_key": minute_key,
        "symbol_count": len(pred_rows),
        "snapshot_path": str(snap_path),
        "predictions_path": str(pred_path),
        "source": source_tag,
        "is_fixture": bool(is_fixture),
        "signals": {
            sig: sum(1 for r in pred_rows if r["signal"] == sig)
            for sig in ("BUY", "SELL", "HOLD")
        },
    }


def _iter_recent_day_manifests(snap_root: Path) -> list[Path]:
    """Enumerate snapshot manifests in newest-session-day order without full-tree rglob."""
    day_dirs: list[Path] = []
    for y_dir in sorted((p for p in snap_root.iterdir() if p.is_dir() and p.name.isdigit()), key=lambda p: p.name, reverse=True):
        for m_dir in sorted((p for p in y_dir.iterdir() if p.is_dir() and p.name.isdigit()), key=lambda p: p.name, reverse=True):
            for d_dir in sorted((p for p in m_dir.iterdir() if p.is_dir() and p.name.isdigit()), key=lambda p: p.name, reverse=True):
                day_dirs.append(d_dir)
    if not day_dirs:
        return sorted(snap_root.rglob("manifest_*.json"), key=lambda p: p.name, reverse=True)
    manifests: list[Path] = []
    for d_dir in day_dirs:
        day_manifests = sorted(d_dir.glob("manifest_*.json"), key=lambda p: p.name, reverse=True)
        manifests.extend(day_manifests)
    return manifests


def load_latest_local_capture(
    search_dirs: tuple[Path, ...] = (LOCAL_CAPTURE_DIR, FIXTURE_CAPTURE_DIR),
) -> dict[str, Any] | None:
    """Load the newest local on-demand or fixture capture in app.py's snapshot format."""
    for base in search_dirs:
        base_path = Path(base)
        snap_root = base_path / "all_universe_minute_snapshots"
        pred_root = base_path / "all_nse_minute_predictions"
        if not snap_root.exists() or not pred_root.exists():
            continue
        manifests = _iter_recent_day_manifests(snap_root)
        for snap_manifest_path in manifests:
            m = re.fullmatch(r"manifest_(\d{8}_\d{4})\.json", snap_manifest_path.name)
            if not m:
                continue
            minute_key = m.group(1)
            snap_path = snap_manifest_path.with_name(f"snapshot_{minute_key}.parquet")
            rel_day = snap_manifest_path.relative_to(snap_root).parent
            pred_path = pred_root / rel_day / f"predictions_{minute_key}.parquet"
            pred_manifest_path = pred_root / rel_day / f"manifest_{minute_key}.json"
            if not snap_path.is_file() or not pred_path.is_file():
                continue
            try:
                snap_manifest = json.loads(snap_manifest_path.read_text(encoding="utf-8"))
                pred_manifest = (
                    json.loads(pred_manifest_path.read_text(encoding="utf-8"))
                    if pred_manifest_path.is_file()
                    else {}
                )
                quote_df = pd.read_parquet(snap_path)
                pred_df = pd.read_parquet(pred_path)
            except Exception:
                continue
            if quote_df.empty or pred_df.empty:
                continue

            pred_df["_prediction_row_stored"] = True
            view = quote_df.merge(
                pred_df.drop(columns=[c for c in ("cycle_minute_ist",) if c in pred_df.columns]),
                on="symbol",
                how="left",
            )
            view["_prediction_row_stored"] = view["_prediction_row_stored"].fillna(False).astype(bool)
            view["capture_complete"] = True
            view["snapshot_stored"] = True
            view["prediction_stored"] = view["_prediction_row_stored"]
            view["prediction_snapshot_link_status"] = "MATCHED_TO_SNAPSHOT_QUOTE"
            is_fixture = bool(snap_manifest.get("is_fixture") or base_path == FIXTURE_CAPTURE_DIR)
            return {
                "status": "OK",
                "session_date": f"{minute_key[:4]}-{minute_key[4:6]}-{minute_key[6:8]}",
                "cycle_minute_ist": snap_manifest.get("cycle_minute_ist"),
                "snapshot_file_name": snap_path.name,
                "prediction_file_name": pred_path.name,
                "prediction_manifest": pred_manifest,
                "snapshot_manifest": snap_manifest,
                "rows": view,
                "source_mode": "LOCAL_FIXTURE" if is_fixture else "LOCAL_ON_DEMAND_CAPTURE",
                "is_fixture": is_fixture,
            }
    return None


def load_local_session_slots(
    selected_symbol: str,
    search_dirs: tuple[Path, ...] = (LOCAL_CAPTURE_DIR, FIXTURE_CAPTURE_DIR),
) -> dict[str, Any] | None:
    """Build a slot-table payload from local capture files for fresh clones without Drive."""
    latest = load_latest_local_capture(search_dirs=search_dirs)
    if latest is None:
        return None
    canonical = str(selected_symbol or "").strip().upper().replace(".NS", "").replace(".BO", "")
    session_date = str(latest.get("session_date") or "").strip()

    slots: list[dict[str, Any]] = []
    seen_minute_keys: set[str] = set()
    rel_day_parts = session_date.split("-") if len(session_date) == 10 else []

    if len(rel_day_parts) == 3:
        y, m, d = rel_day_parts
        for base in search_dirs:
            base_path = Path(base)
            snap_day_dir = base_path / "all_universe_minute_snapshots" / y / m / d
            pred_day_dir = base_path / "all_nse_minute_predictions" / y / m / d
            if not snap_day_dir.is_dir() or not pred_day_dir.is_dir():
                continue
            for pred_path in sorted(pred_day_dir.glob("predictions_*.parquet")):
                match = re.fullmatch(r"predictions_(\d{8}_\d{4})\.parquet", pred_path.name)
                if not match:
                    continue
                minute_key = match.group(1)
                if minute_key in seen_minute_keys:
                    continue
                snap_path = snap_day_dir / f"snapshot_{minute_key}.parquet"
                if not snap_path.is_file():
                    continue
                try:
                    pred_df = pd.read_parquet(pred_path)
                    quote_df = pd.read_parquet(snap_path)
                except Exception:
                    continue
                if pred_df.empty or "symbol" not in pred_df.columns:
                    continue
                sym_pred = pred_df.loc[pred_df["symbol"].astype(str).str.upper().eq(canonical)]
                if sym_pred.empty:
                    continue
                r = sym_pred.iloc[-1]
                snap_sym = quote_df.loc[quote_df["symbol"].astype(str).str.upper().eq(canonical)] if "symbol" in quote_df.columns else pd.DataFrame()
                obs_price_raw = r.get("actual_market_value")
                if pd.isna(pd.to_numeric(pd.Series([obs_price_raw]), errors="coerce").iloc[0]) and not snap_sym.empty:
                    obs_price_raw = snap_sym.iloc[-1].get("actual_observed_price")
                actual_price = pd.to_numeric(obs_price_raw, errors="coerce")
                actual_val = float(actual_price) if pd.notna(actual_price) else None
                cycle_ts = pd.to_datetime(
                    r.get("snapshot_minute_ist") or f"{minute_key[:8]} {minute_key[9:11]}:{minute_key[11:13]}",
                    errors="coerce",
                )
                if pd.isna(cycle_ts):
                    continue
                cycle_ts = cycle_ts.tz_localize("Asia/Kolkata") if cycle_ts.tzinfo is None else cycle_ts.tz_convert("Asia/Kolkata")
                target_ts_raw = r.get("target_timestamp") or ""
                horizon_label = str(r.get("prediction_horizon") or r.get("model_target") or "session_close")
                seen_minute_keys.add(minute_key)
                slots.append({
                    "slot_ist": cycle_ts.isoformat(),
                    "minute_key": minute_key,
                    "slot_label": cycle_ts.strftime("%H:%M IST"),
                    "horizon_minutes": int(pd.to_numeric(r.get("horizon_minutes"), errors="coerce") or 15),
                    "is_upcoming": False,
                    "is_lagging": False,
                    "prediction": {
                        "symbol": canonical,
                        "issued_at": cycle_ts.isoformat(),
                        "horizon": horizon_label,
                        "prediction_horizon": horizon_label,
                        "target_ts": str(target_ts_raw),
                        "prediction_status": str(r.get("prediction_status") or "PREDICTED"),
                        "signal": str(r.get("signal") or "HOLD"),
                        "probability_up": pd.to_numeric(r.get("probability_up_session_close"), errors="coerce"),
                        "expected_return": pd.to_numeric(r.get("expected_return_session_close"), errors="coerce"),
                        "horizon_minutes": pd.to_numeric(r.get("horizon_minutes"), errors="coerce"),
                        "minutes_to_close": pd.to_numeric(r.get("minutes_to_close"), errors="coerce"),
                        "target_timestamp": str(target_ts_raw),
                        "model_version": str(r.get("model_version") or ""),
                        "data_readiness_score": r.get("data_readiness_score"),
                        "actual_market_value": actual_val,
                        "reference_price": pd.to_numeric(r.get("reference_price"), errors="coerce"),
                        "reference_price_source": str(r.get("reference_price_source") or ""),
                        "predicted_price": pd.to_numeric(r.get("predicted_price_session_close"), errors="coerce"),
                    },
                    "actual_price": actual_val,
                    "file_stored": True,
                    "manifest_status": "STORED",
                    "prediction_stored": True,
                    "snapshot_stored": True,
                    "prediction_snapshot_link_status": "MATCHED_TO_SNAPSHOT_QUOTE",
                })

    if not slots:
        rows = latest.get("rows")
        if rows is None or rows.empty:
            return None
        sym_rows = rows.loc[rows["symbol"].astype(str).str.upper().eq(canonical)]
        if sym_rows.empty:
            return None
        r = sym_rows.iloc[0]
        cycle_ts = pd.to_datetime(latest.get("cycle_minute_ist"), errors="coerce")
        if pd.isna(cycle_ts):
            return None
        cycle_ts = cycle_ts.tz_localize("Asia/Kolkata") if cycle_ts.tzinfo is None else cycle_ts.tz_convert("Asia/Kolkata")
        minute_key = cycle_ts.strftime("%Y%m%d_%H%M")
        actual_price = pd.to_numeric(r.get("actual_observed_price"), errors="coerce")
        actual_val = float(actual_price) if pd.notna(actual_price) else None
        target_ts_raw = str(r.get("target_timestamp") or "")
        horizon_label = str(r.get("prediction_horizon") or r.get("model_target") or "session_close")
        slots = [{
            "slot_ist": cycle_ts.isoformat(),
            "minute_key": minute_key,
            "slot_label": cycle_ts.strftime("%H:%M IST"),
            "horizon_minutes": int(pd.to_numeric(r.get("horizon_minutes"), errors="coerce") or 15),
            "is_upcoming": False,
            "is_lagging": False,
            "prediction": {
                "symbol": canonical,
                "issued_at": cycle_ts.isoformat(),
                "horizon": horizon_label,
                "prediction_horizon": horizon_label,
                "target_ts": target_ts_raw,
                "prediction_status": str(r.get("prediction_status") or "PREDICTED"),
                "signal": str(r.get("signal") or "HOLD"),
                "probability_up": pd.to_numeric(r.get("probability_up_session_close"), errors="coerce"),
                "expected_return": pd.to_numeric(r.get("expected_return_session_close"), errors="coerce"),
                "horizon_minutes": pd.to_numeric(r.get("horizon_minutes"), errors="coerce"),
                "minutes_to_close": pd.to_numeric(r.get("minutes_to_close"), errors="coerce"),
                "target_timestamp": target_ts_raw,
                "model_version": str(r.get("model_version") or ""),
                "data_readiness_score": r.get("data_readiness_score"),
                "actual_market_value": actual_val,
                "reference_price": pd.to_numeric(r.get("reference_price"), errors="coerce"),
                "reference_price_source": str(r.get("reference_price_source") or ""),
                "predicted_price": pd.to_numeric(r.get("predicted_price_session_close"), errors="coerce"),
            },
            "actual_price": actual_val,
            "file_stored": True,
            "manifest_status": "STORED",
            "prediction_stored": True,
            "snapshot_stored": True,
            "prediction_snapshot_link_status": "MATCHED_TO_SNAPSHOT_QUOTE",
        }]

    slots.sort(key=lambda item: str(item.get("slot_ist") or ""))
    return {
        "status": "OK",
        "session_date": session_date,
        "slots": slots,
        "total_slots": len(slots),
        "retained_after_close": False,
        "source_mode": latest.get("source_mode"),
        "is_fixture": bool(latest.get("is_fixture")),
        "forecast_meta": {"status": str(latest.get("source_mode") or "LOCAL_CAPTURE")},
    }
