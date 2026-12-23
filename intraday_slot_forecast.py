"""Direct multi-horizon 5-minute intraday forecaster for unpredicted session slots.

When the live prediction writer lags behind the clock or future slots in the
current NSE session have not been captured yet, carrying a single past slot's
percentage return forward produces stale or linear extrapolations. This module
trains a fast, strictly causal per-symbol multi-horizon ensemble on the symbol's
own historical 5-minute OHLCV sessions (reusing ``features_5m``) to produce:

1. Direct slot forecasts for elapsed slots that already have observed prices.
2. Coherent direct multi-horizon forecasts for future 5-minute slots through
   15:30 IST, predicting each price, cumulative return, and P(up) from the same
   forecast origin and target,
   conditioned on the latest observed intraday state and each target slot's
   time-of-day / remaining horizon.
"""
from __future__ import annotations

from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from features_5m import DEFAULT_WARMUP, FEATURES_5M, make_features_5m, market_features_5m

IST = ZoneInfo("Asia/Kolkata")
OHLCV = ("Open", "High", "Low", "Close", "Volume")
SESSION_OPEN_MIN = 9 * 60 + 15
SESSION_CLOSE_MIN = 15 * 60 + 30
MIN_TRAINING_SESSIONS = 6
MIN_TRAINING_SAMPLES = 250
MAX_TRAINING_SESSIONS = 60
MAX_TRAINING_ROWS = 14_000
TARGET_LOG_RETURN_CLIP = 0.10
BUY_PROB_THRESHOLD = 0.60
SELL_PROB_THRESHOLD = 0.40

# Base intraday features computable from OHLCV + market context without requiring
# historical daily F&O archives inside the dashboard process.
_BASE_FEATURE_COLS = [
    col for col in FEATURES_5M
    if not col.startswith("fno_")
]
_HORIZON_FEATURE_COLS = [
    "horizon_step_minutes",
    "sqrt_horizon_step_minutes",
    "target_minutes_to_close",
    "target_tod_sin",
    "target_tod_cos",
]
FORECAST_FEATURE_COLS = [*_BASE_FEATURE_COLS, *_HORIZON_FEATURE_COLS]


def normalize_5m_ohlcv(frame: pd.DataFrame | None) -> pd.DataFrame:
    """Normalize a 5-minute OHLCV frame into IST-indexed float columns."""
    if frame is None or frame.empty:
        return pd.DataFrame(columns=list(OHLCV), index=pd.DatetimeIndex([], tz=IST, name="Datetime"))
    x = frame.copy()
    if isinstance(x.columns, pd.MultiIndex):
        x.columns = [str(v).strip() for v in x.columns.get_level_values(-1)]
    else:
        x.columns = [str(c).strip() for c in x.columns]
    aliases = {
        "open": "Open",
        "high": "High",
        "low": "Low",
        "close": "Close",
        "adj close": "Close",
        "ltp": "Close",
        "actual_observed_price": "Close",
        "volume": "Volume",
        "vol": "Volume",
        "timestamp": "Timestamp",
        "datetime": "Timestamp",
        "date": "Timestamp",
        "time": "Timestamp",
    }
    x = x.rename(columns={c: aliases.get(str(c).strip().lower(), c) for c in x.columns})
    if x.columns.duplicated().any():
        deduped = pd.DataFrame(index=x.index)
        for col in dict.fromkeys(str(c) for c in x.columns):
            sub = x.loc[:, x.columns.astype(str) == col]
            deduped[col] = sub if isinstance(sub, pd.Series) else sub.bfill(axis=1).iloc[:, 0]
        x = deduped
    if "Timestamp" in x.columns:
        idx = pd.to_datetime(x.pop("Timestamp"), errors="coerce")
    else:
        idx = pd.to_datetime(x.index, errors="coerce")
    idx = pd.DatetimeIndex(idx)
    idx = idx.tz_localize(IST) if idx.tz is None else idx.tz_convert(IST)
    out = pd.DataFrame(index=idx)
    for col in OHLCV:
        out[col] = pd.to_numeric(x[col], errors="coerce").to_numpy() if col in x.columns else np.nan
    out = out.loc[~out.index.isna() & out["Close"].notna() & (out["Close"] > 0)].sort_index()
    out = out.loc[~out.index.duplicated(keep="last")]
    clock = out.index.hour * 60 + out.index.minute
    out = out.loc[(clock >= SESSION_OPEN_MIN) & (clock <= SESSION_CLOSE_MIN)].copy()
    out.index.name = "Datetime"
    return out


def merge_slot_actuals_into_5m_history(
    history_5m: pd.DataFrame,
    slots: list[dict[str, Any]] | None,
) -> pd.DataFrame:
    """Supplement today's 5-minute bars with observed slot snapshot prices."""
    base = normalize_5m_ohlcv(history_5m)
    if not slots:
        return base
    rows: list[dict[str, Any]] = []
    for slot in slots:
        price = pd.to_numeric(slot.get("actual_price"), errors="coerce")
        if pd.isna(price) or float(price) <= 0:
            continue
        ts = pd.to_datetime(slot.get("slot_ist"), errors="coerce")
        if pd.isna(ts):
            continue
        ts = pd.Timestamp(ts)
        ts = ts.tz_localize(IST) if ts.tzinfo is None else ts.tz_convert(IST)
        if ts in base.index:
            continue
        rows.append({
            "Datetime": ts,
            "Open": np.nan,
            "High": np.nan,
            "Low": np.nan,
            "Close": float(price),
            "Volume": np.nan,
        })
    if not rows:
        return base
    extra = pd.DataFrame(rows).set_index("Datetime")
    if base.empty:
        return extra.sort_index()
    combined = pd.concat([base, extra]).sort_index()
    return combined.loc[~combined.index.duplicated(keep="first")]


def _tod_features(ts: pd.Timestamp) -> tuple[float, float, float]:
    clock = ts.hour * 60 + ts.minute
    ang = 2.0 * np.pi * float(np.clip(clock - SESSION_OPEN_MIN, 0, 375)) / 375.0
    mtc = float(max(0, SESSION_CLOSE_MIN - clock))
    return mtc, float(np.sin(ang)), float(np.cos(ang))


def _build_multihorizon_training_table(
    history_5m: pd.DataFrame,
    base_features: pd.DataFrame,
    session_date: Any,
) -> pd.DataFrame:
    """Construct strictly historical multi-horizon (t -> t_k) training rows."""
    completed = history_5m.loc[history_5m.index.date < session_date]
    if completed.empty:
        return pd.DataFrame()
    session_days = sorted({d for d in completed.index.date})[-MAX_TRAINING_SESSIONS:]
    if len(session_days) < MIN_TRAINING_SESSIONS:
        return pd.DataFrame()

    avg_bars = max(1, len(completed.loc[completed.index.date >= session_days[0]]) // max(1, len(session_days)))
    est_pairs_per_day = avg_bars * 10
    day_budget = max(MIN_TRAINING_SESSIONS, min(len(session_days), MAX_TRAINING_ROWS // max(1, est_pairs_per_day // 2)))
    selected_days = session_days[-day_budget:]

    base_arr_cols = [c for c in _BASE_FEATURE_COLS if c in base_features.columns]
    records: list[dict[str, Any]] = []

    for day in selected_days:
        day_bars = completed.loc[completed.index.date == day]
        if len(day_bars) < 35:
            continue
        end_ts = pd.Timestamp(day_bars.index[-1])
        if end_ts.hour * 60 + end_ts.minute < 15 * 60 + 20:
            continue
        close_vals = day_bars["Close"].to_numpy(dtype=float)
        close_end = float(close_vals[-1])
        if not np.isfinite(close_end) or close_end <= 0:
            continue
        day_feats = base_features.reindex(day_bars.index)[base_arr_cols]
        timestamps = list(day_bars.index)
        n_bars = len(timestamps)
        for i in range(6, n_bars - 1, 2):
            p_i = float(close_vals[i])
            if not np.isfinite(p_i) or p_i <= 0:
                continue
            feat_row = day_feats.iloc[i]
            if feat_row.notna().sum() < 10:
                continue
            t_i = pd.Timestamp(timestamps[i])
            remaining_count = (n_bars - 1) - i
            if remaining_count <= 0:
                continue
            if remaining_count <= 10:
                target_offsets = list(range(1, remaining_count + 1))
            else:
                pts = np.unique(np.round(np.linspace(1, remaining_count, 10)).astype(int))
                target_offsets = [int(v) for v in pts if v >= 1]

            feat_dict = {col: float(feat_row[col]) if pd.notna(feat_row[col]) else np.nan for col in base_arr_cols}
            for offset in target_offsets:
                j = i + offset
                p_j = float(close_vals[j])
                if not np.isfinite(p_j) or p_j <= 0:
                    continue
                t_j = pd.Timestamp(timestamps[j])
                step_min = float((t_j - t_i).total_seconds() / 60.0)
                if step_min <= 0:
                    continue
                mtc_j, sin_j, cos_j = _tod_features(t_j)
                sqrt_step = float(np.sqrt(step_min))
                y_path = float(np.clip(np.log(p_j / p_i), -TARGET_LOG_RETURN_CLIP, TARGET_LOG_RETURN_CLIP))
                y_path_rate = float(np.clip(y_path / sqrt_step, -0.03, 0.03))
                records.append({
                    **feat_dict,
                    "horizon_step_minutes": step_min,
                    "sqrt_horizon_step_minutes": sqrt_step,
                    "target_minutes_to_close": mtc_j,
                    "target_tod_sin": sin_j,
                    "target_tod_cos": cos_j,
                    "_y_path": y_path,
                    "_y_path_rate": y_path_rate,
                    "_session_day": day,
                })

    if not records:
        return pd.DataFrame()
    frame = pd.DataFrame(records)
    if len(frame) > MAX_TRAINING_ROWS:
        idx = np.linspace(0, len(frame) - 1, MAX_TRAINING_ROWS, dtype=int)
        frame = frame.iloc[idx].reset_index(drop=True)
    return frame


def _fit_regressor_pair(X: pd.DataFrame, y: np.ndarray) -> tuple[Any, Any]:
    hgb = HistGradientBoostingRegressor(
        loss="squared_error",
        max_iter=85,
        learning_rate=0.05,
        max_leaf_nodes=24,
        min_samples_leaf=20,
        l2_regularization=3.0,
        random_state=42,
    )
    ridge = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", Ridge(alpha=15.0)),
    ])
    hgb.fit(X, y)
    ridge.fit(X, y)
    return hgb, ridge


def _predict_regressor_pair(pair: tuple[Any, Any], X: pd.DataFrame) -> np.ndarray:
    hgb, ridge = pair
    return 0.55 * np.asarray(hgb.predict(X), dtype=float) + 0.45 * np.asarray(ridge.predict(X), dtype=float)


def _signal_from_prediction(
    probability_up: float,
    expected_return: float,
    buy_threshold: float = BUY_PROB_THRESHOLD,
    sell_threshold: float = SELL_PROB_THRESHOLD,
) -> str:
    if probability_up >= buy_threshold and expected_return > 0:
        return "BUY"
    if probability_up <= sell_threshold and expected_return < 0:
        return "SELL"
    return "HOLD"


def forecast_unpredicted_slots(
    history_5m: pd.DataFrame | None,
    slots: list[dict[str, Any]] | None,
    *,
    market_df: pd.DataFrame | None = None,
    now_ist: Any = None,
    buy_threshold: float = BUY_PROB_THRESHOLD,
    sell_threshold: float = SELL_PROB_THRESHOLD,
) -> dict[str, Any]:
    """Populate ``forecast_prediction`` on unpredicted slots after latest stored.

    Mutates ``slots`` in place and returns a summary dictionary. When
    historical 5-minute data is insufficient, leaves ``slots`` untouched so the
    caller's fallback handling remains intact.
    """
    if not slots:
        return {"status": "NO_SLOTS", "forecast_count": 0}

    from horizon_serving import ensure_close_stamped_5m

    cut = pd.Timestamp.now(tz=IST) if now_ist is None else pd.Timestamp(now_ist)
    cut = cut.tz_localize(IST) if cut.tzinfo is None else cut.tz_convert(IST)
    merged_5m = merge_slot_actuals_into_5m_history(ensure_close_stamped_5m(history_5m), slots)
    merged_5m = merged_5m.loc[merged_5m.index <= cut]
    if merged_5m.empty:
        return {"status": "INSUFFICIENT_HISTORY", "forecast_count": 0}

    stored_slots = [item for item in slots if item.get("prediction")]
    latest_stored = stored_slots[-1] if stored_slots else None
    cutoff_iso = latest_stored["slot_ist"] if latest_stored is not None else None

    target_slots = [
        item for item in slots
        if not item.get("prediction")
        and (cutoff_iso is None or str(item.get("slot_ist") or "") > str(cutoff_iso))
    ]
    if not target_slots:
        return {"status": "NO_UNPREDICTED_SLOTS", "forecast_count": 0}

    first_slot_ts = pd.Timestamp(pd.to_datetime(slots[0]["slot_ist"]))
    first_slot_ts = first_slot_ts.tz_localize(IST) if first_slot_ts.tzinfo is None else first_slot_ts.tz_convert(IST)
    session_date = first_slot_ts.date()

    mkt = None
    if market_df is not None and not market_df.empty:
        norm_mkt = ensure_close_stamped_5m(market_df)
        norm_mkt = norm_mkt.loc[norm_mkt.index <= cut]
        if not norm_mkt.empty:
            mkt = market_features_5m(norm_mkt)

    base_features = make_features_5m(merged_5m, mkt=mkt, fno_sym=None, warmup=min(6, DEFAULT_WARMUP))
    train_df = _build_multihorizon_training_table(merged_5m, base_features, session_date)
    if train_df.empty or len(train_df) < MIN_TRAINING_SAMPLES:
        return {
            "status": "INSUFFICIENT_TRAINING_SAMPLES",
            "forecast_count": 0,
            "sample_count": int(len(train_df)),
        }

    usable_cols = [
        col for col in FORECAST_FEATURE_COLS
        if col in train_df.columns and train_df[col].notna().any()
    ]
    if len(usable_cols) < 8:
        return {"status": "INSUFFICIENT_FEATURES", "forecast_count": 0}

    X_train = train_df[usable_cols]
    # 1. Direct step-normalized path regressor: predicts log(Close[t_k] / Close[t_anchor]) / sqrt(step_min)
    #    so short horizons stay naturally scaled while preserving full non-linearity.
    path_pair = _fit_regressor_pair(X_train, train_df["_y_path_rate"].to_numpy(dtype=float))

    # The fallback estimates one origin-to-target log move. Under a symmetric
    # residual model, the implied probability and price use that same move.
    from scipy.special import ndtr

    residual = train_df["_y_path_rate"].to_numpy(float) - _predict_regressor_pair(path_pair, X_train)
    residual_scale = float(np.std(residual, ddof=1))
    if not np.isfinite(residual_scale) or residual_scale <= 0:
        return {"status": "DEGENERATE_TARGETS", "forecast_count": 0}

    today_bars = merged_5m.loc[merged_5m.index.date == session_date]
    if today_bars.empty:
        return {"status": "NO_TODAY_ANCHOR", "forecast_count": 0}
    anchor_ts = pd.Timestamp(today_bars.index[-1])
    if latest_stored is not None:
        latest_ts = pd.Timestamp(pd.to_datetime(latest_stored["slot_ist"]))
        latest_ts = latest_ts.tz_localize(IST) if latest_ts.tzinfo is None else latest_ts.tz_convert(IST)
        if anchor_ts < latest_ts:
            return {"status": "STALE_ANCHOR", "forecast_count": 0}
    slot_by_ts: dict[pd.Timestamp, dict[str, Any]] = {}
    for item in slots:
        ts_val = pd.to_datetime(item.get("slot_ist"), errors="coerce")
        if pd.notna(ts_val):
            ts_ist = pd.Timestamp(ts_val)
            ts_ist = ts_ist.tz_localize(IST) if ts_ist.tzinfo is None else ts_ist.tz_convert(IST)
            slot_by_ts[ts_ist] = item

    def _slot_px(ts_key: pd.Timestamp) -> float | None:
        item = slot_by_ts.get(ts_key)
        if item is not None:
            av = pd.to_numeric(item.get("actual_price"), errors="coerce")
            if pd.notna(av) and float(av) > 0:
                return float(av)
        if ts_key in today_bars.index:
            bv = pd.to_numeric(today_bars["Close"].loc[ts_key], errors="coerce")
            if isinstance(bv, pd.Series):
                bv = bv.iloc[-1]
            if pd.notna(bv) and float(bv) > 0:
                return float(bv)
        return None

    anchor_px_slot = _slot_px(anchor_ts)
    anchor_price = anchor_px_slot if anchor_px_slot is not None else float(today_bars["Close"].iloc[-1])
    anchor_label = anchor_ts.strftime("%H:%M IST")
    if anchor_ts not in base_features.index:
        return {"status": "NO_ANCHOR_FEATURES", "forecast_count": 0}

    def _make_row(state_ts: pd.Timestamp, target_ts: pd.Timestamp) -> dict[str, Any]:
        mtc_target, sin_target, cos_target = _tod_features(target_ts)
        step_min = float(max(5.0, (target_ts - state_ts).total_seconds() / 60.0))
        sqrt_step = float(np.sqrt(step_min))
        state_vec = base_features.loc[state_ts]
        return {
            col: (
                step_min if col == "horizon_step_minutes"
                else sqrt_step if col == "sqrt_horizon_step_minutes"
                else mtc_target if col == "target_minutes_to_close"
                else sin_target if col == "target_tod_sin"
                else cos_target if col == "target_tod_cos"
                else (float(state_vec[col]) if col in state_vec.index and pd.notna(state_vec[col]) else np.nan)
            )
            for col in usable_cols
        }

    inference_rows: list[dict[str, Any]] = []
    meta_rows: list[dict[str, Any]] = []
    for item in target_slots:
        slot_ts = pd.Timestamp(pd.to_datetime(item["slot_ist"]))
        slot_ts = slot_ts.tz_localize(IST) if slot_ts.tzinfo is None else slot_ts.tz_convert(IST)
        actual_val = pd.to_numeric(item.get("actual_price"), errors="coerce")
        has_actual = bool(pd.notna(actual_val) and float(actual_val) > 0 and slot_ts in base_features.index)

        if has_actual:
            state_ts = slot_ts
            state_price = float(actual_val)
            target_ts = slot_ts.normalize() + pd.Timedelta(hours=15, minutes=30)
            is_direct_lagging = True
        else:
            state_ts = anchor_ts
            state_price = anchor_price
            target_ts = slot_ts
            is_direct_lagging = False

        if state_ts not in base_features.index or target_ts <= state_ts:
            continue
        inference_rows.append(_make_row(state_ts, target_ts))
        meta_rows.append({
            "slot_item": item,
            "state_price": state_price,
            "origin": state_ts,
            "target": target_ts,
            "is_direct_lagging": is_direct_lagging,
            "is_prior_slot": False,
            "source_label": slot_ts.strftime("%H:%M IST") if is_direct_lagging else anchor_label,
        })

    # Also compute T-5m (+5m) forecasts for elapsed slots up to anchor_ts so arriving
    # slots retain the T-5m target price in the table.
    for slot_ts, item in slot_by_ts.items():
        if slot_ts > anchor_ts:
            continue
        prev_ts = slot_ts - pd.Timedelta(minutes=5)
        if prev_ts.date() != session_date or prev_ts not in base_features.index:
            continue
        prev_px = _slot_px(prev_ts)
        if prev_px is None or not np.isfinite(prev_px) or prev_px <= 0:
            continue
        inference_rows.append(_make_row(prev_ts, slot_ts))
        meta_rows.append({
            "slot_item": item,
            "state_price": prev_px,
            "origin": prev_ts,
            "target": slot_ts,
            "is_direct_lagging": False,
            "is_prior_slot": True,
            "source_label": prev_ts.strftime("%H:%M IST"),
        })

    if not inference_rows:
        return {"status": "NO_INFERENCE_ROWS", "forecast_count": 0}

    X_pred = pd.DataFrame(inference_rows, columns=usable_cols)
    path_rate = _predict_regressor_pair(path_pair, X_pred)
    pred_path_log = path_rate * X_pred["sqrt_horizon_step_minutes"].to_numpy(dtype=float)
    probabilities = np.clip(ndtr(path_rate / residual_scale), 0.01, 0.99)

    forecast_count = 0
    for idx, meta in enumerate(meta_rows):
        item = meta["slot_item"]
        state_price = meta["state_price"]
        path_ret = float(np.expm1(np.clip(pred_path_log[idx], -TARGET_LOG_RETURN_CLIP, TARGET_LOG_RETURN_CLIP)))
        p_up = float(probabilities[idx])
        target_price = state_price * (1.0 + path_ret)
        minutes = int((meta["target"] - meta["origin"]).total_seconds() // 60)
        if meta["is_prior_slot"]:
            item["prior_slot_forecast"] = {
                "prediction_status": "MODEL_FORECAST",
                "status_label": f"FORECAST +5m · {meta['origin']:%H:%M}",
                "probability_up": p_up,
                "expected_return": path_ret,
                "predicted_price": target_price,
                "reference_price": state_price,
                "horizon_minutes": minutes,
                "minutes_ahead": minutes,
                "horizon": f"h{minutes}",
                "issued_at": meta["origin"].isoformat(),
                "target_ts": meta["target"].isoformat(),
                "return_basis": "forecast_origin",
                "model_family": "direct_multihorizon_5m_hgb_ridge",
            }
            continue
        lagging = meta["is_direct_lagging"]
        advisory = _signal_from_prediction(p_up, path_ret, buy_threshold, sell_threshold)
        item["forecast_prediction"] = {
            "prediction_status": "MODEL_FORECAST",
            "signal": "HOLD",
            "advisory_signal": advisory,
            "execution_gate": "GATE_FAIL",
            "probability_up": p_up,
            "expected_return": path_ret,
            "predicted_price": target_price,
            "projected_slot_price": state_price if lagging else target_price,
            "reference_price": state_price,
            "horizon_minutes": minutes,
            "minutes_ahead": minutes,
            "horizon": "session_close" if lagging else f"h{minutes}",
            "issued_at": meta["origin"].isoformat(),
            "target_ts": meta["target"].isoformat(),
            "return_basis": "slot_price" if lagging else "forecast_origin",
            "model_family": "direct_multihorizon_5m_hgb_ridge",
        }
        item["forecast_from_label"] = meta["source_label"]
        forecast_count += 1

    return {
        "status": "OK",
        "forecast_count": forecast_count,
        "anchor_ist": anchor_ts.isoformat(),
        "anchor_label": anchor_label,
        "training_rows": int(len(train_df)),
        "training_sessions": int(train_df["_session_day"].nunique()),
    }
