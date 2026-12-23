"""Dashboard and live-serving bridge for the pooled multi-horizon v2 bundle.

Loads a promoted horizon bundle from Google Drive (``production_data/all_nse_horizon_champion``
or ``production_data/all_nse_champion`` if it was trained with ``--horizon-model``) and
evaluates ``slot_curve.curve_from_features`` + ``session_table_v2.BundleScorer`` into the
dashboard's slot list format.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

import features_5m_v2 as F2
import session_table_v2 as T
import slot_curve
from intraday_slot_forecast import normalize_5m_ohlcv

HORIZON_CHAMPION_PREFIX = "production_data/all_nse_horizon_champion"
TO_CLOSE_CHAMPION_PREFIX = "production_data/all_nse_champion"
IST = T.IST


def ensure_close_stamped_5m(df: pd.DataFrame | None) -> pd.DataFrame:
    """Normalize a 5-minute OHLCV frame and convert OPEN-stamped sessions (09:15 start) to CLOSE-stamped (09:20 start)."""
    x = normalize_5m_ohlcv(df)
    if x.empty:
        return x
    sess = x.index.tz_convert(IST).normalize()
    first_min = (x.index.hour * 60 + x.index.minute).to_series(index=x.index).groupby(sess).transform("min")
    open_stamped = first_min == (9 * 60 + 15)
    if open_stamped.any():
        shifted = x.index + pd.Timedelta(minutes=5)
        x = x.copy()
        x.index = x.index.where(~open_stamped, shifted)
        x.index.name = "Datetime"
        clock = x.index.hour * 60 + x.index.minute
        x = x.loc[(clock >= 9 * 60 + 20) & (clock <= 15 * 60 + 30)]
        x = x.sort_index()
        x = x.loc[~x.index.duplicated(keep="last")]
    return x


def load_horizon_bundle_from_drive(
    prefixes: tuple[str, ...] = (HORIZON_CHAMPION_PREFIX, TO_CLOSE_CHAMPION_PREFIX),
) -> tuple[dict[str, Any] | None, dict[str, Any] | None, str]:
    """Load the first verified ``horizon_model=True`` champion bundle from Google Drive."""
    import daily_cycle as D
    from nse_trading_calendar import is_nse_trading_day

    last_err = "no horizon champion configured"
    for prefix in prefixes:
        try:
            store = D.make_drive_store(prefix)
            champ, bundle, err = D.load_champion_bundle(store)
        except Exception as exc:  # noqa: BLE001 - dashboard must fall back cleanly
            last_err = f"{prefix}: {type(exc).__name__}: {exc}"
            continue
        if err or not bundle or "close" not in bundle:
            last_err = f"{prefix}: {err or 'missing close model'}"
            continue
        deploy = bundle["close"]
        if not deploy.get("horizon_model"):
            last_err = f"{prefix}: bundle is to-close only (horizon_model=False)"
            continue
        try:
            today = pd.Timestamp.now(tz=IST).normalize()
            trained = pd.Timestamp(champ["trained_through"], tz=IST)
            pending = pd.date_range(trained + pd.Timedelta(days=1), today - pd.Timedelta(days=1))
            dates = [d.date().isoformat() for d in pending if is_nse_trading_day(d.date())]
            policy = D.serving_policy(champ, dates, D.read_ledger(store))
            champ = {**champ, "horizon_serving_mode": policy["horizons"]["close"]["mode"]}
        except Exception:
            champ = {**champ, "horizon_serving_mode": "HOLD"}
        return champ, deploy, "OK"
    return None, None, last_err


def _slice_symbol_frame(
    frame: pd.DataFrame | None,
    symbol: str,
    *,
    is_context: bool = False,
    ctx_cols: list[str] | None = None,
) -> pd.DataFrame | None:
    if frame is None or len(frame) == 0:
        return None
    if is_context:
        return F2.prepare_ctx_multi([frame], symbol, ctx_cols or None)
    return F2.prepare_fno(frame, symbol)


def _slot_observed_price(item: dict[str, Any] | None) -> float | None:
    """Return the slot's observed market price (live quote snapshot or non-chained prediction price)."""
    if not item:
        return None
    actual = pd.to_numeric(item.get("actual_price"), errors="coerce")
    if pd.notna(actual) and float(actual) > 0:
        return float(actual)
    pred = item.get("prediction") or {}
    if not pred:
        return None
    amv = pd.to_numeric(pred.get("actual_market_value"), errors="coerce")
    if pd.notna(amv) and float(amv) > 0:
        return float(amv)
    ref_src = str(pred.get("reference_price_source") or "").strip().upper()
    if ref_src != "PREVIOUS_PREDICTED_CLOSE":
        ref = pd.to_numeric(pred.get("reference_price"), errors="coerce")
        if pd.notna(ref) and float(ref) > 0:
            return float(ref)
    return None


def _parse_slot_ts(item: dict[str, Any]) -> pd.Timestamp | None:
    ts = pd.to_datetime(item.get("slot_ist"), errors="coerce")
    if pd.isna(ts):
        return None
    ts = pd.Timestamp(ts)
    return ts.tz_localize(IST) if ts.tzinfo is None else ts.tz_convert(IST)


def _ts_in_tz(ts: pd.Timestamp, tz: Any) -> pd.Timestamp:
    t = pd.Timestamp(ts)
    if tz is None:
        return t.tz_localize(None) if t.tzinfo is not None else t
    return t.tz_localize(tz) if t.tzinfo is None else t.tz_convert(tz)


def _slot_base_price(
    slot_item: dict[str, Any] | None,
    open_px_val: float | None,
    today_bars: pd.DataFrame,
    ts: pd.Timestamp,
    *,
    is_open_slot: bool = False,
) -> float | None:
    """Resolve the canonical observed price for a slot, preferring Drive actual_price over bar Close."""
    if is_open_slot:
        return (
            float(open_px_val)
            if open_px_val is not None and np.isfinite(open_px_val) and float(open_px_val) > 0
            else None
        )
    if slot_item is not None:
        actual = pd.to_numeric(slot_item.get("actual_price"), errors="coerce")
        if pd.notna(actual) and float(actual) > 0:
            return float(actual)
    if not today_bars.empty:
        bar_key = _ts_in_tz(ts, today_bars.index.tz)
        if bar_key in today_bars.index:
            bar_px = pd.to_numeric(today_bars["Close"].loc[bar_key], errors="coerce")
            if isinstance(bar_px, pd.Series):
                bar_px = bar_px.iloc[-1]
            if pd.notna(bar_px) and float(bar_px) > 0:
                return float(bar_px)
    return _slot_observed_price(slot_item)


def _latest_stored_slot_ts(slots: list[dict[str, Any]]) -> pd.Timestamp | None:
    latest: pd.Timestamp | None = None
    for item in slots:
        if not item.get("prediction"):
            continue
        ts = _parse_slot_ts(item)
        if ts is not None and (latest is None or ts > latest):
            latest = ts
    return latest


def _merge_slot_prices_into_bars(
    bars: pd.DataFrame,
    slots: list[dict[str, Any]],
    open_ts: pd.Timestamp,
    now_ts: pd.Timestamp,
    open_px_val: float | None,
) -> pd.DataFrame:
    """Supplement missing today 5m bars (09:20 .. now_ts) using observed slot prices from Drive."""
    candidates: list[tuple[pd.Timestamp, float]] = []
    for item in slots:
        ts = _parse_slot_ts(item)
        if ts is None or ts <= open_ts or ts > now_ts:
            continue
        px = _slot_observed_price(item)
        if px is not None:
            candidates.append((ts, px))
    if not candidates:
        return bars

    candidates.sort(key=lambda pair: pair[0])
    known_closes: dict[pd.Timestamp, float] = {
        pd.Timestamp(idx): float(val)
        for idx, val in bars["Close"].items()
        if pd.notna(val) and float(val) > 0
    }
    first_bar_ts = open_ts + pd.Timedelta(minutes=5)
    extra_rows: list[dict[str, Any]] = []
    for ts, close_px in candidates:
        if ts in bars.index:
            continue
        prev_ts = ts - pd.Timedelta(minutes=5)
        if ts == first_bar_ts and open_px_val is not None and open_px_val > 0:
            open_px = float(open_px_val)
        else:
            open_px = known_closes.get(prev_ts, close_px)
        extra_rows.append({
            "Datetime": ts,
            "Open": open_px,
            "High": max(open_px, close_px),
            "Low": min(open_px, close_px),
            "Close": close_px,
            "Volume": np.nan,
        })
        known_closes[ts] = close_px

    if not extra_rows:
        return bars
    extra = pd.DataFrame(extra_rows).set_index("Datetime")
    # pandas 2.x otherwise concatenates ZoneInfo and pytz IST as an object index.
    extra.index = extra.index.tz_convert(bars.index.tz)
    combined = pd.concat([bars, extra]).sort_index()
    combined = combined.loc[~combined.index.duplicated(keep="first")]
    combined.index.name = "Datetime"
    return combined


def forecast_slots_with_horizon_bundle(
    deploy_bundle: dict[str, Any],
    history_5m: pd.DataFrame | None,
    slots: list[dict[str, Any]] | None,
    *,
    champion_meta: dict[str, Any] | None = None,
    symbol: str = "",
    market_df: pd.DataFrame | None = None,
    fno_df: pd.DataFrame | None = None,
    ctx_df: pd.DataFrame | None = None,
    now_ist: Any = None,
) -> dict[str, Any]:
    """Populate unpredicted slots with pooled multi-horizon v2 forecasts (``slot_curve.py``).

    Future slots after the latest closed bar receive each slot's own predicted price in
    ``predicted_price``, expected return from the anchor bar, calibrated ``probability_up``,
    and gated signal. Elapsed unpredicted slots receive causal replay (or ``OPEN_PRIOR`` at 09:15)
    for the 15:30 close.
    """
    if not deploy_bundle or not deploy_bundle.get("horizon_model"):
        return {"status": "NOT_HORIZON_BUNDLE", "forecast_count": 0}
    if not slots:
        return {"status": "NO_SLOTS", "forecast_count": 0}

    bars = ensure_close_stamped_5m(history_5m)
    if bars.empty:
        return {"status": "NO_HISTORY", "forecast_count": 0}

    first_slot = pd.Timestamp(pd.to_datetime(slots[0]["slot_ist"]))
    first_slot = first_slot.tz_localize(IST) if first_slot.tzinfo is None else first_slot.tz_convert(IST)
    session_day = first_slot.normalize()
    open_ts = session_day + pd.Timedelta(minutes=T.OPEN_MIN)

    now_ts = pd.Timestamp(now_ist) if now_ist is not None else pd.Timestamp.now(tz=IST)
    now_ts = now_ts.tz_localize(IST) if now_ts.tzinfo is None else now_ts.tz_convert(IST)
    bars = bars.loc[bars.index <= now_ts]
    if bars.empty:
        return {"status": "NO_HISTORY_BEFORE_NOW", "forecast_count": 0}

    mkt = ensure_close_stamped_5m(market_df) if market_df is not None and len(market_df) else None
    if mkt is not None and not mkt.empty:
        mkt = mkt.loc[mkt.index <= now_ts]

    sym_clean = str(symbol or "").strip().upper().replace(".NS", "").replace(".BO", "")
    ctx_cols = list(deploy_bundle.get("ctx_columns") or [])
    fno_sym = _slice_symbol_frame(fno_df, sym_clean) if sym_clean else None
    ctx_sym = _slice_symbol_frame(ctx_df, sym_clean, is_context=True, ctx_cols=ctx_cols) if (ctx_df is not None and sym_clean) else None

    open_slot = next((s for s in slots if _parse_slot_ts(s) == open_ts), None)
    open_px_val = _slot_observed_price(open_slot)
    bars = _merge_slot_prices_into_bars(bars, slots, open_ts, now_ts, open_px_val)

    today_bars = bars.loc[(bars.index >= session_day) & (bars.index < session_day + pd.Timedelta(days=1))]
    if open_px_val is None and not today_bars.empty:
        first_open = pd.to_numeric(today_bars["Open"].iloc[0], errors="coerce")
        if pd.notna(first_open) and float(first_open) > 0:
            open_px_val = float(first_open)

    close_policy_meta = ((champion_meta or {}).get("horizons") or {}).get("close") or {}
    execution_allowed = (
        (champion_meta or {}).get("horizon_serving_mode") == "LIVE"
        and bool(close_policy_meta.get("active")) and close_policy_meta.get("verdict") == "PASS"
    )
    scorer: T.BundleScorer | None = None
    curve: pd.DataFrame | None = None
    origin: pd.Timestamp | None = None
    price_now = np.nan

    slot_by_ts: dict[pd.Timestamp, dict[str, Any]] = {}
    for item in slots:
        ts = _parse_slot_ts(item)
        if ts is not None:
            slot_by_ts[ts] = item

    open_feats: dict[str, float] | None = None
    if not today_bars.empty:
        scorer = T.BundleScorer(deploy_bundle, bars, mkt, fno_sym, ctx_sym)
        bar_ts = [t for t in today_bars.index if t <= now_ts and t in scorer.table.index]
        if bar_ts:
            origin = pd.Timestamp(bar_ts[-1])
            origin_ist = _ts_in_tz(origin, IST)
            origin_px = _slot_base_price(
                slot_by_ts.get(origin_ist), open_px_val, today_bars, origin, is_open_slot=False
            )
            price_now = origin_px if origin_px is not None else float(today_bars.loc[origin, "Close"])
            curve = scorer.curve(origin, price_now)
    elif deploy_bundle.get("include_open") and open_px_val is not None and now_ts >= open_ts:
        base_names = list(deploy_bundle.get("base_features") or deploy_bundle["features"])
        idx_open = pd.DatetimeIndex([open_ts])
        fno_dict = F2._fno_asof(idx_open, fno_sym).iloc[0].to_dict() if fno_sym is not None else None
        ctx_dict = F2.ctx_asof(idx_open, ctx_sym, ctx_cols, exact=True).iloc[0].to_dict() if (ctx_sym is not None and ctx_cols) else None
        open_feats = F2.open_features_from_history(bars, session_day, open_px_val, fno_dict, ctx_dict, ctx_cols, base_names)
        origin = open_ts
        price_now = open_px_val
        cv = slot_curve.curve_from_features(deploy_bundle, open_feats, price_now)
        if not cv.empty:
            cv.index = [origin + pd.Timedelta(minutes=int(m)) for m in cv["minutes_ahead"]]
            curve = cv

    if origin is None or curve is None or curve.empty:
        return {"status": "NO_TODAY_ANCHOR", "forecast_count": 0}

    # A fresher stored prediction cycle must never be superseded by a future curve
    # anchored at an older timestamp (such as the 09:15 open prior).
    latest_stored_ts = _latest_stored_slot_ts(slots)
    stale_anchor = latest_stored_ts is not None and origin < latest_stored_ts

    # Pre-compute each elapsed slot's T-5m (+5m) forecast so arriving predictions
    # at T preserve the T-5m target price in the table instead of overwriting it.
    prior_origins: list[tuple[pd.Timestamp, Any, float]] = []
    base_names = list(deploy_bundle.get("base_features") or deploy_bundle["features"])
    open_feats_cached = open_feats
    for item in slots:
        slot_ts = _parse_slot_ts(item)
        if slot_ts is None or slot_ts <= open_ts or slot_ts > origin:
            continue
        prev_ts = slot_ts - pd.Timedelta(minutes=5)
        if prev_ts < open_ts:
            continue
        is_prev_open = prev_ts == open_ts
        if is_prev_open and not deploy_bundle.get("include_open"):
            continue
        prev_px = _slot_base_price(
            slot_by_ts.get(prev_ts), open_px_val, today_bars, prev_ts, is_open_slot=is_prev_open
        )
        if prev_px is None or not np.isfinite(prev_px) or prev_px <= 0:
            continue
        base_row = None
        if scorer is not None:
            tbl_key = _ts_in_tz(prev_ts, scorer.table.index.tz)
            if tbl_key in scorer.table.index:
                base_row = scorer.table.loc[tbl_key, scorer.base_names]
        if base_row is None and is_prev_open:
            if open_feats_cached is None:
                idx_open = pd.DatetimeIndex([open_ts])
                fno_dict = F2._fno_asof(idx_open, fno_sym).iloc[0].to_dict() if fno_sym is not None else None
                ctx_dict = F2.ctx_asof(idx_open, ctx_sym, ctx_cols, exact=True).iloc[0].to_dict() if (ctx_sym is not None and ctx_cols) else None
                open_feats_cached = F2.open_features_from_history(bars, session_day, prev_px, fno_dict, ctx_dict, ctx_cols, base_names)
            base_row = open_feats_cached
        if base_row is not None:
            prior_origins.append((slot_ts, base_row, prev_px))

    prior_by_slot = slot_curve.first_step_forecasts(deploy_bundle, prior_origins) if prior_origins else {}

    forecast_count = 0
    for item in slots:
        slot_ts = _parse_slot_ts(item)
        if slot_ts is None:
            continue
        if slot_ts in prior_by_slot:
            pf = prior_by_slot[slot_ts]
            if np.isfinite(pf["target_price"]) and pf["target_price"] > 0:
                prev_ts = slot_ts - pd.Timedelta(minutes=5)
                item["prior_slot_forecast"] = {
                    "prediction_status": "MODEL_FORECAST",
                    "status_label": f"FORECAST +5m · {prev_ts:%H:%M}",
                    "probability_up": pf["p_up"],
                    "expected_return": pf["exp_return"],
                    "predicted_price": pf["target_price"],
                    "reference_price": pf["reference_price"],
                    "horizon_minutes": 5,
                    "minutes_ahead": 5,
                    "horizon": "h5",
                    "issued_at": prev_ts.isoformat(),
                    "forecast_origin_ist": prev_ts.isoformat(),
                    "target_ts": slot_ts.isoformat(),
                    "return_basis": "forecast_origin",
                    "model_family": "pooled_horizon_v2",
                }
        if item.get("prediction"):
            continue

        if slot_ts > origin and slot_ts in curve.index:
            if stale_anchor:
                continue
            c = curve.loc[slot_ts]
            p_up = float(c["p_up"])
            exp_ret = float(c["exp_return"])
            target_px = float(c["target_price"])
            mins_ahead = int(c["minutes_ahead"])
            decision = T.horizon_signal(deploy_bundle, p_up, exp_ret, mins_ahead,
                                        execution_allowed=execution_allowed)
            status_label = f"FORECAST +{mins_ahead}m · {origin:%H:%M}"
            item["forecast_prediction"] = {
                "prediction_status": "MODEL_FORECAST",
                "status_label": status_label,
                **decision,
                "probability_up": p_up,
                "expected_return": exp_ret,
                "predicted_price": target_px,
                "projected_slot_price": target_px,
                "reference_price": float(price_now),
                "horizon_minutes": mins_ahead,
                "return_basis": "forecast_origin",
                "minutes_ahead": mins_ahead,
                "horizon": f"h{mins_ahead}",
                "issued_at": origin.isoformat(),
                "forecast_origin_ist": origin.isoformat(),
                "target_ts": slot_ts.isoformat(),
                "model_family": "pooled_horizon_v2",
            }
            item["forecast_from_label"] = f"+{mins_ahead}m · {origin:%H:%M} IST"
            forecast_count += 1
        elif slot_ts <= origin and (scorer is not None or (slot_ts == open_ts and open_feats is not None)):
            is_open_slot = slot_ts == open_ts
            if is_open_slot and open_feats is not None:
                close_pt = curve.iloc[-1]
                res = {"p": float(close_pt["p_up"]), "er": float(close_pt["exp_return"]), "ready": 1.0}
            elif scorer is not None:
                res = scorer.score_open(session_day) if (is_open_slot and deploy_bundle.get("include_open")) else scorer.score_bar(slot_ts)
            else:
                res = None
            if not res or not np.isfinite(res.get("p", np.nan)):
                continue
            base_px = _slot_base_price(
                item, open_px_val, today_bars, slot_ts, is_open_slot=is_open_slot
            )
            if base_px is None or not np.isfinite(base_px) or base_px <= 0:
                continue
            p_up = float(res["p"])
            exp_ret = float(res["er"])
            limited = (not is_open_slot) and (res.get("ready", 1.0) < 0.70)
            minutes_to_close = T.horizon_minutes(slot_ts)
            decision = T.horizon_signal(deploy_bundle, p_up, exp_ret, minutes_to_close,
                                        execution_allowed=execution_allowed and not limited and not is_open_slot)
            base_tag = "OPEN_PRIOR" if is_open_slot else ("REPLAYED_DATA_LIMITED" if limited else "REPLAYED")
            status_label = base_tag
            close_ts = pd.Timestamp(
                year=slot_ts.year, month=slot_ts.month, day=slot_ts.day,
                hour=15, minute=30, tz=IST,
            )
            item["forecast_prediction"] = {
                "prediction_status": "MODEL_FORECAST",
                "status_label": status_label,
                **decision,
                "probability_up": p_up,
                "expected_return": exp_ret,
                "predicted_price": float(base_px) * (1.0 + exp_ret),
                "reference_price": float(base_px),
                "horizon_minutes": int(item.get("horizon_minutes") or T.horizon_minutes(slot_ts)),
                "horizon": "session_close",
                "return_basis": "slot_price",
                "issued_at": slot_ts.isoformat(),
                "forecast_origin_ist": slot_ts.isoformat(),
                "target_ts": close_ts.isoformat(),
                "model_family": "pooled_horizon_v2",
            }
            item["forecast_from_label"] = base_tag
            forecast_count += 1

    if stale_anchor:
        return {
            "status": "STALE_ANCHOR",
            "reason": f"anchor {origin:%H:%M} IST older than latest stored {latest_stored_ts:%H:%M} IST",
            "forecast_count": forecast_count,
            "anchor_ist": origin.isoformat(),
            "anchor_label": f"{origin:%H:%M} IST",
            "model_family": "pooled_horizon_v2",
            "model_version": (champion_meta or {}).get("version"),
            "gate": deploy_bundle.get("gate"),
        }

    return {
        "status": "OK" if forecast_count > 0 else "NO_FORECAST_ROWS",
        "forecast_count": forecast_count,
        "anchor_ist": origin.isoformat(),
        "anchor_label": f"{origin:%H:%M} IST",
        "model_family": "pooled_horizon_v2",
        "model_version": (champion_meta or {}).get("version"),
        "gate": deploy_bundle.get("gate"),
    }
