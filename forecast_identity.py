"""Canonical composite forecast identity and UI view builders.

Enforces an explicit append-only identity across loading, caching, tables,
and charts:
    (symbol, issued_at, horizon, target_ts) normalized to Asia/Kolkata.

Prevents single-timestamp deduplication (e.g., overwriting an earlier
09:15 -> 09:20 forecast when a 09:20 run arrives) and separates:
    1. Live Action Table: latest ``issued_at`` per ``(symbol, horizon)``.
    2. Locked Horizon Chart data: strictly one selected horizon's locked
       lead-time forecast per ``target_ts`` aligned against actual bars.
    3. Revision / Audit View: all forecasts targeting a ``target_ts`` ordered
       ascending by ``issued_at``.
"""
from __future__ import annotations

import re
from typing import Any, Iterable, Sequence
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

IST_TZ = ZoneInfo("Asia/Kolkata")
IST_TZ_NAME = "Asia/Kolkata"
IDENTITY_COLUMNS: tuple[str, str, str, str] = (
    "symbol",
    "issued_at",
    "horizon",
    "target_ts",
)

_HORIZON_RE = re.compile(r"^(?:h\s*)?(\d+)\s*(?:m|min|mins|minute|minutes)?$", re.IGNORECASE)


def normalize_ist_timestamp(value: Any) -> pd.Timestamp:
    """Normalize a timestamp scalar to timezone-aware ``Asia/Kolkata``.

    Naive timestamps (without tzinfo) are treated as wall-clock IST and
    localized to ``Asia/Kolkata`` rather than shifted from UTC.
    """
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return pd.NaT
    if isinstance(value, str) and not value.strip():
        return pd.NaT
    try:
        ts = pd.Timestamp(value)
    except Exception:
        return pd.NaT
    if pd.isna(ts):
        return pd.NaT
    if ts.tzinfo is None:
        return ts.tz_localize(IST_TZ)
    return ts.tz_convert(IST_TZ)


def normalize_ist_series(values: Any) -> pd.Series:
    """Normalize a Series or iterable of timestamps to ``Asia/Kolkata``.

    Handles homogeneous tz-aware, homogeneous naive IST, and mixed strings
    containing both naive IST timestamps and explicit offsets (``Z``/``+05:30``)
    without misinterpreting naive IST strings as UTC.
    """
    if isinstance(values, pd.Series):
        index = values.index
        series = values
    else:
        series = pd.Series(list(values) if not isinstance(values, pd.Index) else values)
        index = series.index

    if len(series) == 0:
        return pd.Series(pd.DatetimeIndex([], tz=IST_TZ), index=index, dtype=f"datetime64[ns, {IST_TZ_NAME}]")

    dtype_tz = getattr(series.dtype, "tz", None)
    if dtype_tz is not None:
        return series.dt.tz_convert(IST_TZ)

    if pd.api.types.is_datetime64_any_dtype(series.dtype):
        return series.dt.tz_localize(IST_TZ, ambiguous="NaT", nonexistent="NaT")

    parsed = pd.Series([normalize_ist_timestamp(v) for v in series.tolist()], index=index)
    if parsed.isna().all():
        return pd.Series(pd.DatetimeIndex([pd.NaT] * len(series), tz=IST_TZ), index=index)
    return pd.to_datetime(parsed, utc=True, errors="coerce").dt.tz_convert(IST_TZ)


def ist_naive_series(values: Any) -> pd.Series:
    """Convert timestamps to naive IST wall-clock ``datetime64[ns]`` for Altair axes."""
    ist = normalize_ist_series(values)
    return ist.dt.tz_localize(None)


def parse_horizon_label(
    raw_horizon: Any = None,
    raw_minutes: Any = None,
    *,
    issued_at: Any = None,
    target_ts: Any = None,
) -> tuple[str, float]:
    """Return canonical ``(horizon_label, horizon_min)`` pair.

    Examples:
        - ``5``, ``"5m"``, ``"h5"`` -> ``("h5", 5.0)``
        - ``"session_close"`` -> ``("session_close", inferred_or_nan)``
    """
    minutes_num = np.nan
    if raw_minutes is not None and not pd.isna(raw_minutes):
        minutes_val = pd.to_numeric(pd.Series([raw_minutes]), errors="coerce").iloc[0]
        if pd.notna(minutes_val) and np.isfinite(minutes_val):
            minutes_num = float(minutes_val)

    if raw_horizon is not None and not pd.isna(raw_horizon):
        text = str(raw_horizon).strip()
        lower = text.lower()
        if lower in {"session_close", "to_close", "close", "eod", "session close"}:
            if np.isnan(minutes_num):
                minutes_num = _infer_minutes_diff(issued_at, target_ts)
            return ("session_close", minutes_num)
        match = _HORIZON_RE.match(text)
        if match:
            parsed_min = int(match.group(1))
            if np.isnan(minutes_num):
                minutes_num = float(parsed_min)
            return (f"h{parsed_min}", float(parsed_min))
        if text and lower not in {"nan", "none", "nat", "<na>"}:
            if np.isnan(minutes_num):
                minutes_num = _infer_minutes_diff(issued_at, target_ts)
            return (lower, minutes_num)

    if not np.isnan(minutes_num) and minutes_num > 0:
        return (f"h{int(round(minutes_num))}", float(int(round(minutes_num))))

    diff_min = _infer_minutes_diff(issued_at, target_ts)
    if not np.isnan(diff_min) and diff_min > 0:
        return (f"h{int(round(diff_min))}", float(int(round(diff_min))))

    return ("h5", 5.0)


def _infer_minutes_diff(issued_at: Any, target_ts: Any) -> float:
    iss = normalize_ist_timestamp(issued_at)
    tgt = normalize_ist_timestamp(target_ts)
    if pd.isna(iss) or pd.isna(tgt):
        return np.nan
    return float(round((tgt - iss).total_seconds() / 60.0))


def _coalesce_column(df: pd.DataFrame, candidates: Sequence[str]) -> pd.Series:
    result = pd.Series([None] * len(df), index=df.index, dtype="object")
    for col in candidates:
        if col not in df.columns:
            continue
        series = df[col]
        if series.dtype == object:
            cleaned = series.where(
                series.notna()
                & ~series.astype(str).str.strip().isin(["", "nan", "None", "NaT", "<NA>"]),
                None,
            )
        else:
            cleaned = series.astype(object).where(series.notna(), None)
        mask = result.isna() & cleaned.notna()
        if mask.any():
            result.loc[mask] = cleaned.loc[mask]
    return result


def _default_session_close_ts(issued_series: pd.Series) -> pd.Series:
    def _close_for(ts: Any) -> pd.Timestamp:
        norm = normalize_ist_timestamp(ts)
        if pd.isna(norm):
            return pd.NaT
        return pd.Timestamp(
            year=norm.year,
            month=norm.month,
            day=norm.day,
            hour=15,
            minute=30,
            tz=IST_TZ,
        )

    out = pd.Series([_close_for(v) for v in issued_series.tolist()], index=issued_series.index)
    return normalize_ist_series(out)


def normalize_prediction_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize prediction records to canonical ``Asia/Kolkata`` composite identity.

    Ensures columns ``symbol``, ``issued_at``, ``horizon``, ``horizon_min``,
    and ``target_ts`` are present and consistently typed without collapsing rows.
    Only missing ``target_ts`` rows are imputed; existing valid ``target_ts``
    timestamps are never overwritten.
    """
    if df is None or df.empty:
        return pd.DataFrame(
            columns=["symbol", "issued_at", "horizon", "horizon_min", "target_ts"]
        )

    out = df.copy()
    raw_symbol = _coalesce_column(out, ("symbol", "SYMBOL", "ticker"))
    out["symbol"] = (
        raw_symbol.fillna("")
        .astype(str)
        .str.strip()
        .str.upper()
    )

    raw_issued = _coalesce_column(
        out,
        (
            "issued_at",
            "decision_timestamp",
            "decision_ts",
            "decision_bar_ist",
            "snapshot_minute_ist",
            "run_time",
            "signal_time",
            "origin",
            "slot_ts",
            "slot",
            "generated_at",
            "created_at",
            "timestamp",
        ),
    )
    out["issued_at"] = normalize_ist_series(raw_issued)

    raw_target = _coalesce_column(
        out,
        (
            "target_ts",
            "target_timestamp",
            "forecast_target_timestamp_utc",
            "target_bar_ist",
            "target_time",
        ),
    )
    target_ist = normalize_ist_series(raw_target)

    raw_horizon = _coalesce_column(
        out,
        ("horizon", "prediction_horizon", "horizon_label", "model_target"),
    )
    raw_minutes = _coalesce_column(
        out,
        ("horizon_min", "horizon_minutes", "minutes_ahead", "mins_ahead", "horizon_mins"),
    )

    horizons: list[str] = []
    horizon_mins: list[float] = []
    for idx in out.index:
        h_label, h_min = parse_horizon_label(
            raw_horizon.loc[idx],
            raw_minutes.loc[idx],
            issued_at=out.at[idx, "issued_at"],
            target_ts=target_ist.loc[idx],
        )
        horizons.append(h_label)
        horizon_mins.append(h_min)

    out["horizon"] = pd.Series(horizons, index=out.index, dtype="object")
    out["horizon_min"] = pd.to_numeric(
        pd.Series(horizon_mins, index=out.index), errors="coerce"
    )

    missing_target = target_ist.isna() & out["issued_at"].notna()
    if missing_target.any():
        is_close = missing_target & (out["horizon"] == "session_close")
        if is_close.any():
            target_ist.loc[is_close] = _default_session_close_ts(out.loc[is_close, "issued_at"])
        fixed_missing = missing_target & ~is_close
        if fixed_missing.any():
            deltas = pd.to_timedelta(
                out.loc[fixed_missing, "horizon_min"].fillna(5.0), unit="m"
            )
            target_ist.loc[fixed_missing] = out.loc[fixed_missing, "issued_at"] + deltas

    out["target_ts"] = normalize_ist_series(target_ist)

    # Ensure numerical convenience columns align if present under alternate aliases.
    if "probability_up" not in out.columns:
        p_up = _coalesce_column(
            out,
            ("probability_up", "p_up", "probability_up_session_close", "probability_up_30m", "prob_up"),
        )
        if p_up.notna().any():
            out["probability_up"] = pd.to_numeric(p_up, errors="coerce")
    else:
        out["probability_up"] = pd.to_numeric(out["probability_up"], errors="coerce")

    if "expected_return" not in out.columns:
        exp_ret = _coalesce_column(
            out,
            ("expected_return", "exp_return", "expected_return_session_close", "expected_return_30m"),
        )
        if exp_ret.notna().any():
            out["expected_return"] = pd.to_numeric(exp_ret, errors="coerce")

    if "predicted_price" not in out.columns:
        pred_px = _coalesce_column(
            out,
            (
                "predicted_price",
                "target_price",
                "predicted_price_session_close_calibrated",
                "predicted_price_session_close",
                "predicted_close",
            ),
        )
        if pred_px.notna().any():
            out["predicted_price"] = pd.to_numeric(pred_px, errors="coerce")

    if "actual_price" not in out.columns:
        act_px = _coalesce_column(
            out,
            ("actual_price", "actual_market_value", "close", "last_price"),
        )
        if act_px.notna().any():
            out["actual_price"] = pd.to_numeric(act_px, errors="coerce")

    return out


def dedupe_exact_prediction_identity(
    df: pd.DataFrame, *, keep: str = "last"
) -> pd.DataFrame:
    """Normalize and deduplicate strictly on composite identity ``(symbol, issued_at, horizon, target_ts)``.

    Rows with identical ``(symbol, target_ts)`` but distinct ``issued_at`` or
    ``horizon`` are always preserved.
    """
    norm = normalize_prediction_frame(df)
    if norm.empty:
        return norm
    valid = norm[
        norm["symbol"].astype(str).str.len().gt(0)
        & norm["issued_at"].notna()
        & norm["target_ts"].notna()
    ].copy()
    if valid.empty:
        return valid
    deduped = valid.drop_duplicates(subset=list(IDENTITY_COLUMNS), keep=keep)
    return deduped.sort_values(
        by=["symbol", "target_ts", "issued_at", "horizon"], kind="mergesort"
    ).reset_index(drop=True)


def build_live_action_table(
    df: pd.DataFrame,
    *,
    symbols: Iterable[str] | None = None,
    horizons: Iterable[str] | None = None,
) -> pd.DataFrame:
    """Build Live Action Table: latest ``issued_at`` per ``(symbol, horizon)``.

    Explicitly includes ``symbol``, ``issued_at``, ``horizon``, and ``target_ts``
    (normalized to ``Asia/Kolkata``) along with formatted IST display labels.
    """
    work = dedupe_exact_prediction_identity(df)
    if work.empty:
        return pd.DataFrame(
            columns=[
                "symbol",
                "issued_at",
                "horizon",
                "target_ts",
                "issued_at_ist",
                "target_ts_ist",
                "horizon_min",
                "signal",
                "probability_up",
                "expected_return",
                "predicted_price",
                "reference_price",
                "actual_price",
            ]
        )

    if symbols is not None:
        sym_set = {str(s).strip().upper() for s in symbols if str(s).strip()}
        if sym_set:
            work = work[work["symbol"].isin(sym_set)]
    if horizons is not None:
        h_set = {parse_horizon_label(h)[0] for h in horizons}
        if h_set:
            work = work[work["horizon"].isin(h_set)]

    if work.empty:
        return work.reset_index(drop=True)

    work = work.sort_values(
        by=["symbol", "horizon", "issued_at", "target_ts"], kind="mergesort"
    )
    latest = work.drop_duplicates(subset=["symbol", "horizon"], keep="last").copy()
    latest["issued_at_ist"] = latest["issued_at"].dt.strftime("%Y-%m-%d %H:%M IST")
    latest["target_ts_ist"] = latest["target_ts"].dt.strftime("%Y-%m-%d %H:%M IST")

    preferred = [
        "symbol",
        "issued_at",
        "horizon",
        "target_ts",
        "issued_at_ist",
        "target_ts_ist",
        "horizon_min",
        "signal",
        "probability_up",
        "expected_return",
        "predicted_price",
        "reference_price",
        "actual_price",
        "confidence",
        "prediction_status",
        "model_version",
    ]
    ordered = [c for c in preferred if c in latest.columns]
    rest = [c for c in latest.columns if c not in ordered]
    return latest[ordered + rest].sort_values(
        by=["symbol", "horizon_min", "horizon"], kind="mergesort", na_position="last"
    ).reset_index(drop=True)


def build_locked_horizon_series(
    df: pd.DataFrame,
    *,
    symbol: str,
    horizon: str = "h5",
    actual_bars: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build single-horizon Predicted vs. Actual series without overwriting prior points.

    Filters strictly to ``symbol`` and one canonical ``horizon``.
    For intraday step horizons (``h5``, ``h15``, ``h30``, etc.), groups by
    ``target_ts`` and selects the canonical locked lead-time forecast
    (preferring strictly prior ``issued_at < target_ts`` and exact horizon lead
    ``target_ts - issued_at == horizon_min``, then earliest ``issued_at``) so
    a later ``09:20 -> 09:20`` run never overwrites ``09:15 -> 09:20``.

    For ``session_close``, preserves all ``issued_at`` points targeting ``15:30``
    and indexes ``plot_ts`` by ``issued_at`` so revisions over the session
    remain visible.
    """
    canon_symbol = str(symbol or "").strip().upper()
    canon_horizon, target_lead_min = parse_horizon_label(horizon)
    work = dedupe_exact_prediction_identity(df)
    if not work.empty:
        work = work[
            (work["symbol"] == canon_symbol) & (work["horizon"] == canon_horizon)
        ].copy()

    if canon_horizon == "session_close":
        if work.empty:
            locked = work
        else:
            locked = work.sort_values(
                by=["issued_at", "target_ts"], kind="mergesort"
            ).copy()
            locked["plot_ts"] = locked["issued_at"]
            locked["plot_ts_naive"] = ist_naive_series(locked["plot_ts"])
    else:
        if work.empty:
            locked = work
        else:
            lead_sec = (work["target_ts"] - work["issued_at"]).dt.total_seconds()
            expected_sec = (
                float(target_lead_min) * 60.0
                if pd.notna(target_lead_min) and target_lead_min > 0
                else np.nan
            )
            work["_is_prior"] = work["issued_at"] < work["target_ts"]
            work["_lead_err"] = (
                (lead_sec - expected_sec).abs()
                if not np.isnan(expected_sec)
                else (-lead_sec).fillna(0.0)
            )
            work = work.sort_values(
                by=["target_ts", "_is_prior", "_lead_err", "issued_at"],
                ascending=[True, False, True, True],
                kind="mergesort",
            )
            locked = (
                work.drop_duplicates(subset=["target_ts"], keep="first")
                .drop(columns=["_is_prior", "_lead_err"])
                .copy()
            )
            locked["plot_ts"] = locked["target_ts"]
            locked["plot_ts_naive"] = ist_naive_series(locked["plot_ts"])

    actual_df = _normalize_actual_bars_frame(actual_bars)
    if not actual_df.empty:
        # Keep intraday charts focused on active session day(s) instead of
        # bridging overnight/weekend gaps with straight lines across days.
        if not locked.empty and locked["plot_ts"].notna().any():
            active_days = set(locked["plot_ts"].dropna().dt.tz_convert(IST_TZ).dt.date.tolist())
            day_mask = actual_df["plot_ts"].dt.tz_convert(IST_TZ).dt.date.isin(active_days)
            if day_mask.any():
                actual_df = actual_df.loc[day_mask].copy()
        else:
            latest_day = actual_df["plot_ts"].dt.tz_convert(IST_TZ).dt.date.max()
            actual_df = actual_df.loc[
                actual_df["plot_ts"].dt.tz_convert(IST_TZ).dt.date == latest_day
            ].copy()

    if locked.empty and actual_df.empty:
        return pd.DataFrame(
            columns=[
                "symbol",
                "horizon",
                "issued_at",
                "target_ts",
                "plot_ts",
                "plot_ts_naive",
                "predicted_price",
                "actual_price",
                "probability_up",
                "expected_return",
                "signal",
            ]
        )

    if actual_df.empty:
        locked = locked.sort_values("plot_ts", kind="mergesort").reset_index(drop=True)
        return locked

    if locked.empty:
        actual_df["symbol"] = canon_symbol
        actual_df["horizon"] = canon_horizon
        actual_df["issued_at"] = pd.Series(pd.DatetimeIndex([pd.NaT] * len(actual_df), tz=IST_TZ))
        actual_df["target_ts"] = actual_df["plot_ts"]
        actual_df["plot_ts_naive"] = ist_naive_series(actual_df["plot_ts"])
        return actual_df.sort_values("plot_ts", kind="mergesort").reset_index(drop=True)

    merged = pd.merge(
        actual_df[["plot_ts", "actual_price"]].rename(columns={"actual_price": "_bar_actual"}),
        locked,
        on="plot_ts",
        how="outer",
    )
    merged["plot_ts"] = normalize_ist_series(merged["plot_ts"])
    merged["plot_ts_naive"] = ist_naive_series(merged["plot_ts"])
    merged["symbol"] = merged["symbol"].fillna(canon_symbol)
    merged["horizon"] = merged["horizon"].fillna(canon_horizon)
    if "actual_price" in merged.columns:
        merged["actual_price"] = merged["_bar_actual"].combine_first(
            pd.to_numeric(merged["actual_price"], errors="coerce")
        )
    else:
        merged["actual_price"] = merged["_bar_actual"]
    merged = merged.drop(columns=["_bar_actual"])
    if "target_ts" in merged.columns and canon_horizon != "session_close":
        merged["target_ts"] = normalize_ist_series(merged["target_ts"]).fillna(merged["plot_ts"])
    return merged.sort_values("plot_ts", kind="mergesort").reset_index(drop=True)


def _normalize_actual_bars_frame(actual_bars: pd.DataFrame | None) -> pd.DataFrame:
    if actual_bars is None or actual_bars.empty:
        return pd.DataFrame(columns=["plot_ts", "actual_price"])
    raw_ts = _coalesce_column(
        actual_bars,
        ("plot_ts", "target_ts", "timestamp", "ts", "decision_bar_ist", "snapshot_minute_ist", "slot_ts"),
    )
    if raw_ts.isna().all() and isinstance(actual_bars.index, pd.DatetimeIndex):
        raw_ts = pd.Series(actual_bars.index, index=actual_bars.index)
    raw_px = _coalesce_column(
        actual_bars,
        ("actual_price", "close", "Close", "actual_market_value", "last_price", "price"),
    )
    df = pd.DataFrame(
        {
            "plot_ts": normalize_ist_series(raw_ts),
            "actual_price": pd.to_numeric(raw_px, errors="coerce"),
        }
    )
    df = df.dropna(subset=["plot_ts"]).drop_duplicates(subset=["plot_ts"], keep="last")
    return df.sort_values("plot_ts", kind="mergesort").reset_index(drop=True)


def build_revision_audit_table(
    df: pd.DataFrame,
    *,
    symbol: str | None = None,
    target_ts: Any = None,
    horizon: str | None = None,
) -> pd.DataFrame:
    """Return append-only forecast revisions ordered ascending by ``issued_at``."""
    work = dedupe_exact_prediction_identity(df)
    if work.empty:
        return work
    if symbol is not None and str(symbol).strip():
        work = work[work["symbol"] == str(symbol).strip().upper()]
    if horizon is not None and str(horizon).strip():
        canon_h, _ = parse_horizon_label(horizon)
        work = work[work["horizon"] == canon_h]
    if target_ts is not None:
        tgt = normalize_ist_timestamp(target_ts)
        if pd.notna(tgt):
            work = work[work["target_ts"] == tgt]
    if work.empty:
        return work.reset_index(drop=True)

    work = work.sort_values(
        by=["target_ts", "horizon", "issued_at", "symbol"], kind="mergesort"
    ).reset_index(drop=True)
    work["lead_minutes"] = (
        (work["target_ts"] - work["issued_at"]).dt.total_seconds() / 60.0
    ).round(2)
    work["revision_seq"] = work.groupby(["symbol", "horizon", "target_ts"]).cumcount() + 1
    work["issued_at_ist"] = work["issued_at"].dt.strftime("%Y-%m-%d %H:%M IST")
    work["target_ts_ist"] = work["target_ts"].dt.strftime("%Y-%m-%d %H:%M IST")
    return work


def extract_prediction_history_from_slots(
    slots: Iterable[dict[str, Any]],
    *,
    symbol: str,
) -> pd.DataFrame:
    """Convert live desk session ``slots`` into append-only canonical forecast rows.

    Separates stored ``session_close`` forecasts (issued at each slot targeting
    15:30 IST) from stepwise intraday horizon forecasts (``forecast_prediction``,
    preserving ``issued_at = origin`` and ``target_ts = slot`` so earlier
    forecasts like 09:15 -> 09:20 remain distinguishable).
    """
    canon_sym = str(symbol or "").strip().upper()
    rows: list[dict[str, Any]] = []
    for item in slots or []:
        slot_ts = normalize_ist_timestamp(
            item.get("slot_ist") or item.get("slot_ts") or item.get("slot")
        )
        if pd.isna(slot_ts):
            continue
        actual_px = pd.to_numeric(
            pd.Series([item.get("actual_price")]), errors="coerce"
        ).iloc[0]

        pred = item.get("prediction")
        if isinstance(pred, dict) and pred:
            issued = normalize_ist_timestamp(
                pred.get("issued_at") or pred.get("snapshot_minute_ist") or slot_ts
            )
            tgt = normalize_ist_timestamp(
                pred.get("target_ts")
                or pred.get("target_timestamp")
                or pred.get("forecast_target_timestamp_utc")
            )
            if pd.isna(tgt):
                tgt = pd.Timestamp(
                    year=issued.year,
                    month=issued.month,
                    day=issued.day,
                    hour=15,
                    minute=30,
                    tz=IST_TZ,
                )
            h_raw = pred.get("prediction_horizon") or pred.get("model_target") or "session_close"
            h_min = pred.get("horizon_minutes") or pred.get("minutes_to_close")
            h_label, h_num = parse_horizon_label(
                h_raw, h_min, issued_at=issued, target_ts=tgt
            )
            rows.append(
                {
                    "symbol": canon_sym,
                    "issued_at": issued,
                    "horizon": h_label,
                    "horizon_min": h_num,
                    "target_ts": tgt,
                    "signal": pred.get("signal"),
                    "probability_up": pred.get("probability_up_session_close")
                    if pred.get("probability_up_session_close") is not None
                    else pred.get("probability_up"),
                    "expected_return": pred.get("expected_return_session_close")
                    if pred.get("expected_return_session_close") is not None
                    else pred.get("expected_return"),
                    "predicted_price": pred.get("predicted_price_session_close_calibrated")
                    or pred.get("predicted_price_session_close")
                    or pred.get("predicted_price"),
                    "reference_price": pred.get("reference_price"),
                    "actual_price": actual_px,
                    "confidence": pred.get("confidence"),
                    "prediction_status": pred.get("prediction_status"),
                    "model_version": pred.get("model_version"),
                }
            )

        fpred = item.get("forecast_prediction")
        if isinstance(fpred, dict) and fpred:
            origin = normalize_ist_timestamp(
                fpred.get("issued_at") or fpred.get("forecast_origin_ist") or slot_ts
            )
            tgt = normalize_ist_timestamp(fpred.get("target_ts") or slot_ts)
            mins_ahead = fpred.get("minutes_ahead")
            h_raw = fpred.get("horizon")
            if h_raw is None and mins_ahead is None:
                h_raw = fpred.get("model_target") or "session_close"
            h_label, h_num = parse_horizon_label(
                h_raw, mins_ahead or fpred.get("horizon_minutes"), issued_at=origin, target_ts=tgt
            )
            rows.append(
                {
                    "symbol": canon_sym,
                    "issued_at": origin,
                    "horizon": h_label,
                    "horizon_min": h_num,
                    "target_ts": tgt,
                    "signal": fpred.get("signal"),
                    "advisory_signal": fpred.get("advisory_signal"),
                    "execution_gate": fpred.get("execution_gate"),
                    "net_expected_return": fpred.get("net_expected_return"),
                    "probability_up": fpred.get("probability_up_session_close")
                    if fpred.get("probability_up_session_close") is not None
                    else fpred.get("probability_up"),
                    "expected_return": fpred.get("expected_return_session_close")
                    if fpred.get("expected_return_session_close") is not None
                    else fpred.get("expected_return"),
                    "predicted_price": fpred.get("predicted_price_session_close_calibrated")
                    or fpred.get("predicted_price_session_close")
                    or fpred.get("predicted_price"),
                    "reference_price": fpred.get("reference_price"),
                    "actual_price": actual_px,
                    "confidence": fpred.get("confidence"),
                    "prediction_status": fpred.get("prediction_status"),
                    "model_version": fpred.get("model_version") or fpred.get("model_family"),
                }
            )

        # Also preserve any step-wise multi-horizon rows attached per slot if present.
        extra = item.get("horizon_forecasts")
        if isinstance(extra, list):
            for rec in extra:
                if not isinstance(rec, dict):
                    continue
                rows.append({"symbol": canon_sym, "actual_price": actual_px, **rec})

    if not rows:
        return normalize_prediction_frame(pd.DataFrame())
    return dedupe_exact_prediction_identity(pd.DataFrame(rows))
