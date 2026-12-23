"""Rows for the intraday desk's 5-minute session-slot table.

Kept in its own module (rather than ``ui_charts``) because it is pure pandas
data shaping with no Altair/Streamlit dependency. That also keeps the live
desk importable when the chart module is cached from a previous deployment.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

SLOT_TABLE_COLUMNS = (
    "Slot (IST)",
    "Horizon (min)",
    "Signal",
    "Advisory",
    "Execution gate",
    "P(up)",
    "Exp. return (%)",
    "Target close",
    "Actual (₹)",
    "Status",
)


def carry_reason(forecast_meta: dict[str, Any] | None) -> str:
    """Short reason the independent per-slot forecasts are missing ("" when they are present).

    Carried rows (``LATEST``) repeat one stored target for every future slot. Saying why lets the desk tell a missing horizon bundle
    from a missing history or a worker outage instead of reading the table as a real forecast."""
    meta = forecast_meta or {}
    if meta.get("status") == "OK" and int(meta.get("forecast_count") or 0) > 0:
        return ""
    why = str(meta.get("horizon_bundle_reason") or meta.get("reason") or meta.get("status") or "unknown").strip()
    why = why.split(": ", 1)[-1] if why.startswith("production_data/") else why
    return f"NO_INDEPENDENT_FORECAST: {why}"[:90]


def build_slot_table_rows(slots: list[dict[str, Any]] | None) -> pd.DataFrame:
    """One display row per 5-minute slot for the intraday desk table.

    Stored cycles carry the persisted signal, P(up), expected return and
    session-close target. A slot whose own actual quote was missing is still a
    stored cycle: capture infers it from the previous predicted close and emits
    ``reference_price_source = PREVIOUS_PREDICTED_CLOSE``, which this table
    labels ``CHAINED``. Uncaptured lagging and future slots may instead carry a
    direct multi-horizon 5-minute model forecast (``forecast_prediction``),
    labelled ``FORECAST · HH:MM``, or fall back to carrying the newest stored
    forecast forward (``carried_prediction``), labelled ``LATEST · HH:MM`` so
    they are never mistaken for a persisted cycle. Fallback carried slots
    preserve the latest predicted session close instead of compounding the
    full-to-close return step-by-step, and update the remaining expected return
    from each slot's live actual price (when available) or scale it by the
    remaining horizon to 15:30 IST. Slots with neither stay in the table with an
    explicit status:

    ``PENDING``   upcoming or recently elapsed slot still being inferred,
    ``MISSING``   older elapsed slot with no persisted prediction (gap),
    ``NO_ROW``    prediction file stored but it has no row for the symbol.

    Missing numbers are emitted as an em dash string so no grid renders the
    literal ``None`` for a missing value.
    """
    rows: list[dict[str, Any]] = []
    # Track the latest stored session-close target and the most recent known
    # price/horizon anchor so carried slots neither compound a full-to-close
    # return repeatedly nor freeze a stale return when live quotes or shorter
    # horizons apply.
    carried_target_close: float | None = None
    anchor_price: float | None = None
    anchor_horizon: float | None = None
    for slot in slots or []:
        pred = slot.get("prediction") or {}
        forecast_from = None
        carried_from = None
        if not pred and slot.get("forecast_prediction"):
            pred = slot["forecast_prediction"]
            forecast_from = str(slot.get("forecast_from_label") or "").strip() or "model"
        elif not pred and slot.get("carried_prediction"):
            pred = slot["carried_prediction"]
            carried_from = str(slot.get("carried_from_label") or "").strip() or "latest"
        if forecast_from and pred.get("return_basis") == "forecast_origin":
            horizon = pd.to_numeric(pred.get("minutes_ahead"), errors="coerce")
        elif forecast_from or carried_from:
            # Future/projected rows use the slot's own remaining horizon.
            horizon = np.nan
        else:
            horizon = pd.to_numeric(pred.get("horizon_minutes"), errors="coerce")
        if pd.isna(horizon):
            horizon = pd.to_numeric(slot.get("horizon_minutes"), errors="coerce")
        prob = pd.to_numeric(pred.get("probability_up"), errors="coerce")
        exp_ret = pd.to_numeric(pred.get("expected_return"), errors="coerce")
        reference_source = str(pred.get("reference_price_source") or "").strip().upper()
        status = str(pred.get("prediction_status") or "").strip().upper()
        # Live actual price observed at this 5-minute slot (from the quote
        # snapshot captured at this slot's time). Distinct from the carried
        # prediction's stale actual_market_value so the desk can compare the
        # fixed session-close forecast against the live price at each slot.
        actual_price = pd.to_numeric(slot.get("actual_price"), errors="coerce")
        ref_price = pd.to_numeric(pred.get("reference_price"), errors="coerce")
        if pd.isna(ref_price):
            ref_price = pd.to_numeric(pred.get("actual_market_value"), errors="coerce")
        pred_fc_price = pd.to_numeric(pred.get("predicted_price"), errors="coerce")
        if pd.isna(pred_fc_price):
            pred_fc_price = (
                float(ref_price) * (1.0 + float(exp_ret))
                if pd.notna(ref_price) and pd.notna(exp_ret) else np.nan
            )
        prior_fc = slot.get("prior_slot_forecast") or {}
        prior_fc_price = pd.to_numeric(prior_fc.get("predicted_price"), errors="coerce")
        has_prior_fc = pd.notna(prior_fc_price) and float(prior_fc_price) > 0

        if forecast_from:
            is_slot_forecast = pred.get("return_basis") == "forecast_origin"
            if not is_slot_forecast and pd.notna(pred_fc_price) and float(pred_fc_price) > 0:
                carried_target_close = float(pred_fc_price)
                base_price = (
                    float(actual_price)
                    if pd.notna(actual_price) and float(actual_price) > 0
                    else (float(ref_price) if pd.notna(ref_price) and float(ref_price) > 0 else None)
                )
                if base_price is not None:
                    anchor_price = base_price
                if pd.notna(horizon) and float(horizon) > 0:
                    anchor_horizon = float(horizon)
            fc_price = (
                float(prior_fc_price)
                if (not is_slot_forecast and has_prior_fc)
                else pred_fc_price
            )
            explicit_status = str(pred.get("status_label") or "").strip()
            status = explicit_status if explicit_status else f"FORECAST · {forecast_from}"
        elif carried_from:
            session_close_target = carried_target_close if carried_target_close is not None else pred_fc_price
            if pd.notna(session_close_target) and float(session_close_target) > 0:
                carried_target_close = float(session_close_target)

            if pd.notna(actual_price) and float(actual_price) > 0 and pd.notna(session_close_target) and float(session_close_target) > 0:
                # Recompute implied remaining return from this slot's observed
                # quote to the carried 15:30 session-close target, and advance
                # the anchor for subsequent future slots.
                exp_ret = (float(session_close_target) / float(actual_price)) - 1.0
                anchor_price = float(actual_price)
                if pd.notna(horizon) and float(horizon) > 0:
                    anchor_horizon = float(horizon)
            elif (
                pd.notna(session_close_target)
                and float(session_close_target) > 0
                and anchor_price is not None
                and anchor_price > 0
                and anchor_horizon is not None
                and anchor_horizon > 0
                and pd.notna(horizon)
            ):
                # Scale remaining expected return to the fraction of horizon left
                # until 15:30 close rather than repeating the stale source return.
                remaining = max(0.0, min(float(horizon), anchor_horizon))
                exp_ret = (float(session_close_target) / anchor_price) ** (remaining / anchor_horizon) - 1.0

            fc_price = float(prior_fc_price) if has_prior_fc else session_close_target
            status = f"LATEST · {carried_from}"
            if str(slot.get("carried_reason") or "").strip():
                status += f" · {str(slot['carried_reason']).strip()}"
        else:
            # The reference basis is the slot's own actual price when it exists.
            # When the actual is missing, capture stores the previous predicted
            # close here and labels the source so the target is reproducible.
            if not status:
                if pred:
                    status = "STORED"
                elif slot.get("prediction_file_stored"):
                    status = "NO_ROW"
                elif slot.get("is_upcoming") or slot.get("is_lagging"):
                    status = "PENDING"
                else:
                    status = "MISSING"
            elif reference_source == "PREVIOUS_PREDICTED_CLOSE":
                # Make it explicit that this slot had no actual quote and its
                # calculation chained to the last predicted session-close value.
                status = f"{status} · CHAINED"

            if pd.notna(pred_fc_price) and float(pred_fc_price) > 0:
                carried_target_close = float(pred_fc_price)
                base_price = (
                    float(actual_price)
                    if pd.notna(actual_price) and float(actual_price) > 0
                    else (float(ref_price) if pd.notna(ref_price) and float(ref_price) > 0 else None)
                )
                if base_price is not None:
                    anchor_price = base_price
                if pd.notna(horizon) and float(horizon) > 0:
                    anchor_horizon = float(horizon)
            fc_price = float(prior_fc_price) if has_prior_fc else pred_fc_price

        if pd.notna(exp_ret) and abs(float(exp_ret)) < 5e-5:
            # Avoid rendering "-0.00%" when remaining horizon hits zero.
            exp_ret = 0.0
        rows.append({
            "Slot (IST)": slot.get("slot_label", "—"),
            "Horizon (min)": float(horizon) if pd.notna(horizon) else np.nan,
            "Signal": str(pred.get("signal") or "—"),
            "Advisory": str(pred.get("advisory_signal") or "—"),
            "Execution gate": str(pred.get("execution_gate") or "—"),
            "P(up)": float(prob) * 100.0 if pd.notna(prob) else np.nan,
            # Pre-formatted strings: a formatted NumberColumn renders null as
            # the literal "None" in the current Streamlit grid.
            "Exp. return (%)": f"{float(exp_ret) * 100.0:+.2f}%" if pd.notna(exp_ret) else "—",
            "Target close": f"₹{float(fc_price):,.2f}" if pd.notna(fc_price) else "—",
            "Actual (₹)": f"₹{float(actual_price):,.2f}" if pd.notna(actual_price) else "—",
            "Status": status,
        })
    return pd.DataFrame(rows, columns=list(SLOT_TABLE_COLUMNS))


LIVE_ACTION_TABLE_COLUMNS = (
    "Symbol",
    "Issued At (IST)",
    "Horizon",
    "Target (IST)",
    "Signal",
    "Advisory",
    "Execution gate",
    "P(up)",
    "Exp. return (%)",
    "Predicted (₹)",
    "Actual (₹)",
)


def build_live_action_rows(
    predictions_df: pd.DataFrame,
    *,
    symbols: list[str] | None = None,
    horizons: list[str] | None = None,
) -> pd.DataFrame:
    """Build formatted Live Action Table rows: latest ``issued_at`` per ``(symbol, horizon)``.

    Explicitly includes ``issued_at``, ``horizon``, and ``target_ts`` in
    ``Asia/Kolkata`` so no prediction collapses across horizons or timestamps.
    """
    from forecast_identity import build_live_action_table

    live = build_live_action_table(predictions_df, symbols=symbols, horizons=horizons)
    if live.empty:
        return pd.DataFrame(columns=list(LIVE_ACTION_TABLE_COLUMNS))

    rows: list[dict[str, Any]] = []
    for _, r in live.iterrows():
        prob = pd.to_numeric(pd.Series([r.get("probability_up")]), errors="coerce").iloc[0]
        exp_ret = pd.to_numeric(pd.Series([r.get("expected_return")]), errors="coerce").iloc[0]
        pred_px = pd.to_numeric(pd.Series([r.get("predicted_price")]), errors="coerce").iloc[0]
        act_px = pd.to_numeric(pd.Series([r.get("actual_price")]), errors="coerce").iloc[0]
        rows.append(
            {
                "Symbol": str(r.get("symbol") or ""),
                "Issued At (IST)": str(r.get("issued_at_ist") or "—"),
                "Horizon": str(r.get("horizon") or "—"),
                "Target (IST)": str(r.get("target_ts_ist") or "—"),
                "Signal": str(r.get("signal") or "—"),
                "Advisory": r.get("advisory_signal") if pd.notna(r.get("advisory_signal")) else "—",
                "Execution gate": r.get("execution_gate") if pd.notna(r.get("execution_gate")) else "—",
                "P(up)": float(prob) * 100.0 if pd.notna(prob) else np.nan,
                "Exp. return (%)": f"{float(exp_ret) * 100.0:+.2f}%" if pd.notna(exp_ret) else "—",
                "Predicted (₹)": f"₹{float(pred_px):,.2f}" if pd.notna(pred_px) else "—",
                "Actual (₹)": f"₹{float(act_px):,.2f}" if pd.notna(act_px) else "—",
            }
        )
    return pd.DataFrame(rows, columns=list(LIVE_ACTION_TABLE_COLUMNS))


def build_revision_audit_rows(
    predictions_df: pd.DataFrame,
    *,
    symbol: str | None = None,
    target_ts: Any = None,
    horizon: str | None = None,
) -> pd.DataFrame:
    """Build Revision / Audit table showing all append-only forecasts ordered by ``issued_at``."""
    from forecast_identity import build_revision_audit_table

    audit = build_revision_audit_table(
        predictions_df, symbol=symbol, target_ts=target_ts, horizon=horizon
    )
    if audit.empty:
        return pd.DataFrame(
            columns=[
                "Rev #",
                "Symbol",
                "Issued At (IST)",
                "Horizon",
                "Target (IST)",
                "Lead (min)",
                "Signal",
                "P(up)",
                "Predicted (₹)",
                "Actual (₹)",
            ]
        )

    rows: list[dict[str, Any]] = []
    for _, r in audit.iterrows():
        prob = pd.to_numeric(pd.Series([r.get("probability_up")]), errors="coerce").iloc[0]
        pred_px = pd.to_numeric(pd.Series([r.get("predicted_price")]), errors="coerce").iloc[0]
        act_px = pd.to_numeric(pd.Series([r.get("actual_price")]), errors="coerce").iloc[0]
        lead_m = pd.to_numeric(pd.Series([r.get("lead_minutes")]), errors="coerce").iloc[0]
        rows.append(
            {
                "Rev #": int(r.get("revision_seq") or 1),
                "Symbol": str(r.get("symbol") or ""),
                "Issued At (IST)": str(r.get("issued_at_ist") or "—"),
                "Horizon": str(r.get("horizon") or "—"),
                "Target (IST)": str(r.get("target_ts_ist") or "—"),
                "Lead (min)": float(lead_m) if pd.notna(lead_m) else np.nan,
                "Signal": str(r.get("signal") or "—"),
                "P(up)": float(prob) * 100.0 if pd.notna(prob) else np.nan,
                "Predicted (₹)": f"₹{float(pred_px):,.2f}" if pd.notna(pred_px) else "—",
                "Actual (₹)": f"₹{float(act_px):,.2f}" if pd.notna(act_px) else "—",
            }
        )
    return pd.DataFrame(rows)
