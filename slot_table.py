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
    "P(up)",
    "Exp. return (%)",
    "Target close",
    "Actual (₹)",
    "Status",
)


def build_slot_table_rows(slots: list[dict[str, Any]] | None) -> pd.DataFrame:
    """One display row per 5-minute slot for the intraday desk table.

    Stored cycles carry the persisted signal, P(up), expected return and
    session-close target. A slot whose own actual quote was missing is still a
    stored cycle: capture infers it from the previous predicted close and emits
    ``reference_price_source = PREVIOUS_PREDICTED_CLOSE``, which this table
    labels ``CHAINED``. Every forecast targets the same session close, so a
    slot that has not been captured yet may instead carry the newest stored
    forecast forward (``carried_prediction``); those rows are labelled
    ``LATEST · HH:MM · CHAINED`` so they are never mistaken for a fresh per-slot
    prediction. Each carried slot's target close chains forward from the
    previous slot's predicted close rather than repeating an identical stale
    value. Slots with neither stay in the table with an explicit status:

    ``PENDING``   upcoming or recently elapsed slot still being inferred,
    ``MISSING``   older elapsed slot with no persisted prediction (gap),
    ``NO_ROW``    prediction file stored but it has no row for the symbol.

    Missing numbers are emitted as an em dash string so no grid renders the
    literal ``None`` for a missing value.
    """
    rows: list[dict[str, Any]] = []
    # Chain every carried-forward slot's target close to the previous slot's
    # predicted close so no two 5-minute intervals show identical numbers.
    previous_target_close: float | None = None
    for slot in slots or []:
        pred = slot.get("prediction") or {}
        carried_from = None
        if not pred and slot.get("carried_prediction"):
            pred = slot["carried_prediction"]
            carried_from = str(slot.get("carried_from_label") or "").strip() or "latest"
        if carried_from:
            # The carried forecast was made at an earlier slot; the row's own
            # horizon (time left from this slot) belongs in the Horizon column.
            horizon = np.nan
        else:
            horizon = pd.to_numeric(pred.get("horizon_minutes"), errors="coerce")
        if pd.isna(horizon):
            horizon = pd.to_numeric(slot.get("horizon_minutes"), errors="coerce")
        prob = pd.to_numeric(pred.get("probability_up"), errors="coerce")
        exp_ret = pd.to_numeric(pred.get("expected_return"), errors="coerce")
        reference_source = str(pred.get("reference_price_source") or "").strip().upper()
        status = str(pred.get("prediction_status") or "").strip().upper()
        if carried_from:
            # Chain the target close forward from the previous slot's predicted
            # close so each 5-minute slot shows its own evolving forecast
            # instead of repeating a stale identical value.
            if previous_target_close is not None and pd.notna(exp_ret):
                fc_price = previous_target_close * (1.0 + float(exp_ret))
            elif previous_target_close is not None:
                fc_price = previous_target_close
            else:
                ref_price = pd.to_numeric(pred.get("reference_price"), errors="coerce")
                if pd.isna(ref_price):
                    ref_price = pd.to_numeric(pred.get("actual_market_value"), errors="coerce")
                fc_price = (
                    float(ref_price) * (1.0 + float(exp_ret))
                    if pd.notna(ref_price) and pd.notna(exp_ret) else np.nan
                )
            status = f"LATEST · {carried_from} · CHAINED"
        else:
            # The reference basis is the slot's own actual price when it exists.
            # When the actual is missing, capture stores the previous predicted
            # close here and labels the source so the target is reproducible.
            ref_price = pd.to_numeric(pred.get("reference_price"), errors="coerce")
            if pd.isna(ref_price):
                ref_price = pd.to_numeric(pred.get("actual_market_value"), errors="coerce")
            fc_price = pd.to_numeric(pred.get("predicted_price"), errors="coerce")
            if pd.isna(fc_price):
                fc_price = (
                    float(ref_price) * (1.0 + float(exp_ret))
                    if pd.notna(ref_price) and pd.notna(exp_ret) else np.nan
                )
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
        # Remember this slot's predicted close so the next carried slot chains
        # from it instead of repeating a stale identical value.
        if pd.notna(fc_price):
            previous_target_close = float(fc_price)
        # Live actual price observed at this 5-minute slot (from the quote
        # snapshot captured at this slot's time). Distinct from the carried
        # prediction's stale actual_market_value so the desk can compare the
        # fixed session-close forecast against the live price at each slot.
        actual_price = pd.to_numeric(slot.get("actual_price"), errors="coerce")
        rows.append({
            "Slot (IST)": slot.get("slot_label", "—"),
            "Horizon (min)": float(horizon) if pd.notna(horizon) else np.nan,
            "Signal": str(pred.get("signal") or "—"),
            "P(up)": float(prob) * 100.0 if pd.notna(prob) else np.nan,
            # Pre-formatted strings: a formatted NumberColumn renders null as
            # the literal "None" in the current Streamlit grid.
            "Exp. return (%)": f"{float(exp_ret) * 100.0:+.2f}%" if pd.notna(exp_ret) else "—",
            "Target close": f"₹{float(fc_price):,.2f}" if pd.notna(fc_price) else "—",
            "Actual (₹)": f"₹{float(actual_price):,.2f}" if pd.notna(actual_price) else "—",
            "Status": status,
        })
    return pd.DataFrame(rows, columns=list(SLOT_TABLE_COLUMNS))
