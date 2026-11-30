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
    "Status",
)


def build_slot_table_rows(slots: list[dict[str, Any]] | None) -> pd.DataFrame:
    """One display row per 5-minute slot for the intraday desk table.

    Stored cycles carry the persisted signal, P(up), expected return and
    session-close target. Slots without a stored prediction stay in the table
    with an explicit status instead of silently disappearing:

    ``PENDING``   upcoming or recently elapsed slot still being inferred,
    ``MISSING``   older elapsed slot with no persisted prediction (gap),
    ``NO_ROW``    prediction file stored but it has no row for the symbol.

    Missing numbers are emitted as an em dash string so no grid renders the
    literal ``None`` for a missing value.
    """
    rows: list[dict[str, Any]] = []
    for slot in slots or []:
        pred = slot.get("prediction") or {}
        horizon = pd.to_numeric(pred.get("horizon_minutes"), errors="coerce")
        if pd.isna(horizon):
            horizon = pd.to_numeric(slot.get("horizon_minutes"), errors="coerce")
        prob = pd.to_numeric(pred.get("probability_up"), errors="coerce")
        exp_ret = pd.to_numeric(pred.get("expected_return"), errors="coerce")
        ref_price = pd.to_numeric(pred.get("actual_market_value"), errors="coerce")
        fc_price = (
            float(ref_price) * (1.0 + float(exp_ret))
            if pd.notna(ref_price) and pd.notna(exp_ret) else np.nan
        )
        status = str(pred.get("prediction_status") or "").strip().upper()
        if not status:
            if pred:
                status = "STORED"
            elif slot.get("prediction_file_stored"):
                status = "NO_ROW"
            elif slot.get("is_upcoming") or slot.get("is_lagging"):
                status = "PENDING"
            else:
                status = "MISSING"
        rows.append({
            "Slot (IST)": slot.get("slot_label", "—"),
            "Horizon (min)": float(horizon) if pd.notna(horizon) else np.nan,
            "Signal": str(pred.get("signal") or "—"),
            "P(up)": float(prob) * 100.0 if pd.notna(prob) else np.nan,
            # Pre-formatted strings: a formatted NumberColumn renders null as
            # the literal "None" in the current Streamlit grid.
            "Exp. return (%)": f"{float(exp_ret) * 100.0:+.2f}%" if pd.notna(exp_ret) else "—",
            "Target close": f"₹{float(fc_price):,.2f}" if pd.notna(fc_price) else "—",
            "Status": status,
        })
    return pd.DataFrame(rows, columns=list(SLOT_TABLE_COLUMNS))
