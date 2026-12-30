"""Presentation helpers for the frozen Swing publication; no scoring or trades."""
import pandas as pd

from swing_v3_1_i import VERSION


def swing_model_label(result):
    if result.get("status") != "READY":
        return "V3.1-I Guard · Awaiting publication"
    if result.get("selection_version") == VERSION:
        return "V3.1-I Guard"
    return "V3.1 · Legacy selection"


def swing_decision_label(result):
    if result.get("selection_version") != VERSION:
        return ""
    decision = result.get("adaptive_decision") or {}
    component = {"G": "G · Defensive", "H": "H · Diversified"}.get(decision.get("component"))
    breadth = decision.get("breadth_pct")
    if component is None or breadth is None or not 0 <= breadth <= 100:
        return "Adaptive selection details unavailable"
    return f"{component} · Market breadth {breadth:.1f}%"


def swing_publication_label(result):
    phase = {"PRELIMINARY": "Preliminary · News checked; open pending",
             "OPEN_VERIFIED": "Opening & news verified"}.get(
                 result.get("publication_status"), "Publication phase unavailable")
    decision = pd.to_datetime(result.get("decision_timestamp"), errors="coerce", utc=True)
    if pd.notna(decision):
        decision = decision.tz_convert("Asia/Kolkata")
        return f"Entry {decision:%d %b %Y} · {phase} · {decision:%H:%M} IST"
    return phase


def swing_allocation_label(picks):
    if not isinstance(picks, pd.DataFrame) or picks.empty or "i_weight_pct" not in picks:
        return ""
    weights = pd.to_numeric(picks["i_weight_pct"], errors="coerce")
    if weights.isna().any() or not weights.between(0, 100).all() or weights.sum() > 100.000001:
        return "Model allocation unavailable"
    total = min(100., weights.sum())
    return f"{len(picks)}/20 stocks · Model allocation {total:.1f}% · Cash {100-total:.1f}%"


def swing_stock_allocation(row):
    if not row:
        return ""
    sector = row.get("i_sector")
    weight = row.get("i_weight_pct")
    if pd.isna(sector):
        return ""
    if pd.isna(weight):
        return f"Sector: {sector} · Not in model basket"
    return f"Sector: {sector} · Model weight: {float(weight):.2f}%"

