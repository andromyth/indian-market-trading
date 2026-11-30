"""Single readiness contract for stored ALL-NSE intraday predictions.

The Live desk and Paper Trading must agree on what "a usable persisted
prediction" means. They previously diverged: the desk re-implemented a weaker
manifest check while Paper Trading used this stricter row-level contract. This
module is the one definition both paths import.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

MATCHED_LINK_STATUS = "MATCHED_TO_SNAPSHOT_QUOTE"
CHAINED_REFERENCE_LINK_STATUS = "CHAINED_REFERENCE_NO_CURRENT_QUOTE"
CHAINED_REFERENCE_SOURCE = "PREVIOUS_PREDICTED_CLOSE"


def _finite_positive(value: Any) -> bool:
    number = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
    return bool(pd.notna(number) and np.isfinite(float(number)) and float(number) > 0)


def stored_prediction_is_ready(row: Any) -> bool:
    """True for a persisted, usable, successfully predicted row.

    Accepts any mapping-like object (``dict`` or a pandas ``Series``) so the
    Live desk and Paper Trading share one readiness contract. A row is ready
    only when it is stored, linked to a valid reference basis, marked
    ``PREDICTED*``, and carries a finite session-close probability.

    Two reference bases are valid:

    ``MATCHED_TO_SNAPSHOT_QUOTE``
        The slot's own actual quote was present and matched the prediction row.
    ``CHAINED_REFERENCE_NO_CURRENT_QUOTE``
        The slot's actual quote was missing, so the calculation used the last
        predicted session-close value. The row must explicitly declare that
        source and carry a finite positive reference price; a chained row with
        no base is never treated as ready.
    """
    if row is None or not hasattr(row, "get"):
        return False
    try:
        if len(row) == 0:
            return False
    except TypeError:
        return False
    if not bool(row.get("_prediction_row_stored")):
        return False
    link_status = str(row.get("prediction_snapshot_link_status") or "")
    if link_status == CHAINED_REFERENCE_LINK_STATUS:
        if str(row.get("reference_price_source") or "").upper() != CHAINED_REFERENCE_SOURCE:
            return False
        if not _finite_positive(row.get("reference_price")):
            return False
    elif link_status != MATCHED_LINK_STATUS:
        return False
    if not str(row.get("prediction_status") or "").upper().startswith("PREDICTED"):
        return False
    probability = pd.to_numeric(
        pd.Series([row.get("probability_up_session_close")]), errors="coerce"
    ).iloc[0]
    return bool(pd.notna(probability) and np.isfinite(float(probability)))
