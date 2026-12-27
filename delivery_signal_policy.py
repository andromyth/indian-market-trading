"""Delivery policy bounds shared by selection, diagnostics and serving."""
from __future__ import annotations

import logging

import numpy as np

BUY_P = 0.60
SELL_P = 0.40
MIN_EXPECTED_RETURN = 0.0015
MIN_SAMPLES = 80
MIN_SELL_P = 0.10
DEFAULT = {
    "buy_probability_threshold": BUY_P,
    "sell_probability_threshold": SELL_P,
    "min_expected_return": MIN_EXPECTED_RETURN,
}


def valid_thresholds(buy, sell, min_return):
    return MIN_SELL_P <= sell < 0.50 < buy <= 0.90 and -0.05 <= min_return <= 0.05


def fallback_policy(reason):
    logging.getLogger(__name__).warning("Delivery signal policy fallback to DEFAULT: %s", reason)
    return {"status": "DEFAULT", "samples": 0, **DEFAULT}


def resolve_policy(candidate):
    """Reject the entire invalid policy, matching the serving loader."""
    if not isinstance(candidate, dict):
        return fallback_policy("missing or malformed policy")
    try:
        samples = int(candidate.get("samples", 0))
        buy = float(candidate.get("buy_probability_threshold", BUY_P))
        sell = float(candidate.get("sell_probability_threshold", SELL_P))
        min_return = float(candidate.get("min_expected_return", MIN_EXPECTED_RETURN))
    except (TypeError, ValueError, OverflowError):
        return fallback_policy("invalid sample count or nonnumeric threshold")
    if samples < MIN_SAMPLES or not valid_thresholds(buy, sell, min_return):
        return fallback_policy(
            f"samples={samples}, BUY={buy}, SELL={sell}, min_expected_return={min_return} "
            f"outside serving bounds (minimum SELL={MIN_SELL_P:.2f})"
        )
    return {
        "status": candidate.get("status", "ADAPTIVE"),
        "samples": samples,
        "buy_probability_threshold": buy,
        "sell_probability_threshold": sell,
        "min_expected_return": min_return,
        "updated_at": candidate.get("updated_at"),
        "method": candidate.get("method"),
    }


def policy_actions(p, r, buy, sell, min_return):
    if not valid_thresholds(buy, sell, min_return):
        raise ValueError("Delivery thresholds outside serving bounds")
    return np.where((p >= buy) & (r > min_return), "BUY",
                    np.where((p <= sell) & (r < -min_return), "SELL", "HOLD"))
CNC_ROUND_TRIP_COST_BPS = 30.0  # ~20 bps STT + ~10 bps brokerage/stamp/DP/slippage
NEXT_SESSION_COST_AWARE_MIN_RETURN = 0.0045  # 45 bps
SWING_MIN_EXPECTED_RETURN = 0.015  # 150 bps net-of-cost floor for 5-10d delivery swings
SWING_DEFAULT = {
    "buy_probability_threshold": 0.55,
    "sell_probability_threshold": 0.42,
    "min_expected_return": SWING_MIN_EXPECTED_RETURN,
    "round_trip_cost_bps": CNC_ROUND_TRIP_COST_BPS,
    "entry_top_quantile": 0.10,
    "exit_top_quantile": 0.30,
    "allow_fno_short": False,
}


def swing_policy_actions(
    p,
    r,
    buy: float = SWING_DEFAULT["buy_probability_threshold"],
    sell: float = SWING_DEFAULT["sell_probability_threshold"],
    min_return: float = SWING_DEFAULT["min_expected_return"],
    *,
    is_fno=None,
    allow_fno_short: bool = False,
):
    """Asymmetric Indian CNC cash-delivery signal mapping.

    Non-F&O bearish rows emit EXIT_OR_AVOID instead of SELL because overnight
    shorting is unavailable in Indian cash delivery (CNC).
    """
    if not valid_thresholds(buy, sell, min_return):
        raise ValueError("Delivery swing thresholds outside serving bounds")
    p_arr = np.asarray(p, dtype=float)
    r_arr = np.asarray(r, dtype=float)
    if is_fno is None:
        fno_mask = np.zeros_like(p_arr, dtype=bool)
    else:
        fno_mask = np.asarray(is_fno, dtype=float) >= 1.0
    bearish = (p_arr <= sell) & (r_arr < -min_return)
    bear_label = np.where(bearish & allow_fno_short & fno_mask, "SELL", "EXIT_OR_AVOID")
    return np.where((p_arr >= buy) & (r_arr > min_return), "BUY", np.where(bearish, bear_label, "HOLD"))
