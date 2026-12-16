"""Realistic ticket-aware NSE equity intraday (MIS) transaction cost module.

Computes exact round-trip statutory and brokerage charges in INR and bps
for NSE cash-equity intraday (MIS) trades, plus configurable round-trip
slippage sensitivity tiers.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

BrokerageMode = Literal["capped_3bps_20inr", "flat_20inr"]

DEFAULT_NOTIONAL_INR = 50_000.0
SCALE_NOTIONAL_INR = 200_000.0
SLIPPAGE_TIERS_BPS: tuple[float, ...] = (0.0, 10.0, 15.0, 25.0)
PRIMARY_SLIPPAGE_BPS = 15.0

STT_SELL_RATE = 0.00025          # 0.025% on sell leg only (intraday equity)
STAMP_BUY_RATE = 0.00003         # 0.003% on buy leg only (MIS, not 0.015% CNC)
NSE_TXN_RATE = 0.0000307         # 0.00307% on total turnover
SEBI_TURNOVER_RATE = 0.000001    # 0.0001% (Rs 10 / crore) on total turnover
GST_RATE = 0.18                  # 18% on brokerage + NSE txn + SEBI fee
CAPPED_BROKERAGE_RATE = 0.0003   # 3 bps per executed leg
BROKERAGE_CAP_INR = 20.0         # Rs 20 cap per executed leg


@dataclass(frozen=True)
class CostBreakdown:
    notional_inr: float
    brokerage_mode: BrokerageMode
    brokerage_inr: float
    stt_inr: float
    stamp_duty_inr: float
    nse_txn_inr: float
    sebi_fee_inr: float
    gst_inr: float
    direct_charges_inr: float
    direct_charges_bps: float
    slippage_bps: float
    total_cost_inr: float
    total_cost_bps: float


def leg_brokerage_inr(leg_value: float, mode: BrokerageMode = "capped_3bps_20inr") -> float:
    """Compute brokerage in INR for a single executed order leg."""
    if leg_value <= 0.0:
        raise ValueError("leg_value must be positive")
    if mode == "capped_3bps_20inr":
        return float(min(BROKERAGE_CAP_INR, CAPPED_BROKERAGE_RATE * leg_value))
    if mode == "flat_20inr":
        return float(BROKERAGE_CAP_INR)
    raise ValueError(f"Unsupported brokerage mode: {mode!r}")


def round_trip_cost_breakdown(
    notional_inr: float = DEFAULT_NOTIONAL_INR,
    *,
    brokerage_mode: BrokerageMode = "capped_3bps_20inr",
    slippage_bps: float = PRIMARY_SLIPPAGE_BPS,
    side: int = 1,
    gross_return: float = 0.0,
) -> CostBreakdown:
    """Return itemized NSE MIS round-trip charges and bps for a trade.

    Parameters
    ----------
    notional_inr:
        Entry notional value in INR (e.g. 50_000 or 200_000).
    brokerage_mode:
        ``"capped_3bps_20inr"`` or ``"flat_20inr"``.
    slippage_bps:
        Round-trip market-impact / slippage in basis points (e.g. 0, 10, 15, 25).
    side:
        +1 for Long (buy entry, sell exit), -1 for Short (sell entry, buy exit).
    gross_return:
        Optional realized gross return (fractional, e.g. 0.02 for +2%) to scale
        the exit leg notional; 0.0 evaluates the standard symmetric round-trip.
    """
    if notional_inr <= 0.0:
        raise ValueError("notional_inr must be positive")
    if side not in (1, -1):
        raise ValueError("side must be +1 or -1")
    if slippage_bps < 0.0:
        raise ValueError("slippage_bps must be non-negative")

    entry_val = float(notional_inr)
    if side == 1:
        buy_val = entry_val
        sell_val = max(1e-6, entry_val * (1.0 + float(gross_return)))
    else:
        sell_val = entry_val
        buy_val = max(1e-6, entry_val * (1.0 - float(gross_return)))

    turnover = buy_val + sell_val
    brokerage = leg_brokerage_inr(buy_val, brokerage_mode) + leg_brokerage_inr(sell_val, brokerage_mode)
    stt = STT_SELL_RATE * sell_val
    stamp = STAMP_BUY_RATE * buy_val
    nse_txn = NSE_TXN_RATE * turnover
    sebi = SEBI_TURNOVER_RATE * turnover
    gst = GST_RATE * (brokerage + nse_txn + sebi)

    direct_inr = brokerage + stt + stamp + nse_txn + sebi + gst
    direct_bps = direct_inr / entry_val * 1e4
    slippage_inr = entry_val * (float(slippage_bps) / 1e4)
    total_inr = direct_inr + slippage_inr
    total_bps = direct_bps + float(slippage_bps)

    return CostBreakdown(
        notional_inr=entry_val,
        brokerage_mode=brokerage_mode,
        brokerage_inr=brokerage,
        stt_inr=stt,
        stamp_duty_inr=stamp,
        nse_txn_inr=nse_txn,
        sebi_fee_inr=sebi,
        gst_inr=gst,
        direct_charges_inr=direct_inr,
        direct_charges_bps=direct_bps,
        slippage_bps=float(slippage_bps),
        total_cost_inr=total_inr,
        total_cost_bps=total_bps,
    )


def round_trip_cost_bps_vec(
    gross_returns: np.ndarray,
    sides: np.ndarray,
    *,
    notional_inr: float = DEFAULT_NOTIONAL_INR,
    brokerage_mode: BrokerageMode = "capped_3bps_20inr",
    slippage_bps: float = PRIMARY_SLIPPAGE_BPS,
) -> np.ndarray:
    """Vectorized round-trip total cost in bps (direct fees + slippage)."""
    if notional_inr <= 0.0:
        raise ValueError("notional_inr must be positive")
    if slippage_bps < 0.0:
        raise ValueError("slippage_bps must be non-negative")
    ret = np.asarray(gross_returns, dtype=float)
    s = np.asarray(sides, dtype=int)
    entry_val = float(notional_inr)

    exit_mult = np.where(s == 1, 1.0 + ret, 1.0 - ret)
    exit_val = np.maximum(1e-6, entry_val * exit_mult)
    buy_val = np.where(s == 1, entry_val, exit_val)
    sell_val = np.where(s == 1, exit_val, entry_val)
    turnover = buy_val + sell_val

    if brokerage_mode == "capped_3bps_20inr":
        brok = np.minimum(BROKERAGE_CAP_INR, CAPPED_BROKERAGE_RATE * buy_val) + np.minimum(
            BROKERAGE_CAP_INR, CAPPED_BROKERAGE_RATE * sell_val
        )
    elif brokerage_mode == "flat_20inr":
        brok = np.full_like(ret, 2.0 * BROKERAGE_CAP_INR, dtype=float)
    else:
        raise ValueError(f"Unsupported brokerage mode: {brokerage_mode!r}")

    stt = STT_SELL_RATE * sell_val
    stamp = STAMP_BUY_RATE * buy_val
    nse_txn = NSE_TXN_RATE * turnover
    sebi = SEBI_TURNOVER_RATE * turnover
    gst = GST_RATE * (brok + nse_txn + sebi)

    direct_bps = (brok + stt + stamp + nse_txn + sebi + gst) / entry_val * 1e4
    return direct_bps + float(slippage_bps)


def net_return_bps(
    gross_returns: np.ndarray,
    sides: np.ndarray,
    *,
    notional_inr: float = DEFAULT_NOTIONAL_INR,
    brokerage_mode: BrokerageMode = "capped_3bps_20inr",
    slippage_bps: float = PRIMARY_SLIPPAGE_BPS,
) -> np.ndarray:
    """Convert fractional gross returns to net returns in bps after exact MIS costs."""
    ret = np.asarray(gross_returns, dtype=float)
    cost_bps = round_trip_cost_bps_vec(
        ret,
        sides,
        notional_inr=notional_inr,
        brokerage_mode=brokerage_mode,
        slippage_bps=slippage_bps,
    )
    return ret * 1e4 - cost_bps
