"""Synthetic NSE-like 5-minute bars with KNOWN structure, used only to test mechanics (leakage, parity, scaling,
and whether the model can recover an effect that is really there). It says nothing about real-market accuracy.

Bars are CLOSE-stamped: 09:20 ... 15:30 (75 per session), prices rounded to a Rs 0.05 tick.
Switchable effects (all default to the strengths below):
  momentum   last-hour drift = momentum * (stock return of the first 6 bars) spread over the last 25 bars
  gap_revert part of the overnight gap is given back during the session
  beta       stock return = beta * NIFTY return + idiosyncratic
"""
from __future__ import annotations

import numpy as np
import pandas as pd

IST = "Asia/Kolkata"


def _sessions(n: int, start: str = "2025-01-06") -> list[pd.Timestamp]:
    return list(pd.bdate_range(start, periods=n))


def make_synth(n_sessions: int = 120, n_symbols: int = 12, seed: int = 11, momentum: float = 0.35,
               gap_revert: float = 0.30, beta_range: tuple[float, float] = (0.6, 1.4),
               base_price_range: tuple[float, float] = (80.0, 1800.0)) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    days = _sessions(n_sessions)
    stamps = pd.date_range("2000-01-01 09:20", "2000-01-01 15:30", freq="5min").time
    nb = len(stamps)
    u_shape = 1.0 + 0.9 * (np.cos(np.linspace(0, 2 * np.pi, nb)) * 0.5 + 0.5) - 0.45   # busier at open and close
    u_shape = u_shape / np.sqrt((u_shape ** 2).mean())
    mkt_sig_d = 0.009
    mrows, srows = [], []
    m_level = 20000.0
    mk_paths = {}
    for d in days:
        r = rng.standard_normal(nb) * mkt_sig_d / np.sqrt(nb) * u_shape
        mk_paths[d] = r
    for d in days:
        r = mk_paths[d]
        ov = rng.standard_normal() * 0.004
        m_level *= (1 + ov)
        px = m_level * np.cumprod(1 + r)
        m_level = px[-1]
        for k, t in enumerate(stamps):
            ts = pd.Timestamp.combine(d.date(), t).tz_localize(IST)
            mrows.append((ts, px[k], px[k], px[k], px[k], 0.0))
    market = pd.DataFrame(mrows, columns=["Timestamp", "Open", "High", "Low", "Close", "Volume"])

    for si in range(n_symbols):
        sym = f"SYN{si:02d}"
        price = float(rng.uniform(*base_price_range))
        beta = float(rng.uniform(*beta_range))
        log_sig = np.log(0.013) + rng.normal(0, 0.25)
        vol_base = float(rng.uniform(2e5, 2e6))
        prev_close = price
        for d in days:
            log_sig = 0.85 * log_sig + 0.15 * np.log(0.013) + rng.normal(0, 0.18)
            sig_d = float(np.exp(log_sig))
            gap = rng.standard_normal() * 0.45 * sig_d
            r_idio = rng.standard_normal(nb) * sig_d * 0.9 / np.sqrt(nb) * u_shape
            r = beta * mk_paths[d] + r_idio
            r[0] += gap
            first6 = r[:6].sum() - gap
            r[-25:] += momentum * first6 / 25.0
            r[1:] += -gap_revert * gap / (nb - 1)
            c = prev_close * np.cumprod(1 + r)
            c = np.round(c / 0.05) * 0.05
            c = np.maximum(c, 1.0)
            o = np.concatenate([[prev_close * (1 + gap)], c[:-1]])
            o = np.round(o / 0.05) * 0.05
            wick = np.abs(rng.standard_normal(nb)) * sig_d / np.sqrt(nb) * 0.5
            h = np.maximum(o, c) * (1 + wick)
            lo = np.minimum(o, c) * (1 - wick)
            h, lo = np.round(h / 0.05) * 0.05, np.round(lo / 0.05) * 0.05
            h, lo = np.maximum(h, np.maximum(o, c)), np.minimum(lo, np.minimum(o, c))
            vol = vol_base * np.exp(rng.normal(0, 0.35, nb)) * u_shape * (1 + 25 * np.abs(r))
            for k, t in enumerate(stamps):
                ts = pd.Timestamp.combine(d.date(), t).tz_localize(IST)
                srows.append((sym, ts, o[k], h[k], lo[k], c[k], float(vol[k])))
            prev_close = c[-1]
    bars = pd.DataFrame(srows, columns=["symbol", "Timestamp", "Open", "High", "Low", "Close", "Volume"])
    return bars, market.set_index("Timestamp")
