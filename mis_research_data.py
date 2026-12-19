"""Read-only sources and reference outcomes for the candidate MIS experiments."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from intraday_liquid_mis import BAR

IST = "Asia/Kolkata"


def fingerprint(paths, root):
    files = {}
    for path in sorted(set(paths)):
        path = Path(path)
        with path.open("rb") as stream:
            key = str(path.relative_to(root)) if path.is_relative_to(root) else path.name
            files[key] = hashlib.file_digest(stream, "sha256").hexdigest()
    return files


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def source_csv(path):
    """The original Kaggle timestamps are start-of-bar IST. No filling or resampling."""
    frame = pd.read_csv(path, usecols=["date", "open", "close"])
    ts = pd.DatetimeIndex(pd.to_datetime(frame.pop("date"), errors="raise"))
    frame.index = ts.tz_localize(IST) if ts.tz is None else ts.tz_convert(IST)
    frame = frame.sort_index().between_time("09:15", "15:25")
    if frame.index.has_duplicates or not frame.index.equals(frame.index.floor("5min")):
        raise ValueError(f"ambiguous bar starts in {path.name}")
    frame = frame.apply(pd.to_numeric, errors="coerce")
    return frame.where(np.isfinite(frame) & frame.gt(0))


def execution_benchmark(market, kaggle=None):
    """An observed Open is executable-clock context. A Close is never its substitute."""
    opens = pd.Series(dtype=float, index=market.index[:0])
    if "Open" in market:
        o = pd.to_numeric(market.Open, errors="coerce")
        opens = o.where(np.isfinite(o) & o.gt(0)).dropna()
        opens.index = opens.index - BAR
    if kaggle is not None:
        raw = source_csv(kaggle)
        prior = raw.close.set_axis(raw.index + BAR).reindex(market.index)
        common = prior.notna() & market.Close.notna()
        if not common.any() or not np.allclose(prior[common], market.Close[common], rtol=1e-5):
            raise ValueError("NIFTY source has no verified close-stamp alignment")
        opens = opens.combine_first(raw.open.dropna())
    return opens.sort_index()


def regime_features(table, vix_path=None):
    """Compute simultaneous breadth and trend on the eligible decision set only."""
    ts = table.decision_ts
    eligible = table.liquid_mis_ok
    ret = table.session_return.where(eligible)
    enough = ret.groupby(ts).transform("count").ge(5)
    out = pd.DataFrame(index=table.index)
    out["breadth"] = ret.gt(0).where(ret.notna()).groupby(ts).transform("mean").where(enough)
    out["market_trend"] = ret.groupby(ts).transform("mean").where(enough)
    out["vix_level"] = out["vix_change"] = np.nan
    if vix_path is not None:
        vix = source_csv(vix_path)
        start = vix.index.normalize() + pd.Timedelta(hours=9, minutes=15)
        origin = vix.open.reindex(start).to_numpy()
        out["vix_level"] = ts.map(vix.close.set_axis(vix.index + BAR))
        out["vix_change"] = ts.map((vix.close / origin - 1).set_axis(vix.index + BAR))
    return out.astype("float32")


def barrier_returns(bars, labels, risk):
    """Side-specific 2 ATR profit, 1 ATR stop, scheduled Open time stop.

    Search only bars after the decision and ending by the exit. Gaps through
    stops fill at the worse Open. With both hits in one candle assume stop
    first. Missing path data before first touch invalidates that outcome.
    """
    idx = labels.index
    entry = labels.entry_open.to_numpy()
    scale = risk.to_numpy()
    stop = labels.session_exit_ts
    result = {}
    for sign, side in [(1, "long"), (-1, "short")]:
        r = sign * labels.raw_session_exit.to_numpy().copy()
        active = np.isfinite(r) & np.isfinite(scale) & (scale > 0)
        r[~active] = np.nan
        for j in range(1, 76):
            pos = np.flatnonzero(active & np.asarray(idx + j * BAR <= stop))
            if not len(pos):
                break
            path = bars.reindex(idx[pos] + j * BAR)[["Open", "High", "Low"]].to_numpy(float)
            op, high, low = path.T
            bad = (~np.isfinite(path).all(axis=1) | (low <= 0) | (high < op) | (low > op))
            opening = sign * (op / entry[pos] - 1)
            best = sign * ((high if sign > 0 else low) / entry[pos] - 1)
            worst = sign * ((low if sign > 0 else high) / entry[pos] - 1)
            sl = worst <= -scale[pos]
            tp = best >= 2 * scale[pos]
            r[pos[tp]] = 2 * scale[pos[tp]]
            r[pos[sl]] = np.minimum(-scale[pos[sl]], opening[sl])
            r[pos[bad]] = np.nan
            active[pos[bad | sl | tp]] = False
        result["barrier_" + side] = r
    return pd.DataFrame(result, index=idx)
