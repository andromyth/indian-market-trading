"""Recover genuine execution-clock index Opens from the original minute candles.

Read-only inputs; write a separate, Close-aligned OHLC archive and provenance.
No provider API, credential lookup, fill-forward or historical overwrite.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from nse_trading_calendar import is_nse_trading_day

IST = "Asia/Kolkata"
FIELDS = ["Open", "High", "Low", "Close"]


def normalize(frame):
    frame = frame.copy()
    frame.columns = frame.columns.str.strip().str.capitalize()
    index = pd.DatetimeIndex(pd.to_datetime(frame.pop("Timestamp"), errors="raise"))
    frame.index = index.tz_localize(IST) if index.tz is None else index.tz_convert(IST)
    if frame.index.has_duplicates or frame.index.hasnans:
        raise ValueError("duplicate or missing source timestamps")
    frame = frame[FIELDS].apply(pd.to_numeric, errors="raise").sort_index()
    ok = np.isfinite(frame).all(axis=1) & frame.gt(0).all(axis=1)
    ok &= frame.High.ge(frame[["Open", "Close", "Low"]].max(axis=1))
    ok &= frame.Low.le(frame[["Open", "Close", "High"]].min(axis=1))
    return frame.loc[ok]


def resample(minutes):
    """Minute inputs start at 09:15. Require all five actual minute rows per bar."""
    ts = minutes.index
    if not ts.equals(ts.floor("min")):
        raise ValueError("source is not on the minute grid")
    minutes = minutes.between_time("09:15", "15:29")
    grouped = minutes.resample("5min", closed="left", label="right")
    bars = grouped.agg(dict(Open="first", High="max", Low="min", Close="last"))
    return bars.loc[grouped.size().eq(5)]


def verified_sessions(bars, reference):
    """Require genuine bars through the MIS exit and independent Close alignment.

    Tolerances are data-quality checks in index bps. They are independent of
    strategy scores. Compare only observed same-stamp closes; reject ambiguous days.
    """
    frames, audit = [], []
    for day, rows in bars.groupby(bars.index.normalize()):
        if not is_nse_trading_day(day.date()):
            continue
        needed = pd.date_range(day + pd.Timedelta(minutes=560),
                               day + pd.Timedelta(minutes=915), freq="5min")
        common = rows.Close.to_frame("source").join(reference.rename("reference"), how="inner").dropna()
        err = (common.source / common.reference - 1).abs() * 1e4
        aligned = len(err) >= 30 and err.quantile(.99) <= 2 and err.max() <= 10
        complete = needed.isin(rows.index).all()
        audit.append({"session": str(day.date()), "bars": len(rows), "overlap": len(err),
                      "p99_bps": float(err.quantile(.99)) if len(err) else None,
                      "max_bps": float(err.max()) if len(err) else None,
                      "accepted": bool(aligned and complete)})
        if aligned and complete:
            frames.append(rows)
    empty = bars.iloc[:0]
    return pd.concat(frames) if frames else empty, audit


def recover_opens(reference, original, recovered):
    """Select one source for a session. Never mix index Open sources intraday."""
    verified, audit = verified_sessions(recovered, reference)
    needed = pd.timedelta_range("09:20:00", "15:10:00", freq="5min")
    accepted = []
    for day, rows in verified.groupby(verified.index.normalize()):
        stamps = day + needed
        if not stamps.isin(original.dropna().index).all():
            accepted.append(rows.Open.rename("Open").set_axis(rows.index - pd.Timedelta(minutes=5)))
    if not accepted:
        return original, audit
    additions = pd.concat(accepted)
    replaced = original.index.normalize().isin(additions.index.normalize())
    return pd.concat([original.loc[~replaced], additions]).sort_index(), audit


def main():
    from mis_research_data import fingerprint
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference", required=True, type=Path)
    p.add_argument("--minute-csv", nargs="+", required=True, type=Path)
    p.add_argument("--source-revision", required=True)
    p.add_argument("--through", required=True, help="Last completed session YYYY-MM-DD")
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    ref = pd.read_parquet(a.reference)
    ref = ref.rename(columns=str.capitalize)
    idx = pd.DatetimeIndex(ref.pop("Timestamp"))
    ref.index = idx.tz_localize(IST) if idx.tz is None else idx.tz_convert(IST)
    if ref.index.has_duplicates:
        raise ValueError("duplicate reference stamps")
    before = fingerprint([a.reference, *a.minute_csv], a.reference.parent)
    mins = normalize(pd.concat([pd.read_csv(f) for f in a.minute_csv], ignore_index=True))
    cutoff = pd.Timestamp(a.through, tz=IST) + pd.Timedelta(days=1)
    bars, audit = verified_sessions(resample(mins.loc[mins.index < cutoff]), ref.Close)
    if bars.empty:
        raise ValueError("no verified sessions")
    if before != fingerprint([a.reference, *a.minute_csv], a.reference.parent):
        raise RuntimeError("input changed during recovery")
    a.out.mkdir(parents=True, exist_ok=False)
    file = a.out / "nifty50_5m_execution_ohlc.parquet"
    bars.rename_axis("Timestamp").reset_index().to_parquet(file, index=False)
    (a.out / "provenance.json").write_text(json.dumps(
        dict(source_revision=a.source_revision, timestamp="bar_close_ist", through=a.through,
             inputs=before, output=fingerprint([file], a.out), sessions=audit), indent=2))
    print("Verified sessions:", bars.index.normalize().nunique(), "rows:", len(bars))


if __name__ == "__main__":
    main()
