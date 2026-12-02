#!/usr/bin/env python3
"""Write the full-session 5-minute slot table (09:15 ... 15:30) for one symbol, in the desk-export CSV format.

  python build_session_table.py --bundle out/candidate_bundle.joblib --symbol XYZ --date 2026-12-01 --now 14:45 \
      --bars-parquet bars_5m.parquet --market-parquet nifty_5m.parquet [--fno-parquet fno.parquet] \
      [--context-parquet daily_context.parquet] [--stored-csv 2026-12-01T09-15_export.csv] --out table.csv

Bars must be CLOSE-stamped 5-minute candles (first 09:20, last 15:30) with columns symbol, Timestamp, Open..Volume, and must
include prior sessions (the model needs them for yesterday's range and volume profile). ``--now`` is the IST clock time of
the snapshot: no bar after it is read. ``--stored-csv`` keeps the live PREDICTED rows of an earlier export untouched (only the
Horizon column is snapped back to the grid) and fills the rest by replay.
"""
from __future__ import annotations

import argparse

import joblib
import numpy as np
import pandas as pd

import features_5m_v2 as F2
import pretrain_pipeline as P
import session_table_v2 as T


def _stored_from_export(path: str, day: pd.Timestamp) -> dict:
    df = pd.read_csv(path, encoding="utf-8-sig")
    out = {}
    for _, r in df.iterrows():
        status = str(r["Status"])
        if not status.startswith("PREDICTED") or pd.isna(r["P(up)"]):
            continue
        hh, mm = str(r["Slot (IST)"])[:5].split(":")
        slot = day + pd.Timedelta(hours=int(hh), minutes=int(mm))
        er = float(str(r["Exp. return (%)"]).replace("%", "")) / 100.0
        tgt = float(str(r["Target close"]).replace("₹", "").replace(",", ""))
        out[slot] = {"p": float(r["P(up)"]) / 100.0, "er": er, "target": tgt, "signal": r["Signal"], "status": status}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--symbol", required=True)
    ap.add_argument("--date", required=True)
    ap.add_argument("--now", default="15:30", help="IST HH:MM of the snapshot")
    ap.add_argument("--bars-parquet", required=True)
    ap.add_argument("--market-parquet", required=True)
    ap.add_argument("--fno-parquet")
    ap.add_argument("--context-parquet", action="append", default=[])
    ap.add_argument("--stored-csv")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    bundle = joblib.load(a.bundle)["close"]
    if bundle.get("feature_set") != "v2":
        raise SystemExit("bundle is not a v2 bundle (train with pretrain_pipeline.py --feature-set v2)")
    bars = pd.read_parquet(a.bars_parquet)
    bars = bars[bars["symbol"].astype(str).str.upper() == a.symbol.upper()].copy()
    bars["Timestamp"] = P._ist(bars["Timestamp"])
    x = bars.set_index("Timestamp")[["Open", "High", "Low", "Close", "Volume"]].apply(pd.to_numeric, errors="coerce").dropna(subset=["Close"])
    x = x[~x.index.duplicated(keep="last")].sort_index()
    first = x.index.to_series().groupby(x.index.floor("D")).first()
    if ((first.dt.hour * 60 + first.dt.minute) == 9 * 60 + 15).mean() > 0.5:
        raise SystemExit("bars look OPEN-stamped (sessions start 09:15); re-stamp to bar-close times first")
    market = P.load_market(a.market_parquet)
    fno_sym = F2.prepare_fno(pd.read_parquet(a.fno_parquet), a.symbol) if a.fno_parquet else None
    frames = []
    for spec in a.context_parquet:
        if spec.endswith(":trade_date"):
            path, mode = spec[: -len(":trade_date")], "trade_date"
        else:
            path, mode = spec, ""
        f = pd.read_parquet(path)
        frames.append(F2.shift_trade_date_to_valid_from(f) if mode == "trade_date" else f)
    ctx_sym = F2.prepare_ctx_multi(frames, a.symbol, list(bundle.get("ctx_columns") or []) or None) if frames else None

    day = pd.Timestamp(a.date).tz_localize(T.IST)
    hh, mm = a.now.split(":")
    now = day + pd.Timedelta(hours=int(hh), minutes=int(mm))
    stored = _stored_from_export(a.stored_csv, day) if a.stored_csv else None
    df = T.replay_session(bundle, x, market, day, now, fno_sym, ctx_sym, stored)
    T.write_csv(df, a.out)
    print(df.to_string(index=False))
    print(f"\nwrote {a.out} ({len(df)} slots; signals are forced to HOLD unless the bundle passed its gate: {bundle.get('gate')})")


if __name__ == "__main__":
    main()
