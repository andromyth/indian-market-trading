#!/usr/bin/env python3
"""Build the daily context parquet used by the to-close model (v2).

Runs wherever yfinance is reachable (NOT in the Cloud Run live worker). Output goes to Drive at
``daily_context.CONTEXT_REMOTE`` by whatever job you already use for uploads.

  python build_daily_context.py --start 2024-06-01 --end 2026-12-02 --out daily_context.parquet \
      [--extra news_features.parquet:trade_date] [--extra delivery_pct.parquet:trade_date]

``--extra`` takes any (date[, symbol], numeric columns) parquet. Suffix ``:trade_date`` when the date is the NSE trade date of
EOD data (it then becomes usable from the next weekday). Scored news (selfdriving/sd_news_features.py) and delivery share
need a per-symbol daily frame produced by their own jobs; their schemas are not read here.
"""
from __future__ import annotations

import argparse

import pandas as pd

import daily_context as C
from features_5m_v2 import shift_trade_date_to_valid_from


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--extra", action="append", default=[])
    ap.add_argument("--no-global", action="store_true")
    a = ap.parse_args()
    frames = []
    sessions = list(pd.bdate_range(a.start, a.end))
    if not a.no_global:
        from selfdriving.sd_global_cues import fetch_global_daily
        long = fetch_global_daily(a.start, a.end)
        failed = long.attrs.get("failed", {})
        if failed:
            print("global series that failed to download (left NaN):", failed)
        frames.append(C.global_context_from_long(long, sessions))
    for spec in a.extra:
        if spec.endswith(":trade_date"):
            path, mode = spec[: -len(":trade_date")], "trade_date"
        else:
            path, mode = spec, ""
        f = pd.read_parquet(path)
        frames.append(shift_trade_date_to_valid_from(f) if mode == "trade_date" else f)
    out = C.merge_context(*frames)
    out.to_parquet(a.out, index=False)
    print(f"wrote {a.out}: {len(out)} rows, {out.shape[1] - 2} context columns")


if __name__ == "__main__":
    main()
