#!/usr/bin/env python3
"""Build the daily context parquet used by the intraday v2 & multi-horizon models.

Combines:
  1. Point-in-time global market cues (selfdriving/sd_global_cues.py, yfinance)
  2. Live financial-news PIT scores (processed/live_news/website_news_pit_2026.parquet)
  3. NSE corporate announcements & actions PIT replay (processed/pit_replay/*_2026.parquet)
  4. Any additional ``--extra path[:trade_date]`` tables

Examples:
  python build_daily_context.py --from-drive --upload
  python build_daily_context.py --start 2024-06-01 --end 2026-12-02 --out daily_context.parquet \\
      --news-pit-parquet website_news_pit_2026.parquet
"""
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

import daily_context as C
from features_5m_v2 import shift_trade_date_to_valid_from

IST = ZoneInfo("Asia/Kolkata")
LIVE_NEWS_PIT_REMOTE = "processed/live_news/website_news_pit_2026.parquet"
NSE_NEWS_PIT_REMOTE = "processed/pit_replay/NEWS_ENRICHED_PIT_REPLAY_2026.parquet"
NSE_EVENTS_PIT_REMOTE = "processed/pit_replay/EVENTS_FUNDAMENTALS_PIT_REPLAY_2026.parquet"


def _active_symbols() -> list[str]:
    try:
        from prediction_universe import authoritative_roster

        roster = authoritative_roster()
        if roster:
            return sorted(set(str(s).strip().upper() for s in roster if s))
    except Exception:
        pass
    return []


def _download_drive_optional(store, remote: str, local: Path) -> Path | None:
    if local.is_file() and local.stat().st_size > 0:
        return local
    try:
        from market_news_pit_collector import _download_remote

        if _download_remote(store, remote, local) and local.is_file() and local.stat().st_size > 0:
            return local
    except Exception as exc:  # noqa: BLE001 - context sources are best-effort individually
        print(f"context source download skipped ({remote}): {type(exc).__name__}: {exc}", flush=True)
    return None


def _read_optional(path: Path | None) -> pd.DataFrame | None:
    if path is None or not path.is_file() or path.stat().st_size == 0:
        return None
    try:
        return pd.read_parquet(path)
    except Exception as exc:  # noqa: BLE001
        print(f"context source read skipped ({path}): {type(exc).__name__}: {exc}", flush=True)
        return None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", default="2024-06-01")
    ap.add_argument("--end", default="", help="End date YYYY-MM-DD (default: today IST)")
    ap.add_argument("--out", default="", help="Output parquet path (default: <drive-root>/production_data/nse_official/context/daily_context.parquet)")
    ap.add_argument("--drive-root", default="/tmp/Indian_Market_Research")
    ap.add_argument("--from-drive", action="store_true", help="Download missing live/NSE news PIT archives from Google Drive")
    ap.add_argument("--upload", action="store_true", help=f"Upload built table to Drive at {C.CONTEXT_REMOTE}")
    ap.add_argument("--news-pit-parquet", default="")
    ap.add_argument("--nse-news-parquet", default="")
    ap.add_argument("--nse-events-parquet", default="")
    ap.add_argument("--extra", action="append", default=[])
    ap.add_argument("--no-global", action="store_true")
    a = ap.parse_args(argv)

    now_ist = datetime.now(IST)
    end_str = a.end.strip() or now_ist.date().isoformat()
    root = Path(a.drive_root)
    out_path = Path(a.out) if a.out.strip() else (root / C.CONTEXT_REMOTE)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    store = None
    if a.from_drive or a.upload:
        from persistent_store import GoogleDriveStore

        store = GoogleDriveStore()

    news_pit_path = Path(a.news_pit_parquet) if a.news_pit_parquet.strip() else (root / LIVE_NEWS_PIT_REMOTE)
    nse_news_path = Path(a.nse_news_parquet) if a.nse_news_parquet.strip() else (root / NSE_NEWS_PIT_REMOTE)
    nse_events_path = Path(a.nse_events_parquet) if a.nse_events_parquet.strip() else (root / NSE_EVENTS_PIT_REMOTE)

    if a.from_drive and store is not None:
        if not a.news_pit_parquet.strip():
            _download_drive_optional(store, LIVE_NEWS_PIT_REMOTE, news_pit_path)
        if not a.nse_news_parquet.strip():
            _download_drive_optional(store, NSE_NEWS_PIT_REMOTE, nse_news_path)
        if not a.nse_events_parquet.strip():
            _download_drive_optional(store, NSE_EVENTS_PIT_REMOTE, nse_events_path)

    sessions = list(pd.bdate_range(a.start, end_str))
    frames: list[pd.DataFrame] = []
    if not a.no_global:
        try:
            from selfdriving.sd_global_cues import fetch_global_daily

            long = fetch_global_daily(a.start, end_str)
            failed = long.attrs.get("failed", {})
            if failed:
                print("global series that failed to download (left NaN):", failed, flush=True)
            if not long.empty:
                frames.append(C.global_context_from_long(long, sessions))
        except Exception as exc:  # noqa: BLE001 - never block news context if yfinance fails
            print(f"global cues skipped: {type(exc).__name__}: {exc}", flush=True)

    symbols = _active_symbols()
    news_pit_df = _read_optional(news_pit_path)
    if news_pit_df is not None and not news_pit_df.empty:
        nf = C.news_context_from_pit(news_pit_df, sessions, symbols, now_ist=now_ist)
        if not nf.empty:
            print(f"live news PIT rows={len(nf)} cols={nf.shape[1] - 2}", flush=True)
            frames.append(nf)

    nse_news_df = _read_optional(nse_news_path)
    nse_events_df = _read_optional(nse_events_path)
    if (nse_news_df is not None and not nse_news_df.empty) or (nse_events_df is not None and not nse_events_df.empty):
        ef = C.nse_announcements_context_from_pit(nse_news_df, nse_events_df, sessions, symbols, now_ist=now_ist)
        if not ef.empty:
            print(f"NSE announcements/events PIT rows={len(ef)} cols={ef.shape[1] - 2}", flush=True)
            frames.append(ef)

    for spec in a.extra:
        if spec.endswith(":trade_date"):
            path, mode = spec[: -len(":trade_date")], "trade_date"
        else:
            path, mode = spec, ""
        f = pd.read_parquet(path)
        frames.append(shift_trade_date_to_valid_from(f) if mode == "trade_date" else f)

    out = C.merge_context(*frames)
    out.to_parquet(out_path, index=False)
    print(f"wrote {out_path}: {len(out)} rows, {max(0, out.shape[1] - 2)} context columns", flush=True)

    if a.upload and store is not None:
        up = store.upload_or_update(out_path, C.CONTEXT_REMOTE, mime_type="application/octet-stream")
        print(f"uploaded {C.CONTEXT_REMOTE}: {up}", flush=True)
        if str(up.get("status") or "").upper() != "OK":
            raise RuntimeError(f"Drive upload failed for {C.CONTEXT_REMOTE}: {up}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
