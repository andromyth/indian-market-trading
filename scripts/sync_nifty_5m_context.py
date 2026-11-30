#!/usr/bin/env python3
"""Sync NIFTY 50 five-minute market context to Google Drive from Yahoo Finance (^NSEI).

Maintains ``production_data/nse_official/intraday_seed/olo_5m_archive/symbols/symbol=__NIFTY50__/nifty50_5m_merged_close_only.parquet``
with bar-close naive IST timestamps (09:20..15:30), preserving all prior history
on overlap and extending through the latest completed NSE session.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

IST = ZoneInfo("Asia/Kolkata")
FOLDER_MIME = "application/vnd.google-apps.folder"
REMOTE_DIR = "production_data/nse_official/intraday_seed/olo_5m_archive/symbols/symbol=__NIFTY50__"
MERGED_NAME = "nifty50_5m_merged_close_only.parquet"
MANIFEST_NAME = "nifty50_5m_merged_close_only_yahoo_manifest.json"
COLS = ["Timestamp", "Open", "High", "Low", "Close", "Volume"]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _finalize_nsei_5m_bars(frame: pd.DataFrame, *, cutoff: pd.Timestamp | None = None) -> pd.DataFrame:
    """Validate regular NSE 5m bar-start candles and convert to close-stamped naive-IST OHLCV."""
    if frame is None or frame.empty:
        return pd.DataFrame(columns=COLS)
    work = frame.copy()
    idx = pd.DatetimeIndex(pd.to_datetime(work.index, errors="coerce"))
    work.index = idx.tz_localize(IST) if idx.tz is None else idx.tz_convert(IST)
    work = work.loc[~work.index.isna() & work["Close"].notna() & (work["Close"] > 0)].sort_index()
    work = work.loc[~work.index.duplicated(keep="last")]

    # Regular NSE 5m bar starts are 09:15..15:25 inclusive; bar-close stamp is start + 5 min.
    tod = work.index.hour * 60 + work.index.minute
    regular = (tod >= 9 * 60 + 15) & (tod <= 15 * 60 + 25) & (work.index.minute % 5 == 0)
    work = work.loc[regular].copy()
    work.index = work.index + pd.Timedelta(minutes=5)
    if cutoff is not None:
        bound = pd.Timestamp(cutoff)
        bound = bound.tz_localize(IST) if bound.tzinfo is None else bound.tz_convert(IST)
        work = work.loc[work.index <= bound]

    out = work.reset_index().rename(columns={work.index.name or "index": "Timestamp"})
    if "Timestamp" not in out.columns:
        out = out.rename(columns={out.columns[0]: "Timestamp"})
    out["Timestamp"] = pd.to_datetime(out["Timestamp"]).dt.tz_localize(None).astype("datetime64[us]")
    for col in ("Open", "High", "Low", "Close", "Volume"):
        out[col] = pd.to_numeric(out[col], errors="coerce").astype("float64")
    return out[COLS].dropna(subset=["Timestamp", "Close"]).sort_values("Timestamp").reset_index(drop=True)


def fetch_yfinance_nsei_5m(range_str: str = "60d") -> pd.DataFrame:
    """Fetch ^NSEI 5m OHLCV via yfinance (uses Yahoo cookie/crumb session)."""
    import yfinance as yf

    df = yf.Ticker("^NSEI").history(
        period=range_str,
        interval="5m",
        auto_adjust=False,
        actions=False,
        timeout=20,
    )
    if df is None or df.empty:
        return pd.DataFrame(columns=COLS[1:])
    rename = {c: str(c).strip().title() for c in df.columns}
    df = df.rename(columns=rename)
    for col in COLS[1:]:
        if col not in df.columns:
            df[col] = np.nan
    return df[COLS[1:]]


def fetch_yahoo_nsei_5m(range_str: str = "60d") -> dict[str, Any]:
    """Fetch raw Yahoo Finance v8 chart JSON for ^NSEI with query2/query1 fallback."""
    headers = {
        "User-Agent": "Mozilla/5.0",
        "Accept": "application/json,text/plain,*/*",
    }
    last_exc: Exception | None = None
    for host in ("query2.finance.yahoo.com", "query1.finance.yahoo.com"):
        url = f"https://{host}/v8/finance/chart/%5ENSEI?range={range_str}&interval=5m"
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            last_exc = exc
    raise RuntimeError(f"Failed fetching ^NSEI 5m from Yahoo Finance: {last_exc}")


def normalize_yahoo_nsei_5m(payload: dict[str, Any], *, cutoff: pd.Timestamp | None = None) -> pd.DataFrame:
    """Convert Yahoo Finance chart payload into close-stamped naive-IST 5-minute OHLCV."""
    result = ((payload.get("chart") or {}).get("result") or [None])[0]
    if not result:
        return pd.DataFrame(columns=COLS)
    ts = result.get("timestamp") or []
    quote = ((result.get("indicators") or {}).get("quote") or [None])[0] or {}
    if not ts or not quote:
        return pd.DataFrame(columns=COLS)

    idx = pd.to_datetime(ts, unit="s", utc=True).tz_convert(IST)
    frame = pd.DataFrame(
        {
            "Open": pd.to_numeric(quote.get("open"), errors="coerce"),
            "High": pd.to_numeric(quote.get("high"), errors="coerce"),
            "Low": pd.to_numeric(quote.get("low"), errors="coerce"),
            "Close": pd.to_numeric(quote.get("close"), errors="coerce"),
            "Volume": pd.to_numeric(quote.get("volume"), errors="coerce"),
        },
        index=idx,
    )
    return _finalize_nsei_5m_bars(frame, cutoff=cutoff)


def merge_nifty_context(existing: pd.DataFrame | None, fresh: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Merge fresh Yahoo 5m bars onto existing archive (existing wins on overlapping timestamps)."""
    if existing is not None and not existing.empty:
        base = existing.copy()
        base["Timestamp"] = pd.to_datetime(base["Timestamp"], errors="coerce")
        if getattr(base["Timestamp"].dt, "tz", None) is not None:
            base["Timestamp"] = base["Timestamp"].dt.tz_convert(IST).dt.tz_localize(None)
        base["Timestamp"] = base["Timestamp"].astype("datetime64[us]")
        for col in COLS[1:]:
            if col not in base.columns:
                base[col] = np.nan
            base[col] = pd.to_numeric(base[col], errors="coerce").astype("float64")
        base = base[COLS].dropna(subset=["Timestamp", "Close"])
        merged = pd.concat([base, fresh], ignore_index=True)
    else:
        base = pd.DataFrame(columns=COLS)
        merged = fresh.copy()

    merged = (
        merged.drop_duplicates("Timestamp", keep="first")
        .sort_values("Timestamp")
        .reset_index(drop=True)
    )
    sessions = merged["Timestamp"].dt.date.nunique() if not merged.empty else 0
    stats = {
        "existing_rows": int(len(base)),
        "fresh_rows": int(len(fresh)),
        "merged_rows": int(len(merged)),
        "added_rows": int(len(merged) - len(base.drop_duplicates("Timestamp"))),
        "merged_sessions": int(sessions),
        "first_timestamp_ist": str(merged["Timestamp"].min()) if not merged.empty else None,
        "last_timestamp_ist": str(merged["Timestamp"].max()) if not merged.empty else None,
    }
    return merged, stats


def _download_existing_parquet(store: Any, remote_path: str, local_path: Path) -> pd.DataFrame | None:
    """Download an existing Drive parquet if present via folder walk."""
    from persistent_store import download_drive_file_with_retry

    parts = [p for p in remote_path.split("/") if p]
    parent = store.root_id
    for part in parts[:-1]:
        hit = store._find_child(parent, part, FOLDER_MIME)
        if not hit:
            return None
        parent = hit["id"]
    target = store._find_child(parent, parts[-1])
    if not target:
        return None
    download_drive_file_with_retry(
        store.service,
        target["id"],
        local_path,
        "download_nifty_5m_merged",
    )
    return pd.read_parquet(local_path) if local_path.exists() and local_path.stat().st_size > 0 else None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--range", default="60d", help="Yahoo Finance chart range (default: 60d)")
    ap.add_argument("--end", default="", help="Optional inclusive IST end date YYYY-MM-DD")
    ap.add_argument("--local-dir", type=Path, default=Path("/tmp/nifty_5m_sync"))
    ap.add_argument("--no-upload", action="store_true")
    args = ap.parse_args(argv)

    args.local_dir.mkdir(parents=True, exist_ok=True)
    local_parquet = args.local_dir / MERGED_NAME
    manifest_path = args.local_dir / MANIFEST_NAME

    existing_df: pd.DataFrame | None = None
    store = None
    if not args.no_upload:
        from persistent_store import GoogleDriveStore

        store = GoogleDriveStore()
        existing_df = _download_existing_parquet(store, f"{REMOTE_DIR}/{MERGED_NAME}", local_parquet)
    elif local_parquet.exists():
        existing_df = pd.read_parquet(local_parquet)

    now_ist = pd.Timestamp.now(tz=IST).floor("5min")
    if args.end.strip():
        end_bound = pd.Timestamp(f"{args.end.strip()} 15:30:00", tz=IST)
        cutoff = min(now_ist, end_bound)
    else:
        cutoff = now_ist

    fresh_df = pd.DataFrame(columns=COLS)
    try:
        yf_raw = fetch_yfinance_nsei_5m(args.range)
        fresh_df = _finalize_nsei_5m_bars(yf_raw, cutoff=cutoff)
    except Exception as exc:
        print(f"YFINANCE_WARN: {type(exc).__name__}: {exc}", flush=True)
    if fresh_df.empty:
        payload = fetch_yahoo_nsei_5m(args.range)
        fresh_df = normalize_yahoo_nsei_5m(payload, cutoff=cutoff)
    if fresh_df.empty:
        raise RuntimeError("Yahoo Finance returned no usable ^NSEI 5m candles")

    merged_df, stats = merge_nifty_context(existing_df, fresh_df)
    merged_df.to_parquet(local_parquet, index=False, compression="zstd")

    manifest = {
        "source": "YAHOO_FINANCE_NSEI_5M_SYNC",
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "cutoff_ist": cutoff.isoformat(),
        "output_sha256": _sha256(local_parquet),
        **stats,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))

    if not args.no_upload and store is not None:
        res_pq = store.upload_or_update(
            local_parquet,
            f"{REMOTE_DIR}/{MERGED_NAME}",
            mime_type="application/vnd.apache.parquet",
        )
        res_mf = store.upload_or_update(
            manifest_path,
            f"{REMOTE_DIR}/{MANIFEST_NAME}",
            mime_type="application/json",
        )
        print("UPLOAD_PARQUET:", res_pq)
        print("UPLOAD_MANIFEST:", res_mf)
        if str((res_pq or {}).get("status") or "").upper() != "OK":
            raise RuntimeError(f"Drive parquet upload not confirmed: {res_pq}")
        if str((res_mf or {}).get("status") or "").upper() != "OK":
            raise RuntimeError(f"Drive manifest upload not confirmed: {res_mf}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
