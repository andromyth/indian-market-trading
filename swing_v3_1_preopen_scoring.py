#!/usr/bin/env python3
"""Daily pre-open v3.1 Swing Ensemble (5D & 10D XGBoost) scoring & Drive publisher.

Runs after the morning PIT snapshot refresh and before the 09:15 IST NSE open:
1. Loads the saved v3.1 5D & 10D dual-head XGBoost bundles from Google Drive.
2. Adjusts up to 60 sessions for NSE actions, then scores the latest 30 sessions.
3. Publishes LIVE_SWING_V3_1_UNIVERSE_LATEST.parquet, LIVE_TOP20_SWING_PICKS_LATEST.csv,
   dated LIVE_TOP20_SWING_PICKS_<session_date>.csv, and LIVE_SWING_V3_1_STATUS.json
   to Google Drive so Streamlit renders fresh pre-open picks instantaneously.
"""
from __future__ import annotations

import argparse
import json
from datetime import date, datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from all_nse_delivery_model import (
    SWING_V3_1_DRIVE_DIR,
    predict_swing_v3_universe,
)
from persistent_store import GoogleDriveStore

IST = ZoneInfo("Asia/Kolkata")

UNIVERSE_COLUMNS = [
    "rank",
    "eligible_rank",
    "ca_last_ex_date",
    "rank_pct",
    "symbol",
    "close",
    "v4_action",
    "swing_signal",
    "inv_vol_weight_pct",
    "blend_score",
    "prob_up_5d",
    "pred_ret_5d_pct",
    "score_5d",
    "prob_up_10d",
    "pred_ret_10d_pct",
    "score_10d",
    "sigma_daily_pct",
    "delivery_pct",
    "has_delivery_pct",
    "is_tradable_swing",
    "adv20_inr",
    "ca_review",
    "ca_split_bonus_factor",
    "fno_available",
]

TOP_CSV_COLUMNS = [
    "rank",
    "eligible_rank",
    "ca_last_ex_date",
    "symbol",
    "close",
    "v4_action",
    "swing_signal",
    "inv_vol_weight_pct",
    "blend_score",
    "prob_up_5d",
    "pred_ret_5d_pct",
    "prob_up_10d",
    "pred_ret_10d_pct",
    "sigma_daily_pct",
    "delivery_pct",
    "fno_available",
]


def run_preopen_scoring(
    *,
    as_of_date: date | None = None,
    top_n: int = 20,
    output_dir: Path = Path("/tmp/swing_v3_1_preopen"),
    upload: bool = True,
) -> dict:
    ref_date = as_of_date or datetime.now(IST).date()
    res = predict_swing_v3_universe(
        as_of_date=ref_date,
        top_n=top_n,
        require_delivery_pct=True,
        prefer_precomputed=False,
    )
    if res.get("status") != "READY":
        raise RuntimeError(f"v3.1 pre-open scoring failed: {res.get('reason', 'unknown')}")

    universe: pd.DataFrame = res["universe"]
    top_picks: pd.DataFrame = res["top_picks"]
    session_date = str(res["session_date"])

    output_dir.mkdir(parents=True, exist_ok=True)
    univ_cols = [c for c in UNIVERSE_COLUMNS if c in universe.columns]
    csv_cols = [c for c in TOP_CSV_COLUMNS if c in top_picks.columns]

    univ_path = output_dir / "LIVE_SWING_V3_1_UNIVERSE_LATEST.parquet"
    top_latest_path = output_dir / "LIVE_TOP20_SWING_PICKS_LATEST.csv"
    top_dated_path = output_dir / f"LIVE_TOP20_SWING_PICKS_{session_date}.csv"
    status_path = output_dir / "LIVE_SWING_V3_1_STATUS.json"

    universe[univ_cols].to_parquet(univ_path, index=False)
    top_picks[csv_cols].to_csv(top_latest_path, index=False)
    top_picks[csv_cols].to_csv(top_dated_path, index=False)

    status = {
        "status": "READY",
        "selection_version": res["selection_version"],
        "universe_count": len(universe),
        "eligible_count": res["eligible_count"],
        "version": res.get("version", "v3.1_xgb_gpu"),
        "commit": res.get("commit", "64a4efb"),
        "session_date": session_date,
        "tradable_count": int(res.get("tradable_count", len(universe))),
        "top_n": int(top_n),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "top_5_symbols": top_picks["symbol"].head(5).astype(str).tolist(),
    }
    status["exits"] = res.get("exits", [])
    status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")

    holdings_path = output_dir / "LIVE_SWING_V4_HOLDINGS.json"
    holdings_payload = {
        "session_date": session_date,
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "top_n": int(top_n),
        "prior_holdings": res["prior_holdings"],
        "holdings": res.get("next_holdings", top_picks["symbol"].astype(str).tolist()),
        "exits": res.get("exits", []),
    }
    holdings_path.write_text(json.dumps(holdings_payload, indent=2), encoding="utf-8")

    if upload:
        store = GoogleDriveStore()
        uploads = [
            (univ_path, f"{SWING_V3_1_DRIVE_DIR}/{univ_path.name}", "application/octet-stream"),
            (top_latest_path, f"{SWING_V3_1_DRIVE_DIR}/{top_latest_path.name}", "text/csv"),
            (top_dated_path, f"{SWING_V3_1_DRIVE_DIR}/{top_dated_path.name}", "text/csv"),
            (holdings_path, f"{SWING_V3_1_DRIVE_DIR}/{holdings_path.name}", "application/json"),
            (status_path, f"{SWING_V3_1_DRIVE_DIR}/{status_path.name}", "application/json"),
        ]
        for local_p, remote_p, mime in uploads:
            store.upload_or_update(local_p, remote_p, mime_type=mime)

    print(f"Swing session {session_date} ({res['eligible_count']:,} eligible of {len(universe):,} scored)")
    print(top_picks[csv_cols].to_string(index=False))
    return status


def main() -> int:
    parser = argparse.ArgumentParser(description="Daily pre-open v3.1 Swing Ensemble scoring & Drive upload")
    parser.add_argument("--as-of-date", default="", help="Optional YYYY-MM-DD override")
    parser.add_argument("--top-n", type=int, default=20, help="Number of Top-K inverse-vol picks")
    parser.add_argument("--no-upload", action="store_true", help="Skip Google Drive upload (dry run)")
    args = parser.parse_args()
    ref = date.fromisoformat(args.as_of_date.strip()) if args.as_of_date.strip() else None
    run_preopen_scoring(as_of_date=ref, top_n=args.top_n, upload=not args.no_upload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
