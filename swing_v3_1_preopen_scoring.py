#!/usr/bin/env python3
"""Daily pre-open v3.1 Swing Ensemble (5D & 10D XGBoost) scoring & Drive publisher.

Runs before the NSE open for a preliminary list, then after the open for verification:
1. Loads the saved v3.1 5D & 10D dual-head XGBoost bundles from Google Drive.
2. Adjusts up to 60 sessions for NSE actions, then scores the latest 30 sessions.
3. V3.1-I selects a sector-capped basket from the news- and phase-cleared universe.
4. Estimates absolute 5D, 7D and 10D outcomes independently from the cash and corporate action archives.
5. Publishes LIVE_SWING_V3_1_UNIVERSE_LATEST.parquet, LIVE_TOP20_SWING_PICKS_LATEST.csv,
   dated LIVE_TOP20_SWING_PICKS_<session_date>.csv, and LIVE_SWING_V3_1_STATUS.json
   to Google Drive so Streamlit renders the pre-open rankings.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from datetime import date, datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from all_nse_delivery_model import (
    SWING_V3_1_DRIVE_DIR,
    SWING_DEFAULT_MODEL_VERSION,
    predict_swing_v3_universe,
    score_swing_v3_snapshot,
)
from persistent_store import GoogleDriveStore
import swing_v3_1_i as adaptive
from swing_absolute_forecast import (
    DEFAULT_TRADE_INR, HORIZONS, MODEL_VERSION, attach_outlooks, forecast_columns, load_outlook_history,
)

IST = ZoneInfo("Asia/Kolkata")

GUARD_COLUMNS = [
    "is_lower_circuit", "is_upper_circuit", "is_circuit_locked", "ret_1d_pct", "swing_filter_reason",
    "live_open_price", "live_price_source", "live_open_provider", "live_gap_pct", "gap_guard_status", "price_band_status",
    "news_guard_status", "brokerage_house", "brokerage_tier", "brokerage_action", "brokerage_target_price",
    "brokerage_implied_upside_pct", "giant_house_signal", "brokerage_headline", "brokerage_available_at_utc",
]

UNIVERSE_COLUMNS = [
    *GUARD_COLUMNS, *adaptive.COLUMNS,
    "rank",
    "eligible_rank",
    "ca_last_ex_date",
    "rank_pct",
    "symbol",
    "open",
    "low",
    "close",
    "volume",
    "support_price_20d",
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
    "outlook_date",
    *[f"{col}_{h}d" for h in HORIZONS for col in ("dates", "price_p10", "price_p50", "price_p90", "returns")],
]


def swing_prediction_table(top_picks: pd.DataFrame, session_date: str,
                           trade_inr: float = DEFAULT_TRADE_INR) -> pd.DataFrame:
    """Use the same rank and units in Streamlit and the published CSV."""
    table = top_picks.reindex(columns=[
        "eligible_rank", "symbol", "blend_score", "open", "low", "close", "volume", "support_price_20d", *GUARD_COLUMNS, *adaptive.COLUMNS,
        "prob_up_5d", "pred_ret_5d_pct", "prob_up_10d", "pred_ret_10d_pct",
        "sigma_daily_pct", "delivery_pct", "ca_last_ex_date", "fno_available",
    ]).copy()
    for col in ("prob_up_5d", "prob_up_10d"):
        table[col] = (table[col] * 100).round(2)
    table["session_date"] = session_date
    table = pd.concat([table, forecast_columns(top_picks, session_date, trade_inr)], axis=1)
    return table.rename(columns={
        "prob_up_5d": "prob_beat_median_5d_pct", "pred_ret_5d_pct": "pred_excess_5d_pp",
        "prob_up_10d": "prob_beat_median_10d_pct", "pred_ret_10d_pct": "pred_excess_10d_pp",
    })



def load_verified_news(news_dir: Path, ref_date: date, now: pd.Timestamp, *, preliminary: bool = False) -> tuple[pd.DataFrame, str]:
    """Require the fresh successful local collector output, not a stale Drive copy."""
    from nse_trading_calendar import is_nse_trading_day

    minutes = now.hour * 60 + now.minute
    valid_time = 510 <= minutes < 555 if preliminary else minutes >= 555
    if ref_date != now.date() or not is_nse_trading_day(ref_date) or not valid_time:
        raise RuntimeError("Official swing publication requires today's NSE opening session or preliminary window")
    meta = json.loads((news_dir / "website_news_manifest_2026.json").read_text())
    checked = pd.to_datetime(meta.get("checked_at_utc"), utc=True, errors="coerce")
    if (meta.get("collection_status") != "PASS" or meta.get("coverage_complete") is not True
            or pd.isna(checked) or checked.tz_convert("Asia/Kolkata").date() != ref_date
            or not pd.Timedelta(0) <= now - checked <= pd.Timedelta(minutes=60)):
        raise RuntimeError("Missing fresh successful PIT news collection; Top 20 not published")
    pit = pd.read_parquet(news_dir / "website_news_pit_2026.parquet")
    if pit.empty or not {"symbol", "available_at_utc"}.issubset(pit):
        raise RuntimeError("Missing PIT news rows or availability timestamps")
    return pit, checked.isoformat()


def run_preopen_scoring(
    *,
    as_of_date: date | None = None,
    top_n: int = 20,
    output_dir: Path = Path("/tmp/swing_v3_1_preopen"),
    upload: bool = True,
    max_gap_down_pct: float = -4.,
    max_gap_up_pct: float = 6.,
    trade_inr: float = DEFAULT_TRADE_INR,
    news_dir: Path | None = None,
    preliminary: bool = False,
    open_wait_seconds: int = 0,
) -> dict:
    if not math.isfinite(trade_inr) or trade_inr < 1:
        raise ValueError("Trade value must be at least one rupee")
    ref_date = as_of_date or datetime.now(IST).date()
    if upload and news_dir is None:
        raise RuntimeError("Official publication requires verified local PIT news")
    pit_news, news_checked = (load_verified_news(news_dir, ref_date, pd.Timestamp.now(tz="Asia/Kolkata"), preliminary=preliminary)
                              if news_dir is not None else (None, None))
    if not 1 <= top_n <= 20:
        raise ValueError("V3.1-I supports 1 to 20 published names")
    res = predict_swing_v3_universe(
        as_of_date=ref_date,
        top_n=top_n,
        require_delivery_pct=True,
        prefer_precomputed=False,
        max_gap_down_pct=max_gap_down_pct, max_gap_up_pct=max_gap_up_pct,
        require_actual_open=news_dir is not None and not preliminary, pit_news=pit_news,
        live_quotes={} if preliminary else None,
        open_wait_seconds=open_wait_seconds if not preliminary else 0,
    )
    if res.get("status") != "READY":
        raise RuntimeError(f"v3.1 pre-open scoring failed: {res.get('reason', 'unknown')}")

    universe: pd.DataFrame = res["universe"]
    top_picks: pd.DataFrame = res["top_picks"]
    session_date = str(res["session_date"])
    if news_dir is not None and (len(top_picks) < top_n
            or not top_picks.news_guard_status.eq("PASS").all()
            or (not preliminary and (not top_picks.gap_guard_status.eq("PASS").all()
                                     or not top_picks.live_price_source.eq("OPEN").all()))):
        raise RuntimeError("Insufficient news-cleared picks for publication phase; Top 20 not published")
    publication_status = ("PRELIMINARY" if preliminary else "OPEN_VERIFIED") if news_dir is not None else "DRY_RUN"

    outlook_status = "UNAVAILABLE"
    if not universe.empty:
        # Absolute price estimates are independent of selection.
        try:
            session = date.fromisoformat(session_date)
            history = load_outlook_history(GoogleDriveStore(), session)
            # Keep a reserve of analog estimates for live replacements after the pre-open run.
            reserve = universe.loc[universe.eligible_rank.le(top_n + 10)]
            universe = attach_outlooks(universe, reserve, history, session, top_n + 10)
            top_picks = universe.loc[universe.eligible_rank.le(top_n)].copy()
        except Exception as exc:
            print(f"::warning::Absolute swing estimates unavailable ({type(exc).__name__})")

    output_dir.mkdir(parents=True, exist_ok=True)
    univ_cols = [c for c in UNIVERSE_COLUMNS if c in universe.columns]
    predictions = swing_prediction_table(top_picks, session_date, trade_inr)
    predictions["entry_session_date"] = ref_date.isoformat()
    predictions["publication_status"] = publication_status
    available = predictions[[f"prob_net_profit_{h}d_pct" for h in HORIZONS]].notna()
    if available.any().any():
        outlook_status = "READY" if available.all().all() else "PARTIAL"
    if outlook_status != "READY":
        print(f"::warning::Absolute swing coverage {outlook_status} for {session_date}")

    univ_path = output_dir / "LIVE_SWING_V3_1_UNIVERSE_LATEST.parquet"
    top_latest_path = output_dir / "LIVE_TOP20_SWING_PICKS_LATEST.csv"
    top_dated_path = output_dir / f"LIVE_TOP20_SWING_PICKS_{session_date}.csv"
    status_path = output_dir / "LIVE_SWING_V3_1_STATUS.json"

    universe[univ_cols].to_parquet(univ_path, index=False)
    predictions.to_csv(top_latest_path, index=False)
    predictions.to_csv(top_dated_path, index=False)

    status = {
        "status": "READY",
        "publication_status": publication_status,
        "entry_session_date": ref_date.isoformat(),
        "news_checked_at_utc": news_checked,
        "universe_sha256": hashlib.sha256(univ_path.read_bytes()).hexdigest(),
        "decision_timestamp": res.get("decision_timestamp"),
        "gap_down_pct": max_gap_down_pct, "gap_up_pct": max_gap_up_pct,
        "selection_version": res["selection_version"],
        "adaptive_decision": res.get("adaptive_decision"),
        "universe_count": len(universe),
        "eligible_count": res["eligible_count"],
        "version": res.get("version", "v3.1_xgb_gpu"),
        "commit": res.get("commit", "64a4efb"),
        "session_date": session_date,
        "tradable_count": int(res.get("tradable_count", len(universe))),
        "top_n": int(top_n),
        "outlook_version": MODEL_VERSION,
        "outlook_status": outlook_status,
        "outlook_horizons": list(HORIZONS),
        "outlook_7d_universe_count": int(universe["price_p50_7d"].notna().sum()) if "price_p50_7d" in universe else 0,
        "dhan_entry_inr": trade_inr,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "top_5_symbols": top_picks["symbol"].head(5).astype(str).tolist(),
    }
    status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")

    if upload:
        # Never overwrite an open-verified batch with a delayed preliminary run.
        if preliminary and datetime.now(IST).strftime("%H:%M") >= "09:15":
            raise RuntimeError("Preliminary publication missed the opening deadline; awaiting verified run")
        store = GoogleDriveStore()
        uploads = [
            (univ_path, f"{SWING_V3_1_DRIVE_DIR}/{univ_path.name}", "application/octet-stream"),
            (top_latest_path, f"{SWING_V3_1_DRIVE_DIR}/{top_latest_path.name}", "text/csv"),
            (top_dated_path, f"{SWING_V3_1_DRIVE_DIR}/{top_dated_path.name}", "text/csv"),
            (status_path, f"{SWING_V3_1_DRIVE_DIR}/{status_path.name}", "application/json"),
        ]
        if publication_status == "OPEN_VERIFIED" and res.get("adaptive_state") is not None:
            state_path = output_dir / adaptive.STATE
            state_path.write_text(json.dumps(res["adaptive_state"], allow_nan=False))
            uploads.insert(-1, (state_path, f"{SWING_V3_1_DRIVE_DIR}/{adaptive.STATE}", "application/json"))
        for local_p, remote_p, mime in uploads:
            result = store.upload_or_update(local_p, remote_p, mime_type=mime)
            if str(result.get("status", "")).upper() != "OK":
                raise RuntimeError(f"Swing artifact upload not confirmed: {remote_p}")

    print(f"Swing session {session_date} ({res['eligible_count']:,} eligible of {len(universe):,} scored)")
    print(predictions.to_string(index=False))
    return status


def run_rebuild_scoring(
    snapshot_date: date,
    *,
    output_dir: Path = Path("/tmp/swing_v3_1_rebuild"),
    upload: bool = True,
) -> dict:
    """Persist dated V3.1 model inputs and scores, not an official Top 20.

    Rebuilds use the completed NSE session. Only the morning workflow can
    publish the live universe/Top 20 after fresh news and then actual opens.
    """
    from nse_trading_calendar import is_nse_trading_day, next_trading_day

    if not is_nse_trading_day(snapshot_date):
        raise ValueError(f"Invalid NSE rebuild session: {snapshot_date}")
    scored, session_date, manifest, features = score_swing_v3_snapshot(snapshot_date)
    if (session_date != snapshot_date.isoformat() or scored.empty
            or manifest.get("version") != SWING_DEFAULT_MODEL_VERSION
            or set(features) != {5, 10}
            or any(len(cols) != 64 or len(set(cols)) != 64 for cols in features.values())):
        raise RuntimeError("Invalid V3.1 rebuild: wrong date, model or 64-feature contract")

    score_cols = ["prob_up_5d", "pred_ret_5d_pct", "score_5d",
                  "prob_up_10d", "pred_ret_10d_pct", "score_10d", "blend_score"]
    input_cols = list(dict.fromkeys(features[5] + features[10]))
    cols = list(dict.fromkeys(["symbol", "close", *input_cols, *score_cols]))
    missing = set(cols) - set(scored)
    if missing:
        raise RuntimeError(f"V3.1 rebuild missing input/score columns: {sorted(missing)}")
    symbols = scored["symbol"].fillna("").astype(str).str.strip().str.upper()
    if symbols.eq("").any() or symbols.duplicated().any():
        raise RuntimeError("V3.1 rebuild contains empty or duplicate symbols")
    scores = scored[score_cols].apply(pd.to_numeric, errors="coerce").replace(
        [float("inf"), -float("inf")], float("nan"))
    if scores.isna().any().any():
        raise RuntimeError("V3.1 rebuild contains missing or non-finite scores")

    entry = next_trading_day(snapshot_date).isoformat()
    frame = scored[cols].copy()
    frame["symbol"] = symbols
    frame["session_date"] = session_date
    frame["entry_session_date"] = entry
    frame["model_version"] = SWING_DEFAULT_MODEL_VERSION
    frame["feature_count"] = 64
    frame["publication_status"] = "NOT_PUBLISHED"
    output_dir.mkdir(parents=True, exist_ok=True)
    data_path = output_dir / f"SWING_V3_1_REBUILD_{session_date}.parquet"
    status_path = output_dir / f"SWING_V3_1_REBUILD_{session_date}.json"
    frame.to_parquet(data_path, index=False)
    status = {
        "status": "REBUILT",
        "publication_status": "NOT_PUBLISHED",
        "session_date": session_date,
        "entry_session_date": entry,
        "version": SWING_DEFAULT_MODEL_VERSION,
        "commit": manifest.get("commit", "64a4efb"),
        "feature_count": 64,
        "features_5d": features[5],
        "features_10d": features[10],
        "universe_count": len(frame),
        "universe_sha256": hashlib.sha256(data_path.read_bytes()).hexdigest(),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")
    if upload:
        store = GoogleDriveStore()
        for path, mime in ((data_path, "application/octet-stream"), (status_path, "application/json")):
            remote = f"{SWING_V3_1_DRIVE_DIR}/rebuilds/{path.name}"
            result = store.upload_or_update(path, remote, mime_type=mime)
            if str(result.get("status", "")).upper() != "OK":
                raise RuntimeError(f"V3.1 rebuild upload not confirmed: {remote}")
            if result.get("size") is not None and int(result["size"]) != path.stat().st_size:
                raise RuntimeError(f"V3.1 rebuild upload size mismatch: {remote}")
    print(f"V3.1 rebuild {session_date}: {len(frame):,} symbols, 64 features per horizon (5D/10D). "
          f"Next session {entry}; awaiting morning news and open verification.", flush=True)
    return status


def main() -> int:
    parser = argparse.ArgumentParser(description="Daily pre-open v3.1 Swing Ensemble scoring & Drive upload")
    dates = parser.add_mutually_exclusive_group()
    dates.add_argument("--as-of-date", default="", help="Optional YYYY-MM-DD override")
    dates.add_argument("--rebuild-snapshot-date", default="", help="Score a completed PIT session without live publication")
    parser.add_argument("--top-n", type=int, default=20, help="Maximum number of eligible swing predictions")
    parser.add_argument("--trade-inr", type=float, default=DEFAULT_TRADE_INR, help="Illustrative Dhan entry turnover per stock in INR")
    parser.add_argument("--max-gap-down-pct", type=float, default=-4.)
    parser.add_argument("--max-gap-up-pct", type=float, default=6.)
    parser.add_argument("--news-dir", type=Path, help="Fresh local PIT collector artifact directory (required for upload)")
    parser.add_argument("--phase", choices=("preliminary", "open-verified"), default="open-verified")
    parser.add_argument("--open-wait-seconds", type=int, default=0,
                        help="Maximum same-run retry wait for actual opening prices")
    parser.add_argument("--no-upload", action="store_true", help="Skip Google Drive upload (dry run)")
    args = parser.parse_args()
    if args.rebuild_snapshot_date:
        run_rebuild_scoring(date.fromisoformat(args.rebuild_snapshot_date), upload=not args.no_upload)
        return 0
    ref = date.fromisoformat(args.as_of_date.strip()) if args.as_of_date.strip() else None
    run_preopen_scoring(as_of_date=ref, top_n=args.top_n, upload=not args.no_upload, trade_inr=args.trade_inr,
                        max_gap_down_pct=args.max_gap_down_pct, max_gap_up_pct=args.max_gap_up_pct, news_dir=args.news_dir,
                        preliminary=args.phase == "preliminary", open_wait_seconds=args.open_wait_seconds)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
