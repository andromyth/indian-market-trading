"""Dated, precomputed daily OHLC forecasts for the EOD-eligible NSE universe.

The independent daily OHLC model is unchanged. Only GitHub runners fit it.
One row per eligible symbol, including explicit unavailable results.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import date, datetime, timedelta
import json
import os
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from daily_ohlc_forecast import forecast_next_sessions

DRIVE_FOLDER = "predictions/daily_ohlc"
HORIZONS = 11
SCHEMA_VERSION = 1
SHARDS = 8
FIELDS = ["symbol", "date", "open", "high", "low", "close", "volume"]


def filename(session: str) -> str:
    return f"DAILY_OHLC_{date.fromisoformat(str(session)).isoformat()}_v{SCHEMA_VERSION}.parquet"


def unavailable(reason: str, status: str = "UNAVAILABLE") -> dict:
    return {"status": status, "reason": reason, "forecasts": []}


def read_symbol(frame: pd.DataFrame, symbol: str, session: str) -> dict:
    """Read the single frozen result; never fit or fall back to stale dates."""
    if frame.empty:
        return unavailable("Awaiting the GitHub daily OHLC batch.")
    if not {"symbol", "session_date", "schema_version", "result_json"}.issubset(frame):
        return unavailable("Invalid forecast batch schema.")
    rows = frame.loc[frame.symbol.eq(symbol) & frame.session_date.eq(str(session))
                     & frame.schema_version.eq(SCHEMA_VERSION)]
    if len(rows) != 1:
        return unavailable("No current daily OHLC result for this eligible stock.")
    try:
        result = json.loads(rows.iloc[0].result_json)
        if not isinstance(result, dict):
            raise ValueError("invalid result")
        if result.get("status") == "CALCULATED":
            horizons = [row["horizon"] for row in result["forecasts"]]
            if result.get("as_of_date") != str(session) or horizons != list(range(1, HORIZONS + 1)):
                raise ValueError("incorrect reference or horizons")
        return result
    except (ValueError, KeyError, TypeError):
        return unavailable("Invalid or incomplete forecast result.")


def _one(task: tuple) -> dict:
    symbol, session, history, blocked = task
    if blocked:
        result = unavailable(blocked, "CORPORATE_ACTION_REVIEW")
    elif history.empty or pd.Timestamp(history.date.max()).date().isoformat() != session:
        result = unavailable("Official OHLC history lacks the exact completed session.", "STALE_HISTORY")
    else:
        result = forecast_next_sessions(history, n_sessions=HORIZONS, through_session=session)
        if result.get("status") == "CALCULATED" and result.get("as_of_date") != session:
            result = unavailable("Model reference date does not match the batch.", "STALE_HISTORY")
    return {"symbol": symbol, "session_date": session, "schema_version": SCHEMA_VERSION,
            "result_json": json.dumps(result, allow_nan=False)}


def shard_symbols(symbols: list[str], shard: int) -> list[str]:
    if not 0 <= shard < SHARDS:
        raise ValueError("Invalid shard")
    return sorted(symbols)[shard::SHARDS]


def validate_batch(frame: pd.DataFrame, symbols: list[str], session: str) -> None:
    if not symbols or len(set(symbols)) != len(symbols):
        raise ValueError("Empty or duplicate eligibility universe")
    if len(frame) != len(symbols) or set(frame.symbol) != set(symbols) or frame.symbol.duplicated().any():
        raise ValueError("Missing, duplicated or extra symbols in batch")
    if not frame.session_date.eq(session).all() or not frame.schema_version.eq(SCHEMA_VERSION).all():
        raise ValueError("Batch date or schema mismatch")
    for row in frame.itertuples(index=False):
        result = json.loads(row.result_json)
        if not isinstance(result, dict) or not result.get("status"):
            raise ValueError(f"Malformed result: {row.symbol}")
        if result["status"] == "CALCULATED":
            if result.get("as_of_date") != session or [r["horizon"] for r in result["forecasts"]] != list(range(1, HORIZONS+1)):
                raise ValueError(f"Invalid horizon/date: {row.symbol}")
            for r in result["forecasts"]:
                o,h,l,c = (r[k] for k in ("open","high","low","close"))
                if not all(np.isfinite([o,h,l,c])) or not (0 < l <= min(o,c) <= max(o,c) <= h):
                    raise ValueError(f"Invalid OHLC: {row.symbol}")


def _drive_hit(store, session: str):
    parent = store.root_id
    for part in DRIVE_FOLDER.split("/"):
        hit = store._find_child(parent, part)
        if not hit:
            return None
        parent = hit["id"]
    return store._find_child(parent, filename(session))


def _load_history(symbols: set[str], target: date) -> pd.DataFrame:
    """Read each persisted official bulk day once, rather than per stock."""
    from nse_data_layer import BULK_EOD_ROOT, _drive_bulk_file_index, _drive_download_bulk_day
    from nse_data_layer import load_canonical_cash_research_history, CANONICAL_CASH_MASTER
    from nse_trading_calendar import is_nse_trading_day

    start = target - timedelta(days=450)
    index = _drive_bulk_file_index()
    pieces, missing = [], []
    for d in pd.date_range(start, target, freq="B"):
        day = d.date()
        if not is_nse_trading_day(day):
            continue
        name = f"BhavCopy_NSE_CM_0_0_0_{day:%Y%m%d}_F_0000.parquet"
        path = BULK_EOD_ROOT / f"{day:%Y}" / f"{day:%m}" / f"{day:%d}" / name
        if not path.exists() and (name not in index or not _drive_download_bulk_day(name, path)):
            missing.append(day)
            continue
        frame = pd.read_parquet(path, columns=FIELDS)
        frame["symbol"] = frame.symbol.astype(str).str.strip().str.upper()
        pieces.append(frame.loc[frame.symbol.isin(symbols)])

    # Use the existing canonical official cash master for older archive gaps,
    # if present; daily persisted files win on overlap.
    if missing:
        from all_nse_delivery_model import _drive_download
        master_path = Path("/tmp/daily_ohlc") / CANONICAL_CASH_MASTER.name
        master_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            _drive_download(f"production_data/nse_official/{CANONICAL_CASH_MASTER.name}", master_path)
        except FileNotFoundError:
            print("Canonical cash master unavailable; using official daily archive only.", flush=True)
        else:
            master = load_canonical_cash_research_history(master_path, symbols=symbols, start=start, end=target)
            if not master.empty:
                # Use only missing days, not alternate rows on persisted days.
                pieces.insert(0, master.loc[pd.to_datetime(master.date).dt.date.isin(missing), FIELDS])
    if not pieces:
        raise RuntimeError("No official daily OHLC history available")
    history = pd.concat(pieces, ignore_index=True)
    history["date"] = pd.to_datetime(history.date).dt.normalize()
    history = history.loc[history.date.between(pd.Timestamp(start), pd.Timestamp(target))]
    history = history.sort_values(["symbol","date"]).drop_duplicates(["symbol","date"], keep="last")
    if history.date.nunique() < 160 or history.date.max().date() != target:
        raise RuntimeError("Official OHLC history is incomplete or stale for the batch")
    return history


def _adjust_history(history: pd.DataFrame, target: date) -> tuple[pd.DataFrame, dict]:
    """Reuse the repository event parser; adjust confirmed split/bonus legs only."""
    from nse_corporate_actions_layer import (
        fetch_all_nse_corporate_actions, parse_corporate_action_subject, MANUAL_CA_OVERRIDES,
    )
    actions = fetch_all_nse_corporate_actions(start=history.date.min().date(), end=target)
    if actions.empty:
        raise RuntimeError("Corporate-action feed unavailable")
    actions = pd.concat([actions, pd.DataFrame(MANUAL_CA_OVERRIDES)], ignore_index=True)
    actions["ex_date"] = pd.to_datetime(actions.ex_date, format="mixed", errors="coerce").dt.normalize()
    actions["symbol"] = actions.symbol.astype(str).str.strip().str.upper()
    actions = actions.loc[actions.symbol.isin(history.symbol.unique()) &
                          actions.ex_date.between(history.date.min(), pd.Timestamp(target))].copy()
    blocked = {}
    for (symbol, ex_date), rows in actions.groupby(["symbol", "ex_date"]):
        parsed = [parse_corporate_action_subject(str(s)) for s in rows.subject]
        splits = {float(p["split_factor"]) for p in parsed if p["split_factor"] != 1}
        bonuses = {float(p["bonus_factor"]) for p in parsed if p["bonus_factor"] != 1}
        import re
        unknown = any(p["is_rights"] or p["is_demerger"] or
                      (re.search(r"\b(?:bonus|split|splt|sub[- ]?division|consolidation)\b", str(s), re.I)
                       and p["split_factor"] == p["bonus_factor"] == 1)
                      for s,p in zip(rows.subject, parsed))
        if unknown or len(splits) > 1 or len(bonuses) > 1:
            blocked[symbol] = "History contains an unresolved corporate action."
            continue
        factor = next(iter(splits), 1.0) * next(iter(bonuses), 1.0)
        if not np.isfinite(factor) or factor <= 0:
            blocked[symbol] = "Invalid corporate action factor."
        elif factor != 1:
            mask = history.symbol.eq(symbol) & history.date.lt(ex_date)
            history.loc[mask, ["open","high","low","close"]] = history.loc[mask, ["open","high","low","close"]] / factor
            history.loc[mask, "volume"] = history.loc[mask, "volume"] * factor
    return history, blocked


def prepare(directory: Path, requested: str) -> None:
    from market_session_guard import latest_completed_nse_session
    from nse_trading_calendar import is_nse_trading_day
    from persistent_store import GoogleDriveStore
    from all_nse_delivery_model import score_swing_v3_snapshot, _rank_swing_predictions

    latest = latest_completed_nse_session(datetime.now(ZoneInfo("Asia/Kolkata")))
    target = date.fromisoformat(requested) if requested else latest
    if target > latest or not is_nse_trading_day(target):
        raise ValueError("Target must be a completed NSE session")
    directory.mkdir(parents=True, exist_ok=True)
    session = target.isoformat()
    store = GoogleDriveStore()
    if _drive_hit(store, session):
        print(f"Daily OHLC {session} already published; skipping", flush=True)
        return
    scored, observed, _, _ = score_swing_v3_snapshot(target)
    if observed != session:
        raise RuntimeError("Incorrect EOD scoring date")
    ranked = _rank_swing_predictions(scored, require_delivery_pct=True, require_actual_open=False)
    symbols = sorted(ranked.loc[ranked.eligible_rank.notna(), "symbol"].unique().tolist())
    if not symbols:
        raise RuntimeError("No EOD-eligible symbols")
    print(f"Daily OHLC: {len(symbols)} eligible of {len(ranked)} scored; no stock limit", flush=True)
    history = _load_history(set(symbols), target)
    for col in ("open","high","low","close","volume"):
        history[col] = pd.to_numeric(history[col], errors="coerce").astype(float)
    history, blocked = _adjust_history(history, target)
    history.to_parquet(directory / "history.parquet", index=False)
    (directory / "universe.json").write_text(json.dumps({"session":session,"symbols":symbols,"blocked":blocked}))


def run_shard(directory: Path, shard: int, workers: int) -> None:
    meta = json.loads((directory / "universe.json").read_text())
    symbols = shard_symbols(meta["symbols"], shard)
    history = pd.read_parquet(directory / "history.parquet")
    groups = {s:g for s,g in history.loc[history.symbol.isin(symbols)].groupby("symbol")}
    tasks = [(s,meta["session"],groups.get(s,pd.DataFrame(columns=FIELDS)),meta["blocked"].get(s)) for s in symbols]
    with ProcessPoolExecutor(max_workers=workers) as executor:
        results = list(executor.map(_one, tasks, chunksize=1))
    frame = pd.DataFrame(results, columns=["symbol","session_date","schema_version","result_json"])
    frame.to_parquet(directory / f"shard-{shard}.parquet", index=False)
    print(f"Shard {shard}: {len(results)} attempted", flush=True)


def publish(directory: Path) -> None:
    from persistent_store import GoogleDriveStore
    meta = json.loads((directory / "universe.json").read_text())
    session, symbols = meta["session"], meta["symbols"]
    frame = pd.concat([pd.read_parquet(directory / f"shard-{i}.parquet") for i in range(SHARDS)], ignore_index=True)
    validate_batch(frame, symbols, session)
    counts = frame.result_json.map(lambda value: json.loads(value)["status"]).value_counts().to_dict()
    if not counts.get("CALCULATED"):
        raise RuntimeError("No usable OHLC results; not publishing")
    path = directory / filename(session)
    frame.to_parquet(path, index=False, compression="zstd")
    store = GoogleDriveStore()
    if not _drive_hit(store, session):
        result = store.upload_or_update(path, f"{DRIVE_FOLDER}/{path.name}", mime_type="application/octet-stream")
        if result.get("status") != "OK":
            raise RuntimeError(f"Forecast publication not confirmed: {result.get('status')}")
    print(f"Published daily OHLC {session}: {len(symbols)} eligible, statuses {counts}", flush=True)
    # Retain failed staging for a retry; successful batches no longer need it.
    run_id = os.environ.get("GITHUB_RUN_ID", "")
    if run_id.isdigit():
        try:
            parent = store.root_id
            for part in (DRIVE_FOLDER + "/_staging/" + run_id).split("/"):
                hit = store._find_child(parent, part, "application/vnd.google-apps.folder")
                if not hit:
                    break
                parent = hit["id"]
            else:
                store._get_write_service().files().update(fileId=parent, body={"trashed": True}, supportsAllDrives=True).execute()
        except Exception as exc:
            print(f"::warning::Published successfully; staging cleanup failed ({type(exc).__name__})")


def stage_files(directory: Path, names: list[str], *, upload: bool) -> None:
    """Private Drive staging rather than public-repository Actions artifacts."""
    from all_nse_delivery_model import _drive_download
    from persistent_store import GoogleDriveStore
    run_id = os.environ["GITHUB_RUN_ID"]
    if not run_id.isdigit():
        raise ValueError("Invalid workflow run ID")
    prefix = f"{DRIVE_FOLDER}/_staging/{run_id}"
    directory.mkdir(parents=True, exist_ok=True)
    store = GoogleDriveStore() if upload else None
    for name in names:
        if Path(name).name != name:
            raise ValueError("Invalid staging filename")
        path = directory / name
        remote = f"{prefix}/{name}"
        if upload:
            result = store.upload_or_update(path, remote, mime_type="application/octet-stream")
            if result.get("status") != "OK":
                raise RuntimeError(f"Staging upload failed: {name}")
        else:
            _drive_download(remote, path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["prepare","shard","publish","stage-upload","stage-download"])
    parser.add_argument("--directory", type=Path, default=Path("ohlc_batch"))
    parser.add_argument("--session", default="")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--stage-files", nargs="+", default=[])
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.directory, args.session)
    elif args.command == "shard":
        run_shard(args.directory, args.shard, args.workers)
    elif args.command == "publish":
        publish(args.directory)
    else:
        stage_files(args.directory, args.stage_files, upload=args.command == "stage-upload")


if __name__ == "__main__":
    main()
