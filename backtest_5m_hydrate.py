#!/usr/bin/env python3
"""Stage 1 of the Drive-only 5-minute backtest: hydrate and audit the stored archive.

This module never fetches a new bar. It only reads what is already on Drive:

* ``production_data/nse_official/intraday_seed/olo_5m_archive/symbols/symbol=<SYM>``
* ``production_data/nse_official/intraday_seed/olo_5m_archive/symbols/symbol=__NIFTY50__``
* ``production_data/nse_official/fno`` (point-in-time daily F&O features)
* ``production_data/nse_official/context`` (optional ``daily_context.parquet``)

It produces a local "Drive root" (identical layout, so every existing loader works
unchanged) plus ``hydration.json``: the audit of which sessions each symbol really
has, how many bars per session, and the union session calendar the replay should use.

The INDstocks backfill job is deliberately *not* imported. If a symbol is short of
bars the audit reports it; it does not try to repair it.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

import retrain_to_close_job as R
from assemble_native_5m_bars import SESSION_CLOSE, _frame
from dhan_backfill_all_nse_5m_history import (
    retain_latest_sessions,
    sessions_closed_mask,
    usable_session_summary,
)

IST = R.IST
HYDRATION_FILE = "hydration.json"

# Training drops any symbol-session with fewer bars than ``pretrain_pipeline.unify_bars``
# (``min_bars=68``). The backtest must use the same floor: with a lower one, sessions that
# the model never trained on would suddenly contribute labels and P&L.
BACKTEST_MIN_SESSION_BARS = 68


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def symbol_sessions(frame: pd.DataFrame, min_bars: int = BACKTEST_MIN_SESSION_BARS) -> list[str]:
    """Usable session dates (>= ``min_bars`` complete OHLC rows) for one symbol frame."""
    return list(usable_session_summary(frame, min_bars)["usable_session_dates"])


def load_symbol_frame(path: Path, sessions: int, min_bars: int) -> pd.DataFrame:
    """Read one archive parquet and keep its latest ``sessions`` finished sessions."""
    frame = _frame(path)
    return retain_latest_sessions(
        frame, sessions, min_bars, last_bar_at_or_after=SESSION_CLOSE
    )


def partial_sessions(frame: pd.DataFrame, min_bars: int = BACKTEST_MIN_SESSION_BARS) -> list[str]:
    """Usable sessions that never reached the 15:30 close (mid-session archives)."""
    usable = usable_session_summary(frame, min_bars).get("usable_session_dates", [])
    if not usable:
        return []
    closed = sessions_closed_mask(frame, SESSION_CLOSE).to_numpy()
    days = pd.Index(frame.index).strftime("%Y-%m-%d")
    complete = set(days[closed])
    return [day for day in usable if day not in complete]


def audit_symbol(path: Path, sessions: int, min_bars: int) -> dict[str, Any]:
    """Return the retained frame plus a small audit record for one symbol parquet."""
    raw = _frame(path)
    frame = retain_latest_sessions(
        raw, sessions, min_bars, last_bar_at_or_after=SESSION_CLOSE
    )
    summary = usable_session_summary(frame, min_bars)
    partial = partial_sessions(raw, min_bars)
    return {
        "frame": frame,
        "usable_sessions": int(summary["usable_sessions"]),
        "retained_sessions": len(summary.get("usable_session_dates", [])),
        "first_timestamp_ist": summary["first_timestamp_ist"],
        "last_timestamp_ist": summary["last_timestamp_ist"],
        "session_dates": summary.get("usable_session_dates", []),
        "partial_sessions_excluded": partial,
        "missing_1530_symbol_sessions": len(partial),
        "open_stamped_sessions_shifted": raw.attrs["open_stamped_sessions_shifted"],
        "rows": int(len(frame)),
    }


def _archive_symbols(archive_root: Path, allow: Iterable[str] | None = None) -> dict[str, Path]:
    """Map ``SYM`` -> parquet for the equity symbol folders (NIFTY and indices excluded)."""
    out: dict[str, Path] = {}
    allow_set = {str(s).strip().upper() for s in (allow or []) if str(s).strip()}
    for directory in sorted((archive_root).glob("symbol=*")):
        if not directory.is_dir():
            continue
        symbol = R._norm_symbol(directory.name.split("=", 1)[1])
        if not symbol or "__NIFTY" in symbol.upper() or symbol in R.INDEX_SYMBOLS:
            continue
        if allow_set and symbol not in allow_set:
            continue
        parquet = directory / f"{symbol}.parquet"
        if not parquet.is_file():
            candidates = sorted(directory.glob("*.parquet"))
            if not candidates:
                continue
            parquet = candidates[0]
        out[symbol] = parquet
    return out


def _resolve_local_inputs(root: Path) -> tuple[Path, Path, Path | None]:
    fno = R._local_first(root, R.FNO_REL, R.FNO_FILES)
    if fno is None:
        raise RuntimeError(f"no F&O parquet under {root / R.FNO_REL}")
    nifty = R._local_first(root, f"{R.ARCHIVE_REL}/symbol={R.NIFTY_SYMBOL}", R.NIFTY_FILES)
    if nifty is None:
        raise RuntimeError(f"no NIFTY 50 5m parquet under {root / R.ARCHIVE_REL}/symbol={R.NIFTY_SYMBOL}")
    ctx = R._local_first(root, R.CONTEXT_REL, R.CONTEXT_FILES)
    return fno, nifty, ctx


def _resolve_remote_inputs(root: Path, universe: str, max_symbols: int) -> tuple[Path, Path, Path | None, list[str]]:
    """Download only what the backtest reads. Read-only preflight: no upload permission needed."""
    from persistent_store import GoogleDriveStore, drive_status

    preflight = drive_status(require_write=False)
    print(
        "BACKTEST_DRIVE_PREFLIGHT="
        + json.dumps(
            {
                key: preflight.get(key)
                for key in ("configured", "reachable", "auth_method", "root_name", "reason")
            },
            sort_keys=True,
        ),
        flush=True,
    )
    if not preflight.get("configured") or preflight.get("reachable") is not True:
        raise RuntimeError(f"Google Drive read preflight failed: {preflight.get('reason')}")

    store = GoogleDriveStore()
    store.local_root = root
    fno = R._remote_first(store, R.FNO_REL, R.FNO_FILES)
    if fno is None:
        raise RuntimeError(f"no F&O parquet on Drive under {R.FNO_REL}")
    nifty = R._remote_first(store, f"{R.ARCHIVE_REL}/symbol={R.NIFTY_SYMBOL}", R.NIFTY_FILES)
    if nifty is None:
        raise RuntimeError(f"no NIFTY 50 5m parquet on Drive under {R.ARCHIVE_REL}/symbol={R.NIFTY_SYMBOL}")
    ctx = R._remote_first(store, R.CONTEXT_REL, R.CONTEXT_FILES)

    available = R._symbol_folders(store)
    chosen = R.choose_universe(available, pd.read_parquet(fno), universe=universe, max_symbols=max_symbols)
    if not chosen:
        raise RuntimeError("no archive symbols selected")

    import rebuild_all_nse_intraday_5m_model_from_drive as bridge

    downloaded = 0
    for index, symbol in enumerate(chosen, 1):
        _, size = bridge._download_tree(store, available[symbol], f"{R.ARCHIVE_REL}/symbol={symbol}", root)
        if size > 0:
            downloaded += 1
        if index % 25 == 0:
            print(f"BACKTEST_DOWNLOAD_PROGRESS symbols={index}/{len(chosen)} with_data={downloaded}", flush=True)
    if downloaded == 0:
        raise RuntimeError("no symbol archives downloaded")
    return fno, nifty, ctx, chosen


def hydrate(
    work_root: str | Path,
    *,
    drive_root: str | Path | None = None,
    sessions: int = 500,
    min_bars_per_session: int = BACKTEST_MIN_SESSION_BARS,
    universe: str = "pinned",
    max_symbols: int = 500,
    symbols: Iterable[str] | None = None,
    clean: bool = False,
) -> dict[str, Any]:
    """Hydrate the archive into ``work_root/drive`` (or audit ``drive_root`` in place).

    Returns the hydration document; also writes ``work_root/hydration.json``.
    """
    work = Path(work_root).resolve()
    work.mkdir(parents=True, exist_ok=True)
    local_mode = drive_root is not None
    root = Path(drive_root).resolve() if local_mode else work / "drive"

    if clean and not local_mode:
        shutil.rmtree(root, ignore_errors=True)
    root.mkdir(parents=True, exist_ok=True)

    chosen: list[str] | None = None
    if local_mode:
        fno_path, nifty_path, ctx_path = _resolve_local_inputs(root)
        if not symbols:
            available = _archive_symbols(root / R.ARCHIVE_REL)
            chosen = R.choose_universe(available, pd.read_parquet(fno_path), universe=universe,
                                       max_symbols=max_symbols)
    else:
        fno_path, nifty_path, ctx_path, chosen = _resolve_remote_inputs(root, universe, max_symbols)

    allow = list(symbols) if symbols else chosen
    archive_root = root / R.ARCHIVE_REL
    paths = _archive_symbols(archive_root, allow)
    if not paths:
        raise RuntimeError(f"no symbol archives under {archive_root}")
    if allow:
        missing = sorted({str(s).strip().upper() for s in allow} - set(paths))
        if missing:
            print("BACKTEST_SYMBOLS_MISSING=" + json.dumps(missing[:50]), flush=True)

    per_symbol: dict[str, Any] = {}
    skipped: list[dict[str, str]] = []
    all_dates: set[str] = set()
    total_rows = 0
    missing_close = shifted = 0
    excluded = set()
    for index, symbol in enumerate(sorted(paths), 1):
        try:
            record = audit_symbol(paths[symbol], sessions, min_bars_per_session)
        except Exception as exc:  # noqa: BLE001 - one bad parquet must not abort the audit
            skipped.append({"symbol": symbol, "reason": f"{type(exc).__name__}: {exc}"})
            continue
        missing_close += record["missing_1530_symbol_sessions"]
        shifted += record["open_stamped_sessions_shifted"]
        excluded.update(record["partial_sessions_excluded"])
        if record["retained_sessions"] == 0:
            skipped.append({"symbol": symbol, "reason": f"no_session_with_{min_bars_per_session}_bars"})
            continue
        record.pop("frame")
        per_symbol[symbol] = record
        all_dates.update(record["session_dates"])
        total_rows += record["rows"]
        if index % 50 == 0:
            print(f"BACKTEST_AUDIT_PROGRESS symbols={index}/{len(paths)} ok={len(per_symbol)}", flush=True)

    if not per_symbol:
        raise RuntimeError("no symbol archive passed the session audit")

    session_dates = sorted(all_dates)
    doc = {
        "generated_at": _now(),
        "mode": "local" if local_mode else "drive",
        "drive_root": str(root),
        "archive_root": str(archive_root),
        "nifty_parquet": str(nifty_path),
        "fno_parquet": str(fno_path),
        "context_parquet": str(ctx_path) if ctx_path else None,
        "sessions_requested": int(sessions),
        "min_bars_per_session": int(min_bars_per_session),
        "session_close_ist": SESSION_CLOSE.strftime("%H:%M"),
        "universe": universe,
        "symbols_requested": len(paths),
        "symbols_ready": len(per_symbol),
        "symbols_skipped": skipped,
        "rows": int(total_rows),
        "first_session": session_dates[0] if session_dates else None,
        "last_session": session_dates[-1] if session_dates else None,
        "session_count": len(session_dates),
        "session_dates": session_dates,
        "partial_sessions_excluded": sorted(excluded),
        "missing_1530_symbol_sessions": missing_close,
        "open_stamped_sessions_shifted": shifted,
        "per_symbol": per_symbol,
        "indstocks_fetch": False,
        "native_5m_backfill_called": False,
    }
    (work / HYDRATION_FILE).write_text(json.dumps(doc, indent=2, sort_keys=True), encoding="utf-8")
    print(
        "BACKTEST_HYDRATION="
        + json.dumps(
            {
                key: doc[key]
                for key in (
                    "mode",
                    "symbols_requested",
                    "symbols_ready",
                    "session_count",
                    "first_session",
                    "last_session",
                    "partial_sessions_excluded",
                    "rows",
                )
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return doc


def load_hydration(work_root: str | Path) -> dict[str, Any]:
    path = Path(work_root) / HYDRATION_FILE
    if not path.is_file():
        raise FileNotFoundError(f"hydration manifest missing: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def session_window(doc: dict[str, Any], tail: int | None = None) -> list[str]:
    """The hydration session calendar, optionally only its last ``tail`` sessions."""
    dates = list(doc.get("session_dates") or [])
    return dates[-int(tail):] if tail else dates


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-root", type=Path, default=Path("/tmp/backtest_5m"))
    parser.add_argument("--drive-root", type=Path, default=None, help="Local mounted Drive (skips download)")
    parser.add_argument("--sessions", type=int, default=500)
    parser.add_argument("--min-bars-per-session", type=int, default=BACKTEST_MIN_SESSION_BARS)
    parser.add_argument("--universe", choices=("pinned", "focused", "fno", "all"), default="pinned")
    parser.add_argument("--max-symbols", type=int, default=500)
    parser.add_argument("--symbols", default="", help="Optional comma-separated allow-list")
    parser.add_argument("--clean", action="store_true")
    args = parser.parse_args(argv)
    symbols = [s.strip().upper() for s in args.symbols.split(",") if s.strip()] or None
    try:
        hydrate(
            args.work_root,
            drive_root=args.drive_root,
            sessions=args.sessions,
            min_bars_per_session=args.min_bars_per_session,
            universe=args.universe,
            max_symbols=args.max_symbols,
            symbols=symbols,
            clean=args.clean,
        )
    except Exception as exc:  # noqa: BLE001 - CLI should explain itself, not dump a trace
        print(f"BACKTEST_HYDRATION_FAILED {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
