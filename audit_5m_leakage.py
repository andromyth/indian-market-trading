#!/usr/bin/env python3
"""No-look-ahead audit for the Drive-only 5-minute backtest.

The report's P&L is only meaningful if a decision at time *t* could have been made
with the information available at *t*. This module proves that directly on the real
archive instead of trusting the feature code:

* ``cross_session`` - tamper every input from session *S* onward and require all rows
  from earlier sessions to be identical. Catches a forward fill, a rolling window over
  the whole file, a context join that reads a later date, and any use of "tomorrow" in
  a daily feature.
* ``intra_session`` - tamper only the bars of one session after ``HH:MM`` and require
  that session's earlier rows to be identical. Catches same-day leakage such as an
  opening range that peeks at later bars, or a session aggregate over the whole day.

A single boundary cannot test both at once: tampering "everything after time T" also
tampers the previous session's close, which a later row may legitimately use. The two
tests are therefore kept separate.

``labels`` re-derives Stage 3's label join from the archive: the reference price must
be the decision bar's own close (or the opening print for the 09:15 row), the target
must be strictly later, and the realised return must be the close at ``target_ts``.

Everything is deterministic. The audit only reads the archive; it never writes.
"""
from __future__ import annotations

import json

from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

import features_5m_v2 as F2
import replay_5m_predictions as RP

MINUTE_STEP = 5
COMPARE_TOL = 1e-6
INDEX_CANDIDATES = ("Timestamp", "timestamp", "Datetime", "datetime", "date")
DATE_CANDIDATES = ("trade_date", "date", "valid_from")
PRICE_COLUMNS = ("Open", "High", "Low", "Close")


# --------------------------------------------------------------------------------------
# input handling
# --------------------------------------------------------------------------------------
def _indexed(frame: pd.DataFrame | None) -> pd.DataFrame | None:
    """Bars/market frames are indexed by time; accept a timestamp column too."""
    if frame is None:
        return None
    if isinstance(frame.index, pd.DatetimeIndex):
        return frame.sort_index()
    lower = {str(c).strip().lower(): c for c in frame.columns}
    for name in INDEX_CANDIDATES:
        col = lower.get(name.lower())
        if col is not None:
            return frame.set_index(col).sort_index()
    raise ValueError(f"cannot find a timestamp column in {list(frame.columns)[:8]}")


def _date_column(frame: pd.DataFrame | None) -> str | None:
    if frame is None:
        return None
    lower = {str(c).strip().lower(): c for c in frame.columns}
    return next((lower[k] for k in DATE_CANDIDATES if k in lower), None)


def _naive_day(value: Any) -> pd.Timestamp:
    """Calendar date of ``value`` in its OWN timezone, as a naive midnight.

    ``tz_convert(None)`` would convert to UTC first: an IST midnight becomes
    18:30 the previous day, so a tamper boundary of 2026-12-09 would silently
    tamper rows dated 2026-12-08 (and the audit would blame a legitimate
    same-day context join). Keep the wall-clock date, then drop the zone.
    """
    ts = pd.Timestamp(value)
    if ts.tzinfo is not None:
        ts = ts.tz_localize(None)
    return ts.normalize()


def _tamper(frame: pd.DataFrame | None, mask: np.ndarray, factor: float,
            columns: Iterable[str]) -> pd.DataFrame | None:
    if frame is None:
        return None
    out = frame.copy()
    for col in columns:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce").astype(float)
            out.loc[mask, col] = out.loc[mask, col].to_numpy(float) * factor
    return out


def _tamper_dated(frame: pd.DataFrame | None, boundary: pd.Timestamp, factor: float) -> pd.DataFrame | None:
    """Tamper every numeric column of every row dated on/after ``boundary``."""
    if frame is None or len(frame) == 0:
        return frame
    col = _date_column(frame)
    if col is None:
        return frame
    dates = pd.to_datetime(frame[col], errors="coerce").dt.tz_localize(None).dt.normalize()
    mask = np.asarray(dates >= _naive_day(boundary))
    columns = [c for c in frame.columns
               if c != col and pd.api.types.is_numeric_dtype(frame[c]) and c.lower() != "symbol"]
    return _tamper(frame, mask, factor, columns)


def _tamper_bars(bars: pd.DataFrame, mask: np.ndarray, factor: float) -> pd.DataFrame:
    out = bars.copy()
    for col in PRICE_COLUMNS:
        if col in out.columns:
            out[col] = out[col].astype(float)
            out.loc[mask, col] = out.loc[mask, col].to_numpy(float) * factor
    if "Volume" in out.columns:
        out["Volume"] = out["Volume"].astype(float)
        out.loc[mask, "Volume"] = out.loc[mask, "Volume"].to_numpy(float) * (factor * factor)
    return out


# --------------------------------------------------------------------------------------
# comparisons
# --------------------------------------------------------------------------------------
def _compare(before: pd.DataFrame, after: pd.DataFrame,
             *, keys: tuple[str, ...] = ("decision_ts", "k_steps")) -> dict[str, Any]:
    """Compare two ledgers on shared keys and name the columns that differ."""
    left = before.set_index(list(keys)).sort_index()
    right = after.set_index(list(keys)).sort_index()
    shared = left.index.intersection(right.index)
    left, right = left.loc[shared], right.loc[shared]
    result: dict[str, Any] = {"rows": int(len(shared)), "mismatched_rows": 0, "columns": {}}
    if len(shared) == 0:
        return result
    bad = np.zeros(len(shared), dtype=bool)
    for col in left.columns:
        a, b = left[col], right[col]
        if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
            same = np.isclose(a.to_numpy(float), b.to_numpy(float),
                              rtol=0.0, atol=COMPARE_TOL, equal_nan=True)
        else:
            same = a.astype(str).to_numpy() == b.astype(str).to_numpy()
        if not same.all():
            bad |= ~same
            result["columns"][col] = int((~same).sum())
    result["mismatched_rows"] = int(bad.sum())
    if bad.any():
        # Which sessions moved? A single uniform session is a boundary bug; several
        # sessions with one drifting column is a real feature leak.
        stamps = pd.DatetimeIndex(shared.get_level_values(0)[bad])
        result["mismatch_dates"] = [str(d.date()) for d in pd.unique(stamps.normalize())]
        result["first_mismatch_ts"] = str(stamps.min())
        result["last_mismatch_ts"] = str(stamps.max())
    return result


def _replay(deploy: dict[str, Any], bars: pd.DataFrame, market: pd.DataFrame | None, *,
            symbol: str, fno: pd.DataFrame | None, ctx: pd.DataFrame | None) -> pd.DataFrame:
    mkt = F2.market_features_5m_v2(market) if market is not None and len(market) else None
    return RP.replay_symbol(deploy, bars, market, symbol=symbol, fno=fno, ctx=ctx,
                            market_features=mkt)


def _features(deploy: dict[str, Any], bars: pd.DataFrame, market: pd.DataFrame | None, *,
              symbol: str, fno: pd.DataFrame | None, ctx: pd.DataFrame | None) -> pd.DataFrame:
    """The same feature table ``replay_symbol`` builds, for column-level attribution."""
    ctx_cols = list(deploy.get("ctx_columns") or [])
    mkt = F2.market_features_5m_v2(market) if market is not None and len(market) else None
    fno_sym = F2.prepare_fno(fno, symbol) if fno is not None and len(fno) else None
    ctx_sym = F2.prepare_ctx_multi([ctx], symbol, ctx_cols) if ctx is not None and len(ctx) else None
    return F2.make_features_5m_v2(
        bars, mkt, fno_sym, int(deploy.get("feature_warmup", 0)), ctx_sym, ctx_cols, True,
        include_open=bool(deploy.get("include_open")),
    )


def _feature_diff(reference: pd.DataFrame, other: pd.DataFrame, mask: np.ndarray) -> dict[str, int]:
    """Columns of the feature table that change inside ``mask`` (diagnosis only)."""
    left = reference.loc[mask]
    right = other.reindex(left.index)
    out: dict[str, int] = {}
    for col in left.columns:
        a, b = left[col], right[col]
        if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
            same = np.isclose(a.to_numpy(float), b.to_numpy(float), rtol=0.0, atol=COMPARE_TOL,
                              equal_nan=True)
        else:
            same = a.astype(str).to_numpy() == b.astype(str).to_numpy()
        if not same.all():
            out[col] = int((~same).sum())
    return out


# --------------------------------------------------------------------------------------
# label integrity
# --------------------------------------------------------------------------------------
def audit_labels(ledger: pd.DataFrame, bars: pd.DataFrame, *, symbol: str = "") -> dict[str, Any]:
    """Re-derive the Stage 3 label join from the archive and count violations."""
    bars = _indexed(bars)
    closes = bars["Close"].astype(float)
    first_open = bars["Open"].astype(float).groupby(bars.index.normalize()).first()
    day = pd.DatetimeIndex(ledger["decision_ts"]).normalize()

    step = ledger["k_steps"].astype("int64") * pd.Timedelta(minutes=MINUTE_STEP)
    target_ok = np.asarray(ledger["target_ts"] == ledger["decision_ts"] + step)
    future_ok = np.asarray(ledger["target_ts"] > ledger["decision_ts"])

    ref_expected = closes.reindex(pd.DatetimeIndex(ledger["decision_ts"])).to_numpy(float).copy()
    open_rows = ledger["is_open"].astype(bool).to_numpy()
    if open_rows.any():
        ref_expected[open_rows] = first_open.reindex(day[open_rows]).to_numpy(float)
    ref_ok = np.isclose(ledger["reference_close"].to_numpy(float), ref_expected,
                        rtol=1e-6, atol=1e-9, equal_nan=True)

    realised = closes.reindex(pd.DatetimeIndex(ledger["target_ts"])).to_numpy(float)
    labelled = np.isfinite(realised) & np.isfinite(ref_expected)

    close_rows = ledger["is_close"].astype(bool).to_numpy()
    close_at_1530 = np.ones(len(ledger), dtype=bool)
    if close_rows.any():
        clock = ledger.loc[close_rows, "target_ts"].dt.hour * 60 + ledger.loc[close_rows, "target_ts"].dt.minute
        close_at_1530[close_rows] = clock.to_numpy() == 15 * 60 + 30

    violations = {
        "target_not_decision_plus_k": int((~target_ok).sum()),
        "target_not_strictly_future": int((~future_ok).sum()),
        "reference_mismatch": int((~ref_ok).sum()),
        "close_target_not_1530": int((~close_at_1530).sum()),
    }
    # A missing 15:30 bar is an archive gap, not look-ahead: the pipeline already reports
    # it through the labelled rate. Keep it visible without failing the audit.
    missing_targets = int((close_rows & ~labelled).sum())
    return {
        "symbol": symbol,
        "rows": int(len(ledger)),
        "labelled": int(labelled.sum()),
        "labelled_rate": float(labelled.mean()) if len(ledger) else float("nan"),
        "missing_target_rows": missing_targets,
        "violations": violations,
        "ok": not any(violations.values()),
    }


# --------------------------------------------------------------------------------------
# the audit
# --------------------------------------------------------------------------------------
def audit_symbol(
    deploy: dict[str, Any],
    bars: pd.DataFrame,
    market: pd.DataFrame | None,
    *,
    symbol: str,
    fno: pd.DataFrame | None = None,
    ctx: pd.DataFrame | None = None,
    tamper: float = 1.37,
) -> dict[str, Any]:
    """Run the cross-session and intra-session look-ahead checks for one symbol."""
    bars = _indexed(bars)
    market = _indexed(market)
    if bars is None or bars.empty:
        return {"symbol": symbol, "ok": False, "error": "empty_bars"}

    sessions = pd.DatetimeIndex(sorted(set(bars.index.normalize())))
    if len(sessions) < 3:
        return {"symbol": symbol, "ok": False, "error": "need_at_least_three_sessions"}
    boundary = sessions[-2]
    intra_day = sessions[-3]
    intra_at = intra_day + pd.Timedelta(hours=11, minutes=30)

    full = _replay(deploy, bars, market, symbol=symbol, fno=fno, ctx=ctx)

    late = np.asarray(bars.index >= boundary)
    tampered_bars = _tamper_bars(bars, late, tamper)
    tampered_market = _tamper(market, np.asarray(market.index >= boundary), tamper, PRICE_COLUMNS)
    tampered = _replay(deploy, tampered_bars, tampered_market, symbol=symbol,
                       fno=_tamper_dated(fno, boundary, tamper),
                       ctx=_tamper_dated(ctx, boundary, tamper))
    checks: dict[str, Any] = {}
    cross = _compare(full[full["decision_ts"] < boundary], tampered[tampered["decision_ts"] < boundary])
    if cross["mismatched_rows"]:
        try:
            ref_feats = _features(deploy, bars, market, symbol=symbol, fno=fno, ctx=ctx)
            tam_feats = _features(deploy, tampered_bars, tampered_market, symbol=symbol,
                                  fno=_tamper_dated(fno, boundary, tamper),
                                  ctx=_tamper_dated(ctx, boundary, tamper))
            cross["feature_columns"] = _feature_diff(
                ref_feats, tam_feats, np.asarray(ref_feats.index < boundary))
        except Exception as exc:  # noqa: BLE001 - attribution is a diagnostic
            cross["feature_columns_error"] = f"{type(exc).__name__}: {exc}"
    checks["cross_session"] = {"boundary": str(boundary.date()), **cross}

    after = np.asarray((bars.index.normalize() == intra_day) & (bars.index >= intra_at))
    intra_bars = _tamper_bars(bars, after, tamper)
    intra = _replay(deploy, intra_bars, market, symbol=symbol, fno=fno, ctx=ctx)
    before_mask = (full["decision_ts"].dt.normalize() == intra_day) & (full["decision_ts"] < intra_at)
    after_mask = (intra["decision_ts"].dt.normalize() == intra_day) & (intra["decision_ts"] < intra_at)
    intra_report = _compare(full[before_mask], intra[after_mask])
    if intra_report["mismatched_rows"]:
        try:
            ref_feats = _features(deploy, bars, market, symbol=symbol, fno=fno, ctx=ctx)
            intra_feats = _features(deploy, intra_bars, market, symbol=symbol, fno=fno, ctx=ctx)
            intra_report["feature_columns"] = _feature_diff(
                ref_feats, intra_feats,
                np.asarray((ref_feats.index.normalize() == intra_day) & (ref_feats.index < intra_at)),
            )
        except Exception as exc:  # noqa: BLE001 - attribution is a diagnostic
            intra_report["feature_columns_error"] = f"{type(exc).__name__}: {exc}"
    checks["intra_session"] = {
        "session": str(intra_day.date()),
        "boundary": "11:30",
        **intra_report,
    }

    checks["labels"] = audit_labels(full, bars, symbol=symbol)

    ok = all(bool(c.get("ok", c.get("mismatched_rows", 1) == 0)) for c in checks.values())
    return {
        "symbol": symbol,
        "sessions": int(len(sessions)),
        "rows": int(len(full)),
        "tamper_factor": tamper,
        "checks": checks,
        "ok": ok,
    }


# --------------------------------------------------------------------------------------
# driver
# --------------------------------------------------------------------------------------
def audit_work_root(
    work_root: str | Path,
    bundle_path: str | Path,
    *,
    symbols: Iterable[str] | None = None,
    max_symbols: int = 3,
    sessions: int = 20,
) -> dict[str, Any]:
    """Audit a hydrated work root (the same layout the backtest job uses)."""
    from assemble_native_5m_bars import _frame
    from backtest_5m_hydrate import SESSION_CLOSE
    from dhan_backfill_all_nse_5m_history import retain_latest_sessions
    import pretrain_pipeline as P

    work = Path(work_root).resolve()
    doc = json.loads((work / "hydration.json").read_text(encoding="utf-8"))
    deploy, _ = RP.load_bundle(bundle_path)
    archive_root = Path(doc["archive_root"])
    market = P.load_market(doc["nifty_parquet"])
    fno = pd.read_parquet(doc["fno_parquet"])
    ctx_path = doc.get("context_parquet")
    ctx = pd.read_parquet(ctx_path) if ctx_path and Path(ctx_path).is_file() else None

    wanted = [str(s).strip().upper() for s in (symbols or []) if str(s).strip()]
    if not wanted:
        # Audit the symbols with the most history: they always have enough sessions and
        # exercise the full feature stack (including the open row and daily context).
        records = doc.get("per_symbol") or {}
        wanted = [sym for sym, _ in sorted(
            records.items(), key=lambda kv: -int((kv[1] or {}).get("sessions") or 0))]
        wanted = wanted[:max_symbols]

    results: list[dict[str, Any]] = []
    for symbol in wanted[:max_symbols]:
        directory = archive_root / f"symbol={symbol}"
        path = directory / f"{symbol}.parquet"
        if not path.is_file() and directory.is_dir():
            candidates = sorted(directory.glob("*.parquet"))
            path = candidates[0] if candidates else path
        if not path.is_file():
            results.append({"symbol": symbol, "ok": False, "error": "archive_missing"})
            continue
        try:
            bars = retain_latest_sessions(
                _frame(path), sessions, int(doc.get("min_bars_per_session") or 68),
                last_bar_at_or_after=SESSION_CLOSE,
            )
            results.append(audit_symbol(deploy, bars, market, symbol=symbol, fno=fno, ctx=ctx))
        except Exception as exc:  # noqa: BLE001 - one symbol must not hide the others
            results.append({"symbol": symbol, "ok": False, "error": f"{type(exc).__name__}: {exc}"})

    return {
        "symbols": [r["symbol"] for r in results],
        "ok": bool(results) and all(r.get("ok") for r in results),
        "checks": results,
        "sessions": sessions,
    }


def digest(report: dict[str, Any]) -> dict[str, Any]:
    """Compact summary for ``summary.json``; the full detail lives in ``leakage.json``."""
    rows = []
    for item in report.get("checks") or []:
        checks = item.get("checks") or {}
        cross = checks.get("cross_session") or {}
        intra = checks.get("intra_session") or {}
        labels = checks.get("labels") or {}
        rows.append({
            "symbol": item.get("symbol"),
            "ok": item.get("ok"),
            "error": item.get("error"),
            "cross_session": {"rows": cross.get("rows"), "mismatched": cross.get("mismatched_rows"),
                              "feature_columns": cross.get("feature_columns")},
            "intra_session": {"rows": intra.get("rows"), "mismatched": intra.get("mismatched_rows"),
                              "feature_columns": intra.get("feature_columns")},
            "labels": {"ok": labels.get("ok"), "labelled_rate": labels.get("labelled_rate"),
                       "violations": labels.get("violations")},
        })
    return {"ok": report.get("ok"), "symbols": report.get("symbols"), "checks": rows}
