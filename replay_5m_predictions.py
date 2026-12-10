#!/usr/bin/env python3
"""Stage 2 of the Drive-only 5-minute backtest: replay a frozen bundle over the archive.

The replay is deliberately "one row per symbol x decision slot x horizon":

* every decision bar that has closed (09:20 .. 15:25 close-stamped) plus, when the
  bundle was trained with ``--include-open``, the 09:15 open-prior row;
* horizons ``k = 1, 3, 6`` steps (5/15/30 minutes) and ``k = steps left to 15:30``;
* ``signal`` is the bundle's policy-gated signal (all HOLD when the gate failed);
  ``signal_raw`` ignores the gate and trades P(up) >= 0.60 / <= 0.40, so a gated
  bundle still produces a measurable, ungated series to compare against.

There is no look-ahead. Features come from ``features_5m_v2.make_features_5m_v2``
(rolling/cumulative only), the reference price is the decision bar's own close (or
the session's opening print for the 09:15 row), and the realised label is *not*
written here - Stage 3 joins it from the archive with ``target_ts``.

Prediction is batched through ``pretrain_pipeline.predict_components`` /
``apply_stacker`` / ``calibrate``. Never call ``BundleScorer.score_bar`` per row and
never call ``intraday_slot_forecast`` - both refit per slot and are infeasible at
500 symbols x 500 sessions.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd

import features_5m_v2 as F2
import pretrain_pipeline as P
import retrain_to_close_job as R
from backtest_5m_hydrate import BACKTEST_MIN_SESSION_BARS, SESSION_CLOSE
import session_table_v2 as T
from assemble_native_5m_bars import _frame
from dhan_backfill_all_nse_5m_history import retain_latest_sessions

IST = T.IST
LEDGER_DIR = "ledger"
LEDGER_FILE = "ledger.json"
RAW_BUY_P, RAW_SELL_P = 0.60, 0.40
MINUTE_STEP = 5

LEDGER_COLUMNS = (
    "decision_ts",
    "symbol",
    "anchor_index",
    "target_ts",
    "horizon_minutes",
    "k_steps",
    "is_close",
    "is_open",
    "p_up",
    "exp_return",
    "z_hat",
    "signal",
    "signal_raw",
    "policy_active",
    "reference_close",
    "target_price",
    "feature_coverage",
    "minutes_to_close",
    "bundle_sha256",
    "bundle_version",
    "feature_warmup",
    "bar_completed",
    "row_hash",
)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


# --------------------------------------------------------------------------------------
# bundle loading / horizon plan
# --------------------------------------------------------------------------------------
def load_bundle(path: str | Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load a candidate or champion bundle. Returns ``(deploy_bundle, champion_meta)``.

    ``pretrain_pipeline`` writes ``{"close": deploy}``; an already-extracted deploy dict
    is accepted too, so the same code serves a Cloud Run candidate and a serving bundle.
    """
    import joblib

    payload = joblib.load(path)
    if isinstance(payload, dict) and isinstance(payload.get("close"), dict):
        return payload["close"], {"wrapper": True}
    if not isinstance(payload, dict):
        raise TypeError(f"{path}: bundle is {type(payload).__name__}, expected a dict")
    return payload, {"wrapper": False}


def horizon_plan(deploy: dict[str, Any], horizons: Sequence[str | int] | None = None) -> list[str]:
    """Normalised horizon tokens. ``left`` (to the 15:30 close) is always present."""
    opts = [str(h).strip().lower() for h in (horizons or ("1", "3", "6", "left")) if str(h).strip()]
    if not deploy.get("horizon_model"):
        return ["left"]
    plan: list[str] = []
    for token in [*opts, "left"]:
        if token not in {"1", "3", "6", "left"}:
            raise ValueError(f"unsupported horizon {token!r}; use 1, 3, 6, left")
        if token not in plan:
            plan.append(token)
    return plan


def _k_values(plan: Iterable[str], left: np.ndarray) -> dict[str, np.ndarray]:
    """Per-row step count for each horizon token (``left`` varies by row)."""
    out: dict[str, np.ndarray] = {}
    for token in plan:
        if token == "left":
            out[token] = left.astype(float)
        else:
            out[token] = np.full(len(left), float(int(token)))
    return out


# --------------------------------------------------------------------------------------
# scoring
# --------------------------------------------------------------------------------------
def predict_block(deploy: dict[str, Any], X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Calibrated P(up), expected return and z_hat for a block of rows.

    Mirrors ``slot_curve.curve_from_features``: components -> stacker -> isotonic/platt
    calibration. ``exp_return`` already carries the ``scale_col`` multiplier.
    """
    p_cls, er, z_hat = P.predict_components(deploy, X)
    p = P.apply_stacker(deploy.get("stacker"), p_cls, z_hat)
    p = P.calibrate(np.clip(p, 0.0, 1.0), deploy.get("calibration"))
    return p.astype("float64"), er.astype("float64"), z_hat.astype("float64")


def signal_arrays(p: np.ndarray, er: np.ndarray, policy: T.Policy) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(signal, signal_raw)``; NaN/non-finite inputs are always HOLD."""
    p = np.asarray(p, float)
    er = np.asarray(er, float)
    ok = np.isfinite(p) & np.isfinite(er)
    raw = np.where(ok & (p >= RAW_BUY_P), "BUY", np.where(ok & (p <= RAW_SELL_P), "SELL", "HOLD"))
    if not policy.active or policy.buy_p is None or policy.sell_p is None:
        gated = np.full(len(p), "HOLD", dtype=object)
        return gated, raw.astype(object)
    edge = float(policy.min_edge or 0.0)
    gated = np.where(
        ok & (p >= policy.buy_p) & (er > edge),
        "BUY",
        np.where(ok & (p <= policy.sell_p) & (er < -edge), "SELL", "HOLD"),
    )
    return gated.astype(object), raw.astype(object)


def _row_hash(symbol_code: int, decision_ns: np.ndarray, k_steps: np.ndarray) -> np.ndarray:
    key = pd.DataFrame(
        {
            "symbol": np.full(len(decision_ns), symbol_code, dtype="int64"),
            "decision_ns": decision_ns.astype("int64"),
            "k_steps": k_steps.astype("int64"),
        }
    )
    return pd.util.hash_pandas_object(key, index=False).to_numpy(dtype="uint64")


def _symbol_code(symbol: str) -> int:
    import zlib

    return int(zlib.crc32(symbol.encode("utf-8")))


def _reference_prices(feats: pd.DataFrame, bars: pd.DataFrame) -> pd.Series:
    """Close of the decision bar; for the 09:15 open-prior row, the session's opening print."""
    clock = feats.index.hour * 60 + feats.index.minute
    ref = bars["Close"].astype(float).reindex(feats.index)
    open_mask = clock == (T.OPEN_MIN)
    if open_mask.any():
        session = pd.Index(feats.index.floor("D"))
        first_open = bars["Open"].astype(float).groupby(np.asarray(bars.index.floor("D"))).first()
        ref = ref.copy()
        ref.loc[open_mask] = first_open.reindex(np.asarray(session[open_mask])).to_numpy()
    return ref


def replay_symbol(
    deploy: dict[str, Any],
    bars: pd.DataFrame,
    market: pd.DataFrame | None,
    *,
    symbol: str,
    fno: pd.DataFrame | None = None,
    ctx: pd.DataFrame | None = None,
    market_features: pd.DataFrame | None = None,
    horizons: Sequence[str | int] | None = None,
    bundle_sha256: str = "",
    bundle_version: str = "",
) -> pd.DataFrame:
    """Replay one symbol's bars through ``deploy`` and return the ledger frame.

    ``bars`` must be a close-stamped OHLCV frame indexed by tz-aware timestamps.
    ``market`` is the raw NIFTY 50 5m frame (``Timestamp`` column or DatetimeIndex);
    pass ``market_features`` to reuse one precomputed benchmark table across symbols.
    """
    bars = bars.sort_index()
    if bars.empty:
        return pd.DataFrame(columns=list(LEDGER_COLUMNS))

    names = list(deploy["features"])
    base_names = list(deploy.get("base_features") or names)
    ctx_cols = list(deploy.get("ctx_columns") or [])
    warmup = int(deploy.get("feature_warmup", 0))
    include_open = bool(deploy.get("include_open"))
    horizon = bool(deploy.get("horizon_model"))
    plan = horizon_plan(deploy, horizons)

    if market_features is not None:
        mkt = market_features
    else:
        mkt = F2.market_features_5m_v2(market) if market is not None and len(market) else None
    fno_sym = F2.prepare_fno(fno, symbol) if fno is not None and len(fno) else None
    ctx_sym = F2.prepare_ctx_multi([ctx], symbol, ctx_cols) if ctx is not None and len(ctx) else None
    feats = F2.make_features_5m_v2(
        bars, mkt, fno_sym, warmup, ctx_sym, ctx_cols, True, include_open=include_open
    )
    if feats.empty:
        return pd.DataFrame(columns=list(LEDGER_COLUMNS))

    left = np.round(feats["minutes_to_close"].to_numpy(float) / MINUTE_STEP)
    valid = np.isfinite(left) & (left >= 1)
    if not valid.any():
        return pd.DataFrame(columns=list(LEDGER_COLUMNS))

    ref = _reference_prices(feats, bars).to_numpy(float)
    base = feats[base_names].astype("float32")
    coverage = base.notna().mean(axis=1).to_numpy(float)
    clock = feats.index.hour * 60 + feats.index.minute
    anchor = ((clock - T.OPEN_MIN) // MINUTE_STEP).astype(int)

    policy = T.Policy.from_bundle(deploy)
    frames: list[pd.DataFrame] = []
    for token, k_all in _k_values(plan, left).items():
        # ``left`` owns the close horizon; fixed-k rows stop short of it so a slot
        # whose whole horizon is 5/15/30 minutes appears exactly once.
        mask = valid & ((left > k_all) if token != "left" else True)
        if not mask.any():
            continue
        idx = np.flatnonzero(mask)
        k = k_all[idx]
        if horizon:
            hz = F2.horizon_columns(feats.iloc[idx], k)
            X = pd.concat([base.iloc[idx], hz], axis=1)[names].astype("float32")
        else:
            X = base.iloc[idx][names].astype("float32")
        p, er, zh = predict_block(deploy, X)
        signal, signal_raw = signal_arrays(p, er, policy)
        decision = feats.index[idx]
        step = pd.to_timedelta(k * MINUTE_STEP, unit="m")
        target = decision + step
        k_int = k.astype("int64")
        frames.append(
            pd.DataFrame(
                {
                    "decision_ts": decision,
                    "symbol": symbol,
                    "anchor_index": anchor[idx].astype("int16"),
                    "target_ts": target,
                    "horizon_minutes": (k_int * MINUTE_STEP).astype("int16"),
                    "k_steps": k_int.astype("int16"),
                    "is_close": (k_int == left[idx].astype("int64")),
                    "is_open": (clock[idx] == T.OPEN_MIN),
                    "p_up": p.astype("float32"),
                    "exp_return": er.astype("float32"),
                    "z_hat": zh.astype("float32"),
                    "signal": signal,
                    "signal_raw": signal_raw,
                    "policy_active": policy.active,
                    "reference_close": ref[idx].astype("float32"),
                    "target_price": (ref[idx] * (1.0 + er)).astype("float32"),
                    "feature_coverage": coverage[idx].astype("float32"),
                    "minutes_to_close": feats["minutes_to_close"].to_numpy(float)[idx].astype("float32"),
                    "bundle_sha256": bundle_sha256,
                    "bundle_version": bundle_version,
                    "feature_warmup": warmup,
                    "bar_completed": True,
                    "row_hash": _row_hash(_symbol_code(symbol), decision.asi8, k_int),
                }
            )
        )

    if not frames:
        return pd.DataFrame(columns=list(LEDGER_COLUMNS))
    out = pd.concat(frames, ignore_index=True)
    return out[list(LEDGER_COLUMNS)].sort_values(["decision_ts", "k_steps"]).reset_index(drop=True)


# --------------------------------------------------------------------------------------
# batch replay
# --------------------------------------------------------------------------------------
def replay(
    work_root: str | Path,
    bundle_path: str | Path,
    *,
    hydration: dict[str, Any] | None = None,
    symbols: Iterable[str] | None = None,
    sessions: int | None = None,
    horizons: Sequence[str | int] | None = None,
    out_dir: str | Path | None = None,
    bundle_sha256: str = "",
    bundle_version: str = "",
    bundle_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Replay every hydrated symbol and write ``<out_dir>/symbol=<SYM>.parquet``."""
    work = Path(work_root).resolve()
    doc = hydration or json.loads((work / "hydration.json").read_text(encoding="utf-8"))
    deploy, embedded = load_bundle(bundle_path)
    sha = bundle_sha256 or str((bundle_meta or {}).get("bundle_sha256") or embedded.get("bundle_sha256") or "")
    version = bundle_version or str((bundle_meta or {}).get("version") or embedded.get("version") or "")
    plan = horizon_plan(deploy, horizons)
    if not deploy.get("horizon_model"):
        print("BACKTEST_REPLAY_WARNING bundle is to-close only; replaying the close horizon", flush=True)

    n_sessions = int(sessions or doc.get("sessions_requested") or 500)
    min_bars = int(doc.get("min_bars_per_session") or BACKTEST_MIN_SESSION_BARS)
    archive_root = Path(doc["archive_root"])
    target = Path(out_dir).resolve() if out_dir else work / LEDGER_DIR

    paths = sorted(archive_root.glob("symbol=*/*.parquet"))
    allow = {str(s).strip().upper() for s in (symbols or doc.get("per_symbol") or {}) if str(s).strip()}
    per_symbol_audit = doc.get("per_symbol") or {}
    selected: list[tuple[str, Path]] = []
    for path in paths:
        symbol = R._norm_symbol(path.parent.name.split("=", 1)[1])
        if not symbol or "__NIFTY" in symbol.upper() or symbol in R.INDEX_SYMBOLS:
            continue
        if allow and symbol not in allow:
            continue
        selected.append((symbol, path))
    if not selected:
        raise RuntimeError("no symbol archives selected for replay")

    market = P.load_market(doc["nifty_parquet"])
    market_features = F2.market_features_5m_v2(market) if len(market) else None
    fno = pd.read_parquet(doc["fno_parquet"])
    ctx_path = doc.get("context_parquet")
    ctx = pd.read_parquet(ctx_path) if ctx_path and Path(ctx_path).is_file() else None

    target.mkdir(parents=True, exist_ok=True)
    written: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []
    total_rows = 0
    for index, (symbol, path) in enumerate(selected, 1):
        try:
            bars = retain_latest_sessions(
                _frame(path), n_sessions, min_bars, last_bar_at_or_after=SESSION_CLOSE
            )
            if bars.empty:
                skipped.append({"symbol": symbol, "reason": "no_usable_sessions"})
                continue
            ledger = replay_symbol(
                deploy,
                bars,
                market,
                symbol=symbol,
                fno=fno,
                ctx=ctx,
                market_features=market_features,
                horizons=plan,
                bundle_sha256=sha,
                bundle_version=version,
            )
        except Exception as exc:  # noqa: BLE001 - isolate one symbol
            skipped.append({"symbol": symbol, "reason": f"{type(exc).__name__}: {exc}"})
            continue
        if ledger.empty:
            skipped.append({"symbol": symbol, "reason": "no_decision_rows"})
            continue
        out = target / f"symbol={symbol}.parquet"
        ledger.to_parquet(out, index=False, compression="zstd")
        total_rows += len(ledger)
        written.append(
            {
                "symbol": symbol,
                "rows": int(len(ledger)),
                "sessions": int(ledger["decision_ts"].dt.normalize().nunique()),
                "first_session": str(ledger["decision_ts"].min().date()),
                "last_session": str(ledger["decision_ts"].max().date()),
                "paths": int(ledger["decision_ts"].nunique()),
                "mean_coverage": round(float(ledger["feature_coverage"].mean()), 4),
            }
        )
        if index % 25 == 0:
            print(f"BACKTEST_REPLAY_PROGRESS symbols={index}/{len(selected)} rows={total_rows:,}", flush=True)

    if not written:
        raise RuntimeError("replay produced no ledger rows")

    manifest = {
        "generated_at": _now(),
        "bundle_path": str(Path(bundle_path).resolve()),
        "bundle_sha256": sha,
        "bundle_version": version,
        "bundle_gate": deploy.get("gate"),
        "policy_active": bool(T.Policy.from_bundle(deploy).active),
        "policy_note": T.Policy.from_bundle(deploy).note,
        "horizon_model": bool(deploy.get("horizon_model")),
        "horizons": plan,
        "feature_warmup": int(deploy.get("feature_warmup", 0)),
        "feature_count": len(deploy.get("features") or []),
        "sessions_requested": n_sessions,
        "min_bars_per_session": min_bars,
        "symbols_written": len(written),
        "symbols_skipped": skipped,
        "rows": int(total_rows),
        "ledger_dir": str(target),
        "columns": list(LEDGER_COLUMNS),
        "per_symbol": {r["symbol"]: r for r in written},
    }
    (work / LEDGER_FILE).write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    print(
        "BACKTEST_REPLAY="
        + json.dumps(
            {
                "symbols": len(written),
                "rows": total_rows,
                "horizons": plan,
                "policy_active": manifest["policy_active"],
                "gate": manifest["bundle_gate"],
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-root", type=Path, default=Path("/tmp/backtest_5m"))
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--sessions", type=int, default=0)
    parser.add_argument("--horizons", default="1,3,6,left")
    parser.add_argument("--symbols", default="")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--bundle-sha256", default="")
    parser.add_argument("--bundle-version", default="")
    args = parser.parse_args(argv)
    symbols = [s.strip().upper() for s in args.symbols.split(",") if s.strip()] or None
    horizons = [h.strip() for h in args.horizons.split(",") if h.strip()]
    try:
        replay(
            args.work_root,
            args.bundle,
            symbols=symbols,
            sessions=args.sessions or None,
            horizons=horizons,
            out_dir=args.out_dir,
            bundle_sha256=args.bundle_sha256,
            bundle_version=args.bundle_version,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"BACKTEST_REPLAY_FAILED {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
