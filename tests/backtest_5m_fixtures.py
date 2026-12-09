"""Shared fixtures for the offline 5-minute backtest tests.

Everything here is synthetic (tests/synth_intraday.py). It proves the plumbing and the
ledger contract; it says nothing about real-market accuracy.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import features_5m_v2 as F2
import pretrain_pipeline as P
import retrain_to_close_job as R

OHLCV = ["Open", "High", "Low", "Close", "Volume"]


def write_local_drive(root: Path, bars: pd.DataFrame, market: pd.DataFrame) -> dict[str, str]:
    """Write a Drive-like archive layout from synthetic bars + a synthetic NIFTY frame."""
    archive = Path(root) / R.ARCHIVE_REL
    sessions: list[str] = []
    for symbol, group in bars.groupby("symbol", sort=True):
        directory = archive / f"symbol={symbol}"
        directory.mkdir(parents=True, exist_ok=True)
        frame = group.set_index("Timestamp")[OHLCV].sort_index()
        frame.to_parquet(directory / f"{symbol}.parquet")
        sessions = sorted(set(frame.index.strftime("%Y-%m-%d")))

    nifty_dir = archive / f"symbol={R.NIFTY_SYMBOL}"
    nifty_dir.mkdir(parents=True, exist_ok=True)
    nifty = market.copy()
    if not isinstance(nifty.index, pd.DatetimeIndex):
        nifty = nifty.set_index("Timestamp")
    nifty = nifty.sort_index()
    nifty.reset_index()[["Timestamp", "Close"]].to_parquet(nifty_dir / R.NIFTY_FILES[0], index=False)

    fno_dir = Path(root) / R.FNO_REL
    fno_dir.mkdir(parents=True, exist_ok=True)
    symbols = sorted(bars["symbol"].unique())
    fno = pd.DataFrame(
        {
            "date": np.repeat(pd.to_datetime(sessions), len(symbols)),
            "symbol": np.tile(symbols, len(sessions)),
            "fno_pcr": 1.0,
            "fno_oi_change": 0.01,
            "fno_fut_return": 0.001,
            "fno_fut_oi": 1000.0,
            "fno_fut_basis": 0.2,
            "fno_atm_iv": 0.18,
            "fno_iv_change": 0.0,
        }
    )
    fno.to_parquet(fno_dir / R.FNO_FILES[0], index=False)
    return {"archive": str(archive), "first_session": sessions[0], "last_session": sessions[-1],
            "sessions": len(sessions), "symbols": symbols}


def train_tiny_horizon_bundle(
    bars: pd.DataFrame,
    market: pd.DataFrame,
    out_path: Path,
    *,
    holdout_sessions: int = 12,
    min_train_sessions: int = 30,
    train_sessions: int | None = None,
) -> dict:
    """Train a very small pooled horizon bundle and dump it in ``{"close": deploy}`` form.

    ``train_sessions`` keeps only the FIRST N sessions, which is how the frozen-bundle
    test simulates a training cutoff: everything later is genuinely out of sample.
    """
    if train_sessions:
        keep = set(sorted(bars["Timestamp"].dt.strftime("%Y-%m-%d").unique())[: int(train_sessions)])
        bars = bars[bars["Timestamp"].dt.strftime("%Y-%m-%d").isin(keep)].reset_index(drop=True)
    unified, rep = P.unify_bars(bars, None, stamp="close")
    sessions = sorted(unified["session"].dt.strftime("%Y-%m-%d").unique())
    rep = {**rep, "first_session": sessions[0], "last_session": sessions[-1]}
    table = F2.build_horizon_table_5m_v2(
        unified, market, None, None, [], True, 3, 0, True, 3, 400_000
    )
    features = [*F2.FEATURES_5M_V2, *F2.HORIZON_FEATURES]
    z = P.prepare_target(
        table,
        features,
        drop_flat=True,
        label_col="fr_slot",
        scale_col="exp_move_h",
        extra_cols=("horizon_min", "minutes_to_close"),
    )
    args = argparse.Namespace(
        holdout_sessions=holdout_sessions,
        min_train_sessions=min_train_sessions,
        n_splits=2,
        half_life=None,
        max_train_rows=200_000,
        cost=0.0011,
        min_trades_cv=50,
        min_trade_sessions_cv=5,
        min_trades_holdout=20,
        min_trade_sessions_holdout=3,
        use_edge=True,
        warmup_bars=0,
        include_open=True,
        drop_flat=True,
        target_mode="zscore",
        scale_col="exp_move_h",
        weight_col="horizon_min",
    )
    result, deploy = P.run_target(z, features, args)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"close": deploy}, out_path)
    (out_path.parent / "training_report.json").write_text(
        json.dumps({"data": rep, "result": result}, indent=2, default=str), encoding="utf-8"
    )
    (out_path.parent / "retrain_status.json").write_text(
        json.dumps({"trained_through": rep["last_session"], "sessions": rep["sessions"],
                    "status": "COMPLETED_PASS" if result.get("verdict") == "PASS" else "COMPLETED_FAIL"},
                   indent=2, default=str),
        encoding="utf-8",
    )
    return deploy
