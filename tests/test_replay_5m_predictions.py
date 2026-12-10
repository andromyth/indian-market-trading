"""Ledger contract for the offline 5-minute replay (Stage 2).

Synthetic data only: these tests prove one row per symbol x slot x horizon, causal
timestamps, the raw-signal rule and the hydrate -> replay plumbing.
"""
from __future__ import annotations

import sys
from datetime import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import replay_5m_predictions as RP  # noqa: E402
import session_table_v2 as T  # noqa: E402
from backtest_5m_fixtures import OHLCV, train_tiny_horizon_bundle, write_local_drive  # noqa: E402
from backtest_5m_hydrate import hydrate  # noqa: E402
from synth_intraday import make_synth  # noqa: E402


@pytest.fixture(scope="module")
def synth():
    return make_synth(n_sessions=70, n_symbols=3, seed=13)


@pytest.fixture(scope="module")
def bundle(synth, tmp_path_factory):
    bars, market = synth
    path = tmp_path_factory.mktemp("bundle") / "candidate_bundle.joblib"
    train_tiny_horizon_bundle(bars, market, path)
    return path


def _symbol_bars(bars: pd.DataFrame, symbol: str) -> pd.DataFrame:
    return bars[bars["symbol"] == symbol].set_index("Timestamp")[OHLCV].sort_index()


def test_horizon_plan_forces_close_and_handles_to_close_bundles():
    assert RP.horizon_plan({"horizon_model": True}, ["1", "3"]) == ["1", "3", "left"]
    assert RP.horizon_plan({"horizon_model": True}, ["left", "1"]) == ["left", "1"]
    assert RP.horizon_plan({"horizon_model": False}, ["1", "3", "6"]) == ["left"]
    with pytest.raises(ValueError):
        RP.horizon_plan({"horizon_model": True}, ["2"])


def test_signal_arrays_raw_rule_and_gate():
    p = np.array([0.62, 0.39, 0.50, np.nan])
    er = np.array([0.01, -0.01, 0.0, 0.0])
    gated, raw = RP.signal_arrays(p, er, T.Policy(buy_p=0.60, sell_p=0.40, min_edge=0.0, active=True))
    assert raw.tolist() == ["BUY", "SELL", "HOLD", "HOLD"]
    assert gated.tolist() == ["BUY", "SELL", "HOLD", "HOLD"]
    # an inactive policy (gate failed) emits HOLD but keeps the ungated series measurable
    held, raw2 = RP.signal_arrays(p, er, T.Policy(active=False))
    assert set(held) == {"HOLD"} and raw2.tolist() == ["BUY", "SELL", "HOLD", "HOLD"]
    # the edge rule blocks a buy whose expected return does not clear the cost
    edge_gated, _raw = RP.signal_arrays(np.array([0.9]), np.array([0.0]),
                                        T.Policy(buy_p=0.6, sell_p=0.4, min_edge=0.002, active=True))
    assert edge_gated.tolist() == ["HOLD"]


def test_replay_symbol_ledger_contract(bundle, synth):
    bars, market = synth
    deploy, _ = RP.load_bundle(bundle)
    symbol = "SYN01"
    sym_bars = _symbol_bars(bars, symbol)
    ledger = RP.replay_symbol(deploy, sym_bars, market, symbol=symbol)

    assert list(ledger.columns) == list(RP.LEDGER_COLUMNS)
    assert len(ledger) > 0
    assert ledger["bar_completed"].all()
    assert not ledger.duplicated(["decision_ts", "k_steps"]).any()

    clock = ledger["decision_ts"].dt.hour * 60 + ledger["decision_ts"].dt.minute
    assert clock.max() <= 15 * 60 + 25
    assert clock.min() >= 9 * 60 + 15
    assert set(ledger["k_steps"].unique()) == {1, 3, 6} | set(
        ledger.loc[ledger["is_close"], "k_steps"].unique()
    )

    close = ledger[ledger["is_close"]]
    assert (close["target_ts"].dt.strftime("%H:%M") == "15:30").all()
    assert (close["target_ts"].dt.normalize() == close["decision_ts"].dt.normalize()).all()

    step = ledger["k_steps"].astype("int64") * pd.Timedelta(minutes=5)
    assert (ledger["target_ts"] == ledger["decision_ts"] + step).all()
    assert (ledger["horizon_minutes"] == ledger["k_steps"] * 5).all()

    # target price is the reference compounded by the expected return
    finite = np.isfinite(ledger["exp_return"])
    assert np.allclose(
        ledger.loc[finite, "target_price"],
        ledger.loc[finite, "reference_close"] * (1 + ledger.loc[finite, "exp_return"]),
        rtol=1e-5,
    )

    # the ungated series always follows the 0.60/0.40 rule on finite probabilities
    ok = np.isfinite(ledger["p_up"]) & np.isfinite(ledger["exp_return"])
    expected = np.where(ledger.loc[ok, "p_up"] >= 0.60, "BUY",
                        np.where(ledger.loc[ok, "p_up"] <= 0.40, "SELL", "HOLD"))
    assert (ledger.loc[ok, "signal_raw"].to_numpy() == expected).all()
    assert ledger.loc[~ledger["policy_active"].astype(bool), "signal"].eq("HOLD").all()

    # the 09:15 open-prior row references the session's opening print
    open_rows = ledger[ledger["is_open"]]
    assert len(open_rows) > 0
    for _, row in open_rows.head(5).iterrows():
        day = row["decision_ts"].normalize()
        first_open = float(sym_bars[sym_bars.index.normalize() == day]["Open"].iloc[0])
        assert row["reference_close"] == pytest.approx(first_open, rel=1e-6)
        assert row["anchor_index"] == 0


def test_replay_is_causal(bundle, synth):
    """Changing bars after a decision must not change that decision's row."""
    bars, market = synth
    deploy, _ = RP.load_bundle(bundle)
    symbol = "SYN02"
    sym_bars = _symbol_bars(bars, symbol)
    ledger = RP.replay_symbol(deploy, sym_bars, market, symbol=symbol)

    cutoff = pd.Timestamp("2025-02-01", tz="Asia/Kolkata")
    tampered = sym_bars.copy()
    late = tampered.index >= cutoff
    tampered.loc[late, ["Open", "High", "Low", "Close"]] *= 1.25
    ledger2 = RP.replay_symbol(deploy, tampered, market, symbol=symbol)

    before = ledger[ledger["decision_ts"] < cutoff].reset_index(drop=True)
    before2 = ledger2[ledger2["decision_ts"] < cutoff].reset_index(drop=True)
    pd.testing.assert_frame_equal(before, before2)


def test_hydrate_then_replay_writes_one_file_per_symbol(bundle, synth, tmp_path):
    bars, market = synth
    drive = tmp_path / "drive"
    info = write_local_drive(drive, bars, market)
    work = tmp_path / "work"

    doc = hydrate(work, drive_root=drive, sessions=70)
    assert doc["mode"] == "local"
    assert doc["symbols_ready"] == len(info["symbols"])
    assert doc["session_count"] == info["sessions"]
    assert doc["indstocks_fetch"] is False and doc["native_5m_backfill_called"] is False

    manifest = RP.replay(work, bundle, sessions=70)
    ledger_dir = work / "ledger"
    assert manifest["symbols_written"] == len(info["symbols"])
    assert manifest["rows"] > 0
    for symbol in info["symbols"]:
        path = ledger_dir / f"symbol={symbol}.parquet"
        assert path.is_file()
        frame = pd.read_parquet(path)
        assert list(frame.columns) == list(RP.LEDGER_COLUMNS)
        assert frame["symbol"].eq(symbol).all()
    assert (work / "ledger.json").is_file()


def test_hydrate_excludes_a_mid_session_archive_day(bundle, synth, tmp_path):
    """A day refreshed at 15:05 still clears the 68-bar floor but is not a session.

    Keeping it would slide the frozen 500-session window by one session (the first real
    run evaluated holdout_start=2026-05-05 instead of 2026-05-04 for exactly this reason).
    """
    bars, market = synth
    last_day = bars["Timestamp"].max().strftime("%Y-%m-%d")
    stamps = bars["Timestamp"].dt
    keep = ~((stamps.strftime("%Y-%m-%d") == last_day) & (stamps.time > time(15, 5)))
    truncated = bars.loc[keep]
    per_session = truncated[truncated["Timestamp"].dt.strftime("%Y-%m-%d") == last_day]
    assert per_session.groupby("symbol").size().min() >= 68

    drive = tmp_path / "drive"
    info = write_local_drive(drive, truncated, market)
    work = tmp_path / "work"
    doc = hydrate(work, drive_root=drive, sessions=70)

    assert doc["last_session"] != last_day
    assert last_day in doc["partial_sessions_excluded"]
    assert doc["session_close_ist"] == "15:25"
    assert doc["session_count"] == info["sessions"] - 1
    assert all(rec["session_dates"][-1] != last_day for rec in doc["per_symbol"].values())

    manifest = RP.replay(work, bundle, sessions=70)
    assert manifest["symbols_written"] == len(info["symbols"])
    frame = pd.read_parquet(work / "ledger" / f"symbol={info['symbols'][0]}.parquet")
    assert last_day not in set(frame["decision_ts"].dt.strftime("%Y-%m-%d"))
