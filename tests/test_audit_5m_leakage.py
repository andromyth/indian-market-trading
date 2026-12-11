"""No-look-ahead audit tests (real-archive check, exercised on synthetic bars).

These tests prove two things: the audit is clean on the production feature code, and
it actually detects a feature that reads the future (a test with no power is worse
than no test).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import audit_5m_leakage as A  # noqa: E402
import features_5m_v2 as F2  # noqa: E402
import replay_5m_predictions as RP  # noqa: E402
from backtest_5m_fixtures import OHLCV, train_tiny_horizon_bundle  # noqa: E402
from synth_intraday import make_synth  # noqa: E402


@pytest.fixture(scope="module")
def synth():
    return make_synth(n_sessions=70, n_symbols=2, seed=13)


@pytest.fixture(scope="module")
def bundle(synth, tmp_path_factory):
    bars, market = synth
    path = tmp_path_factory.mktemp("audit_bundle") / "candidate_bundle.joblib"
    train_tiny_horizon_bundle(bars, market, path)
    return path


def _bars(bars: pd.DataFrame, symbol: str = "SYN01") -> pd.DataFrame:
    return bars[bars["symbol"] == symbol].set_index("Timestamp")[OHLCV].sort_index()


def test_audit_passes_on_the_production_feature_code(bundle, synth):
    bars, market = synth
    deploy, _ = RP.load_bundle(bundle)
    report = A.audit_symbol(deploy, _bars(bars), market, symbol="SYN01")

    assert report["ok"], report
    assert report["checks"]["cross_session"]["rows"] > 0
    assert report["checks"]["intra_session"]["rows"] > 0
    assert report["checks"]["cross_session"]["mismatched_rows"] == 0
    assert report["checks"]["intra_session"]["mismatched_rows"] == 0
    assert report["checks"]["labels"]["ok"], report["checks"]["labels"]
    assert report["checks"]["labels"]["labelled_rate"] > 0.9


def test_audit_detects_a_feature_that_reads_the_future(bundle, synth, monkeypatch):
    bars, market = synth
    deploy, _ = RP.load_bundle(bundle)
    original = F2.make_features_5m_v2

    def leaky(x, *args, **kwargs):
        out = original(x, *args, **kwargs)
        if len(out):
            out = out.copy()
            # a constant taken from the last bar of the *whole* frame: pure look-ahead
            out["range_so_far_pct"] = out["range_so_far_pct"].astype(float) + float(x["Close"].iloc[-1]) * 1e-6
        return out

    monkeypatch.setattr(F2, "make_features_5m_v2", leaky)
    report = A.audit_symbol(deploy, _bars(bars), market, symbol="SYN01")

    assert not report["ok"]
    cross = report["checks"]["cross_session"]
    assert cross["mismatched_rows"] > 0
    assert "range_so_far_pct" in cross["feature_columns"]
    assert len(cross["mismatch_dates"]) > 1


def test_audit_detects_a_next_session_read(bundle, synth, monkeypatch):
    """The failure signature on the real archive: exactly the session before the
    tamper boundary moved. That is a read of the *next* session, which the
    intra-session test cannot see (it never touches tomorrow's bars)."""
    bars, market = synth
    deploy, _ = RP.load_bundle(bundle)
    original = F2.make_features_5m_v2

    def next_session(x, *args, **kwargs):
        out = original(x, *args, **kwargs)
        if len(out):
            out = out.copy()
            sessions = x.index.floor("D")
            nxt_close = x["Close"].astype(float).groupby(sessions).last().shift(-1)
            mapped = pd.Series(out.index.floor("D"), index=out.index).map(nxt_close)
            out["log_price"] = out["log_price"].astype(float) + mapped.to_numpy() * 1e-6
        return out

    monkeypatch.setattr(F2, "make_features_5m_v2", next_session)
    report = A.audit_symbol(deploy, _bars(bars), market, symbol="SYN01")

    assert not report["ok"]
    cross = report["checks"]["cross_session"]
    assert cross["mismatched_rows"] > 0
    # Only the session whose successor was tampered may move, and the audit names it.
    assert len(cross["mismatch_dates"]) == 1
    assert "log_price" in cross["feature_columns"]
    # Same-day tampering must stay clean: the leak is across sessions, not within one.
    assert report["checks"]["intra_session"]["mismatched_rows"] == 0


def test_tamper_boundary_keeps_the_wall_clock_date():
    """IST midnight converted to UTC is the previous day; tampering a context
    frame dated on the boundary made the audit blame the session before it."""
    ist_boundary = pd.Timestamp("2026-12-09", tz="Asia/Kolkata")
    assert A._naive_day(ist_boundary) == pd.Timestamp("2026-12-09")
    assert A._naive_day(pd.Timestamp("2026-12-09")) == pd.Timestamp("2026-12-09")

    frame = pd.DataFrame(
        {"date": pd.to_datetime(["2026-12-07", "2026-12-08", "2026-12-09"]),
         "ctx_x": [1.0, 1.0, 1.0]}
    )
    out = A._tamper_dated(frame, ist_boundary, 2.0)
    # Only the boundary session itself moves; 12-08 is still point-in-time clean.
    assert out["ctx_x"].tolist() == [1.0, 1.0, 2.0]


def test_context_tamper_does_not_move_the_prior_session():
    """The real-archive regression: a tz-aware session and a same-day ctx join."""
    idx = pd.DatetimeIndex(
        ["2026-12-08 09:15", "2026-12-08 09:20", "2026-12-08 15:25"]
    ).tz_localize("Asia/Kolkata")
    ctx = pd.DataFrame(
        {"date": pd.to_datetime(["2026-12-07", "2026-12-08", "2026-12-09"]),
         "ctx_x": [1.0, 2.0, 3.0]}
    )
    before = F2.ctx_asof(idx, F2.prepare_ctx(ctx, "SYN01"), ["ctx_x"])
    assert before["ctx_x"].tolist() == [2.0, 2.0, 2.0]

    boundary = pd.Timestamp("2026-12-09", tz="Asia/Kolkata")
    tampered = A._tamper_dated(ctx, boundary, 1.37)
    after = F2.ctx_asof(idx, F2.prepare_ctx(tampered, "SYN01"), ["ctx_x"])
    assert before.equals(after)


def test_label_audit_flags_a_shifted_reference(bundle, synth):
    bars, market = synth
    deploy, _ = RP.load_bundle(bundle)
    symbol_bars = _bars(bars)
    ledger = RP.replay_symbol(deploy, symbol_bars, market, symbol="SYN01")

    assert A.audit_labels(ledger, symbol_bars)["ok"]

    corrupted = ledger.copy()
    corrupted["reference_close"] = corrupted["reference_close"].astype(float) * 1.01
    report = A.audit_labels(corrupted, symbol_bars)
    assert not report["ok"]
    assert report["violations"]["reference_mismatch"] == len(ledger)


def test_label_audit_flags_a_non_future_target(bundle, synth):
    bars, market = synth
    deploy, _ = RP.load_bundle(bundle)
    symbol_bars = _bars(bars)
    ledger = RP.replay_symbol(deploy, symbol_bars, market, symbol="SYN01").copy()
    ledger["target_ts"] = ledger["decision_ts"]

    report = A.audit_labels(ledger, symbol_bars)
    assert not report["ok"]
    assert report["violations"]["target_not_strictly_future"] == len(ledger)
