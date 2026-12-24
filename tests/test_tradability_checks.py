"""Tests for the holdout tradability checks (next-open entry, liquidity/price filters, P&L concentration).

Synthetic bars and hand-built frames only: these prove the accounting and causal joins, not market edge."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import features_5m as F1  # noqa: E402
import features_5m_v2 as F2  # noqa: E402
import pretrain_pipeline as P  # noqa: E402
from synth_intraday import make_synth  # noqa: E402


def test_execution_metadata_next_open_turnover_and_causality():
    bars, _ = make_synth(n_sessions=6, n_symbols=1, seed=3)
    g = bars[bars.symbol == "SYN00"]
    x = g.set_index("Timestamp")[["Open", "High", "Low", "Close", "Volume"]].sort_index()
    ex = F1.execution_metadata(x)
    assert list(ex.columns) == F1.EXEC_COLUMNS

    ts = x.index[100]                                    # a regular intraday decision bar
    nxt = x.index[101]
    assert ex.loc[ts, "exec_price"] == pytest.approx(float(x.loc[ts, "Close"]))
    assert ex.loc[ts, "exec_entry_ratio"] == pytest.approx(float(x.loc[ts, "Close"] / x.loc[nxt, "Open"]))
    day = ts.floor("D")
    day_bars = x[x.index.floor("D") == day]
    assert ex.loc[ts, "exec_prev_session_turnover"] == pytest.approx(
        float((x[x.index.floor("D") < day]["Close"] * x[x.index.floor("D") < day]["Volume"]).tail(75).sum())
    )
    assert ex.loc[ts, "exec_symbol_sessions"] == 2

    open_ts = day + pd.Timedelta(hours=9, minutes=15)
    assert ex.loc[open_ts, "exec_price"] == pytest.approx(float(day_bars["Open"].iloc[0]))
    assert ex.loc[open_ts, "exec_entry_ratio"] == pytest.approx(1.0)

    cut = x.index[150]
    x2 = x.copy()
    late = x2.index > cut
    x2.loc[late, ["Open", "High", "Low", "Close"]] *= 1.5
    x2.loc[late, "Volume"] *= 4
    ex2 = F1.execution_metadata(x2)
    pd.testing.assert_frame_equal(ex.loc[ex.index < cut], ex2.loc[ex2.index < cut])


def test_table_builders_carry_execution_columns_and_open_rows():
    bars, mkt = make_synth(n_sessions=5, n_symbols=1, seed=4)
    ub, _ = P.unify_bars(bars, None, stamp="close")
    v1 = F1.build_training_table_5m(ub, None, None, stride=1, warmup=0)
    v2 = F2.build_training_table_5m_v2(ub, mkt, None, None, [], True, 1, 0, True)
    hz = F2.build_horizon_table_5m_v2(ub, mkt, None, None, [], True, 1, 0, True, 2, 100_000)
    for t in (v1, v2, hz):
        assert set(F1.EXEC_COLUMNS).issubset(t.columns)
        assert len(t) > 0
        assert t[F1.EXEC_COLUMNS].notna().any().all()


def test_prepare_target_keeps_execution_columns():
    tbl = pd.DataFrame({
        "symbol": ["AAA", "AAA"],
        "decision_ts": pd.to_datetime(["2025-01-06 10:00", "2025-01-06 10:05"], utc=True).tz_convert("Asia/Kolkata"),
        "fr_close": [0.01, -0.02],
        "exp_move_to_close": [0.02, 0.02],
        "f1": [1.0, 2.0],
        **{c: [1.0, 2.0] for c in F1.EXEC_COLUMNS},
    })
    z = P.prepare_target(tbl, ["f1"], drop_flat=True)
    assert set(F1.EXEC_COLUMNS).issubset(z.columns)
    assert z["future_return"].tolist() == [0.01, -0.02]


def test_next_open_entry_scales_the_label_and_forecast():
    e, f = P.entry_adjusted_returns(np.array([0.01, 0.0, 0.01]), np.array([0.02, -0.01, 0.02]),
                                    np.array([1.01, 0.99, np.nan]))
    assert e[0] == pytest.approx(1.01 * 1.01 - 1.0)
    assert f[1] == pytest.approx(0.99 * 0.99 - 1.0)
    assert np.isnan(e[2]) and np.isnan(f[2])
    net = P.signal_net_next_open(np.array([0.6, 0.4]), np.array([0.01, -0.01]), np.array([0.01, -0.01]),
                                 np.array([1.0, 1.0]), 0.55, 0.0035, True)
    assert net[0] == pytest.approx(0.01 - 0.0035)
    assert net[1] == pytest.approx(0.01 - 0.0035)


def test_top_turnover_mask_ranks_symbols_once_per_session():
    s1 = pd.Timestamp("2025-01-06")
    s2 = pd.Timestamp("2025-01-07")
    sessions = [s1] * 5 + [s2] * 5
    symbols = ["A", "A", "B", "B", "C", "A", "B", "B", "C", "C"]
    tv = [300, 300, 200, 200, 100, 100, 300, 300, 200, 200]
    mask = P.top_turnover_mask(sessions, symbols, tv, 2)
    assert mask.tolist() == [True, True, True, True, False, False, True, True, True, True]


def test_gross_pnl_concentration_shares_and_young_symbols():
    out = P.gross_pnl_concentration(
        [10, 15, 30, -5, 40], ["A", "A", "B", "C", "D"], [100, 100, 300, 300, 300],
        ["s1", "s2", "s1", "s2", "s1"], top_n=2, young_sessions=200,
    )
    assert out["n_trades"] == 5 and out["n_sessions"] == 2
    assert out["gross_pnl_bps_total"] == pytest.approx(90.0)
    assert out["top_symbols_gross_share"] == pytest.approx(70.0 / 90.0)
    assert [r["symbol"] for r in out["top_symbols"]] == ["D", "B"]
    assert out["young_symbols_share"] == pytest.approx(25.0 / 90.0)
    assert out["symbol_sessions_min"] == 100.0


def test_tradability_check_applies_all_three_conditions():
    day = pd.Timestamp("2025-02-03", tz="Asia/Kolkata")
    rows = [
        # symbol, prev turnover, price, ratio, zero vol, flat, fr, p, er
        ("AAA", 300, 200, 1.0, 0, 0, 0.02, 0.60, 0.02),
        ("BBB", 200, 150, 1.0, 0, 0, -0.02, 0.40, -0.02),
        ("AAA", 300, 50, 1.0, 0, 0, 0.02, 0.60, 0.02),       # price < 100
        ("CCC", 100, 200, 1.0, 0, 0, 0.02, 0.60, 0.02),      # not in top 2 turnover
        ("AAA", 300, 200, 1.0, 1, 0, 0.02, 0.60, 0.02),      # zero volume
        ("AAA", 300, 200, 1.0, 0, 1, 0.02, 0.60, 0.02),      # flat bar
        ("AAA", 300, 200, 1.0, 0, 0, 0.0, 0.60, 0.02),       # unchanged outcome
        ("AAA", 300, 200, np.nan, 0, 0, 0.02, 0.60, 0.02),   # missing next open
    ]
    z = pd.DataFrame({
        "symbol": [r[0] for r in rows],
        "session": [day] * len(rows),
        "exec_prev_session_turnover": [r[1] for r in rows],
        "exec_price": [r[2] for r in rows],
        "exec_entry_ratio": [r[3] for r in rows],
        "exec_zero_volume": [r[4] for r in rows],
        "exec_flat_bar": [r[5] for r in rows],
        "exec_symbol_sessions": [300] * len(rows),
    })
    fr = np.array([r[6] for r in rows], float)
    p = np.array([r[7] for r in rows], float)
    er = np.array([r[8] for r in rows], float)
    out = P.tradability_check(z, p, er, fr, {"t_buy": 0.55}, cost=0.0035, min_price=100.0, top_n=2, use_edge=True)
    assert out["dropped"] == {"missing_execution": 1, "price_below_min": 1, "zero_volume": 1, "flat_bar": 1,
                              "unchanged_outcome": 1, "not_top_turnover": 1}
    assert out["kept"] == 2 and out["rows"] == 8
    assert out["holdout_trading"]["n"] == 2
    assert out["holdout_trading"]["mean_net_bps"] == pytest.approx((0.02 - 0.0035) * 1e4)
    assert out["holdout_trading"]["gross_hit_rate"] == 1.0
    assert out["gross_concentration"]["top_symbols_n"] == 2


def _one_symbol_frame(n=1, day="2025-02-03"):
    return pd.DataFrame({
        "symbol": ["AAA"] * n,
        "session": [pd.Timestamp(day, tz="Asia/Kolkata")] * n,
        "exec_prev_session_turnover": [300.0] * n,
        "exec_price": [200.0] * n,
        "exec_entry_ratio": [1.0] * n,
        "exec_zero_volume": [0.0] * n,
        "exec_flat_bar": [0.0] * n,
        "exec_symbol_sessions": [300.0] * n,
    })


def test_tradability_check_uses_per_horizon_threshold_map():
    z = _one_symbol_frame(3)
    thresholds = {1: {"t_buy": 0.55}, 4: {"t_buy": 0.65}, 13: {"t_buy": 0.65}}
    p = np.array([0.60, 0.60, 0.34])
    er = np.array([0.02, 0.02, -0.02])
    fr = np.array([0.02, 0.02, -0.02])
    steps = np.array([2.0, 6.0, 6.0])
    out = P.tradability_check(z, p, er, fr, thresholds, steps=steps, use_edge=False)
    assert out["kept"] == 3
    assert out["holdout_trading"]["n"] == 2
    assert out["holdout_trading"]["mean_net_bps"] == pytest.approx((0.02 - 0.0035) * 1e4)
    long_only = P.tradability_check(z, p, er, fr, thresholds, steps=steps, use_edge=False, long_only=True)
    assert long_only["holdout_trading"]["n"] == 1


def test_tradability_check_does_not_double_adjust_already_next_open_labels():
    z = _one_symbol_frame()
    z.loc[0, "exec_entry_ratio"] = 1.01
    p, er, fr = np.array([0.60]), np.array([0.01]), np.array([0.01])
    adjusted = P.tradability_check(z, p, er, fr, {"t_buy": 0.55}, cost=0.0035)
    already = P.tradability_check(z, p, er, fr, {"t_buy": 0.55}, cost=0.0035, already_next_open=True)
    assert adjusted["holdout_trading"]["mean_net_bps"] == pytest.approx((1.01 * 1.01 - 1.0 - 0.0035) * 1e4)
    assert already["holdout_trading"]["mean_net_bps"] == pytest.approx((0.01 - 0.0035) * 1e4)


def test_tradability_check_ex_top20_and_capital_plan_simulation():
    days = [pd.Timestamp(d, tz="Asia/Kolkata") for d in ("2025-02-03", "2025-02-04")]
    rows = []
    # 25 liquid symbols across 2 sessions; S00..S19 have large gains, S20..S24 have modest gains.
    for day in days:
        for i in range(25):
            sym = f"S{i:02d}"
            fr_val = 0.04 if i < 20 else 0.01
            rows.append({
                "symbol": sym,
                "session": day,
                "decision_ts": day + pd.Timedelta(hours=9, minutes=30),
                "exec_prev_session_turnover": float(10_000 - i),
                "exec_price": 500.0,
                "exec_entry_ratio": 1.0,
                "exec_zero_volume": 0.0,
                "exec_flat_bar": 0.0,
                "exec_symbol_sessions": 300.0,
                "p": 0.70,
                "er": fr_val,
                "fr": fr_val,
            })
    z = pd.DataFrame(rows)
    out = P.tradability_check(
        z, z["p"].to_numpy(), z["er"].to_numpy(), z["fr"].to_numpy(),
        {"t_buy": 0.55}, cost=0.0035, min_price=100.0, top_n=200, use_edge=True,
    )
    assert out["ex_top20_holdout_trading"]["excluded_symbols"] == 20
    assert out["ex_top20_holdout_trading"]["n"] == 10
    assert out["ex_top20_holdout_trading"]["mean_net_bps"] == pytest.approx((0.01 - 0.0035) * 1e4)

    plan = {
        "monthly_capital": 7000.0,
        "max_positions": 2,
        "reserve_amount": 150.0,
        "price_cap_multiplier": 0.95,
        "hard_price_cap": 2500.0,
    }
    sim = P.capital_plan_simulation(
        z, z["p"].to_numpy(), z["er"].to_numpy(), z["fr"].to_numpy(),
        {"t_buy": 0.55}, plan=plan, cost=0.0035, min_price=100.0, top_n=200, use_edge=True,
    )
    assert sim["status"] == "OK"
    assert sim["trades"] == 4
    assert sim["sessions_traded"] == 2
    assert sim["win_rate"] == 1.0
    assert sim["realised_pnl"] > 0
    assert sim["ending_capital"] == pytest.approx(7000.0 + sim["realised_pnl"])
    assert sim["max_drawdown_pct"] == 0.0
