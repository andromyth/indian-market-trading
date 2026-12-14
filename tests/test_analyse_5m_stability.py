"""Stage 3 analysis: AUC binning, flip/lead math, and the full hydrate -> replay -> report path."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import analyse_5m_stability as A  # noqa: E402
import replay_5m_predictions as RP  # noqa: E402
from backtest_5m_fixtures import train_tiny_horizon_bundle, write_local_drive  # noqa: E402
from backtest_5m_hydrate import hydrate  # noqa: E402
from synth_intraday import make_synth  # noqa: E402


def test_binned_auc_matches_rank_auc():
    rng = np.random.default_rng(0)
    p = rng.uniform(0.2, 0.8, 20_000)
    y = (rng.uniform(size=len(p)) < p).astype(float)
    n_pos, n_neg = A._score_hist(p, y)
    assert A.binned_auc(n_pos, n_neg) == pytest.approx(roc_auc_score(y, p), abs=0.01)
    # a constant score carries no ordering
    flat = np.full(1000, 0.5)
    labels = np.r_[np.zeros(500), np.ones(500)]
    assert A.binned_auc(*A._score_hist(flat, labels)) == pytest.approx(0.5, abs=1e-9)


def test_horizon_label_and_position():
    k = pd.Series([1, 3, 6, 12])
    close = pd.Series([False, False, False, True])
    assert A.horizon_label(k, close).tolist() == ["k1", "k3", "k6", "close"]
    assert A.position_of(pd.Series(["BUY", "SELL", "HOLD", "buy"])).tolist() == [1.0, -1.0, 0.0, 1.0]


def test_stable_lead_minutes_and_buckets():
    signals = pd.Series(["HOLD", "BUY", "BUY", "BUY", "BUY"])
    minutes = pd.Series([60.0, 55.0, 50.0, 45.0, 40.0])
    assert A.stable_lead_minutes(signals, minutes) == 55.0
    assert A.stable_lead_minutes(pd.Series(["HOLD", "HOLD"]), pd.Series([10.0, 5.0])) == 10.0
    assert A.stable_lead_minutes(pd.Series([], dtype=object), pd.Series([], dtype=float)) != A.stable_lead_minutes(
        pd.Series([], dtype=object), pd.Series([], dtype=float)
    )  # NaN is not equal to itself
    assert A._lead_bucket(200) == "3h+" and A._lead_bucket(90) == "1-2h" and A._lead_bucket(10) == "<30m"
    assert A._lead_bucket(float("nan")) == "unknown"


def test_symbol_partials_joins_labels_and_measures_flips():
    symbol = "SYN00"
    day = pd.Timestamp("2026-01-05", tz="Asia/Kolkata")
    slots = pd.date_range(day + pd.Timedelta(minutes=560), periods=4, freq="5min")  # 09:20 .. 09:35
    target = day + pd.Timedelta(minutes=930)                                       # 15:30
    ledger = pd.DataFrame(
        {
            "decision_ts": slots,
            "symbol": symbol,
            "anchor_index": [1, 2, 3, 4],
            "target_ts": [target] * 4,
            "horizon_minutes": [370, 365, 360, 355],
            "k_steps": [74, 73, 72, 71],
            "is_close": [True] * 4,
            "is_open": [False] * 4,
            "p_up": [0.55, 0.62, 0.58, 0.61],
            "exp_return": [0.001, 0.002, 0.0015, 0.0021],
            "z_hat": [0.1, 0.2, 0.1, 0.3],
            "signal": ["HOLD", "BUY", "HOLD", "BUY"],
            "signal_raw": ["HOLD", "BUY", "HOLD", "BUY"],
            "policy_active": True,
            "reference_close": [100.0] * 4,
            "target_price": [100.1, 100.2, 100.15, 100.21],
            "feature_coverage": [1.0] * 4,
            "minutes_to_close": [370, 365, 360, 355],
            "bundle_sha256": "x",
            "bundle_version": "v",
            "feature_warmup": 0,
            "bar_completed": True,
            "row_hash": np.arange(4, dtype="uint64"),
        }
    )
    closes = pd.Series([101.0], index=pd.DatetimeIndex([target]))
    part = A.symbol_partials(ledger, closes, holdout_sessions={day.strftime("%Y-%m-%d")})

    assert part["quality"]["rows"] == 4 and part["quality"]["labelled"] == 4
    close = next(row for row in part["stats"] if row["horizon"] == "close" and row["split"] == "all")
    assert close["n"] == 4 and close["n_up"] == 4                       # +1% realised every time
    flips = part["flips"]
    gated = flips[flips["variant"] == "gated"]
    assert gated["transitions"].iloc[0] == 3
    # HOLD->BUY, BUY->HOLD, HOLD->BUY: every transition flips
    assert gated["count"].sum() == 3 and gated["from"].ne(gated["to"]).all()
    equity = part["equity"]
    assert int(equity.loc[equity["variant"] == "gated", "trades"].sum()) == 2  # two BUY decisions
    lead = part["lead"].iloc[0]
    assert lead["final_signal"] == "BUY" and lead["lead_minutes"] == 355  # last change is the 09:35 slot


def _close_ledger(symbol: str, day: pd.Timestamp, p_values: list[float]) -> tuple[pd.DataFrame, pd.Series]:
    """Minimal close-horizon ledger for one symbol on one session, plus its target closes."""
    n = len(p_values)
    slots = pd.date_range(day + pd.Timedelta(minutes=560), periods=n, freq="5min")
    target = day + pd.Timedelta(minutes=930)
    ledger = pd.DataFrame(
        {
            "decision_ts": slots,
            "symbol": symbol,
            "anchor_index": np.arange(1, n + 1, dtype="int16"),
            "target_ts": [target] * n,
            "horizon_minutes": np.full(n, 370, dtype="int16"),
            "k_steps": np.full(n, 74, dtype="int16"),
            "is_close": [True] * n,
            "is_open": [False] * n,
            "p_up": p_values,
            "exp_return": np.full(n, 0.001),
            "z_hat": np.zeros(n),
            "signal": ["HOLD"] * n,
            "signal_raw": ["HOLD"] * n,
            "policy_active": True,
            "reference_close": [100.0] * n,
            "target_price": [100.1] * n,
            "feature_coverage": [1.0] * n,
            "minutes_to_close": np.arange(370, 370 - n, -1),
            "bundle_sha256": "x",
            "bundle_version": "v",
            "feature_warmup": 0,
            "bar_completed": True,
            "row_hash": np.arange(n, dtype="uint64"),
        }
    )
    closes = pd.Series([101.0], index=pd.DatetimeIndex([target]))
    return ledger, closes


def _robustness_report(*partials):
    summary = A.summarise(A.combine(list(partials)), holdout=2, cost_bps=30)
    block = summary["robustness"]
    json.dumps(block, allow_nan=False)
    return block


def test_robustness_naive_closes_use_ist():
    day = pd.Timestamp("2026-01-05", tz=A.IST)
    ledger, closes = _close_ledger("AAA", day, [0.62])
    ledger["signal"] = "BUY"
    part = A.symbol_partials(ledger, closes.tz_localize(None), holdout_sessions={"2026-01-05"})
    block = _robustness_report(part)
    assert block["close_label_coverage"]["holdout"]["overall_pct"] == 100
    assert block["by_horizon"]["close"]["gated"]["pooled"]["trades"] == 1


def test_robustness_coverage_valid_labels_and_legacy_pnl():
    days = pd.date_range("2026-01-05", periods=3, tz=A.IST)
    frames = [_close_ledger("AAA", day, [0.62] * n) for day, n in zip(days, [1, 2, 1])]
    ledger = pd.concat([frame for frame, _ in frames], ignore_index=True)
    ledger["signal"] = "BUY"
    ledger["signal_raw"] = "SELL"
    # Warm-up has a close. The last holdout session has only a 15:25 bar.
    closes = pd.concat([frames[0][1], frames[1][1]])
    closes.loc[days[-1] + pd.Timedelta(hours=15, minutes=25)] = 200.0
    part = A.symbol_partials(ledger, closes, holdout_sessions=days[1:].strftime("%Y-%m-%d"))
    summary = A.summarise(A.combine([part]), holdout=2, cost_bps=30)
    assert summary["pnl"]["gated"]["close"]["trades"] == 2
    np.testing.assert_allclose(summary["pnl"]["gated"]["close"]["net_bps_30"], 100 - 30)
    block = summary["robustness"]
    json.dumps(block, allow_nan=False)
    coverage = block["close_label_coverage"]
    assert coverage["all"]["overall_pct"] == 75
    assert coverage["holdout"] == {
        "close_rows": 3, "valid_close_rows": 2, "overall_pct": 200 / 3,
        "session_min_pct": 0, "session_median_pct": 50, "session_max_pct": 100,
        "zero_coverage_sessions": ["2026-01-07"], "zero_coverage_session_count": 1,
    }
    for variant, gross in (("gated", 100), ("raw", -100)):
        pooled = block["by_horizon"]["close"][variant]["pooled"]
        assert pooled["trades"] == 2
        for cost in (20, 30, 40):
            row = pooled["by_cost_bps"][str(cost)]
            np.testing.assert_allclose(row["net_bps_per_trade"], gross - cost)
            assert row["h1"]["n_sessions"] == 1
            assert row["h1"]["session_clustered_se"] is None
            assert row["h1"]["t_statistic"] is None and row["h1"]["lower_99_bps"] is None
            assert row["h2"]["sign_flip_p_value"] is None
            assert row["h2"]["net_bps_excluding_top_10_symbols"] is None
        share = pooled["gross_concentration"]
        assert all(value == (1.0 if gross > 0 else None) for value in share.values())


def test_entry_lag_next_available_bar_open_and_close_fallback():
    day = pd.Timestamp("2026-01-05", tz=A.IST)
    ledger, _ = _close_ledger("AAA", day, [0.62, 0.38])
    ledger["signal"] = ["BUY", "SELL"]
    ledger["signal_raw"] = ["HOLD", "SELL"]
    # 09:30 is missing. The second fill uses the 09:35 Close because its Open is unavailable.
    stamps = day + pd.to_timedelta([560, 565, 575, 930], unit="m")
    bars = pd.DataFrame({"Open": [90, 102, np.nan, 200], "Close": [100, 103, 104, 101]}, index=stamps)
    part = A.symbol_partials(ledger.iloc[::-1], bars["Close"], bars=bars, holdout_sessions={"2026-01-05"})
    report = _robustness_report(part)
    lag = report["entry_lag_1bar"]
    assert lag["entry_price_source"] == "mixed"
    assert set(lag["by_horizon"]) == {"close"}
    close = lag["by_horizon"]["close"]
    assert close["gated"]["pooled"]["entry_price_source_counts"] == {"Open": 1, "Close": 1}
    buy, sell = (101 / 102 - 1) * 1e4, (1 - 101 / 104) * 1e4
    for variant, accounting, n, gross in (
        ("gated", "non_overlapping", 1, buy), ("gated", "pooled", 2, (buy + sell) / 2),
        ("raw", "non_overlapping", 1, sell), ("raw", "pooled", 1, sell),
    ):
        block = close[variant][accounting]
        assert block["trades"] == n
        assert "gross_concentration" in block
        for cost in (20, 30, 40):
            stats = block["by_cost_bps"][str(cost)]
            assert stats["net_bps_per_trade"] == pytest.approx(gross - cost)
            assert stats["h1"]["n_sessions"] == 1
            assert set(stats["h2"]) == {"sign_flip_p_value", "net_bps_excluding_top_10_symbols"}
    assert report["by_side_and_price_tier"]["baseline"]["by_liquidity"] == "MISSING"


def test_entry_lag_invalid_first_fill_does_not_promote_later_signal():
    day = pd.Timestamp("2026-01-05", tz=A.IST)
    ledger, closes = _close_ledger("AAA", day, [0.62, 0.62])
    ledger["signal"] = "BUY"
    closes.loc[day + pd.Timedelta(minutes=565)] = 0
    closes.loc[day + pd.Timedelta(minutes=570)] = 100
    part = A.symbol_partials(ledger, closes.tz_localize(None), holdout_sessions={"2026-01-05"})
    lag = _robustness_report(part)["entry_lag_1bar"]
    assert lag["entry_price_source"] == "Close"
    gated = lag["by_horizon"]["close"]["gated"]
    assert gated["pooled"]["trades"] == 1
    assert gated["non_overlapping"]["trades"] == 0


def test_entry_lag_1525_and_missing_exit_abstain_without_crossing_sessions():
    days = pd.date_range("2026-01-05", periods=3, tz=A.IST)
    frames = [_close_ledger("AAA", day, [0.62]) for day in days]
    ledger = pd.concat([f for f, _ in frames], ignore_index=True).assign(signal="BUY", signal_raw="SELL")
    ledger.loc[0, "decision_ts"] = days[0] + pd.Timedelta(minutes=925)
    # The first session has only the exit left. The second has a fill but no exact exit.
    closes = pd.concat([frames[0][1], frames[2][1]])
    closes.loc[days[1] + pd.Timedelta(minutes=565)] = 102
    closes.loc[days[2] + pd.Timedelta(minutes=560)] = 105
    part = A.symbol_partials(ledger, closes, holdout_sessions=days.strftime("%Y-%m-%d"))
    report = _robustness_report(part)
    assert report["by_horizon"]["close"]["gated"]["pooled"]["trades"] == 2
    for methods in report["entry_lag_1bar"]["by_horizon"]["close"].values():
        assert all(block["trades"] == 0 for block in methods.values())


def test_side_reference_price_boundaries_and_prior_session_liquidity():
    day = pd.Timestamp("2026-01-06", tz=A.IST)
    parts = []
    for i, (side, ref) in enumerate([("BUY", 49), ("SELL", 50), ("SELL", 249), ("BUY", 250)]):
        ledger, _ = _close_ledger(f"SYN{i}", day, [0.62])
        ledger = ledger.assign(signal=side, reference_close=ref)
        stamps = day + pd.to_timedelta([-510, 560, 565, 930], unit="m")
        # Every lagged entry crosses into a different price tier. Current volumes reverse prior ranks.
        bars = pd.DataFrame({"Open": [ref, ref, 260 if ref < 250 else 40, ref],
                             "Close": [ref, ref, ref, ref * 1.01],
                             "Volume": [i + 1, 10 - i, 10 - i, 10 - i]}, index=stamps)
        parts.append(A.symbol_partials(ledger, bars["Close"], bars=bars, holdout_sessions={"2026-01-06"}))
    report = _robustness_report(*parts)
    assert report["entry_lag_1bar"]["entry_price_source"] == "Open"
    splits = report["by_side_and_price_tier"]
    for name in ("baseline", "entry_lag_1bar"):
        split = splits[name]
        assert {s: row["trades"] for s, row in split["by_side"].items()} == {"BUY": 2, "SELL": 2}
        assert {t: row["trades"] for t, row in split["by_price_tier"].items()} == {
            "lt_50": 1, "50_to_250": 2, "gte_250": 1,
        }
        assert split["by_liquidity"]["bottom_half"]["trades"] == 2
        assert split["by_liquidity"]["top_half"]["trades"] == 2
    for side, gross in (("BUY", 100), ("SELL", -100)):
        for cost in (30, 40):
            stats = splits["baseline"]["by_side"][side]["by_cost_bps"][str(cost)]
            assert stats["net_bps_per_trade"] == pytest.approx(gross - cost)
            assert stats["h1"]["fraction_positive"] == float(side == "BUY")
            assert stats["h1"]["lower_99_bps"] is None
    bottom = splits["entry_lag_1bar"]["by_liquidity"]["bottom_half"]
    assert bottom["by_cost_bps"]["30"]["net_bps_per_trade"] == pytest.approx(-1.01 / 260 * 5000 - 30)


def test_zero_coverage_sessions_are_sorted_holdout_dates_across_symbols():
    days = pd.date_range("2026-01-05", periods=4, tz=A.IST)
    parts = []
    for symbol in ("AAA", "BBB"):
        frames = [_close_ledger(symbol, day, [0.62]) for day in reversed(days)]
        ledger = pd.concat([f for f, _ in frames], ignore_index=True)
        closes = pd.concat([c for _, c in frames])
        closes.iloc[:] = np.nan
        if symbol == "BBB":
            closes.iloc[1] = 101
        parts.append(A.symbol_partials(ledger, closes, holdout_sessions=days[1:].strftime("%Y-%m-%d")))
    coverage = _robustness_report(*parts)["close_label_coverage"]
    assert coverage["holdout"]["zero_coverage_sessions"] == ["2026-01-06", "2026-01-08"]
    assert coverage["holdout"]["zero_coverage_session_count"] == 2
    assert "zero_coverage_sessions" not in coverage["all"]


def test_robustness_first_fired_signal_per_symbol_session_and_variant():
    day = pd.Timestamp("2026-01-05", tz=A.IST)
    parts = []
    for symbol in ("AAA", "BBB"):
        ledger, closes = _close_ledger(symbol, day, [0.62] * 3)
        ledger["signal"] = ["HOLD", "BUY", "SELL"]
        ledger["signal_raw"] = ["SELL", "BUY", "BUY"]
        parts.append(A.symbol_partials(ledger.iloc[::-1], closes, holdout_sessions={"2026-01-05"}))
    close = _robustness_report(*parts)["by_horizon"]["close"]
    for variant, count, gross in (("gated", 4, 100), ("raw", 6, -100)):
        assert close[variant]["pooled"]["trades"] == count
        first = close[variant]["non_overlapping"]
        assert first["trades"] == 2
        for cost in (20, 30, 40):
            np.testing.assert_allclose(first["by_cost_bps"][str(cost)]["net_bps_per_trade"], gross - cost)


def test_robustness_equal_session_weights_and_one_close_exit():
    days = pd.date_range("2026-01-05", periods=2, tz=A.IST)
    first, c1 = _close_ledger("AAA", days[0], [0.65, 0.65, 0.65])
    second, c2 = _close_ledger("AAA", days[1], [0.65])
    close = pd.concat([first, second], ignore_index=True)
    fixed = close.assign(is_close=False, k_steps=1, target_ts=close["decision_ts"] + pd.Timedelta(minutes=5))
    ledger = pd.concat([close, fixed], ignore_index=True).assign(signal="BUY", signal_raw="BUY")
    c2.iloc[0] = 99.0
    closes = pd.concat([c1, c2, pd.Series(105.0, index=fixed["target_ts"])])
    part = A.symbol_partials(ledger, closes, holdout_sessions=days.strftime("%Y-%m-%d"))
    block = _robustness_report(part)
    assert set(block["by_horizon"]) == {"close", "k1"}
    for variants in block["by_horizon"].values():
        for methods in variants.values():
            for method, gross in (("pooled", 50), ("non_overlapping", 0)):
                for cost in (20, 30, 40):
                    row = methods[method]["by_cost_bps"][str(cost)]
                    np.testing.assert_allclose(row["net_bps_per_trade"], gross - cost)
                    h1 = row["h1"]
                    assert h1["n_sessions"] == 2
                    np.testing.assert_allclose(h1["mean_net_bps"], -cost)
                    np.testing.assert_allclose(h1["median_net_bps"], -cost)
                    np.testing.assert_allclose(h1["session_clustered_se"], 100)
                    np.testing.assert_allclose(h1["t_statistic"], -cost / 100)
                    # Student-t with one degree of freedom is a standard Cauchy.
                    np.testing.assert_allclose(h1["lower_99_bps"], -cost - 100 * np.tan(0.49 * np.pi))
                    assert h1["fraction_positive"] == 0.5
                    assert 0.72 < row["h2"]["sign_flip_p_value"] < 0.78
    assert block == _robustness_report(part)


def test_robustness_single_symbol_dominance_and_exclusion():
    day = pd.Timestamp("2026-01-05", tz=A.IST)
    parts = []
    for i in range(11):
        ledger, closes = _close_ledger(f"SYN{i:02d}", day, [0.61])
        ledger["signal"] = "BUY"
        closes.iloc[0] = 110.0 if i == 0 else 100.1
        parts.append(A.symbol_partials(ledger, closes, holdout_sessions={"2026-01-05"}))
    pooled = _robustness_report(*parts)["by_horizon"]["close"]["gated"]["pooled"]
    shares = pooled["gross_concentration"]
    np.testing.assert_allclose(shares["top_10_symbols_share"], 1090 / 1100)
    np.testing.assert_allclose(shares["top_1_pct_symbol_sessions_share"], 1000 / 1100)
    np.testing.assert_allclose(pooled["by_cost_bps"]["30"]["h2"]["net_bps_excluding_top_10_symbols"], -20)


def test_robustness_no_trades_invalid_prices_and_zero_variance():
    days = pd.date_range("2026-01-05", periods=2, tz=A.IST)
    first, c1 = _close_ledger("AAA", days[0], [0.62])
    second, c2 = _close_ledger("AAA", days[1], [0.62])
    ledger = pd.concat([first, second], ignore_index=True).assign(signal_raw="BUY")
    closes = pd.concat([c1, c2])
    sessions = days.strftime("%Y-%m-%d")
    part = A.symbol_partials(ledger, closes, holdout_sessions=sessions)
    close = _robustness_report(part)["by_horizon"]["close"]
    raw = close["raw"]["pooled"]["by_cost_bps"]["20"]
    assert raw["h1"]["n_sessions"] == 2
    assert raw["h1"]["session_clustered_se"] is None
    assert raw["h1"]["t_statistic"] is None and raw["h1"]["lower_99_bps"] is None
    assert 0.22 < raw["h2"]["sign_flip_p_value"] < 0.28
    closes.iloc[:] = [0, np.inf]
    invalid = _robustness_report(A.symbol_partials(ledger, closes, holdout_sessions=sessions))
    assert invalid["close_label_coverage"]["holdout"]["overall_pct"] == 0
    for variant in (close["gated"], invalid["by_horizon"]["close"]["raw"]):
        for result in variant.values():
            assert result["trades"] == 0
            assert all(value is None for value in result["gross_concentration"].values())
            for row in result["by_cost_bps"].values():
                assert row["net_bps_per_trade"] is None
                assert row["h1"]["n_sessions"] == 0
                assert all(value is None for key, value in row["h1"].items() if key != "n_sessions")
                assert all(value is None for value in row["h2"].values())


def test_universe_splits_stable_and_late_listed_symbols():
    """Late-listed names stay in the report but not in the stable sensitivity split."""
    day = pd.Timestamp("2026-01-05", tz="Asia/Kolkata")
    stamp = day.strftime("%Y-%m-%d")
    a, ca = _close_ledger("AAA", day, [0.62, 0.62])
    b, cb = _close_ledger("BBB", day, [0.62, 0.62])
    for frame in (a, b):
        frame["signal"] = "BUY"
        frame["signal_raw"] = "BUY"

    pa = A.symbol_partials(a, ca, holdout_sessions={stamp}, stable=True)
    pb = A.symbol_partials(b, cb, holdout_sessions={stamp}, stable=False)
    assert pa["equity"]["stable"].all()
    assert not pb["equity"]["stable"].any()
    assert any(r["split"] == "holdout_stable" for r in pa["stats"])
    assert not any(r["split"] == "holdout_stable" for r in pb["stats"])

    combined = A.combine([pa, pb])
    summary = A.summarise(combined, holdout=1, cost_bps=30.0, window_first=stamp)

    assert summary["universe"]["symbols"] == 2
    assert summary["universe"]["stable_symbols"] == 1
    assert summary["universe"]["late_listed_symbols"] == ["BBB"]
    assert summary["universe"]["holdout_close_rows_stable_share"] == pytest.approx(0.5)
    assert summary["by_horizon"]["close"]["holdout_stable_rows"] == 2
    assert summary["pnl"]["gated"]["close"]["trades"] == 4
    assert summary["pnl_stable"]["gated"]["close"]["trades"] == 2


def test_decision_level_aggregates_use_the_holdout_only():
    """P&L, flips and lead time must not include sessions the frozen bundle trained on."""
    day1 = pd.Timestamp("2026-01-05", tz="Asia/Kolkata")
    day2 = pd.Timestamp("2026-01-06", tz="Asia/Kolkata")
    first, first_closes = _close_ledger("AAA", day1, [0.62, 0.62])
    second, second_closes = _close_ledger("AAA", day2, [0.62, 0.62])
    for frame in (first, second):
        frame["signal"] = "BUY"
        frame["signal_raw"] = "BUY"
    ledger = pd.concat([first, second], ignore_index=True)
    closes = pd.concat([first_closes, second_closes])

    part = A.symbol_partials(
        ledger, closes, holdout_sessions={day2.strftime("%Y-%m-%d")}
    )

    equity = part["equity"]
    assert set(equity["session"]) == {day2.strftime("%Y-%m-%d")}
    gated = equity[equity["variant"] == "gated"]
    assert int(gated["trades"].sum()) == 2
    assert part["flips"]["transitions"].iloc[0] == 1  # only the holdout adjacent pair
    assert set(part["lead"]["session"]) == {day2.strftime("%Y-%m-%d")}
    assert part["quality"]["rows"] == 4  # quality still covers the whole window


def test_flip_summary_weights_symbols_instead_of_taking_the_first():
    """A 3-slot symbol must not outweigh a 2-slot one just because it sorted first."""
    day = pd.Timestamp("2026-01-05", tz="Asia/Kolkata")
    session = {day.strftime("%Y-%m-%d")}
    a_ledger, a_closes = _close_ledger("AAA", day, [0.55, 0.60, 0.62])   # |delta_p| = .05, .02 ; no sign flip
    b_ledger, b_closes = _close_ledger("BBB", day, [0.45, 0.55])         # |delta_p| = .10       ; one sign flip

    combined = A.combine([
        A.symbol_partials(a_ledger, a_closes, holdout_sessions=session),
        A.symbol_partials(b_ledger, b_closes, holdout_sessions=session),
    ])
    summary = A.summarise(combined, holdout=1, cost_bps=30)

    close = summary["flip"]["close"]["gated"]
    assert close["transitions"] == 3                     # 2 pairs from AAA + 1 from BBB
    assert close["direction_flip_rate"] == pytest.approx(1 / 3)
    assert close["mean_abs_delta_p"] == pytest.approx((0.05 + 0.02 + 0.10) / 3)


def test_full_report_on_synthetic_ledger(tmp_path):
    bars, market = make_synth(n_sessions=60, n_symbols=3, seed=17)
    drive = tmp_path / "drive"
    info = write_local_drive(drive, bars, market)
    work = tmp_path / "work"
    bundle = tmp_path / "candidate_bundle.joblib"
    train_tiny_horizon_bundle(bars, market, bundle)

    hydrate(work, drive_root=drive, sessions=60)
    RP.replay(work, bundle, sessions=60)
    result = A.analyse(work, holdout_sessions=12, cost_bps=30.0)

    out = Path(result["out_dir"])
    for name in ("summary.json", "verdict.json", "calibration.parquet", "flip_matrix.parquet",
                 "lead_time.parquet", "equity.parquet"):
        assert (out / name).is_file(), name

    summary = json.loads((out / "summary.json").read_text())
    verdict = json.loads((out / "verdict.json").read_text())
    assert summary["sessions"]["count"] == info["sessions"]
    assert summary["symbols"]["analysed"] == len(info["symbols"])
    assert summary["quality"]["rows"] > 0 and summary["quality"]["labelled"] > 0
    close = summary["by_horizon"]["close"]
    assert np.isfinite(close["holdout_auc"])
    assert 0.0 <= close["holdout_auc"] <= 1.0
    assert summary["pnl"]  # at least one signal variant produced trades
    assert summary["robustness"]["exit_time_ist"] == "15:30"
    lag = summary["robustness"]["entry_lag_1bar"]
    assert lag["entry_price_source"] == "Open"
    assert lag["by_horizon"]["close"]["raw"]["pooled"]["trades"] > 0
    assert summary["robustness"]["close_label_coverage"]["holdout"]["zero_coverage_sessions"] == []
    json.dumps(summary["robustness"], allow_nan=False)
    assert verdict["verdict"] in {"PASS", "FAIL"}
    assert set(verdict["checks"]) == {
        "holdout_rows_sufficient", "auc_close_above_chance",
        "net_positive_after_40bps", "flip_rate_close_within_budget", "coverage_ok",
    }
    assert (out / "flip_matrix.parquet").stat().st_size > 0

def test_missing_close_exclusions_survive_empty_holdout(tmp_path):
    day = pd.Timestamp("2026-12-03", tz="Asia/Kolkata")
    ledger, closes = _close_ledger("A", day, [.55, .56])
    partial = A.symbol_partials(ledger, closes, holdout_sessions=["2026-12-04"])
    assert partial["lead"].empty and partial["equity"].empty
    assert partial["quality"]["labelled"] == 2

    dates = pd.bdate_range("2026-12-04", "2026-12-11").strftime("%Y-%m-%d").tolist()
    archive = tmp_path / "symbol=A"
    archive.mkdir()
    frames = [pd.date_range(day + pd.Timedelta(minutes=560), periods=75, freq="5min")]
    for date in dates:
        frames.append(pd.date_range(date + " 09:20", periods=74, freq="5min", tz="Asia/Kolkata"))
    bars = pd.DataFrame(dict(Open=100., High=102., Low=99., Close=101., Volume=10.),
                        index=frames[0].append(frames[1:]))
    path = archive / "A.parquet"
    bars.to_parquet(path)
    from backtest_5m_hydrate import audit_symbol

    audit = audit_symbol(path, 500, 68)
    assert audit["session_dates"] == ["2026-12-03"]
    assert audit["partial_sessions_excluded"] == dates
    hydration = {"archive_root": str(tmp_path), "session_dates": audit["session_dates"],
                 "partial_sessions_excluded": dates + ["2026-12-02", "2026-12-03"]}
    (tmp_path / "hydration.json").write_text(json.dumps(hydration))
    (tmp_path / "ledger.json").write_text("{}")
    (tmp_path / "ledger").mkdir()
    ledger.to_parquet(tmp_path / "ledger" / "symbol=A.parquet")
    result = A.analyse(tmp_path, holdout_sessions=1)
    coverage = result["summary"]["robustness"]["close_label_coverage"]["holdout"]
    assert coverage["zero_coverage_sessions"] == coverage["excluded_missing_close_sessions"] == dates
    assert coverage["zero_coverage_session_count"] == 6
    assert coverage["close_rows"] == coverage["valid_close_rows"] == 2
