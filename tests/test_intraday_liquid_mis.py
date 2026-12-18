import json

import numpy as np
import pandas as pd
import pytest

import intraday_liquid_mis as M
import retrain_to_close_job as R
import train_intraday_liquid_mis as job


def bars(days):
    frames = []
    for i, day in enumerate(days):
        idx = pd.date_range(day + pd.Timedelta(hours=9, minutes=20), periods=74, freq="5min")
        # Deliberately omit every 15:30 row. Use distinct Open and Close prices.
        values = 200 + 3 * np.sin(np.arange(len(idx)) / 2 + i)
        frames.append(pd.DataFrame({"Open": values, "Close": values + .12, "High": values + .25,
                                    "Low": values - .25, "Volume": 100_000.}, index=idx))
    return pd.concat(frames)


def test_pit_liquidity_tamper_and_surveillance():
    days = pd.bdate_range("2026-03-02", periods=23, tz=job.P.IST)
    x = bars(days)
    market = x.Close.groupby(x.index.normalize()).last()
    metadata = pd.DataFrame({"is_mis_eligible": True, "is_asm": days == days[-1]}, index=days)

    def build():
        return M.symbol_features(x, None, market, None, metadata, has_roster=True, min_price=100, min_adtv_cr=25)

    original = build()
    target = days[20]
    first = original.loc[original.index.normalize() == target]
    assert first.liquid_mis_ok.all() and not original.loc[original.index < target, "liquid_mis_ok"].any()
    assert not original.loc[original.index.normalize() == days[-1], "liquid_mis_ok"].any()
    expected = (x.Close * x.Volume).loc[x.index < target].sum() / 20
    assert first.adtv_20d_inr.iloc[0] == pytest.approx(expected)
    x.loc[x.index.normalize() == target, M.FIELDS] *= .1
    x.loc[x.index.normalize() == target, "Volume"] = 0
    changed = build()
    pd.testing.assert_series_equal(first.liquid_mis_ok, changed.loc[first.index, "liquid_mis_ok"])
    assert not changed.loc[changed.index.normalize() == days[21], "liquid_mis_ok"].any()


def test_exact_execution_cutoff_fallback_and_no_1530_dependency():
    days = pd.date_range("2026-12-07", periods=2, tz=job.P.IST)
    x = bars(days)
    now = days[0] + pd.Timedelta(hours=14, minutes=20)
    cutoff = days[0] + pd.Timedelta(hours=14, minutes=45)
    exit_open = days[0] + pd.Timedelta(hours=15, minutes=10)
    ts = pd.DatetimeIndex([now, cutoff, cutoff + M.BAR])

    def label(data):
        return M.execution_labels(data, ts, x.Close, np.ones(3))

    out = label(x)
    entry = x.at[now + M.BAR, "Open"]
    assert out.at[now, "entry_open"] == entry
    assert out.at[now, "raw_session_exit"] == pytest.approx(x.at[exit_open + M.BAR, "Open"] / entry - 1)
    for k in (1, 3, 6):
        assert out.at[now, f"raw_k{k}"] == pytest.approx(x.at[now + (1 + k) * M.BAR, "Open"] / entry - 1)
    assert out.at[now, "excess_k3"] == pytest.approx(out.at[now, "raw_k3"] - (x.Close[now + 3*M.BAR]/x.Close[now] - 1))
    assert out.loc[cutoff:, out.columns.str.startswith("raw_")].isna().all().all()
    fallback = label(x.drop(exit_open + M.BAR))
    assert fallback.at[now, "exit_fallback"] and fallback.at[now, "session_exit_ts"] == exit_open - M.BAR
    assert fallback.at[now, "raw_session_exit"] == pytest.approx(x.Open[exit_open] / entry - 1)
    assert np.isnan(label(x.drop([exit_open, exit_open + M.BAR])).at[now, "raw_session_exit"])
    assert np.isnan(label(x.drop(now + M.BAR)).at[now, "raw_k3"])
    x.at[now + M.BAR, "Open"] = 0
    assert np.isnan(label(x).at[now, "raw_session_exit"])


def test_ranks_exclude_illiquid_and_future_and_require_five_valid_peers():
    ts = pd.date_range("2026-05-07 11:00", periods=2, freq="5min", tz=job.P.IST)
    table = pd.DataFrame({"decision_ts": ts.repeat(6), "liquid_mis_ok": ([True]*5 + [False])*2})
    for col in M.RANK_INPUTS:
        table[col] = list(range(6))*2
    M.add_ranks(table)
    np.testing.assert_allclose(table.loc[:4, M.RANKS[0]], [.2, .4, .6, .8, 1])
    assert table.loc[5, M.RANKS].isna().all()
    before = table.loc[:4, M.RANKS].copy()
    table.loc[5:, M.RANK_INPUTS] = -9999
    M.add_ranks(table)
    pd.testing.assert_frame_equal(before, table.loc[:4, M.RANKS])
    table.loc[0, "liquid_mis_ok"] = False
    M.add_ranks(table)
    assert table.loc[:5, M.RANKS].isna().all().all()


def test_symmetric_hurdles_weights_and_probability_ties():
    yb, ys = M.hurdle_labels(np.array([-.004, -.0035, 0, .0035, .004]), 35)
    assert yb.tolist() == [False, False, False, False, True]
    assert ys.tolist() == [True, False, False, False, False]
    train = pd.DataFrame({"atr12b_pct": [.001, .02, .01], "log_rupee_vol": [10, 10, 100]})
    w, median = M.sample_weights(train, np.array([0, .04, .5]), np.array([0, 120, 120]))
    assert median == 10
    np.testing.assert_allclose(w, [.1, 2., 5.])
    buy = np.array([.6, .4, .6, .4, .55])
    sell = np.array([.4, .6, .6, .4, .56])
    assert M.signals(buy, sell, .5, .5).tolist() == [1, -1, 0, 0, -1]


def test_fail_closed_liquid_cliff():
    assert M.liquid_verdict({}, {}, {}, "liquid_mis")["verdict"] == "FAIL"
    m = dict(net_bps_35=13.7, session_clustered_t_stat=1.4, lower_99_bps=-2.5,
             by_side={s: {"trades": 101, "net_bps_35": 10} for s in ("BUY", "SELL")},
             top_10_symbols_share=.1, missing_outcomes=0, illiquid_net_bps=110)
    c = dict(total_rows=200, valid_exit_rows=199, zero_coverage_session_count=0)
    assert M.liquid_verdict(m, c, {"ok": True}, "liquid_mis")["verdict"] == "FAIL"
    m.update(net_bps_35=20, session_clustered_t_stat=2.5, lower_99_bps=1.)
    assert M.liquid_verdict(m, c, {"ok": True}, "liquid_mis")["verdict"] == "PASS"
    assert M.liquid_verdict(m, c, {"ok": True}, "all")["verdict"] == "FAIL"
    assert M.liquid_verdict(m, c, {}, "liquid_mis")["verdict"] == "FAIL"
    c["zero_coverage_session_count"] = 1
    assert M.liquid_verdict(m, c, {"ok": True}, "liquid_mis")["verdict"] == "FAIL"


def test_positions_across_bars_and_unknown_exit():
    ts = pd.date_range("2026-05-07 10:00", periods=4, freq="5min", tz=job.P.IST)
    rows = pd.DataFrame({"decision_ts": ts.repeat(3), "symbol": ["X", "Y", "Z"]*4,
                         "side": 1, "edge": [.8, .9, .7]*4, "entry_open": 100., "realized": .01})
    rows.loc[1, "realized"] = np.nan
    chosen = M.allocate(rows, 3, 910, 2)
    assert list(chosen.index) == [1, 0, 10, 9]
    assert M.trade_metrics(chosen)["missing_outcomes"] == 1


@pytest.mark.parametrize("mode", ["fixed", "validation"])
def test_candidate_cli_on_native_archive(tmp_path, mode):
    days = pd.bdate_range("2026-02-02", periods=38, tz=job.P.IST)
    x = bars(days)
    base = tmp_path / R.ARCHIVE_REL
    path = base / "symbol=ABC/ABC.parquet"
    path.parent.mkdir(parents=True)
    x.to_parquet(path)
    market = base / f"symbol={R.NIFTY_SYMBOL}" / R.NIFTY_FILES[0]
    market.parent.mkdir()
    x.Close.rename_axis("Timestamp").reset_index().to_parquet(market)
    fno_path = tmp_path / R.FNO_REL / R.FNO_FILES[0]
    fno_path.parent.mkdir(parents=True)
    pd.DataFrame({"date": days, "symbol": "ABC", "pcr": 1.3}).to_parquet(fno_path)
    params = job.parse_args(["--drive-root", str(tmp_path), "--holdout-start", str(days[-2].date()),
                             "--holdout-end", str(days[-1].date()), "--holdout-sessions", "2",
                             "--calibration-sessions", "4", "--threshold-mode", mode,
                             "--threshold-validation-sessions", "5"])
    output = job.run(params)
    summary = json.loads((output / "summary.json").read_text())
    assert summary["mis_roster_source"] == "pit_liquidity_and_fno_available"
    assert summary["leakage"]["ok"] and summary["exit_label_coverage"]["zero_coverage_session_count"] == 0
    assert summary["post_filter_fno_coverage"]["fno_pcr"] == 1
    probabilities = summary["horizons"]["session_exit"]["probability_diagnostics"]
    assert probabilities["calibration"]["rows"] > 0
    assert probabilities["holdout"]["rows"] == summary["exit_label_coverage"]["total_rows"]
    assert probabilities["holdout"]["buy_actions_after_side_comparison"] >= 0
    if mode == "validation":
        splits = summary["leakage"]
        assert splits["train_end"] < splits["calibration_start"]
        assert splits["calibration_end"] < splits["threshold_validation_start"]
        assert splits["threshold_validation_end"] < splits["holdout_start"]
        assert probabilities["validation"]["rows"] > 0
        assert probabilities["threshold_selection"]["status"] == "no_qualified_pair"
        assert probabilities["buy_threshold"] is None and probabilities["sell_threshold"] is None
        assert summary["horizons"]["session_exit"]["trades"] == 0
        assert summary["horizons"]["k1"]["probability_diagnostics"]["threshold_selection"]["mode"] == "fixed"
    else:
        assert probabilities["buy_threshold"] == probabilities["sell_threshold"] == .50
    assert summary["verdict"] == "FAIL"  # only one symbol
    models = job.joblib.load(output / "candidate.joblib")
    assert "log_price" not in models["features"] and set(models["horizons"]) == set(M.HORIZONS)
    assert models["horizons"]["session_exit"]["architecture"] == "decomposed_move_dir"
    assert "MOVE" in models["horizons"]["session_exit"]
    assert all((output / f"trades_{h}.parquet").is_file() for h in M.HORIZONS)


def test_tick_tiers_and_effective_roster(tmp_path):
    days = pd.date_range("2026-12-07", periods=1, tz=job.P.IST)
    x = bars(days).iloc[:6].copy()
    closes = np.array([250., 1000., 5000., 10000., 20000., 20001.])
    x[M.FIELDS] = np.tile(closes[:, None], (1, 4))
    roster = tmp_path / "members.csv"
    pd.DataFrame({"session": ["2026-12-07"], "symbol": ["abc"], "is_nifty200": [True],
                  "is_gsm": [False]}).to_csv(roster, index=False)
    frames, _, has_roster = job.load_metadata(tmp_path, roster)
    assert has_roster and frames["ABC"].at[days[0], "is_mis_eligible"]
    feat = M.symbol_features(x, None, pd.Series(dtype=float, index=days[:0]), None, frames["ABC"],
                             has_roster=True, min_adtv_cr=25, min_price=100)
    np.testing.assert_allclose(feat.tick_to_price_bps, np.array([.01, .05, .1, .5, 1., 5.]) / closes * 1e4)
    assert not feat.liquid_mis_ok.any()


def test_validation_selects_separate_profitable_thresholds(tmp_path):
    params = job.parse_args(["--drive-root", str(tmp_path), "--threshold-min-trades-per-side", "2"])
    sessions = pd.bdate_range("2026-03-02 11:00", periods=12, tz=job.P.IST)
    buy = np.r_[np.linspace(.31, .46, 6), np.full(6, .10)]
    sell = np.r_[np.full(6, .10), np.linspace(.21, .36, 6)]
    validation = pd.DataFrame({
        "decision_ts": sessions, "symbol": "ABC", "entry_open": 100.,
        "realized": [-.01, -.01, -.01, -.01, .01, .01, .01, .01, .01, .01, -.01, -.01],
    })
    buy_cutoff, sell_cutoff, report = job.select_thresholds(validation, buy, sell, params, "session_exit")
    assert .40 < buy_cutoff <= .43
    assert .30 < sell_cutoff <= .33
    assert report["status"] == "selected"
    assert report["selected"]["net_bps_35"] == 65
    assert report["selected"]["by_side"]["BUY"]["trades"] == 2
    assert report["selected"]["by_side"]["SELL"]["trades"] == 2

    validation["realized"] = 0.
    buy_cutoff, sell_cutoff, report = job.select_thresholds(validation, buy, sell, params, "session_exit")
    assert np.isinf(buy_cutoff) and np.isinf(sell_cutoff)
    assert report["status"] == "no_qualified_pair"
    assert report["best_with_minimum_trades"]["net_bps_35"] == -35


def test_min_margin_and_sorted_allocate_equivalence():
    buy = np.array([.45, .42, .15, .55])
    sell = np.array([.44, .15, .42, .46])
    assert M.signals(buy, sell, .40, .40, min_margin=0.0).tolist() == [1, 1, -1, 1]
    assert M.signals(buy, sell, .40, .40, min_margin=0.10).tolist() == [0, 1, -1, 0]

    ts = pd.date_range("2026-05-07 09:20", periods=4, freq="5min", tz=job.P.IST)
    rows = pd.DataFrame({
        "decision_ts": ts.repeat(3),
        "symbol": ["B", "A", "C"] * 4,
        "side": [1, 1, -1, 1, 0, -1, 1, -1, 1, -1, 1, 1],
        "edge": [.01, .27, .27, .12, .50, .15, .30, .20, .10, .05, .25, .18],
        "entry_open": 100.,
        "realized": .01,
    })
    unsorted_res = M.allocate(rows, None, 910, 2, sorted_candidates=False)
    pre_sorted = rows.sort_values(["decision_ts", "edge", "symbol"], ascending=[True, False, True])
    sorted_res = M.allocate(pre_sorted, None, 910, 2, sorted_candidates=True)
    pd.testing.assert_frame_equal(unsorted_res, sorted_res)
    # Top conviction (A, C at 09:20 with edge=0.27) wins over low-margin tie (B with edge=0.01).
    assert list(unsorted_res["symbol"]) == ["A", "C"]


def test_early_session_training_and_balanced_platt_fail_closed(tmp_path):
    days = pd.bdate_range("2026-02-02", periods=18, tz=job.P.IST)
    # Inverted probabilities must fail closed to 0.50 so BUY and SELL tie and emit HOLD.
    inverted = job.fit_balanced_platt(np.array([.8, .9, .2, .1]), np.array([0, 0, 1, 1]))
    assert inverted["slope"] < 0
    calibrated = job.P.calibrate(np.array([.1, .5, .9]), inverted)
    np.testing.assert_allclose(calibrated, [.5, .5, .5])

    # Build a synthetic panel where ONLY pos < 12 (atr12b_pct is NaN) exists in training.
    rows = []
    for day in days:
        for b in range(10):
            stamp = day + pd.Timedelta(hours=9, minutes=20 + 5 * b)
            sig = 0.0 if b < 4 else (1.0 if b % 2 == 0 else -1.0)
            rows.append({
                "decision_ts": stamp,
                "symbol": "ABC",
                "entry_open": 100.0,
                "session_exit_ts": day + pd.Timedelta(hours=15, minutes=10),
                "atr12b_pct": np.nan,
                "range_pct": 0.004,
                "log_rupee_vol": 15.0,
                "raw_session_exit": 0.01 * sig,
                "excess_session_exit": 0.01 * sig,
                **{f: (sig if f in ("bar_pressure", "vwap_ratio") else 0.0) for f in M.FEATURES},
            })
    table = pd.DataFrame(rows)
    day_norm = table["decision_ts"].dt.normalize()
    train_mask = day_norm < days[14]
    cal_mask = day_norm.isin(days[14:17])
    hold_mask = day_norm == days[17]
    dates = pd.DatetimeIndex(day_norm.unique()).sort_values().get_indexer(day_norm)
    args = job.parse_args(["--drive-root", str(tmp_path), "--threshold-mode", "fixed"])
    fitted, selected, diag, reason = job.fit_horizon(
        table, M.FEATURES, args, "session_exit", train_mask, cal_mask, cal_mask, hold_mask, dates
    )
    assert reason is None and fitted is not None and len(selected) > 0, diag
