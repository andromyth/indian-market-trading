import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import features_5m as F
import intraday_liquid_mis as M
from scripts import intraday_signal_discovery as D


def _session_bars(days, *, volume=1_000_000.0, seed=7, post_cutoff_jump=False):
    rng = np.random.default_rng(seed)
    frames = []
    for i, day in enumerate(days):
        idx = pd.date_range(day + pd.Timedelta(hours=9, minutes=20), periods=75, freq="5min")
        c = 100.0 + i * 0.3 + np.cumsum(rng.normal(0.0, 0.15, len(idx)))
        if post_cutoff_jump:
            c = c * 3.0
        o = c + rng.normal(0.0, 0.05, len(idx))
        h = np.maximum(o, c) + 0.25
        l = np.minimum(o, c) - 0.25
        frames.append(pd.DataFrame({"Open": o, "High": h, "Low": l, "Close": c,
                                    "Volume": volume}, index=idx))
    out = pd.concat(frames).sort_index()
    out.index.name = "Datetime"
    return out


def _empty_meta():
    return pd.DataFrame(columns=["is_mis_eligible", *M.SURVEILLANCE])


def _build_base_candidate(x, *, sector=None, with_market=True):
    if with_market:
        mkt_close = pd.DataFrame({"Close": x.Close * 0.99 + 0.5}, index=x.index)
        mf = F.market_features_5m(mkt_close)
        mclose = mkt_close.Close.groupby(mkt_close.index.normalize()).last()
    else:
        mf, mclose = None, x.Close.groupby(x.index.normalize()).last()
    base = M.symbol_features(x, mf, mclose, None, _empty_meta(),
                             has_roster=False, min_adtv_cr=25.0, min_price=100.0)
    cand = D.candidate_features(x, base, sector)
    return base, cand


def test_candidate_features_prefix_invariance_all_18():
    days = pd.bdate_range("2025-01-01", periods=25, tz="Asia/Kolkata").normalize()
    x = _session_bars(days, volume=1_000_000.0, seed=11)
    sector = pd.DataFrame({"Close": x.Close * 0.8 + 1.0}, index=x.index)
    base, cand = _build_base_candidate(x, sector=sector)
    assert list(cand.columns) == D.CANDIDATE_FEATURES
    # Three prefixes on late sessions with at least 21 completed prior sessions.
    stamps = [days[21] + pd.Timedelta(hours=10, minutes=20),
              days[22] + pd.Timedelta(hours=11, minutes=30),
              days[24] + pd.Timedelta(hours=14, minutes=20)]
    for stamp in stamps:
        assert stamp in base.index
        px = x.loc[:stamp]
        pmkt = pd.DataFrame({"Close": px.Close * 0.99 + 0.5}, index=px.index)
        pmf = F.market_features_5m(pmkt)
        pmclose = pmkt.Close.groupby(pmkt.index.normalize()).last()
        pbase = M.symbol_features(px, pmf, pmclose, None, _empty_meta(),
                                  has_roster=False, min_adtv_cr=25.0, min_price=100.0)
        pcand = D.candidate_features(px, pbase, sector.loc[:stamp])
        full = cand.loc[stamp].to_numpy(dtype=float)
        pref = pcand.loc[stamp].to_numpy(dtype=float)
        np.testing.assert_allclose(full, pref, rtol=1e-6, atol=1e-8, equal_nan=True)
        # Ensure the test actually exercises every new feature (not all NaN).
        assert np.isfinite(full).all(), (
            "candidate feature NaN at prefix check: "
            + str([c for c, v in zip(D.CANDIDATE_FEATURES, full) if not np.isfinite(v)])
        )
        # PR4 base feature columns also satisfy prefix invariance under the same check.
        cols = [c for c in D.PR4_BASE_COLS if c not in ("fno_available",)]
        np.testing.assert_allclose(
            base.loc[stamp, cols].to_numpy(dtype=float),
            pbase.loc[stamp, cols].to_numpy(dtype=float),
            rtol=1e-6, atol=1e-8, equal_nan=True,
        )


def test_target_timing_zero_lookahead_cutoff_fallback_and_modes():
    day = pd.Timestamp("2025-03-03", tz="Asia/Kolkata")
    x = _session_bars([day.normalize()], volume=1_000_000.0, seed=3)
    # Distinct Open values so every fill can be identified exactly.
    x["Open"] = 100.0 + np.arange(len(x)) * 0.01
    now = day + pd.Timedelta(hours=10, minutes=0)
    late_ok = day + pd.Timedelta(hours=14, minutes=40)
    cutoff = day + pd.Timedelta(hours=14, minutes=45)
    decisions = pd.DatetimeIndex([now, late_ok, cutoff])
    benchmark = pd.DataFrame({"Close": x.Close.to_numpy() * 1.07}, index=x.index)
    sector = x.copy()

    labels = D.make_targets(x, decisions, benchmark, sector)
    entry = x.loc[now + D.BAR, "Open"]
    assert labels.at[now, "entry_open"] == pytest.approx(entry)
    # 15m = k3: exit Open is bar stamped now + 4 bars (wall time now + 3 bars).
    assert labels.at[now, "raw_15m"] == pytest.approx(x.loc[now + 4 * D.BAR, "Open"] / entry - 1.0)
    # 120m = k24: exit Open is bar stamped now + 25 bars.
    assert labels.at[now, "raw_120m"] == pytest.approx(x.loc[now + 25 * D.BAR, "Open"] / entry - 1.0)
    # session exit wall time 15:10 -> Open of the 15:15 close-stamped bar.
    exit_bar_stamp = day + pd.Timedelta(hours=15, minutes=15)
    assert labels.at[now, "raw_session_exit"] == pytest.approx(x.loc[exit_bar_stamp, "Open"] / entry - 1.0)
    # Close-only benchmark uses Close at decision stamp and exit wall stamp.
    end_15 = now + 3 * D.BAR
    expected_mkt = benchmark.loc[end_15, "Close"] / benchmark.loc[now, "Close"] - 1.0
    assert labels.at[now, "mkt_ret_15m"] == pytest.approx(expected_mkt)
    # Sector with OHLCV uses shifted Open at entry and exit.
    assert labels.at[now, "sector_ret_15m"] == pytest.approx(labels.at[now, "raw_15m"])

    # Exact 14:45 cutoff and later decisions have no labels.
    assert labels.at[cutoff, "entry_open"] != labels.at[cutoff, "entry_open"]  # NaN
    assert labels.at[cutoff, "raw_15m"] != labels.at[cutoff, "raw_15m"]
    # 14:40 decision: 30m fits exactly at 15:10; 60m does not fit in session.
    e2 = x.loc[late_ok + D.BAR, "Open"]
    assert labels.at[late_ok, "raw_30m"] == pytest.approx(x.loc[exit_bar_stamp, "Open"] / e2 - 1.0)
    assert np.isnan(labels.at[late_ok, "raw_60m"])
    assert labels.at[late_ok, "raw_session_exit"] == pytest.approx(x.loc[exit_bar_stamp, "Open"] / e2 - 1.0)

    # Missing 15:10 exit bar (15:15 close stamp) falls back to 15:05 wall open (15:10 bar).
    no_exit = x.drop(exit_bar_stamp)
    fb = D.make_targets(no_exit, pd.DatetimeIndex([now]), benchmark, sector)
    assert bool(fb.at[now, "exit_fallback"]) is True
    assert fb.at[now, "raw_session_exit"] == pytest.approx(x.loc[day + pd.Timedelta(hours=15, minutes=10), "Open"] / entry - 1.0)
    assert fb.at[now, "session_exit_ts"] == day + pd.Timedelta(hours=15, minutes=5)
    no_exit2 = no_exit.drop(day + pd.Timedelta(hours=15, minutes=10))
    fb2 = D.make_targets(no_exit2, pd.DatetimeIndex([now]), benchmark, sector)
    assert np.isnan(fb2.at[now, "raw_session_exit"])

    # Close-only benchmark WITH an all-NaN Open column (like nifty50_5m_merged_close_only.parquet)
    # must fall back to Close rather than producing all-NaN mkt_ret_*.
    bench_all_nan_open = benchmark.copy()
    bench_all_nan_open["Open"] = np.nan
    nan_open_labels = D.make_targets(x, pd.DatetimeIndex([now]), bench_all_nan_open, sector)
    assert nan_open_labels.at[now, "mkt_ret_15m"] == pytest.approx(expected_mkt)

    # Changing rows after the exit bar must not change the earlier 15m target.
    perturbed = x.copy()
    perturbed.loc[perturbed.index > now + 4 * D.BAR, ["Open", "High", "Low", "Close"]] *= 50.0
    p_labels = D.make_targets(perturbed, pd.DatetimeIndex([now]), benchmark, sector)
    assert p_labels.at[now, "raw_15m"] == pytest.approx(labels.at[now, "raw_15m"])


def test_pair_metrics_orientation_both_tails_folds_and_gate_logic():
    # 2 sessions x 10 symbols: perfect positive cross-sectional rank relation.
    N = 10
    xf = np.tile(np.arange(N, dtype=float), (2, 1))
    y = np.vstack([xf[:1] * 0.001, xf[1:] * 0.002])
    session_idx = np.array([0, 1])
    fold_idx_ts = np.array([0, 1])
    res = D.pair_metrics(xf, y, session_idx=session_idx, nsess=2,
                         fold_idx_ts=fold_idx_ts, nfold=2, slice_defs=[])
    assert res is not None
    assert res["mean_ic"] == pytest.approx(1.0)
    assert res["direction"] == 1.0
    # Session means: 45 bps (scale .001) and 90 bps (scale .002) -> 67.5 bps average.
    assert res["long_bps"] == pytest.approx(67.5)
    assert res["short_bps"] == pytest.approx(67.5)
    assert res["long_minus_short_bps"] == pytest.approx(135.0)
    assert res["both_tails_positive"] is True
    assert res["sign_consistent_fold_share"] == pytest.approx(1.0)
    assert res["positive_fold_share"] == pytest.approx(1.0)

    # Perfect negative relation: orientation flips so long/short remain positive.
    res_neg = D.pair_metrics(xf, -y, session_idx=session_idx, nsess=2,
                             fold_idx_ts=fold_idx_ts, nfold=2, slice_defs=[])
    assert res_neg["mean_ic"] == pytest.approx(-1.0)
    assert res_neg["direction"] == -1.0
    assert res_neg["long_bps"] == pytest.approx(67.5)
    assert res_neg["short_bps"] == pytest.approx(67.5)
    assert res_neg["both_tails_positive"] is True

    # Missing expected fold + one opposite-sign fold are penalized, not dropped.
    xf3 = np.tile(np.arange(N, dtype=float), (3, 1))
    y_mix = np.vstack([xf3[:1] * 0.001, -xf3[1:2] * 0.002, xf3[2:] * 0.001])
    res_fold = D.pair_metrics(xf3, y_mix,
                              session_idx=np.array([0, 1, 2]), nsess=3,
                              fold_idx_ts=np.array([0, 1, 1]), nfold=3,
                              slice_defs=[("tod", "09:20-10:15", np.array([True, False, False]))])
    # Fold 0 IC=+1, fold 1 (two sessions mixed)=?; fold 2 missing -> NaN(no data).
    assert res_fold["n_folds_expected"] == 3
    assert res_fold["n_folds_with_data"] <= 2
    assert res_fold["sign_consistent_fold_share"] <= 2.0 / 3.0
    assert res_fold["slice_rows"][0]["mean_ic"] == pytest.approx(1.0)


def test_evaluate_panel_gate_flags_and_artifacts(tmp_path):
    # 12 symbols, two calendar quarters, 2 timestamps/session, strong variable IC.
    rng = np.random.default_rng(42)
    days = list(pd.bdate_range("2025-01-02", periods=12, tz="Asia/Kolkata")) + \
           list(pd.bdate_range("2025-04-01", periods=12, tz="Asia/Kolkata"))
    times = [pd.Timedelta(hours=9, minutes=30), pd.Timedelta(hours=13, minutes=0)]
    syms = [f"S{i:02d}" for i in range(12)]
    rows = []
    for d in days:
        for td in times:
            ts = d.normalize() + td
            feat = rng.normal(size=len(syms))
            # Positive relation with timestamp-varying noise so IC varies by timestamp/session.
            noise = rng.normal(0.0, 0.35 + 0.05 * rng.random(), len(syms))
            y = (feat + noise) * 0.002
            for i, sym in enumerate(syms):
                rec = {"symbol": sym, "decision_ts": ts, "liquid_mis_ok": True}
                for f in D.ALL_FEATURES:
                    rec[f] = np.nan
                rec["ret_1b"] = float(feat[i])
                for h in D.HORIZONS:
                    for mode in D.MODES:
                        rec[f"{mode}_{h}"] = float(y[i])
                rows.append(rec)
    panel = pd.DataFrame(rows)
    panel["symbol"] = panel["symbol"].astype("category")
    ic_df, fold_df, slice_df, doc = D.evaluate_panel(panel, {"funnel": {}}, tmp_path)
    assert len(ic_df) == len(D.ALL_FEATURES) * len(D.MODES) * len(D.HORIZONS)
    assert set(ic_df.columns) == set(D.IC_COLUMNS)
    row = ic_df[(ic_df.feature == "ret_1b") & (ic_df.target_mode == "raw") & (ic_df.horizon == "15m")].iloc[0]
    assert row["mean_ic"] > 0
    assert row["session_t_stat"] > 2.0
    assert row["long_bps"] > 0 and row["short_bps"] > 0
    assert bool(row["passes_gate"]) is True
    assert bool(row["clears_35bps"]) is True
    assert len(slice_df) == 25 * 7
    assert doc["verdict"] == "EDGE_FOUND"
    assert doc["phase2_modeling_justified"] is True
    assert doc["qualified_count"] >= 1
    written = D.write_artifacts(tmp_path, {"funnel": {}}, ic_df, fold_df, slice_df, doc, run_id="test-run")
    names = {p.name for p in written}
    assert names == {"universe_audit.json", "signal_ic_matrix.csv", "signal_fold_stability.csv",
                     "signal_slices_top25.csv", "qualified_signals.json", "SIGNAL_DISCOVERY_REPORT.md"}
    assert all(p.is_file() and p.stat().st_size > 0 for p in written)
    saved = json.loads((tmp_path / "qualified_signals.json").read_text())
    assert saved["gate"]["abs_session_t_stat_gte"] == 2.0
    assert saved["qualified_count"] == doc["qualified_count"]
    assert "Top 10 signals overall" in (tmp_path / "SIGNAL_DISCOVERY_REPORT.md").read_text()


def test_raw_context_csv_cutoff_shift_and_grid_filter(tmp_path):
    days = pd.bdate_range("2026-05-04", periods=4)
    times = ["09:15", "09:20", "15:25", "18:55"]
    rows = []
    for d in days:
        for t in times:
            rows.append({"date": f"{d.date()} {t}:00", "open": 100, "high": 101, "low": 99,
                         "close": 100.5, "volume": 1000})
    csv_path = tmp_path / "NIFTY IT_5minute.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    frame = D.load_raw_context_csv(csv_path)
    # 2026-05-07 and later are discarded by cutoff; 18:55 is off-grid and dropped.
    assert frame.index.max() < D.CUTOFF
    pre_days = [d for d in days if pd.Timestamp(d.date(), tz="Asia/Kolkata") < D.CUTOFF]
    assert len(frame) == len(pre_days) * 3  # 09:15/09:20/15:25 -> 09:20/09:25/15:30
    assert [str(x) for x in frame.index.strftime("%H:%M").unique()] == ["09:20", "09:25", "15:30"]
    assert frame.Close.notna().all()


def test_build_panel_and_audit_mini_root_pre_cutoff_only(tmp_path):
    root = tmp_path
    days = pd.bdate_range("2025-01-01", periods=25, tz="Asia/Kolkata").normalize()
    cutoff_day = pd.Timestamp("2026-05-07", tz="Asia/Kolkata").normalize()
    x = _session_bars(list(days) + [cutoff_day], volume=1_000_000.0, seed=5,
                      post_cutoff_jump=False)
    # Make the post-cutoff session a huge obvious move: it must never appear in the panel.
    x.loc[x.index >= cutoff_day, ["Open", "High", "Low", "Close"]] *= 10.0
    arch_dir = root / D.ARCHIVE_REL / "symbol=RELIANCE"
    arch_dir.mkdir(parents=True)
    x.to_parquet(arch_dir / "RELIANCE.parquet")
    # NIFTY close-only archive (Timestamp column, close-stamped 09:25..15:30).
    nifty = x.Close.groupby(x.index.normalize()).last() * 0.9
    nidx = pd.DatetimeIndex([d + pd.Timedelta(hours=9, minutes=25) for d in nifty.index])
    nifty_df = pd.DataFrame({"Timestamp": nidx.tz_convert("Asia/Kolkata"),
                             "Close": nifty.to_numpy()})
    nifty_dir = root / D.ARCHIVE_REL / "symbol=__NIFTY50__"
    nifty_dir.mkdir(parents=True)
    nifty_df.to_parquet(nifty_dir / "nifty50_5m_merged_close_only.parquet", index=False)
    # FNO daily features (pre-cutoff plus a post-cutoff row).
    fno_dir = root / D.FNO_REL
    fno_dir.mkdir(parents=True)
    fno_dates = list(days.normalize().tz_localize(None)) + [pd.Timestamp("2026-05-07")]
    pd.DataFrame({
        "date": fno_dates, "symbol": "RELIANCE",
        "fno_pcr": 1.1, "fno_oi_change": 0.01, "fno_fut_return": 0.001,
        "fno_fut_oi": 100000.0, "fno_basis": 0.2,
    }).to_parquet(fno_dir / "fno_daily_features_2024_2026.parquet")
    # Raw Kaggle sector CSV for NIFTY ENERGY, including an off-grid anomaly and post-cutoff row.
    kag = root / "Kaggle_5m_Equity_Source"
    kag.mkdir(parents=True)
    srows = []
    for d in list(days) + [cutoff_day]:
        d_naive = d.tz_localize(None)
        for i in range(75):
            t = d_naive + pd.Timedelta(hours=9, minutes=15) + pd.Timedelta(minutes=5 * i)
            srows.append({"date": str(t), "open": 100, "high": 101, "low": 99,
                          "close": 100.2, "volume": 1000})
        srows.append({"date": str(d_naive + pd.Timedelta(hours=18, minutes=55)),
                      "open": 100, "high": 101, "low": 99, "close": 100, "volume": 1000})
    pd.DataFrame(srows).to_csv(kag / "NIFTY ENERGY_5minute.csv", index=False)
    # Archive manifest includes an unavailable non-FNO symbol to exercise intersection audit.
    meta_dir = root / "research_meta"
    meta_dir.mkdir(parents=True)
    (meta_dir / "archive_symbols.json").write_text(json.dumps({"symbols": ["RELIANCE", "OTHER"]}))
    panel, audit = D.build_panel_and_audit(root)
    assert not panel.empty
    assert (pd.DatetimeIndex(panel["decision_ts"]) < D.CUTOFF).all()
    assert panel["decision_ts"].max().date() < pd.Timestamp("2026-05-07").date()
    # Post-cutoff 10x jump must not affect any pre-cutoff target/session.
    assert panel["raw_session_exit"].notna().all()
    assert audit["funnel"]["metadata_symbols"] == 0
    assert audit["funnel"]["archive_symbols_total"] == 2
    assert audit["funnel"]["archive_fno_intersection_pre_cutoff"] == 1
    assert audit["funnel"]["metadata_roster_present"] is False
    assert audit["funnel"]["sector_inventory"]["symbols_mapped_to_sector_index"] == len(D.SECTOR_MAP)
    stage_names = [s["stage"] for s in audit["funnel"]["stages_sequential"]]
    assert "valid_session_exit_label" not in stage_names
    assert stage_names[-1] == "entry_valid_and_session_exit_valid"
    assert audit["funnel"]["valid_exit_rows_by_session_summary"]["n"] > 0
    assert audit["funnel"]["missing_exit_bar_drops"]["rows_with_nan_entry_open"] >= 0
    report = D.build_report_markdown(audit, pd.DataFrame(columns=D.IC_COLUMNS),
                                     pd.DataFrame(), pd.DataFrame(),
                                     {"verdict": "NO_EDGE", "qualified_count": 0,
                                      "phase2_modeling_justified": False,
                                      "qualified_clearing_35bps_count": 0,
                                      "top_10_overall_by_abs_t_stat": []}, "r", tmp_path)
    assert "NO_EDGE" in report and "metadata_symbols=0" in report


def test_sector_contiguity_no_overnight_leak_and_amihud_intraday():
    days = pd.bdate_range("2025-02-03", periods=2, tz="Asia/Kolkata").normalize()
    sector = _session_bars(days, volume=1_000_000.0, seed=19)
    # Huge 50% overnight jump on day 2 open must not appear in sector_lead_1b, sector_ret_3b, or sector_ret_12b.
    sector.loc[sector.index >= days[1], ["Open", "High", "Low", "Close"]] *= 1.5
    d2 = days[1]
    t0925 = d2 + pd.Timedelta(hours=9, minutes=25)
    t0930 = d2 + pd.Timedelta(hours=9, minutes=30)
    t1015 = d2 + pd.Timedelta(hours=10, minutes=15)
    t1020 = d2 + pd.Timedelta(hours=10, minutes=20)
    sec = D._sector_return_frame(sector, sector.index)
    assert np.isnan(sec["sector_lead_1b"].at[t0925])
    assert sec["sector_lead_1b"].at[t0930] == pytest.approx(
        sector.at[t0925, "Close"] / sector.at[d2 + pd.Timedelta(hours=9, minutes=20), "Close"] - 1.0
    )
    assert np.isnan(sec["sector_ret_3b"].at[t0930])
    assert np.isnan(sec["sector_ret_12b"].at[t1015])
    assert sec["sector_ret_12b"].at[t1020] == pytest.approx(
        sector.at[t1020, "Close"] / sector.at[d2 + pd.Timedelta(hours=9, minutes=20), "Close"] - 1.0
    )

    # Overnight jump in stock must not pollute intraday amihud_12b at 10:20.
    days25 = pd.bdate_range("2025-01-01", periods=25, tz="Asia/Kolkata").normalize()
    x = _session_bars(days25, volume=1_000_000.0, seed=23)
    _, cand_base = _build_base_candidate(x)
    x_jump = x.copy()
    x_jump.loc[x_jump.index >= days25[24], ["Open", "High", "Low", "Close"]] *= 2.0
    _, cand_jump = _build_base_candidate(x_jump)
    stamp = days25[24] + pd.Timedelta(hours=10, minutes=20)
    # All prices doubled -> amihud_12b scales by 1/2 (dollar volume 2x), not overnight 100% return jump.
    assert cand_jump.at[stamp, "amihud_12b"] == pytest.approx(cand_base.at[stamp, "amihud_12b"] * 0.5, rel=1e-5)


def test_fast_rankdata_2d_matches_scipy():
    from scipy.stats import rankdata

    rng = np.random.default_rng(123)
    a = rng.normal(size=(50, 20))
    a[rng.random(a.shape) < 0.15] = np.nan
    a[0, :5] = 0.0
    a[1, 3:8] = -2.5
    a[2, :] = np.nan
    a[3, 1:] = np.nan  # single finite entry
    a[4, :] = 1.0      # all tied
    expected = rankdata(a, axis=1, nan_policy="omit")
    actual = D._fast_rankdata_2d(a)
    assert np.array_equal(np.isnan(expected), np.isnan(actual))
    np.testing.assert_allclose(actual, expected, rtol=0, atol=0, equal_nan=True)
