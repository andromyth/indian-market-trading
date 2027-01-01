"""Tests for v3.1 Swing Ensemble live serving & Streamlit UI integration."""
from __future__ import annotations

import py_compile
import json
from types import SimpleNamespace

import joblib
import pytest
from pathlib import Path

import numpy as np
import pandas as pd

import all_nse_delivery_model as adm
from delivery_swing_engine import CalibratedStackedSwingEnsemble, augment_swing_features, build_swing_targets
from multifactor_data_layer_v2 import FEATURES_SWING_EXTENDED


def _synthetic_pit_panel(n_symbols: int = 8, n_days: int = 55, seed: int = 12) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2026-10-01", periods=n_days)
    rows = []
    for s_idx in range(n_symbols):
        sym = f"SYM{s_idx}"
        px = 100.0 + s_idx * 20.0
        for d_idx, dt in enumerate(dates):
            r = rng.normal(0.001, 0.018)
            o = px
            c = px * (1.0 + r)
            h = max(o, c) * 1.01
            l = min(o, c) * 0.99
            px = c
            rows.append({
                "symbol": sym,
                "date": dt,
                "open": o,
                "high": h,
                "low": l,
                "close": c,
                "volume": 200_000.0,
                "delivery_pct": np.nan if s_idx == 0 else float(rng.uniform(40.0, 75.0)),
                "fno_available": 1.0 if s_idx % 2 == 0 else 0.0,
                "ret_1": r,
                "ret_6": rng.normal(0.0, 0.03),
                "ma20_ratio": rng.normal(0.0, 0.02),
                "ma50_ratio": rng.normal(0.0, 0.03),
                "market_ret_6": rng.normal(0.0, 0.015),
                "market_stress_proxy": 0.5,
                "atr14": c * 0.02,
            })
    return pd.DataFrame(rows)


def test_v3_1_rank_forecasts_excludes_nan_delivery():
    panel = _synthetic_pit_panel(n_symbols=8, n_days=55, seed=12)
    aug = augment_swing_features(panel)
    lab5 = build_swing_targets(aug, horizon=5, name="swing_5d")
    feats = [c for c in FEATURES_SWING_EXTENDED if c in lab5.columns]

    m5 = CalibratedStackedSwingEnsemble(horizon=5, oof_folds=2, random_state=42, tree_backend="hgb")
    m5.fit(lab5[feats], lab5["target_up_swing_5d"].to_numpy(dtype=int), lab5["target_z_return_swing_5d"].to_numpy(dtype=float), dates=lab5["date"])

    b5 = {"model": m5, "features": feats, "horizon": 5}
    def forbidden_ranker(*args, **kwargs):
        pytest.fail("Live v3.1 scoring must not call a ranker")

    m5.predict_rank_score = forbidden_ranker
    raw, dt_str = adm._score_swing_v3_frame(panel, b5, b5)
    scored = adm._rank_swing_predictions(raw)

    assert dt_str == str(panel["date"].max().date())
    assert "raw_blend_score" not in raw.columns
    np.testing.assert_allclose(raw["blend_score"], (0.60 * raw["score_5d"] + 0.40 * raw["score_10d"]).round(4))
    assert len(scored) == 8
    assert pd.isna(scored.loc[scored.symbol == "SYM0", "eligible_rank"].iloc[0])
    assert scored.blend_score.is_monotonic_decreasing
    assert not {"swing_signal", "inv_vol_weight_pct", "v4_action"}.intersection(scored)


def test_app_and_delivery_model_compile_cleanly():
    root = Path(__file__).resolve().parent.parent
    py_compile.compile(str(root / "all_nse_delivery_model.py"), doraise=True)
    py_compile.compile(str(root / "app.py"), doraise=True)


def test_precomputed_selection_toggle_and_workflow_syntax():
    root = Path(__file__).resolve().parent.parent
    py_compile.compile(str(root / "swing_v3_1_preopen_scoring.py"), doraise=True)
    wf_text = (root / ".github/workflows/nse_delivery_swing_v3_1_preopen.yml").read_text(encoding="utf-8")
    assert [line.strip() for line in wf_text.splitlines() if line.strip().startswith("- cron:")] == [
        '- cron: "0 3 * * 1-5"',  # 08:30 IST: news, scoring and publication
        '- cron: "47 3 * * 1-5"',  # 09:17 IST: opening-price verification
    ]
    news_wf = (root / ".github/workflows/market_news_pit_collector.yml").read_text(encoding="utf-8")
    assert '- cron: "0 3 * * 1-5"' not in news_wf  # no standalone 08:30 run
    assert "--open-wait-seconds 1080" in wf_text
    assert wf_text.index("market_news_pit_collector.py") < wf_text.index("swing_v3_1_preopen_scoring.py")
    assert "--news-dir" in wf_text
    assert "swing_v3_1_preopen_scoring.py" in wf_text

    sample = pd.DataFrame({
        "symbol": ["AAA", "BBB", "CCC", "DDD"],
        "close": [100.0, 200.0, 300.0, 400.0],
        "blend_score": [0.30, 0.25, 0.20, 0.05],
        "prob_up_5d": [0.56, 0.55, 0.54, 0.45],
        "pred_ret_5d_pct": [1.5, 1.2, 1.0, -0.5],
        "prob_up_10d": [0.55, 0.54, 0.53, 0.44],
        "pred_ret_10d_pct": [2.2, 1.9, 1.5, -0.8],
        "sigma_daily_pct": [2.0, 1.5, 3.0, 2.5],
        "delivery_pct": [np.nan, 60.0, 55.0, 50.0],
    })
    s_excl = adm._rank_swing_predictions(sample, require_delivery_pct=True)
    assert s_excl.loc[s_excl.eligible_rank.notna(), "symbol"].tolist() == ["BBB", "CCC", "DDD"]
    s_incl = adm._rank_swing_predictions(sample, require_delivery_pct=False)
    assert s_incl.eligible_rank.tolist() == [1, 2, 3, 4]


def test_v4_stateful_hysteresis_keeps_in_band_and_exits_below_cap():
    sample = pd.DataFrame({
        "symbol": ["S1", "S2", "S3", "S4", "S5"],
        "close": [100.0, 200.0, 300.0, 400.0, 500.0],
        "blend_score": [0.40, 0.30, 0.20, 0.10, 0.01],
        "prob_up_5d": [0.56, 0.54, 0.51, 0.50, 0.44],
        "pred_ret_5d_pct": [1.5, 1.2, 0.8, 0.4, -0.5],
        "prob_up_10d": [0.55, 0.53, 0.52, 0.49, 0.43],
        "pred_ret_10d_pct": [2.0, 1.6, 1.1, 0.5, -0.8],
        "sigma_daily_pct": [2.0, 1.5, 2.5, 2.0, 3.0],
        "delivery_pct": [np.nan, 60.0, 55.0, 50.0, 45.0],
    })
    # S3 is held and inside exit_rank_cap=3 -> stays HOLD (KEEP)
    # S5 is held and outside exit_rank_cap=3 -> EXIT
    # S1 has delivery_pct=NaN -> skipped; S2 fills open slot as NEW BUY
    out, next_h, exits = adm.apply_v4_stateful_hysteresis(
        sample, current_holdings=["S3", "S5"], top_n=2, exit_rank_cap=3, require_delivery_pct=True
    )
    act = dict(zip(out["symbol"], out["v4_action"]))
    assert act["S3"] == "HOLD (KEEP)"
    assert act["S5"] == "EXIT"
    assert act["S2"] == "NEW BUY"
    assert act["S1"] != "NEW BUY"
    assert set(next_h) == {"S2", "S3"}
    assert exits == ["S5"]
    assert abs(out["inv_vol_weight_pct"].dropna().sum() - 100.0) < 0.1


def test_precomputed_v4_reranks_without_legacy_actions_or_weights(monkeypatch):
    from datetime import date

    pre_df = pd.DataFrame({
        "rank": [1, 2, 3, 4],
        "eligible_rank": [1, 2, 3, 4],
        "symbol": ["S1", "S2", "S3", "S4"],
        "close": [100.0, 200.0, 300.0, 400.0],
        "v4_action": ["NEW BUY", "HOLD (KEEP)", "WATCH", "EXIT"],
        "swing_signal": ["BUY", "HOLD", "HOLD", "EXIT_OR_AVOID"],
        "inv_vol_weight_pct": [55.0, 45.0, np.nan, np.nan],
        # Previously unheld S3 leads even below the old 51% entry threshold.
        # S4 outranks it on score but is blocked for corporate action review.
        "blend_score": [0.40, 0.30, 0.50, 0.60],
        "is_tradable_swing": [True] * 4,
        "ca_review": [False, False, False, True],
        "prob_up_5d": [0.56, 0.54, 0.50, 0.44],
        "pred_ret_5d_pct": [1.5, 1.2, 0.4, -0.5],
        "prob_up_10d": [0.55, 0.53, 0.49, 0.43],
        "pred_ret_10d_pct": [2.0, 1.6, 0.5, -0.8],
        "sigma_daily_pct": [2.0, 2.5, 2.0, 3.0],
        "delivery_pct": [60.0, np.nan, 52.0, 45.0],
    })
    status_meta = {
        "status": "READY",
        "version": "v3.1_xgb_gpu",
        "session_date": "2026-12-24",
        "selection_version": "v4-eligible-actions-1",
        "top_n": 2,
        "exits": ["S4", "OLD1"],
    }

    monkeypatch.setattr(adm, "_SWING_V3_UNIVERSE_CACHE", {})
    monkeypatch.setattr(adm, "_load_precomputed_swing_v3_universe", lambda: (pre_df, status_meta))

    def forbidden(*args, **kwargs):
        raise AssertionError("Rankings must be independent of holdings")

    monkeypatch.setattr(adm, "_drive_download", forbidden)
    monkeypatch.setattr(adm, "apply_v4_stateful_hysteresis", forbidden)
    day = date(2026, 12, 28)
    res = adm.predict_swing_v3_universe(day, top_n=2)
    assert res["status"] == "READY"
    assert res["top_picks"].symbol.tolist() == ["S3", "S1"]
    assert res["top_picks"].eligible_rank.tolist() == [1, 2]
    assert res["by_symbol"]["S4"]["eligible_rank"] is None
    assert not {"prior_holdings", "next_holdings", "exits"}.intersection(res)
    for data in (res["universe"], res["top_picks"], res["by_symbol"]["S1"]):
        assert not {"v4_action", "inv_vol_weight_pct", "swing_signal"}.intersection(data)
    assert adm.predict_swing_v3_universe(day, top_n=1)["top_picks"].symbol.tolist() == ["S3"]
    relaxed = adm.predict_swing_v3_universe(day, top_n=20, require_delivery_pct=False)
    assert relaxed["top_picks"].symbol.tolist() == ["S3", "S1", "S2"]


def test_all_nse_symbols_scored_while_non_tradable_gated_from_top_buy():
    sample = pd.DataFrame({
        "symbol": ["ILLIQ", "LIQ1", "LIQ2"],
        "close": [12.0, 250.0, 350.0],
        "blend_score": [0.50, 0.30, 0.20],
        "prob_up_5d": [0.58, 0.55, 0.54],
        "pred_ret_5d_pct": [2.0, 1.2, 1.0],
        "prob_up_10d": [0.57, 0.54, 0.53],
        "pred_ret_10d_pct": [3.0, 1.8, 1.4],
        "sigma_daily_pct": [4.0, 1.5, 2.0],
        "delivery_pct": [65.0, 60.0, 55.0],
        "is_tradable_swing": [False, True, True],
    })
    out, next_h, exits = adm.apply_v4_stateful_hysteresis(
        sample, current_holdings=[], top_n=2, exit_rank_cap=6, require_delivery_pct=True
    )
    assert len(out) == 3  # Non-tradable symbol is still scored & visible
    act = dict(zip(out["symbol"], out["v4_action"]))
    assert act["ILLIQ"] == "FILTERED"
    assert act["LIQ1"] == "NEW BUY"
    assert act["LIQ2"] == "NEW BUY"
    assert set(next_h) == {"LIQ1", "LIQ2"}
    assert pd.isna(out.loc[out["symbol"] == "ILLIQ", "inv_vol_weight_pct"].iloc[0])


def test_production_v31_loader_ignores_v5_files_and_cache(monkeypatch, tmp_path):
    monkeypatch.setattr(adm, "CACHE_ROOT", tmp_path)
    monkeypatch.setattr(adm, "_SWING_V3_MODEL_CACHE", {
        "ready": True, "manifest": {"version": "v5_xgb_ranker_gpu"},
        "b5": "v5", "b10": "v5",
    })
    v5 = tmp_path / "swing_v5_gpu"
    v5.mkdir()
    for h in (5, 10):
        (v5 / f"swing_{h}d_v5_xgb_gpu.joblib").write_bytes(b"candidate-only")
    production = tmp_path / "swing_v3_1_gpu"
    production.mkdir()
    (production / "SWING_V3_1_MANIFEST.json").write_text(
        json.dumps({"version": "v3.1_xgb_gpu"}))
    for h in (5, 10):
        joblib.dump({"model": SimpleNamespace(horizon=h), "features": [f"f{i}" for i in range(64)]},
                    production / f"swing_{h}d_v3_1_xgb_gpu.joblib")

    def forbidden(*args):
        pytest.fail("No candidate or fallback download is permitted")

    monkeypatch.setattr(adm, "_drive_download", forbidden)
    b5, b10, manifest = adm._load_swing_v3_models()
    assert manifest["version"] == adm.SWING_DEFAULT_MODEL_VERSION
    assert b5["model"].horizon == 5 and b10["model"].horizon == 10
    assert adm._load_swing_v3_models()[0] is b5


def test_missing_production_bundle_does_not_fall_back_to_v5(monkeypatch, tmp_path):
    monkeypatch.setattr(adm, "CACHE_ROOT", tmp_path)
    monkeypatch.setattr(adm, "_SWING_V3_MODEL_CACHE", {})
    v5 = tmp_path / "swing_v5_gpu"
    v5.mkdir()
    (v5 / "swing_5d_v5_xgb_gpu.joblib").write_bytes(b"candidate-only")
    requests = []

    def missing(remote, path):
        requests.append(remote)
        raise FileNotFoundError(remote)

    monkeypatch.setattr(adm, "_drive_download", missing)
    with pytest.raises(FileNotFoundError):
        adm._load_swing_v3_models()
    assert requests == [adm.SWING_V3_1_MANIFEST_REMOTE]


@pytest.mark.parametrize("version,selection_version", [
    ("v5_xgb_ranker_gpu", adm.SWING_SELECTION_VERSION),
    (None, adm.SWING_SELECTION_VERSION),
    ("v3.1_xgb_gpu", "v4-predictions-2"),
])
def test_reject_candidate_unknown_or_old_precomputed_rankings(monkeypatch, version, selection_version):
    from datetime import date

    monkeypatch.setattr(adm, "_SWING_V3_UNIVERSE_CACHE", {})
    frame = pd.DataFrame({"symbol": ["V5"], "blend_score": [1.0],
                          "is_tradable_swing": [True], "ca_review": [False]})
    meta = {"status": "READY", "version": version, "session_date": "2026-12-24",
            "selection_version": selection_version}
    monkeypatch.setattr(adm, "_load_precomputed_swing_v3_universe", lambda: (frame, meta))

    def missing():
        raise FileNotFoundError("production v3.1 unavailable")

    monkeypatch.setattr(adm, "_load_swing_v3_models", missing)
    res = adm.predict_swing_v3_universe(date(2026, 12, 28))
    assert res["status"] == "UNAVAILABLE" and "production v3.1 unavailable" in res["reason"]


def test_intraday_circuits_shocks_and_backfill():
    from delivery_swing_engine import apply_liquidity_and_circuit_filter

    panel = pd.DataFrame([
        ("CYIENTDLM", 931.25, 760, 760, 745, 745),
        ("UP", 100, 101, 120, 100, 120),
        ("BANDHAN", 100, 98, 100, 80, 84),
        ("UNPINNED", 100, 100, 107, 99, 105),
        ("SPIKE", 100, 105, 125, 102, 115),
        ("FLAT", 100, 100, 100, 100, 100),
        ("PIN", 100, 100, 100, 94.8, 95),
        ("SPLIT", 200, 100, 102, 98, 100),
    ], columns=["symbol", "prev", "open", "high", "low", "close"])
    panel["date"] = "2026-12-28"
    prior = panel.assign(date="2026-12-24", close=panel.prev)
    bars = pd.concat([panel, prior]).assign(adv20_inr=1e8)
    bars["adj_close"] = bars.close.where(bars.symbol.ne("SPLIT"), 100.)
    result = apply_liquidity_and_circuit_filter(bars)
    assert result.index.equals(bars.index)
    day = result.iloc[:len(panel)].set_index("symbol")
    assert day.loc[day.is_lower_circuit].index.tolist() == ["CYIENTDLM", "BANDHAN", "PIN"]
    assert day.loc[day.is_upper_circuit].index.tolist() == ["UP", "SPIKE"]
    assert day.at["CYIENTDLM", "ret_1d_pct"] == pytest.approx(-20)
    assert "LOWER_CIRCUIT" in day.at["BANDHAN", "swing_filter_reason"]
    assert "UPPER_CIRCUIT" in day.at["UP", "swing_filter_reason"]
    assert result.iloc[len(panel):].ret_1d_pct.isna().all()
    assert day.loc[day.is_tradable_swing].index.tolist() == ["UNPINNED", "SPLIT"]
    ranked = adm._rank_swing_predictions(day.reset_index().assign(
        blend_score=np.arange(8, 0, -1), prob_up_5d=.55, sigma_daily_pct=2., delivery_pct=50))
    assert ranked.loc[ranked.eligible_rank.le(2), "symbol"].tolist() == ["UNPINNED", "SPLIT"]
    assert set(["is_lower_circuit", "is_upper_circuit", "ret_1d_pct"]) <= set(
        apply_liquidity_and_circuit_filter(pd.DataFrame()))


def test_gap_limits_quote_priority_and_stale_targets():
    from swing_v3_1_preopen_scoring import swing_prediction_table

    frame = pd.DataFrame({"symbol": list("ABCDEFGH"), "close": [100.] * 7 + [0.],
                          "open": 120., "ltp": 80., "prob_up_5d": .5, "prob_up_10d": .6})
    result = adm.apply_morning_gap_guard(frame, {
        "A": 95.5, "B": {"open": 98.5, "ltp": 90}, "C": 96, "D": 106,
        "E": {"open": 0, "pre_open": 102}, "F": {"ltp": 98}, "G": np.inf, "H": 109})
    assert result.gap_guard_status.tolist() == [
        "BLOCKED_GAP_DOWN", "PASS", "BLOCKED_GAP_DOWN", "BLOCKED_GAP_UP",
        "PASS", "PASS", "NO_LIVE_QUOTE", "NO_LIVE_QUOTE"]
    assert result.live_gap_pct.iloc[:6].tolist() == [-4.5, -1.5, -4, 6, 2, -2]
    assert result.price_band_status.tolist()[4:7] == ["STALE_EOD", "STALE_EOD", "UNVERIFIED"]
    assert result.live_price_source.tolist()[4:6] == ["PRE_OPEN", "LTP"]
    table = swing_prediction_table(result, "2026-12-28")
    assert table.loc[0, "close"] == 100 and table.loc[0, "live_open_price"] == 95.5
    assert {"brokerage_house", "brokerage_target_price", "news_guard_status", "gap_guard_status"} <= set(table)
    assert adm.apply_morning_gap_guard(frame, {"A": 95.5}, max_gap_down_pct=-5).iloc[0].gap_guard_status == "PASS"


def test_morning_bulk_quotes_reject_wrong_day_and_future(monkeypatch):
    import nse_data_layer

    now = pd.Timestamp("2026-12-29 09:20", tz="Asia/Kolkata")
    def response(path, **kwargs):
        if "pre-open" in path:
            return SimpleNamespace(json=lambda: {"data": [{"metadata": {"symbol": "P", "iep": 105},
                "detail": {"preOpenMarket": {"lastUpdateTime": "29-Dec-2026 09:08:00"}}}]})
        return SimpleNamespace(json=lambda: {"data": [
            {"symbol": sym, "open": 95, "lastUpdateTime": stamp}
            for sym, stamp in zip("ABC", ["28-Dec-2026 15:30", "29-Dec-2026 09:16", "29-Dec-2026 09:25"])]})
    monkeypatch.setattr(nse_data_layer, "_request", response)
    assert set(adm._morning_quotes(now)) == {"P", "B"}
    assert adm._morning_quotes(now.replace(hour=7)) == {}


def test_precomputed_guards_backfill_and_refresh(monkeypatch):
    from datetime import date
    from swing_v3_1_preopen_scoring import swing_prediction_table

    base = pd.DataFrame({"symbol": list("ABCD"), "close": 100., "blend_score": [.5, .4, .3, .2],
                         "prob_up_5d": .6, "prob_up_10d": .6, "delivery_pct": 51., "ca_review": False,
                         "is_lower_circuit": False, "is_upper_circuit": False, "is_tradable_swing": True,
                         "sigma_daily_pct": 2., "pred_ret_5d_pct": 1., "pred_ret_10d_pct": 2.,
                         "returns_7d": None})
    meta = dict(status="READY", version=adm.SWING_DEFAULT_MODEL_VERSION, session_date="2026-12-24",
                selection_version=adm.SWING_SELECTION_VERSION, outlook_status="READY")
    monkeypatch.setattr(adm, "_SWING_V3_UNIVERSE_CACHE", {})
    monkeypatch.setattr(adm, "_load_precomputed_swing_v3_universe", lambda: (base, meta))
    news = pd.DataFrame({"symbol": ["B", "C"], "available_at_utc": "2026-12-24T11:00Z",
                         "news_title": ["JPMorgan underweight target ₹80", "CLSA buy target ₹130"]})
    kwargs = dict(as_of_date=date(2026, 12, 28), top_n=2, pit_news=news, enable_giant_house_boost=True)
    result = adm.predict_swing_v3_universe(**kwargs, live_quotes={"A": 95.5})
    assert result["top_picks"].symbol.tolist() == ["C", "D"]
    assert result["suppressed"].symbol.tolist() == ["A", "B"]
    assert result["by_symbol"]["B"]["news_guard_status"] == adm.VETO
    assert result["top_picks"].blend_score.tolist() == [.3, .2]
    view = swing_prediction_table(result["top_picks"], meta["session_date"])
    assert view.iloc[0].brokerage_target_price == 130
    assert adm.predict_swing_v3_universe(**kwargs, live_quotes={"A": 99})["top_picks"].symbol.tolist() == ["A", "C"]


def test_verified_open_requires_actual_open_and_backfills():
    frame = pd.DataFrame({"symbol": list("ABCDE"), "close": 100., "blend_score": [5., 4., 3., 2., 1.],
                          "prob_up_5d": .55, "sigma_daily_pct": 2., "delivery_pct": 50.,
                          "news_guard_status": "PASS"})
    guarded = adm.apply_morning_gap_guard(frame, {
        "A": {"pre_open": 99, "ltp": 100}, "B": {"open": 95.5, "provider": "NSE"},
        "C": {"open": 106}, "D": {"open": 98.5, "provider": "YAHOO_FINANCE"},
        "E": {"open": 102}}, require_actual_open=True)
    ranked = adm._rank_swing_predictions(guarded, require_actual_open=True)
    assert ranked.loc[ranked.eligible_rank.notna(), "symbol"].tolist() == ["D", "E"]
    assert ranked.gap_guard_status.tolist() == ["NO_LIVE_QUOTE", "BLOCKED_GAP_DOWN", "BLOCKED_GAP_UP", "PASS", "PASS"]
    assert ranked.iloc[3].live_open_provider == "YAHOO_FINANCE"
    assert ranked.iloc[4].price_band_status == "STALE_EOD"


def test_yahoo_only_accepts_today_traded_unadjusted_open(monkeypatch):
    import yfinance as yf
    now = pd.Timestamp("2026-12-29 09:35", tz="Asia/Kolkata")
    bars = pd.DataFrame({("A.NS", "Open"): [50., 95.5], ("A.NS", "Volume"): [100, 200],
                         ("B.NS", "Open"): [50., 100.], ("B.NS", "Volume"): [100, 0],
                         ("C.NS", "Open"): [50., np.nan], ("C.NS", "Volume"): [100, 0]},
                        index=pd.to_datetime(["2026-12-28", "2026-12-29"]))
    def download(tickers, **kwargs):
        assert kwargs["auto_adjust"] is False and kwargs["start"] == "2026-12-29"
        return bars
    monkeypatch.setattr(yf, "download", download)
    assert adm._yahoo_session_opens(list("ABC"), now) == {"A": {"open": 95.5, "provider": "YAHOO_FINANCE"}}
    assert adm._yahoo_session_opens(["A"], now.replace(hour=8)) == {}


def test_verified_publication_requires_fresh_news_and_open(monkeypatch, tmp_path):
    import json
    from datetime import date
    import swing_v3_1_preopen_scoring as preopen
    from unittest.mock import MagicMock
    now = pd.Timestamp("2026-12-29 09:35", tz="Asia/Kolkata")
    news = pd.DataFrame({"symbol": ["A"], "available_at_utc": [now]})
    news.to_parquet(tmp_path / "website_news_pit_2026.parquet")
    path = tmp_path / "website_news_manifest_2026.json"
    path.write_text(json.dumps({"collection_status": "PASS", "coverage_complete": True, "checked_at_utc": now.isoformat()}))
    pit, checked = preopen.load_verified_news(tmp_path, now.date(), now)
    assert len(pit) == 1 and checked
    with pytest.raises(RuntimeError, match="fresh successful"):
        preopen.load_verified_news(tmp_path, now.date(), now + pd.Timedelta(hours=2))
    with pytest.raises(RuntimeError, match="opening session"):
        preopen.load_verified_news(tmp_path, now.date(), now.replace(hour=8))
    store = MagicMock()
    monkeypatch.setattr(preopen, "GoogleDriveStore", lambda: store)
    with pytest.raises(RuntimeError, match="verified local PIT news"):
        preopen.run_preopen_scoring(output_dir=tmp_path)
    monkeypatch.setattr(preopen, "load_verified_news", lambda *a, **kw: (pit, checked))
    frame = pd.DataFrame({"symbol": ["A"], "gap_guard_status": ["NO_LIVE_QUOTE"],
                          "live_price_source": [""], "news_guard_status": ["PASS"]})
    def predict(**kwargs):
        assert kwargs["require_actual_open"] and kwargs["pit_news"] is pit
        return {"status": "READY", "universe": frame, "top_picks": frame, "session_date": "2026-12-28"}
    monkeypatch.setattr(preopen, "predict_swing_v3_universe", predict)
    with pytest.raises(RuntimeError, match="Insufficient news-cleared"):
        preopen.run_preopen_scoring(as_of_date=date(2026, 12, 29), news_dir=tmp_path, top_n=1, output_dir=tmp_path)
    assert not store.upload_or_update.called
    # The same publisher may write all four artifacts only after both gates pass.
    frame = frame.assign(gap_guard_status="PASS", live_price_source="OPEN", live_open_price=98.5,
                         live_open_provider="YAHOO_FINANCE", live_gap_pct=-1.5, price_band_status="EOD",
                         eligible_rank=1, rank=1, close=100., blend_score=.2,
                         prob_up_5d=.55, prob_up_10d=.6)
    monkeypatch.setattr(preopen, "predict_swing_v3_universe", lambda **kwargs: {
        **predict(**kwargs), "selection_version": adm.SWING_SELECTION_VERSION, "eligible_count": 1,
        "decision_timestamp": now.isoformat(),
    })
    monkeypatch.setattr(preopen, "load_outlook_history", lambda *args: pd.DataFrame())
    store.upload_or_update.return_value = {"status": "OK"}
    status = preopen.run_preopen_scoring(as_of_date=date(2026, 12, 29), news_dir=tmp_path, top_n=1, output_dir=tmp_path)
    assert status["publication_status"] == "OPEN_VERIFIED"
    assert len(store.upload_or_update.call_args_list) == 4
    assert pd.read_csv(tmp_path / "LIVE_TOP20_SWING_PICKS_LATEST.csv").iloc[0].live_gap_pct == -1.5


def test_preliminary_news_requires_morning_window_and_current_coverage(tmp_path):
    import json
    import swing_v3_1_preopen_scoring as preopen
    now = pd.Timestamp("2026-12-29 08:30", tz="Asia/Kolkata")
    pd.DataFrame({"symbol": ["A"], "available_at_utc": [now]}).to_parquet(
        tmp_path / "website_news_pit_2026.parquet")
    path = tmp_path / "website_news_manifest_2026.json"
    path.write_text(json.dumps({"collection_status": "PASS", "coverage_complete": True,
                                "checked_at_utc": now.isoformat()}))
    assert len(preopen.load_verified_news(tmp_path, now.date(), now, preliminary=True)[0]) == 1
    for outside in (now.replace(hour=8, minute=29), now.replace(hour=9, minute=15)):
        with pytest.raises(RuntimeError, match="preliminary window"):
            preopen.load_verified_news(tmp_path, now.date(), outside, preliminary=True)
    path.write_text(json.dumps({"collection_status": "FAIL", "coverage_complete": False,
                                "checked_at_utc": now.isoformat()}))
    with pytest.raises(RuntimeError, match="fresh successful"):
        preopen.load_verified_news(tmp_path, now.date(), now, preliminary=True)


def test_preliminary_publication_is_replaced_by_open_verified(monkeypatch):
    """Pending opens never suppress news-cleared preliminary picks; verified opens do."""
    from datetime import date
    entry = date(2026, 12, 29)
    now = pd.Timestamp("2026-12-29 09:40", tz="Asia/Kolkata")
    prelim = pd.Timestamp("2026-12-29 08:45", tz="Asia/Kolkata")
    base = pd.DataFrame({"symbol": ["A", "B"], "close": 100., "blend_score": [.5, .4],
                         "prob_up_5d": .6, "prob_up_10d": .6, "delivery_pct": 51.,
                         "sigma_daily_pct": 2., "pred_ret_5d_pct": 1., "pred_ret_10d_pct": 2.,
                         "is_tradable_swing": True, "ca_review": False,
                         "is_lower_circuit": False, "is_upper_circuit": False,
                         "news_guard_status": "PASS"})
    guarded = adm.apply_morning_gap_guard(base, {})
    manifest = dict(status="READY", version=adm.SWING_DEFAULT_MODEL_VERSION,
                    session_date="2026-12-28", selection_version=adm.SWING_SELECTION_VERSION,
                    publication_status="PRELIMINARY", entry_session_date=entry.isoformat(),
                    universe_sha256="test", news_checked_at_utc=prelim.isoformat(),
                    decision_timestamp=prelim.isoformat(), top_n=2)
    monkeypatch.setattr(adm, "_load_precomputed_swing_v3_universe", lambda: (guarded, manifest))
    # Replace only the serving module's pandas reference; preserve pandas' real Timestamp type.
    class FixedTimestamp:
        now = staticmethod(lambda **kwargs: now)
        def __new__(cls, *a, **kw):
            return pd.Timestamp(*a, **kw)
        combine = staticmethod(pd.Timestamp.combine)
    class PandasProxy:
        Timestamp = FixedTimestamp
        def __getattr__(self, name):
            return getattr(pd, name)
    monkeypatch.setattr(adm, "pd", PandasProxy())
    result = adm.predict_swing_v3_universe(as_of_date=entry, published_only=True, top_n=2)
    assert result["publication_status"] == "PRELIMINARY"
    assert result["top_picks"].symbol.tolist() == ["A", "B"]
    assert result["suppressed"].empty
    guarded = adm.apply_morning_gap_guard(base, {"B": {"open": 100}}, require_actual_open=True)
    manifest.update(publication_status="OPEN_VERIFIED", decision_timestamp=now.isoformat())
    result = adm.predict_swing_v3_universe(as_of_date=entry, published_only=True, top_n=2)
    assert result["publication_status"] == "OPEN_VERIFIED"
    assert result["top_picks"].symbol.tolist() == ["B"]
    manifest["entry_session_date"] = "2026-12-28"
    assert adm.predict_swing_v3_universe(as_of_date=entry, published_only=True)["status"] == "UNAVAILABLE"


def test_postopen_retry_publishes_as_soon_as_enough_opens_arrive(monkeypatch):
    import time
    now = pd.Timestamp.now(tz="Asia/Kolkata")
    frame = pd.DataFrame({"symbol": list("ABC"), "close": 100., "blend_score": [3., 2., 1.],
                          "prob_up_5d": .6, "sigma_daily_pct": 2., "delivery_pct": 50.,
                          "news_guard_status": "PASS"})
    clock = [0.]
    sleeps, yahoo_calls = [], []
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])
    def sleep(seconds):
        sleeps.append(seconds)
        clock[0] += seconds
    monkeypatch.setattr(time, "sleep", sleep)
    monkeypatch.setattr(adm, "_morning_quotes", lambda _: {
        "A": {"pre_open": 100},  # must not erase the verified earlier actual open
        "B": {"open": 101, "provider": "NSE"},
        "C": {"open": 106, "provider": "NSE"},
    })
    def yahoo(symbols, _):
        yahoo_calls.append(symbols)
        return {}
    monkeypatch.setattr(adm, "_yahoo_session_opens", yahoo)
    ranking = adm._verify_swing_session_opens(
        frame, {"A": {"open": 99, "provider": "YAHOO_FINANCE"}}, now,
        top_n=2, require_delivery_pct=True, max_gap_down_pct=-4., max_gap_up_pct=6.,
        open_wait_seconds=1080,
    )
    assert sleeps == [45]
    assert ranking.loc[ranking.eligible_rank.notna(), "symbol"].tolist() == ["A", "B"]
    assert ranking.loc[ranking.symbol.eq("A"), "live_open_provider"].item() == "YAHOO_FINANCE"
    assert ranking.loc[ranking.symbol.eq("C"), "gap_guard_status"].item() == "BLOCKED_GAP_UP"


def test_postopen_retry_immediate_ready_and_timeout(monkeypatch):
    import time
    now = pd.Timestamp.now(tz="Asia/Kolkata")
    frame = pd.DataFrame({"symbol": ["A"], "close": 100., "blend_score": .5,
                          "prob_up_5d": .6, "sigma_daily_pct": 2., "delivery_pct": 50.,
                          "news_guard_status": "PASS"})
    clock = [0.]
    sleeps = []
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])
    def sleep(seconds):
        sleeps.append(seconds)
        clock[0] += seconds
    monkeypatch.setattr(time, "sleep", sleep)
    monkeypatch.setattr(adm, "_morning_quotes", lambda _: {})
    monkeypatch.setattr(adm, "_yahoo_session_opens", lambda symbols, ts: {})
    kwargs = dict(top_n=1, require_delivery_pct=True, max_gap_down_pct=-4., max_gap_up_pct=6.,
                  open_wait_seconds=70)
    ready = adm._verify_swing_session_opens(frame, {"A": {"open": 100}}, now, **kwargs)
    assert ready.eligible_rank.notna().sum() == 1
    assert sleeps == []
    blocked = adm._verify_swing_session_opens(frame, {"A": {"pre_open": 100}}, now, **kwargs)
    assert blocked.eligible_rank.isna().all()
    assert blocked.gap_guard_status.eq("NO_LIVE_QUOTE").all()
    assert sleeps == [45, 25]
def test_rebuild_scores_v31_features_without_publishing_live(monkeypatch, tmp_path):
    from datetime import date
    from unittest.mock import MagicMock
    import nse_corporate_actions_layer as ca
    import swing_v3_1_preopen_scoring as preopen

    # Christmas and the weekend are skipped for the next trading session.
    target = date(2026, 12, 24)
    features = list(FEATURES_SWING_EXTENDED)
    assert len(features) == 64
    dates = pd.bdate_range(end=target, periods=55)
    panel = pd.DataFrame({"date": dates, "symbol": "A"})
    actions = pd.DataFrame({"symbol": ["A"]})
    b5, b10 = ({"features": features, "horizon": h} for h in (5, 10))
    manifest = {"version": adm.SWING_DEFAULT_MODEL_VERSION, "commit": "64a4efb"}
    monkeypatch.setattr(adm, "_load_swing_v3_models", lambda: (b5, b10, manifest))
    monkeypatch.setattr(adm, "_recent_drive_pit_snapshots",
                        lambda expected, n_days: (panel, target.isoformat()))
    monkeypatch.setattr(ca, "fetch_all_nse_corporate_actions", lambda **kw: actions)
    raw = pd.DataFrame({f: [0.1] for f in features}).assign(
        symbol="A", close=100., prob_up_5d=.55, pred_ret_5d_pct=1., score_5d=.2,
        prob_up_10d=.6, pred_ret_10d_pct=2., score_10d=.3, blend_score=.24)

    def score(pit, first, second, *, corporate_actions):
        assert pit is panel and first is b5 and second is b10
        assert corporate_actions is actions
        return raw, target.isoformat()

    monkeypatch.setattr(adm, "_score_swing_v3_frame", score)
    store = MagicMock()
    store.upload_or_update.side_effect = lambda path, remote, **kw: {
        "status": "OK", "size": str(path.stat().st_size)}
    monkeypatch.setattr(preopen, "GoogleDriveStore", lambda: store)
    result = preopen.run_rebuild_scoring(target, output_dir=tmp_path)
    assert result["feature_count"] == 64 and result["version"] == adm.SWING_DEFAULT_MODEL_VERSION
    assert result["status"] == "REBUILT" and result["publication_status"] == "NOT_PUBLISHED"
    assert result["entry_session_date"] == "2026-12-28"
    files = sorted(p.name for p in tmp_path.iterdir())
    assert files == ["SWING_V3_1_REBUILD_2026-12-24.json", "SWING_V3_1_REBUILD_2026-12-24.parquet"]
    output = pd.read_parquet(tmp_path / files[1])
    assert set(features) <= set(output) and output.feature_count.tolist() == [64]
    assert output.publication_status.tolist() == ["NOT_PUBLISHED"]
    assert len(store.upload_or_update.call_args_list) == 2
    assert all("/rebuilds/" in call.args[1] for call in store.upload_or_update.call_args_list)
    assert not any("LIVE_" in call.args[1] for call in store.upload_or_update.call_args_list)


@pytest.mark.parametrize("case", ["stale", "short", "wrong_version", "wrong_count", "empty", "missing_feature", "upload_failed", "duplicate", "nonfinite"])
def test_rebuild_rejects_invalid_input_or_failed_persistence(monkeypatch, tmp_path, case):
    from datetime import date
    from unittest.mock import MagicMock
    import nse_corporate_actions_layer as ca
    import swing_v3_1_preopen_scoring as preopen

    target = date(2026, 12, 24)
    features = list(FEATURES_SWING_EXTENDED)
    panel = pd.DataFrame({"date": pd.bdate_range(end=target, periods=49 if case == "short" else 55)})
    raw = pd.DataFrame({f: [0.1] for f in features}).assign(
        symbol="A", close=100., prob_up_5d=.55, pred_ret_5d_pct=1., score_5d=.2,
        prob_up_10d=.6, pred_ret_10d_pct=2., score_10d=.3, blend_score=.24)
    if case == "empty":
        raw = raw.iloc[:0]
    elif case == "missing_feature":
        raw = raw.drop(columns=[features[0]])
    elif case == "duplicate":
        raw = pd.concat([raw, raw], ignore_index=True)
    elif case == "nonfinite":
        raw = raw.assign(blend_score=float("inf"))
    bundle = {"features": features[:-1] if case == "wrong_count" else features}
    monkeypatch.setattr(adm, "_load_swing_v3_models", lambda: (bundle, bundle, {
        "version": "legacy" if case == "wrong_version" else adm.SWING_DEFAULT_MODEL_VERSION}))
    monkeypatch.setattr(adm, "_recent_drive_pit_snapshots", lambda *a, **kw: (
        panel, "2026-12-23" if case == "stale" else target.isoformat()))
    monkeypatch.setattr(ca, "fetch_all_nse_corporate_actions", lambda **kw: pd.DataFrame({"symbol": ["A"]}))
    monkeypatch.setattr(adm, "_score_swing_v3_frame", lambda *a, **kw: (raw, target.isoformat()))
    store = MagicMock()
    store.upload_or_update.return_value = {"status": "ERROR"}
    monkeypatch.setattr(preopen, "GoogleDriveStore", lambda: store)
    with pytest.raises(RuntimeError):
        preopen.run_rebuild_scoring(target, output_dir=tmp_path)
    assert store.upload_or_update.call_count == (1 if case == "upload_failed" else 0)


def test_production_rebuild_targets_v31_and_preserves_morning_publication():
    root = Path(__file__).resolve().parent.parent
    wf = (root / ".github/workflows/nse_delivery_production_cycle.yml").read_text()
    assert 'python -u delivery_all_nse_prediction_cycle.py' not in wf
    assert 'python -u swing_v3_1_preopen_scoring.py --rebuild-snapshot-date "$TARGET_DATE"' in wf
    assert wf.index("Build current-day PIT snapshot") < wf.index("Require recent NSE EOD")
    assert wf.index("Require recent NSE EOD") < wf.index("Rebuild and persist V3.1-I base scores")
    assert "LIVE_TOP20_SWING_PICKS_LATEST.csv" not in wf
    assert "64 features per 5D and 10D model" in wf
    manual = (root / ".github/workflows/nse_delivery_morning_prediction.yml").read_text()
    assert "delivery_all_nse_prediction_cycle.py" not in manual
    assert 'swing_v3_1_preopen_scoring.py --rebuild-snapshot-date "$TARGET_DATE"' in manual
    assert "group: nse-delivery-production-cycle" in manual


def test_score_swing_v3_frame_adds_20d_support_and_daily_olcv(monkeypatch):
    from datetime import date
    from swing_v3_1_preopen_scoring import UNIVERSE_COLUMNS, swing_prediction_table

    panel = _synthetic_pit_panel(n_symbols=2, n_days=25, seed=7)
    # Force an older low outside the 20-day window and a known low inside it.
    sym0 = panel["symbol"].eq("SYM0")
    sym0_idx = panel.index[sym0].tolist()
    panel.loc[sym0_idx[0], "low"] = 10.0
    panel.loc[sym0_idx[-10], "low"] = 55.25
    panel.loc[sym0_idx[-1], ["open", "low", "close", "volume"]] = [120.5, 118.25, 121.75, 345678.0]
    # Use adj_low when available (simulating corporate-action adjusted lows).
    panel["adj_low"] = panel["low"]
    panel.loc[sym0_idx[-5], "adj_low"] = 52.10
    # Give SYM1 fewer than 20 sessions so its 20D support stays NaN.
    sym1_drop = panel.index[panel["symbol"].eq("SYM1")][:-10]
    panel = panel.drop(index=sym1_drop).reset_index(drop=True)

    seen_features = []

    class _DummyModel:
        horizon = 5

        def predict_proba(self, X):
            seen_features.append(list(X.columns))
            return np.column_stack([np.full(len(X), 0.4), np.full(len(X), 0.6)])

        def predict_z(self, X):
            return np.full(len(X), 0.25)

        def predict_return(self, X, sigma_daily=None):
            return np.full(len(X), 0.01)

    feats = list(FEATURES_SWING_EXTENDED)
    bundle = {"model": _DummyModel(), "features": feats}
    scored, dt_str = adm._score_swing_v3_frame(panel, bundle, bundle)

    assert dt_str == str(panel["date"].max().date())
    assert seen_features == [feats, feats]
    assert "support_price_20d" not in feats

    r0 = scored.loc[scored["symbol"].eq("SYM0")].iloc[0]
    assert r0["open"] == 120.5
    assert r0["low"] == 118.25
    assert r0["close"] == 121.75
    assert r0["volume"] == 345678.0
    assert r0["support_price_20d"] == 52.10

    r1 = scored.loc[scored["symbol"].eq("SYM1")].iloc[0]
    assert pd.isna(r1["support_price_20d"])

    # ca_review rows must mask multi-day support while keeping raw EOD OLCV.
    panel_ca = panel.copy()
    panel_ca["ca_review"] = panel_ca["symbol"].eq("SYM0")
    scored_ca, _ = adm._score_swing_v3_frame(panel_ca, bundle, bundle)
    r0_ca = scored_ca.loc[scored_ca["symbol"].eq("SYM0")].iloc[0]
    assert pd.isna(r0_ca["support_price_20d"])
    assert r0_ca["open"] == 120.5 and r0_ca["volume"] == 345678.0

    for col in ("open", "low", "close", "volume", "support_price_20d"):
        assert col in UNIVERSE_COLUMNS
    table = swing_prediction_table(scored.assign(eligible_rank=[1, 2]), dt_str)
    for col in ("open", "low", "close", "volume", "support_price_20d"):
        assert col in table.columns
    assert table.loc[table["symbol"].eq("SYM0"), "support_price_20d"].iloc[0] == 52.10

    # Verify predict_swing_v3_universe exposes them in by_symbol with NaN -> None.
    monkeypatch.setattr(adm, "_SWING_V3_UNIVERSE_CACHE", {})
    pre = scored.assign(
        is_tradable_swing=True, ca_review=False, delivery_pct=55.0,
        is_lower_circuit=False, is_upper_circuit=False, returns_7d=None,
    )
    meta = {
        "status": "READY", "version": adm.SWING_DEFAULT_MODEL_VERSION,
        "session_date": "2026-12-24", "selection_version": adm.SWING_SELECTION_VERSION,
        "outlook_status": "READY",
    }
    monkeypatch.setattr(adm, "_load_precomputed_swing_v3_universe", lambda: (pre, meta))
    res = adm.predict_swing_v3_universe(date(2026, 12, 28), pit_news=pd.DataFrame(), live_quotes={})
    assert res["by_symbol"]["SYM0"]["open"] == 120.5
    assert res["by_symbol"]["SYM0"]["low"] == 118.25
    assert res["by_symbol"]["SYM0"]["close"] == 121.75
    assert res["by_symbol"]["SYM0"]["volume"] == 345678.0
    assert res["by_symbol"]["SYM0"]["support_price_20d"] == 52.10
    assert res["by_symbol"]["SYM1"]["support_price_20d"] is None


@pytest.mark.parametrize("ca_review", [False, True])
def test_streamlit_selected_stock_shows_daily_olcv_and_20d_support(monkeypatch, ca_review):
    from streamlit.testing.v1 import AppTest

    row = {
        "eligible_rank": None if ca_review else 1, "rank": 1, "symbol": "RELIANCE",
        "open": 1245.5, "low": 1230.0, "close": 1260.0, "volume": 1234567.0,
        "support_price_20d": 1197.0, "blend_score": 0.42,
        "prob_up_5d": 0.58, "pred_ret_5d_pct": 1.4,
        "prob_up_10d": 0.56, "pred_ret_10d_pct": 2.1,
        "sigma_daily_pct": 1.8, "delivery_pct": 62.5,
        "ca_review": ca_review, "ca_last_ex_date": None,
        "gap_guard_status": "PASS", "news_guard_status": "PASS",
        "price_band_status": "EOD", "live_open_price": 1262.0,
        "live_gap_pct": 0.16, "live_open_provider": "NSE",
        "price_p50_7d": 1290.0, "price_p10_7d": 1220.0, "price_p90_7d": 1350.0,
        "net_return_7d_pct": 2.1, "mean_pnl_inr_7d": 210.0,
        "prob_net_profit_7d_pct": 61.0, "net_p10_7d_pct": -3.2,
        "dates_7d": 150, "returns_7d": None,
    }
    df = pd.DataFrame([row])
    monkeypatch.setattr(adm, "predict_swing_v3_universe", lambda *a, **kw: {
        "status": "READY", "version": "v3.1_xgb_gpu",
        "selection_version": "v4-predictions-1",
        "session_date": "2026-12-29", "eligible_count": 0 if ca_review else 1,
        "publication_status": "OPEN_VERIFIED",
        "outlook_status": "UNAVAILABLE",
        "universe": df, "top_picks": df.iloc[:0] if ca_review else df, "suppressed": df.iloc[:0],
        "by_symbol": {"RELIANCE": dict(row)},
    })
    root = Path(__file__).resolve().parent.parent
    at = AppTest.from_file(str(root / "app.py"), default_timeout=30)
    at.session_state["trading_workspace"] = "Delivery · 7 sessions"
    at.session_state["trading_selected_root"] = "RELIANCE"
    at.session_state["trading_refresh_revision"] = 999 if ca_review else 998
    at.run()
    assert list(at.exception) == []
    metrics = {m.label: (m.value, m.delta) for m in at.metric}
    assert metrics["Open"][0] == "₹1,245.50"
    assert metrics["Low"][0] == "₹1,230.00"
    assert metrics["Close"][0] == "₹1,260.00"
    assert metrics["Volume"][0] == "1,234,567"
    if ca_review:
        assert metrics["20D support"][0] == "—"
    else:
        assert metrics["20D support"] == ("₹1,197.00", "-5.00% vs close")

from swing_ui import (swing_model_label, swing_decision_label, swing_publication_label,
                      swing_allocation_label, swing_stock_allocation)
from swing_v3_1_i import VERSION


@pytest.mark.parametrize("component,breadth", [("G", 39.9), ("H", 40.0)])
def test_frozen_selection_labels(component, breadth):
    result = dict(status="READY", selection_version=VERSION,
                  adaptive_decision=dict(component=component, breadth_pct=breadth),
                  publication_status="PRELIMINARY", decision_timestamp="2026-12-31T03:05:00Z")
    assert swing_model_label(result) == "V3.1-I Guard"
    assert swing_decision_label(result).startswith(component)
    assert f"{breadth:.1f}%" in swing_decision_label(result)
    label = swing_publication_label(result)
    assert "31 Dec 2026" in label and "08:35 IST" in label and "open pending" in label
    result.update(publication_status="OPEN_VERIFIED")
    assert "verified" in swing_publication_label(result)
    result.update(selection_version="v4-predictions-1")
    assert "Legacy" in swing_model_label(result)
    assert not swing_decision_label(result)
    assert "Awaiting publication" in swing_model_label({"status": "UNAVAILABLE"})


def test_no_invented_weights_or_cash():
    assert swing_allocation_label(pd.DataFrame()) == ""
    assert "unavailable" in swing_allocation_label(pd.DataFrame({"i_weight_pct": [None]}))
    assert "unavailable" in swing_allocation_label(pd.DataFrame({"i_weight_pct": [101]}))
    assert swing_allocation_label(pd.DataFrame({"i_weight_pct": [5.] * 20})).endswith("Cash 0.0%")
    assert swing_allocation_label(pd.DataFrame({"i_weight_pct": [5.] * 17})).endswith("Cash 15.0%")
    assert "Not in model basket" in swing_stock_allocation({"i_sector": "IT", "i_weight_pct": np.nan})
    assert "5.00%" in swing_stock_allocation({"i_sector": "IT", "i_weight_pct": 5.})


def test_swing_trade_screen_uses_guard_and_single_table(monkeypatch):
    from streamlit.testing.v1 import AppTest
    import all_nse_delivery_model as adm

    day = "2026-12-30"
    row = dict(symbol="RELIANCE", eligible_rank=1, rank=1, open=1245.5, low=1230., close=1260.,
               volume=1234567., support_price_20d=1197., blend_score=.42,
               prob_up_5d=.58, pred_ret_5d_pct=1.4, prob_up_10d=.56, pred_ret_10d_pct=2.1,
               sigma_daily_pct=1.8, delivery_pct=62.5, ca_review=False, ca_last_ex_date=None,
               gap_guard_status="PASS", news_guard_status="PASS", price_band_status="EOD",
               live_open_price=1262., live_gap_pct=.16, live_open_provider="NSE",
               i_rank=1, i_sector="Energy", i_weight_pct=5., outlook_date=day)
    for n in (5, 7, 10):
        row.update({f"returns_{n}d": np.linspace(-2, 5, 1000),
                    f"price_p10_{n}d": 1220., f"price_p50_{n}d": 1290.,
                    f"price_p90_{n}d": 1350., f"dates_{n}d": 150})
    df = pd.DataFrame([row])
    result = dict(status="READY", version="v3.1_xgb_gpu", selection_version=VERSION,
                  session_date=day, eligible_count=1, publication_status="OPEN_VERIFIED",
                  outlook_status="READY", universe=df, top_picks=df, suppressed=df.iloc[:0],
                  decision_timestamp="2026-12-31T03:47:00Z",
                  adaptive_decision=dict(component="G", breadth_pct=39.9, completed=100),
                  by_symbol={"RELIANCE": row})
    monkeypatch.setattr(adm, "predict_swing_v3_universe", lambda *a, **kw: result)
    at = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=45)
    at.session_state["trading_workspace"] = "Delivery · 7 sessions"
    at.session_state["trading_selected_root"] = "RELIANCE"
    at.session_state["trading_refresh_revision"] = 1002
    # A previously selected technical mode must not reopen it.
    at.session_state["swing_outlook_view"] = "Relative ranking"
    at.run()
    assert not at.exception
    assert any("V3.1-I Guard" in x.value for x in at.markdown)
    assert any("G · Defensive" in x.value and "Cash 95.0%" in x.value for x in at.caption)
    assert any("31 Dec 2026" in x.value and "09:17 IST" in x.value for x in at.caption)
    assert at.radio(key="swing_outlook_view").options == ["5 sessions", "7 sessions", "10 sessions"]
    assert not any("research" in x.label.lower() or "retraining" in x.label.lower() for x in at.expander)
    assert "Blend score" not in [m.label for m in at.metric]
    assert "20D support" in [m.label for m in at.metric]
    html = "".join(x.proto.body for x in at.get("html"))
    assert html.count('aria-label="Swing delivery predictions"') == 1
    assert "Model weight" in html and "Rank change" in html and "#1 RELIANCE" in html
    assert "Sample dates" not in html


def test_stock_finder_opens_daily_table_for_selected_stock(monkeypatch):
    from streamlit.testing.v1 import AppTest
    import daily_ohlc_forecast
    import daily_ohlc_batch
    import data_fetcher
    import market_session_guard
    import persistent_store
    from unittest.mock import MagicMock
    from nse_trading_calendar import next_trading_day

    picks = pd.DataFrame({"symbol": ["RELIANCE", "TCS"], "eligible_rank": [1, 2], "close": [1200., 3100.]})
    snapshot = dict(status="READY", session_date="2026-12-31", top_picks=picks,
                    by_symbol=picks.set_index("symbol").to_dict("index"))
    monkeypatch.setattr(adm, "predict_swing_v3_universe", lambda *args, **kw: snapshot)
    as_of = pd.Timestamp.now(tz="Asia/Kolkata").date()
    monkeypatch.setattr(market_session_guard, "latest_completed_nse_session", lambda now: as_of)
    monkeypatch.setattr(data_fetcher, "get_historical", lambda *args, **kw: pd.DataFrame())

    # Mimic the one dated Parquet result published by the GitHub batch.
    # Do not bypass the real reader or allow the live UI to fit a model.
    def result(anchor):
        return dict(status="CALCULATED", as_of_date=as_of.isoformat(), forecasts=[
            dict(horizon=i, open=anchor+i, close=anchor+1+i, high=anchor+2+i, low=anchor-1+i,
                 validation_status="LOW_VALIDATION_SKILL") for i in range(1, 12)
        ])

    batch = pd.DataFrame([
        dict(symbol=s, session_date=as_of.isoformat(), schema_version=daily_ohlc_batch.SCHEMA_VERSION,
             result_json=json.dumps(result(anchor)))
        for s, anchor in [("RELIANCE", 1200), ("TCS", 3100)]
    ])
    store = MagicMock()
    store.root_id = "test-ohlc-root"
    folders = {("test-ohlc-root", "predictions"): "test-ohlc-predictions",
               ("test-ohlc-predictions", "daily_ohlc"): "test-ohlc-folder"}
    store._find_child.side_effect = lambda parent, name, *a, **kw: (
        {"id": folders[(parent, name)]} if (parent, name) in folders else None
    )
    files = store.service.files.return_value
    files.list.side_effect = lambda **kw: SimpleNamespace(execute=lambda: {"files": [
        dict(id="test-ohlc-parquet", name=daily_ohlc_batch.filename(as_of.isoformat()),
             modifiedTime="test-revision")
    ] if "'test-ohlc-folder'" in kw.get("q", "") else []})
    files.get_media.side_effect = lambda **kw: SimpleNamespace(
        execute=lambda: batch.to_parquet(index=False) if kw["fileId"] == "test-ohlc-parquet" else b""
    )
    monkeypatch.setattr(persistent_store, "GoogleDriveStore", lambda: store)

    def forbidden_fit(*args, **kw):
        pytest.fail("Streamlit must not fit daily OHLC models")

    monkeypatch.setattr(daily_ohlc_forecast, "forecast_next_sessions", forbidden_fit)
    monkeypatch.setattr(daily_ohlc_batch, "forecast_next_sessions", forbidden_fit)
    at = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=45)
    at.session_state["trading_workspace"] = "Stock Finder"
    at.session_state["trading_refresh_revision"] = 1003
    at.run()
    assert not at.exception
    at.selectbox(key="delivery_finder_pick").select("TCS")
    next(b for b in at.button if b.label == "Open forecast").click().run()
    assert not at.exception
    assert at.session_state["trading_selected_root"] == "TCS"
    assert any("Daily OHLC model" in c.value for c in at.caption)
    table = at.dataframe[0].value
    assert list(table) == ["Session", "Open", "Close", "High", "Low"]
    assert table.shape == (10, 5)
    assert table.iloc[0].tolist() == [next_trading_day(as_of), 3101, 3102, 3103, 3100]
    assert table.iloc[-1]["Open"] == 3110
    files.get_media.assert_any_call(fileId="test-ohlc-parquet")
