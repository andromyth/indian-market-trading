"""Integration tests for wiring the pooled multi-horizon v2 model into serving, dashboard, retrain, and promotion."""
from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import champion_model_api as api  # noqa: E402
import daily_cycle as D  # noqa: E402
import features_5m_v2 as F2  # noqa: E402
import horizon_serving as HS  # noqa: E402
import pretrain_pipeline as P  # noqa: E402
import promote_to_close_candidate as promo  # noqa: E402
import retrain_to_close_job as job  # noqa: E402
from slot_table import build_slot_table_rows  # noqa: E402
from synth_intraday import make_synth  # noqa: E402
from test_retrain_to_close_job import _write_local_inputs  # noqa: E402
from ui_charts import build_slot_trajectory_chart  # noqa: E402


def _fit_horizon_bundle(n_sessions: int = 90, n_symbols: int = 5, seed: int = 21):
    bars, mkt = make_synth(n_sessions=n_sessions, n_symbols=n_symbols, seed=seed)
    ub, _ = P.unify_bars(bars, None, stamp="close")
    tbl = F2.build_horizon_table_5m_v2(ub, mkt, None, None, [], True, 3, 0, True, 3, 200_000)
    feats = [*F2.FEATURES_5M_V2, *F2.HORIZON_FEATURES]
    z = P.prepare_target(
        tbl,
        feats,
        drop_flat=True,
        label_col="fr_slot",
        scale_col="exp_move_h",
        extra_cols=("horizon_min", "minutes_to_close"),
    )
    args = argparse.Namespace(
        holdout_sessions=12,
        min_train_sessions=40,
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
    res, bundle = P.run_target(z, feats, args)
    return bars, mkt, res, bundle


def test_ensure_close_stamped_5m_handles_open_and_close_stamped_sessions():
    open_idx = pd.date_range("2026-11-25 09:15", "2026-11-25 15:25", freq="5min", tz="Asia/Kolkata")
    close_idx = pd.date_range("2026-11-26 09:20", "2026-11-26 15:30", freq="5min", tz="Asia/Kolkata")
    raw = pd.DataFrame(
        {"Open": 100.0, "High": 101.0, "Low": 99.0, "Close": 100.5, "Volume": 1000.0},
        index=open_idx.append(close_idx),
    )
    out = HS.ensure_close_stamped_5m(raw)
    d1 = out.loc[out.index.date == pd.Timestamp("2026-11-25").date()]
    d2 = out.loc[out.index.date == pd.Timestamp("2026-11-26").date()]
    assert d1.index[0].strftime("%H:%M") == "09:20" and d1.index[-1].strftime("%H:%M") == "15:30"
    assert d2.index[0].strftime("%H:%M") == "09:20" and d2.index[-1].strftime("%H:%M") == "15:30"


def test_horizon_serving_populates_independent_per_slot_forecasts_and_renders_slot_table():
    bars, mkt, _, bundle = _fit_horizon_bundle()
    sym = bars[bars.symbol == "SYN01"].set_index("Timestamp")[["Open", "High", "Low", "Close", "Volume"]].sort_index()
    d0 = sorted(set(sym.index.floor("D")))[-1]
    d0 = d0.tz_convert("Asia/Kolkata") if d0.tzinfo else d0
    now = d0 + pd.Timedelta(hours=12, minutes=30)
    close_ts = d0 + pd.Timedelta(hours=15, minutes=30)
    all_slots = pd.date_range(d0 + pd.Timedelta(hours=9, minutes=15), close_ts, freq="5min")

    slots = []
    for ts in all_slots:
        item = {
            "slot_ist": ts.isoformat(),
            "slot_label": ts.strftime("%H:%M IST"),
            "horizon_minutes": int((close_ts - ts).total_seconds() // 60),
            "actual_price": float(sym.loc[ts, "Close"]) if (ts <= now and ts in sym.index) else (
                float(sym[sym.index.floor("D") == d0].iloc[0]["Open"]) if ts == all_slots[0] else None
            ),
            "is_upcoming": bool(ts >= now),
            "is_lagging": False,
        }
        if d0 + pd.Timedelta(hours=9, minutes=35) <= ts <= d0 + pd.Timedelta(hours=12, minutes=15):
            item["prediction"] = {
                "prediction_status": "PREDICTED",
                "signal": "HOLD",
                "probability_up": 0.51,
                "expected_return": 0.001,
                "predicted_price": 100.1,
            }
        slots.append(item)

    meta = HS.forecast_slots_with_horizon_bundle(
        bundle,
        sym,
        slots,
        champion_meta={"version": "v2026-12-01"},
        symbol="SYN01",
        market_df=mkt,
        now_ist=now,
    )
    assert meta["status"] == "OK"
    assert meta["model_family"] == "pooled_horizon_v2"
    assert meta["anchor_label"] == "12:30 IST"

    table = build_slot_table_rows(slots)
    assert len(table) == 76
    assert table.iloc[0]["Status"] == "OPEN_PRIOR"
    assert table.loc[table["Slot (IST)"] == "12:30 IST", "Status"].iloc[0].startswith("REPLAYED")
    future = table.loc[table["Status"].str.startswith("FORECAST +")]
    assert len(future) == 36  # 12:35 .. 15:30
    future_raw_prices = {
        round(float(s["forecast_prediction"]["predicted_price"]), 6)
        for s in slots
        if not s.get("prediction") and s.get("forecast_prediction")
        and str(s["forecast_prediction"].get("status_label", "")).startswith("FORECAST +")
    }
    assert len(future_raw_prices) > 10
    assert future["Target close"].nunique() > 10
    assert future.iloc[-1]["Target close"] == table.loc[table["Slot (IST)"] == "15:30 IST", "Target close"].iloc[0]
    assert build_slot_trajectory_chart(slots) is not None

    # Open-only path before the 09:20 bar closes
    open_only_slots = [
        {
            "slot_ist": ts.isoformat(),
            "slot_label": ts.strftime("%H:%M IST"),
            "horizon_minutes": int((close_ts - ts).total_seconds() // 60),
            "actual_price": float(sym[sym.index.floor("D") == d0].iloc[0]["Open"]) if ts == all_slots[0] else None,
        }
        for ts in all_slots
    ]
    prior_hist = sym.loc[sym.index < d0]
    open_meta = HS.forecast_slots_with_horizon_bundle(
        bundle,
        prior_hist,
        open_only_slots,
        champion_meta={"version": "v2026-12-01"},
        symbol="SYN01",
        market_df=mkt,
        now_ist=d0 + pd.Timedelta(hours=9, minutes=16),
    )
    assert open_meta["status"] == "OK"
    assert open_meta["anchor_label"] == "09:15 IST"
    assert open_meta["forecast_count"] == 76


def test_champion_model_api_supports_horizon_bundle_and_open_features(tmp_path):
    bars, mkt, res, bundle = _fit_horizon_bundle()
    store = D.LocalStore(tmp_path)
    buf = io.BytesIO()
    joblib.dump({"close": bundle}, buf)
    raw = buf.getvalue()
    import hashlib
    sha = hashlib.sha256(raw).hexdigest()
    store.write("versions/v1/bundle.joblib", raw)
    store.write(
        "champion.json",
        json.dumps(
            {
                "version": "v1",
                "trained_through": "2026-12-01",
                "bundle_path": "versions/v1/bundle.joblib",
                "bundle_sha256": sha,
                "target": "target_session_close",
                "feature_module": "features_5m_v2",
                "feature_count": len(bundle["features"]),
                "horizons": {"close": {"verdict": res["verdict"], "pass_streak": 3, "fail_streak": 0, "active": True, "thresholds": bundle["thresholds"]}},
            }
        ).encode(),
    )
    sym = bars[bars.symbol == "SYN01"].set_index("Timestamp")[["Open", "High", "Low", "Close", "Volume"]].sort_index()
    d0 = sorted(set(sym.index.floor("D")))[-1]
    now = (d0.tz_convert("Asia/Kolkata") if d0.tzinfo else d0) + pd.Timedelta(hours=11)
    api.configure(store, now=lambda: now)

    feats = api._latest_features(sym.loc[sym.index <= now], market_df=mkt, decision_timestamp=now)
    assert set(feats) == set(bundle["features"])
    clf, reg = api._models()
    X = pd.DataFrame([feats], columns=bundle["features"]).astype("float32")
    assert 0.0 <= float(clf.predict_proba(X)[0, 1]) <= 1.0
    assert np.isfinite(float(reg.predict(X)[0]))

    open_px = float(sym[sym.index.floor("D") == d0].iloc[0]["Open"])
    open_feats = api.open_features(sym.loc[sym.index < d0], d0, open_px)
    assert set(open_feats) == set(bundle["features"])
    open_pred = api.predict_open(sym.loc[sym.index < d0], d0, open_px)
    assert 0.0 <= open_pred["probability_up"] <= 1.0

    curve = api.predict_slot_curve(sym.loc[sym.index <= now], market_df=mkt, decision_timestamp=now)
    assert len(curve) == 54
    assert curve["target_price"].nunique() > 10


def test_promote_to_close_candidate_supports_horizon_bundle_metadata():
    from test_promote_to_close_candidate import MemoryStore

    candidate, champion = MemoryStore(), MemoryStore()
    deploy = {
        "features": ["f1", "k_steps"],
        "thresholds": {"buy_p": 0.6, "sell_p": 0.4, "min_edge": 0.0011},
        "feature_warmup": 0,
        "feature_module": "features_5m_v2",
        "feature_set": "v2",
        "target_mode": "zscore",
        "include_open": True,
        "horizon_model": True,
        "training_symbols": ["AAA"],
    }
    buf = io.BytesIO()
    joblib.dump({"close": deploy}, buf)
    bundle = buf.getvalue()
    rid = "20261201T000000Z"
    candidate.write(f"runs/{rid}/candidate_bundle.joblib", bundle)
    candidate.write(
        f"runs/{rid}/training_report.json",
        json.dumps(
            {
                "coverage": {"fno_available_share": 0.9},
                "result": {
                    "verdict": "PASS",
                    "gate": {"auc_lower_gt_0.5": True},
                    "holdout_auc": {"mean": 0.58, "lower": 0.54},
                    "holdout_auc_by_time_left": {},
                    "holdout_auc_by_horizon": {"5_to_15m": 0.51, "over_180m": 0.61},
                    "holdout_return_ic": 0.12,
                    "holdout_trading": {"mean_net_bps": 4.0, "se_bps": 1.0},
                    "tradability_check": {"verdict": "PASS", "holdout_trading": {"lower_net_bps": 5.0}},
                },
            }
        ).encode(),
    )
    candidate.write(
        "latest.json",
        json.dumps(
            {
                "run_id": rid,
                "training_verdict": "PASS",
                "trained_through": "2026-12-01",
                "training_sessions": 200,
                "candidate_bundle_sha256": promo._sha256(bundle),
            }
        ).encode(),
    )

    out = promo.promote(candidate, champion)
    assert out["decision"] == "PROMOTE"
    champ = json.loads(champion.read("champion.json"))
    assert champ["horizon_model"] is True
    assert champ["feature_set"] == "v2"
    assert champ["horizons"]["close"]["holdout_auc_by_horizon"] == {"5_to_15m": 0.51, "over_180m": 0.61}
    assert champ["horizons"]["close"]["holdout_return_ic"] == 0.12


def test_retrain_to_close_job_v2_and_also_horizon(tmp_path):
    symbols = tuple(f"H{i:02d}" for i in range(10))
    _write_local_inputs(tmp_path / "drive", symbols, n_sessions=60)
    out = tmp_path / "out"
    work = tmp_path / "work"
    code = job.main(
        [
            "--drive-root", str(tmp_path / "drive"),
            "--work-root", str(work),
            "--out", str(out),
            "--no-upload",
            "--universe", "fno",
            "--max-symbols", "10",
            "--sessions", "60",
            "--n-splits", "1",
            "--max-train-rows", "15000",
            "--cost", "0.0011",
            "--v2",
            "--also-horizon",
        ]
    )
    assert code == 0
    status = json.loads((work / "retrain_status.json").read_text())
    assert status["status"] in {"COMPLETED_PASS", "COMPLETED_FAIL"}
    assert "horizon_run" in status
    assert status["horizon_run"]["horizon_model"] is True
    assert status["horizon_run"]["status"] in {"COMPLETED_PASS", "COMPLETED_FAIL"}
    primary_bundle = joblib.load(out / "candidate_bundle.joblib")["close"]
    hz_bundle = joblib.load(tmp_path / "out_horizon" / "candidate_bundle.joblib")["close"]
    assert primary_bundle.get("horizon_model") is False
    assert hz_bundle.get("horizon_model") is True


def _cached_horizon_bundle_for_serving():
    if not hasattr(_cached_horizon_bundle_for_serving, "_val"):
        _cached_horizon_bundle_for_serving._val = _fit_horizon_bundle(n_sessions=70, n_symbols=3, seed=21)
    return _cached_horizon_bundle_for_serving._val


def test_horizon_serving_uses_slot_actuals_when_history_lacks_today_bars():
    bars, mkt, _, bundle = _cached_horizon_bundle_for_serving()
    sym = bars[bars.symbol == "SYN01"].set_index("Timestamp")[["Open", "High", "Low", "Close", "Volume"]].sort_index()
    d0 = sorted(set(sym.index.floor("D")))[-1]
    d0 = d0.tz_convert("Asia/Kolkata") if d0.tzinfo else d0
    now = d0 + pd.Timedelta(hours=11, minutes=31)
    latest_stored = d0 + pd.Timedelta(hours=11, minutes=25)
    close_ts = d0 + pd.Timedelta(hours=15, minutes=30)
    all_slots = pd.date_range(d0 + pd.Timedelta(hours=9, minutes=15), close_ts, freq="5min")

    slots = []
    for ts in all_slots:
        item = {
            "slot_ist": ts.isoformat(),
            "slot_label": ts.strftime("%H:%M IST"),
            "horizon_minutes": int((close_ts - ts).total_seconds() // 60),
            "actual_price": float(sym.loc[ts, "Close"]) if (ts <= latest_stored and ts in sym.index) else (
                float(sym[sym.index.floor("D") == d0].iloc[0]["Open"]) if ts == all_slots[0] else None
            ),
        }
        if all_slots[0] <= ts <= latest_stored:
            item["prediction"] = {
                "prediction_status": "PREDICTED",
                "signal": "HOLD",
                "probability_up": 0.51,
                "expected_return": 0.001,
                "predicted_price": 100.1,
            }
        slots.append(item)

    prior_hist = sym.loc[sym.index < d0]
    meta = HS.forecast_slots_with_horizon_bundle(
        bundle,
        prior_hist,
        slots,
        champion_meta={"version": "v2026-12-07"},
        symbol="SYN01",
        market_df=mkt.loc[mkt.index < d0],
        now_ist=now,
    )
    assert meta["status"] == "OK"
    assert meta["anchor_label"] == "11:25 IST"
    next_slot = next(s for s in slots if s["slot_label"] == "11:30 IST")
    assert next_slot["forecast_prediction"]["status_label"].startswith("FORECAST +5m · 11:25")


def test_stale_horizon_anchor_does_not_supersede_fresher_stored_prediction():
    bars, mkt, _, bundle = _cached_horizon_bundle_for_serving()
    sym = bars[bars.symbol == "SYN01"].set_index("Timestamp")[["Open", "High", "Low", "Close", "Volume"]].sort_index()
    d0 = sorted(set(sym.index.floor("D")))[-1]
    d0 = d0.tz_convert("Asia/Kolkata") if d0.tzinfo else d0
    now = d0 + pd.Timedelta(hours=11, minutes=31)
    latest_stored = d0 + pd.Timedelta(hours=11, minutes=25)
    close_ts = d0 + pd.Timedelta(hours=15, minutes=30)
    all_slots = pd.date_range(d0 + pd.Timedelta(hours=9, minutes=15), close_ts, freq="5min")

    slots = []
    for ts in all_slots:
        item = {
            "slot_ist": ts.isoformat(),
            "slot_label": ts.strftime("%H:%M IST"),
            "horizon_minutes": int((close_ts - ts).total_seconds() // 60),
            "actual_price": float(sym[sym.index.floor("D") == d0].iloc[0]["Open"]) if ts == all_slots[0] else None,
        }
        if ts == latest_stored:
            item["prediction"] = {
                "prediction_status": "PREDICTED",
                "signal": "HOLD",
                "probability_up": 0.51,
                "expected_return": 0.001,
                "reference_price": 100.0,
                "reference_price_source": "PREVIOUS_PREDICTED_CLOSE",
                "predicted_price": 100.1,
            }
        slots.append(item)

    prior_hist = sym.loc[sym.index < d0]
    meta = HS.forecast_slots_with_horizon_bundle(
        bundle,
        prior_hist,
        slots,
        champion_meta={"version": "v2026-12-07"},
        symbol="SYN01",
        market_df=mkt.loc[mkt.index < d0],
        now_ist=now,
    )
    assert meta["status"] == "STALE_ANCHOR"
    assert meta["anchor_label"] == "09:15 IST"
    future_slots = [s for s in slots if s["slot_label"] in {"11:30 IST", "15:30 IST"}]
    assert all("forecast_prediction" not in s for s in future_slots)


def test_first_step_forecasts_matches_curve_from_features_exactly():
    import session_table_v2 as T
    import slot_curve

    bars, mkt, _, bundle = _cached_horizon_bundle_for_serving()
    sym = bars[bars.symbol == "SYN01"].set_index("Timestamp")[["Open", "High", "Low", "Close", "Volume"]].sort_index()
    scorer = T.BundleScorer(bundle, sym, mkt)
    d0 = sorted(set(sym.index.floor("D")))[-1]
    d0 = d0.tz_convert("Asia/Kolkata") if d0.tzinfo else d0
    # Test across edge horizon lengths: left=1 (15:25), left=2 (15:20), left=3 (15:15), left=4 (15:10), larger (11:00)
    probe_times = [
        d0 + pd.Timedelta(hours=11, minutes=0),
        d0 + pd.Timedelta(hours=15, minutes=10),
        d0 + pd.Timedelta(hours=15, minutes=15),
        d0 + pd.Timedelta(hours=15, minutes=20),
        d0 + pd.Timedelta(hours=15, minutes=25),
    ]
    origins = []
    for ts in probe_times:
        px = float(sym.loc[ts, "Close"])
        origins.append((ts, scorer.table.loc[ts, scorer.base_names], px))
    batched = slot_curve.first_step_forecasts(bundle, origins)
    for ts, base_row, px in origins:
        single = slot_curve.curve_from_features(bundle, base_row, px).iloc[0]
        assert batched[ts]["target_price"] == pytest.approx(float(single["target_price"]), abs=1e-10)
        assert batched[ts]["p_up"] == pytest.approx(float(single["p_up"]), abs=1e-12)
        assert batched[ts]["exp_return"] == pytest.approx(float(single["exp_return"]), abs=1e-12)


def test_t_minus_5_target_price_remains_unchanged_when_t_arrives_replayed_or_predicted():
    bars, mkt, _, bundle = _cached_horizon_bundle_for_serving()
    sym = bars[bars.symbol == "SYN01"].set_index("Timestamp")[["Open", "High", "Low", "Close", "Volume"]].sort_index()
    d0 = sorted(set(sym.index.floor("D")))[-1]
    d0 = d0.tz_convert("Asia/Kolkata") if d0.tzinfo else d0
    close_ts = d0 + pd.Timedelta(hours=15, minutes=30)
    all_slots = pd.date_range(d0 + pd.Timedelta(hours=9, minutes=15), close_ts, freq="5min")
    t_prev = d0 + pd.Timedelta(hours=15, minutes=20)
    t_curr = d0 + pd.Timedelta(hours=15, minutes=25)

    def _make_slots(now_cutoff: pd.Timestamp, *, predicted_at_t: bool = False) -> list[dict]:
        out = []
        for ts in all_slots:
            actual = (
                float(sym[sym.index.floor("D") == d0].iloc[0]["Open"])
                if ts == all_slots[0]
                else (float(sym.loc[ts, "Close"]) if (ts <= now_cutoff and ts in sym.index) else None)
            )
            item = {
                "slot_ist": ts.isoformat(),
                "slot_label": ts.strftime("%H:%M IST"),
                "horizon_minutes": int((close_ts - ts).total_seconds() // 60),
                "actual_price": actual,
                "is_upcoming": bool(ts > now_cutoff),
                "is_lagging": False,
            }
            if predicted_at_t and ts == t_curr:
                item["prediction"] = {
                    "prediction_status": "PREDICTED",
                    "signal": "HOLD",
                    "probability_up": 0.62,
                    "expected_return": 0.015,
                    "reference_price": actual,
                    "predicted_price": actual * 1.015,
                }
            out.append(item)
        return out

    # Step 1: At T-5m (15:20), 15:25 is FORECAST +5m · 15:20 with some target price.
    slots_prev = _make_slots(t_prev)
    meta_prev = HS.forecast_slots_with_horizon_bundle(
        bundle, sym, slots_prev, champion_meta={"version": "v1"}, symbol="SYN01", market_df=mkt, now_ist=t_prev
    )
    assert meta_prev["status"] == "OK"
    df_prev = build_slot_table_rows(slots_prev)
    row_t_at_prev = df_prev.loc[df_prev["Slot (IST)"] == "15:25 IST"].iloc[0]
    assert row_t_at_prev["Status"].startswith("FORECAST +5m · 15:20")
    expected_target_at_t = row_t_at_prev["Target close"]

    # Step 2a: At T (15:25), T arrives as REPLAYED -> Target close for 15:25 MUST remain identical.
    slots_replayed = _make_slots(t_curr, predicted_at_t=False)
    meta_rep = HS.forecast_slots_with_horizon_bundle(
        bundle, sym, slots_replayed, champion_meta={"version": "v1"}, symbol="SYN01", market_df=mkt, now_ist=t_curr
    )
    assert meta_rep["status"] == "OK"
    df_rep = build_slot_table_rows(slots_replayed)
    row_t_rep = df_rep.loc[df_rep["Slot (IST)"] == "15:25 IST"].iloc[0]
    assert row_t_rep["Status"].startswith("REPLAYED")
    assert row_t_rep["Target close"] == expected_target_at_t

    # Step 2b: At T (15:25), T arrives as PREDICTED -> Target close for 15:25 MUST STILL remain identical.
    slots_pred = _make_slots(t_curr, predicted_at_t=True)
    meta_pred = HS.forecast_slots_with_horizon_bundle(
        bundle, sym, slots_pred, champion_meta={"version": "v1"}, symbol="SYN01", market_df=mkt, now_ist=t_curr
    )
    assert meta_pred["status"] == "OK"
    df_pred = build_slot_table_rows(slots_pred)
    row_t_pred = df_pred.loc[df_pred["Slot (IST)"] == "15:25 IST"].iloc[0]
    assert row_t_pred["Status"] == "PREDICTED"
    assert row_t_pred["Target close"] == expected_target_at_t


def test_horizon_forecast_origin_uses_slot_actual_price_when_bar_close_differs():
    bars, mkt, _, bundle = _cached_horizon_bundle_for_serving()
    sym = bars[bars.symbol == "SYN01"].set_index("Timestamp")[["Open", "High", "Low", "Close", "Volume"]].sort_index()
    d0 = sorted(set(sym.index.floor("D")))[-1]
    d0 = d0.tz_convert("Asia/Kolkata") if d0.tzinfo else d0
    now = d0 + pd.Timedelta(hours=15, minutes=20)
    close_ts = d0 + pd.Timedelta(hours=15, minutes=30)
    all_slots = pd.date_range(d0 + pd.Timedelta(hours=9, minutes=15), close_ts, freq="5min")

    # Simulate live quote snapshot at 15:20 differing from 5m bar Close by ₹1.20.
    bar_1520 = float(sym.loc[now, "Close"])
    live_quote_1520 = bar_1520 + 1.20
    slots = []
    for ts in all_slots:
        actual = (
            float(sym[sym.index.floor("D") == d0].iloc[0]["Open"])
            if ts == all_slots[0]
            else (live_quote_1520 if ts == now else (float(sym.loc[ts, "Close"]) if (ts < now and ts in sym.index) else None))
        )
        slots.append({
            "slot_ist": ts.isoformat(),
            "slot_label": ts.strftime("%H:%M IST"),
            "horizon_minutes": int((close_ts - ts).total_seconds() // 60),
            "actual_price": actual,
        })

    meta = HS.forecast_slots_with_horizon_bundle(
        bundle, sym, slots, champion_meta={"version": "v1"}, symbol="SYN01", market_df=mkt, now_ist=now
    )
    assert meta["status"] == "OK"
    s_1520 = next(s for s in slots if s["slot_label"] == "15:20 IST")
    s_1525 = next(s for s in slots if s["slot_label"] == "15:25 IST")
    s_1530 = next(s for s in slots if s["slot_label"] == "15:30 IST")
    assert s_1525["forecast_prediction"]["reference_price"] == pytest.approx(live_quote_1520)
    assert s_1530["forecast_prediction"]["reference_price"] == pytest.approx(live_quote_1520)
    assert s_1530["forecast_prediction"]["predicted_price"] == pytest.approx(
        s_1520["forecast_prediction"]["predicted_price"], rel=1e-6
    )
