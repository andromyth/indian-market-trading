"""A per-slot forecast bundle must reach the dashboard on forecast quality, not on the trading gate.

Before this change promotion required the net-of-cost trading verdict to PASS, so a horizon bundle that forecast prices sensibly
but could not clear transaction costs was never written to production_data/all_nse_horizon_champion. The dashboard then had nothing
to load and showed the carried LATEST rows (one Target close for every future slot). BUY/SELL stay governed by the trading gate:
a promoted bundle with a FAIL trading verdict still produces HOLD signals."""
from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pretrain_pipeline as P  # noqa: E402
import promote_to_close_candidate as promo  # noqa: E402
import session_table_v2 as T  # noqa: E402
import slot_table  # noqa: E402
from test_promote_to_close_candidate import MemoryStore  # noqa: E402


def _candidate(result: dict, *, horizon: bool = True, trading_verdict: str = "FAIL", gate: str = "FAIL"):
    deploy = {"features": ["f1", "k_steps"], "thresholds": {"buy_p": 0.6, "sell_p": 0.4, "min_edge": 0.0011},
              "feature_warmup": 0, "feature_module": "features_5m_v2", "feature_set": "v2", "target_mode": "zscore",
              "include_open": True, "horizon_model": horizon, "gate": gate, "training_symbols": ["AAA"]}
    buf = io.BytesIO()
    joblib.dump({"close": deploy}, buf)
    bundle = buf.getvalue()
    cand, champ = MemoryStore(), MemoryStore()
    rid = "20261203T000000Z"
    cand.write(f"runs/{rid}/candidate_bundle.joblib", bundle)
    cand.write(f"runs/{rid}/training_report.json", json.dumps({"coverage": {}, "result": {"verdict": trading_verdict, **result}}).encode())
    cand.write("latest.json", json.dumps({"run_id": rid, "training_verdict": trading_verdict, "trained_through": "2026-12-02",
                                          "training_sessions": 220, "candidate_bundle_sha256": promo._sha256(bundle)}).encode())
    return cand, champ, deploy


GOOD = {"forecast_verdict": "PASS", "holdout_auc": {"mean": 0.52, "lower": 0.49}}


def test_horizon_bundle_failing_only_the_trading_gate_is_promoted_and_signals_stay_held():
    cand, champ, deploy = _candidate(GOOD)
    out = promo.promote(cand, champ)
    assert out["decision"] == "PROMOTE" and out["verdict"] == "FAIL" and out["forecast_verdict"] == "PASS"
    meta = json.loads(champ.read("champion.json"))
    assert meta["horizon_model"] is True and meta["horizons"]["close"]["forecast_verdict"] == "PASS"
    assert meta["horizons"]["close"]["verdict"] == "FAIL" and meta["horizons"]["close"]["active"] is False
    pol = T.Policy.from_bundle(deploy)                                    # the bundle's own gate is still FAIL
    assert pol.active is False and T.signal_for(0.9, 0.01, pol) == "HOLD"


def test_horizon_bundle_passing_headline_but_failing_tradability_holds_signals():
    cand, champ, _ = _candidate(
        {
            **GOOD,
            "tradability_check": {"verdict": "FAIL", "holdout_trading": {"lower_net_bps": -4.28}},
        },
        trading_verdict="PASS",
        gate="PASS",
    )
    latest = json.loads(cand.read("latest.json"))
    latest["status"] = "COMPLETED_PASS"
    cand.write("latest.json", json.dumps(latest).encode())
    cand.write(f"runs/{latest['run_id']}/retrain_horizon_status.json", json.dumps(latest).encode())
    out = promo.promote(cand, champ, run_id=latest["run_id"], required_session="2026-12-02")
    assert out["decision"] == "PROMOTE"
    assert out["forecast_verdict"] == "PASS"
    assert out["raw_trading_verdict"] == "PASS"
    assert out["tradability_passed"] is False
    assert out["verdict"] == "FAIL"
    assert out["active"] is False
    assert out["signals_active"] is False
    assert out["pass_streak"] == 0
    meta = json.loads(champ.read("champion.json"))
    assert meta["horizons"]["close"]["tradability_passed"] is False
    assert meta["horizons"]["close"]["active"] is False


def test_horizon_bundle_failing_the_forecast_gate_is_not_promoted():
    cand, champ, _ = _candidate({"forecast_verdict": "FAIL", "holdout_auc": {"mean": 0.44, "lower": 0.40}})
    out = promo.promote(cand, champ)
    assert out["decision"] == "KEEP_PREVIOUS" and champ.read("champion.json") is None


def test_candidate_from_before_the_forecast_gate_existed_is_judged_from_its_holdout_auc():
    ok, champ, _ = _candidate({"holdout_auc": {"mean": 0.505, "lower": 0.48}, "holdout_p_range": [0.45, 0.58]})
    assert promo.promote(ok, champ)["decision"] == "PROMOTE"
    bad, champ2, _ = _candidate({"holdout_auc": {"mean": 0.43, "lower": 0.41}, "holdout_p_range": [0.45, 0.58]})
    assert promo.promote(bad, champ2)["decision"] == "KEEP_PREVIOUS"
    unknown, champ3, _ = _candidate({})
    assert promo.promote(unknown, champ3)["decision"] == "KEEP_PREVIOUS"      # nothing to judge from: fail closed


def test_to_close_candidate_still_requires_the_trading_gate():
    cand, champ, _ = _candidate(GOOD, horizon=False)
    assert promo.promote(cand, champ)["decision"] == "KEEP_PREVIOUS"
    ok, champ2, _ = _candidate(
        {**GOOD, "tradability_check": {"verdict": "PASS", "holdout_trading": {"lower_net_bps": 15.0}}},
        horizon=False,
        trading_verdict="PASS",
        gate="PASS",
    )
    assert promo.promote(ok, champ2)["decision"] == "PROMOTE"


def test_display_gate_accepts_sensible_and_shrunk_forecasts_and_rejects_harmful_ones():
    rng = np.random.default_rng(0)
    z = rng.normal(0, 1, 4000)
    auc = {"mean": 0.53, "lower": 0.50}
    p = np.full(4000, 0.5)
    checks, r2 = P.forecast_display_gate(auc, p, z, 0.3 * z + rng.normal(0, 0.1, 4000))
    assert all(checks.values()) and r2 > 0
    checks, r2 = P.forecast_display_gate(auc, p, z, np.zeros(4000))                 # shrunk to "no change": harmless
    assert all(checks.values()) and abs(r2) < 1e-9
    checks, r2 = P.forecast_display_gate(auc, p, z, 2.0 * rng.normal(0, 1, 4000))   # confident noise
    assert checks["not_worse_than_no_change"] is False
    checks, _ = P.forecast_display_gate({"mean": 0.45, "lower": 0.41}, p, z, 0.0 * z)
    assert checks["auc_not_below_chance"] is False
    checks, _ = P.forecast_display_gate(auc, np.array([np.nan] * 4000), z, 0.0 * z)
    assert checks["finite_outputs"] is False


def test_carried_rows_say_why_no_independent_forecast_exists():
    meta = {"status": "NO_HISTORY", "forecast_count": 0, "horizon_bundle_reason": "production_data/all_nse_horizon_champion: champion.json missing"}
    reason = slot_table.carry_reason(meta)
    assert reason.startswith("NO_INDEPENDENT_FORECAST") and "champion.json missing" in reason and len(reason) <= 90
    assert slot_table.carry_reason({"status": "OK", "forecast_count": 12}) == ""
    slots = [
        {"slot_ist": "2026-12-03T12:05:00+05:30", "slot_label": "12:05 IST", "horizon_minutes": 205, "prediction": {
            "prediction_status": "PREDICTED", "probability_up": 0.46, "expected_return": -0.0005, "horizon_minutes": 205,
            "reference_price": 298.9, "predicted_price": 298.75, "signal": "HOLD"}, "actual_price": 298.9},
        {"slot_ist": "2026-12-03T12:10:00+05:30", "slot_label": "12:10 IST", "horizon_minutes": 200, "actual_price": 298.4,
         "carried_prediction": {"probability_up": 0.46, "expected_return": -0.0005, "horizon_minutes": 205, "reference_price": 298.9,
                                "predicted_price": 298.75}, "carried_from_label": "12:05 IST", "carried_reason": reason},
    ]
    rows = slot_table.build_slot_table_rows(slots)
    status = rows["Status"].iloc[1]
    assert status.startswith("LATEST · 12:05 IST") and "NO_INDEPENDENT_FORECAST" in status
    plain = [dict(slots[0]), {k: v for k, v in slots[1].items() if k != "carried_reason"}]
    assert slot_table.build_slot_table_rows(plain)["Status"].iloc[1] == "LATEST · 12:05 IST"
