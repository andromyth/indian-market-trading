from __future__ import annotations

import io
import json

import joblib
import pytest

import promote_to_close_candidate as promo


class MemoryStore:
    def __init__(self):
        self.data: dict[str, bytes] = {}

    def read(self, rel):
        return self.data.get(rel)

    def write(self, rel, data):
        self.data[rel] = data

    def stamp(self, rel):
        blob = self.data.get(rel)
        return None if blob is None else f"{len(blob)}"


def _bundle(tag="x"):
    deploy = {
        "tag": tag,
        "features": ["f1", "f2"],
        "thresholds": {"buy_p": 0.6, "sell_p": 0.4, "min_edge": 0.0011},
        "feature_warmup": 3,
        "feature_module": "features_5m",
        "training_symbols": ["AAA", "BBB"],
    }
    buf = io.BytesIO()
    joblib.dump({"close": deploy}, buf)
    return buf.getvalue()


def _seed(
    candidate,
    *,
    rid="20261122T000000Z",
    verdict="PASS",
    trained_through="2026-11-18",
    bundle=None,
    tradability_check="DEFAULT",
    execution=None,
):
    bundle = bundle or _bundle(f"{rid}-{trained_through}")
    if tradability_check == "DEFAULT":
        tc = {"verdict": "PASS", "holdout_trading": {"lower_net_bps": 12.0, "n": 150, "sessions": 20},
              "gross_concentration": {"top_symbols_gross_share": 0.35}}
    else:
        tc = tradability_check
    result = {
        "verdict": verdict,
        "gate": {"auc_lower_gt_0.5": True},
        "holdout_auc": {"mean": 0.55, "lower": 0.52},
        "holdout_auc_by_time_left": {},
        "holdout_trading": {"mean_net_bps": 3.0, "se_bps": 1.0},
        "tradability_check": tc,
    }
    if execution is not None:
        result["execution"] = execution
    candidate.write(f"runs/{rid}/candidate_bundle.joblib", bundle)
    candidate.write(
        f"runs/{rid}/training_report.json",
        json.dumps(
            {
                "coverage": {"fno_available_share": 0.9},
                "result": result,
            }
        ).encode(),
    )
    candidate.write(
        "latest.json",
        json.dumps(
            {
                "run_id": rid,
                "training_verdict": verdict,
                "trained_through": trained_through,
                "training_sessions": 500,
                "candidate_bundle_sha256": promo._sha256(bundle),
            }
        ).encode(),
    )
    return bundle


def test_fail_keeps_previous_pointer():
    candidate, champion = MemoryStore(), MemoryStore()
    _seed(candidate, verdict="FAIL")
    out = promo.promote(candidate, champion)
    assert out["decision"] == "KEEP_PREVIOUS"
    assert champion.read("champion.json") is None
    assert not any(k.startswith("versions/") for k in champion.data)


def test_pass_publishes_verified_bundle():
    candidate, champion = MemoryStore(), MemoryStore()
    bundle = _seed(candidate)
    out = promo.promote(candidate, champion)
    assert out["decision"] == "PROMOTE"
    assert out["active"] is False and out["pass_streak"] == 1
    champ = json.loads(champion.read("champion.json"))
    assert champ["bundle_sha256"] == promo._sha256(bundle)
    assert promo._sha256(champion.read(champ["bundle_path"])) == champ["bundle_sha256"]
    assert champ["horizons"]["close"]["active"] is False


def test_three_passes_activate_and_keep_streak():
    candidate, champion = MemoryStore(), MemoryStore()
    _seed(candidate, trained_through="2026-11-16")
    promo.promote(candidate, champion)
    _seed(candidate, rid="20261117T000000Z", trained_through="2026-11-17")
    promo.promote(candidate, champion)
    _seed(candidate, rid="20261118T000000Z", trained_through="2026-11-18")
    out = promo.promote(candidate, champion)
    assert out["pass_streak"] == 3 and out["active"] is True
    assert json.loads(champion.read("champion.json"))["horizons"]["close"]["active"] is True


def test_same_session_rerun_does_not_double_count():
    candidate, champion = MemoryStore(), MemoryStore()
    _seed(candidate, rid="a", trained_through="2026-11-18")
    promo.promote(candidate, champion)
    _seed(candidate, rid="b", trained_through="2026-11-18")
    out = promo.promote(candidate, champion)
    assert out["pass_streak"] == 1


def test_bundle_hash_mismatch_raises():
    candidate, champion = MemoryStore(), MemoryStore()
    _seed(candidate)
    latest = json.loads(candidate.read("latest.json"))
    latest["candidate_bundle_sha256"] = "0" * 64
    candidate.write("latest.json", json.dumps(latest).encode())
    with pytest.raises(RuntimeError, match="sha256 mismatch"):
        promo.promote(candidate, champion)


def test_already_promoted_is_idempotent():
    candidate, champion = MemoryStore(), MemoryStore()
    _seed(candidate)
    promo.promote(candidate, champion)
    before = champion.read("champion.json")
    out = promo.promote(candidate, champion)
    assert out["decision"] == "ALREADY_PROMOTED"
    assert champion.read("champion.json") == before


def test_dry_run_writes_nothing():
    candidate, champion = MemoryStore(), MemoryStore()
    _seed(candidate)
    out = promo.promote(candidate, champion, dry_run=True)
    assert out["decision"] == "DRY_RUN"
    assert champion.data == {}


def test_force_publishes_fail_but_stays_inactive():
    candidate, champion = MemoryStore(), MemoryStore()
    _seed(candidate, verdict="FAIL")
    out = promo.promote(candidate, champion, force=True)
    assert out["decision"] == "PROMOTE"
    assert out["active"] is False
    assert json.loads(champion.read("champion.json"))["horizons"]["close"]["verdict"] == "FAIL"


def test_scheduled_promotion_uses_exact_run_and_verified_session():
    candidate, champion = MemoryStore(), MemoryStore()
    _seed(candidate, rid="passing")
    status = json.loads(candidate.read("latest.json"))
    status["status"] = "COMPLETED_PASS"
    candidate.write("runs/passing/retrain_status.json", json.dumps(status).encode())
    candidate.write("latest.json", b'{"run_id":"later-failure","status":"FAILED"}')
    with pytest.raises(RuntimeError, match="promotion checks"):
        promo.promote(candidate, champion, run_id="passing", required_session="2026-11-19")
    assert not champion.data
    result = promo.promote(candidate, champion, run_id="passing", required_session="2026-11-18")
    assert result["decision"] == "PROMOTE"


def test_to_close_tradability_failure_and_missing_keep_previous():
    candidate, champion = MemoryStore(), MemoryStore()
    _seed(
        candidate,
        rid="fail-trad",
        tradability_check={"verdict": "FAIL", "holdout_trading": {"lower_net_bps": -4.28}},
    )
    out = promo.promote(candidate, champion)
    assert out["decision"] == "KEEP_PREVIOUS"
    assert out["tradability_passed"] is False
    assert out["active"] is False
    assert champion.read("champion.json") is None

    cand_missing, champ_missing = MemoryStore(), MemoryStore()
    _seed(cand_missing, rid="missing-trad", tradability_check=None)
    out_missing = promo.promote(cand_missing, champ_missing)
    assert out_missing["decision"] == "KEEP_PREVIOUS"
    assert out_missing["tradability_reason"] == "missing tradability_check"
    assert champ_missing.read("champion.json") is None

    status = json.loads(candidate.read("latest.json"))
    status["status"] = "COMPLETED_PASS"
    candidate.write("runs/fail-trad/retrain_status.json", json.dumps(status).encode())
    with pytest.raises(RuntimeError, match="tradability_check=FAIL"):
        promo.promote(candidate, champion, run_id="fail-trad", required_session="2026-11-18")


def test_execution_regime_change_resets_pass_streak():
    candidate, champion = MemoryStore(), MemoryStore()
    old_exec = {"cost_bps": 11.0, "entry_lag_bars": 0, "min_price": 0.0, "min_liquidity_quantile": 0.0, "long_only": False}
    new_exec = {"cost_bps": 35.0, "entry_lag_bars": 1, "min_price": 100.0, "min_liquidity_quantile": 0.5, "long_only": True}
    for i, day in enumerate(("2026-11-16", "2026-11-17", "2026-11-18")):
        _seed(candidate, rid=f"old-{i}", trained_through=day, execution=old_exec)
        out = promo.promote(candidate, champion)
    assert out["pass_streak"] == 3 and out["active"] is True

    _seed(candidate, rid="new-0", trained_through="2026-11-19", execution=new_exec)
    out_new = promo.promote(candidate, champion)
    assert out_new["decision"] == "PROMOTE"
    assert out_new["regime_changed"] is True
    assert out_new["pass_streak"] == 1
    assert out_new["active"] is False
    champ = json.loads(champion.read("champion.json"))
    assert champ["execution"] == new_exec
    assert champ["horizons"]["close"]["tradability_passed"] is True


def test_max_top_share_blocks_excessive_concentration():
    candidate, champion = MemoryStore(), MemoryStore()
    _seed(
        candidate,
        rid="conc",
        tradability_check={
            "verdict": "PASS",
            "holdout_trading": {"lower_net_bps": 25.0},
            "gross_concentration": {"top_symbols_gross_share": 0.69},
        },
    )
    out = promo.promote(candidate, champion, max_top_share=0.60)
    assert out["decision"] == "KEEP_PREVIOUS"
    assert out["tradability_passed"] is False
    assert "0.690" in out["tradability_reason"]
