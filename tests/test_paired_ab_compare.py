import json
from pathlib import Path

from scripts import paired_ab_compare as C


def _report(auc, net, hit, verdict="PASS"):
    return {
        "trained_through": "2026-12-01",
        "result": {
            "holdout_auc": {"mean": auc, "lower": auc - 0.01, "sessions": 60},
            "holdout_trading": {
                "mean_net_bps": net,
                "lower_net_bps": net - 20.0,
                "gross_hit_rate": hit,
                "n": 7000,
                "sessions": 60,
                "coverage": 0.014,
                "se_bps": 12.0,
            },
            "holdout_sessions": 60,
            "cv_sessions": 150,
            "feature_count": 80,
            "target_mode": "zscore",
            "verdict": verdict,
            "gate": {"auc_lower_gt_0.5": True},
        },
    }


def test_new_better_when_auc_and_net_improve():
    doc = C.compare(_report(0.5985, 270.0, 0.84), _report(0.6012, 300.0, 0.85),
                    label_old="old", label_new="new")
    assert doc["verdict"] == "NEW_BETTER"
    assert doc["delta"]["auc_mean"]["delta"] > 0
    assert doc["delta"]["net_bps_mean"]["delta"] > 0


def test_old_better_when_auc_and_net_degrade():
    doc = C.compare(_report(0.6012, 300.0, 0.85), _report(0.5985, 270.0, 0.84),
                    label_old="old", label_new="new")
    assert doc["verdict"] == "OLD_BETTER"


def test_mixed_when_auc_up_but_net_down():
    doc = C.compare(_report(0.5985, 270.0, 0.84), _report(0.6012, 197.8, 0.776),
                    label_old="old", label_new="new")
    assert doc["verdict"] == "MIXED"
    assert any("disagree" in note for note in doc["notes"])


def test_cli_writes_outputs(tmp_path: Path):
    old = tmp_path / "old.json"
    new = tmp_path / "new.json"
    old.write_text(json.dumps(_report(0.60, 200.0, 0.80)), encoding="utf-8")
    new.write_text(json.dumps(_report(0.61, 210.0, 0.81)), encoding="utf-8")
    out = tmp_path / "out"
    assert C.main(["--old", str(old), "--new", str(new), "--out", str(out)]) == 0
    assert (out / "comparison.json").is_file()
    assert "Paired champion A/B" in (out / "summary.md").read_text(encoding="utf-8")
