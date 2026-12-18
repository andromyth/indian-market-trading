"""End-to-end orchestrator test: the frozen-bundle guard and a clean holdout run."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import backtest_5m_offline as B  # noqa: E402
from backtest_5m_fixtures import train_tiny_horizon_bundle, write_local_drive  # noqa: E402
from synth_intraday import make_synth  # noqa: E402


@pytest.fixture(scope="module")
def frozen(tmp_path_factory):
    """90 sessions, a bundle fit on the first 70, so the last 20 are genuinely unseen."""
    base = tmp_path_factory.mktemp("offline")
    bars, market = make_synth(n_sessions=90, n_symbols=3, seed=19)
    drive = base / "drive"
    info = write_local_drive(drive, bars, market)
    bundle = base / "candidate_bundle.joblib"
    deploy = train_tiny_horizon_bundle(bars, market, bundle, train_sessions=70)
    train_dates = sorted({str(d)[:10] for d in bars["Timestamp"].dt.date.unique()})[:70]
    return {
        "base": base,
        "drive": drive,
        "bundle": bundle,
        "info": info,
        "deploy": deploy,
        "trained_through": train_dates[-1],
    }


def test_frozen_bundle_runs_clean_holdout(frozen):
    work = frozen["base"] / "work_clean"
    doc = B.run(
        work,
        drive_root=frozen["drive"],
        bundle_file=frozen["bundle"],
        sessions=90,
        holdout_sessions=20,
        max_symbols=3,
    )
    assert doc["holdout_clean"] is True
    assert doc["bundle"]["trained_through"] == frozen["trained_through"]
    assert doc["settings"]["holdout_start"] > frozen["trained_through"]
    assert doc["data"]["indstocks_fetch"] is False
    assert doc["data"]["native_5m_backfill_called"] is False
    assert doc["verdict"]["verdict"] in {"PASS", "FAIL"}
    assert (work / "run.json").is_file()

    summary = json.loads((Path(doc["out_dir"]) / "summary.json").read_text())
    assert summary["holdout_clean"] is True
    assert summary["trained_through"] == frozen["trained_through"]
    assert "in_sample_warning" not in summary


def test_guard_rejects_a_bundle_that_saw_the_holdout(frozen):
    work = frozen["base"] / "work_blocked"
    with pytest.raises(RuntimeError, match="in-sample"):
        B.run(
            work,
            drive_root=frozen["drive"],
            bundle_file=frozen["bundle"],
            sessions=90,
            trained_through="2000-01-01",  # cannot override the later embedded training date
            holdout_sessions=30,  # holdout starts at session 61, inside the fit window (1..70)
            max_symbols=3,
        )
    # the guard fires before the expensive replay, so no ledger was written
    assert not (work / "ledger").exists()


def test_allow_in_sample_records_the_warning(frozen):
    work = frozen["base"] / "work_forced"
    doc = B.run(
        work,
        drive_root=frozen["drive"],
        bundle_file=frozen["bundle"],
        sessions=90,
        holdout_sessions=30,
        max_symbols=3,
        allow_in_sample=True,
    )
    assert doc["holdout_clean"] is False
    assert doc["verdict"]["verdict"] == "FAIL"
    assert "holdout_not_out_of_sample" in doc["verdict"]["failed"]
    summary = json.loads((Path(doc["out_dir"]) / "summary.json").read_text())
    assert "in_sample_warning" in summary


def test_candidate_metadata_prefers_retrain_status_then_report():
    deploy = {"horizon_model": True, "version": "bundle-v"}
    status = B.candidate_metadata({"retrain_status": {"trained_through": "2026-05-01", "run_id": "r1"}}, deploy)
    assert status["trained_through"] == "2026-05-01"
    assert status["version"] == "bundle-v"

    # the horizon retrain writes retrain_horizon_status.json, which wins over the to-close one
    both = B.candidate_metadata(
        {
            "retrain_horizon_status": {"trained_through": "2026-05-02"},
            "retrain_status": {"trained_through": "2026-05-01"},
        },
        {"horizon_model": True},
    )
    assert both["trained_through"] == "2026-05-02"

    report = B.candidate_metadata({"training_report": {"data": {"last_session": "2026-04-30"}}}, deploy)
    assert report["trained_through"] == "2026-04-30"

    # malformed sidecars must not crash the guard; it fails closed later instead
    broken = B.candidate_metadata({"training_report": "{not json", "retrain_status": "nope"}, deploy)
    assert broken["trained_through"] is None
    assert broken["horizon_model"] is True


def test_download_bundle_records_the_candidate_sha(tmp_path, monkeypatch):
    import daily_cycle

    class Store:
        def read(self, rel):
            if rel.endswith("candidate_bundle.joblib"):
                return b"not-a-real-bundle"
            if rel.endswith("retrain_horizon_status.json"):
                return json.dumps(
                    {"trained_through": "2026-04-30", "candidate_bundle_sha256": "deadbeef"}
                )
            return None

    monkeypatch.setattr(daily_cycle, "make_drive_store", lambda prefix: Store())

    path, meta = B.download_bundle("models/horizon", tmp_path, run_id="r1")

    assert path.read_bytes() == b"not-a-real-bundle"
    assert meta["bundle_sha256"] == "deadbeef"
    assert meta["retrain_horizon_status"]["trained_through"] == "2026-04-30"


def test_upload_report_skips_empty_and_writes_latest(tmp_path, monkeypatch):
    import persistent_store

    class FakeStore:
        calls: list[tuple[str, str, str]] = []

        def upload_or_update(self, path, remote, mime_type="application/octet-stream", **kwargs):
            FakeStore.calls.append((Path(path).name, remote, mime_type))
            return {"status": "OK"}

    monkeypatch.setattr(persistent_store, "GoogleDriveStore", FakeStore)
    out = tmp_path / "analysis"
    out.mkdir()
    (out / "summary.json").write_text("{}", encoding="utf-8")
    (out / "verdict.json").write_text("{}", encoding="utf-8")
    (out / "equity.parquet").write_bytes(b"not-empty")
    (out / "lead_time.parquet").write_bytes(b"")  # an empty artifact must not be uploaded

    run_doc = {
        "run_id": "20260101T000000Z",
        "finished_at_utc": "2026-01-01T00:00:00+00:00",
        "holdout_clean": True,
        "bundle": {"trained_through": "2025-12-31"},
    }
    result = B.upload_report(out, run_doc, prefix="production_data/backtests/intraday_5m")

    assert [name for name, _, _ in FakeStore.calls] == [
        "summary.json",
        "verdict.json",
        "equity.parquet",
        "latest.json",
    ]
    base = "production_data/backtests/intraday_5m/runs/20260101T000000Z"
    assert result["remote_base"] == base
    assert FakeStore.calls[0][1] == f"{base}/summary.json"
    assert FakeStore.calls[-1][1] == "production_data/backtests/intraday_5m/latest.json"
    assert (out / "latest.json").is_file()

    # The cutoff autorun dedupes on these exact fields, so keep the contract explicit.
    latest = json.loads((out / "latest.json").read_text(encoding="utf-8"))
    assert latest["bundle"]["trained_through"] == "2025-12-31"
    assert latest["finished_at_utc"] and latest["holdout_clean"] is True
    assert latest["updated_at_utc"]


def test_cli_entrypoint_runs_and_reports_failures(frozen, tmp_path):
    work = tmp_path / "cli_work"
    rc = B.main([
        "--work-root", str(work),
        "--drive-root", str(frozen["drive"]),
        "--bundle-file", str(frozen["bundle"]),
        "--sessions", "90",
        "--holdout-sessions", "20",
        "--max-symbols", "3",
        "--no-upload",
    ])
    assert rc == 0
    run = json.loads((work / "run.json").read_text(encoding="utf-8"))
    assert run["holdout_clean"] is True
    assert run["mode"] == "local"

    calendar = json.loads((Path(run["out_dir"]) / "calendar.json").read_text(encoding="utf-8"))
    assert calendar["session_count"] == len(calendar["session_dates"])
    assert calendar["holdout_start"] == run["settings"]["holdout_start"]
    assert calendar["holdout_start"] == calendar["session_dates"][-calendar["holdout_sessions"]]
    assert calendar["partial_sessions_excluded"] == []
    assert calendar["session_close_ist"] == "15:30"

    out_dir = Path(run["out_dir"])
    leakage = json.loads((out_dir / "leakage.json").read_text(encoding="utf-8"))
    assert leakage["ok"] is True, leakage
    verdict = json.loads((out_dir / "verdict.json").read_text(encoding="utf-8"))
    assert verdict["checks"]["no_lookahead"] is True
    assert "lookahead_detected" not in verdict["failed"]
    universe = json.loads((out_dir / "universe.json").read_text(encoding="utf-8"))
    assert universe["symbols"] == 3
    assert universe["stable_symbols"] >= 1

    blocked = tmp_path / "cli_blocked"
    rc = B.main([
        "--work-root", str(blocked),
        "--drive-root", str(frozen["drive"]),
        "--bundle-file", str(frozen["bundle"]),
        "--sessions", "90",
        "--holdout-sessions", "30",
        "--max-symbols", "3",
        "--no-upload",
    ])
    assert rc == 1
    assert not (blocked / "run.json").exists()


def test_to_close_bundle_is_rejected_unless_forced(frozen):
    import joblib

    payload = joblib.load(frozen["bundle"])
    to_close = dict(payload["close"])
    to_close["horizon_model"] = False
    to_close.pop("base_features", None)
    path = frozen["base"] / "to_close.joblib"
    joblib.dump({"close": to_close}, path)
    with pytest.raises(RuntimeError, match="horizon-model"):
        B.run(frozen["base"] / "work_to_close", drive_root=frozen["drive"], bundle_file=path,
              sessions=90, holdout_sessions=20, max_symbols=3)
