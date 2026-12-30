from datetime import date
import json
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

import backfill_missing_delivery_pit_snapshots as archive
import swing_g_retrain as g
import swing_v3_1_i as swing


def test_session_count_and_exit_boundary():
    dates = pd.bdate_range("2026-12-28", periods=31).strftime("%Y-%m-%d").tolist()
    registry = g.initial_registry()
    assert g.plan(registry, dates[:9]) == (False, [])
    assert g.plan(registry, dates[:10]) == (True, [])
    registry["last_fit"] = dates[9]
    registry["pending"] = [{"last_exit": dates[9]}]
    assert g.plan(registry, dates[:10]) == (False, [])
    assert not g.plan(registry, dates[:30])[1]
    assert g.plan(registry, dates)[1] == registry["pending"]


def test_training_serialization_and_forward_only():
    rng = np.random.default_rng(811)
    dates = pd.bdate_range("2026-01-01", periods=107)
    symbols = pd.read_csv(swing.DATA / "sectors.csv").groupby("sector").head(10).symbol.tolist()
    idx = pd.MultiIndex.from_product([dates, symbols], names=["date", "symbol"])
    price = 150 * np.exp(rng.normal(0, .01, (len(dates), len(symbols))).cumsum(axis=0)).ravel()
    frame = idx.to_frame(index=False).assign(
        open=price, high=price*1.02, low=price*.98, close=price,
        volume=1e6, delivery_pct=rng.uniform(10, 90, len(idx)), is_tradable_swing=True)
    data = g.dataset(frame[frame.date <= dates[-22]])
    candidate = g.fit(data)
    assert candidate["rows"] == (len(data[-1]) - 31)*len(symbols)
    assert candidate["last_training_signal"] == dates[-33].date().isoformat()
    assert len(candidate["trees"]) == 70 and len(candidate["features"]) == 36
    assert candidate["last_exit"] == dates[-22].date().isoformat()
    valid = dates[-21:-11].strftime("%Y-%m-%d").tolist()
    blends = {d: pd.Series(rng.normal(0, .1, len(symbols)), index=symbols) for d in valid}
    with pytest.raises(ValueError, match="overlap"):
        g.evaluate(data, candidate, [candidate["last_exit"], *valid[1:]], blends)
    with pytest.raises(ValueError, match="Incomplete"):
        g.evaluate(g.dataset(frame[frame.date < dates[-1]]), candidate, valid, blends)
    result = g.evaluate(g.dataset(frame), candidate, valid, blends)
    assert np.isfinite(list(result.values())).all()
    assert not g.better(result, result)
    assert not g.better(dict(result, rank_ic=1.), result)
    assert g.better(dict(result, rank_ic=1., mean_net_pct=10.), result)


def _fake_drive(monkeypatch):
    store = MagicMock()
    saved = {}

    def upload(path, remote, **kwargs):
        saved[remote] = path.read_bytes()
        return {"status": "OK", "size": len(saved[remote])}

    def download(remote, path):
        if remote.endswith(".parquet"):
            day = remote.split("_")[-1].removesuffix(".parquet")
            pd.DataFrame(dict(session_date=[day], symbol=["A"], blend_score=[.5],
                              model_version=["v3.1_xgb_gpu"])).to_parquet(path)
        elif remote in saved:
            path.write_bytes(saved[remote])
        else:
            raise FileNotFoundError

    store.upload_or_update.side_effect = upload
    monkeypatch.setattr(g, "_drive_download", download)
    monkeypatch.setattr(archive, "_resolve_folder", lambda *args: "daily")
    return store, saved


def test_fit_retry_promote_and_rollback(tmp_path, monkeypatch):
    store, saved = _fake_drive(monkeypatch)
    key = f"{g.SWING_V3_1_DRIVE_DIR}/{swing.G_REGISTRY}"
    dates = pd.bdate_range("2026-12-28", periods=31).strftime("%Y-%m-%d").tolist()
    store.list_folder.return_value = [{"name": f"DELIVERY_PIT_FEATURES_{d}.parquet"} for d in dates*2]
    monkeypatch.setattr(archive, "load_drive_inventory", lambda store: {"eod": set(map(date.fromisoformat, dates))})
    monkeypatch.setattr(g, "load_panel", lambda *a: None)
    monkeypatch.setattr(g, "dataset", lambda panel: None)
    candidates = [dict(swing.initial_g(), last_exit=dates[i], first_signal=dates[i+1],
                       rows=20000, last_training_signal="2026-12-09") for i in (9, 19, 29)]
    trainer = MagicMock(side_effect=candidates)
    monkeypatch.setattr(g, "fit", trainer)
    assert g.run(store, tmp_path, dates[8])["operation"] == "skip"
    for i in (9, 19, 29):
        assert g.run(store, tmp_path, dates[i])["operation"] == "fit"
        assert g.run(store, tmp_path, dates[i])["operation"] == "skip"
    assert trainer.call_count == 3
    assert json.loads(saved[key])["active"]["model"] == swing.initial_g()

    def metrics(_, model, window, blends):
        assert window == dates[10:20] == list(blends)
        win = model["last_exit"] == dates[9]
        return dict(rank_ic=.1 if win else .08, mean_net_pct=.2 if win else .1)

    monkeypatch.setattr(g, "evaluate", metrics)
    report = g.run(store, tmp_path, dates[-1])
    assert report["comparisons"][0]["decision"] == "PROMOTE"
    reg = json.loads(saved[key])
    assert reg["previous"]["model"] == swing.initial_g()
    assert swing.serving_g(dates[-2], lambda: reg) == swing.initial_g()
    assert swing.serving_g(dates[-1], lambda: reg) == candidates[0]
    assert g.run(store, tmp_path, dates[-1])["operation"] == "skip"
    assert g.run(store, tmp_path, dates[-1], rollback=True)["operation"] == "rollback"
    assert json.loads(saved[key])["active"]["model"] == swing.initial_g()
    assert json.loads(saved[key])["pending"] == []
    with pytest.raises(ValueError, match="previously"):
        g.run(store, tmp_path, dates[-1], rollback=True)


def test_reject_incomplete_and_invalid_releases(tmp_path, monkeypatch):
    reg = g.initial_registry()
    dates = pd.bdate_range("2027-01-04", periods=21).strftime("%Y-%m-%d").tolist()
    monkeypatch.setattr(g, "_drive_download", MagicMock(side_effect=FileNotFoundError))
    result = g.review(reg, swing.initial_g(), None, dates, dates[-1], tmp_path)
    assert result["decision"] == "KEEP" and reg == g.initial_registry()
    reg["active"]["model"]["features"] = []
    assert swing.serving_g(dates[-1], lambda: reg) == swing.initial_g()
    assert swing.serving_g(dates[-1], MagicMock(side_effect=OSError)) == swing.initial_g()
    store = MagicMock()
    store.upload_or_update.return_value = {"status": "FAILED"}
    with pytest.raises(RuntimeError, match="upload"):
        g.save(store, tmp_path, reg, dict(day=dates[-1], operation="fit"))
    assert store.upload_or_update.call_count == 1


def test_workflow_rebuild_precedes_g_job():
    root = Path(__file__).resolve().parents[1]
    wf = (root / ".github/workflows/nse_delivery_production_cycle.yml").read_text()
    assert wf.index("--rebuild-snapshot-date") < wf.index('echo "g_session=') < wf.index("swing_g_retrain.py --as-of")
    assert "needs: production-cycle" in wf and "swing_g_retrain.py --rollback" in wf
    assert "swing_g_retrain" not in (root / ".github/workflows/nse_delivery_swing_v3_1_preopen.yml").read_text()
