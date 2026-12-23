import json
from datetime import date

import numpy as np
import pandas as pd
import pytest

from monitor_blend_ma10_mom60_health import (
    _append_history_csv,
    _format_markdown_summary,
    classify_health,
    pick_fresher_csv,
    pick_fresher_json,
    run_health_check,
)


def test_classify_health_detects_healthy_watch_and_alert():
    base = {
        "performance": {
            "trailing_1m_21d": {"net_ret_pct": 2.0, "excess_ret_pct": 1.0},
            "trailing_3m_63d": {"net_ret_pct": 6.0, "excess_ret_pct": 3.0},
            "since_inception": {"current_dd_pct": -3.0},
        },
        "ic_10d_fwd": {
            "blend_ma10_mom60": {
                "trailing_1m_21d": {"mean_ic": 0.04},
                "trailing_3m_63d": {"mean_ic": 0.06},
            }
        },
        "data_quality": {
            "eligible_count": 1000,
            "delivery_coverage_pct": 100.0,
            "fno_overlap_count": 0,
            "max_target_weight_pct": 4.9,
        },
    }
    status, _ = classify_health(base)
    assert status == "HEALTHY"

    watch_case = json.loads(json.dumps(base))
    watch_case["performance"]["since_inception"]["current_dd_pct"] = -14.0
    status, reasons = classify_health(watch_case)
    assert status == "WATCH"
    assert any("-12%" in r for r in reasons)

    alert_case = json.loads(json.dumps(base))
    alert_case["data_quality"]["fno_overlap_count"] = 2
    status, reasons = classify_health(alert_case)
    assert status == "ALERT"
    assert any("fno_overlap_count" in r for r in reasons)


def test_run_health_check_on_synthetic_panel(tmp_path):
    dates = pd.bdate_range("2026-01-02", periods=110)
    adj_rows = []
    deliv_rows = []
    rng = np.random.default_rng(7)
    for i in range(60):
        uid = f"INE{i:06d}01_S{i:02d}"
        sym = f"S{i:02d}"
        price = 100.0
        for d in dates:
            ret = float(0.0005 + (0.002 if i < 20 else 0.0) + rng.normal(0, 0.01))
            open_p = price
            price = max(25.0, price * (1.0 + ret))
            adj_rows.append(
                {
                    "security_uid": uid,
                    "symbol": sym,
                    "date": d,
                    "series": "EQ",
                    "open": open_p,
                    "high": max(open_p, price),
                    "low": min(open_p, price),
                    "close": price,
                    "adj_open": open_p,
                    "adj_close": price,
                    "adv_20d_inr": 50_000_000.0,
                    "prev_trade_gap_days": 1,
                    "is_demerger_ex": False,
                    "is_rights_ex": False,
                    "is_return_clean": True,
                    "ret_total": ret,
                }
            )
            deliv_rows.append(
                {
                    "symbol": sym,
                    "date": d,
                    "delivery_pct": 75.0 if i < 20 else 45.0,
                }
            )

    adj_p = tmp_path / "adj.parquet"
    deliv_p = tmp_path / "deliv.parquet"
    fno_2026_p = tmp_path / "fno_2026.parquet"
    pd.DataFrame(adj_rows).to_parquet(adj_p, index=False)
    pd.DataFrame(deliv_rows).to_parquet(deliv_p, index=False)
    pd.DataFrame({"symbol": ["OTHER"], "date": [dates[-1]], "fno_available": [1]}).to_parquet(
        fno_2026_p, index=False
    )

    state_p = tmp_path / "state.json"
    state_p.write_text(
        json.dumps({"last_rebalance_date": "2026-05-01", "holdings": {}}),
        encoding="utf-8",
    )
    rep = run_health_check(
        inception_date=date(2026, 4, 15),
        lookback_days=200,
        adj_path=adj_p,
        deliv_path=deliv_p,
        fno_hist_path=tmp_path / "missing.parquet",
        fno_2026_path=fno_2026_p,
        state_path=state_p,
    )
    assert rep["weights_mutated"] is False
    assert rep["performance"]["since_inception"]["days"] > 20
    assert rep["performance_h20"]["since_inception"]["days"] > 20
    assert rep["ic_10d_fwd"]["blend_ma10_mom60"]["since_inception"]["mean_ic"] is not None
    assert rep["ic_20d_fwd"]["blend_ma10_mom60"]["since_inception"]["mean_ic"] is not None
    assert rep["data_quality"]["eligible_count"] == 60
    assert rep["data_quality"]["last_rebalance_date"] == "2026-05-01"

    md = _format_markdown_summary(rep)
    assert "Rolling OOS `20d` check" in md

    hist_csv = tmp_path / "health_history.csv"
    _append_history_csv(hist_csv, rep)
    _append_history_csv(hist_csv, rep)  # idempotent on same as_of_date
    hist_df = pd.read_csv(hist_csv)
    assert len(hist_df) == 1


def test_pick_fresher_json_prefers_newer_logical_date_over_local_mtime():
    local = {"as_of_date": "2026-12-15", "generated_at_utc": "2026-12-16T10:00:00+00:00"}
    drive = {"as_of_date": "2026-12-22", "generated_at_utc": "2026-12-22T20:31:00+00:00"}
    picked, src = pick_fresher_json(local, local_mtime=9999999999.0, drive_payload=drive, drive_mtime=100.0)
    assert picked["as_of_date"] == "2026-12-22"
    assert src == "Google Drive"

    # Same as_of_date breaks tie using generated_at_utc
    local_same = {"as_of_date": "2026-12-22", "generated_at_utc": "2026-12-22T18:00:00+00:00"}
    picked, src = pick_fresher_json(local_same, local_mtime=9999999999.0, drive_payload=drive, drive_mtime=100.0)
    assert picked["generated_at_utc"] == "2026-12-22T20:31:00+00:00"
    assert src == "Google Drive"

    # Offline Drive falls back cleanly to local
    picked, src = pick_fresher_json(local, local_mtime=100.0, drive_payload=None, drive_mtime=None)
    assert picked["as_of_date"] == "2026-12-15"
    assert src == "Local cache"

    # Missing local loads from Drive
    picked, src = pick_fresher_json(None, local_mtime=None, drive_payload=drive, drive_mtime=100.0)
    assert picked["as_of_date"] == "2026-12-22"
    assert src == "Google Drive"


def test_pick_fresher_csv_prefers_newer_signal_date_over_local_mtime():
    local_df = pd.DataFrame({"date": ["2026-12-15"], "symbol": ["AAA"]})
    drive_df = pd.DataFrame({"date": ["2026-12-22"], "symbol": ["BBB"]})

    picked, src = pick_fresher_csv(local_df, "Local cache", local_mtime=9999999999.0, drive_df=drive_df, drive_mtime=100.0)
    assert picked["symbol"].iloc[0] == "BBB"
    assert src == "Google Drive"

    picked, src = pick_fresher_csv(drive_df, "Local cache", local_mtime=100.0, drive_df=local_df, drive_mtime=9999999999.0)
    assert picked["symbol"].iloc[0] == "BBB"
    assert src == "Local cache"

    # No date column (e.g. trades CSV without date) falls back to mtime
    l_nodate = pd.DataFrame({"symbol": ["OLD"]})
    d_nodate = pd.DataFrame({"symbol": ["NEW"]})
    picked, src = pick_fresher_csv(l_nodate, "Local cache", local_mtime=100.0, drive_df=d_nodate, drive_mtime=200.0)
    assert picked["symbol"].iloc[0] == "NEW"
    assert src == "Google Drive"
