import json
from datetime import date

import numpy as np
import pandas as pd
import pytest

from monitor_blend_ma10_mom60_health import (
    _append_history_csv,
    classify_health,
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

    rep = run_health_check(
        inception_date=date(2026, 4, 15),
        lookback_days=200,
        adj_path=adj_p,
        deliv_path=deliv_p,
        fno_hist_path=tmp_path / "missing.parquet",
        fno_2026_path=fno_2026_p,
        state_path=tmp_path / "missing_state.json",
    )
    assert rep["weights_mutated"] is False
    assert rep["performance"]["since_inception"]["days"] > 20
    assert rep["ic_10d_fwd"]["blend_ma10_mom60"]["since_inception"]["mean_ic"] is not None
    assert rep["data_quality"]["eligible_count"] == 60

    hist_csv = tmp_path / "health_history.csv"
    _append_history_csv(hist_csv, rep)
    _append_history_csv(hist_csv, rep)  # idempotent on same as_of_date
    hist_df = pd.read_csv(hist_csv)
    assert len(hist_df) == 1
