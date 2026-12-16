import numpy as np
import pandas as pd
import pytest

from generate_blend_ma10_mom60_targets import (
    build_trade_blotter,
    compute_inv_vol_weights,
    select_top_n_with_hysteresis,
)


def test_compute_inv_vol_weights_caps_at_max_weight_and_sums_to_one():
    vols = pd.Series([0.005] + [0.04] * 39)
    w = compute_inv_vol_weights(vols, max_weight=0.05)
    assert len(w) == 40
    assert w.sum() == pytest.approx(1.0)
    assert w.max() <= 0.05 + 1e-9
    assert w[0] == pytest.approx(0.05)


def test_select_top_n_with_hysteresis_keeps_held_within_exit_rank():
    # 10 stocks ranked 1..10; enter_n=3, exit_rank=6
    df = pd.DataFrame(
        {
            "security_uid": [f"S{i}" for i in range(1, 11)],
            "symbol": [f"SYM{i}" for i in range(1, 11)],
            "blend_ma10_mom60": np.linspace(1.0, 0.1, 10),
        }
    )
    # S5 is inside exit_rank=6 -> kept; S8 is outside exit_rank=6 -> dropped; filled to enter_n=3 with S1, S2
    out = select_top_n_with_hysteresis(df, held_uids=["S5", "S8"], enter_n=3, exit_rank=6)
    assert set(out["security_uid"]) == {"S1", "S2", "S5"}
    assert bool(out.loc[out["security_uid"] == "S5", "was_held"].iloc[0]) is True


def test_build_trade_blotter_classifies_buy_sell_reweight_hold():
    target_df = pd.DataFrame(
        {
            "security_uid": ["U1", "U2", "U3"],
            "symbol": ["SYM1", "SYM2", "SYM3"],
            "rank": [1, 2, 3],
            "close": [100.0, 200.0, 50.0],
            "adv_20d_inr": [50_000_000.0] * 3,
            "deliv_ma10": [65.0, 62.0, 60.0],
            "ret_60": [0.25, 0.15, 0.10],
            "blend_ma10_mom60": [0.95, 0.90, 0.85],
            "target_weight": [0.50, 0.30, 0.20],
        }
    )
    current = {
        "U2": {"symbol": "SYM2", "weight": 0.301, "close": 200.0, "adv_20d_inr": 50_000_000.0},
        "U3": {"symbol": "SYM3", "weight": 0.50, "close": 50.0, "adv_20d_inr": 50_000_000.0},
        "U4": {"symbol": "SYM4", "weight": 0.199, "close": 100.0, "adv_20d_inr": 50_000_000.0},
    }
    blotter = build_trade_blotter(target_df, current, capital_inr=1_000_000.0, min_trade_delta_wt=0.0025)
    actions = dict(zip(blotter["security_uid"], blotter["action"]))
    assert actions == {"U1": "BUY", "U2": "HOLD", "U3": "REWEIGHT", "U4": "SELL"}
    seqs = blotter[blotter["action"] != "HOLD"]["exec_sequence"].tolist()
    assert seqs == ["1_SELL_EXIT", "2_SELL_TRIM", "4_BUY_NEW"]


def test_normalize_udiff_cash_rows_filters_ine01_and_deduplicates():
    from generate_blend_ma10_mom60_targets import _normalize_udiff_cash_rows

    raw = pd.DataFrame(
        {
            "symbol": ["ABC", "ABC", "ETF1", "RE1"],
            "date": ["2026-12-16"] * 4,
            "series": ["BE", "EQ", "EQ", "BE"],
            "ISIN": ["INE123A01011", "INE123A01011", "INF123A01011", "INE123A20011"],
            "open": [100.0, 101.0, 50.0, 10.0],
            "high": [105.0, 106.0, 51.0, 11.0],
            "low": [99.0, 100.0, 49.0, 9.0],
            "close": [102.0, 103.0, 50.5, 10.5],
            "ltp": [102.0, 103.0, 50.5, 10.5],
            "prev_close": [100.0, 100.0, 50.0, 10.0],
            "volume": [1000, 2000, 5000, 100],
            "traded_value": [1e5, 2e5, 2.5e5, 1e3],
            "num_trades": [10, 20, 30, 5],
        }
    )
    out = _normalize_udiff_cash_rows(raw)
    assert len(out) == 1
    assert out.iloc[0]["symbol"] == "ABC"
    assert out.iloc[0]["series"] == "EQ"
    assert out.iloc[0]["security_uid"] == "INE123A01_ABC"


def test_load_eligible_signal_panel_handles_missing_fno_hist(tmp_path):
    from generate_blend_ma10_mom60_targets import load_eligible_signal_panel

    dates = pd.bdate_range("2026-01-02", periods=65)
    adj_rows = []
    deliv_rows = []
    for uid, sym in [("INE111A01_AAA", "AAA"), ("INE222A01_BBB", "BBB")]:
        for i, d in enumerate(dates):
            adj_rows.append(
                {
                    "security_uid": uid,
                    "symbol": sym,
                    "date": d,
                    "series": "EQ",
                    "high": 102.0 + i,
                    "low": 98.0 + i,
                    "close": 100.0 + i,
                    "adj_close": 100.0 + i,
                    "adv_20d_inr": 50_000_000.0,
                    "prev_trade_gap_days": 1,
                    "is_demerger_ex": False,
                    "is_rights_ex": False,
                    "is_return_clean": True,
                    "ret_total": 0.01,
                }
            )
            deliv_rows.append({"symbol": sym, "date": d, "delivery_pct": 60.0})

    adj_p = tmp_path / "adj.parquet"
    deliv_p = tmp_path / "deliv.parquet"
    fno_2026_p = tmp_path / "fno_2026.parquet"
    pd.DataFrame(adj_rows).to_parquet(adj_p, index=False)
    pd.DataFrame(deliv_rows).to_parquet(deliv_p, index=False)
    pd.DataFrame(
        {"symbol": ["BBB"], "date": [dates[-1]], "fno_available": [1]}
    ).to_parquet(fno_2026_p, index=False)

    elig = load_eligible_signal_panel(
        lookback_days=200,
        adj_path=adj_p,
        deliv_path=deliv_p,
        fno_hist_path=tmp_path / "missing_fno_hist.parquet",
        fno_2026_path=fno_2026_p,
    )
    last_syms = set(elig[elig["date"] == dates[-1]]["symbol"])
    assert last_syms == {"AAA"}


def test_pre_trade_guards_flag_circuit_adv_and_ca():
    target_df = pd.DataFrame(
        {
            "security_uid": ["U1", "U2"],
            "symbol": ["CIRC", "HIGHADV"],
            "rank": [1, 2],
            "close": [100.0, 100.0],
            "adv_20d_inr": [25_000_000.0, 20_000_000.0],
            "deliv_ma10": [65.0, 62.0],
            "ret_60": [0.25, 0.20],
            "blend_ma10_mom60": [0.95, 0.90],
            "target_weight": [0.50, 0.50],
            "is_circuit_locked": [True, False],
        }
    )
    blotter = build_trade_blotter(
        target_df,
        {},
        capital_inr=10_000_000.0,
        upcoming_ca_map={"HIGHADV": "2026-12-20 Split"},
    )
    flags = dict(zip(blotter["symbol"], blotter["pre_trade_flag"]))
    assert "CIRCUIT_LOCK_RISK" in flags["CIRC"]
    assert "PCT_OF_ADV_GT_5" in flags["HIGHADV"]
    assert "UPCOMING_CA(2026-12-20 Split)" in flags["HIGHADV"]


def test_streamlit_page_uses_cache_resource_for_drive_store():
    from pathlib import Path

    src = Path("pages/2_Delivery_Momentum_Basket.py").read_text(encoding="utf-8")
    idx = src.index("def _drive_store")
    decorator_block = src[max(0, idx - 80) : idx]
    assert "@st.cache_resource" in decorator_block
    assert "@st.cache_data" not in decorator_block
