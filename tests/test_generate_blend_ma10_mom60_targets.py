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
