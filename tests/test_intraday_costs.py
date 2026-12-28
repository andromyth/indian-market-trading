import numpy as np
import pytest

import intraday_costs as C


def test_50k_capped_3bps_reference_charges():
    bd = C.round_trip_cost_breakdown(50_000.0, brokerage_mode="capped_3bps_20inr", slippage_bps=0.0)
    assert bd.brokerage_inr == pytest.approx(30.00, abs=1e-6)
    assert bd.stt_inr == pytest.approx(12.50, abs=1e-6)
    assert bd.stamp_duty_inr == pytest.approx(1.50, abs=1e-6)
    assert bd.nse_txn_inr == pytest.approx(3.07, abs=1e-6)
    assert bd.sebi_fee_inr == pytest.approx(0.10, abs=1e-6)
    assert bd.gst_inr == pytest.approx(5.9706, abs=1e-4)
    assert round(bd.direct_charges_inr, 2) == 53.14
    assert round(bd.direct_charges_bps, 2) == 10.63

    # Primary baseline includes 15 bps slippage -> ~25.63 bps all-in
    base = C.round_trip_cost_breakdown(50_000.0, brokerage_mode="capped_3bps_20inr", slippage_bps=15.0)
    assert round(base.total_cost_bps, 2) == 25.63


def test_50k_flat_20inr_reference_charges():
    bd = C.round_trip_cost_breakdown(50_000.0, brokerage_mode="flat_20inr", slippage_bps=0.0)
    assert bd.brokerage_inr == pytest.approx(40.00, abs=1e-6)
    assert bd.stt_inr == pytest.approx(12.50, abs=1e-6)
    assert bd.stamp_duty_inr == pytest.approx(1.50, abs=1e-6)
    assert bd.nse_txn_inr == pytest.approx(3.07, abs=1e-6)
    assert bd.sebi_fee_inr == pytest.approx(0.10, abs=1e-6)
    assert bd.gst_inr == pytest.approx(7.7706, abs=1e-4)
    assert round(bd.direct_charges_inr, 2) == 64.94
    assert round(bd.direct_charges_bps, 2) == 12.99


def test_200k_scale_reference_charges():
    bd = C.round_trip_cost_breakdown(200_000.0, brokerage_mode="capped_3bps_20inr", slippage_bps=0.0)
    assert bd.brokerage_inr == pytest.approx(40.00, abs=1e-6)
    assert bd.stt_inr == pytest.approx(50.00, abs=1e-6)
    assert bd.stamp_duty_inr == pytest.approx(6.00, abs=1e-6)
    assert bd.nse_txn_inr == pytest.approx(12.28, abs=1e-6)
    assert bd.sebi_fee_inr == pytest.approx(0.40, abs=1e-6)
    assert round(bd.direct_charges_inr, 2) == 118.16
    assert round(bd.direct_charges_bps, 2) == 5.91


def test_vectorized_matches_scalar_and_directional_exit_scaling():
    rets = np.array([0.0, 0.02, -0.01])
    sides = np.array([1, 1, -1])
    for mode in ("capped_3bps_20inr", "flat_20inr"):
        vec_cost = C.round_trip_cost_bps_vec(rets, sides, notional_inr=50_000.0, brokerage_mode=mode, slippage_bps=15.0)
        for i in range(len(rets)):
            bd = C.round_trip_cost_breakdown(
                50_000.0,
                brokerage_mode=mode,
                slippage_bps=15.0,
                side=int(sides[i]),
                gross_return=float(rets[i]),
            )
            assert vec_cost[i] == pytest.approx(bd.total_cost_bps, rel=1e-9, abs=1e-9)

    net = C.net_return_bps(rets, sides, notional_inr=50_000.0, slippage_bps=15.0)
    assert net[0] == pytest.approx(-25.62812, abs=1e-4)
    assert net[1] < 200.0 - 25.0  # +200 bps minus >25.63 bps


def test_invalid_inputs_raise():
    with pytest.raises(ValueError):
        C.round_trip_cost_breakdown(0.0)
    with pytest.raises(ValueError):
        C.round_trip_cost_breakdown(50_000.0, brokerage_mode="unknown")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        C.round_trip_cost_breakdown(50_000.0, side=0)
    with pytest.raises(ValueError):
        C.round_trip_cost_breakdown(50_000.0, slippage_bps=-1.0)
