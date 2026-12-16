import pandas as pd

import paper_trading
from blend_ma10_mom60_paper_bridge import (
    execute_basket_paper_orders,
    plan_basket_paper_orders,
)


def _setup_isolated_paper_env(tmp_path, monkeypatch, delivery_capital: float = 1_000_000.0):
    db_path = tmp_path / "paper.sqlite3"
    mem_path = tmp_path / "paper_mem.json"
    monkeypatch.setenv("PAPER_TRADING_DB_PATH", str(db_path))
    monkeypatch.setenv("PAPER_TRADING_MEMORY_PATH", str(mem_path))
    monkeypatch.setenv("PAPER_TRADING_SYNC_DRIVE", "0")
    paper_trading.init_db()
    paper_trading.create_account(
        initial_cash=delivery_capital + 5_000.0,
        fee_bps=10.0,
        slippage_bps=5.0,
    )


def test_plan_and_execute_sell_first_basket_rebalance(tmp_path, monkeypatch):
    _setup_isolated_paper_env(tmp_path, monkeypatch, delivery_capital=1_000_000.0)

    # Initial basket: AAA (50%), BBB (50%)
    t1 = pd.DataFrame(
        {
            "symbol": ["AAA", "BBB"],
            "close": [100.0, 200.0],
            "target_weight": [0.50, 0.50],
            "blend_ma10_mom60": [0.95, 0.90],
            "is_circuit_locked": [False, False],
        }
    )
    orders1, summary1 = plan_basket_paper_orders(t1, reserve_pct=0.015)
    assert summary1["buy_count"] == 2
    assert summary1["sell_count"] == 0
    assert summary1["projected_cash_after"] > 0

    res1 = execute_basket_paper_orders(orders1, t1, signal_date="2026-12-15")
    assert res1["filled_count"] == 2
    assert res1["failed_count"] == 0
    assert res1["total_charges_inr"] > 0

    # Immediate re-plan with unchanged weights must not churn tiny 1-share fee drift
    orders_noop, summary_noop = plan_basket_paper_orders(t1, reserve_pct=0.015)
    assert orders_noop.empty
    assert summary_noop["sell_count"] == 0
    assert summary_noop["buy_count"] == 0

    # Rotate out of BBB into CCC + skip DDD due to circuit lock
    t2 = pd.DataFrame(
        {
            "symbol": ["AAA", "CCC", "DDD"],
            "close": [100.0, 250.0, 50.0],
            "target_weight": [0.40, 0.40, 0.20],
            "blend_ma10_mom60": [0.92, 0.88, 0.85],
            "is_circuit_locked": [False, False, True],
        }
    )
    orders2, summary2 = plan_basket_paper_orders(t2, reserve_pct=0.015, skip_circuit_locked=True)
    assert summary2["skipped_count"] == 1
    assert summary2["sell_count"] >= 1
    # Ensure SELL orders precede BUY orders
    active_sides = orders2[orders2["skip_reason"] == ""]["side"].tolist()
    if "SELL" in active_sides and "BUY" in active_sides:
        assert active_sides.index("SELL") < active_sides.index("BUY")

    res2 = execute_basket_paper_orders(orders2, t2, signal_date="2026-12-29")
    assert res2["failed_count"] == 0
    assert res2["filled_count"] == summary2["sell_count"] + summary2["buy_count"]
    assert res2["delivery_cash_after"] > 0


def test_delivery_context_loader_and_mark_enrichment(tmp_path):
    import json
    from blend_ma10_mom60_paper_bridge import (
        enrich_delivery_marks_from_targets,
        load_delivery_strategy_context,
    )

    targets = pd.DataFrame(
        [
            {"symbol": "AAA", "date": "2026-12-15", "close": 120.0, "target_weight": 0.5, "rank": 1},
            {"symbol": "BBB", "date": "2026-12-15", "close": 220.0, "target_weight": 0.5, "rank": 2},
        ]
    )
    targets.to_csv(tmp_path / "targets_blend_ma10_mom60_latest.csv", index=False)
    (tmp_path / "blend_ma10_mom60_health_latest.json").write_text(
        json.dumps({"status": "HEALTHY", "as_of_date": "2026-12-15"}), encoding="utf-8"
    )
    (tmp_path / "blend_ma10_mom60_portfolio_state.json").write_text(
        json.dumps({"last_rebalance_date": "2026-12-15"}), encoding="utf-8"
    )

    ctx = load_delivery_strategy_context(cache_dir=tmp_path)
    assert ctx["signal_date"] == "2026-12-15"
    assert ctx["health"]["status"] == "HEALTHY"
    assert len(ctx["targets_df"]) == 2

    enriched = enrich_delivery_marks_from_targets({"AAA": 125.0}, ctx["targets_df"])
    # Existing live mark for AAA must be preserved; missing BBB gets target close
    assert enriched["AAA"] == 125.0
    assert enriched["BBB"] == 220.0
