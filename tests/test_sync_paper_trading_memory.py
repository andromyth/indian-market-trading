import json

import pandas as pd

import paper_trading
from sync_paper_trading_memory import sync_paper_memory_cycle


def _write_test_targets_and_adj(tmp_path):
    dates = pd.bdate_range("2026-12-14", periods=2)
    adj_p = tmp_path / "adj.parquet"
    pd.DataFrame(
        [
            {"symbol": "AAA", "date": dates[0], "close": 100.0, "volume": 1000},
            {"symbol": "BBB", "date": dates[0], "close": 200.0, "volume": 1000},
            {"symbol": "AAA", "date": dates[1], "close": 110.0, "volume": 1200},
            {"symbol": "BBB", "date": dates[1], "close": 190.0, "volume": 1100},
        ]
    ).to_parquet(adj_p, index=False)

    targets_p = tmp_path / "targets.csv"
    pd.DataFrame(
        [
            {
                "security_uid": "INE1_AAA",
                "symbol": "AAA",
                "date": dates[1].date().isoformat(),
                "close": 110.0,
                "target_weight": 0.50,
                "blend_ma10_mom60": 0.95,
                "is_circuit_locked": False,
            },
            {
                "security_uid": "INE2_BBB",
                "symbol": "BBB",
                "date": dates[1].date().isoformat(),
                "close": 190.0,
                "target_weight": 0.50,
                "blend_ma10_mom60": 0.90,
                "is_circuit_locked": False,
            },
        ]
    ).to_csv(targets_p, index=False)

    state_p = tmp_path / "state.json"
    state_p.write_text(json.dumps({"last_rebalance_date": dates[1].date().isoformat()}), encoding="utf-8")
    return adj_p, targets_p, state_p


def test_sync_skips_cleanly_when_no_account_and_init_false(tmp_path, monkeypatch):
    monkeypatch.setenv("PAPER_TRADING_DB_PATH", str(tmp_path / "paper.sqlite3"))
    monkeypatch.setenv("PAPER_TRADING_MEMORY_PATH", str(tmp_path / "paper_mem.json"))
    monkeypatch.setenv("PAPER_TRADING_DRIVE_SYNC", "0")

    adj_p, targets_p, state_p = _write_test_targets_and_adj(tmp_path)
    out = sync_paper_memory_cycle(
        targets_csv=targets_p,
        state_path=state_p,
        adj_path=adj_p,
        init_if_missing=False,
        sync_drive=False,
    )
    assert out["privacy_gate"] == "PASS"
    assert out["action"] == "SKIPPED_NO_ACCOUNT"
    assert out["fills_executed_now"] == 0


def test_sync_initializes_books_idempotently_and_redacts_summary(tmp_path, monkeypatch):
    monkeypatch.setenv("PAPER_TRADING_DB_PATH", str(tmp_path / "paper.sqlite3"))
    monkeypatch.setenv("PAPER_TRADING_MEMORY_PATH", str(tmp_path / "paper_mem.json"))
    monkeypatch.setenv("PAPER_TRADING_DRIVE_SYNC", "0")

    adj_p, targets_p, state_p = _write_test_targets_and_adj(tmp_path)
    out1 = sync_paper_memory_cycle(
        targets_csv=targets_p,
        state_path=state_p,
        adj_path=adj_p,
        init_if_missing=True,
        delivery_capital_inr=500_000.0,
        book_rebalance_if_due=True,
        sync_drive=False,
    )
    assert out1["privacy_gate"] == "PASS"
    assert out1["action"] == "INITIALIZED_AND_BOOKED"
    assert out1["fills_executed_now"] == 2
    assert out1["marks_loaded"] == 2
    # Summary payload must never expose private symbols, balances, or fill prices
    dumped = json.dumps(out1)
    assert "AAA" not in dumped
    assert "500000" not in dumped
    assert (tmp_path / "paper_mem.json").exists()

    # Running a second time for the same signal_date must NOT double-book fills
    out2 = sync_paper_memory_cycle(
        targets_csv=targets_p,
        state_path=state_p,
        adj_path=adj_p,
        init_if_missing=True,
        delivery_capital_inr=500_000.0,
        book_rebalance_if_due=True,
        sync_drive=False,
    )
    assert out2["action"] == "MTM_CONSOLIDATED"
    assert out2["fills_executed_now"] == 0
    assert len(paper_trading.list_fills(segment="DELIVERY")) == 2


def test_wipe_paper_memory_cycle_restarts_fresh_and_leaves_uninitialized(tmp_path, monkeypatch):
    from sync_paper_trading_memory import wipe_paper_memory_cycle

    monkeypatch.setenv("PAPER_TRADING_DB_PATH", str(tmp_path / "paper.sqlite3"))
    monkeypatch.setenv("PAPER_TRADING_MEMORY_PATH", str(tmp_path / "paper_mem.json"))
    monkeypatch.setenv("PAPER_TRADING_DRIVE_SYNC", "0")

    adj_p, targets_p, state_p = _write_test_targets_and_adj(tmp_path)
    sync_paper_memory_cycle(
        targets_csv=targets_p,
        state_path=state_p,
        adj_path=adj_p,
        init_if_missing=True,
        delivery_capital_inr=500_000.0,
        book_rebalance_if_due=True,
        sync_drive=False,
    )
    assert len(paper_trading.list_fills()) == 2

    # 1. Wipe + restart fresh with new capital + reset strategy state
    w1 = wipe_paper_memory_cycle(
        create_fresh=True,
        delivery_capital_inr=250_000.0,
        sync_drive=False,
        reset_strategy_state=True,
        strategy_state_path=state_p,
    )
    assert w1["privacy_gate"] == "PASS"
    assert w1["action"] == "WIPED_RESTARTED_FRESH"
    assert w1["created_fresh_account"] is True
    assert w1["strategy_state_reset"] is True
    assert paper_trading.list_fills() == []
    acct = paper_trading.get_account(hydrate=False)
    assert acct is not None and float(acct["delivery_initial_cash"]) == 250_000.0
    assert json.loads(state_p.read_text(encoding="utf-8")) == {"last_rebalance_date": None, "holdings": {}}

    # 2. Wipe completely (leave uninitialized)
    w2 = wipe_paper_memory_cycle(create_fresh=False, sync_drive=False)
    assert w2["action"] == "WIPED_UNINITIALIZED"
    assert w2["created_fresh_account"] is False
    assert paper_trading.get_account(hydrate=False) is None
    assert not (tmp_path / "paper_mem.json").exists()
