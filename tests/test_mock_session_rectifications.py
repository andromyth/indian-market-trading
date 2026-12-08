from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import autonomous_engine
import data_fetcher
import local_capture
import nse_data_layer
import signals


def _sample_ohlcv(periods: int = 80, trend: float = 0.25) -> pd.DataFrame:
    idx = pd.date_range("2026-12-01 09:20", periods=periods, freq="5min", tz="Asia/Kolkata")
    step = np.arange(periods, dtype=float)
    close = 500.0 + step * trend + np.sin(step * 0.7) * 1.5
    return pd.DataFrame(
        {
            "Open": close - 0.2,
            "High": close + 0.8,
            "Low": close - 0.8,
            "Close": close,
            "Volume": np.full(periods, 25_000.0),
        },
        index=idx,
    )


def test_signals_technical_score_normalizes_internally_without_add_indicators():
    raw = _sample_ohlcv(periods=80, trend=0.4)
    score_direct = signals.technical_score(raw, fast=20, slow=50)
    enriched = signals.add_indicators(raw, fast=20, slow=50)
    score_enriched = signals.technical_score(enriched, fast=20, slow=50)
    assert score_direct == score_enriched
    assert score_direct != 0.0


def test_signals_technical_score_raises_on_empty_or_missing_columns():
    with pytest.raises(ValueError):
        signals.technical_score(pd.DataFrame())
    with pytest.raises(ValueError):
        signals.technical_score(pd.DataFrame({"Foo": [1.0, 2.0]}))


def test_build_equity_universe_from_equity_l_applies_symbol_map(tmp_path):
    csv_path = tmp_path / "EQUITY_L.csv"
    csv_path.write_text(
        "SYMBOL,NAME OF COMPANY,SERIES\n"
        "RELIANCE,Reliance Industries Limited,EQ\n"
        "ZOMATO,Zomato Limited,EQ\n"
        "TATAMOTORS,Tata Motors Limited,EQ\n"
        "IGNORED,Test BZ,BZ\n",
        encoding="utf-8",
    )
    universe = nse_data_layer.build_equity_universe(equity_l_path=csv_path)
    symbols = set(universe["SYMBOL"])
    assert symbols == {"RELIANCE", "ETERNAL", "TMPV"}
    assert "ZOMATO" not in symbols
    assert "TATAMOTORS" not in symbols


def test_download_universe_histories_maps_symbols_and_fails_on_missing(monkeypatch):
    seen = []

    def fake_get_historical(symbol, period="60d", interval="5m"):
        seen.append(symbol)
        if symbol == "MISSING.NS":
            return pd.DataFrame()
        return _sample_ohlcv()

    monkeypatch.setattr(data_fetcher, "get_historical", fake_get_historical)

    ok = data_fetcher.download_universe_histories(["ZOMATO", "TATAMOTORS"], fail_on_missing=True)
    assert seen == ["ETERNAL.NS", "TMPV.NS"]
    assert set(ok.keys()) == {"ETERNAL", "TMPV"}

    with pytest.raises(RuntimeError, match="MISSING"):
        data_fetcher.download_universe_histories(["ZOMATO", "MISSING"], fail_on_missing=True)


def test_broker_first_adapter_prefers_broker_and_blocks_delayed_on_403(monkeypatch):
    monkeypatch.setattr(data_fetcher, "indstocks_configured", lambda: False)
    monkeypatch.setattr(data_fetcher, "_dhan_configured", lambda: True)
    monkeypatch.setattr(data_fetcher, "DhanConfig", type("Cfg", (), {"from_env": staticmethod(lambda: object())}))
    monkeypatch.setattr(data_fetcher, "resolve_equity_symbol", lambda s: {"security_id": "123"})

    import dhan_client

    monkeypatch.setattr(dhan_client, "ltp", lambda cfg, ids: {"123": 301.5})
    monkeypatch.setattr(
        data_fetcher,
        "fetch_quote",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("403 Forbidden")),
    )

    quote = data_fetcher.get_latest_quote_with_source("BPCL.NS")
    assert quote["source"] == "DHAN_API"
    assert quote["delayed"] is False
    assert quote["price"] == pytest.approx(301.5)

    # Without broker credentials and with delayed fallback disabled, NSE 403 fails closed.
    monkeypatch.setattr(data_fetcher, "_dhan_configured", lambda: False)
    with pytest.raises(RuntimeError, match="configure Dhan or INDstocks"):
        data_fetcher.get_latest_quote_with_source("BPCL.NS", allow_delayed_fallback=False)


def test_local_capture_and_checked_in_fixture(tmp_path):
    fixture = local_capture.load_latest_local_capture(
        search_dirs=(local_capture.FIXTURE_CAPTURE_DIR,)
    )
    assert fixture is not None
    assert fixture["status"] == "OK"
    assert fixture["is_fixture"] is True
    assert not fixture["rows"].empty
    assert {"RELIANCE", "BPCL", "TMPV", "ETERNAL"}.issubset(set(fixture["rows"]["symbol"]))

    slots_payload = local_capture.load_local_session_slots(
        "BPCL", search_dirs=(local_capture.FIXTURE_CAPTURE_DIR,)
    )
    assert slots_payload is not None
    assert slots_payload["status"] == "OK"
    assert len(slots_payload["slots"]) == 1
    assert slots_payload["slots"][0]["prediction"]["symbol"] == "BPCL"

    price_frames = {sym: _sample_ohlcv(periods=70, trend=0.1 * (i + 1)) for i, sym in enumerate(["AAA", "BBB", "CCC"])}
    mkt = _sample_ohlcv(periods=70, trend=0.5)
    res = local_capture.run_local_capture(
        symbols=["AAA", "BBB", "CCC"],
        out_dir=tmp_path / "cap",
        price_frames=price_frames,
        market_df=mkt,
    )
    assert res["status"] == "STORED"
    assert res["symbol_count"] == 3
    loaded = local_capture.load_latest_local_capture(search_dirs=(tmp_path / "cap",))
    assert loaded is not None
    assert loaded["source_mode"] == "LOCAL_ON_DEMAND_CAPTURE"
    assert set(loaded["rows"]["symbol"]) == {"AAA", "BBB", "CCC"}


def test_autonomous_engine_aligns_signal_horizon_to_15m_fallback(monkeypatch):
    monkeypatch.setattr(autonomous_engine, "append_prediction", lambda r, sync_drive=True: {"prediction_id": "1", "status": "OK", "synced": False})
    price = _sample_ohlcv(periods=70, trend=0.2)
    market = _sample_ohlcv(periods=70, trend=0.3)
    res = autonomous_engine.intraday_predictions(
        [{"symbol": "BPCL", "price_df": price, "market_df": market}],
        sync_drive=False,
    )
    assert len(res) == 1
    assert res[0]["prediction_status"] == "PASS"
    assert res[0]["prediction_horizon"] == "15m"
    assert res[0]["horizon_minutes"] == 15
    assert res[0]["model_version"] == "2026-market-only-15m-fallback"


def test_intraday_session_backtest_label_gated_cost_filter_and_friction_budget():
    import backtest

    days = pd.bdate_range("2026-11-02", periods=6)
    all_idx = []
    for d in days:
        all_idx.extend(pd.date_range(f"{d.date()} 09:15", f"{d.date()} 15:25", freq="5min", tz="Asia/Kolkata"))
    idx = pd.DatetimeIndex(all_idx)
    # Steadily declining bearish market and stocks -> BUY sleeve must stay flat, only SELL allowed
    step = np.arange(len(idx), dtype=float)
    bear_close = 1000.0 - step * 0.4 + np.sin(step * 0.6) * 0.8
    bear_df = pd.DataFrame(
        {
            "Open": bear_close + 0.1,
            "High": bear_close + 1.0,
            "Low": bear_close - 1.0,
            "Close": bear_close,
            "Volume": np.full(len(idx), 50_000.0),
        },
        index=idx,
    )
    mkt_close = 25000.0 - step * 2.0 + np.sin(step * 0.6) * 3.0
    mkt_df = pd.DataFrame(
        {
            "Open": mkt_close + 1.0,
            "High": mkt_close + 5.0,
            "Low": mkt_close - 5.0,
            "Close": mkt_close,
            "Volume": np.full(len(idx), 200_000.0),
        },
        index=idx,
    )

    trades_df, summary = backtest.run_intraday_session_backtest(
        {"BEAR1": bear_df, "BEAR2": bear_df},
        mkt_df,
        decision_time="15:00",
        entry_time="15:05",
        exit_time="15:25",
        cost_bps_round_trip=30.0,
        min_edge_cost_multiplier=1.0,
        atr_edge_scale=4.0,
    )
    assert summary["trades"] > 0
    assert (trades_df["side"] == "SELL").all()
    assert trades_df["bar_completed"].all()
    assert trades_df["quote_timestamp"].notna().all()

    report_md = backtest.format_session_report_markdown(summary, trades_df)
    assert "## Friction Budget" in report_md
    assert "Cost % of Capital" in report_md

    # When 3x cost filter cannot be met, trades are skipped
    _, strict_summary = backtest.run_intraday_session_backtest(
        {"BEAR1": bear_df},
        mkt_df,
        cost_bps_round_trip=30.0,
        min_edge_cost_multiplier=3.0,
        atr_edge_scale=0.1,
    )
    assert strict_summary["trades"] == 0
    assert strict_summary["skipped_by_cost_filter"] > 0
