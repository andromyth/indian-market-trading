from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

import retrain_to_close_job as job


def test_training_window_tiers_and_floor():
    assert job.training_window(500) == (150, 60)
    assert job.training_window(499) == (80, 40)
    assert job.training_window(200) == (80, 40)
    assert job.training_window(199) == (50, 30)
    assert job.training_window(120) == (50, 30)
    assert job.training_window(119) == (35, 20)
    assert job.training_window(80) == (35, 20)
    assert job.training_window(79) == (20, 12)
    assert job.training_window(45) == (20, 12)
    with pytest.raises(ValueError):
        job.training_window(44)


def test_archive_freshness_compares_sessions():
    assert job.archive_freshness("2026-11-23", "2026-11-23")[0] is True
    assert job.archive_freshness("2026-11-24", "2026-11-23")[0] is True
    assert job.archive_freshness("2026-11-20", "2026-11-23")[0] is False
    assert job.archive_freshness(None, "2026-11-23")[0] is False


def test_context_freshness_requires_fresh_equity_nifty_and_prior_session_fno():
    # For expected session 2026-11-27 (Fri), previous trading day is 2026-11-26 (Thu).
    assert job.previous_nse_session("2026-11-27") == "2026-11-26"
    assert job.previous_nse_session("2026-11-25") == "2026-11-23"  # 2026-11-24 is a holiday

    ok, reason, details = job.context_freshness(
        "2026-11-27", "2026-11-27", "2026-11-26", "2026-11-27"
    )
    assert ok is True
    assert reason == ""
    assert details["nifty_fresh"] is True
    assert details["fno_fresh"] is True

    ok_stale_nifty, reason_nifty, _ = job.context_freshness(
        "2026-11-27", "2026-11-20", "2026-11-26", "2026-11-27"
    )
    assert ok_stale_nifty is False
    assert "nifty_5m" in reason_nifty

    ok_stale_fno, reason_fno, _ = job.context_freshness(
        "2026-11-27", "2026-11-27", "2026-11-20", "2026-11-27"
    )
    assert ok_stale_fno is False
    assert "fno" in reason_fno


def test_choose_universe_prefers_fno_liquidity_and_drops_index():
    fno = pd.DataFrame(
        {
            "symbol": ["AAA", "AAA", "BBB", "NIFTY", "CCC", "CCC", "CCC"],
        }
    )
    available = {name: name for name in ("AAA", "BBB", "CCC", "DDD")}
    chosen = job.choose_universe(available, fno, universe="fno", max_symbols=2)
    assert chosen == ["CCC", "AAA"]
    assert job.choose_universe(available, fno, universe="all", max_symbols=0) == [
        "AAA",
        "BBB",
        "CCC",
        "DDD",
    ]


def _write_local_inputs(root, symbols: tuple[str, ...], n_sessions: int = 200):
    archive = root / job.ARCHIVE_REL
    sessions = [day.strftime("%Y-%m-%d") for day in pd.bdate_range("2025-01-01", periods=n_sessions)]
    for symbol in symbols:
        frames = []
        for day in sessions:
            index = pd.date_range(f"{day} 09:20", f"{day} 15:30", freq="5min", tz="Asia/Kolkata")
            base = 100.0 + (hash(symbol) % 13)
            rng = np.random.default_rng(abs(hash((symbol, day))) % (2**32))
            values = base + np.cumsum(rng.normal(0.0, 0.25, len(index)))
            frames.append(
                pd.DataFrame(
                    {
                        "Open": values,
                        "High": values + 0.2,
                        "Low": values - 0.2,
                        "Close": values,
                        "Volume": 1000.0,
                    },
                    index=index,
                )
            )
        directory = archive / f"symbol={symbol}"
        directory.mkdir(parents=True, exist_ok=True)
        pd.concat(frames).to_parquet(directory / f"{symbol}.parquet")

    nifty_dir = archive / f"symbol={job.NIFTY_SYMBOL}"
    nifty_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for day in sessions:
        index = pd.date_range(f"{day} 09:20", f"{day} 15:30", freq="5min", tz="Asia/Kolkata")
        rng = np.random.default_rng(abs(hash(("NIFTY", day))) % (2**32))
        rows.append(
            pd.DataFrame(
                {
                    "Timestamp": index,
                    "Close": 25000.0 + np.cumsum(rng.normal(0.0, 0.5, len(index))),
                }
            )
        )
    pd.concat(rows, ignore_index=True).to_parquet(nifty_dir / job.NIFTY_FILES[0], index=False)

    fno_dir = root / job.FNO_REL
    fno_dir.mkdir(parents=True, exist_ok=True)
    fno = pd.DataFrame(
        {
            "date": np.repeat(pd.to_datetime(sessions), len(symbols)),
            "symbol": np.tile(symbols, n_sessions),
            "fno_pcr": 1.0,
            "fno_oi_change": 0.01,
            "fno_fut_return": 0.001,
            "fno_fut_oi": 1000.0,
            "fno_fut_basis": 0.2,
        }
    )
    fno.to_parquet(fno_dir / job.FNO_FILES[0], index=False)
    return sessions


def test_local_mode_runs_full_pipeline(tmp_path):
    symbols = tuple(f"S{i:02d}" for i in range(20))
    _write_local_inputs(tmp_path / "drive", symbols)
    out = tmp_path / "out"
    work = tmp_path / "work"
    code = job.main(
        [
            "--drive-root", str(tmp_path / "drive"),
            "--work-root", str(work),
            "--out", str(out),
            "--no-upload",
            "--universe", "fno",
            "--max-symbols", "20",
            "--sessions", "200",
            "--n-splits", "1",
            "--max-train-rows", "50000",
            "--cost", "0.0011",
            "--warmup-bars", "3",
        ]
    )
    assert code == 0
    status = json.loads((work / "retrain_status.json").read_text())
    assert status["status"] in {"COMPLETED_PASS", "COMPLETED_FAIL"}, status
    assert status["covered_sessions"] == 200
    assert status["symbols_selected"] == 20
    assert (out / "candidate_bundle.joblib").is_file()
    assert (out / "training_report.json").is_file()


def test_local_mode_continues_below_200_and_flags(tmp_path):
    symbols = tuple(f"L{i:02d}" for i in range(10))
    _write_local_inputs(tmp_path / "drive", symbols, n_sessions=60)
    out = tmp_path / "out"
    work = tmp_path / "work"
    code = job.main(
        [
            "--drive-root", str(tmp_path / "drive"),
            "--work-root", str(work),
            "--out", str(out),
            "--no-upload",
            "--universe", "fno",
            "--max-symbols", "10",
            "--sessions", "60",
            "--n-splits", "1",
            "--max-train-rows", "20000",
            "--cost", "0.0011",
            "--warmup-bars", "3",
        ]
    )
    assert code == 0
    status = json.loads((work / "retrain_status.json").read_text())
    assert status["status"] in {"COMPLETED_PASS", "COMPLETED_FAIL"}, status
    assert status["covered_sessions"] == 60
    assert status["insufficient_history"] is True
    assert "history_warning" in status
    assert (out / "training_report.json").is_file()


def test_usable_context_columns_filters_short_lived_archives():
    dates = pd.bdate_range("2026-01-01", periods=150)
    ctx = pd.DataFrame(
        {
            "date": dates,
            "symbol": ["*"] * len(dates),
            "g_spx_ret_1d": np.linspace(-0.01, 0.01, len(dates)),
            "news_sent_1d": [np.nan] * 147 + [0.2, -0.1, 0.3],
        }
    )
    kept, dropped = job._usable_context_columns(ctx, min_sessions=120)
    assert kept == ["g_spx_ret_1d"]
    assert dropped == ["news_sent_1d"]


def test_v2_context_args_skips_ctx_parquet_when_all_columns_dropped(tmp_path):
    ctx_dir = tmp_path / job.CONTEXT_REL
    ctx_dir.mkdir(parents=True, exist_ok=True)
    ctx_path = ctx_dir / job.CONTEXT_FILES[0]
    fno_path = tmp_path / "fno.parquet"
    pd.DataFrame(
        {
            "date": pd.bdate_range("2026-11-25", periods=3),
            "symbol": ["INFY", "INFY", "INFY"],
            "news_sent_1d": [0.1, 0.2, 0.3],
        }
    ).to_parquet(ctx_path, index=False)

    args, label = job._v2_context_args(tmp_path, None, fno_path, local_mode=True, min_ctx_sessions=120)
    assert str(ctx_path) not in args
    assert "DROPPED_LOW_COVERAGE" in label
    assert "--context-include" in args
    assert args[args.index("--context-include") + 1] == "fno_atm_iv,fno_iv_change"


def test_log_tail_reads_last_lines_and_handles_missing(tmp_path):
    missing = tmp_path / "missing.log"
    assert job._log_tail(missing) == []

    log = tmp_path / "train.log"
    log.write_text("\n".join(f"line-{i}" for i in range(60)), encoding="utf-8")
    tail = job._log_tail(log, lines=5)
    assert tail == ["line-55", "line-56", "line-57", "line-58", "line-59"]


def test_cleanup_symbol_archives_keeps_nifty_and_removes_equity_dirs(tmp_path):
    archive = tmp_path / job.ARCHIVE_REL
    nifty_file = archive / f"symbol={job.NIFTY_SYMBOL}" / job.NIFTY_FILES[0]
    eq_a = archive / "symbol=INFY" / "INFY.parquet"
    eq_b = archive / "symbol=TCS" / "TCS.parquet"
    for p in (nifty_file, eq_a, eq_b):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"parquet")

    removed = job._cleanup_symbol_archives(tmp_path)
    assert removed == 2
    assert nifty_file.is_file()
    assert not eq_a.parent.exists()
    assert not eq_b.parent.exists()
