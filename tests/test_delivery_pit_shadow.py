import json
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

import colab_build_all_nse_delivery_multifactor_candidate as builder
from delivery_production_refresh import _refresh_fundamentals
from delivery_validation_diagnostics import V1, V2, build_report

CUTOFF = pd.Timestamp("2026-11-10T15:30:00+05:30")
REASON = "FUNDAMENTALS_STATE_UNKNOWN"


@pytest.fixture
def sources(tmp_path, monkeypatch):
    monkeypatch.setattr(builder, "BASE", tmp_path)
    for key in ("FUND_AVAILABILITY", "FUND_AVAILABILITY_META", "FUND_BROAD", "FUND_BROAD_META",
                "FUND_CATALOG_CACHE", "FUND_FILING_CACHE"):
        monkeypatch.setattr(builder, key, tmp_path / "corporate" / getattr(builder, key).name)
    builder.FUND_BROAD.parent.mkdir()
    builder.FUND_CATALOG_CACHE.write_text(json.dumps({"meta": {
        "coverage_complete": True, "coverage_start": "2025-01-01", "coverage_end": "2026-11-10",
    }}))
    catalog = [
        {"symbol": symbol, "qe_Date": period, "broadcast_Date": ts, "xbrl": symbol + period,
         "type": "Integrated Filing- Financials", "consolidated": "Consolidated"}
        for symbol, period, ts in [
            ("ABC", "30-06-2026", "2026-08-01 10:00:00"),
            ("BAD", "30-09-2026", "2026-11-10 09:00:00"),
            ("ABC", "30-09-2026", "2026-11-10 10:00:00"),
            ("XYZ", "30-09-2026", "2026-11-10 10:00:00"),
            ("LATE", "30-09-2026", "2026-11-10 10:00:01"),
        ]
    ]
    builder._build_fundamental_availability(catalog, [f["symbol"] for f in catalog])
    old = pd.read_parquet(builder.FUND_AVAILABILITY).iloc[:1].copy()
    old["fundamental_revenue"] = 100.0
    old.to_parquet(builder.FUND_BROAD, index=False)

    def parse(filing):
        if filing["symbol"] == "BAD":
            raise TimeoutError("offline synthetic failure")
        return {**filing, "fundamental_revenue": 120.0, "fundamental_pat": 12.0}

    parser = Mock(side_effect=parse)
    monkeypatch.setattr(builder, "_fund_parse", parser)
    return Mock(), parser


def test_incremental_cap_cutoff_cache_and_retry(sources):
    store, parser = sources
    report = _refresh_fundamentals(store, decision_cutoff=CUTOFF, max_filings=2)
    assert report["eligible"] == 3 and report["attempted"] == 2
    assert report["failed"] == report["added"] == 1
    assert [call.args[0]["symbol"] for call in parser.call_args_list] == ["BAD", "ABC"]
    facts = pd.read_parquet(builder.FUND_BROAD)
    assert facts["fundamental_revenue"].tolist() == [100, 120]
    assert facts.iloc[-1].fund_revenue_growth == pytest.approx(0.2)
    assert facts.iloc[-1].fund_pat_margin == pytest.approx(0.1)
    assert pd.isna(facts.iloc[-1].fund_cash_to_debt)
    assert facts.fundamental_available_at.max() == CUTOFF
    meta = json.loads(builder.FUND_BROAD_META.read_text())
    assert meta["sha256"] == builder.sha256(builder.FUND_BROAD)
    assert store.upload_or_update.call_args.args[1] == "corporate/" + builder.FUND_BROAD_META.name
    json.dumps(report, allow_nan=False)
    # A previously failed filing cannot block a new symbol on a one-filing run.
    _refresh_fundamentals(store, decision_cutoff=CUTOFF, max_filings=1)
    assert parser.call_args.args[0]["symbol"] == "XYZ"
    # Simulate a prior checkpoint being newer than the broad table.
    facts.to_parquet(builder.FUND_BROAD, index=False)
    report = _refresh_fundamentals(store, decision_cutoff=CUTOFF, max_filings=1)
    assert report["cache_hits"] == 1 and report["attempted"] == 0
    assert pd.read_parquet(builder.FUND_BROAD).symbol.tolist() == ["ABC", "ABC", "XYZ"]
    assert _refresh_fundamentals(store, decision_cutoff=CUTOFF, max_filings=0)["added"] == 0
    assert parser.call_count == 3


def test_parse_failure_and_staging_failure_preserve_baseline(sources, monkeypatch):
    store, parser = sources
    before = builder.FUND_BROAD.read_bytes()
    builder.FUND_BROAD_META.write_text("{}")
    parser.side_effect = lambda filing: None
    report = _refresh_fundamentals(store, decision_cutoff=CUTOFF)
    assert report["failed"] == 3 and report["added"] == 0
    assert builder.FUND_BROAD.read_bytes() == before
    parser.side_effect = lambda filing: {**filing, "fundamental_revenue": 42.0}
    monkeypatch.setattr(builder, "sha256", Mock(side_effect=OSError("staging failed")))
    with pytest.raises(OSError, match="staging failed"):
        _refresh_fundamentals(store, decision_cutoff=CUTOFF)
    assert builder.FUND_BROAD.read_bytes() == before
    assert builder.FUND_BROAD_META.read_text() == "{}"


def test_failed_drive_manifest_upload_restores_previous_data(sources):
    store, _ = sources
    original = builder.FUND_BROAD.read_bytes()
    remote = {}

    def upload(path, name, **kwargs):
        if name.endswith(".json"):
            raise TimeoutError("manifest unavailable")
        remote[name] = path.read_bytes()

    store.upload_or_update.side_effect = upload
    with pytest.raises(TimeoutError, match="manifest unavailable"):
        _refresh_fundamentals(store, decision_cutoff=CUTOFF)
    assert remote["corporate/" + builder.FUND_BROAD.name] == original
    assert builder.FUND_BROAD.read_bytes() == original
    assert not builder.FUND_BROAD_META.exists()


def test_cached_disk_parity_and_unparsed_filing_stays_unknown(sources):
    store, _ = sources
    _refresh_fundamentals(store, decision_cutoff=CUTOFF, max_filings=2)
    panel = pd.DataFrame({
        "symbol": ["ABC", "ABC", "BAD", "XYZ"],
        "decision_timestamp": pd.to_datetime([CUTOFF - pd.Timedelta(seconds=1), CUTOFF, CUTOFF, CUTOFF], utc=True),
    })
    disk, _ = builder.merge_optional(panel)
    cache = builder._load_panel_source_cache()
    original = cache["fundamentals"].copy()
    builder.FUND_BROAD.unlink()
    builder.FUND_AVAILABILITY.unlink()
    cached, _ = builder.merge_optional(panel, source_cache=cache)
    pd.testing.assert_frame_equal(disk, cached)
    pd.testing.assert_frame_equal(cache["fundamentals"], original)
    assert cached.fundamental_revenue.iloc[:2].tolist() == [100, 120]
    assert cached.ready_fundamentals.iloc[:2].tolist() == [1, 1]
    assert cached.ready_fundamentals.iloc[2:].isna().all()
    unmatched, _ = builder.merge_optional(panel.iloc[2:], source_cache=cache)
    assert unmatched.ready_fundamentals.isna().all()


def _ledger(scores, directions, returns):
    preds, vals = [], []
    for i, (p, direction, r) in enumerate(zip(scores, directions, returns)):
        preds.append(dict(prediction_id=str(i), symbol=f"S{i}", model_version=V2, mode="Delivery",
                          decision_timestamp="2026-11-09T15:30:00+05:30", prediction_for_date="2026-11-10",
                          probability_up_next_session=p, predicted_return_next_session=0.01 if p > 0.5 else -0.01,
                          production_data_quality_gate=True))
        vals.append(dict(prediction_id=str(i), actual_direction_d1=direction, actual_d1_return=r,
                         validation_status="VALIDATED"))
    return pd.DataFrame(preds), pd.DataFrame(vals)


def _report(p, v):
    report = build_report(p, v, signal_policy={"samples": 80})
    json.dumps(report, allow_nan=False)
    return report, report["calibration_and_session_diagnostics"]


def test_latest_preopen_per_symbol_target_version_before_validation():
    p, v = _ledger([.1, .8, .6, .7, .5, .9, .3], ["UP"] * 7, [.01] * 7)
    p["symbol"] = ["ABC", " abc ", "ABC", "ABC", "ABC", "DEF", "DEF"]
    p["created_at"] = ["2026-11-10 09:10", "2026-11-10T03:44:59Z", "2026-11-10 09:15",
                       "2026-11-10 09:16", "2026-11-10 09:14", "2026-11-10 09:00", "2026-11-10 09:10"]
    p.loc[4, "model_version"] = V1
    v.loc[6, "validation_status"] = "PENDING"
    report, diag = _report(p.iloc[::-1], v)
    assert report["active_model_scored_samples"] == 6
    assert (diag["preopen_rows"], diag["latest_revisions"], diag["scored_rows"]) == (5, 3, 2)
    assert diag["by_model_version"]["replacement_v2"]["approved"]["positive_return"]["mean_p_up"] == .8
    assert diag["by_model_version"]["replacement_v1"]["approved"]["rows"] == 1


def test_session_auc_bins_distinct_labels_and_sole_rejection():
    p, v = _ledger([1, 0, .6, .7, .8, .2, .9, .8, .8], ["UP", "DOWN", "UP", "DOWN", "FLAT",
                   "DOWN", "UP", "UP", "UP"], [.01, -.01, .01, -.01, .001, -.01, .01, .01, .01])
    p.loc[2:3, "prediction_for_date"] = "2026-11-11"
    p.loc[4:, "prediction_for_date"] = "2026-11-12"
    p.loc[6:, "production_data_quality_gate"] = False
    p["quality_gate_block_reasons"] = [None] * 6 + [[REASON], [REASON, "FNO_STATE_UNKNOWN"], None]
    report, diag = _report(p, v)
    group = diag["by_model_version"]["replacement_v2"]
    stats = group["approved"]
    assert stats["sessions"] == 3 and stats["auc_sessions"] == 2
    assert stats["mean_session_roc_auc"] == stats["median_session_roc_auc"] == .5
    assert stats["pooled_roc_auc"] == pytest.approx(5 / 6)
    assert sum(b["rows"] for b in stats["bins"]) == 6
    assert stats["bins"][-1]["upper"] == 1
    buy = stats["replay"]["BUY"]["calibration"]
    assert buy["positive_return"]["rate"] == .75 and buy["validated_up"]["rate"] == .5
    assert buy["positive_return"]["error_pp"] == pytest.approx(2.5)
    assert stats["replay"]["SELL"]["calibration"]["positive_return"]["error_pp"] == pytest.approx(10)
    assert group["fundamentals_unknown_only_shadow"]["replay"]["BUY"]["trades"] == 1
    assert report["serving_policy_diagnostics"]["by_model_version"]["replacement_v2"]["chronological"]["rejected"]["BUY"]["trades"] == 0


def test_shadow_platt_purges_late_outcomes_and_holdout_mutations_cannot_change_fit():
    dates = pd.bdate_range("2026-01-05", periods=20, tz="Asia/Kolkata")
    p, v = _ledger(([.95] * 10 + [.05] * 10) * 20, (["UP"] * 8 + ["DOWN"] * 10 + ["UP"] * 2) * 20,
                   ([.01] * 8 + [-.01] * 10 + [.01] * 2) * 20)
    p["prediction_for_date"] = dates.repeat(20).strftime("%Y-%m-%d")
    p["decision_timestamp"] = (dates.repeat(20) - pd.Timedelta(hours=8, minutes=30))
    v.loc[0, "validated_at"] = dates[14].isoformat()
    _, diag = _report(p, v)
    shadow = diag["by_model_version"]["replacement_v2"]["shadow_platt"]
    assert shadow["status"] == "EVALUATED"
    assert shadow["fit_rows"] == 259 and shadow["fit_sessions"] == 13
    assert shadow["purged_session"] == dates[13].date().isoformat()
    assert shadow["holdout_rows"] == 120 and shadow["holdout_sessions"] == 6
    assert pd.Timestamp(shadow["last_fit_label"]) < pd.Timestamp(shadow["first_holdout_decision"])
    for side in ("BUY", "SELL"):
        assert shadow["calibrated"][side]["trades"] == 60
        assert shadow["calibrated"][side]["precision"] == shadow["calibrated"][side]["hit_rate"] == .8
    assert min(shadow["improvement"]["positive_return"].values()) > 0
    v.loc[[0, *range(260, 400)], "actual_d1_return"] *= -1
    _, altered = _report(p, v)
    other = altered["by_model_version"]["replacement_v2"]["shadow_platt"]
    assert other["fit"] == shadow["fit"]
    assert other["calibrated"]["BUY"]["hit_rate"] == .2


def test_missing_timestamp_and_nonfinite_outcomes_are_json_safe():
    p, v = _ledger([.8, .9], ["UP", "UP"], [np.nan, np.inf])
    p.loc[1, "decision_timestamp"] = None
    report, diag = _report(p, v)
    assert diag["scored_rows"] == 1
    assert report["all_validated"]["mean_actual_return"] is None
    group = diag["by_model_version"]["replacement_v2"]
    assert group["approved"]["positive_return"]["samples"] == 0
    assert group["approved"]["mean_session_roc_auc"] is None
    assert group["shadow_platt"]["status"] == "INSUFFICIENT_HISTORY"


def test_catchup_checkpoints_before_timeout_and_resumes(sources, monkeypatch):
    import delivery_production_refresh as refresh

    store, parser = sources
    index = pd.read_parquet(builder.FUND_AVAILABILITY).iloc[[1]]
    batch = pd.concat([index] * 255, ignore_index=True)
    batch["symbol"] = [f"S{i:03d}" for i in range(len(batch))]
    batch.to_parquet(builder.FUND_AVAILABILITY, index=False)
    checkpoints = []
    now = [0]
    monkeypatch.setattr(refresh, "time", Mock(monotonic=lambda: now[0]))

    def upload(path, name, **kwargs):
        if name.endswith(".json"):
            checkpoints.append(json.loads(path.read_text())["incremental_refresh"]["added"])

    def parse(filing):
        if filing["symbol"] == "S250":
            assert checkpoints == [250]
            assert len(builder._load_filing_cache()) == 250
            assert len(pd.read_parquet(builder.FUND_BROAD)) == 251
        if filing["symbol"] == "S252" and not now[0]:
            now[0] = 1201
            raise TimeoutError("interrupted second batch")
        return {**filing, "fundamental_revenue": 110.0}

    store.upload_or_update.side_effect = upload
    parser.side_effect = parse
    report = _refresh_fundamentals(store, decision_cutoff=CUTOFF, max_filings=1000)
    assert report["stop_reason"] == "TIME_BUDGET"
    assert checkpoints == [250, 252]
    assert report["failed"] == 1 and report["added"] == 252
    assert len(builder._load_filing_cache()) == 253
    resumed = _refresh_fundamentals(store, decision_cutoff=CUTOFF, max_filings=1000)
    assert resumed["attempted"] == resumed["added"] == 3
    assert len(builder._load_filing_cache()) == 255
    facts = pd.read_parquet(builder.FUND_BROAD)
    assert len(facts) == facts.symbol.nunique() == 256
    assert json.loads(builder.FUND_BROAD_META.read_text())["sha256"] == builder.sha256(builder.FUND_BROAD)


def test_xbrl_backoff_and_rate_limit_flush_partial_batch(sources, tmp_path, monkeypatch):
    import requests

    store, parser = sources
    monkeypatch.setattr(builder, "FUND_CACHE", tmp_path)
    session = Mock()
    monkeypatch.setattr(builder, "_fund_session", lambda: session)
    sleep = Mock()
    monkeypatch.setattr(builder, "time", Mock(sleep=sleep))
    limited = requests.Response()
    limited.status_code = 429
    limited.headers["Retry-After"] = "7"
    session.get.side_effect = [requests.Timeout(), limited, limited]

    def parse(filing):
        if filing["symbol"] == "ABC":
            builder._fund_xml(filing)
        return {**filing, "fundamental_revenue": 140.0}

    parser.side_effect = parse
    report = _refresh_fundamentals(store, decision_cutoff=CUTOFF, max_filings=1000)
    assert report["stop_reason"] == "NSE_429"
    assert report["attempted"] == 2 and report["failed"] == report["added"] == 1
    assert pd.read_parquet(builder.FUND_BROAD).symbol.tolist() == ["ABC", "BAD"]
    assert builder._load_filing_cache().parse_status.tolist() == ["parsed", "failed"]
    assert [c.args[0] for c in sleep.call_args_list] == [2, 7]
    assert all(c.kwargs["timeout"] == (5, 20) for c in session.get.call_args_list)
