import pandas as pd
import pytest
from unittest.mock import Mock

from nse_delivery_data_layer import (
    RESEARCH_SERIES,
    fetch_mto_delivery_day,
    load_delivery_history,
    parse_mto_bytes,
    parse_full_bhavcopy_delivery_bytes,
)


def test_parse_mto_record_type_20():
    payload = (
        b"Security Wise Delivery Position\n"
        b"Record Type,Sr No,Name of Security,Series,"
        b"Quantity Traded,Deliverable Quantity,Percent\n"
        b"20,1,RELIANCE,EQ,100000,50000,50.00\n"
        b"20,2,ABC,SM,1000,700,70.00\n"
        b"10,3,HEADER,EQ,0,0,0.00\n"
    )

    out = parse_mto_bytes(
        payload,
        "2019-01-14",
        archive_url="https://nsearchives.nseindia.com/test",
    )

    assert len(out) == 2
    assert set(out["symbol"]) == {"RELIANCE", "ABC"}
    assert set(out["series"]) == {"EQ", "SM"}
    assert float(
        out.loc[out["symbol"].eq("RELIANCE"), "delivery_qty"].iloc[0]
    ) == 50000
    assert float(
        out.loc[out["symbol"].eq("RELIANCE"), "delivery_pct"].iloc[0]
    ) == 50.0


def test_research_series_policy():
    assert RESEARCH_SERIES == (
        "EQ",
        "BE",
        "BZ",
        "SM",
        "ST",
        "SZ",
    )


def test_load_delivery_history_missing_root(tmp_path):
    out = load_delivery_history(tmp_path)
    assert out.empty


def test_delivery_sync_candidate_dates_respects_end_date_and_session_cutoff(monkeypatch):
    from datetime import date, datetime
    from zoneinfo import ZoneInfo

    import nse_delivery_daily_sync

    ist = ZoneInfo("Asia/Kolkata")
    assert nse_delivery_daily_sync._latest_expected_session_ist(
        datetime(2026, 12, 23, 12, 48, tzinfo=ist)
    ) == date(2026, 12, 22)
    assert nse_delivery_daily_sync._latest_expected_session_ist(
        datetime(2026, 12, 23, 20, 15, tzinfo=ist)
    ) == date(2026, 12, 23)

    dates = nse_delivery_daily_sync._candidate_dates(5, end_date=date(2026, 12, 22))
    assert max(dates) == date(2026, 12, 22)
    assert date(2026, 12, 23) not in dates

    monkeypatch.setattr(
        nse_delivery_daily_sync,
        "_latest_expected_session_ist",
        lambda now=None: date(2026, 12, 22),
    )
    default_dates = nse_delivery_daily_sync._candidate_dates(5)
    assert max(default_dates) == date(2026, 12, 22)


def test_delivery_fetch_retries_truncated_redirect(monkeypatch):
    monkeypatch.setattr("nse_delivery_data_layer.time.sleep", lambda _: None)
    error = RuntimeError(
        "Calling read(decode_content=False) is not supported after "
        "read(decode_content=True) was called."
    )
    session = Mock()
    session.get.side_effect = [
        error,
        Mock(status_code=200, content=b"20,1,RELIANCE,EQ,100,60,60.00\n"),
    ]

    out, status, message = fetch_mto_delivery_day(
        "2026-12-29", session=session, retries=3
    )

    assert status == "OK"
    assert out["symbol"].tolist() == ["RELIANCE"]
    assert session.get.call_count == 2
    session.close.assert_called_once()


def test_delivery_fetch_exhausted_redirect_retries_and_unrelated_error(monkeypatch):
    monkeypatch.setattr("nse_delivery_data_layer.time.sleep", lambda _: None)
    session = Mock()
    session.get.side_effect = RuntimeError(
        "Calling read(decode_content=False) is not supported after "
        "read(decode_content=True) was called."
    )
    out, status, message = fetch_mto_delivery_day(
        "2026-12-29", session=session, retries=2
    )
    assert out.empty and status == "ERROR"
    assert "decode_content" in message
    assert session.get.call_count == 4

    session.get.side_effect = RuntimeError("unrelated programming error")
    with pytest.raises(RuntimeError, match="unrelated programming error"):
        fetch_mto_delivery_day("2026-12-29", session=session, retries=2)


def test_official_full_bhavcopy_fallback_checks_session(monkeypatch):
    monkeypatch.setattr("nse_delivery_data_layer.time.sleep", lambda _: None)
    payload = (
        b"SYMBOL, SERIES, DATE1, TTL_TRD_QNTY, DELIV_QTY, DELIV_PER\n"
        b"RELIANCE, EQ, 29-Dec-2026, 1000, 600, 60.00\n"
        b"BAD, EQ, 29-Dec-2026, 1000, 1300, 130.00\n"
    )
    session = Mock()
    session.get.side_effect = [
        Mock(status_code=404),
        Mock(status_code=200, content=payload),
    ]
    out, status, message = fetch_mto_delivery_day("2026-12-29", session=session, retries=1)
    assert status == "OK"
    assert out["symbol"].tolist() == ["RELIANCE"]
    assert out["delivery_pct"].tolist() == [60.0]
    assert out["source"].tolist() == ["NSE_OFFICIAL_FULL_BHAVCOPY_DELIVERY"]
    assert "sec_bhavdata_full_29122026.csv" in session.get.call_args.args[0]
    assert parse_full_bhavcopy_delivery_bytes(payload, "2026-12-28").empty
    assert parse_full_bhavcopy_delivery_bytes(b"<html>Access Denied</html>", "2026-12-29").empty
