from datetime import date

import pytest

import nse_bulk_eod_ingest
import nse_data_layer


FOLDER_MIME = "application/vnd.google-apps.folder"


class _Request:
    def __init__(self, payload):
        self.payload = payload

    def execute(self):
        return self.payload


class _Files:
    def __init__(self, children):
        self.children = children

    def list(self, **kwargs):
        # The ingestion discovery query is always "'<parent-id>' in parents".
        parent_id = kwargs["q"].split("'", 2)[1]
        return _Request({"files": self.children.get(parent_id, [])})


class _Service:
    def __init__(self, children):
        self._files = _Files(children)

    def files(self):
        return self._files


class _Store:
    def __init__(self, children):
        self.service = _Service(children)


def _folder(name, folder_id):
    return {"name": name, "id": folder_id, "mimeType": FOLDER_MIME}


def _file(name, file_id):
    return {"name": name, "id": file_id, "mimeType": "application/octet-stream"}


def test_archive_discovery_requires_real_canonical_parquet_inside_date_folder():
    children = {
        "root": [_folder("2026", "year")],
        "year": [_folder("10", "month")],
        "month": [
            _folder("06", "day06"),
            _folder("07", "day07"),
            _folder("08", "day08"),
            _folder("09", "day09"),
        ],
        "day06": [_file("BhavCopy_NSE_CM_0_0_0_20261006_F_0000.parquet", "p06")],
        # A ZIP-only date, an empty date folder, and unrelated files must not count.
        "day07": [_file("BhavCopy_NSE_CM_0_0_0_20261007_F_0000.csv.zip", "z07")],
        "day08": [],
        "day09": [
            _file("README.txt", "readme"),
            _file("BhavCopy_NSE_CM_0_0_0_20261009_F_0000.parquet", "p09"),
        ],
    }

    found = nse_bulk_eod_ingest._collect_dates_under_folder(
        _Store(children),
        "root",
        label="test",
    )

    assert found == {date(2026, 10, 6), date(2026, 10, 9)}


def test_eod_sync_raises_if_required_drive_parquet_upload_fails(monkeypatch, tmp_path):
    day = date(2026, 10, 7)
    parquet_path = tmp_path / "BhavCopy_NSE_CM_0_0_0_20261007_F_0000.parquet"
    zip_path = tmp_path / "BhavCopy_NSE_CM_0_0_0_20261007_F_0000.csv.zip"
    parquet_path.write_bytes(b"parquet-placeholder")
    calls = []

    def fake_upload(path, remote_path, mime):
        calls.append((path, remote_path, mime))
        if str(path).endswith(".parquet"):
            return {"status": "NOT_SYNCED", "error": "simulated upload failure"}
        return {"status": "OK", "remote_path": remote_path}

    monkeypatch.setattr(nse_data_layer, "_drive_upload", fake_upload)
    with pytest.raises(RuntimeError, match="Required NSE EOD parquet was not persisted"):
        nse_data_layer._sync_bulk_eod_to_drive(day, parquet_path, zip_path)

    assert any(
        call[1].endswith("/BhavCopy_NSE_CM_0_0_0_20261007_F_0000.parquet")
        for call in calls
    )


def test_cached_local_eod_parquet_retries_drive_upload(monkeypatch, tmp_path):
    day = date(2026, 10, 7)
    monkeypatch.setattr(nse_data_layer, "BULK_EOD_ROOT", tmp_path)
    parquet_path = (
        tmp_path
        / f"{day:%Y}"
        / f"{day:%m}"
        / f"{day:%d}"
        / f"BhavCopy_NSE_CM_0_0_0_{day:%Y%m%d}_F_0000.parquet"
    )
    parquet_path.parent.mkdir(parents=True)
    parquet_path.write_bytes(b"cached-parquet-placeholder")
    cached_frame = object()
    monkeypatch.setattr(nse_data_layer.pd, "read_parquet", lambda path: cached_frame)
    uploaded = []
    monkeypatch.setattr(
        nse_data_layer,
        "_sync_bulk_eod_to_drive",
        lambda trade_date, parquet, archive: uploaded.append((trade_date, parquet, archive)),
    )

    result = nse_data_layer.fetch_nse_eod_bhavcopy(day, sync_drive=True)

    assert result is cached_frame
    assert len(uploaded) == 1
    assert uploaded[0][0] == day
    assert uploaded[0][1] == parquet_path


def test_latest_expected_session_skips_unpublished_current_day():
    from datetime import datetime
    from zoneinfo import ZoneInfo

    ist = ZoneInfo("Asia/Kolkata")
    # Early morning Monday (08:10 IST, like Dec 21 throttled cron) -> Friday
    assert nse_bulk_eod_ingest._latest_expected_session_ist(
        datetime(2026, 12, 21, 8, 10, tzinfo=ist)
    ) == date(2026, 12, 18)
    # Midday Wednesday (12:48 IST, like Dec 23 throttled cron) -> Tuesday
    assert nse_bulk_eod_ingest._latest_expected_session_ist(
        datetime(2026, 12, 23, 12, 48, tzinfo=ist)
    ) == date(2026, 12, 22)
    # Post-close Wednesday (20:15 IST) -> Wednesday
    assert nse_bulk_eod_ingest._latest_expected_session_ist(
        datetime(2026, 12, 23, 20, 15, tzinfo=ist)
    ) == date(2026, 12, 23)
    # Sunday -> Friday
    assert nse_bulk_eod_ingest._latest_expected_session_ist(
        datetime(2026, 12, 20, 20, 0, tzinfo=ist)
    ) == date(2026, 12, 18)
    # Early morning Friday (03:41 IST, like Dec 17/18 throttled cron) -> Thursday
    assert nse_bulk_eod_ingest._latest_expected_session_ist(
        datetime(2026, 12, 18, 3, 41, tzinfo=ist)
    ) == date(2026, 12, 17)
