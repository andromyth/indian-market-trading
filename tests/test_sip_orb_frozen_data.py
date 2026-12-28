import numpy as np
import pandas as pd
import pytest

from scripts import sip_orb_frozen_data as D


def _bars(days, prices, freq="5min", n=75, start="09:15"):
    frames = []
    for day, px in zip(days, prices):
        idx = pd.date_range(f"{day} {start}", periods=n, freq=freq)
        frames.append(pd.DataFrame({"timestamp": idx, "Open": px, "High": px + 1, "Low": px - 1,
                                    "Close": px, "Volume": 100}))
    return pd.concat(frames, ignore_index=True)


DAYS = ["2025-09-18", "2025-09-19", "2025-09-22"]
EVENT = [(pd.Timestamp("2025-09-22", tz="Asia/Kolkata"), 0.2, "split 1:5")]


def test_raw_break_is_adjusted_once():
    df, applied = D.adjust_frame(_bars(DAYS, [600.0, 700.0, 145.0]), EVENT)
    assert len(applied) == 1
    assert df["Close"].iloc[0] == pytest.approx(120.0)
    assert df["Volume"].iloc[0] == pytest.approx(500.0)
    again, applied_again = D.adjust_frame(df, EVENT)
    assert applied_again == []
    assert np.allclose(again["Close"], df["Close"])


def test_adjusted_source_is_untouched_and_demerger_keeps_volume():
    _, applied = D.adjust_frame(_bars(DAYS, [120.0, 140.0, 145.0]), EVENT)
    assert applied == []
    demerger = [(EVENT[0][0], None, "demerger")]
    df, applied = D.adjust_frame(_bars(DAYS, [660.0, 660.0, 400.0]), demerger)
    assert len(applied) == 1
    assert df["Close"].iloc[0] == pytest.approx(400.0)
    assert df["Volume"].iloc[0] == 100


def test_freeze_drops_holdout_and_archives_agree_after_adjustment(tmp_path):
    raw, snap, out = tmp_path / "raw", tmp_path / "snap", tmp_path / "out"
    days = DAYS + ["2026-05-07"]
    five = raw / D.ARCH5 / "symbol=ABC"
    one = raw / D.ARCH1 / "symbol=ABC"
    five.mkdir(parents=True)
    one.mkdir(parents=True)
    _bars(days, [120.0, 140.0, 145.0, 150.0]).to_parquet(five / "ABC.parquet")
    _bars(days, [600.0, 700.0, 145.0, 150.0], freq="1min", n=375).to_parquet(one / "ABC.parquet")
    D.freeze(raw, snap)
    assert (D.timestamps(pd.read_parquet(snap / D.ARCH5 / "symbol=ABC" / "ABC.parquet")) < D.S.CUTOFF).all()
    frozen_1m = pd.read_parquet(snap / D.ARCH1 / "symbol=ABC" / "ABC.parquet")
    again = D.S.resample_1m_to_5m_pre_cutoff(frozen_1m)
    original = D.S.resample_1m_to_5m_pre_cutoff(pd.read_parquet(one / "ABC.parquet"))
    pd.testing.assert_frame_equal(again, original, check_freq=False, check_dtype=False)
    report = D.adjust_root(snap, out, {"ABC": EVENT})
    assert [a["archive"] for a in report["actions_applied"]] == ["olo_minute_archive"]
    assert report["unexplained_breaks"] == []
    assert report["cross_check_after_adjustment"][0]["median_rel_diff"] == 0.0


def test_action_table_is_well_formed():
    events = D.load_events()
    assert events["ADANIPOWER"][0][1] == pytest.approx(0.2)
    assert all(f is None or 0 < f < 1 for rows in events.values() for _, f, _ in rows)


def test_datetime_index_with_duplicate_rows():
    df = _bars(DAYS, [600.0, 700.0, 145.0]).rename(columns={"timestamp": "Datetime"}).set_index("Datetime")
    df.index = df.index.tz_localize("Asia/Kolkata")
    out, applied = D.adjust_frame(pd.concat([df, df.iloc[:3]]), EVENT)
    assert len(applied) == 1
    assert out["Close"].iloc[0] == pytest.approx(120.0)
