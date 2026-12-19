import numpy as np
import pandas as pd

from nifty_execution_archive import normalize, recover_opens, resample, verified_sessions


def minute_fixture(day):
    # Deterministic unit-test fixture; not research evidence.
    stamps = pd.date_range(day + " 09:15", periods=375, freq="min")
    value = np.arange(len(stamps)) / 100 + 100
    return normalize(pd.DataFrame(dict(Timestamp=stamps, Open=value,
                                      High=value+.02, Low=value-.01, Close=value+.01)))


def test_exact_five_minute_clock_and_missing_minute_rejected():
    minutes = minute_fixture("2026-03-02")
    bars = resample(minutes)
    assert len(bars) == 75
    assert bars.index[0] == minutes.index[0] + pd.Timedelta(minutes=5)
    assert bars.Open.iloc[0] == minutes.Open.iloc[0]
    assert bars.Close.iloc[0] == minutes.Close.iloc[4]
    missing = resample(minutes.drop(minutes.index[1]))
    assert bars.index[0] not in missing.index
    accepted, audit = verified_sessions(missing, bars.Close)
    assert accepted.empty and not audit[0]["accepted"]


def test_recovery_preserves_complete_original_sessions_and_never_uses_close():
    bars = resample(minute_fixture("2026-03-02"))
    original = bars.Open.set_axis(bars.index - pd.Timedelta(minutes=5)) + .001
    recovered, _ = recover_opens(bars.Close, original, bars)
    pd.testing.assert_series_equal(recovered, original)
    partial = original.iloc[:4]
    recovered, audit = recover_opens(bars.Close, partial, bars)
    assert audit[0]["accepted"]
    pd.testing.assert_series_equal(recovered, bars.Open.set_axis(original.index))
    rejected, audit = recover_opens(bars.Close * 1.02, partial, bars)
    assert not audit[0]["accepted"]
    pd.testing.assert_series_equal(rejected, partial)


def test_future_session_mutation_cannot_change_prior_recovery():
    prior = resample(minute_fixture("2026-03-02"))
    future = resample(minute_fixture("2026-03-04"))
    all_bars = pd.concat([prior, future])
    reference = all_bars.Close.copy()
    empty = prior.Open.iloc[:0]
    old, _ = recover_opens(reference, empty, all_bars)
    all_bars.loc[future.index] *= 1.1
    new, _ = recover_opens(reference, empty, all_bars)
    pd.testing.assert_series_equal(old.loc[:prior.index[-1]], new)
