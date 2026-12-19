import numpy as np
import pandas as pd

from swing_horizon_research import add_actions, calendar, features, outcomes


def test_historical_session_calendar():
    dates = calendar("2025-08-14", "2026-02-02")
    assert pd.Timestamp("2025-08-15") not in dates
    assert pd.Timestamp("2025-10-22") not in dates
    assert pd.Timestamp("2025-10-21") in dates
    assert pd.Timestamp("2026-02-01") in dates
    assert pd.Timestamp("2026-01-26") not in dates


def test_exact_next_session_open_and_no_missing_exit_substitution():
    p = pd.DataFrame(dict(isin=["A"]*4, sid=[0,1,2,3], open=[100,102,54,57],
                          close=[100,104,55,58], high=[101,105,56,59],
                          low=[99,101,52,56], log_ret=[np.nan, np.log(1.04),
                                                         np.log(110/104),np.log(58/55)]))
    assert np.isclose(outcomes(p,1).iloc[0],104/102-1)
    assert np.isclose(outcomes(p,2).iloc[0],110/102-1)
    assert np.isnan(outcomes(p,3).iloc[-1])
    p.loc[2,"high"] = p.loc[2,"low"]
    assert np.isnan(outcomes(p,2).iloc[0])
    assert np.isnan(outcomes(p.drop(index=1),1).iloc[0])


def test_split_ex_date_and_unresolved_identity():
    raw = pd.DataFrame(dict(isin=["A","B"], symbol=["ABC","XYZ"],
                            date=pd.to_datetime(["2026-03-02"]*2)))
    ca = pd.DataFrame(dict(isin=["A","C"], symbol=["ABC","XYZ"],
                           ex_date=pd.to_datetime(["2026-03-02"]*2),
                           subject=["Face Value Split From Rs 10 To Rs 5"]*2))
    got = add_actions(raw,ca)
    assert got.factor.iloc[0] == 2 and not got.unknown.iloc[0]
    assert got.unknown.iloc[1]


def test_feature_prefix_invariant_to_future_mutation():
    dates = calendar("2025-07-01","2026-03-02")
    panel = pd.DataFrame(dict(isin="A", date=dates, open=100., high=102., low=99.,
                              close=101., factor=1., dividend=0., unknown=False,
                              traded_value=3e7, delivery_pct=40.))
    first = features(panel, dates)
    cutoff = dates[-3]
    panel.loc[panel.date.gt(cutoff), "close"] *= 10
    second = features(panel, dates)
    cols = ["date","score","momentum","delivery","eligible"]
    pd.testing.assert_frame_equal(first.loc[first.date.le(cutoff),cols],
                                  second.loc[second.date.le(cutoff),cols])
    assert first.loc[first.date.eq(cutoff),"eligible"].iloc[0]
