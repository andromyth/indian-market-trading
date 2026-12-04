from datetime import date

from nse_trading_calendar import (
    HOLIDAYS,
    is_nse_trading_day,
    next_trading_day,
    previous_trading_day,
)


def test_weekday_not_in_holiday_calendar_is_trading_day():
    assert is_nse_trading_day(date(2026, 11, 6))


def test_weekend_is_not_trading_day():
    assert not is_nse_trading_day(date(2026, 11, 7))


def test_exchange_holiday_is_not_trading_day():
    assert date(2026, 11, 10) in HOLIDAYS
    assert not is_nse_trading_day(date(2026, 11, 10))


def test_previous_trading_day_skips_weekends_and_holidays():
    # 2026-11-30 is a Monday; the prior session is Friday 2026-11-27.
    assert previous_trading_day(date(2026, 11, 30)) == date(2026, 11, 27)
    # 2026-11-24 is an NSE holiday; the prior session is Monday 2026-11-23.
    assert previous_trading_day(date(2026, 11, 24)) == date(2026, 11, 23)


def test_next_trading_day_skips_weekends_and_holidays():
    # 2026-11-27 is a Friday; the next session is Monday 2026-11-30.
    assert next_trading_day(date(2026, 11, 27)) == date(2026, 11, 30)
    # 2026-11-24 is an NSE holiday; the next session is Wednesday 2026-11-25.
    assert next_trading_day(date(2026, 11, 24)) == date(2026, 11, 25)
