"""Small, dependency-free NSE cash/equity trading calendar shared by workers and CI."""
from __future__ import annotations

from datetime import date, timedelta

# Regular NSE CM/equity holidays. Special sessions have separate timings.
HOLIDAYS = frozenset(
    date.fromisoformat(value)
    for value in (
        "2026-01-15", "2026-01-26", "2026-03-03", "2026-03-26",
        "2026-03-31", "2026-04-03", "2026-04-14", "2026-05-01",
        "2026-05-28", "2026-06-26", "2026-09-14", "2026-10-02",
        "2026-10-20", "2026-11-10", "2026-11-24", "2026-12-25",
        # https://nsearchives.nseindia.com/content/circulars/CMTR78111.pdf
        "2027-01-26", "2027-03-10", "2027-03-22", "2027-03-26",
        "2027-04-14", "2027-04-15", "2027-04-19", "2027-05-17",
        "2027-06-16", "2027-10-29",
    )
)


def is_nse_trading_day(value: date) -> bool:
    """Return True only for NSE weekdays not listed in the known holiday calendar."""
    return value.weekday() < 5 and value not in HOLIDAYS


def previous_trading_day(value: date) -> date:
    """Return the most recent NSE trading day strictly before ``value``."""
    candidate = value - timedelta(days=1)
    while not is_nse_trading_day(candidate):
        candidate -= timedelta(days=1)
    return candidate


def next_trading_day(value: date) -> date:
    """Return the next NSE trading day strictly after ``value``."""
    candidate = value + timedelta(days=1)
    while not is_nse_trading_day(candidate):
        candidate += timedelta(days=1)
    return candidate
