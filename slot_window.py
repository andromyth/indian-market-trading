"""Five-minute slot windows for the intraday desk.

Pure planning helpers: which slots the desk should show, and which empty
placeholder rows to trim. Kept separate from ``intraday_prediction_cycle``
because that module is about choosing persisted prediction cycles, and from
``slot_table`` because that module shapes display rows.

Both new modules exist so a running Streamlit process that still caches older
versions of the long-lived modules can import this code from disk.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from typing import Any, Iterable

from intraday_prediction_cycle import SESSION_CLOSE, SESSION_OPEN
from nse_trading_calendar import (
    is_nse_trading_day,
    next_trading_day,
    previous_trading_day,
)

# The desk shows this many already-persisted slots before the current slot.
# Prediction persistence always trails quote capture by at least part of a
# slot, so a forward-only window renders an all-PENDING table while stored
# cycles (the ones feeding the header cards) exist just behind it.
DEFAULT_SLOT_HISTORY = 12

# Prediction persistence trails quote capture by a slot or two (the capture
# worker drains the newest cycles first, and inference is time-capped). An
# elapsed slot inside this grace window is still expected to arrive.
DEFAULT_INFERENCE_LAG_SLOTS = 2

SLOT_MINUTES = 5

# The desk keeps the just-completed session visible after the close until two
# hours before the next NSE regular open. The cutoff is therefore 07:15 IST on
# the next trading day.
DEFAULT_RETENTION_LEAD = timedelta(hours=2)


@dataclass(frozen=True)
class IntradayDisplaySession:
    """The session the intraday desk should display at a given moment."""

    session_date: date | None
    retained_after_close: bool
    next_open: datetime | None
    retention_until: datetime | None

    @property
    def is_reset(self) -> bool:
        """True inside the two-hour pre-open window before the next session."""
        return self.session_date is None


def _next_session_open(now_ist: datetime) -> datetime:
    """Return the next NSE regular-session open strictly after ``now_ist``."""
    current_day = now_ist.date()
    if is_nse_trading_day(current_day) and now_ist.time() < SESSION_OPEN:
        return datetime.combine(current_day, SESSION_OPEN, tzinfo=now_ist.tzinfo)
    return datetime.combine(
        next_trading_day(current_day), SESSION_OPEN, tzinfo=now_ist.tzinfo
    )


def resolve_intraday_display_session(
    now_ist: Any,
    *,
    retention_lead: timedelta = DEFAULT_RETENTION_LEAD,
) -> IntradayDisplaySession:
    """Resolve which completed session the intraday desk should keep showing.

    During the regular session the desk shows today's live table. Outside the
    session it keeps the just-completed session visible until ``retention_lead``
    before the next NSE open (07:15 IST by default), then resets for the
    upcoming session. Weekends and holidays resolve to the last completed
    trading day, so Friday's table survives until Monday 07:15 IST.

    The helper is pure: it reads no clock, Drive, or config.
    """
    if not isinstance(now_ist, datetime):
        raise TypeError("now_ist must be a datetime or pandas Timestamp")
    current_day = now_ist.date()
    if (
        is_nse_trading_day(current_day)
        and SESSION_OPEN <= now_ist.time() < SESSION_CLOSE
    ):
        return IntradayDisplaySession(
            session_date=current_day,
            retained_after_close=False,
            next_open=_next_session_open(now_ist),
            retention_until=None,
        )

    next_open = _next_session_open(now_ist)
    retention_until = next_open - retention_lead
    if now_ist >= retention_until:
        return IntradayDisplaySession(
            session_date=None,
            retained_after_close=False,
            next_open=next_open,
            retention_until=retention_until,
        )

    if is_nse_trading_day(current_day) and now_ist.time() >= SESSION_CLOSE:
        session_date = current_day
    else:
        session_date = previous_trading_day(current_day)
    return IntradayDisplaySession(
        session_date=session_date,
        retained_after_close=True,
        next_open=next_open,
        retention_until=retention_until,
    )


def _floor_to_slot(moment: datetime) -> datetime:
    """Floor a timestamp to the five-minute boundary used as a cycle label."""
    return moment.replace(
        minute=(moment.minute // SLOT_MINUTES) * SLOT_MINUTES, second=0, microsecond=0
    )


def session_slot_window(
    now_ist: Any,
    *,
    session_open: time = SESSION_OPEN,
    session_close: time = SESSION_CLOSE,
    session_day: date | None = None,
) -> tuple[datetime, datetime, datetime, datetime]:
    """Return ``(window_start, window_end, current_slot, close_ts)``.

    Slots are labelled on absolute five-minute boundaries because the capture
    worker stamps each prediction cycle with ``now.floor("5min")``. The window
    always starts at the session open so the desk shows every 5-minute slot
    from the start of the trading day through the session close. ``current_slot``
    is the in-progress cycle; slots before it are expected to have a stored
    prediction already.

    ``session_day`` lets the desk render a retained session after midnight or
    over a weekend. When the clock is past that session's close, ``current_slot``
    is clamped to the close so every slot is treated as elapsed.

    The helper is pure: it reads no clock, Drive, or config.
    """
    if not isinstance(now_ist, datetime):
        raise TypeError("now_ist must be a datetime or pandas Timestamp")
    tzinfo = now_ist.tzinfo
    if session_day is None:
        session_day = now_ist.date()
    open_ts = datetime.combine(session_day, session_open, tzinfo=tzinfo)
    close_ts = datetime.combine(session_day, session_close, tzinfo=tzinfo)
    current = _floor_to_slot(now_ist)
    if current < open_ts:
        current = open_ts
    if current > close_ts:
        current = close_ts
    window_start = open_ts
    window_end = close_ts
    return window_start, window_end, current, close_ts


def is_slot_lagging(
    slot: Any,
    current: Any,
    *,
    lag_slots: int = DEFAULT_INFERENCE_LAG_SLOTS,
) -> bool:
    """True when an elapsed slot is recent enough to still be in flight.

    Prediction persistence trails quote capture, so the last few elapsed slots
    routinely have no prediction file yet. Those are pending, not gaps; calling
    them ``MISSING`` would report a pipeline failure every refresh. Only slots
    older than the grace window count as genuine holes.
    """
    if slot >= current:
        return False
    grace = timedelta(minutes=max(0, int(lag_slots)) * SLOT_MINUTES)
    return (current - slot) <= grace


def trim_leading_empty_slots(
    slots: Iterable[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Drop placeholder rows that precede every stored cycle.

    The table must never open on a screenful of empty rows: start at the
    oldest stored prediction inside the window, or at the current slot when
    nothing in the window was persisted yet. Gaps *between* stored cycles are
    kept so a real pipeline hole stays visible.
    """
    items = list(slots)
    start = next(
        (index for index, item in enumerate(items) if item.get("prediction")),
        None,
    )
    if start is None:
        start = next(
            (index for index, item in enumerate(items) if item.get("is_upcoming")),
            max(0, len(items) - 1),
        )
    return items[start:]
