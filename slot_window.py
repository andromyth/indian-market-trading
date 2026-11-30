"""Five-minute slot windows for the intraday desk.

Pure planning helpers: which slots the desk should show, and which empty
placeholder rows to trim. Kept separate from ``intraday_prediction_cycle``
because that module is about choosing persisted prediction cycles, and from
``slot_table`` because that module shapes display rows.

Both new modules exist so a running Streamlit process that still caches older
versions of the long-lived modules can import this code from disk.
"""
from __future__ import annotations

from datetime import date, datetime, time, timedelta
from typing import Any, Iterable

from intraday_prediction_cycle import SESSION_CLOSE, SESSION_OPEN

# The desk shows this many already-persisted slots before the current slot.
# Prediction persistence always trails quote capture by at least part of a
# slot, so a forward-only window renders an all-PENDING table while stored
# cycles (the ones feeding the header cards) exist just behind it.
DEFAULT_SLOT_HISTORY = 12

# Slot labels describe when a forecast was made; every forecast targets the
# same 15:30 close, so far-future slots are guaranteed-empty placeholders.
# Show only the next few so the table stays focused on persisted results.
DEFAULT_SLOT_UPCOMING = 6

# Prediction persistence trails quote capture by a slot or two (the capture
# worker drains the newest cycles first, and inference is time-capped). An
# elapsed slot inside this grace window is still expected to arrive.
DEFAULT_INFERENCE_LAG_SLOTS = 2

SLOT_MINUTES = 5


def _floor_to_slot(moment: datetime) -> datetime:
    """Floor a timestamp to the five-minute boundary used as a cycle label."""
    return moment.replace(
        minute=(moment.minute // SLOT_MINUTES) * SLOT_MINUTES, second=0, microsecond=0
    )


def session_slot_window(
    now_ist: Any,
    *,
    history_slots: int = DEFAULT_SLOT_HISTORY,
    upcoming_slots: int = DEFAULT_SLOT_UPCOMING,
    session_open: time = SESSION_OPEN,
    session_close: time = SESSION_CLOSE,
) -> tuple[datetime, datetime, datetime, datetime]:
    """Return ``(window_start, window_end, current_slot, close_ts)``.

    Slots are labelled on absolute five-minute boundaries because the capture
    worker stamps each prediction cycle with ``now.floor("5min")``. The window
    starts ``history_slots`` slots before the current one (never earlier than
    the session open) so persisted cycles stay visible while the newest slot is
    still being inferred, and ends ``upcoming_slots`` slots after it because
    every forecast targets the same session close. ``current_slot`` is the
    in-progress cycle; slots before it are expected to have a stored
    prediction already.

    The helper is pure: it reads no clock, Drive, or config.
    """
    if not isinstance(now_ist, datetime):
        raise TypeError("now_ist must be a datetime or pandas Timestamp")
    tzinfo = now_ist.tzinfo
    session_day = now_ist.date()
    open_ts = datetime.combine(session_day, session_open, tzinfo=tzinfo)
    close_ts = datetime.combine(session_day, session_close, tzinfo=tzinfo)
    current = _floor_to_slot(now_ist)
    if current < open_ts:
        current = open_ts
    history_minutes = max(0, int(history_slots)) * SLOT_MINUTES
    upcoming_minutes = max(0, int(upcoming_slots)) * SLOT_MINUTES
    window_start = max(open_ts, current - timedelta(minutes=history_minutes))
    window_end = min(close_ts, current + timedelta(minutes=upcoming_minutes))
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
