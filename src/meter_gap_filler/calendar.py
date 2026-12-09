"""Expected 15-minute interval grid in America/Chicago, interval-ending convention.

A local day runs from local midnight to the next local midnight, so it has 92 intervals on the
spring-forward day, 100 on the fall-back day and 96 otherwise. Interval ends are kept as UTC epoch
seconds, which are unique even when a wall-clock time repeats.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from functools import lru_cache
from zoneinfo import ZoneInfo

import numpy as np

TZ_NAME = "America/Chicago"
TZ = ZoneInfo(TZ_NAME)
STEP = 900  # seconds per interval
SLOTS = 96  # wall-clock slots per day (interval end local time / 15 min, 1..96)


def local_midnight_epoch(day: date) -> int:
    """UTC epoch seconds of local midnight at the start of `day`."""
    return int(datetime.combine(day, time(0), tzinfo=TZ).timestamp())


def day_type(day: date) -> int:
    """0 for weekday, 1 for weekend (local calendar date)."""
    return 1 if day.weekday() >= 5 else 0


def local_date_of_instant(epoch: int) -> date:
    """Local calendar date containing the instant `epoch`."""
    return datetime.fromtimestamp(epoch, TZ).date()


def local_day_of_interval_end(epoch: int) -> date:
    """Local date of the day an interval belongs to (the date of its start)."""
    return datetime.fromtimestamp(epoch - STEP, TZ).date()


def epoch_to_iso(epoch: int) -> str:
    """ISO-8601 local time with UTC offset, as written in head-end files."""
    return datetime.fromtimestamp(epoch, TZ).isoformat()


def iso_to_epoch(text: str) -> int:
    """Parse an ISO-8601 timestamp with an explicit offset into UTC epoch seconds."""
    parsed = datetime.fromisoformat(text.strip())
    if parsed.tzinfo is None:
        raise ValueError(f"timestamp without UTC offset: {text!r}")
    return int(parsed.astimezone(UTC).timestamp())


@dataclass(frozen=True)
class DayGrid:
    """Interval ends of one local day plus their wall-clock slot and local end time."""

    day: date
    ends: np.ndarray  # int64 UTC epoch seconds
    slots: np.ndarray  # int16, wall-clock slot 1..96 (24:00 is slot 96)
    local_end: np.ndarray  # int64, local wall time as naive epoch seconds


@lru_cache(maxsize=4096)
def day_grid(day: date) -> DayGrid:
    """Expected interval ends for one local day (92, 96 or 100 intervals)."""
    start = local_midnight_epoch(day)
    stop = local_midnight_epoch(day + timedelta(days=1))
    count = (stop - start) // STEP
    ends = start + STEP * np.arange(1, count + 1, dtype=np.int64)
    slots = np.empty(count, dtype=np.int16)
    local = np.empty(count, dtype=np.int64)
    for i, end in enumerate(ends.tolist()):
        wall = datetime.fromtimestamp(end, TZ)
        minutes = wall.hour * 60 + wall.minute
        slots[i] = (minutes or 1440) // 15
        local[i] = end + int(wall.utcoffset().total_seconds())  # type: ignore[union-attr]
    return DayGrid(day, ends, slots, local)


def intervals_in_day(day: date) -> int:
    return int(day_grid(day).ends.size)


@dataclass(frozen=True)
class Grid:
    """Concatenated interval grid for a run of consecutive local days."""

    first_day: date
    days: tuple[date, ...]
    ends: np.ndarray  # int64 UTC epoch seconds, strictly increasing
    day_index: np.ndarray  # int32, index into `days`
    slots: np.ndarray  # int16, wall-clock slot 1..96
    weekend: np.ndarray  # int8, 1 on Saturday and Sunday
    local_end: np.ndarray  # int64, local wall time as naive epoch seconds
    day_starts: np.ndarray  # int64, index of each day's first interval, plus a final sentinel

    @property
    def size(self) -> int:
        return int(self.ends.size)

    def day_slice(self, day: date) -> slice:
        k = (day - self.first_day).days
        return slice(int(self.day_starts[k]), int(self.day_starts[k + 1]))

    def index_of_end(self, epoch: int) -> int:
        """Grid index of an interval end, or -1 when the instant is not on the grid."""
        i = int(np.searchsorted(self.ends, epoch))
        return i if i < self.size and int(self.ends[i]) == epoch else -1


def build_grid(first_day: date, last_day: date) -> Grid:
    if last_day < first_day:
        raise ValueError("last_day precedes first_day")
    days = tuple(first_day + timedelta(days=k) for k in range((last_day - first_day).days + 1))
    parts = [day_grid(d) for d in days]
    sizes = np.array([p.ends.size for p in parts], dtype=np.int64)
    starts = np.concatenate([[0], np.cumsum(sizes)])
    return Grid(
        first_day=first_day,
        days=days,
        ends=np.concatenate([p.ends for p in parts]),
        day_index=np.repeat(np.arange(len(days), dtype=np.int32), sizes),
        slots=np.concatenate([p.slots for p in parts]),
        weekend=np.repeat(np.array([day_type(d) for d in days], dtype=np.int8), sizes),
        local_end=np.concatenate([p.local_end for p in parts]),
        day_starts=starts,
    )
