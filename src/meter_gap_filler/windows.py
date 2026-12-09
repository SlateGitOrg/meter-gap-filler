"""Register windows: spans between consecutive reads of the same serial."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .ingest import Read


@dataclass
class Window:
    window_id: str
    meter_id: str
    serial: str
    start: int  # UTC epoch seconds of the earlier read
    end: int  # UTC epoch seconds of the later read
    start_wh: int
    end_wh: int
    lo: int  # meter-local grid indices [lo, hi): intervals ending in (start, end]
    hi: int
    rollback: bool
    flags: set[str] = field(default_factory=set)
    status: str = ""
    n_estimated: int = 0
    trusted_wh: int = 0
    vee_wh: int | None = None

    @property
    def delta_wh(self) -> int:
        return self.end_wh - self.start_wh

    @property
    def bracketed(self) -> bool:
        return not self.rollback


def build_windows(meter_id: str, reads: list[Read], ends: np.ndarray) -> list[Window]:
    """Windows from consecutive reads of one serial, over a meter's interval grid.

    A missing midnight read simply makes the window wider. A read lower than its predecessor on
    the same serial is a register rollback: its window is not bracketed. Windows from different
    serials never pair up, so a meter exchange is not a rollback. Where windows overlap, earlier
    ones keep their intervals.
    """
    by_serial: dict[str, list[Read]] = {}
    for read in reads:
        by_serial.setdefault(read.serial, []).append(read)
    candidates: list[tuple[int, int, str, Read, Read]] = []
    for serial, serial_reads in by_serial.items():
        ordered = sorted(serial_reads, key=lambda r: r.read_at)
        for a, b in zip(ordered, ordered[1:], strict=False):
            candidates.append((a.read_at, b.read_at, serial, a, b))
    candidates.sort(key=lambda c: c[:3])

    windows: list[Window] = []
    claimed = 0
    for _, _, serial, a, b in candidates:
        lo = max(int(np.searchsorted(ends, a.read_at, side="right")), claimed)
        hi = int(np.searchsorted(ends, b.read_at, side="right"))
        if hi <= lo:
            continue
        claimed = hi
        windows.append(
            Window(
                window_id=f"{meter_id}-W{len(windows) + 1:03d}",
                meter_id=meter_id,
                serial=serial,
                start=a.read_at,
                end=b.read_at,
                start_wh=a.wh,
                end_wh=b.wh,
                lo=lo,
                hi=hi,
                rollback=b.wh < a.wh,
            )
        )
    return windows
