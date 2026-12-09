"""Edit log: one row for every change VEE makes to an interval."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Edit:
    meter_id: str
    interval_end: int  # UTC epoch seconds
    old_wh: int | None
    new_wh: int | None
    rule: str
    method: str
    window_id: str | None = None

    def sort_key(self) -> tuple:
        return (self.meter_id, self.interval_end, self.rule, self.method)


def sorted_edits(edits: list[Edit]) -> list[Edit]:
    """Total, stable order so repeated runs produce identical logs."""
    return sorted(edits, key=Edit.sort_key)
