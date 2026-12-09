"""Small hand-built head-end drops for rule-by-rule tests."""

from __future__ import annotations

import csv
import re
from datetime import date, timedelta
from pathlib import Path

from meter_gap_filler.calendar import day_grid, epoch_to_iso, local_midnight_epoch
from meter_gap_filler.ingest import ingest_dir, wh_to_kwh
from meter_gap_filler.pipeline import VeeResult, run_vee

FIRST = date(2026, 10, 12)  # a Monday
ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def squash(text: str) -> str:
    """Strip ANSI codes and collapse whitespace, as CI output assertions require."""
    return " ".join(ANSI.sub("", text).split())


def flat_truth(days: int, wh: int = 100, first: date = FIRST) -> dict[date, list[int]]:
    return {
        first + timedelta(days=k): [wh] * len(day_grid(first + timedelta(days=k)).ends)
        for k in range(days)
    }


def make_drop(
    path: Path,
    truth: dict[date, list[int]],
    *,
    observed: dict[tuple[date, int], int] | None = None,
    drop: set[tuple[date, int]] | None = None,
    skip_reads: set[date] | None = None,
    skip_final_read: bool = False,
    register_shift: dict[date, int] | None = None,
    meter: str = "T001",
    serial: str = "S1",
    base: int = 1_000_000,
) -> Path:
    """Write intervals.csv and registers.csv for one meter.

    `truth` gives true Wh per local day; the register follows truth. `observed` overrides reported
    values, `drop` removes intervals, `skip_reads` omits the midnight read that opens a day, and
    `register_shift` adds Wh to the read that opens a day (and to every later one).
    """
    observed, drop = observed or {}, drop or set()
    skip_reads, register_shift = skip_reads or set(), register_shift or {}
    path.mkdir(parents=True, exist_ok=True)
    days = sorted(truth)
    with (path / "intervals.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["meter_id", "serial", "interval_end", "kwh", "status", "file_seq"])
        for day in days:
            for i, end in enumerate(day_grid(day).ends.tolist()):
                if (day, i) in drop:
                    continue
                wh = observed.get((day, i), truth[day][i])
                writer.writerow([meter, serial, epoch_to_iso(end), wh_to_kwh(wh), "A", 1])
    with (path / "registers.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["meter_id", "serial", "read_at", "register_kwh"])
        running, shift = base, 0
        for day in days:
            shift += register_shift.get(day, 0)
            if day not in skip_reads:
                instant = epoch_to_iso(local_midnight_epoch(day))
                writer.writerow([meter, serial, instant, wh_to_kwh(running + shift)])
            running += sum(truth[day])
        if not skip_final_read:
            end = int(day_grid(days[-1]).ends[-1])
            writer.writerow([meter, serial, epoch_to_iso(end), wh_to_kwh(running + shift)])
    return path


def run_dir(path: Path) -> VeeResult:
    return run_vee(ingest_dir(path))


def meter_result(result: VeeResult, meter: str = "T001"):
    return next(m for m in result.meters if m.meter_id == meter)
