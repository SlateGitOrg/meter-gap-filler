"""Head-end file ingestion: interval CSV and register CSV into integer Wh."""

from __future__ import annotations

import csv
from collections import defaultdict
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from pathlib import Path

import numpy as np

from .audit import Edit
from .calendar import iso_to_epoch

INTERVAL_COLUMNS = ("meter_id", "serial", "interval_end", "kwh", "status", "file_seq")
REGISTER_COLUMNS = ("meter_id", "serial", "read_at", "register_kwh")


@dataclass(frozen=True)
class Read:
    read_at: int  # UTC epoch seconds
    serial: str
    wh: int


@dataclass
class MeterInput:
    meter_id: str
    ends: np.ndarray  # int64 UTC epoch seconds, strictly increasing
    wh: np.ndarray  # int64
    serials: list[str]
    status: list[str]
    reads: list[Read]  # sorted by (read_at, serial)


@dataclass
class Ingested:
    meters: dict[str, MeterInput]
    edits: list[Edit] = field(default_factory=list)
    stats: dict[str, int] = field(default_factory=dict)


def kwh_to_wh(text: str) -> int:
    """Exact kWh decimal string to integer Wh (rounded half-even beyond 3 decimals)."""
    try:
        return int((Decimal(text.strip()) * 1000).to_integral_value())
    except InvalidOperation as exc:
        raise ValueError(f"not a number: {text!r}") from exc


def wh_to_kwh(wh: int) -> str:
    """Integer Wh to a kWh string with exactly three decimals."""
    sign = "-" if wh < 0 else ""
    whole, frac = divmod(abs(wh), 1000)
    return f"{sign}{whole}.{frac:03d}"


def _rows(path: Path, columns: tuple[str, ...]):
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        header = next(reader, None)
        if header is None or tuple(h.strip() for h in header) != columns:
            raise ValueError(f"{path.name}: expected header {','.join(columns)}")
        for number, row in enumerate(reader, start=2):
            if not row:
                continue
            if len(row) != len(columns):
                raise ValueError(f"{path.name}:{number}: expected {len(columns)} fields")
            yield number, row


def read_registers(path: Path) -> tuple[dict[str, list[Read]], int]:
    """Parse the register CSV. Repeated (meter, serial, read_at) keys keep the last row."""
    latest: dict[tuple[str, str, int], int] = {}
    repeats = 0
    for number, row in _rows(path, REGISTER_COLUMNS):
        meter, serial, read_at, kwh = (cell.strip() for cell in row)
        try:
            key = (meter, serial, iso_to_epoch(read_at))
            wh = kwh_to_wh(kwh)
        except ValueError as exc:
            raise ValueError(f"{path.name}:{number}: {exc}") from exc
        repeats += key in latest
        latest[key] = wh
    by_meter: dict[str, list[Read]] = defaultdict(list)
    for (meter, serial, read_at), wh in latest.items():
        by_meter[meter].append(Read(read_at, serial, wh))
    for reads in by_meter.values():
        reads.sort(key=lambda r: (r.read_at, r.serial))
    return dict(by_meter), repeats


def read_intervals(path: Path) -> tuple[dict[str, MeterInput], list[Edit], dict[str, int]]:
    """Parse the interval CSV, drop exact duplicates and resolve conflicting ones.

    Rows sharing (meter, interval_end) are one interval. Identical rows collapse silently. When
    values differ the row with the highest `file_seq` wins (the later row in the file on a tie)
    and every discarded differing value is logged as a `duplicate_conflict` edit.
    """
    candidates: dict[tuple[str, int], list[tuple[int, int, int, str, str]]] = {}
    total = 0
    for number, row in _rows(path, INTERVAL_COLUMNS):
        meter, serial, end, kwh, status, seq = (cell.strip() for cell in row)
        try:
            key = (meter, iso_to_epoch(end))
            entry = (int(seq), number, kwh_to_wh(kwh), serial, status)
        except ValueError as exc:
            raise ValueError(f"{path.name}:{number}: {exc}") from exc
        candidates.setdefault(key, []).append(entry)
        total += 1

    edits: list[Edit] = []
    exact = 0
    kept: dict[str, list[tuple[int, int, str, str]]] = defaultdict(list)
    for (meter, end), entries in candidates.items():
        winner = max(entries, key=lambda e: (e[0], e[1]))
        exact += sum(1 for e in entries if e is not winner and e[2:] == winner[2:])
        discarded = {e[2] for e in entries if e[2] != winner[2]}
        edits.extend(
            Edit(meter, end, old, winner[2], "duplicate_conflict", "highest_file_seq")
            for old in sorted(discarded)
        )
        kept[meter].append((end, winner[2], winner[3], winner[4]))

    meters: dict[str, MeterInput] = {}
    for meter, rows in kept.items():
        rows.sort(key=lambda r: r[0])
        meters[meter] = MeterInput(
            meter_id=meter,
            ends=np.array([r[0] for r in rows], dtype=np.int64),
            wh=np.array([r[1] for r in rows], dtype=np.int64),
            serials=[r[2] for r in rows],
            status=[r[3] for r in rows],
            reads=[],
        )
    stats = {
        "interval_rows": total,
        "intervals": len(candidates),
        "exact_duplicates": exact,
        "duplicate_conflicts": len(edits),
    }
    return meters, edits, stats


def ingest_dir(directory: Path) -> Ingested:
    """Read `intervals.csv` and `registers.csv` from a head-end drop directory."""
    meters, edits, stats = read_intervals(directory / "intervals.csv")
    reads, repeats = read_registers(directory / "registers.csv")
    for meter_id, meter_reads in reads.items():
        if meter_id not in meters:
            meters[meter_id] = MeterInput(
                meter_id, np.zeros(0, np.int64), np.zeros(0, np.int64), [], [], []
            )
        meters[meter_id].reads = meter_reads
    stats["register_reads"] = sum(len(r) for r in reads.values())
    stats["register_repeats"] = repeats
    stats["meters"] = len(meters)
    return Ingested(dict(sorted(meters.items())), edits, stats)
