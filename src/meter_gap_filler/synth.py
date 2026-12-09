"""Seeded synthetic head-end drop for a municipal electric utility, with planted faults.

The generator keeps the true 15-minute intervals and register values private (written as
`truth_intervals.csv`) and records every planted fault in `manifest.json`, so the VEE output can be
scored against what really happened.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np

from .calendar import STEP, Grid, build_grid, epoch_to_iso, local_midnight_epoch
from .ingest import wh_to_kwh

FIRST_DAY = date(2026, 10, 12)
LAST_DAY = date(2026, 11, 22)
N_METERS = 60
EXCHANGES = {"M017": (15, 52), "M044": (27, 70)}  # meter -> (day index, interval within the day)
ROLLBACK_METER, ROLLBACK_DAY = "M052", 25
STUCK_METER, STUCK_DAY, STUCK_START_INTERVAL, STUCK_LENGTH = "M031", 16, 24, 192
TAIL_METERS = {"M012": 2, "M058": 6}  # meter -> length of its gap on the last day
LONG_LENGTHS = (17, 24, 32, 40, 48, 56, 64, 72, 88, 96)
FIRST_GAP_DAY, LAST_GAP_DAY = 12, 38


def size_class(n: int) -> str:
    return "short" if n <= 2 else ("medium" if n <= 16 else "long")


def meter_ids() -> list[str]:
    return [f"M{i:03d}" for i in range(1, N_METERS + 1)]


def is_commercial(meter_id: str) -> bool:
    return (int(meter_id[1:]) - 1) % 4 == 0  # 15 of 60


def _bump(hours: np.ndarray, centre: float, width: float) -> np.ndarray:
    return np.exp(-0.5 * ((hours - centre) / width) ** 2)


def load_shape(commercial: bool, weekend: bool) -> np.ndarray:
    """Expected Wh per wall-clock slot (96 values, slot 1 ends 00:15)."""
    hours = (np.arange(96) + 0.5) * 0.25
    if commercial:
        plateau = 1.0 / (1.0 + np.exp(-(hours - 8.0) / 0.5)) - 1.0 / (
            1.0 + np.exp(-(hours - 18.0) / 0.5)
        )
        return 450.0 + (380.0 if weekend else 1500.0) * plateau
    if weekend:
        return (
            130.0
            + 200.0 * _bump(hours, 9.5, 1.6)
            + 90.0 * _bump(hours, 14.0, 3.0)
            + 380.0 * _bump(hours, 19.5, 1.8)
        )
    return 130.0 + 220.0 * _bump(hours, 7.5, 1.0) + 420.0 * _bump(hours, 19.0, 1.8)


def _noise(rng: np.random.Generator, shape: tuple[int, ...]) -> np.ndarray:
    """Zero-mean, unit-variance, bounded noise (sum of four uniforms)."""
    return (rng.random((*shape, 4)).sum(axis=-1) - 2.0) * 1.7320508075688772


@dataclass
class _Plan:
    """Faults bookkeeping: days around a fault are blocked so faults never touch."""

    blocked: dict[str, list[tuple[int, int]]]

    def free(self, meter: str, lo_day: int, hi_day: int) -> bool:
        return all(hi_day + 1 < a or lo_day - 1 > b for a, b in self.blocked.get(meter, []))

    def block(self, meter: str, lo_day: int, hi_day: int) -> None:
        self.blocked.setdefault(meter, []).append((lo_day, hi_day))


def _true_intervals(
    rng: np.random.Generator, grid: Grid, meters: list[str]
) -> dict[str, np.ndarray]:
    truth = {}
    n_days = len(grid.days)
    shapes = {(c, w): load_shape(bool(c), bool(w)) for c in (0, 1) for w in (0, 1)}
    for meter in meters:
        commercial = is_commercial(meter)
        scale = (1.0 + 1.2 * rng.random()) if commercial else (0.7 + 0.6 * rng.random())
        day_factor = 1.0 + 0.07 * _noise(rng, (n_days,))
        ival = 1.0 + (0.04 if commercial else 0.06) * _noise(rng, (grid.size,))
        base = np.empty(grid.size)
        for c_w, shape in shapes.items():
            if c_w[0] != int(commercial):
                continue
            mask = grid.weekend == c_w[1]
            base[mask] = shape[grid.slots[mask] - 1]
        values = base * scale * day_factor[grid.day_index] * ival
        truth[meter] = np.maximum(np.rint(values), 1).astype(np.int64)
    return truth


def synth(seed: int, out: Path) -> dict:
    """Write intervals.csv, registers.csv, truth_intervals.csv and manifest.json into `out`."""
    rng = np.random.default_rng(seed)
    grid = build_grid(FIRST_DAY, LAST_DAY)
    meters = meter_ids()
    truth = _true_intervals(rng, grid, meters)
    n_days = len(grid.days)
    starts = grid.day_starts

    special = set(EXCHANGES) | {ROLLBACK_METER, STUCK_METER} | set(TAIL_METERS)
    normal = [m for m in meters if m not in special]
    plan = _Plan({})

    removed: dict[str, set[int]] = {m: set() for m in meters}  # grid indices with no row
    gaps: list[dict] = []

    def add_gap(meter: str, start: int, length: int, bracketed: bool) -> None:
        removed[meter].update(range(start, start + length))
        gaps.append(
            {
                "meter_id": meter,
                "start_end": epoch_to_iso(int(grid.ends[start])),
                "n_intervals": length,
                "size_class": size_class(length),
                "bracketed": bracketed,
                "_day": int(grid.day_index[start]),
            }
        )

    # Special faults first, so the random ones avoid them.
    for meter, (day, _) in EXCHANGES.items():
        plan.block(meter, day - 1, day + 1)
    plan.block(ROLLBACK_METER, ROLLBACK_DAY - 2, ROLLBACK_DAY + 1)
    plan.block(STUCK_METER, STUCK_DAY - 1, STUCK_DAY + 3)

    for meter, length in TAIL_METERS.items():
        add_gap(meter, int(starts[n_days - 1]) + (30 if length == 2 else 50), length, False)
    add_gap(ROLLBACK_METER, int(starts[ROLLBACK_DAY - 1]) + 40, 5, False)

    lengths = [1 + int(rng.integers(0, 2)) for _ in range(19)]
    lengths += [3 + int(rng.integers(0, 14)) for _ in range(18)]
    lengths += list(LONG_LENGTHS)
    for length in lengths:
        long_gap = length >= 17
        pool = [m for m in normal if not (long_gap and is_commercial(m))]
        for _ in range(500):
            meter = pool[int(rng.integers(0, len(pool)))]
            day = int(rng.integers(FIRST_GAP_DAY, LAST_GAP_DAY + 1))
            start = int(starts[day]) + int(rng.integers(0, int(starts[day + 1] - starts[day])))
            last_day = int(grid.day_index[start + length - 1])
            if start + length > starts[LAST_GAP_DAY + 2] or not plan.free(meter, day, last_day):
                continue
            plan.block(meter, day, last_day)
            add_gap(meter, start, length, True)
            break
        else:  # pragma: no cover - the placement space is far larger than the demand
            raise RuntimeError("could not place a gap")

    # Three bracketed gaps lose the midnight read that opens their window.
    missing_reads: list[tuple[str, int]] = []
    for size in ("short", "medium", "long"):
        gap = next(g for g in gaps if g["size_class"] == size and g["bracketed"])
        missing_reads.append((gap["meter_id"], gap["_day"]))

    spike_cells: dict[str, dict[int, int]] = {}
    for _ in range(6):
        for _ in range(500):
            meter = normal[int(rng.integers(0, len(normal)))]
            day = int(rng.integers(3, 39))
            lo, hi = (40, 64) if is_commercial(meter) else (70, 80)
            idx = int(starts[day]) + int(rng.integers(lo, hi))
            if idx in removed[meter] or not plan.free(meter, day, day):
                continue
            plan.block(meter, day, day)
            spike_cells.setdefault(meter, {})[idx] = 15 + int(rng.integers(0, 26))
            break

    conflict_cells: list[tuple[str, int]] = []
    exact_cells: list[tuple[str, int]] = []
    for kind, count in (("conflict", 4), ("exact", 12)):
        for _ in range(count):
            for _ in range(500):
                meter = normal[int(rng.integers(0, len(normal)))]
                day = int(rng.integers(2, 39))
                idx = int(starts[day]) + int(rng.integers(0, int(starts[day + 1] - starts[day])))
                if (
                    idx in removed[meter]
                    or idx in spike_cells.get(meter, {})
                    or not plan.free(meter, day, day)
                ):
                    continue
                plan.block(meter, day, day)
                (conflict_cells if kind == "conflict" else exact_cells).append((meter, idx))
                break

    iso = [epoch_to_iso(int(e)) for e in grid.ends]
    midnight_reads = [local_midnight_epoch(FIRST_DAY)] + [
        int(grid.ends[int(starts[k]) - 1]) for k in range(1, n_days + 1)
    ]
    out.mkdir(parents=True, exist_ok=True)
    manifest: dict = {
        "seed": seed,
        "timezone": "America/Chicago",
        "first_day": FIRST_DAY.isoformat(),
        "last_day": LAST_DAY.isoformat(),
        "meters": {
            "total": N_METERS,
            "commercial": sum(is_commercial(m) for m in meters),
        },
        "spikes": [],
        "exchanges": [],
        "rollbacks": [],
        "duplicate_conflicts": [],
        "missing_reads": [],
        "tail_missing_reads": [],
        "stuck": [],
    }

    with (
        (out / "intervals.csv").open("w", newline="", encoding="utf-8") as f_int,
        (out / "registers.csv").open("w", newline="", encoding="utf-8") as f_reg,
        (out / "truth_intervals.csv").open("w", newline="", encoding="utf-8") as f_truth,
    ):
        w_int, w_reg, w_truth = csv.writer(f_int), csv.writer(f_reg), csv.writer(f_truth)
        w_int.writerow(["meter_id", "serial", "interval_end", "kwh", "status", "file_seq"])
        w_reg.writerow(["meter_id", "serial", "read_at", "register_kwh"])
        w_truth.writerow(["meter_id", "interval_end", "true_wh"])
        for meter in meters:
            true = truth[meter]
            number = int(meter[1:])
            serial_a, serial_b = f"SN{number:04d}A", f"SN{number:04d}B"
            cum = np.concatenate([[0], np.cumsum(true)])
            base = 5_000_000 + 700_000 * int(rng.integers(0, 120))
            observed = true.copy()
            for idx, mult in spike_cells.get(meter, {}).items():
                observed[idx] = true[idx] * mult
                manifest["spikes"].append(
                    {
                        "meter_id": meter,
                        "interval_end": iso[idx],
                        "multiplier": mult,
                        "true_wh": int(true[idx]),
                        "observed_wh": int(observed[idx]),
                    }
                )
            if meter == STUCK_METER:
                s0 = int(starts[STUCK_DAY]) + STUCK_START_INTERVAL
                observed[s0 : s0 + STUCK_LENGTH] = 0
                manifest["stuck"].append(
                    {
                        "meter_id": meter,
                        "first_interval_end": iso[s0],
                        "last_interval_end": iso[s0 + STUCK_LENGTH - 1],
                        "n_intervals": STUCK_LENGTH,
                    }
                )

            serial_of = [serial_a] * grid.size
            reads: list[tuple[str, int, int]] = []  # serial, instant, register Wh
            dropped = {k for m, k in missing_reads if m == meter}
            if meter in TAIL_METERS:
                dropped.add(n_days)
                manifest["tail_missing_reads"].append(
                    {"meter_id": meter, "read_at": epoch_to_iso(midnight_reads[n_days])}
                )
            for k, instant in enumerate(midnight_reads):
                if k in dropped:
                    if k != n_days:
                        manifest["missing_reads"].append(
                            {"meter_id": meter, "read_at": epoch_to_iso(instant)}
                        )
                    continue
                index = int(starts[k]) if k < n_days else grid.size
                reads.append((serial_a, instant, base + int(cum[index])))

            if meter in EXCHANGES:
                day, within = EXCHANGES[meter]
                last_old = int(starts[day]) + within
                t = int(grid.ends[last_old])
                reads = [r for r in reads if r[1] <= t]
                for k in range(day + 1, n_days + 1):
                    index = int(starts[k]) if k < n_days else grid.size
                    reads.append((serial_b, midnight_reads[k], int(cum[index] - cum[last_old + 1])))
                reads.append((serial_a, t, base + int(cum[last_old + 1])))
                reads.append((serial_b, t, 0))
                for j in range(last_old + 1, grid.size):
                    serial_of[j] = serial_b
                manifest["exchanges"].append(
                    {
                        "meter_id": meter,
                        "at": epoch_to_iso(t),
                        "old_serial": serial_a,
                        "new_serial": serial_b,
                    }
                )
            if meter == ROLLBACK_METER:
                at = midnight_reads[ROLLBACK_DAY]
                offset = base + int(cum[int(starts[ROLLBACK_DAY])]) - 700
                reads = [(s, i, v - offset) if i >= at else (s, i, v) for s, i, v in reads]
                manifest["rollbacks"].append({"meter_id": meter, "read_at": epoch_to_iso(at)})

            for serial, instant, wh in sorted(reads, key=lambda r: (r[1], r[0])):
                w_reg.writerow([meter, serial, epoch_to_iso(instant), wh_to_kwh(wh)])

            extras: dict[int, list[tuple[int, int]]] = {}
            for m, idx in conflict_cells:
                if m == meter:
                    wrong = int(true[idx]) + 150 + int(rng.integers(0, 400))
                    extras.setdefault(idx, []).append((wrong, int(grid.day_index[idx]) + 1))
                    manifest["duplicate_conflicts"].append(
                        {
                            "meter_id": meter,
                            "interval_end": iso[idx],
                            "true_wh": int(true[idx]),
                            "superseded_wh": wrong,
                        }
                    )
            for m, idx in exact_cells:
                if m == meter:
                    extras.setdefault(idx, []).append(
                        (int(observed[idx]), int(grid.day_index[idx]) + 1)
                    )

            for j in range(grid.size):
                w_truth.writerow([meter, iso[j], int(true[j])])
                if j in removed[meter]:
                    continue
                seq = int(grid.day_index[j]) + 1
                if j in extras and any(w != observed[j] for w, _ in extras[j]):
                    # wrong value delivered first, corrected by a later file
                    for wrong, wseq in extras[j]:
                        w_int.writerow([meter, serial_of[j], iso[j], wh_to_kwh(wrong), "A", wseq])
                    w_int.writerow(
                        [meter, serial_of[j], iso[j], wh_to_kwh(int(observed[j])), "A", seq + 1]
                    )
                    continue
                w_int.writerow([meter, serial_of[j], iso[j], wh_to_kwh(int(observed[j])), "A", seq])
                for dup, wseq in extras.get(j, []):
                    w_int.writerow([meter, serial_of[j], iso[j], wh_to_kwh(dup), "A", wseq])

    for gap in gaps:
        gap.pop("_day")
    manifest["gaps"] = sorted(gaps, key=lambda g: (g["meter_id"], g["start_end"]))
    manifest["counts"] = {
        "gaps": len(gaps),
        "gaps_short": sum(g["size_class"] == "short" for g in gaps),
        "gaps_medium": sum(g["size_class"] == "medium" for g in gaps),
        "gaps_long": sum(g["size_class"] == "long" for g in gaps),
        "spikes": len(manifest["spikes"]),
        "duplicate_conflicts": len(manifest["duplicate_conflicts"]),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


__all__ = ["synth", "size_class", "meter_ids", "is_commercial", "STEP"]
