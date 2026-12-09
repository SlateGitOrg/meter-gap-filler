"""VEE pipeline: validate, estimate and edit every meter, producing intervals, windows and edits."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .audit import Edit, sorted_edits
from .baseline import baseline_estimates
from .calendar import Grid, build_grid, local_date_of_instant, local_day_of_interval_end
from .estimate import LikeDayProfile, estimate_unbracketed, estimate_window
from .ingest import Ingested, MeterInput, Read
from .validate import (
    F_CONFLICT,
    F_EXCHANGE,
    F_MISSING,
    F_NEGATIVE,
    F_ROLLBACK,
    F_SPIKE,
    F_STUCK,
    exchange_mask,
    spike_mask,
    stuck_mask,
)
from .windows import Window, build_windows


@dataclass
class MeterResult:
    meter_id: str
    lo: int  # first index of this meter's span in the shared grid
    value: np.ndarray  # int64 Wh, meaningful where has_value
    has_value: np.ndarray
    quality: np.ndarray  # 'A', 'E', 'E-U' or 'X' (could not be estimated)
    flags: np.ndarray  # int16 bit mask, see validate.FLAG_NAMES
    window_no: np.ndarray  # int32 index into `windows`, -1 outside every window
    serial: list[str]
    baseline: np.ndarray  # int64 linear-interpolation estimate, -1 where not applicable
    windows: list[Window]
    edits: list[Edit]
    off_grid: int = 0

    @property
    def size(self) -> int:
        return int(self.value.size)


@dataclass
class VeeResult:
    grid: Grid
    meters: list[MeterResult]
    edits: list[Edit]
    ingest_stats: dict[str, int] = field(default_factory=dict)
    reads: dict[str, list[Read]] = field(default_factory=dict)


def _span_days(mi: MeterInput):
    firsts, lasts = [], []
    if mi.ends.size:
        firsts.append(local_day_of_interval_end(int(mi.ends[0])))
        lasts.append(local_day_of_interval_end(int(mi.ends[-1])))
    if mi.reads:
        firsts.append(local_date_of_instant(mi.reads[0].read_at))
        lasts.append(local_date_of_instant(mi.reads[-1].read_at - 1))
    return (min(firsts), max(lasts)) if firsts else None


def _runs(idx: np.ndarray) -> list[np.ndarray]:
    """Split sorted indices into runs of consecutive values."""
    if idx.size == 0:
        return []
    return np.split(idx, np.flatnonzero(np.diff(idx) != 1) + 1)


def vee_meter(mi: MeterInput, grid: Grid, lo: int, hi: int) -> MeterResult:
    n = hi - lo
    ends = grid.ends[lo:hi]
    day_index = grid.day_index[lo:hi] - grid.day_index[lo]
    slots, weekend = grid.slots[lo:hi], grid.weekend[lo:hi]

    pos = np.searchsorted(ends, mi.ends)
    on_grid = (pos < n) & (ends[np.minimum(pos, n - 1)] == mi.ends)
    present = np.zeros(n, dtype=bool)
    wh = np.zeros(n, dtype=np.int64)
    carried = np.zeros(n, dtype=np.int8)
    codes = {s: k for k, s in enumerate(dict.fromkeys(mi.serials))}
    serial_codes = np.full(n, -1, dtype=np.int64)
    rows = np.flatnonzero(on_grid)
    where = pos[rows]
    present[where] = True
    wh[where] = mi.wh[rows]
    serial_codes[where] = [codes[mi.serials[r]] for r in rows]
    # Head-end status codes: only E and E-U (case-insensitive) mark a value as an estimate the
    # head end already carried; every other code, including A, S and G, is treated as actual.
    carried[where] = [{"E": 1, "E-U": 2}.get(mi.status[r].upper(), 0) for r in rows]
    off_grid_rows = np.flatnonzero(~on_grid)
    off_grid = int(off_grid_rows.size)

    windows = build_windows(mi.meter_id, mi.reads, ends)

    flags = np.zeros(n, dtype=np.int16)
    flags[~present] |= F_MISSING
    negative = present & (wh < 0)
    actual_raw = present & (carried == 0)
    spike = spike_mask(wh, actual_raw & (wh >= 0), slots, weekend)
    stuck = stuck_mask(wh, present, carried == 0, windows, negative | spike)
    flags[negative] |= F_NEGATIVE
    flags[spike] |= F_SPIKE
    flags[stuck] |= F_STUCK
    flags[exchange_mask(serial_codes, present)] |= F_EXCHANGE

    invalid = negative | spike | stuck
    trusted = present & ~invalid
    profile = LikeDayProfile(wh, trusted & (carried == 0), day_index, slots, weekend)

    value = np.where(trusted, wh, 0).astype(np.int64)
    has_value = trusted.copy()
    quality = np.full(n, "", dtype="<U4")
    quality[trusted & (carried == 0)] = "A"
    quality[trusted & (carried == 1)] = "E"
    quality[trusted & (carried == 2)] = "E-U"

    def rule_of(i: int) -> str:
        if stuck[i]:
            return "stuck"
        if spike[i]:
            return "spike"
        if negative[i]:
            return "negative"
        return "missing"

    # Rows whose end is not a grid instant cannot be billed or profiled; log each one.
    edits: list[Edit] = [
        Edit(mi.meter_id, int(mi.ends[r]), int(mi.wh[r]), None, "off_grid", "excluded")
        for r in off_grid_rows.tolist()
    ]
    window_no = np.full(n, -1, dtype=np.int32)
    covered = np.zeros(n, dtype=bool)

    def apply(idx: np.ndarray, vals: np.ndarray, q: str, method: str, window_id: str | None):
        value[idx] = vals
        has_value[idx] = True
        quality[idx] = q
        for i, new in zip(idx.tolist(), vals.tolist(), strict=True):
            old = int(wh[i]) if present[i] else None
            edits.append(
                Edit(mi.meter_id, int(ends[i]), old, int(new), rule_of(i), method, window_id)
            )

    for k, w in enumerate(windows):
        sl = slice(w.lo, w.hi)
        window_no[sl] = k
        if k and windows[k - 1].serial != w.serial:
            w.flags.add("meter_exchange")
        if w.rollback:
            flags[sl] |= F_ROLLBACK
            w.flags.add("register_rollback")
            w.status = "rollback"
            continue
        covered[sl] = True
        targets = np.flatnonzero(~trusted[sl]) + w.lo
        w.trusted_wh = int(wh[sl][trusted[sl]].sum())
        if targets.size == 0:
            if not carried[sl].any() and w.trusted_wh != w.delta_wh:
                w.flags.add("interval_register_mismatch")
                w.status = "mismatch"
            else:
                w.status = "ok"
            continue
        residual = w.delta_wh - w.trusted_wh
        if residual < 0:
            flags[targets] |= F_CONFLICT
            w.flags.add("register_conflict")
            w.status = "conflict"
            continue
        vals, method = estimate_window(targets, residual, profile)
        apply(targets, vals, "E", method, w.window_id)
        w.n_estimated = int(targets.size)
        w.status = "estimated"

    for run in _runs(np.flatnonzero(~trusted & ~covered)):
        vals, method = estimate_unbracketed(run, wh, trusted, profile)
        if vals is None:
            quality[run] = "X"
            continue
        apply(run, vals, "E-U", method, None)

    quality[~has_value] = "X"
    all_targets = np.flatnonzero(~trusted)
    baseline = np.full(n, -1, dtype=np.int64)
    if all_targets.size:
        est = baseline_estimates(wh, trusted, all_targets)
        if est is not None:
            baseline[all_targets] = est

    for w in windows:
        w.vee_wh = int(value[w.lo : w.hi][has_value[w.lo : w.hi]].sum())

    names = {k: s for s, k in codes.items()}
    known = serial_codes >= 0
    last = np.maximum.accumulate(np.where(known, np.arange(n), -1))
    filled = np.where(last >= 0, serial_codes[np.maximum(last, 0)], -1)
    if known.any():
        filled[filled < 0] = serial_codes[np.flatnonzero(known)[0]]
    fallback = windows[0].serial if windows else ""
    serial_out = [names.get(c, fallback) for c in filled.tolist()]
    return MeterResult(
        meter_id=mi.meter_id,
        lo=lo,
        value=value,
        has_value=has_value,
        quality=quality,
        flags=flags,
        window_no=window_no,
        serial=serial_out,
        baseline=baseline,
        windows=windows,
        edits=edits,
        off_grid=off_grid,
    )


def run_vee(ingested: Ingested) -> VeeResult:
    """Run VEE over every meter in the ingested drop."""
    spans = {m: _span_days(mi) for m, mi in ingested.meters.items()}
    spans = {m: s for m, s in spans.items() if s}
    if not spans:
        raise ValueError("no interval or register data to process")
    grid = build_grid(min(s[0] for s in spans.values()), max(s[1] for s in spans.values()))
    results: list[MeterResult] = []
    for meter_id in sorted(spans):
        first, last = spans[meter_id]
        lo = int(grid.day_starts[(first - grid.first_day).days])
        hi = int(grid.day_starts[(last - grid.first_day).days + 1])
        results.append(vee_meter(ingested.meters[meter_id], grid, lo, hi))
    edits = list(ingested.edits)
    for r in results:
        edits.extend(r.edits)
    stats = dict(ingested.stats)
    stats["off_grid"] = sum(r.off_grid for r in results)
    reads = {m: mi.reads for m, mi in ingested.meters.items()}
    return VeeResult(grid, results, sorted_edits(edits), stats, reads)
