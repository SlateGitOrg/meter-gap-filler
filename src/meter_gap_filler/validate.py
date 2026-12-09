"""Validation rules. Each rule yields one flag; flags are bits in a per-interval mask."""

from __future__ import annotations

import numpy as np

from .windows import Window

F_MISSING = 1
F_NEGATIVE = 2
F_SPIKE = 4
F_STUCK = 8
F_EXCHANGE = 16
F_ROLLBACK = 32
F_CONFLICT = 64

FLAG_NAMES: tuple[tuple[int, str], ...] = (
    (F_MISSING, "missing"),
    (F_NEGATIVE, "negative"),
    (F_SPIKE, "spike"),
    (F_STUCK, "stuck"),
    (F_EXCHANGE, "meter_exchange"),
    (F_ROLLBACK, "register_rollback"),
    (F_CONFLICT, "register_conflict"),
)

SPIKE_MAD_FACTOR = 8.0
SPIKE_FLOOR_WH = 2000
SPIKE_MIN_GROUP = 5
STUCK_MIN_INTERVALS = 96  # 24 hours


def flag_names(mask: int) -> list[str]:
    return [name for bit, name in FLAG_NAMES if mask & bit]


def spike_mask(
    wh: np.ndarray, eligible: np.ndarray, slots: np.ndarray, weekend: np.ndarray
) -> np.ndarray:
    """Values above median + 8 x MAD of the same meter, interval-of-day and day type, and > 2 kWh.

    Only eligible values (actual, non-negative) set the median and MAD. Groups with fewer than
    five values are not judged.
    """
    out = np.zeros(wh.size, dtype=bool)
    idx = np.flatnonzero(eligible & (wh > SPIKE_FLOOR_WH))
    if idx.size == 0:
        return out
    key = weekend.astype(np.int64) * 1000 + slots
    pool = np.flatnonzero(eligible)
    order = pool[np.argsort(key[pool], kind="stable")]
    keys_sorted = key[order]
    bounds = np.flatnonzero(np.diff(keys_sorted)) + 1
    for group in np.split(order, bounds):
        if group.size < SPIKE_MIN_GROUP:
            continue
        values = wh[group]
        median = float(np.median(values))
        mad = float(np.median(np.abs(values - median)))
        limit = max(median + SPIKE_MAD_FACTOR * mad, float(SPIKE_FLOOR_WH))
        out[group[values > limit]] = True
    return out


def stuck_mask(
    wh: np.ndarray,
    present: np.ndarray,
    zero_ok: np.ndarray,
    windows: list[Window],
    other_invalid: np.ndarray,
) -> np.ndarray:
    """Runs of at least 24 h of zero readings while the register advances.

    `zero_ok` marks readings that may count as a stuck zero (actual values, not earlier
    estimates). The register advances when, over the windows touching the run, the register
    delta exceeds the sum of the intervals that were actually reported.
    """
    out = np.zeros(wh.size, dtype=bool)
    zeros = present & zero_ok & (wh == 0)
    if not zeros.any():
        return out
    padded = np.concatenate([[False], zeros, [False]])
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    reported = np.where(present & ~other_invalid, wh, 0)
    prefix = np.concatenate([[0], np.cumsum(reported)])
    for start, stop in zip(edges[::2], edges[1::2], strict=True):
        if stop - start < STUCK_MIN_INTERVALS:
            continue
        residual = 0
        for window in windows:
            if window.rollback or window.hi <= start or window.lo >= stop:
                continue
            residual += window.delta_wh - int(prefix[window.hi] - prefix[window.lo])
        if residual > 0:
            out[start:stop] = True
    return out


def exchange_mask(serial_codes: np.ndarray, present: np.ndarray) -> np.ndarray:
    """First reported interval after the serial number changes."""
    out = np.zeros(serial_codes.size, dtype=bool)
    idx = np.flatnonzero(present)
    if idx.size < 2:
        return out
    changed = serial_codes[idx[1:]] != serial_codes[idx[:-1]]
    out[idx[1:][changed]] = True
    return out
