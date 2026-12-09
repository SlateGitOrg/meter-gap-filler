"""Linear interpolation across gaps, the comparison baseline for the estimator."""

from __future__ import annotations

import numpy as np


def linear_interpolate(
    known_pos: np.ndarray, known_wh: np.ndarray, targets: np.ndarray
) -> np.ndarray | None:
    """Interpolate Wh at `targets` (grid indices) from known (index, Wh) pairs.

    Targets outside the known range take the nearest known value. Values are rounded half up to
    integer Wh. Returns None when there is nothing to interpolate from.
    """
    if known_pos.size == 0:
        return None
    estimate = np.interp(targets.astype(np.float64), known_pos.astype(np.float64), known_wh)
    return np.floor(estimate + 0.5).astype(np.int64)


def baseline_estimates(wh: np.ndarray, trusted: np.ndarray, targets: np.ndarray):
    """Baseline value for each target index, using every trusted interval of the meter."""
    known = np.flatnonzero(trusted)
    return linear_interpolate(known, wh[known], targets)
