"""Estimation: like-day profiles and register-constrained allocation in integer Wh."""

from __future__ import annotations

import numpy as np

from .baseline import linear_interpolate

HISTORY_DAYS = 4
_LCM = 12  # divisible by every history length 1..4, so scaled weights stay integers


def largest_remainder(total: int, weights: list[int] | np.ndarray) -> np.ndarray:
    """Split integer `total` over `weights` so the parts sum to `total` exactly.

    Each part starts at floor(total * w / sum(w)); the leftover units go to the largest
    fractional remainders, ties to the earliest position. All-zero weights mean uniform.
    """
    if total < 0:
        raise ValueError("cannot allocate a negative total")
    w = [int(x) for x in weights]
    if any(x < 0 for x in w):
        raise ValueError("weights must be non-negative")
    n = len(w)
    if n == 0:
        if total:
            raise ValueError("nothing to allocate to")
        return np.zeros(0, dtype=np.int64)
    s = sum(w)
    if s == 0:
        w, s = [1] * n, n
    scaled = [total * x for x in w]
    parts = [v // s for v in scaled]
    rem = [v % s for v in scaled]
    leftover = total - sum(parts)
    for i in sorted(range(n), key=lambda i: (-rem[i], i))[:leftover]:
        parts[i] += 1
    return np.array(parts, dtype=np.int64)


class LikeDayProfile:
    """Mean of the same wall-clock interval on the last four actual days of the same day type.

    Only actual (reported, valid, not previously estimated) values feed the profile, and only
    days before the interval's own day, so an estimate never depends on other estimates.
    """

    def __init__(
        self,
        wh: np.ndarray,
        actual: np.ndarray,
        day_index: np.ndarray,
        slots: np.ndarray,
        weekend: np.ndarray,
    ) -> None:
        self._day_index = day_index
        self._slots = slots
        self._weekend = weekend
        n_days = int(day_index[-1]) + 1 if day_index.size else 0
        self._values = np.zeros((n_days, 96), dtype=np.int64)
        self._have = np.zeros((n_days, 96), dtype=bool)
        idx = np.flatnonzero(actual)[::-1]  # reversed so the first of a repeated slot wins
        self._values[day_index[idx], slots[idx] - 1] = wh[idx]
        self._have[day_index[idx], slots[idx] - 1] = True
        self._day_weekend = np.zeros(n_days, dtype=np.int8)
        self._day_weekend[day_index[::-1]] = weekend[::-1]

    def sum_and_count(self, i: int) -> tuple[int, int]:
        d, s, t = int(self._day_index[i]), int(self._slots[i]) - 1, int(self._weekend[i])
        total = count = 0
        for past in range(d - 1, -1, -1):
            if self._day_weekend[past] == t and self._have[past, s]:
                total += int(self._values[past, s])
                count += 1
                if count == HISTORY_DAYS:
                    break
        return total, count

    def weight(self, i: int) -> int | None:
        """Integer weight proportional to the profile mean, or None with no history."""
        total, count = self.sum_and_count(i)
        return None if count == 0 else total * (_LCM // count)

    def mean(self, i: int) -> int | None:
        """Profile mean rounded half up to integer Wh, or None with no history."""
        total, count = self.sum_and_count(i)
        return None if count == 0 else (2 * total + count) // (2 * count)


def estimate_window(
    targets: np.ndarray, residual: int, profile: LikeDayProfile
) -> tuple[np.ndarray, str]:
    """Spread the register residual over the target intervals of one window.

    Uses like-day weights when every target has history, otherwise uniform weights.
    """
    weights = [profile.weight(int(i)) for i in targets]
    if any(w is None for w in weights):
        return largest_remainder(residual, [1] * len(targets)), "register_constrained_uniform"
    return largest_remainder(residual, weights), "register_constrained_like_day"  # type: ignore[arg-type]


def estimate_unbracketed(
    run: np.ndarray, wh: np.ndarray, trusted: np.ndarray, profile: LikeDayProfile
) -> tuple[np.ndarray | None, str]:
    """Estimate a consecutive run of intervals that no register window brackets.

    Two intervals or fewer are interpolated linearly between the nearest trusted neighbours; a
    longer run takes the unscaled like-day mean. Whatever cannot be estimated that way falls back
    to the nearest trusted value. Returns (None, method) when the meter has no usable values.
    """
    known = np.flatnonzero(trusted)
    left = known[known < run[0]]
    right = known[known > run[-1]]
    if run.size <= 2 and left.size and right.size:
        pair = np.array([left[-1], right[0]])
        return linear_interpolate(pair, wh[pair], run), "linear_interpolation"
    means = [profile.mean(int(i)) for i in run]
    if all(m is not None for m in means):
        return np.array(means, dtype=np.int64), "like_day_unscaled"
    nearest = left[-1] if left.size else (right[0] if right.size else None)
    if nearest is None:
        return None, "nearest_hold"
    return np.full(run.size, wh[nearest], dtype=np.int64), "nearest_hold"
