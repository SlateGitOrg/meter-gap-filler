import numpy as np
import pytest

from meter_gap_filler.baseline import linear_interpolate
from meter_gap_filler.calendar import build_grid
from meter_gap_filler.estimate import (
    LikeDayProfile,
    estimate_unbracketed,
    estimate_window,
    largest_remainder,
)
from tests.helpers import FIRST


def test_largest_remainder_thousand_over_three_equal_weights():
    assert largest_remainder(1000, [1, 1, 1]).tolist() == [334, 333, 333]


def test_largest_remainder_always_sums_exactly_and_is_non_negative():
    rng = np.random.default_rng(11)
    for _ in range(300):
        n = int(rng.integers(1, 40))
        weights = rng.integers(0, 500, n).tolist()
        total = int(rng.integers(0, 100_000))
        parts = largest_remainder(total, weights)
        assert parts.sum() == total
        assert (parts >= 0).all()


def test_largest_remainder_is_proportional_and_breaks_ties_to_the_earliest():
    assert largest_remainder(10, [1, 3]).tolist() == [3, 7]  # 2.5 and 7.5: tie goes to the first
    assert largest_remainder(2, [1, 1, 1]).tolist() == [1, 1, 0]
    assert largest_remainder(7, [0, 0, 0]).tolist() == [3, 2, 2]  # all-zero weights are uniform


def test_largest_remainder_rejects_bad_input():
    with pytest.raises(ValueError):
        largest_remainder(-1, [1])
    with pytest.raises(ValueError):
        largest_remainder(5, [1, -1])
    with pytest.raises(ValueError):
        largest_remainder(5, [])


def _profile(days: int, values_by_day: dict[int, int]):
    grid = build_grid(FIRST, FIRST.replace(day=FIRST.day + days - 1))
    wh = np.zeros(grid.size, dtype=np.int64)
    actual = np.zeros(grid.size, dtype=bool)
    for day, value in values_by_day.items():
        sl = grid.day_slice(grid.days[day])
        wh[sl] = value
        actual[sl] = True
    return grid, wh, actual, LikeDayProfile(wh, actual, grid.day_index, grid.slots, grid.weekend)


def test_like_day_profile_uses_the_last_four_same_type_days():
    # Mon 12 .. Sun 18, Mon 19 .. Fri 23; weekday values 10, 20, 30, 40, 50 then 60, 70, ...
    values = {0: 10, 1: 20, 2: 30, 3: 40, 4: 50, 5: 999, 6: 999, 7: 60, 8: 70, 9: 80}
    grid, wh, actual, profile = _profile(11, values)
    target = grid.day_slice(grid.days[10]).start  # Thursday 22nd
    # the last four weekdays before it are days 9, 8, 7 and 4 (days 5 and 6 are the weekend)
    assert profile.sum_and_count(target) == (80 + 70 + 60 + 50, 4)
    assert profile.mean(target) == 65
    assert profile.weight(target) == (80 + 70 + 60 + 50) * 3  # scaled by 12 / 4


def test_like_day_profile_ignores_other_day_types_and_has_no_history_at_the_start():
    grid, wh, actual, profile = _profile(8, {0: 10, 5: 500, 6: 700})
    first = grid.day_slice(grid.days[0]).start
    assert profile.weight(first) is None and profile.mean(first) is None
    sunday_target = grid.day_slice(grid.days[6]).start
    assert profile.sum_and_count(sunday_target) == (500, 1)  # only the earlier Saturday counts


def test_estimate_window_is_proportional_to_the_profile_and_exact():
    grid, wh, actual, profile = _profile(3, {0: 100, 1: 100})
    day2 = grid.day_slice(grid.days[2])
    targets = np.arange(day2.start, day2.start + 4)
    values, method = estimate_window(targets, 1001, profile)
    assert method == "register_constrained_like_day"
    assert values.sum() == 1001 and values.tolist() == [251, 250, 250, 250]


def test_estimate_window_goes_uniform_without_history():
    grid, wh, actual, profile = _profile(2, {})
    targets = np.arange(0, 3)
    values, method = estimate_window(targets, 100, profile)
    assert method == "register_constrained_uniform"
    assert values.tolist() == [34, 33, 33]


def test_unbracketed_short_runs_interpolate_and_longer_runs_use_like_day_means():
    grid, wh, actual, profile = _profile(3, {0: 100, 1: 100})
    wh[grid.day_slice(grid.days[2])] = 200
    trusted = np.zeros(grid.size, dtype=bool)
    trusted[:] = True
    base = grid.day_slice(grid.days[2]).start
    trusted[base + 10 : base + 12] = False
    vals, method = estimate_unbracketed(np.array([base + 10, base + 11]), wh, trusted, profile)
    assert method == "linear_interpolation" and vals.tolist() == [200, 200]
    trusted[base + 10 : base + 15] = False
    vals, method = estimate_unbracketed(np.arange(base + 10, base + 15), wh, trusted, profile)
    assert method == "like_day_unscaled" and vals.tolist() == [100] * 5


def test_linear_interpolation_baseline_rounds_and_holds_the_edges():
    pos, val = np.array([0, 10]), np.array([0, 100])
    assert linear_interpolate(pos, val, np.array([1, 5, 9])).tolist() == [10, 50, 90]
    assert linear_interpolate(pos, val, np.array([-3, 14])).tolist() == [0, 100]
    assert (
        linear_interpolate(np.array([], dtype=int), np.array([], dtype=int), np.array([1])) is None
    )
