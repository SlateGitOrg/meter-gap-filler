from datetime import date

import numpy as np
import pytest

from meter_gap_filler.calendar import (
    build_grid,
    day_grid,
    day_type,
    epoch_to_iso,
    intervals_in_day,
    iso_to_epoch,
    local_midnight_epoch,
)


def test_dst_day_lengths():
    assert intervals_in_day(date(2026, 11, 1)) == 100
    assert intervals_in_day(date(2026, 3, 8)) == 92
    assert intervals_in_day(date(2026, 11, 2)) == 96


def test_interval_end_instants_are_unique_in_utc():
    grid = build_grid(date(2026, 10, 30), date(2026, 11, 3))
    assert grid.ends.size == 96 * 4 + 100
    assert np.unique(grid.ends).size == grid.ends.size
    assert (np.diff(grid.ends) == 900).all()


def test_fall_back_day_repeats_wall_clock_slots():
    slots = day_grid(date(2026, 11, 1)).slots.tolist()
    assert slots[:12] == [1, 2, 3, 4, 5, 6, 7, 4, 5, 6, 7, 8]  # 01:00-02:00 occurs twice
    assert slots[-1] == 96


def test_spring_forward_day_skips_the_missing_hour():
    slots = day_grid(date(2026, 3, 8)).slots.tolist()
    assert slots[5:9] == [6, 7, 12, 13]  # 02:00-03:00 never happens: slots 8 to 11 are skipped
    assert len(slots) == 92


def test_day_ends_at_next_local_midnight():
    grid = day_grid(date(2026, 11, 1))
    assert int(grid.ends[-1]) == local_midnight_epoch(date(2026, 11, 2))
    assert epoch_to_iso(int(grid.ends[0])) == "2026-11-01T00:15:00-05:00"
    assert epoch_to_iso(int(grid.ends[-1])) == "2026-11-02T00:00:00-06:00"


def test_iso_round_trip_and_required_offset():
    stamp = "2026-11-01T01:30:00-06:00"
    assert epoch_to_iso(iso_to_epoch(stamp)) == stamp
    assert iso_to_epoch("2026-11-01T07:30:00+00:00") == iso_to_epoch(stamp)
    with pytest.raises(ValueError, match="UTC offset"):
        iso_to_epoch("2026-11-01T01:30:00")


def test_day_type_and_grid_helpers():
    assert day_type(date(2026, 10, 17)) == 1 and day_type(date(2026, 10, 19)) == 0
    grid = build_grid(date(2026, 10, 30), date(2026, 11, 2))
    assert grid.day_slice(date(2026, 11, 1)).stop - grid.day_slice(date(2026, 11, 1)).start == 100
    assert grid.index_of_end(int(grid.ends[7])) == 7
    assert grid.index_of_end(int(grid.ends[7]) + 1) == -1
    with pytest.raises(ValueError):
        build_grid(date(2026, 11, 2), date(2026, 11, 1))
