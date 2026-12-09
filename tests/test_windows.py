import numpy as np

from meter_gap_filler.calendar import build_grid
from meter_gap_filler.ingest import Read
from meter_gap_filler.windows import build_windows
from tests.helpers import FIRST


def _ends():
    grid = build_grid(FIRST, FIRST.replace(day=FIRST.day + 3))
    return grid, grid.ends


def test_windows_pair_consecutive_reads_of_one_serial():
    grid, ends = _ends()
    reads = [
        Read(int(ends[95]), "A", 500),
        Read(int(ends[191]), "A", 900),
        Read(int(ends[287]), "A", 1500),
    ]
    windows = build_windows("M1", reads, ends)
    assert [(w.lo, w.hi, w.delta_wh) for w in windows] == [(96, 192, 400), (192, 288, 600)]
    assert [w.window_id for w in windows] == ["M1-W001", "M1-W002"]
    assert not any(w.rollback for w in windows)


def test_a_missing_read_widens_the_window():
    grid, ends = _ends()
    reads = [Read(int(ends[95]), "A", 500), Read(int(ends[287]), "A", 1500)]
    (window,) = build_windows("M1", reads, ends)
    assert (window.lo, window.hi, window.delta_wh) == (96, 288, 1000)


def test_a_lower_read_on_the_same_serial_is_a_rollback():
    grid, ends = _ends()
    reads = [
        Read(int(ends[95]), "A", 5000),
        Read(int(ends[191]), "A", 100),
        Read(int(ends[287]), "A", 300),
    ]
    first, second = build_windows("M1", reads, ends)
    assert first.rollback and not second.rollback
    assert second.delta_wh == 200


def test_a_serial_change_is_not_a_rollback():
    grid, ends = _ends()
    t = int(ends[140])
    reads = [
        Read(int(ends[95]), "OLD", 90_000),
        Read(t, "OLD", 90_400),
        Read(t, "NEW", 0),
        Read(int(ends[191]), "NEW", 250),
    ]
    old, new = build_windows("M1", reads, ends)
    assert not old.rollback and not new.rollback
    assert (old.delta_wh, new.delta_wh) == (400, 250)
    assert old.hi == new.lo == 141
    assert np.searchsorted(ends, t) == 140
