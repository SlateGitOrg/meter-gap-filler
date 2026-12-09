"""Billing determinants against a hand-computed two-day fixture."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

import pytest

from meter_gap_filler.billing import compute_billing, parse_cycle
from meter_gap_filler.calendar import day_grid, epoch_to_iso
from meter_gap_filler.store import connect, write_vee
from tests.helpers import make_drop, run_dir

FRIDAY, SATURDAY = date(2026, 10, 23), date(2026, 10, 24)


def _index(day: date, local_hhmm: str) -> int:
    """Index of the interval ending at the given local time on `day`."""
    for i, end in enumerate(day_grid(day).ends.tolist()):
        if epoch_to_iso(end)[11:16] == local_hhmm:
            return i
    raise AssertionError(local_hhmm)


def _fixture_truth():
    friday, saturday = [100] * 96, [100] * 96
    # Friday: 14:00 is just outside the peak window, 19:00 is its last interval.
    friday[_index(FRIDAY, "14:00")] = 500
    friday[_index(FRIDAY, "14:15")] = 300
    friday[_index(FRIDAY, "15:00")] = 1250
    friday[_index(FRIDAY, "19:00")] = 400
    friday[_index(FRIDAY, "19:15")] = 700
    saturday[_index(SATURDAY, "15:00")] = 600
    return {FRIDAY: friday, SATURDAY: saturday}


def _billed(tmp_path, **drop_kwargs):
    drop = make_drop(tmp_path / "drop", _fixture_truth(), **drop_kwargs)
    con = connect(":memory:")
    write_vee(con, run_dir(drop))
    rows = compute_billing(con, FRIDAY, SATURDAY)
    return con, rows


def test_billing_known_answers(tmp_path):
    _, rows = _billed(tmp_path)
    ((meter, intervals, total, on_peak, demand, pct),) = rows
    # Friday: 9600 base + 400 + 200 + 1150 + 300 + 600 = 12250 Wh; Saturday: 9600 + 500 = 10100 Wh.
    assert (meter, intervals) == ("T001", 192)
    assert total == Decimal("22.350")
    # On-peak is Friday 14:15..19:00 only: 20 x 100 Wh + 200 + 1150 + 300 = 3650 Wh.
    assert on_peak == Decimal("3.650")
    assert demand == Decimal("5.000")  # 1.250 kWh in 15 minutes is 5.000 kW
    assert pct == Decimal("0.00")


def test_estimated_intervals_count_toward_percent_estimated_and_keep_the_register_total(tmp_path):
    _, rows = _billed(tmp_path, drop={(SATURDAY, 3), (SATURDAY, 4)})
    ((_, _, total, on_peak, _, pct),) = rows
    assert total == Decimal("22.350") and on_peak == Decimal("3.650")
    assert pct == Decimal("1.04")  # 2 of 192 intervals


def test_cycle_selects_local_dates_inclusive_and_rows_are_replaced(tmp_path):
    con, _ = _billed(tmp_path)
    ((_, intervals, total, *_),) = compute_billing(con, SATURDAY, SATURDAY)
    assert (intervals, total) == (96, Decimal("10.100"))
    compute_billing(con, SATURDAY, SATURDAY)
    assert con.execute("SELECT count(*) FROM billing").fetchone() == (2,)  # one row per cycle


def test_parse_cycle():
    assert parse_cycle("2026-10-20:2026-11-19") == (date(2026, 10, 20), date(2026, 11, 19))
    for bad in ("2026-10-20", "2026-11-19:2026-10-20", "a:b"):
        with pytest.raises(ValueError):
            parse_cycle(bad)
