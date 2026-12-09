"""Validation and estimation rules on small hand-built drops."""

from __future__ import annotations

from datetime import timedelta

from meter_gap_filler.validate import FLAG_NAMES, flag_names
from tests.helpers import FIRST, flat_truth, make_drop, meter_result, run_dir


def _names(result, meter="T001"):
    r = meter_result(result, meter)
    return [flag_names(int(m)) for m in r.flags]


def test_flag_names_cover_every_rule_once():
    assert [name for _, name in FLAG_NAMES] == [
        "missing",
        "negative",
        "spike",
        "stuck",
        "meter_exchange",
        "register_rollback",
        "register_conflict",
    ]


def test_missing_intervals_are_estimated_and_the_window_ties_to_the_register(tmp_path):
    truth = flat_truth(3, 100)
    day = FIRST + timedelta(days=1)
    gap = {(day, i) for i in range(10, 14)}
    result = run_dir(make_drop(tmp_path, truth, drop=gap))
    r = meter_result(result)
    window = r.windows[1]
    assert window.status == "estimated" and window.n_estimated == 4
    assert window.vee_wh == window.delta_wh == 9600
    assert [e.new_wh for e in r.edits] == [100] * 4
    assert {e.rule for e in r.edits} == {"missing"}
    assert set(r.quality[96 + 10 : 96 + 14]) == {"E"}


def test_negative_values_are_flagged_and_replaced(tmp_path):
    truth = flat_truth(2, 100)
    result = run_dir(make_drop(tmp_path, truth, observed={(FIRST, 20): -50}))
    r = meter_result(result)
    assert "negative" in _names(result)[20]
    assert [(e.old_wh, e.new_wh, e.rule) for e in r.edits] == [(-50, 100, "negative")]
    assert r.value[20] == 100


def _spiky_truth():
    truth = flat_truth(12, 300)
    for k, day in enumerate(sorted(truth)):
        truth[day] = [300 + (k + i) % 3 * 5 for i in range(96)]  # a little spread so MAD > 0
    return truth


def test_spike_needs_median_plus_eight_mad_and_the_two_kwh_floor(tmp_path):
    truth = _spiky_truth()
    days = sorted(truth)
    observed = {(days[3], 60): 5000, (days[4], 61): 1900, (days[7], 62): 2100}
    result = run_dir(make_drop(tmp_path, truth, observed=observed))
    r = meter_result(result)
    flagged = {int(i) for i in (r.flags & 4).nonzero()[0]}
    starts = result.grid.day_starts  # every meter spans the whole grid, so r.lo is 0
    assert flagged == {int(starts[3]) + 60, int(starts[7]) + 62}
    spike_edits = [e for e in r.edits if e.rule == "spike"]
    assert sorted(e.old_wh for e in spike_edits) == [2100, 5000]
    assert all(
        e.new_wh == truth[days[3]][60] or e.new_wh == truth[days[7]][62] for e in spike_edits
    )


def test_stuck_zero_run_is_flagged_only_while_the_register_advances(tmp_path):
    truth = flat_truth(4, 100)
    days = sorted(truth)
    advancing = run_dir(
        make_drop(tmp_path / "a", truth, observed={(days[1], i): 0 for i in range(96)})
    )
    r = meter_result(advancing)
    assert int((r.flags & 8).astype(bool).sum()) == 96
    assert r.windows[1].status == "estimated" and r.windows[1].vee_wh == 9600
    assert {e.rule for e in r.edits} == {"stuck"} and {e.new_wh for e in r.edits} == {100}

    idle_truth = {d: ([0] * 96 if d == days[1] else v) for d, v in truth.items()}
    idle = run_dir(make_drop(tmp_path / "b", idle_truth))
    assert not (meter_result(idle).flags & 8).any() and meter_result(idle).edits == []


def test_a_short_zero_run_is_not_stuck(tmp_path):
    truth = flat_truth(3, 100)
    zeros = {(FIRST + timedelta(days=1), i): 0 for i in range(50)}
    result = run_dir(make_drop(tmp_path, truth, observed=zeros))
    assert not (meter_result(result).flags & 8).any()


def test_fully_actual_window_that_disagrees_with_the_register_is_flagged(tmp_path):
    truth = flat_truth(3, 100)
    result = run_dir(make_drop(tmp_path, truth, register_shift={FIRST + timedelta(days=2): 10}))
    r = meter_result(result)
    assert [w.status for w in r.windows] == ["ok", "mismatch", "ok"]
    assert "interval_register_mismatch" in r.windows[1].flags
    assert r.edits == []


def test_negative_residual_is_a_register_conflict_and_nothing_is_estimated(tmp_path):
    truth = flat_truth(3, 100)
    day = FIRST + timedelta(days=1)
    result = run_dir(
        make_drop(
            tmp_path,
            truth,
            drop={(day, 5)},
            register_shift={FIRST + timedelta(days=2): -500},
        )
    )
    r = meter_result(result)
    window = r.windows[1]
    assert window.status == "conflict" and "register_conflict" in window.flags
    assert r.edits == [] and r.quality[96 + 5] == "X" and not r.has_value[96 + 5]
    assert "register_conflict" in _names(result)[96 + 5]


def test_missing_midnight_read_widens_the_window_and_still_ties(tmp_path):
    truth = flat_truth(4, 100)
    gap = {(FIRST + timedelta(days=1), i) for i in range(80, 96)} | {
        (FIRST + timedelta(days=2), i) for i in range(0, 8)
    }
    result = run_dir(make_drop(tmp_path, truth, drop=gap, skip_reads={FIRST + timedelta(days=2)}))
    r = meter_result(result)
    assert [w.hi - w.lo for w in r.windows] == [96, 192, 96]
    wide = r.windows[1]
    assert wide.status == "estimated" and wide.vee_wh == wide.delta_wh == 19200
    assert wide.n_estimated == 24


def test_tail_gap_after_the_last_read_is_estimated_unscaled_with_quality_e_u(tmp_path):
    truth = flat_truth(4, 100)
    last = FIRST + timedelta(days=3)
    result = run_dir(
        make_drop(tmp_path, truth, drop={(last, i) for i in range(10, 16)}, skip_final_read=True)
    )
    r = meter_result(result)
    assert set(r.quality[288 + 10 : 288 + 16]) == {"E-U"}
    assert {e.method for e in r.edits} == {"like_day_unscaled"}
    assert {e.window_id for e in r.edits} == {None} and {e.new_wh for e in r.edits} == {100}


def test_two_interval_unbracketed_gap_is_interpolated(tmp_path):
    truth = flat_truth(3, 100)
    last = FIRST + timedelta(days=2)
    observed = {(last, 20): 100, (last, 23): 400}
    result = run_dir(
        make_drop(
            tmp_path, truth, observed=observed, drop={(last, 21), (last, 22)}, skip_final_read=True
        )
    )
    r = meter_result(result)
    assert [e.method for e in r.edits] == ["linear_interpolation"] * 2
    assert [e.new_wh for e in r.edits] == [200, 300]
    assert set(r.quality[192 + 21 : 192 + 23]) == {"E-U"}


def test_a_single_missing_interval_is_recovered_exactly_from_the_register(tmp_path):
    truth = flat_truth(3, 100)
    day = FIRST + timedelta(days=2)
    truth[day] = [
        80 + (i * 37) % 91 for i in range(96)
    ]  # irregular, so a profile could not guess it
    result = run_dir(make_drop(tmp_path, truth, drop={(day, 41)}))
    (edit,) = meter_result(result).edits
    assert edit.new_wh == truth[day][41] and edit.old_wh is None


def test_off_grid_rows_are_excluded_and_logged_as_edits(tmp_path):
    drop = make_drop(tmp_path / "d", flat_truth(2, 100))
    with (drop / "intervals.csv").open("a") as handle:
        handle.write("T001,S1,2026-10-12T10:07:00-05:00,0.250,A,1\n")
    result = run_dir(drop)
    r = meter_result(result)
    assert r.off_grid == 1 and result.ingest_stats["off_grid"] == 1
    logged = [e for e in result.edits if e.rule == "off_grid"]
    assert len(logged) == 1
    assert (logged[0].old_wh, logged[0].new_wh, logged[0].method) == (250, None, "excluded")
    assert int(r.value.sum()) == 2 * 96 * 100  # the stray row adds nothing to the profile
