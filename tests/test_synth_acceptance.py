"""Recovery of every planted fault in the seed-3 synthetic drop, scored against hidden truth."""

from __future__ import annotations

import hashlib

from meter_gap_filler.calendar import iso_to_epoch
from meter_gap_filler.report import accuracy_rows, build_report
from meter_gap_filler.synth import synth
from tests.helpers import squash

STUCK = "M031"


def _sum_vee(con, meter, start, end):
    return con.execute(
        """SELECT sum(value_wh) FROM intervals_vee
           WHERE meter_id = ? AND interval_end > make_timestamp(CAST(? AS BIGINT) * 1000000)
             AND interval_end <= make_timestamp(CAST(? AS BIGINT) * 1000000)""",
        [meter, start, end],
    ).fetchone()[0]


def _window_epochs(con, meter):
    return con.execute(
        "SELECT window_id, CAST(epoch(start_utc) AS BIGINT), CAST(epoch(end_utc) AS BIGINT), "
        "delta_wh, status, flags, vee_wh "
        "FROM register_windows WHERE meter_id = ? ORDER BY start_utc, serial",
        [meter],
    ).fetchall()


def test_manifest_matches_the_planted_fault_counts(manifest):
    assert manifest["meters"] == {"total": 60, "commercial": 15}
    assert manifest["counts"]["gaps"] == 50
    assert [manifest["counts"][k] for k in ("gaps_short", "gaps_medium", "gaps_long")] == [
        20,
        20,
        10,
    ]
    assert manifest["counts"]["spikes"] == 6 and manifest["counts"]["duplicate_conflicts"] == 4
    assert [e["meter_id"] for e in manifest["exchanges"]] == ["M017", "M044"]
    assert [r["meter_id"] for r in manifest["rollbacks"]] == ["M052"]
    assert len(manifest["missing_reads"]) == 3 and len(manifest["tail_missing_reads"]) == 2
    assert sum(not g["bracketed"] for g in manifest["gaps"]) == 3
    assert all(30 <= s["multiplier"] + 15 <= 70 for s in manifest["spikes"])


def test_grid_covers_42_days_with_the_fall_back_day(vee):
    assert vee.grid.size == 41 * 96 + 100
    assert len(vee.meters) == 60 and all(m.size == vee.grid.size for m in vee.meters)


def test_every_window_with_a_bracketed_gap_sums_exactly_to_its_register_delta(con, manifest):
    bracketed = [g for g in manifest["gaps"] if g["bracketed"]]
    assert len(bracketed) == 47
    for gap in bracketed:
        at = iso_to_epoch(gap["start_end"])
        rows = [w for w in _window_epochs(con, gap["meter_id"]) if w[1] < at <= w[2]]
        assert len(rows) == 1, gap
        _, start, end, delta, status, _, vee_wh = rows[0]
        assert status == "estimated"
        assert vee_wh == delta == _sum_vee(con, gap["meter_id"], start, end), gap


def test_the_three_unbracketed_gaps_are_quality_e_u(con, manifest):
    unbracketed = [g for g in manifest["gaps"] if not g["bracketed"]]
    assert sorted(g["meter_id"] for g in unbracketed) == ["M012", "M052", "M058"]
    for gap in unbracketed:
        at = iso_to_epoch(gap["start_end"])
        qualities = con.execute(
            """SELECT DISTINCT quality FROM intervals_vee WHERE meter_id = ?
               AND interval_end >= make_timestamp(CAST(? AS BIGINT) * 1000000)
               AND interval_end < make_timestamp(CAST(? AS BIGINT) * 1000000)""",
            [gap["meter_id"], at, at + 900 * gap["n_intervals"]],
        ).fetchall()
        assert qualities == [("E-U",)]
    assert (
        con.execute("SELECT count(*) FROM intervals_vee WHERE quality = 'E-U'").fetchone()[0] == 13
    )


def test_no_window_is_left_conflicting_or_mismatched_and_all_values_are_non_negative(con):
    statuses = dict(
        con.execute("SELECT status, count(*) FROM register_windows GROUP BY 1").fetchall()
    )
    assert set(statuses) == {"ok", "estimated", "rollback"} and statuses["rollback"] == 1
    assert con.execute(
        "SELECT count(*) FROM register_windows WHERE status = 'estimated' AND vee_wh <> delta_wh"
    ).fetchone() == (0,)
    assert con.execute(
        "SELECT count(*) FROM intervals_vee WHERE value_wh < 0 OR value_wh IS NULL"
    ).fetchone() == (0,)
    assert {q for (q,) in con.execute("SELECT DISTINCT quality FROM intervals_vee").fetchall()} == {
        "A",
        "E",
        "E-U",
    }


def test_all_planted_spikes_are_flagged_with_at_most_two_false_positives(con, manifest):
    hits = 0
    for spike in manifest["spikes"]:
        at = iso_to_epoch(spike["interval_end"])
        flags = con.execute(
            "SELECT flags FROM intervals_vee WHERE meter_id = ? "
            "AND interval_end = make_timestamp(CAST(? AS BIGINT) * 1000000)",
            [spike["meter_id"], at],
        ).fetchone()[0]
        hits += "spike" in flags.split(";")
    assert hits == 6
    total = con.execute(
        "SELECT count(*) FROM intervals_vee WHERE list_contains(string_split(flags, ';'), 'spike')"
    ).fetchone()[0]
    assert total - hits <= 2


def test_spikes_are_replaced_by_values_near_truth(con, manifest):
    for spike in manifest["spikes"]:
        at = iso_to_epoch(spike["interval_end"])
        (value,) = con.execute(
            "SELECT value_wh FROM intervals_vee WHERE meter_id = ? "
            "AND interval_end = make_timestamp(CAST(? AS BIGINT) * 1000000)",
            [spike["meter_id"], at],
        ).fetchone()
        assert abs(value - spike["true_wh"]) < 0.5 * spike["true_wh"]


def test_meter_exchanges_are_not_rollbacks_and_windows_match_truth(con):
    for meter in ("M017", "M044"):
        windows = _window_epochs(con, meter)
        assert not any("register_rollback" in w[5] for w in windows)
        assert sum("meter_exchange" in w[5] for w in windows) == 1
        for _, start, end, delta, *_ in windows:
            truth = con.execute(
                """SELECT sum(true_wh) FROM truth_intervals WHERE meter_id = ?
                   AND interval_end > make_timestamp(CAST(? AS BIGINT) * 1000000)
                   AND interval_end <= make_timestamp(CAST(? AS BIGINT) * 1000000)""",
                [meter, start, end],
            ).fetchone()[0]
            assert delta == truth, (meter, start)
        flagged = con.execute(
            "SELECT count(*) FROM intervals_vee "
            "WHERE meter_id = ? AND flags LIKE '%meter_exchange%'",
            [meter],
        ).fetchone()[0]
        assert flagged == 1


def test_exchange_day_windows_together_equal_the_true_daily_total(con, manifest):
    for exchange in manifest["exchanges"]:
        t = iso_to_epoch(exchange["at"])
        spanning = [w for w in _window_epochs(con, exchange["meter_id"]) if w[1] <= t <= w[2]]
        assert len(spanning) == 2  # the old serial's window ends at t, the new serial's starts at t
        before, after = spanning
        assert before[2] == after[1] == t
        truth = con.execute(
            """SELECT sum(true_wh) FROM truth_intervals WHERE meter_id = ?
               AND interval_end > make_timestamp(CAST(? AS BIGINT) * 1000000)
               AND interval_end <= make_timestamp(CAST(? AS BIGINT) * 1000000)""",
            [exchange["meter_id"], before[1], after[2]],
        ).fetchone()[0]
        assert before[3] + after[3] == truth


def test_register_rollback_on_m052_is_flagged_on_the_window_and_its_intervals(con):
    windows = _window_epochs(con, "M052")
    flagged = [w for w in windows if "register_rollback" in w[5]]
    assert len(flagged) == 1 and flagged[0][4] == "rollback"
    n = con.execute(
        "SELECT count(*) FROM intervals_vee "
        "WHERE meter_id = 'M052' AND flags LIKE '%register_rollback%'"
    ).fetchone()[0]
    assert n == 96
    assert con.execute(
        "SELECT count(*) FROM register_windows WHERE flags LIKE '%register_rollback%'"
    ).fetchone() == (1,)


def test_stuck_meter_is_flagged_reestimated_and_ties_to_the_register(con, manifest):
    (stuck,) = manifest["stuck"]
    assert con.execute(
        "SELECT count(*) FROM intervals_vee WHERE meter_id = ? AND flags LIKE '%stuck%'", [STUCK]
    ).fetchone() == (192,)
    edits = con.execute(
        "SELECT count(*), max(old_wh), min(new_wh) FROM edits "
        "WHERE meter_id = ? AND rule = 'stuck'",
        [STUCK],
    ).fetchone()
    assert edits[:2] == (192, 0) and edits[2] > 0
    first = iso_to_epoch(stuck["first_interval_end"])
    last = iso_to_epoch(stuck["last_interval_end"])
    touching = [w for w in _window_epochs(con, STUCK) if w[1] < last and w[2] >= first]
    assert len(touching) == 3
    for _, start, end, delta, status, _, vee_wh in touching:
        assert status == "estimated" and vee_wh == delta == _sum_vee(con, STUCK, start, end)
    estimated = con.execute(
        "SELECT sum(new_wh) FROM edits WHERE meter_id = ? AND rule = 'stuck'", [STUCK]
    ).fetchone()[0]
    truth = con.execute(
        """SELECT sum(true_wh) FROM truth_intervals WHERE meter_id = ?
           AND interval_end >= make_timestamp(CAST(? AS BIGINT) * 1000000)
           AND interval_end <= make_timestamp(CAST(? AS BIGINT) * 1000000)""",
        [STUCK, first, last],
    ).fetchone()[0]
    assert estimated == truth  # the register tie recovers the exact total of the stuck period


def test_conflicting_duplicates_resolve_to_the_highest_file_seq(con, manifest):
    rows = con.execute(
        "SELECT meter_id, CAST(epoch(interval_end) AS BIGINT), old_wh, new_wh, method FROM edits "
        "WHERE rule = 'duplicate_conflict' ORDER BY meter_id, interval_end"
    ).fetchall()
    assert len(rows) == 4
    planted = {
        (d["meter_id"], iso_to_epoch(d["interval_end"])): d for d in manifest["duplicate_conflicts"]
    }
    for meter, end, old, new, method in rows:
        item = planted[(meter, int(end))]
        assert (old, new) == (
            item["superseded_wh"],
            item["true_wh"],
        ) and method == "highest_file_seq"


def test_constrained_like_day_beats_linear_interpolation_on_long_gaps(con):
    rows = {c: (g, n, a, b) for c, g, n, a, b in accuracy_rows(con)}
    gaps, intervals, like_day, linear = rows["long"]
    assert gaps == 10 and intervals == 537
    assert like_day < linear
    assert rows["medium"][2] < rows["medium"][3] and rows["short"][2] < rows["short"][3]
    text = squash(build_report(con))
    assert f"{like_day:.1f}" in text and f"{linear:.1f}" in text
    assert "like-day + register" in text and "linear interp." in text


def test_synth_is_deterministic_for_a_seed(tmp_path):
    def digest(path):
        return {
            f: hashlib.sha256((path / f).read_bytes()).hexdigest()
            for f in ("intervals.csv", "registers.csv", "manifest.json")
        }

    synth(5, tmp_path / "a")
    synth(5, tmp_path / "b")
    synth(6, tmp_path / "c")
    assert digest(tmp_path / "a") == digest(tmp_path / "b")
    assert digest(tmp_path / "a") != digest(tmp_path / "c")


def test_edit_ids_are_a_contiguous_sequence(con):
    ids = [r[0] for r in con.execute("SELECT edit_id FROM edits ORDER BY edit_id").fetchall()]
    assert ids == list(range(1, len(ids) + 1))
