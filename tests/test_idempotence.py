from meter_gap_filler.ingest import ingest_dir
from meter_gap_filler.pipeline import run_vee
from meter_gap_filler.store import connect, export_intervals, write_vee

TABLES = ("intervals_vee", "edits", "register_windows", "baseline", "register_reads")


def _dump(con):
    return {t: con.execute(f"SELECT * FROM {t}").fetchall() for t in TABLES}


def test_running_vee_twice_gives_identical_tables_and_edit_logs(drop_dir, vee):
    first, second = connect(":memory:"), connect(":memory:")
    write_vee(first, vee)
    write_vee(second, run_vee(ingest_dir(drop_dir)))
    dump = _dump(first)
    assert dump == _dump(second)
    assert len(dump["edits"]) == 941 and len(dump["intervals_vee"]) == 242160


def test_running_vee_on_its_own_output_adds_no_edits(drop_dir, vee, tmp_path):
    con = connect(":memory:")
    write_vee(con, vee)
    export_intervals(con, tmp_path / "out")
    again = run_vee(ingest_dir(tmp_path / "out"))
    assert again.edits == []
    for before, after in zip(vee.meters, again.meters, strict=True):
        assert before.meter_id == after.meter_id
        assert (before.value == after.value).all()
        assert (before.quality == after.quality).all()
        assert all(w.status in {"ok", "rollback"} for w in after.windows)
