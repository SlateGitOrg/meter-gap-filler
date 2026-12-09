import shutil

import pytest
from typer.testing import CliRunner

from meter_gap_filler.cli import app
from tests.helpers import squash

runner = CliRunner()


def test_version_and_help_list_the_commands():
    assert squash(runner.invoke(app, ["--version"]).output) == "meter-gap-filler 0.1.0"
    text = squash(runner.invoke(app, ["--help"]).output)
    for command in ("synth", "run", "bill", "report", "export"):
        assert command in text


def test_synth_command_reports_the_planted_counts(tmp_path):
    result = runner.invoke(app, ["synth", "--seed", "3", "--out", str(tmp_path / "d")])
    assert result.exit_code == 0, result.output
    text = squash(result.output)
    assert "meters=60 gaps=50 (short 20, medium 20, long 10) spikes=6 duplicate_conflicts=4" in text
    assert (tmp_path / "d" / "manifest.json").exists()


def test_run_command_prints_rule_and_method_counts(drop_dir, tmp_path):
    result = runner.invoke(app, ["run", "--in", str(drop_dir), "--db", str(tmp_path / "v.duckdb")])
    assert result.exit_code == 0, result.output
    text = squash(result.output)
    assert (
        "ingested 241437 interval rows (12 exact duplicates dropped, "
        "4 conflicting duplicates resolved)" in text
    )
    assert "242160 grid intervals, 2517 register windows, 0 off-grid rows excluded" in text
    assert "spike interval 6" in text and "stuck interval 192" in text
    assert "register_constrained_like_day E 924" in text and "edits: 941" in text


def test_bill_and_report_commands_read_the_database(db_path, tmp_path):
    copy = tmp_path / "copy.duckdb"
    shutil.copy(db_path, copy)
    billed = runner.invoke(
        app, ["bill", "--db", str(copy), "--cycle", "2026-10-20:2026-11-19", "--limit", "3"]
    )
    assert billed.exit_code == 0, billed.output
    text = squash(billed.output)
    assert "cycle 2026-10-20 to 2026-11-19: 60 meters" in text
    # Value-dependent figures come from float noise in the generator, so allow a few Wh of drift.
    row = text[text.index("M001 ") :].split()
    assert row[1] == "2980" and row[5] == "0.00"
    assert [float(x) for x in row[2:5]] == pytest.approx([3163.622, 839.204, 10.928], abs=0.01)
    assert "... 57 more meters stored in the billing table" in text
    report = squash(runner.invoke(app, ["report", "--db", str(copy)]).output)
    assert "meter-gap-filler report: 242160 intervals, 60 meters" in report
    assert "long (17-96) 10 537" in report


def test_bad_cycle_is_a_usage_error(db_path, tmp_path):
    copy = tmp_path / "copy.duckdb"
    shutil.copy(db_path, copy)
    result = runner.invoke(app, ["bill", "--db", str(copy), "--cycle", "oct"])
    assert result.exit_code == 2


def test_export_writes_head_end_files_with_estimate_status(db_path, tmp_path):
    result = runner.invoke(app, ["export", "--db", str(db_path), "--out", str(tmp_path / "x")])
    assert result.exit_code == 0, result.output
    lines = (tmp_path / "x" / "intervals.csv").read_text().splitlines()
    assert lines[0] == "meter_id,serial,interval_end,kwh,status,file_seq"
    assert len(lines) == 242161
    assert sum(1 for line in lines if line.split(",")[4] == "E") == 924
