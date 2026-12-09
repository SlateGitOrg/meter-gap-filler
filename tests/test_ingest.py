import pytest

from meter_gap_filler.calendar import iso_to_epoch
from meter_gap_filler.ingest import (
    INTERVAL_COLUMNS,
    REGISTER_COLUMNS,
    ingest_dir,
    kwh_to_wh,
    read_registers,
    wh_to_kwh,
)

HEADER = ",".join(INTERVAL_COLUMNS)


def _write(tmp_path, rows, regs=("M1,S1,2026-10-12T00:00:00-05:00,1000.000",)):
    (tmp_path / "intervals.csv").write_text(HEADER + "\n" + "\n".join(rows) + "\n")
    (tmp_path / "registers.csv").write_text(
        ",".join(REGISTER_COLUMNS) + "\n" + "\n".join(regs) + "\n"
    )
    return tmp_path


def test_kwh_wh_conversion_is_exact_and_round_trips():
    assert kwh_to_wh("1.250") == 1250
    assert kwh_to_wh("0.001") == 1
    assert kwh_to_wh("-0.050") == -50
    assert kwh_to_wh("12") == 12000
    assert kwh_to_wh("0.1235") == 124  # half-even beyond three decimals
    assert wh_to_kwh(1250) == "1.250" and wh_to_kwh(-50) == "-0.050" and wh_to_kwh(7) == "0.007"
    with pytest.raises(ValueError):
        kwh_to_wh("abc")


def test_values_are_stored_as_integer_wh_in_utc(tmp_path):
    rows = [
        "M1,S1,2026-10-12T00:15:00-05:00,0.125,A,1",
        "M1,S1,2026-10-12T00:30:00-05:00,0.250,A,1",
    ]
    meter = ingest_dir(_write(tmp_path, rows)).meters["M1"]
    assert meter.wh.tolist() == [125, 250]
    assert meter.wh.dtype.kind == "i"
    assert meter.ends.tolist() == [
        iso_to_epoch("2026-10-12T05:15:00+00:00"),
        iso_to_epoch("2026-10-12T05:30:00+00:00"),
    ]
    assert meter.reads[0].wh == 1_000_000


def test_exact_duplicates_are_dropped_without_an_edit(tmp_path):
    row = "M1,S1,2026-10-12T00:15:00-05:00,0.125,A,1"
    out = ingest_dir(_write(tmp_path, [row, row, row]))
    assert out.meters["M1"].wh.tolist() == [125]
    assert out.edits == []
    assert out.stats["exact_duplicates"] == 2


def test_conflicting_duplicates_keep_the_highest_file_seq_and_log_an_edit(tmp_path):
    rows = [
        "M1,S1,2026-10-12T00:15:00-05:00,0.900,A,7",
        "M1,S1,2026-10-12T00:15:00-05:00,0.125,A,3",
        "M1,S1,2026-10-12T00:15:00-05:00,0.400,A,5",
    ]
    out = ingest_dir(_write(tmp_path, rows))
    assert out.meters["M1"].wh.tolist() == [900]
    assert sorted((e.old_wh, e.new_wh) for e in out.edits) == [(125, 900), (400, 900)]
    assert {e.rule for e in out.edits} == {"duplicate_conflict"}
    assert {e.method for e in out.edits} == {"highest_file_seq"}


def test_malformed_files_are_rejected_with_a_location(tmp_path):
    bad_header = _write(tmp_path, [])
    (bad_header / "intervals.csv").write_text("meter,serial\n")
    with pytest.raises(ValueError, match="expected header"):
        ingest_dir(bad_header)
    naive = _write(tmp_path, ["M1,S1,2026-10-12T00:15:00,0.1,A,1"])
    with pytest.raises(ValueError, match=r"intervals.csv:2: .*UTC offset"):
        ingest_dir(naive)


def test_register_reads_keep_the_last_of_repeated_rows(tmp_path):
    path = _write(
        tmp_path,
        [],
        regs=[
            "M1,S1,2026-10-12T00:00:00-05:00,10.000",
            "M1,S1,2026-10-12T00:00:00-05:00,11.000",
            "M1,S2,2026-10-12T00:00:00-05:00,0.000",
        ],
    )
    reads, repeats = read_registers(path / "registers.csv")
    assert repeats == 1
    assert [(r.serial, r.wh) for r in reads["M1"]] == [("S1", 11000), ("S2", 0)]
