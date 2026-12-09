"""DuckDB output tables and the optional hidden-truth tables."""

from __future__ import annotations

import csv
import json
from datetime import date
from pathlib import Path

import duckdb
import numpy as np

from .calendar import epoch_to_iso, iso_to_epoch
from .ingest import wh_to_kwh
from .pipeline import VeeResult
from .synth import size_class
from .validate import flag_names

EPOCH_ORDINAL = date(1970, 1, 1).toordinal()

TABLES = (
    "intervals_vee",
    "edits",
    "register_windows",
    "baseline",
    "register_reads",
    "billing",
    "truth_intervals",
    "manifest_gaps",
    "manifest_faults",
)


def connect(path: Path | str) -> duckdb.DuckDBPyConnection:
    return duckdb.connect(str(path))


def drop_all(con: duckdb.DuckDBPyConnection) -> None:
    for table in TABLES:
        con.execute(f"DROP TABLE IF EXISTS {table}")


def _flag_strings(masks: np.ndarray) -> np.ndarray:
    uniq, inverse = np.unique(masks, return_inverse=True)
    labels = np.array([";".join(flag_names(int(m))) for m in uniq], dtype=object)
    return labels[inverse]


def _ts(column: str) -> str:
    return f"make_timestamp({column} * 1000000)"


def _create(con: duckdb.DuckDBPyConnection, sql: str, data: dict[str, np.ndarray]) -> None:
    """Run a CREATE TABLE ... AS SELECT ... FROM data, with the numpy columns in `data` registered
    explicitly under the name `data` for the duration of the statement."""
    con.register("data", data)
    try:
        con.execute(sql)
    finally:
        con.unregister("data")


def write_vee(con: duckdb.DuckDBPyConnection, result: VeeResult) -> None:
    """Replace the VEE output tables in `con` with `result`."""
    grid = result.grid
    drop_all(con)

    meter_id, serial, window_id, end_utc, local_end, day_ord = [], [], [], [], [], []
    value, has_value, quality, flags, baseline = [], [], [], [], []
    for r in result.meters:
        sl = slice(r.lo, r.lo + r.size)
        names = [w.window_id for w in r.windows] + [None]
        meter_id.extend([r.meter_id] * r.size)
        serial.extend(r.serial)
        window_id.extend(names[k] for k in r.window_no.tolist())
        end_utc.append(grid.ends[sl])
        local_end.append(grid.local_end[sl])
        day_ord.append(
            np.array([d.toordinal() - EPOCH_ORDINAL for d in grid.days], dtype=np.int64)[
                grid.day_index[sl]
            ]
        )
        value.append(r.value)
        has_value.append(r.has_value)
        quality.append(r.quality)
        flags.append(r.flags)
        baseline.append(r.baseline)
    cols = {
        "meter_id": np.array(meter_id, dtype=object),
        "serial": np.array(serial, dtype=object),
        "window_id": np.array(window_id, dtype=object),
        "end_utc": np.concatenate(end_utc),
        "local_end": np.concatenate(local_end),
        "day_ord": np.concatenate(day_ord),
        "value": np.concatenate(value),
        "has_value": np.concatenate(has_value),
        "quality": np.concatenate(quality).astype(object),
        "flags": _flag_strings(np.concatenate(flags)),
    }
    _create(
        con,
        f"""CREATE TABLE intervals_vee AS SELECT
            meter_id, serial, {_ts("end_utc")} AS interval_end, {_ts("local_end")} AS local_end,
            DATE '1970-01-01' + CAST(day_ord AS INTEGER) AS local_date,
            CASE WHEN has_value THEN value END AS value_wh,
            quality, flags, window_id
        FROM data ORDER BY meter_id, end_utc""",
        cols,
    )

    edits = result.edits
    ed = {
        "ordinal": np.arange(1, len(edits) + 1, dtype=np.int64),
        "meter_id": np.array([e.meter_id for e in edits], dtype=object),
        "end_utc": np.array([e.interval_end for e in edits], dtype=np.int64),
        "old_null": np.array([e.old_wh is None for e in edits], dtype=bool),
        "old": np.array([e.old_wh or 0 for e in edits], dtype=np.int64),
        "new_null": np.array([e.new_wh is None for e in edits], dtype=bool),
        "new": np.array([e.new_wh or 0 for e in edits], dtype=np.int64),
        "rule": np.array([e.rule for e in edits], dtype=object),
        "method": np.array([e.method for e in edits], dtype=object),
        "window_id": np.array([e.window_id for e in edits], dtype=object),
    }
    _create(
        con,
        f"""CREATE TABLE edits AS SELECT
            CAST(ordinal AS INTEGER) AS edit_id, meter_id,
            {_ts("end_utc")} AS interval_end,
            CASE WHEN old_null THEN NULL ELSE old END AS old_wh,
            CASE WHEN new_null THEN NULL ELSE new END AS new_wh,
            rule, method, window_id
        FROM data ORDER BY ordinal""",
        ed,
    )

    wins = [w for r in result.meters for w in r.windows]
    wd = {
        "window_id": np.array([w.window_id for w in wins], dtype=object),
        "meter_id": np.array([w.meter_id for w in wins], dtype=object),
        "serial": np.array([w.serial for w in wins], dtype=object),
        "start_utc": np.array([w.start for w in wins], dtype=np.int64),
        "end_utc": np.array([w.end for w in wins], dtype=np.int64),
        "start_wh": np.array([w.start_wh for w in wins], dtype=np.int64),
        "end_wh": np.array([w.end_wh for w in wins], dtype=np.int64),
        "n_intervals": np.array([w.hi - w.lo for w in wins], dtype=np.int64),
        "n_estimated": np.array([w.n_estimated for w in wins], dtype=np.int64),
        "trusted_wh": np.array([w.trusted_wh for w in wins], dtype=np.int64),
        "vee_wh": np.array([w.vee_wh or 0 for w in wins], dtype=np.int64),
        "status": np.array([w.status for w in wins], dtype=object),
        "flags": np.array([";".join(sorted(w.flags)) for w in wins], dtype=object),
    }
    _create(
        con,
        f"""CREATE TABLE register_windows AS SELECT
            window_id, meter_id, serial, {_ts("start_utc")} AS start_utc,
            {_ts("end_utc")} AS end_utc, start_wh, end_wh, end_wh - start_wh AS delta_wh,
            n_intervals, n_estimated, trusted_wh, vee_wh, status, flags
        FROM data""",
        wd,
    )

    bl_meter, bl_end, bl_val = [], [], []
    for r in result.meters:
        sel = np.flatnonzero(r.baseline >= 0)
        bl_meter.extend([r.meter_id] * sel.size)
        bl_end.append(grid.ends[r.lo + sel])
        bl_val.append(r.baseline[sel])
    bd = {
        "meter_id": np.array(bl_meter, dtype=object),
        "end_utc": np.concatenate(bl_end) if bl_end else np.zeros(0, np.int64),
        "val": np.concatenate(bl_val) if bl_val else np.zeros(0, np.int64),
    }
    _create(
        con,
        f"""CREATE TABLE baseline AS SELECT meter_id, {_ts("end_utc")} AS interval_end,
            val AS baseline_wh FROM data""",
        bd,
    )

    rd = [(m, r) for m in sorted(result.reads) for r in result.reads[m]]
    rr = {
        "meter_id": np.array([m for m, _ in rd], dtype=object),
        "serial": np.array([r.serial for _, r in rd], dtype=object),
        "end_utc": np.array([r.read_at for _, r in rd], dtype=np.int64),
        "wh": np.array([r.wh for _, r in rd], dtype=np.int64),
    }
    _create(
        con,
        f"""CREATE TABLE register_reads AS SELECT meter_id, serial, {_ts("end_utc")} AS read_at,
            wh AS register_wh FROM data""",
        rr,
    )


def export_intervals(con: duckdb.DuckDBPyConnection, out: Path) -> None:
    """Write the VEE intervals and register reads back out in head-end format.

    Estimated intervals carry status `E` or `E-U`, so feeding the drop to `run` again leaves them
    alone. Intervals that could not be estimated are left out.
    """
    out.mkdir(parents=True, exist_ok=True)
    rows = con.execute(
        """SELECT meter_id, serial, epoch(interval_end), value_wh, quality
           FROM intervals_vee WHERE value_wh IS NOT NULL ORDER BY meter_id, interval_end"""
    ).fetchall()
    with (out / "intervals.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["meter_id", "serial", "interval_end", "kwh", "status", "file_seq"])
        for meter, serial, epoch_s, wh, quality in rows:
            writer.writerow([meter, serial, epoch_to_iso(int(epoch_s)), wh_to_kwh(wh), quality, 0])
    reads = con.execute(
        """SELECT meter_id, serial, epoch(read_at), register_wh FROM register_reads
           ORDER BY meter_id, read_at, serial"""
    ).fetchall()
    with (out / "registers.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["meter_id", "serial", "read_at", "register_kwh"])
        for meter, serial, epoch_s, wh in reads:
            writer.writerow([meter, serial, epoch_to_iso(int(epoch_s)), wh_to_kwh(wh)])


def load_truth(con: duckdb.DuckDBPyConnection, directory: Path) -> bool:
    """Load the generator's hidden truth and manifest when present. Returns True if loaded."""
    manifest_path = directory / "manifest.json"
    truth_path = directory / "truth_intervals.csv"
    if not manifest_path.exists() or not truth_path.exists():
        return False
    manifest = json.loads(manifest_path.read_text())

    meters, ends, true_wh = [], [], []
    with truth_path.open(encoding="utf-8") as handle:
        next(handle)
        for line in handle:
            meter, end, wh = line.rstrip("\n").split(",")
            meters.append(meter)
            ends.append(iso_to_epoch(end))
            true_wh.append(int(wh))
    td = {
        "meter_id": np.array(meters, dtype=object),
        "end_utc": np.array(ends, dtype=np.int64),
        "true_wh": np.array(true_wh, dtype=np.int64),
    }
    _create(
        con,
        f"""CREATE TABLE truth_intervals AS SELECT meter_id, {_ts("end_utc")} AS interval_end,
            true_wh FROM data""",
        td,
    )

    gaps = manifest["gaps"]
    gd = {
        "meter_id": np.array([g["meter_id"] for g in gaps], dtype=object),
        "end_utc": np.array([iso_to_epoch(g["start_end"]) for g in gaps], dtype=np.int64),
        "n": np.array([g["n_intervals"] for g in gaps], dtype=np.int64),
        "cls": np.array([size_class(g["n_intervals"]) for g in gaps], dtype=object),
        "bracketed": np.array([g["bracketed"] for g in gaps], dtype=bool),
    }
    _create(
        con,
        f"""CREATE TABLE manifest_gaps AS SELECT meter_id, {_ts("end_utc")} AS start_end,
            n AS n_intervals, cls AS size_class, bracketed FROM data""",
        gd,
    )

    faults: list[tuple[str, str, int]] = []
    for item in manifest["spikes"]:
        faults.append(("spike", item["meter_id"], iso_to_epoch(item["interval_end"])))
    for item in manifest["exchanges"]:
        faults.append(("meter_exchange", item["meter_id"], iso_to_epoch(item["at"])))
    for item in manifest["rollbacks"]:
        faults.append(("register_rollback", item["meter_id"], iso_to_epoch(item["read_at"])))
    for item in manifest["duplicate_conflicts"]:
        faults.append(("duplicate_conflict", item["meter_id"], iso_to_epoch(item["interval_end"])))
    for item in manifest["stuck"]:
        faults.append(("stuck", item["meter_id"], iso_to_epoch(item["first_interval_end"])))
    fd = {
        "kind": np.array([f[0] for f in faults], dtype=object),
        "meter_id": np.array([f[1] for f in faults], dtype=object),
        "end_utc": np.array([f[2] for f in faults], dtype=np.int64),
    }
    _create(
        con,
        f"""CREATE TABLE manifest_faults AS SELECT kind, meter_id, {_ts("end_utc")} AS at
            FROM data""",
        fd,
    )
    return True
