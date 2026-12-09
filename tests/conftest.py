from __future__ import annotations

import json

import pytest

from meter_gap_filler.ingest import ingest_dir
from meter_gap_filler.pipeline import run_vee
from meter_gap_filler.store import connect, load_truth, write_vee
from meter_gap_filler.synth import synth


@pytest.fixture(scope="session")
def drop_dir(tmp_path_factory):
    path = tmp_path_factory.mktemp("drop")
    synth(3, path)
    return path


@pytest.fixture(scope="session")
def manifest(drop_dir):
    return json.loads((drop_dir / "manifest.json").read_text())


@pytest.fixture(scope="session")
def vee(drop_dir):
    return run_vee(ingest_dir(drop_dir))


@pytest.fixture(scope="session")
def db_path(drop_dir, vee, tmp_path_factory):
    path = tmp_path_factory.mktemp("db") / "vee.duckdb"
    con = connect(path)
    write_vee(con, vee)
    load_truth(con, drop_dir)
    con.close()
    return path


@pytest.fixture()
def con(db_path):
    connection = connect(db_path)
    yield connection
    connection.close()
