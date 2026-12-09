"""Billing determinants per meter per cycle, computed from the VEE intervals."""

from __future__ import annotations

from datetime import date

import duckdb

PEAK_START = "14:00"  # exclusive
PEAK_END = "19:00"  # inclusive

_CREATE = """
CREATE TABLE IF NOT EXISTS billing (
    meter_id VARCHAR, cycle_start DATE, cycle_end DATE, intervals INTEGER,
    total_kwh DECIMAL(14, 3), on_peak_kwh DECIMAL(14, 3), max_demand_kw DECIMAL(14, 3),
    pct_estimated DECIMAL(6, 2)
)
"""

_COMPUTE = f"""
INSERT INTO billing
SELECT meter_id, ?::DATE, ?::DATE, CAST(count(*) AS INTEGER),
    CAST(round(coalesce(sum(value_wh), 0) / 1000.0, 3) AS DECIMAL(14, 3)),
    CAST(round(coalesce(sum(value_wh) FILTER (
        WHERE isodow(local_date) BETWEEN 1 AND 5
          AND CAST(local_end AS TIME) > TIME '{PEAK_START}'
          AND CAST(local_end AS TIME) <= TIME '{PEAK_END}'), 0) / 1000.0, 3) AS DECIMAL(14, 3)),
    CAST(round(coalesce(max(value_wh), 0) * 4 / 1000.0, 3) AS DECIMAL(14, 3)),
    CAST(round(100.0 * count(*) FILTER (WHERE quality <> 'A') / count(*), 2) AS DECIMAL(6, 2))
FROM intervals_vee
WHERE local_date BETWEEN ?::DATE AND ?::DATE
GROUP BY meter_id
ORDER BY meter_id
"""


def parse_cycle(text: str) -> tuple[date, date]:
    """Parse `YYYY-MM-DD:YYYY-MM-DD` (both local dates, inclusive)."""
    try:
        start_text, end_text = text.split(":")
        start, end = date.fromisoformat(start_text), date.fromisoformat(end_text)
    except ValueError as exc:
        raise ValueError(f"cycle must look like 2026-10-20:2026-11-19, got {text!r}") from exc
    if end < start:
        raise ValueError("cycle end precedes its start")
    return start, end


def compute_billing(con: duckdb.DuckDBPyConnection, start: date, end: date) -> list[tuple]:
    """Replace the billing rows for this cycle and return them ordered by meter."""
    con.execute(_CREATE)
    con.execute("DELETE FROM billing WHERE cycle_start = ? AND cycle_end = ?", [start, end])
    con.execute(_COMPUTE, [start, end, start, end])
    return con.execute(
        """SELECT meter_id, intervals, total_kwh, on_peak_kwh, max_demand_kw, pct_estimated
           FROM billing WHERE cycle_start = ? AND cycle_end = ? ORDER BY meter_id""",
        [start, end],
    ).fetchall()
