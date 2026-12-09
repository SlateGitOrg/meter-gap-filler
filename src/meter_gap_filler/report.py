"""Plain-text summaries of a VEE database."""

from __future__ import annotations

import duckdb

CLASS_ORDER = "CASE size_class WHEN 'short' THEN 1 WHEN 'medium' THEN 2 ELSE 3 END"
CLASS_LABEL = {"short": "short (1-2)", "medium": "medium (3-16)", "long": "long (17-96)"}


def render_table(headers: list[str], rows: list[tuple], align_left: int = 1) -> str:
    """Fixed-width text table; the first `align_left` columns are left-aligned."""
    cells = [[str(c) for c in row] for row in rows]
    widths = [
        max(len(h), *(len(r[i]) for r in cells)) if cells else len(h) for i, h in enumerate(headers)
    ]

    def line(parts: list[str]) -> str:
        return "  ".join(
            p.ljust(w) if i < align_left else p.rjust(w)
            for i, (p, w) in enumerate(zip(parts, widths, strict=True))
        ).rstrip()

    return "\n".join([line(headers), line(["-" * w for w in widths]), *(line(r) for r in cells)])


def has_table(con: duckdb.DuckDBPyConnection, name: str) -> bool:
    return bool(
        con.execute(
            "SELECT count(*) FROM information_schema.tables WHERE table_name = ?", [name]
        ).fetchone()[0]
    )


def rule_counts(con: duckdb.DuckDBPyConnection) -> list[tuple]:
    """(rule, level, count): interval flags, window flags and ingest-time duplicate repairs."""
    return con.execute(
        """
        SELECT rule, level, count FROM (
            SELECT f AS rule, 'interval' AS level, count(*) AS count FROM (
                SELECT unnest(string_split(flags, ';')) AS f FROM intervals_vee WHERE flags <> ''
            ) GROUP BY f
            UNION ALL
            SELECT f, 'window', count(*) FROM (
                SELECT unnest(string_split(flags, ';')) AS f FROM register_windows
                WHERE flags <> ''
            ) GROUP BY f
            UNION ALL
            SELECT rule, 'ingest', count(*) FROM edits
            WHERE rule IN ('duplicate_conflict', 'off_grid') GROUP BY rule
        ) ORDER BY level, rule
        """
    ).fetchall()


def method_counts(con: duckdb.DuckDBPyConnection) -> list[tuple]:
    """(method, quality, intervals) for every estimated interval."""
    return con.execute(
        """
        SELECT e.method, v.quality, count(*) FROM edits e
        JOIN intervals_vee v ON v.meter_id = e.meter_id AND v.interval_end = e.interval_end
        WHERE e.rule NOT IN ('duplicate_conflict', 'off_grid')
        GROUP BY e.method, v.quality ORDER BY e.method, v.quality
        """
    ).fetchall()


def window_counts(con: duckdb.DuckDBPyConnection) -> list[tuple]:
    """(status, windows, windows whose VEE sum equals the register delta)."""
    return con.execute(
        """SELECT status, count(*), count(*) FILTER (WHERE vee_wh = delta_wh)
           FROM register_windows GROUP BY status ORDER BY status"""
    ).fetchall()


def accuracy_rows(con: duckdb.DuckDBPyConnection) -> list[tuple]:
    """MAE in Wh against hidden truth, per planted-gap size class, for both estimators."""
    return con.execute(
        f"""
        WITH cells AS (
            SELECT g.size_class, g.meter_id, g.start_end,
                   g.start_end + to_minutes(CAST(k AS INTEGER) * 15) AS interval_end
            FROM manifest_gaps g, unnest(range(g.n_intervals)) AS t(k)
        )
        SELECT size_class, count(DISTINCT (meter_id, start_end)) AS gaps, count(*) AS intervals,
               round(avg(abs(v.value_wh - t.true_wh)), 1) AS like_day_mae,
               round(avg(abs(b.baseline_wh - t.true_wh)), 1) AS linear_mae
        FROM cells c
        JOIN intervals_vee v USING (meter_id, interval_end)
        JOIN truth_intervals t USING (meter_id, interval_end)
        JOIN baseline b USING (meter_id, interval_end)
        WHERE v.value_wh IS NOT NULL
        GROUP BY size_class ORDER BY {CLASS_ORDER}
        """
    ).fetchall()


def recovery_rows(con: duckdb.DuckDBPyConnection) -> list[tuple]:
    """(planted fault, planted, detected) against the generator's manifest."""
    one = con.execute
    spikes = one("SELECT count(*) FROM manifest_faults WHERE kind = 'spike'").fetchone()[0]
    spikes_hit = one(
        """SELECT count(*) FROM manifest_faults f JOIN intervals_vee v
           ON v.meter_id = f.meter_id AND v.interval_end = f.at
           WHERE f.kind = 'spike' AND list_contains(string_split(v.flags, ';'), 'spike')"""
    ).fetchone()[0]
    spike_flags = one(
        "SELECT count(*) FROM intervals_vee WHERE list_contains(string_split(flags, ';'), 'spike')"
    ).fetchone()[0]
    exchanges = one(
        "SELECT count(*) FROM manifest_faults WHERE kind = 'meter_exchange'"
    ).fetchone()[0]
    exchange_hit = one(
        """SELECT count(DISTINCT f.meter_id) FROM manifest_faults f JOIN intervals_vee v
           ON v.meter_id = f.meter_id
          AND (v.interval_end = f.at OR v.interval_end = f.at + to_minutes(15))
           WHERE f.kind = 'meter_exchange'
             AND list_contains(string_split(v.flags, ';'), 'meter_exchange')"""
    ).fetchone()[0]
    rollbacks = one(
        "SELECT count(*) FROM manifest_faults WHERE kind = 'register_rollback'"
    ).fetchone()[0]
    rollback_hit = one(
        """SELECT count(DISTINCT f.meter_id) FROM manifest_faults f JOIN register_windows w
           ON w.meter_id = f.meter_id AND w.end_utc = f.at
           WHERE f.kind = 'register_rollback'
             AND list_contains(string_split(w.flags, ';'), 'register_rollback')"""
    ).fetchone()[0]
    stuck = one("SELECT count(*) FROM manifest_faults WHERE kind = 'stuck'").fetchone()[0]
    stuck_hit = one(
        """SELECT count(DISTINCT f.meter_id) FROM manifest_faults f JOIN intervals_vee v
           ON v.meter_id = f.meter_id AND v.interval_end = f.at
           WHERE f.kind = 'stuck' AND list_contains(string_split(v.flags, ';'), 'stuck')"""
    ).fetchone()[0]
    dups = one("SELECT count(*) FROM manifest_faults WHERE kind = 'duplicate_conflict'").fetchone()[
        0
    ]
    dups_hit = one("SELECT count(*) FROM edits WHERE rule = 'duplicate_conflict'").fetchone()[0]
    # No spike is planted that should not be flagged, so the "planted" column is zero by
    # definition and "detected" counts every spike flag that is not on a planted spike.
    unplanted_planted = 0
    return [
        ("spike", spikes, spikes_hit),
        ("spike flags that were not planted", unplanted_planted, spike_flags - spikes_hit),
        ("meter_exchange", exchanges, exchange_hit),
        ("register_rollback", rollbacks, rollback_hit),
        ("stuck", stuck, stuck_hit),
        ("duplicate_conflict", dups, dups_hit),
    ]


def build_report(con: duckdb.DuckDBPyConnection) -> str:
    n_int, n_meters = con.execute(
        "SELECT count(*), count(DISTINCT meter_id) FROM intervals_vee"
    ).fetchone()
    parts = [f"meter-gap-filler report: {n_int} intervals, {n_meters} meters", ""]
    parts += ["Validation rules", render_table(["rule", "level", "count"], rule_counts(con), 2), ""]
    parts += [
        "Estimation methods",
        render_table(["method", "quality", "intervals"], method_counts(con), 2),
        "",
    ]
    parts += [
        "Register windows",
        render_table(["status", "windows", "tied to register"], window_counts(con)),
    ]
    if has_table(con, "manifest_gaps"):
        rows = [
            (CLASS_LABEL[c], g, n, f"{a:.1f}", f"{b:.1f}") for c, g, n, a, b in accuracy_rows(con)
        ]
        parts += [
            "",
            "Estimation accuracy against hidden truth (mean absolute error, Wh per interval)",
            render_table(
                ["gap size", "gaps", "intervals", "like-day + register", "linear interp."], rows
            ),
            "",
            "Planted faults against detections",
            render_table(["fault", "planted", "detected"], recovery_rows(con)),
        ]
    else:
        parts += ["", "No manifest was loaded, so accuracy against truth is not available."]
    return "\n".join(parts)
