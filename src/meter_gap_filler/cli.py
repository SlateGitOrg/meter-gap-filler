"""Command line: synth, run, bill, report, export."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from . import __version__
from .billing import compute_billing, parse_cycle
from .ingest import ingest_dir
from .pipeline import run_vee
from .report import build_report, method_counts, render_table, rule_counts
from .store import connect, export_intervals, load_truth, write_vee
from .synth import synth

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="Smart-meter VEE that ties repaired intervals to the register reads.",
)


def _version(value: bool) -> None:
    if value:
        typer.echo(f"meter-gap-filler {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: Annotated[bool, typer.Option("--version", callback=_version, is_eager=True)] = False,
) -> None:
    """Smart-meter VEE that ties repaired intervals to the register reads."""


@app.command("synth")
def synth_cmd(
    out: Annotated[Path, typer.Option(help="Directory for the synthetic head-end drop.")],
    seed: Annotated[int, typer.Option(help="Generator seed.")] = 3,
) -> None:
    """Write a synthetic head-end drop with planted faults and a hidden-truth manifest."""
    manifest = synth(seed, out)
    counts = manifest["counts"]
    typer.echo(f"wrote {out}/intervals.csv, registers.csv, truth_intervals.csv, manifest.json")
    typer.echo(
        f"meters={manifest['meters']['total']} gaps={counts['gaps']} "
        f"(short {counts['gaps_short']}, medium {counts['gaps_medium']}, "
        f"long {counts['gaps_long']}) "
        f"spikes={counts['spikes']} duplicate_conflicts={counts['duplicate_conflicts']}"
    )


@app.command("run")
def run_cmd(
    in_dir: Annotated[
        Path, typer.Option("--in", help="Directory with intervals.csv and registers.csv.")
    ],
    db: Annotated[Path, typer.Option(help="DuckDB file to create or replace tables in.")],
) -> None:
    """Validate, estimate and edit every meter, then write the output tables."""
    ingested = ingest_dir(in_dir)
    result = run_vee(ingested)
    con = connect(db)
    try:
        write_vee(con, result)
        scored = load_truth(con, in_dir)
        stats = result.ingest_stats
        typer.echo(
            f"ingested {stats['interval_rows']} interval rows "
            f"({stats['exact_duplicates']} exact duplicates dropped, "
            f"{stats['duplicate_conflicts']} conflicting duplicates resolved), "
            f"{stats['register_reads']} register reads, {stats['meters']} meters"
        )
        windows = sum(len(m.windows) for m in result.meters)
        typer.echo(
            f"{sum(m.size for m in result.meters)} grid intervals, {windows} register windows, "
            f"{result.ingest_stats['off_grid']} off-grid rows excluded"
        )
        typer.echo("")
        typer.echo("Validation rules")
        typer.echo(render_table(["rule", "level", "count"], rule_counts(con), 2))
        typer.echo("")
        typer.echo("Estimation methods")
        typer.echo(render_table(["method", "quality", "intervals"], method_counts(con), 2))
        typer.echo("")
        typer.echo(
            f"edits: {len(result.edits)}; truth manifest loaded: {'yes' if scored else 'no'}"
        )
        typer.echo(f"wrote {db}")
    finally:
        con.close()


@app.command("bill")
def bill_cmd(
    db: Annotated[Path, typer.Option(help="DuckDB file produced by `run`.")],
    cycle: Annotated[str, typer.Option(help="Billing cycle as START:END local dates, inclusive.")],
    limit: Annotated[int, typer.Option(help="Meters to print (all are stored).")] = 10,
) -> None:
    """Compute billing determinants per meter for one cycle."""
    try:
        start, end = parse_cycle(cycle)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    con = connect(db)
    try:
        rows = compute_billing(con, start, end)
    finally:
        con.close()
    shown = [(m, n, f"{t:.3f}", f"{p:.3f}", f"{d:.3f}", f"{e:.2f}") for m, n, t, p, d, e in rows]
    typer.echo(f"cycle {start} to {end}: {len(rows)} meters")
    typer.echo(
        render_table(
            ["meter", "intervals", "total kWh", "on-peak kWh", "max kW", "% estimated"],
            shown[:limit],
        )
    )
    if len(shown) > limit:
        typer.echo(f"... {len(shown) - limit} more meters stored in the billing table")


@app.command("report")
def report_cmd(db: Annotated[Path, typer.Option(help="DuckDB file produced by `run`.")]) -> None:
    """Rule counts, estimation methods and, with a manifest, accuracy against truth."""
    con = connect(db)
    try:
        typer.echo(build_report(con))
    finally:
        con.close()


@app.command("export")
def export_cmd(
    db: Annotated[Path, typer.Option(help="DuckDB file produced by `run`.")],
    out: Annotated[
        Path, typer.Option(help="Directory for the repaired intervals.csv and registers.csv.")
    ],
) -> None:
    """Write the VEE intervals back out in head-end format (estimates carry status E / E-U)."""
    con = connect(db)
    try:
        export_intervals(con, out)
    finally:
        con.close()
    typer.echo(f"wrote {out}/intervals.csv and {out}/registers.csv")
