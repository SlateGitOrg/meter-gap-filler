# meter-gap-filler

[![CI](https://github.com/SlateGitOrg/meter-gap-filler/actions/workflows/ci.yml/badge.svg)](https://github.com/SlateGitOrg/meter-gap-filler/actions/workflows/ci.yml)

![meter-gap-filler](assets/hero.png)

meter-gap-filler is a validation, estimation and editing (VEE) pipeline for smart-meter data. It reads 15-minute interval kWh and midnight register reads, flags bad intervals, and fills them so that every repaired register window sums exactly to the register's own difference, in integer Wh. Output goes to DuckDB with an edit log, per-window audit rows and billing determinants. The bundled generator plants known faults in a synthetic 60-meter dataset, so repair accuracy is scored against hidden truth and against a plain linear-interpolation baseline.

## The problem

A municipal electric utility receives nightly head-end files with interval kWh and a cumulative register read at local midnight for every meter. Communication dropouts leave gaps, meter swaps reset registers, stuck meters report zeros, and daylight-saving days have 92 or 100 intervals. Bills are computed from the intervals. If gaps are filled without regard to the register, which is the meter's own cumulative truth, the intervals no longer add up to what the register recorded, the bill does not reconcile, and the audit finds it. VEE has to repair the intervals, tie them to the register, and leave a trail of every change.

## How it works

```mermaid
flowchart LR
    A["Head-end files<br/>interval CSV + register CSV"] --> B["Ingest<br/>integer Wh, drop exact duplicates,<br/>highest file_seq wins conflicts"]
    B --> C["DST-aware grid<br/>America/Chicago, 92 / 96 / 100<br/>intervals per day"]
    C --> D["Validation rules<br/>missing, negative, spike, stuck,<br/>exchange, rollback, mismatch"]
    D --> E{"Bracketed by two<br/>reads of one serial?"}
    E -- yes --> F["Register-window estimation<br/>residual spread over like-day profile,<br/>largest remainder in Wh"]
    E -- no --> G["Unbracketed estimate<br/>quality E-U, not forced to a register"]
    F --> H["intervals_vee<br/>edits, register_windows"]
    G --> H
    H --> I["Billing determinants<br/>kWh, on-peak kWh, max kW, % estimated"]
```

1. **Ingest** (`meter_gap_filler.ingest`). Interval rows are `meter_id,serial,interval_end,kwh,status,file_seq` and register rows are `meter_id,serial,read_at,register_kwh`, with ISO-8601 timestamps that carry a UTC offset. Values are stored as integer Wh. A status of `E` or `E-U` marks a value the head end already estimated; any other status code is treated as an actual reading. Exact duplicates are dropped. Duplicates with different values resolve to the highest `file_seq`, and each discarded value is logged as a `duplicate_conflict` edit. A row whose end is not a 15-minute grid instant cannot be billed or profiled, so it is excluded and logged as an `off_grid` edit (`new_wh` is null); the run summary prints the count.
2. **Calendar** (`meter_gap_filler.calendar`). The expected grid is built with `zoneinfo` using the interval-ending convention, so 2026-03-08 has 92 intervals, 2026-11-01 has 100 and every other day has 96. Interval ends are kept as UTC instants, which stay unique when a wall-clock hour repeats.
3. **Validate** (`meter_gap_filler.validate`, `meter_gap_filler.windows`). One flag per rule: missing interval, negative value, spike (above median + 8 x MAD for the same meter, interval-of-day and day type, and above 2 kWh), stuck (24 h or more of zeros while the register advances), register rollback (the register falls with no serial change), meter exchange (the serial changes) and interval-register mismatch (a window with only actual intervals that does not add up to its register delta).
4. **Estimate** (`meter_gap_filler.estimate`). A register window runs between consecutive reads of the same serial; a missing midnight read just makes it wider. Within a window the residual is R = register delta - sum of trusted intervals. R is spread over every missing or invalidated interval in proportion to a like-day profile (the mean of the same interval on the last four actual days of the same day type, uniform when there is no history) using largest-remainder allocation. Ties go to the earliest interval. If R is negative nothing is estimated and the window is flagged `register_conflict`. Gaps that no window brackets get an unscaled like-day estimate (or linear interpolation for two intervals or fewer) and quality `E-U`.
5. **Audit and store** (`meter_gap_filler.audit`, `meter_gap_filler.store`). Every change is an edit row: meter, interval, old Wh, new Wh, rule, method, window id. DuckDB tables are `intervals_vee` (value, quality `A`/`E`/`E-U`, flags), `edits`, `register_windows`, `billing`, plus `register_reads` and `baseline` (the linear-interpolation estimate for every repaired interval, used only for comparison).
6. **Bill** (`meter_gap_filler.billing`). Per meter per cycle: total kWh, on-peak kWh (weekday intervals ending in (14:00, 19:00] local), maximum demand in kW (largest interval kWh x 4) and the percent of intervals that are not actual. A cycle `START:END` covers local dates START to END inclusive.

## Quick start

Requires Python 3.12 or newer.

```bash
python -m venv .venv
.venv/bin/pip install -e ".[dev]"

.venv/bin/meter-gap-filler synth --seed 3 --out data
.venv/bin/meter-gap-filler run --in data --db vee.duckdb
.venv/bin/meter-gap-filler bill --db vee.duckdb --cycle 2026-10-20:2026-11-19
.venv/bin/meter-gap-filler report --db vee.duckdb
```

`meter-gap-filler export --db vee.duckdb --out repaired` writes the repaired intervals back in head-end format, with estimated intervals marked `E` or `E-U`. Feeding that directory to `run` again leaves every value alone and adds no edits.

All data is synthetic. `synth --seed 3` simulates 60 meters (45 residential, 15 small commercial) over 2026-10-12 to 2026-11-22 in America/Chicago and plants these faults, recorded in `manifest.json`:

- 50 gaps: 20 of 1-2 intervals, 20 of 3-16 and 10 of 17-96
- 6 spikes (x15 to x40), 4 conflicting duplicates (plus 12 exact ones)
- 2 meter exchanges (M017, M044) and 1 register rollback without a serial change (M052)
- 3 missing midnight reads that open the window of a gap, and 1 stuck meter (M031, 48 h of zeros)
- 3 gaps that no register window brackets: two after a meter's last delivered read and one inside the window that ends at the rollback

The true intervals are written to `truth_intervals.csv` and are used only for scoring; `run` loads them into the database next to the manifest when they sit in the input directory.

## Example output

`meter-gap-filler run --in data --db vee.duckdb`:

```text
ingested 241437 interval rows (12 exact duplicates dropped, 4 conflicting duplicates resolved), 2579 register reads, 60 meters
242160 grid intervals, 2517 register windows, 0 off-grid rows excluded

Validation rules
rule                level     count
------------------  --------  -----
duplicate_conflict  ingest        4
meter_exchange      interval      2
missing             interval    739
register_rollback   interval     96
spike               interval      6
stuck               interval    192
meter_exchange      window        2
register_rollback   window        1

Estimation methods
method                         quality  intervals
-----------------------------  -------  ---------
like_day_unscaled              E-U             11
linear_interpolation           E-U              2
register_constrained_like_day  E              924

edits: 941; truth manifest loaded: yes
wrote vee.duckdb
```

`meter-gap-filler report --db vee.duckdb` (after the same rule and method tables as above):

```text
Register windows
status     windows  tied to register
---------  -------  ----------------
estimated       63                63
ok            2453              2453
rollback         1                 0

Estimation accuracy against hidden truth (mean absolute error, Wh per interval)
gap size       gaps  intervals  like-day + register  linear interp.
-------------  ----  ---------  -------------------  --------------
short (1-2)      20         32                  7.0            38.3
medium (3-16)    20        170                 17.0            34.3
long (17-96)     10        537                 11.0           133.2

Planted faults against detections
fault                              planted  detected
---------------------------------  -------  --------
spike                                    6         6
spike flags that were not planted        0         0
meter_exchange                           2         2
register_rollback                        1         1
stuck                                    1         1
duplicate_conflict                       4         4
```

`meter-gap-filler bill --db vee.duckdb --cycle 2026-10-20:2026-11-19 --limit 3`:

```text
cycle 2026-10-20 to 2026-11-19: 60 meters
meter  intervals  total kWh  on-peak kWh  max kW  % estimated
-----  ---------  ---------  -----------  ------  -----------
M001        2980   3163.622      839.204  10.928         0.00
M002        2980    763.937      156.785   2.952         0.27
M003        2980    740.470      149.593   2.800         0.00
... 57 more meters stored in the billing table
```

The like-day column is the register-constrained estimate. The linear column interpolates between the nearest trusted neighbours of each gap. Two-interval gaps are split by the profile, and the three unbracketed gaps are included in these numbers, so the short and medium rows are not zero. A single missing interval in a bracketed window is recovered exactly.

## Design decisions

- **The register is a hard constraint, not a hint.** Every bracketed repair solves for the residual against the register in integer Wh with non-negative values, and tests assert that each repaired window sums to its register delta exactly. The cost is that a wrong register read corrupts the repair, so a negative residual is reported as `register_conflict` and left unestimated instead of being forced.
- **Windows pair reads of the same serial only.** A meter exchange produces a removal read on the old serial and an install read on the new one, so the exchange day splits into two windows that each tie to their own register. A fall in the register on one serial is a rollback, which leaves the window unbracketed. Pairing by serial also stops an exchange from looking like a rollback.
- **The profile uses actual values only.** The like-day profile takes the last four actual values of the same wall-clock interval and day type, so one estimate never feeds another and re-running gives the same answer. Where any interval in a window has no history the whole window falls back to uniform weights. The weights are integers (sum x 12 / count), so the allocation involves no floating point.
- **Unbracketed gaps are labelled, not forced.** With no register on both sides there is nothing to tie to, so these intervals get quality `E-U` and an unscaled estimate. Billing counts them as estimated.
- **Spike and stuck rules need corroboration.** A spike must clear median + 8 x MAD for its own meter, interval-of-day and day type, and a 2 kWh floor, so a quiet meter's small jump is not flagged. A zero run counts as stuck only if the register advanced over the windows it touches, which keeps a vacant premises from being rewritten.
- **DuckDB holds the outputs, and the pipeline is pure Python and NumPy.** Validation and estimation run on arrays per meter, then the tables are written once. Billing and reports are SQL over those tables. The cost is that `run` holds a full drop in memory, which is fine at this scale (about 242,000 intervals) but would need chunking by meter for a much larger head-end.

## Testing

```bash
.venv/bin/pytest -q
```

67 tests cover the calendar, largest-remainder allocation, ingest, window construction, each validation and estimation rule on hand-built drops, the billing known answers, idempotence, the CLI and recovery of every planted fault in the seed-3 drop against hidden truth. Lint and format use `ruff` with the settings in `pyproject.toml`.

## Project layout

```text
src/meter_gap_filler/
  calendar.py    DST-aware interval grid in America/Chicago
  ingest.py      interval and register CSV parsing, duplicate handling
  windows.py     register windows between reads of one serial
  validate.py    spike, stuck, exchange and flag bits
  estimate.py    like-day profile, largest remainder, unbracketed estimates
  baseline.py    linear interpolation, for comparison only
  pipeline.py    per-meter VEE and the whole-drop run
  audit.py       edit log rows
  store.py       DuckDB tables, hidden-truth loading, export
  billing.py     billing determinants
  report.py      text reports
  synth.py       seeded generator with planted faults
  cli.py         synth, run, bill, report, export
tests/           pytest suite
.github/workflows/ci.yml
```

## License

MIT
