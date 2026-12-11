"""Write reports from inspection and other measurement exports."""

import csv
import re
from bisect import bisect_left, bisect_right
from collections.abc import Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from os.path import relpath
from pathlib import Path
from shutil import copy2
from statistics import mean, stdev
from tempfile import NamedTemporaryFile, TemporaryDirectory
from typing import IO

from ._inspection import _tail_ppm

PPM_FIELDS = ("Predicted below (PPM)", "Predicted above (PPM)", "Predicted total (PPM)")
PREDICTION_FIELDS = (*PPM_FIELDS, "Ppk")
_RANKING_CAUTION = (
    "Predicted PPM and Ppk are point estimates. "
    "Rankings based on few readings per group are unreliable."
)
STABILITY = "Stability"
STABILITY_VALUES = {label.casefold(): label for label in ("Confirmed", "Out of control", "Pending")}
CSV_FIELDS = (
    "Unit",
    "Lower limit",
    "Upper limit",
    "Sample count",
    "Mean",
    "Sample SD",
    "Observed below",
    "Observed above",
    "Observed total",
    *PREDICTION_FIELDS,
)
_SHORT_HEADINGS = {
    "Lower limit": "LSL",
    "Upper limit": "USL",
    "Observed out of spec (below, above)": "Observed",
}
_MARKDOWN_FIELDS = (*_SHORT_HEADINGS, "Predicted total (PPM)", "Ppk")
REPORT_HEADERS = frozenset(name.casefold() for name in (*CSV_FIELDS, *_MARKDOWN_FIELDS))
_HANDOFF_OBSERVED = "Outside / checked (below, above)"
_HANDOFF_STATUS = "SPC review"
HANDOFF_HEADERS = frozenset(name.casefold() for name in (_HANDOFF_OBSERVED, _HANDOFF_STATUS))
TRACE_KEYS = ("Shift", "WorkOrder", "SerialNo")
RECHECK_FIELDS = ("Timestamp", "Reading", "Lower limit", "Upper limit", "Outside limit")
RECHECK_HEADERS = frozenset(name.casefold() for name in ("Week", *RECHECK_FIELDS, "Unit"))
DEFAULT_OBSERVED_PERCENTILES = (50, 90)
_MARKDOWN_ESCAPES = str.maketrans(
    {character: f"&#{ord(character)};" for character in "&<>\\|`*_[]"} | {"\n": " ", "\r": " "}
)


def is_iso_week(value: str) -> bool:
    if not re.fullmatch(r"[0-9]{4}-W[0-9]{2}", value):
        return False
    try:
        date.fromisocalendar(int(value[:4]), int(value[-2:]), 1)
    except ValueError:
        return False
    return True


def observed_fields(
    percentiles: Sequence[int], *, below: bool, above: bool, count_unusable: bool
) -> tuple[str, ...]:
    thresholds = ("Lower threshold", "Upper threshold") if below and above else ("Threshold",)
    sides = ("Below", "Above") if below and above else ("Below" if below else "Above",)
    return (
        "Unit",
        *thresholds,
        "Sample count",
        *(("Unusable count",) if count_unusable else ()),
        *(f"P{p}" for p in percentiles),
        *(field for side in sides for field in (f"{side} threshold", f"{side} threshold (%)")),
    )


@dataclass(frozen=True)
class Prediction:
    below_ppm: float
    above_ppm: float
    total_ppm: float
    ppk: Decimal

    @property
    def dominant_side(self) -> str | None:
        # Use CSV precision so the direction survives export and reimport.
        if _digits(self.below_ppm) == _digits(self.above_ppm):
            return None
        return "below" if self.below_ppm > self.above_ppm else "above"


def _digits(value: Decimal | float | None) -> str | None:
    """Write twelve significant digits, enough to recompute the report."""
    return None if value is None else format(value, ".12g")


@dataclass(frozen=True)
class ReportRow:
    key: tuple[str, ...]
    unit: str
    lower: Decimal
    upper: Decimal
    count: int
    mean: Decimal
    sample_sd: Decimal | None
    below: int
    above: int
    prediction: Prediction | None
    stability: str | None = None

    def _csv_mean(self) -> str:
        gaps = [abs(self.mean - self.lower), abs(self.upper - self.mean)]
        if not all(gaps):
            return str(self.mean)
        if self.sample_sd:
            gaps.append(self.sample_sd)
        # Preserve the scale of the reported PPM when a large offset hides the mean's small gaps.
        precision = max(12, self.mean.adjusted() - min(gaps).adjusted() + 6)
        return format(self.mean, f".{precision}g")

    def csv_cells(self) -> list[object]:
        model = self.prediction
        return [
            self.unit,
            self.lower,
            self.upper,
            self.count,
            self._csv_mean(),
            _digits(self.sample_sd),
            self.below,
            self.above,
            self.below + self.above,
            _digits(model.below_ppm) if model else None,
            _digits(model.above_ppm) if model else None,
            _digits(model.total_ppm) if model else None,
            _digits(model.ppk) if model else None,
        ]

    def markdown_cells(self, *, show_unit: bool, handoff: bool) -> tuple[object, ...]:
        model = self.prediction if not handoff or self.stability == "Confirmed" else None
        missing = "—" if handoff else ""
        return (
            *((self.unit,) if show_unit else ()),
            self.lower,
            self.upper,
            f"{self.below + self.above}/{self.count} ({self.below}, {self.above})",
            f"{model.total_ppm:.6g} ({model.dominant_side or 'equal tails'})" if model else missing,
            f"{model.ppk:.3g}" if model else missing,
        )


def summarize_group(
    key: tuple[str, ...],
    unit: str,
    limits: tuple[Decimal, Decimal],
    values: list[Decimal],
    *,
    stability: str | None = None,
) -> ReportRow:
    lower, upper = limits
    center = mean(values)
    sd = stdev(values) if len(values) > 1 else None
    prediction = None
    if sd:
        lower_distance = (center - lower) / sd
        upper_distance = (upper - center) / sd
        below_ppm = _tail_ppm(float(lower_distance))
        above_ppm = _tail_ppm(float(upper_distance))
        prediction = Prediction(
            below_ppm,
            above_ppm,
            min(below_ppm + above_ppm, 1_000_000),
            min(lower_distance, upper_distance) / 3,
        )
    return ReportRow(
        key,
        unit,
        lower,
        upper,
        len(values),
        center,
        sd,
        sum(value < lower for value in values),
        sum(value > upper for value in values),
        prediction,
        stability,
    )


def _markdown_row(cells: tuple[object, ...]) -> str:
    return "| " + " | ".join(str(cell).translate(_MARKDOWN_ESCAPES) for cell in cells) + " |\n"


def _write_table(
    destination: IO[str], header: tuple[str, ...], rows: Iterator[tuple[object, ...]]
) -> None:
    destination.write(_markdown_row(header))
    destination.write(_markdown_row(("---",) * len(header)))
    destination.writelines(_markdown_row(row) for row in rows)


def _source_note(
    source_files: tuple[tuple[str, ...], str | None], *, inline_limits: bool = True
) -> str:
    readings, specs = source_files
    names = ", ".join(name.translate(_MARKDOWN_ESCAPES) for name in readings)
    if specs is None:
        label = "Readings and limits" if inline_limits else "Readings"
        return f"{label} from {names}.\n"
    return f"Readings from {names}. Limits from {specs.translate(_MARKDOWN_ESCAPES)}.\n"


def _markdown_report(
    destination: IO[str],
    keys: tuple[str, ...],
    rows: list[ReportRow],
    *,
    source_files: tuple[tuple[str, ...], str | None] | None,
    spc_file: str | None = None,
    spc_warnings: Sequence[str] = (),
    reading: str | None = None,
    handoff: bool = False,
    notes: Sequence[str] = (),
) -> None:
    first_column = 0
    if keys[0] == "Week":
        week = rows[0].key[0]
        if is_iso_week(week) and all(row.key[0] == week for row in rows):
            destination.write(f"ISO week {week}.\n\n")
            first_column = 1
    keys = keys[first_column:]
    units = {row.unit for row in rows}
    show_unit = len(units) > 1
    key_names = {key.casefold() for key in keys}
    show_stability = rows[0].stability is not None
    if handoff:
        headings = [
            "Lower limit",
            "Upper limit",
            _HANDOFF_OBSERVED,
            "Predicted total (PPM)",
            "Ppk",
            _HANDOFF_STATUS,
        ]
    else:
        headings = []
        for name in _MARKDOWN_FIELDS:
            short = _SHORT_HEADINGS.get(name, name)
            headings.append(name if short.casefold() in key_names else short)
        if show_stability:
            headings.append(STABILITY)
    header = (*keys, *(("Unit",) if show_unit else ()), *headings)
    if not show_unit:
        unit = rows[0].unit.translate(_MARKDOWN_ESCAPES)
        destination.write(
            f"Readings and limits in {unit}.\n" if reading else f"Limits in {unit}.\n"
        )
    if reading:
        destination.write(f"Measurement column: {reading.translate(_MARKDOWN_ESCAPES)}.\n")
    if source_files is not None:
        destination.write(_source_note(source_files))
    for note in notes:
        destination.write(note.translate(_MARKDOWN_ESCAPES) + "\n")
    if source_files is not None or show_stability:
        destination.write(
            "Predicted PPM assumes a normal distribution for each group, fitted using its "
            "sample mean and sample standard deviation.\n"
        )
    if spc_file is not None:
        name = spc_file.translate(_MARKDOWN_ESCAPES)
        destination.write(f"SPC status from {name}.\n")
        if spc_warnings:
            destination.write("\n")
            for warning in spc_warnings:
                destination.write(f"- {name}: {warning.translate(_MARKDOWN_ESCAPES)}\n")
            destination.write("\n")
    if handoff:
        destination.write(
            "Mark a group Confirmed after checking that the process is stable and the normal "
            "distribution fits the readings. Missing decisions are Pending. "
            "A dash means the group lacks confirmation or enough variation for a prediction.\n"
            "Groups with a higher share of readings outside the limits appear first.\n\n"
            "## Group summary\n\n"
        )
    elif show_stability:
        destination.write(
            "Stability comes from an external control-chart review. Missing decisions are Pending. "
            "Use PPM and Ppk for capability only after stability and normal fit are confirmed.\n"
        )
    if not handoff:
        destination.write("Observed shows out-of-spec count / sample count (below, above).\n\n")
        if rows[0].prediction is not None:
            destination.write(f"{_RANKING_CAUTION}\n\n")
    _write_table(
        destination,
        header,
        (
            (
                *row.key[first_column:],
                *row.markdown_cells(show_unit=show_unit, handoff=handoff),
                *((row.stability,) if show_stability else ()),
            )
            for row in rows
        ),
    )


def _csv_report(destination: IO[str], keys: tuple[str, ...], rows: list[ReportRow]) -> None:
    omitted = set()
    if not any(row.sample_sd is not None for row in rows):
        omitted.add("Sample SD")
    if not any(row.prediction is not None for row in rows):
        omitted.update(PREDICTION_FIELDS)
    columns = [index for index, name in enumerate(CSV_FIELDS) if name not in omitted]
    stability = (STABILITY,) if rows[0].stability is not None else ()
    writer = csv.writer(destination)
    writer.writerow([*keys, *(CSV_FIELDS[index] for index in columns), *stability])
    for row in rows:
        cells = row.csv_cells()
        writer.writerow(
            [
                *row.key,
                *(cells[index] for index in columns),
                *((row.stability,) if stability else ()),
            ]
        )


@contextmanager
def _report_destinations(
    output: Path, recheck_output: Path | None = None
) -> Iterator[list[IO[str]]]:
    outputs = (output,) if recheck_output is None else (output, recheck_output)
    temporary_paths = []
    destinations: list[IO[str]] = []
    with ExitStack() as cleanup:
        with ExitStack() as files:
            for path in outputs:
                destination = files.enter_context(
                    NamedTemporaryFile(
                        mode="w",
                        encoding="utf-8" if path.suffix.casefold() == ".md" else "utf-8-sig",
                        newline="",
                        dir=path.parent,
                        delete=False,
                    )
                )
                temporary = Path(destination.name)
                cleanup.callback(temporary.unlink, missing_ok=True)
                temporary_paths.append(temporary)
                destinations.append(destination.file)
            yield destinations
        report = temporary_paths[0]
        if recheck_output is None:
            report.replace(output)
            return

        # Both files are complete. Restore the previous list if publishing the report fails.
        backup = None
        if recheck_output.is_symlink() or recheck_output.exists():
            directory = cleanup.enter_context(TemporaryDirectory(dir=recheck_output.parent))
            backup = Path(directory) / recheck_output.name
            copy2(recheck_output, backup, follow_symlinks=False)
        temporary_paths[1].replace(recheck_output)
        try:
            report.replace(output)
        except OSError:
            if backup is None:
                recheck_output.unlink(missing_ok=True)
            else:
                backup.replace(recheck_output)
            raise


def _recheck_conclusion(rows: list[tuple[object, ...]], count: int, week: str | None) -> str:
    below = sum(row[-1] == "Below" for row in rows)
    above = len(rows) - below
    scope = f" in {week}" if week is not None else ""
    return f"{len(rows)} of {count} readings outside limits ({below} below, {above} above){scope}."


def _write_recheck_csv(
    destination: IO[str], header: tuple[str, ...], rows: list[tuple[object, ...]], unit: str
) -> None:
    writer = csv.writer(destination)
    writer.writerow((*header, "Unit"))
    writer.writerows((*row, unit) for row in rows)


def write_recheck(
    output: Path,
    header: tuple[str, ...],
    rows: list[tuple[object, ...]],
    *,
    count: int,
    unit: str,
    week: str | None,
    source_files: tuple[tuple[str, ...], str | None],
    notes: Sequence[str] = (),
) -> str:
    conclusion = _recheck_conclusion(rows, count, week)
    with _report_destinations(output) as (destination,):
        if output.suffix.casefold() == ".md":
            first_column = 1 if week is not None else 0
            destination.write(
                f"{conclusion}\n\nReadings and limits in {unit.translate(_MARKDOWN_ESCAPES)}.\n\n"
            )
            destination.write(_source_note(source_files))
            for note in notes:
                destination.write(note.translate(_MARKDOWN_ESCAPES) + "\n")
            destination.write("\n")
            _write_table(destination, header[first_column:], (row[first_column:] for row in rows))
        else:
            _write_recheck_csv(destination, header, rows, unit)
    return conclusion


def write_observed_report(
    output: Path,
    keys: tuple[str, ...],
    groups: Mapping[tuple[str, ...], list[Decimal]],
    unit: str,
    limits: tuple[Decimal | None, Decimal | None],
    reading_files: tuple[str, ...],
    notes: Sequence[str],
    *,
    percentiles: Sequence[int],
    unusable: Mapping[tuple[str, ...], int] | None,
) -> None:
    lower, upper = limits
    thresholds = tuple(limit for limit in limits if limit is not None)
    unusable_counts = unusable or {}

    def rows() -> Iterator[tuple[object, ...]]:
        for key in sorted(groups.keys() | unusable_counts.keys()):
            ordered = sorted(groups.get(key, []))
            count = len(ordered)
            # The zero-based nearest-rank index is ceil(p * count / 100) - 1.
            ranks = (ordered[(p * count - 1) // 100] if count else "" for p in percentiles)
            outside = (
                bisect_left(ordered, lower) if lower is not None else None,
                count - bisect_right(ordered, upper) if upper is not None else None,
            )
            tails: list[int | str] = []
            for misses in outside:
                if misses is not None:
                    tails.append(misses)
                    tails.append(f"{Decimal(misses * 100) / count:.2f}" if count else "")
            yield (
                *key,
                unit,
                *thresholds,
                count,
                *((unusable_counts.get(key, 0),) if unusable is not None else ()),
                *ranks,
                *tails,
            )

    header = (
        *keys,
        *observed_fields(
            percentiles,
            below=lower is not None,
            above=upper is not None,
            count_unusable=unusable is not None,
        ),
    )
    with _report_destinations(output) as (destination,):
        if output.suffix.casefold() == ".md":
            destination.write(_source_note((reading_files, None), inline_limits=False))
            if lower is not None and upper is not None:
                destination.write(
                    "Percentiles use nearest rank. Each percentage is the share of usable readings "
                    "strictly below the lower threshold or strictly above the upper threshold.\n"
                )
            else:
                side = "below" if lower is not None else "above"
                destination.write(
                    "Percentiles use nearest rank. The percentage is the share of usable readings "
                    f"strictly {side} the threshold.\n"
                )
            if unusable is not None:
                destination.write(
                    "Groups with no usable readings have blank percentiles and percentages.\n"
                )
            for note in notes:
                destination.write(note.translate(_MARKDOWN_ESCAPES) + "\n")
            destination.write("\n")
            _write_table(destination, header, rows())
        else:
            writer = csv.writer(destination)
            writer.writerow(header)
            writer.writerows(rows())


def write_report(
    output: Path,
    keys: tuple[str, ...],
    rows: list[ReportRow],
    *,
    source_files: tuple[tuple[str, ...], str | None] | None = None,
    spc_file: str | None = None,
    spc_warnings: Sequence[str] = (),
    reading: str | None = None,
    recheck: tuple[tuple[str, ...], list[tuple[object, ...]], int] | None = None,
    recheck_output: Path | None = None,
    notes: Sequence[str] = (),
) -> str:
    if recheck is None:
        rows.sort(key=lambda row: row.prediction.total_ppm if row.prediction else -1, reverse=True)
        conclusion = _report_conclusion(rows[0])
    else:
        rows.sort(key=lambda row: (row.below + row.above) / row.count, reverse=True)
        _, readings, count = recheck
        conclusion = _recheck_conclusion(readings, count, None)
    with _report_destinations(output, recheck_output) as (destination, *companions):
        if output.suffix.casefold() == ".md":
            _markdown_report(
                destination,
                keys,
                rows,
                source_files=source_files,
                spc_file=spc_file,
                spc_warnings=spc_warnings,
                reading=reading,
                handoff=recheck is not None,
                notes=notes,
            )
            if recheck is not None:
                header, readings, _ = recheck
                destination.write(f"\n## Readings to recheck\n\n{conclusion}\n\n")
                if recheck_output is None:
                    _write_table(destination, header[1:], (row[1:] for row in readings))
                else:
                    # Publishing replaces the file entry, even if it is a symlink.
                    recheck_destination = recheck_output.parent.resolve() / recheck_output.name
                    try:
                        recheck_path = Path(relpath(recheck_destination, output.parent.resolve()))
                    except ValueError:
                        # Windows cannot form a relative path across drives.
                        recheck_path = recheck_destination
                    reference = recheck_path.as_posix().translate(_MARKDOWN_ESCAPES)
                    destination.write(f"Recheck list: {reference}.\n")
                    _write_recheck_csv(companions[0], header, readings, rows[0].unit)
        else:
            _csv_report(destination, keys, rows)
    return conclusion


def _report_conclusion(first: ReportRow) -> str:
    model = first.prediction
    if model is None:
        return "No group has enough variation for a normal prediction."
    dominant_side = model.dominant_side
    if dominant_side == "below":
        side = "mostly below the lower limit"
    elif dominant_side == "above":
        side = "mostly above the upper limit"
    else:
        side = "equal predicted tails"
    label = " / ".join(" ".join(value.split()) for value in first.key)
    conclusion = f"Highest predicted total: {label}, {model.total_ppm:.6g} PPM ({side})."
    if first.stability is not None:
        conclusion += f" Stability: {first.stability}."
    return f"{conclusion}\n{_RANKING_CAUTION}"
