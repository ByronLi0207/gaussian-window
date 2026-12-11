"""Write ranked inspection reports and out-of-spec recheck lists."""

import csv
import re
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from pathlib import Path
from statistics import mean, stdev
from tempfile import NamedTemporaryFile
from typing import IO

from ._inspection import _tail_ppm

PPM_FIELDS = ("Predicted below (PPM)", "Predicted above (PPM)", "Predicted total (PPM)")
PREDICTION_FIELDS = (*PPM_FIELDS, "Ppk")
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
TRACE_KEYS = ("Shift", "WorkOrder", "SerialNo")
RECHECK_FIELDS = ("Timestamp", "Reading", "Lower limit", "Upper limit", "Outside limit")
RECHECK_HEADERS = frozenset(name.casefold() for name in ("Week", *RECHECK_FIELDS, "Unit"))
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

    def csv_cells(self) -> list[object]:
        model = self.prediction
        return [
            self.unit,
            self.lower,
            self.upper,
            self.count,
            _digits(self.mean),
            _digits(self.sample_sd),
            self.below,
            self.above,
            self.below + self.above,
            _digits(model.below_ppm) if model else None,
            _digits(model.above_ppm) if model else None,
            _digits(model.total_ppm) if model else None,
            _digits(model.ppk) if model else None,
        ]

    def markdown_cells(self, *, show_unit: bool) -> tuple[object, ...]:
        model = self.prediction
        return (
            *((self.unit,) if show_unit else ()),
            self.lower,
            self.upper,
            f"{self.below + self.above}/{self.count} ({self.below}, {self.above})",
            f"{model.total_ppm:.6g} ({model.dominant_side or 'equal tails'})" if model else "",
            f"{model.ppk:.3g}" if model else "",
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


def _source_note(source_files: tuple[tuple[str, ...], str]) -> str:
    readings, specs = source_files
    names = ", ".join(name.translate(_MARKDOWN_ESCAPES) for name in readings)
    return f"Readings from {names}. Limits from {specs.translate(_MARKDOWN_ESCAPES)}.\n"


def _markdown_report(
    destination: IO[str],
    keys: tuple[str, ...],
    rows: list[ReportRow],
    *,
    source_files: tuple[tuple[str, ...], str] | None,
    spc_file: str | None = None,
    spc_warnings: Sequence[str] = (),
    reading: str | None = None,
    handoff: bool = False,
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
    headings = []
    for name in _MARKDOWN_FIELDS:
        short = _SHORT_HEADINGS.get(name, name)
        headings.append(name if short.casefold() in key_names else short)
    show_stability = rows[0].stability is not None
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
    if show_stability:
        destination.write(
            "Stability comes from an external control-chart review. Missing decisions are Pending. "
            "Use PPM and Ppk for capability only after stability and normal fit are confirmed.\n"
        )
    destination.write("Observed shows out-of-spec count / sample count (below, above).\n\n")
    if handoff:
        destination.write("## Group summary\n\n")
    _write_table(
        destination,
        header,
        (
            (
                *row.key[first_column:],
                *row.markdown_cells(show_unit=show_unit),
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
def _report_destination(output: Path) -> Iterator[IO[str]]:
    temporary_path = None
    try:
        with NamedTemporaryFile(
            mode="w",
            encoding="utf-8" if output.suffix.casefold() == ".md" else "utf-8-sig",
            newline="",
            dir=output.parent,
            delete=False,
        ) as destination:
            temporary_path = Path(destination.name)
            yield destination.file
        temporary_path.replace(output)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def _recheck_conclusion(rows: list[tuple[object, ...]], count: int, week: str | None) -> str:
    below = sum(row[-1] == "Below" for row in rows)
    above = len(rows) - below
    scope = f" in {week}" if week is not None else ""
    return f"{len(rows)} of {count} readings outside limits ({below} below, {above} above){scope}."


def write_recheck(
    output: Path,
    header: tuple[str, ...],
    rows: list[tuple[object, ...]],
    *,
    count: int,
    unit: str,
    week: str | None,
    source_files: tuple[tuple[str, ...], str],
) -> str:
    conclusion = _recheck_conclusion(rows, count, week)
    with _report_destination(output) as destination:
        if output.suffix.casefold() == ".md":
            first_column = 1 if week is not None else 0
            destination.write(
                f"{conclusion}\n\nReadings and limits in {unit.translate(_MARKDOWN_ESCAPES)}.\n\n"
            )
            destination.write(_source_note(source_files) + "\n")
            _write_table(destination, header[first_column:], (row[first_column:] for row in rows))
        else:
            writer = csv.writer(destination)
            writer.writerow((*header, "Unit"))
            writer.writerows((*row, unit) for row in rows)
    return conclusion


def write_report(
    output: Path,
    keys: tuple[str, ...],
    rows: list[ReportRow],
    *,
    source_files: tuple[tuple[str, ...], str] | None = None,
    spc_file: str | None = None,
    spc_warnings: Sequence[str] = (),
    reading: str | None = None,
    recheck: tuple[tuple[str, ...], list[tuple[object, ...]], int] | None = None,
) -> str:
    rows.sort(key=lambda row: row.prediction.total_ppm if row.prediction else -1, reverse=True)
    recheck_conclusion = ""
    with _report_destination(output) as destination:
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
            )
            if recheck is not None:
                header, readings, count = recheck
                recheck_conclusion = _recheck_conclusion(readings, count, None)
                destination.write(f"\n## Readings to recheck\n\n{recheck_conclusion}\n\n")
                _write_table(destination, header[1:], (row[1:] for row in readings))
        else:
            _csv_report(destination, keys, rows)

    conclusion = _report_conclusion(rows[0])
    return f"{conclusion}\n{recheck_conclusion}" if recheck_conclusion else conclusion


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
    return conclusion
