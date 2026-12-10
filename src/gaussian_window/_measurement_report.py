"""Summarize unscreened measurements and write a ranked inspection report."""

import csv
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from statistics import mean, stdev
from tempfile import NamedTemporaryFile

from ._inspection import _tail_ppm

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
    "Predicted below (PPM)",
    "Predicted above (PPM)",
    "Predicted total (PPM)",
    "Ppk",
)
_MARKDOWN_FIELDS = (
    *CSV_FIELDS[:3],
    "Observed out of spec (below, above)",
    *CSV_FIELDS[9:],
)
REPORT_HEADERS = frozenset(name.casefold() for name in (*CSV_FIELDS, *_MARKDOWN_FIELDS))
_MARKDOWN_ESCAPES = str.maketrans(
    {character: f"&#{ord(character)};" for character in "&<>\\|`*_[]"} | {"\n": " ", "\r": " "}
)


@dataclass(frozen=True)
class Prediction:
    below_ppm: float
    above_ppm: float
    total_ppm: float
    ppk: Decimal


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

    def csv_cells(self) -> list[object]:
        model = self.prediction
        return [
            *self.key,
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

    def markdown_cells(self) -> tuple[object, ...]:
        model = self.prediction
        return (
            *self.key,
            self.unit,
            self.lower,
            self.upper,
            f"{self.below + self.above}/{self.count} ({self.below}, {self.above})",
            f"{model.below_ppm:.6g}" if model else "",
            f"{model.above_ppm:.6g}" if model else "",
            f"{model.total_ppm:.6g}" if model else "",
            f"{model.ppk:.3g}" if model else "",
        )


def summarize_group(
    key: tuple[str, ...],
    unit: str,
    limits: tuple[Decimal, Decimal],
    values: list[Decimal],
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
    )


def _markdown_row(cells: tuple[object, ...]) -> str:
    return "| " + " | ".join(str(cell).translate(_MARKDOWN_ESCAPES) for cell in cells) + " |\n"


def write_report(output: Path, keys: tuple[str, ...], rows: list[ReportRow]) -> str:
    rows.sort(key=lambda row: row.prediction.total_ppm if row.prediction else -1, reverse=True)
    markdown = output.suffix.casefold() == ".md"
    temporary_path = None
    try:
        with NamedTemporaryFile(
            mode="w",
            encoding="utf-8" if markdown else "utf-8-sig",
            newline="",
            dir=output.parent,
            delete=False,
        ) as destination:
            temporary_path = Path(destination.name)
            if markdown:
                header = (*keys, *_MARKDOWN_FIELDS)
                destination.write(_markdown_row(header))
                destination.write(_markdown_row(("---",) * len(header)))
                destination.writelines(_markdown_row(row.markdown_cells()) for row in rows)
            else:
                writer = csv.writer(destination)
                writer.writerow((*keys, *CSV_FIELDS))
                writer.writerows(row.csv_cells() for row in rows)
        temporary_path.replace(output)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)

    first = rows[0]
    model = first.prediction
    if model is None:
        return "No group has enough variation for a normal prediction."
    if model.below_ppm > model.above_ppm:
        side = "mostly below the lower limit"
    elif model.above_ppm > model.below_ppm:
        side = "mostly above the upper limit"
    else:
        side = "equal predicted tails"
    label = " / ".join(" ".join(value.split()) for value in first.key)
    return f"Highest predicted total: {label}, {model.total_ppm:.6g} PPM ({side})."
