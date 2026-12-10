"""Read normal models and inspection limits from a CSV file."""

import argparse
import csv
import io
import math
import re
import shutil
import sys
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import TextIO

from ._inspection import inspection_moments

_REQUIRED = ("lower", "upper", "loc", "scale")
_OUTPUT = ("mean", "variance", "log_mass")
_GROUPED = re.compile(r"[+-]?[0-9]{1,3}(?:,[0-9]{3})+(?:\.[0-9]*)?(?:[eE][+-]?[0-9]+)?")
_INFINITIES = {"inf", "+inf", "-inf", "infinity", "+infinity", "-infinity"}


def _records(source: TextIO) -> Iterator[tuple[int, list[str]]]:
    physical_line = ""

    def track_lines() -> Iterator[str]:
        nonlocal physical_line
        for line in source:
            physical_line = line
            yield line

    reader = csv.reader(track_lines(), strict=True)
    while True:
        line = reader.line_num + 1
        try:
            row = next(reader)
        except StopIteration:
            return
        except csv.Error as exc:
            explanation = str(exc)
            if explanation == "unexpected end of data":
                explanation = "unclosed quoted field. Close the field with a double quote."
            raise ValueError(f"line {line}, column 'CSV record': {explanation}") from exc
        # Keep quoted empty records available for field-count validation.
        if row and (len(row) > 1 or physical_line.strip()):
            yield line, row


def _columns(header: list[str], line: int) -> dict[str, int]:
    indices: dict[str, int] = {}
    for index, name in enumerate(header):
        column = name.strip().casefold()
        if not column:
            continue
        if column in indices:
            raise ValueError(f"line {line}, column {column!r}: duplicate column")
        if column in _OUTPUT:
            raise ValueError(
                f"line {line}, column {name!r}: The output uses {column!r}. "
                "Rename or remove this input column."
            )
        indices[column] = index
    for column in _REQUIRED:
        if column not in indices:
            raise ValueError(f"line {line}, column {column!r}: missing required column")
    return indices


def _number(cell: str, line: int, column: str) -> float:
    cell = cell.strip()
    location = f"line {line}, column {column!r}"
    if not cell:
        raise ValueError(f"{location}: missing value. Enter a number.")
    if "," in cell:
        if not _GROUPED.fullmatch(cell):
            raise ValueError(f"{location}: expected groups of three digits after each comma")
        cell = cell.replace(",", "")
    try:
        value = float(cell)
    except ValueError as exc:
        raise ValueError(f"{location}: expected a number") from exc
    if column in ("lower", "upper") and cell.casefold() in _INFINITIES:
        return value
    if not math.isfinite(value):
        raise ValueError(f"{location}: expected a finite number")
    return value


def _process(source: TextIO, destination: TextIO) -> None:
    records = _records(source)
    line, header = next(records, (1, []))
    indices = _columns(header, line)
    writer = csv.writer(destination)
    writer.writerow([*header, *_OUTPUT])
    for line, row in records:
        if len(row) < len(header):
            missing_name = header[len(row)].strip()
            column = repr(missing_name) if missing_name else str(len(row) + 1)
            raise ValueError(
                f"line {line}, column {column}: missing field. "
                "Match the number of fields in the header."
            )
        if len(row) > len(header):
            raise ValueError(
                f"line {line}, column {len(header) + 1}: unexpected field. "
                "Match the number of fields in the header and quote fields containing commas."
            )
        lower, upper, loc, scale = (
            _number(row[indices[column]], line, column) for column in _REQUIRED
        )
        if lower >= upper:
            raise ValueError(f"line {line}, column 'upper': must be greater than lower")
        if scale <= 0:
            raise ValueError(f"line {line}, column 'scale': must be positive")
        try:
            mean, variance, log_mass = inspection_moments(lower, upper, loc, scale)
        except ValueError as exc:
            raise ValueError(f"line {line}, {exc}") from exc
        if not math.isfinite(variance):
            raise ValueError(f"line {line}, column 'scale': conditional variance overflows")
        writer.writerow([*row, mean, variance, log_mass])


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="gaussian-window",
        description=(
            "Write a CSV to standard output with the mean and variance within the limits "
            "and the log probability of meeting them."
        ),
        epilog="To save the results, run gaussian-window input.csv > scored.csv",
    )
    parser.add_argument(
        "csv_file",
        type=Path,
        help=(
            "CSV with lower and upper limits, plus the process mean (loc) "
            "and standard deviation (scale) estimated before screening"
        ),
    )
    args = parser.parse_args()
    try:
        with (
            args.csv_file.open(encoding="utf-8-sig", newline="") as source,
            tempfile.SpooledTemporaryFile(max_size=1024 * 1024) as output,
            io.TextIOWrapper(output, encoding="utf-8", newline="") as destination,
        ):
            # Publish a complete CSV only after every row has been validated.
            _process(source, destination)
            destination.flush()
            output.seek(0)
            shutil.copyfileobj(output, sys.stdout.buffer)
    except UnicodeDecodeError:
        print("gaussian-window: input must be UTF-8", file=sys.stderr)
        return 2
    except (OSError, ValueError) as exc:
        print(f"gaussian-window: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
