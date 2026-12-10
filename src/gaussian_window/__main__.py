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

from ._inspection import _StandardizedEndpointError, inspection_moments, inspection_quality

_REQUIRED = ("lower", "upper", "loc", "scale")
_OUTPUT = ("mean", "variance", "log_mass")
_QUALITY = ("yield_pct", "below_ppm", "above_ppm")
_BOUNDS = ("lower", "upper")
_GROUPED = re.compile(r"[+-]?[1-9][0-9]{0,2}(?:,[0-9]{3})+(?:\.[0-9]*)?(?:[eE][+-]?[0-9]+)?")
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


def _columns(
    header: list[str], line: int, input_names: dict[str, str], output_names: tuple[str, ...]
) -> dict[str, int]:
    indices: dict[str, int] = {}
    output = {name.strip().casefold(): name for name in output_names}
    for index, name in enumerate(header):
        column = name.strip().casefold()
        if not column:
            continue
        if column in indices:
            raise ValueError(
                f"line {line}, column {name!r}: duplicate column. Give each header a unique name."
            )
        if column in output:
            raise ValueError(
                f"line {line}, column {name!r}: The output uses {output[column]!r}. "
                "Rename or remove this input column. You can also choose a different --prefix. "
                "Pair --prefix with --details to include conditional statistics."
            )
        indices[column] = index
    mapped: dict[str, int] = {}
    for role, name in input_names.items():
        column = name.strip().casefold()
        if column not in indices:
            raise ValueError(
                f"line {line}, column {name!r}: missing required column. "
                f"Add that header or use --{role}-column with an existing header."
            )
        mapped[role] = indices[column]
    return mapped


def _number(cell: str, line: int, column: str, *, allow_infinity: bool) -> float:
    cell = cell.strip()
    location = f"line {line}, column {column!r}"
    if not cell:
        raise ValueError(f"{location}: missing value. Enter a number.")
    if "," in cell:
        if not _GROUPED.fullmatch(cell):
            raise ValueError(
                f"{location}: Use a decimal point, as in 0.125. For thousands separators, "
                "start with one to three digits and no leading zero. "
                "Use groups of three digits after each comma."
            )
        cell = cell.replace(",", "")
    try:
        value = float(cell)
    except ValueError as exc:
        raise ValueError(f"{location}: expected a number. Enter a numeric value.") from exc
    if allow_infinity and cell.casefold() in _INFINITIES:
        return value
    if not math.isfinite(value):
        raise ValueError(f"{location}: expected a finite number. Enter a finite numeric value.")
    return value


def _process(
    source: TextIO,
    destination: TextIO,
    input_names: dict[str, str],
    *,
    prefix: str,
    quality: bool,
    details: bool,
) -> None:
    records = _records(source)
    line, header = next(records, (1, []))
    fields = (_QUALITY if quality else ()) + (_OUTPUT if details else ())
    output_names = tuple(prefix + field for field in fields)
    indices = _columns(header, line, input_names, output_names)
    labels = {role: header[index].strip() for role, index in indices.items()}
    writer = csv.writer(destination)
    writer.writerow([*header, *output_names])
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
            _number(row[indices[role]], line, labels[role], allow_infinity=role in _BOUNDS)
            for role in _REQUIRED
        )
        if lower >= upper:
            raise ValueError(
                f"line {line}, column {labels['upper']!r}: "
                f"enter a value greater than {labels['lower']!r}."
            )
        if scale <= 0:
            raise ValueError(f"line {line}, column {labels['scale']!r}: enter a positive number.")
        try:
            moments = inspection_moments(lower, upper, loc, scale)
        except _StandardizedEndpointError as exc:
            raise ValueError(
                f"line {line}, column {labels[exc.column]!r}: {exc}. "
                "Check the limit, process mean and standard deviation."
            ) from exc
        if details and not math.isfinite(moments[1]):
            raise ValueError(
                f"line {line}, column {labels['scale']!r}: conditional variance overflows. "
                "Use larger measurement units for the limits, mean and standard deviation."
            )
        scores = inspection_quality(lower, upper, loc, scale, moments[2]) if quality else ()
        writer.writerow([*row, *scores, *(moments if details else ())])


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="gaussian-window",
        description=(
            "Write a scored CSV to standard output. Use --quality, a column mapping or "
            "--prefix to show yield and tail PPM."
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
    parser.add_argument("--quality", action="store_true", help="append yield and tail PPM columns")
    parser.add_argument(
        "--details",
        action="store_true",
        help="include conditional mean, variance and log mass in the quality report",
    )
    for role in _REQUIRED:
        parser.add_argument(
            f"--{role}-column", metavar="HEADER", help=f"input header for {role} (default: {role})"
        )
    parser.add_argument(
        "--prefix",
        help=(
            "prefix the yield_pct, below_ppm and above_ppm headers. "
            "Add --details to include prefixed mean, variance and log_mass."
        ),
    )
    args = parser.parse_args()
    mappings = {role: getattr(args, f"{role}_column") for role in _REQUIRED}
    input_names = {role: role if name is None else name for role, name in mappings.items()}
    quality = args.quality or args.details or args.prefix is not None
    quality = quality or any(name is not None for name in mappings.values())
    try:
        with (
            args.csv_file.open(encoding="utf-8-sig", newline="") as source,
            tempfile.SpooledTemporaryFile(max_size=1024 * 1024) as output,
            io.TextIOWrapper(output, encoding="utf-8", newline="") as destination,
        ):
            # Publish a complete CSV only after every row has been validated.
            _process(
                source,
                destination,
                input_names,
                prefix=args.prefix or "",
                quality=quality,
                details=args.details or not quality,
            )
            destination.flush()
            output.seek(0)
            shutil.copyfileobj(output, sys.stdout.buffer)
    except UnicodeDecodeError:
        print(f"gaussian-window: {args.csv_file}: Save the input as UTF-8.", file=sys.stderr)
        return 2
    except ValueError as exc:
        print(f"gaussian-window: {args.csv_file}: {exc}", file=sys.stderr)
        return 2
    except OSError as exc:
        print(f"gaussian-window: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
