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
from decimal import Decimal
from itertools import combinations
from pathlib import Path
from typing import TextIO

from ._inspection import _StandardizedEndpointError, inspection_moments, inspection_quality

_REQUIRED = ("lower", "upper", "loc", "scale")
_OUTPUT = ("mean", "variance", "log_mass")
_QUALITY = ("yield_pct", "below_ppm", "above_ppm")
_BOUNDS = ("lower", "upper")
_COORDINATES = ("lower", "upper", "loc")
_GAP_REL_TOL = 1e-8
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
    header: list[str], line: int, mappings: dict[str, list[str]], output_names: tuple[str, ...]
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
    roles_by_column: dict[str, str] = {}
    for role, names in mappings.items():
        name = names[0] if names else role
        column = name.strip().casefold()
        for other in names[1:]:
            if other.strip().casefold() != column:
                raise ValueError(
                    f"line {line}, column {name!r}: --{role}-column received conflicting headers "
                    f"{name!r} and {other!r}. Choose one header for --{role}-column."
                )
        if column not in indices:
            raise ValueError(
                f"line {line}, column {name!r}: missing required column. "
                "Supply the limits, mean and standard deviation in one CSV row per process model. "
                f"Add that header to the model CSV or use --{role}-column with an existing header."
            )
        if column in roles_by_column:
            previous = roles_by_column[column]
            label = header[indices[column]].strip()
            raise ValueError(
                f"line {line}, column {label!r}: --{previous}-column and --{role}-column "
                "select the same column. Use a different header for each role."
            )
        roles_by_column[column] = role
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


def _center_limits(
    values: tuple[float, float, float],
    cells: dict[str, str],
    labels: dict[str, str],
    line: int,
) -> tuple[tuple[float, float, float], Decimal | None]:
    # Use the original float path when endpoint rounding is small relative to every gap.
    close_pairs = [
        (i, j)
        for i, j in combinations(range(3), 2)
        if math.isfinite(values[i])
        and math.isfinite(values[j])
        and abs(values[j] - values[i])
        <= max(math.ulp(values[i]), math.ulp(values[j])) / _GAP_REL_TOL
    ]
    if not close_pairs:
        return values, None
    exact = [
        Decimal(cells[role].replace(",", "")) if value else Decimal.from_float(value)
        for role, value in zip(_COORDINATES, values, strict=True)
    ]
    if all(
        math.isclose(values[j] - values[i], float(exact[j] - exact[i]), rel_tol=_GAP_REL_TOL)
        for i, j in close_pairs
    ):
        return values, None

    # Center at the middle coordinate so both adjacent gaps survive conversion to float.
    origin = sorted(exact)[1]
    shifted = []
    for role, value in zip(_COORDINATES, exact, strict=True):
        offset = float(value - origin)
        if value.is_finite() and not math.isfinite(offset):
            raise ValueError(
                f"line {line}, column {labels[role]!r}: recentered value is out of range. "
                "Use larger measurement units for the limits, mean and standard deviation."
            )
        shifted.append(offset)
    return (shifted[0], shifted[1], shifted[2]), origin


def _process(
    source: TextIO,
    destination: TextIO,
    mappings: dict[str, list[str]],
    *,
    prefix: str,
    quality: bool,
    details: bool,
) -> None:
    records = _records(source)
    line, header = next(records, (1, []))
    fields = (_QUALITY if quality else ()) + (_OUTPUT if details else ())
    output_names = tuple(prefix + field for field in fields)
    indices = _columns(header, line, mappings, output_names)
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
        cells = {role: row[index] for role, index in indices.items()}
        lower, upper, loc, scale = (
            _number(cells[role], line, labels[role], allow_infinity=role in _BOUNDS)
            for role in _REQUIRED
        )
        (lower, upper, loc), origin = _center_limits((lower, upper, loc), cells, labels, line)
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
        if details and origin is not None:
            mean, variance, log_mass = moments
            moments = float(origin + Decimal.from_float(mean)), variance, log_mass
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
            f"--{role}-column",
            action="append",
            metavar="HEADER",
            help=f"input header for {role} (default: {role})",
        )
    parser.add_argument(
        "--prefix",
        help=(
            "prefix the yield_pct, below_ppm and above_ppm headers. "
            "Add --details to include prefixed mean, variance and log_mass."
        ),
    )
    args = parser.parse_args()
    mappings = {role: getattr(args, f"{role}_column") or [] for role in _REQUIRED}
    quality = args.quality or args.details or args.prefix is not None or any(mappings.values())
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
                mappings,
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
