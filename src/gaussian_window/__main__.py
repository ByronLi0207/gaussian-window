"""Score normal models or summarize measured parts from a CSV file."""

import argparse
import csv
import io
import math
import re
import shutil
import sys
import tempfile
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from datetime import datetime
from decimal import Decimal, InvalidOperation, localcontext
from functools import partial
from hashlib import file_digest
from itertools import combinations
from pathlib import Path
from typing import TextIO

from ._inspection import _StandardizedEndpointError, inspection_moments, inspection_quality
from ._measurement_report import (
    CSV_FIELDS,
    DEFAULT_OBSERVED_PERCENTILES,
    HANDOFF_HEADERS,
    PPM_FIELDS,
    PREDICTION_FIELDS,
    RECHECK_FIELDS,
    RECHECK_HEADERS,
    REPORT_HEADERS,
    STABILITY,
    STABILITY_VALUES,
    TRACE_KEYS,
    Prediction,
    ReportRow,
    is_iso_week,
    observed_fields,
    summarize_group,
    write_observed_report,
    write_recheck,
    write_report,
)

_REQUIRED = ("lower", "upper", "loc", "scale")
_OUTPUT = ("mean", "variance", "log_mass")
_QUALITY = ("yield_pct", "below_ppm", "above_ppm")
_BOUNDS = ("lower", "upper")
_COORDINATES = ("lower", "upper", "loc")
_GAP_REL_TOL = 1e-8
_GROUPED = re.compile(r"[+-]?[1-9][0-9]{0,2}(?:,[0-9]{3})+(?:\.[0-9]*)?(?:[eE][+-]?[0-9]+)?")
_SPACE_GROUPED = re.compile(
    r"[+-]?[0-9]{1,3}(?:[ \u00a0\u2009\u202f][0-9]{3})+(?:[.,][0-9]*)?(?:[eE][+-]?[0-9]+)?"
)
_DECIMAL_COMMA = re.compile(
    r"[+-]?(?:[0-9]+|[1-9][0-9]{0,2}(?P<space>[ \u00a0\u202f])[0-9]{3}"
    r"(?:(?P=space)[0-9]{3})*)(?:,[0-9]+)?(?:[eE][+-]?[0-9]+)?"
)
_DECIMAL_COMMA_TRANSLATION = str.maketrans(",", ".", " \u00a0\u202f")
_INFINITIES = {"inf", "+inf", "-inf", "infinity", "+infinity", "-infinity"}
_LIMIT_HEADERS = (
    ("lower", "lsl", "lower limit", "lower_limit", "lowerlimit"),
    ("upper", "usl", "upper limit", "upper_limit", "upperlimit"),
)
_TOLERANCE_HEADERS = (
    ("nominal", "nominal value", "nominal_value", "target"),
    ("lowtol", "low tol", "low_tol", "lower tol", "lower tol.", "lower tolerance"),
    ("hightol", "high tol", "high_tol", "upper tol", "upper tol.", "upper tolerance"),
)


class _UnreadableNumber(ValueError):
    """A blank, non-numeric, or non-finite cell."""


def _records(source: TextIO, *, delimiter: str = ",") -> Iterator[tuple[int, list[str]]]:
    physical_line = ""

    def track_lines() -> Iterator[str]:
        nonlocal physical_line
        for line in source:
            physical_line = line
            yield line

    reader = csv.reader(track_lines(), delimiter=delimiter, strict=True)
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
        raise _UnreadableNumber(f"{location}: missing value. Enter a number.")
    if _SPACE_GROUPED.fullmatch(cell):
        raise ValueError(
            f"{location}: Remove spaces used as thousands separators and use a decimal point, "
            "as in 1234.56."
        )
    bad_grouping = "," in cell and not _GROUPED.fullmatch(cell)
    grouping_error = (
        f"{location}: Use a decimal point, as in 0.125. For thousands separators, "
        "start with one to three digits and no leading zero. "
        "Use groups of three digits after each comma."
    )
    try:
        value = float(cell.replace(",", ""))
    except ValueError as exc:
        message = (
            grouping_error
            if bad_grouping
            else (f"{location}: expected a number. Enter a numeric value.")
        )
        raise _UnreadableNumber(message) from exc
    if bad_grouping:
        raise ValueError(grouping_error)
    if math.isinf(value):
        if cell.casefold() not in _INFINITIES:
            raise ValueError(f"{location}: number is too large. Use larger measurement units.")
        if allow_infinity:
            return value
    if not math.isfinite(value):
        raise _UnreadableNumber(
            f"{location}: expected a finite number. Enter a finite numeric value."
        )
    return value


def _check_row(row: list[str], header: list[str], line: int, *, delimiter: str = ",") -> None:
    if len(row) < len(header):
        missing_name = header[len(row)].strip()
        column = repr(missing_name) if missing_name else str(len(row) + 1)
        raise ValueError(
            f"line {line}, column {column}: missing field. Match the number of fields in the header."
        )
    if len(row) > len(header):
        separators = "commas" if delimiter == "," else "semicolons"
        raise ValueError(
            f"line {line}, column {len(header) + 1}: unexpected field. "
            f"Match the number of fields in the header and quote fields containing {separators}."
        )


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
        _check_row(row, header, line)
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


@contextmanager
def _export_records(
    path: Path, *, delimiter: str = ","
) -> Iterator[tuple[int, list[str], Iterator[tuple[int, list[str]]]]]:
    try:
        with path.open(encoding="utf-8-sig", newline="") as source:
            records = _records(source, delimiter=delimiter)
            line, header = next(records, (1, []))
            header = [name.strip() for name in header]

            def checked_rows() -> Iterator[tuple[int, list[str]]]:
                for row_line, row in records:
                    _check_row(row, header, row_line, delimiter=delimiter)
                    yield row_line, row

            yield line, header, checked_rows()
    except UnicodeDecodeError as exc:
        raise ValueError(f"{path}: Save the input as UTF-8.") from exc
    except ValueError as exc:
        raise ValueError(f"{path}: {exc}") from exc


def _export_columns(header: list[str], line: int, names: list[str]) -> list[int]:
    indices: dict[str, int] = {}
    for index, name in enumerate(header):
        if not name:
            continue
        normalized = name.casefold()
        if normalized in indices:
            raise ValueError(
                f"line {line}, column {name!r}: duplicate header. Give each column a unique name."
            )
        indices[normalized] = index
    columns = []
    for name in names:
        normalized = name.strip().casefold()
        if normalized not in indices:
            raise ValueError(
                f"line {line}, column {name!r}: missing required column. "
                "Add the header or select an existing header."
            )
        columns.append(indices[normalized])
    if len(set(columns)) != len(columns):
        raise ValueError(f"line {line}, column {', '.join(names)!r}: select distinct headers.")
    return columns


def _group_key(row: list[str], line: int, header: list[str], columns: list[int]) -> tuple[str, ...]:
    for column in columns:
        if not row[column].strip():
            raise ValueError(f"line {line}, column {header[column]!r}: enter a key value.")
    return tuple(row[column] for column in columns)


def _decimal_value(cell: str, line: int, column: str) -> Decimal:
    value = _number(cell, line, column, allow_infinity=False)
    try:
        exact = Decimal(cell.strip().replace(",", ""))
    except InvalidOperation:
        raise ValueError(
            f"line {line}, column {column!r}: number is outside the supported decimal range. "
            "Use an exponent closer to zero."
        ) from None
    if value == 0 and exact != 0:
        raise ValueError(
            f"line {line}, column {column!r}: number is too small. Use smaller measurement units."
        )
    return exact


def _decimal_comma_value(cell: str, line: int, column: str, *, count_unusable: bool) -> Decimal:
    cell = cell.strip()
    if cell and not _DECIMAL_COMMA.fullmatch(cell):
        if count_unusable and not any(character.isdecimal() for character in cell):
            # Count text markers without relaxing the format rules for numeric cells.
            return _decimal_value(cell, line, column)
        raise ValueError(
            f"line {line}, column {column!r}: use a decimal comma, as in 1234,56. "
            "Use spaces to separate groups of three digits in the integer part."
        )
    return _decimal_value(cell.translate(_DECIMAL_COMMA_TRANSLATION), line, column)


def _week(cell: str, line: int, column: str, *, day_first: bool) -> str:
    cell = cell.strip()
    try:
        day = datetime.fromisoformat(cell).date()
    except ValueError:
        slash_date = "%d/%m/%Y" if day_first else "%m/%d/%Y"
        for pattern in (slash_date, "%Y/%m/%d"):
            for time in ("", " %H:%M", " %H:%M:%S"):
                try:
                    day = datetime.strptime(cell, pattern + time).date()
                except ValueError:
                    continue
                year, week, _ = day.isocalendar()
                return f"{year:04d}-W{week:02d}"
        slash_label = "DD/MM/YYYY" if day_first else "MM/DD/YYYY"
        raise ValueError(
            f"line {line}, column {column!r}: invalid date. "
            f"Use an ISO date or timestamp, {slash_label}, or YYYY/MM/DD."
        ) from None
    year, week, _ = day.isocalendar()
    return f"{year:04d}-W{week:02d}"


def _iso_week(value: str) -> str:
    if is_iso_week(value):
        return value
    raise argparse.ArgumentTypeError(
        f"{value!r}: use a valid ISO week in YYYY-Www form, like 2026-W49."
    )


def _observed_limit(value: str, *, decimal_comma_csv: bool) -> Decimal:
    if decimal_comma_csv and "," in value:
        raise argparse.ArgumentTypeError(
            "use a decimal point and omit thousands separators with --decimal-comma-csv."
        )
    try:
        return _decimal_value(value, 1, "threshold")
    except ValueError:
        raise argparse.ArgumentTypeError(
            "enter a finite numeric threshold in the same unit as the readings."
        ) from None


def _percentile(value: str) -> int:
    if re.fullmatch(r"[0-9]{1,3}", value) and 1 <= int(value) <= 100:
        return int(value)
    raise argparse.ArgumentTypeError("enter a whole percentile between 1 and 100.")


def _limit_columns(
    header: list[str], line: int, overrides: tuple[str | None, str | None]
) -> list[str]:
    names = {name.casefold(): name for name in header}

    def matches(role: str, *aliases: str) -> list[str]:
        if role in names:
            return [names[role]]
        return [names[alias] for alias in aliases if alias in names]

    direct = [
        [override] if override is not None else matches(*role)
        for role, override in zip(_LIMIT_HEADERS, overrides, strict=True)
    ]
    tolerances = [matches(*role) for role in _TOLERANCE_HEADERS]
    if any(override is not None for override in overrides):
        # Use the exact-header diagnostic if a direct limit is missing.
        choices = [found or [role[0]] for found, role in zip(direct, _LIMIT_HEADERS, strict=True)]
    elif all(role[0] in names for role in _LIMIT_HEADERS):
        choices = direct
    elif all(role[0] in names for role in _TOLERANCE_HEADERS):
        choices = tolerances
    elif all(direct) and all(tolerances):
        found_names = ", ".join(name for found in (*direct, *tolerances) for name in found)
        raise ValueError(
            f"line {line}, column {found_names!r}: multiple specification layouts match. "
            "Select the limit headers with --lower-column and --upper-column, "
            "or keep only the columns for the intended layout."
        )
    else:
        choices = direct if all(direct) else tolerances
    if not all(choices):
        roles, candidates = (
            (_TOLERANCE_HEADERS, tolerances)
            if any(tolerances) and not any(direct)
            else (_LIMIT_HEADERS, direct)
        )
        missing = ", ".join(
            role[0] for role, found in zip(roles, candidates, strict=True) if not found
        )
        raise ValueError(
            f"line {line}, column {missing!r}: missing specification columns. "
            "Add the missing header or headers to complete a set of lower and upper limits "
            "or Nominal, LowTol and HighTol."
        )
    for found in choices:
        if len(found) > 1:
            raise ValueError(
                f"line {line}, column {', '.join(found)!r}: ambiguous specification headers. "
                "Keep only one header for each limit or tolerance."
            )
    return [found[0] for found in choices]


def _spec_limits(
    row: list[str],
    line: int,
    header: list[str],
    columns: list[int],
    *,
    parse_value: Callable[[str, int, str], Decimal] = _decimal_value,
) -> tuple[Decimal, Decimal]:
    low, high, *extra = (parse_value(row[index], line, header[index]) for index in columns)
    if extra:
        nominal, low_tol, high_tol = low, high, extra[0]
        if high_tol < 0:
            raise ValueError(
                f"line {line}, column {header[columns[2]]!r}: enter a nonnegative upper tolerance."
            )
        nonzero = [value for value in (nominal, low_tol, high_tol) if value]
        # Retain tolerances smaller than the nominal's last representable float step.
        with localcontext() as context:
            highest = max((value.adjusted() for value in nonzero), default=0)
            lowest = min((int(value.as_tuple().exponent) for value in nonzero), default=0)
            context.prec = max(context.prec, highest - lowest + 2)
            low = nominal - low_tol.copy_abs()
            high = nominal + high_tol
        if low >= high:
            raise ValueError(
                f"line {line}, column {header[columns[2]]!r}: "
                "enter a nonzero lower or upper tolerance."
            )
        for limit, index, side in zip((low, high), columns[1:], ("lower", "upper"), strict=True):
            rounded = float(limit)
            location = f"line {line}, column {header[index]!r}"
            if math.isinf(rounded):
                raise ValueError(
                    f"{location}: derived {side} limit is too large. Use larger measurement units."
                )
            if not rounded and limit:
                raise ValueError(
                    f"{location}: derived {side} limit is too small. Use smaller measurement units."
                )
    elif low >= high:
        raise ValueError(
            f"line {line}, column {header[columns[1]]!r}: "
            f"enter a value greater than {header[columns[0]]!r}."
        )
    return low, high


def _limit_note(path: Path, names: Iterable[str]) -> str:
    return f"Limit columns in {path.name}: {', '.join(names)}."


def _read_specs(
    path: Path,
    spec_keys: list[str],
    overrides: tuple[str | None, str | None],
    notes: list[str],
) -> dict[tuple[str, ...], tuple[Decimal, Decimal]]:
    specs = {}
    with _export_records(path) as (line, header, rows):
        names = _limit_columns(header, line, overrides)
        columns = _export_columns(header, line, [*spec_keys, *names])
        key_columns, limit_columns = columns[: len(spec_keys)], columns[len(spec_keys) :]
        requested = tuple(
            name.strip().casefold() if name is not None else role[0]
            for name, role in zip(overrides, _LIMIT_HEADERS, strict=True)
        )
        if tuple(header[index].casefold() for index in limit_columns) != requested:
            notes.append(_limit_note(path, (header[index] for index in limit_columns)))
        key_label = ", ".join(header[index] for index in key_columns)
        for row_line, row in rows:
            key = _group_key(row, row_line, header, key_columns)
            if key in specs:
                raise ValueError(
                    f"line {row_line}, column {key_label!r}: duplicate specification key {key!r}. "
                    "Keep one specification row per key."
                )
            specs[key] = _spec_limits(row, row_line, header, limit_columns)
        if not specs:
            raise ValueError(f"line {line}, column {key_label!r}: add at least one specification.")
    return specs


def _stability(value: str, line: int, column: str) -> str:
    label = STABILITY_VALUES.get(" ".join(value.casefold().split()))
    if label is None:
        raise ValueError(
            f"line {line}, column {column!r}: enter Confirmed, Out of control, or Pending."
        )
    return label


def _read_spc(
    path: Path, group_by: list[str], week: str, groups: Iterable[tuple[str, ...]]
) -> tuple[dict[tuple[str, ...], str], list[str]]:
    groups_by_trimmed_key: dict[tuple[str, ...], list[tuple[str, ...]]] = defaultdict(list)
    for _, *parts in groups:
        groups_by_trimmed_key[tuple(part.strip() for part in parts)].append(tuple(parts))
    statuses: dict[tuple[str, ...], str] = {}
    seen: set[tuple[str, ...]] = set()
    warnings = []
    with _export_records(path) as (line, header, rows):
        *key_columns, status_column = _export_columns(header, line, [*group_by, "Status"])
        key_label = ", ".join(header[index] for index in key_columns)
        for row_line, row in rows:
            key = _group_key(row, row_line, header, key_columns)
            trimmed = tuple(part.strip() for part in key)
            if trimmed in seen:
                raise ValueError(
                    f"line {row_line}, column {key_label!r}: duplicate SPC group key {trimmed!r}. "
                    "Keep one status row per group. Surrounding spaces do not distinguish keys."
                )
            seen.add(trimmed)
            status = _stability(row[status_column], row_line, header[status_column])
            matches = groups_by_trimmed_key.get(trimmed, [])
            if key in matches:
                statuses[key] = status
            elif len(matches) == 1:
                statuses[matches[0]] = status
            else:
                reason = (
                    "matches multiple readings groups" if matches else "matches no readings group"
                )
                warnings.append(
                    f"line {row_line}, columns {key_label!r}: SPC group {key!r} with status "
                    f"{status!r} {reason} in {week}. Check these values against the readings CSVs."
                )
    return statuses, warnings


def _recheck_columns(
    args: argparse.Namespace,
    header: list[str],
    line: int,
    key_columns: list[int],
    value_column: int,
    date_column: int | None,
    reading_heading: str,
) -> tuple[tuple[str, ...], list[int]]:
    group_headings = [name.strip() for name in args.group_by]
    traces = _export_columns(header, line, list(args.trace_columns or TRACE_KEYS))
    labels = (
        tuple(header[index] for index in traces) if args.trace_columns is not None else TRACE_KEYS
    )
    reserved = RECHECK_HEADERS | {reading_heading.casefold()}
    extra_keys = []
    trace_columns = []
    for label, index in zip(labels, traces, strict=True):
        if index in (value_column, date_column):
            raise ValueError(
                f"line {line}, column {header[index]!r}: {label} identifies the part. "
                "Use a different header for the reading or date."
            )
        if label.casefold() in reserved:
            raise ValueError(
                f"line {line}, column {label!r}: reserved recheck header. "
                "Choose a different --trace-columns header or rename this input column."
            )
        if index in key_columns:
            if args.trace_columns is not None:
                group_headings[key_columns.index(index)] = label
        else:
            extra_keys.append(label)
            trace_columns.append(index)
    timestamp, _, *limits_and_side = RECHECK_FIELDS
    return ("Week", *group_headings, *extra_keys, timestamp, reading_heading, *limits_and_side), (
        trace_columns
    )


def _write_raw_report(
    args: argparse.Namespace,
    readings: list[Path],
    spec_keys: list[str],
    overrides: tuple[str | None, str | None],
    output: Path,
    warn: Callable[[str], None],
    *,
    observed_limits: tuple[Decimal | None, Decimal | None] | None,
) -> str:
    notes: list[str] = []
    percentiles = args.percentiles or DEFAULT_OBSERVED_PERCENTILES
    reserved_fields = REPORT_HEADERS
    if observed_limits is not None:
        lower, upper = observed_limits
        fields = observed_fields(
            percentiles,
            below=lower is not None,
            above=upper is not None,
            count_unusable=args.count_unusable,
        )
        reserved_fields = frozenset(name.casefold() for name in fields)
    inline = args.specs is None and observed_limits is None
    specs = _read_specs(args.specs, spec_keys, overrides, notes) if args.specs is not None else {}
    groups: dict[tuple[str, ...], tuple[tuple[Decimal, Decimal], list[Decimal]]] = {}
    observed_groups: dict[tuple[str, ...], list[Decimal]] = defaultdict(list)
    unusable_counts: dict[tuple[str, ...], int] = defaultdict(int)
    rechecks: list[tuple[object, ...]] = []
    count = 0
    skipped = 0
    first_skipped: tuple[Path, str] | None = None
    summary_keys: tuple[str, ...] = ()
    recheck_header: tuple[str, ...] = ()
    first_header = (1, args.date_column or args.value_column)
    delimiter = ";" if args.decimal_comma_csv else ","
    parse_value = (
        partial(_decimal_comma_value, count_unusable=args.count_unusable)
        if args.decimal_comma_csv
        else _decimal_value
    )
    with_recheck = args.recheck or args.handoff
    with_stability = args.spc_status is not None or args.handoff
    reading = args.value_column.strip()
    reading_heading = f"Reading ({reading})"
    for path in readings:
        with _export_records(path, delimiter=delimiter) as (line, header, rows):
            selected = [*args.group_by, args.value_column]
            if args.date_column is not None:
                selected.append(args.date_column)
            limit_names = _limit_columns(header, line, overrides) if inline else []
            indices = _export_columns(header, line, [*selected, *limit_names])
            limit_columns = indices[len(selected) :]
            if inline:
                notes.append(_limit_note(path, (header[index] for index in limit_columns)))
            nkeys = len(args.group_by)
            key_columns, value_column = indices[:nkeys], indices[nkeys]
            date_column = indices[nkeys + 1] if args.date_column is not None else None
            keys = tuple(header[index] for index in key_columns)
            if path == readings[0]:
                summary_keys = ("Week", *keys) if date_column is not None else keys
                empty_column = (
                    date_column if args.week and date_column is not None else value_column
                )
                first_header = (line, header[empty_column])
            reserved = reserved_fields
            if date_column is not None:
                reserved = reserved | {"week"}
            if with_stability:
                reserved = reserved | {STABILITY.casefold()}
            if args.handoff:
                reserved = reserved | HANDOFF_HEADERS
            trace_columns: list[int] = []
            if with_recheck:
                recheck_fields, trace_columns = _recheck_columns(
                    args, header, line, key_columns, value_column, date_column, reading_heading
                )
                if path == readings[0]:
                    recheck_header = recheck_fields
                recheck_reserved = RECHECK_HEADERS | {reading_heading.casefold()}
                reserved = recheck_reserved if args.recheck else reserved | recheck_reserved
            for key_name in keys:
                if key_name.casefold() in reserved:
                    raise ValueError(
                        f"line {line}, column {key_name!r}: reserved report header. "
                        "Rename this group column in the input."
                    )
            by_name = {header[index].casefold(): index for index in key_columns}
            spec_columns = [by_name[name.strip().casefold()] for name in spec_keys]
            spec_label = ", ".join(header[index] for index in spec_columns)
            for row_line, row in rows:
                timestamp = row[date_column] if date_column is not None else ""
                week = ""
                if args.week is not None and date_column is not None:
                    week = _week(timestamp, row_line, header[date_column], day_first=args.day_first)
                    if week != args.week:
                        continue
                try:
                    value = parse_value(row[value_column], row_line, header[value_column])
                except _UnreadableNumber as exc:
                    if first_skipped is None:
                        first_skipped = path, str(exc)
                    skipped += 1
                    if not args.count_unusable:
                        continue
                    value = None
                if args.week is None and date_column is not None:
                    week = _week(timestamp, row_line, header[date_column], day_first=args.day_first)
                key = _group_key(row, row_line, header, key_columns)
                if week:
                    key = (week, *key)
                if value is None:
                    unusable_counts[key] += 1
                    continue
                count += 1
                if observed_limits is not None:
                    observed_groups[key].append(value)
                    continue
                spec_key = tuple(row[index] for index in spec_columns)
                if inline:
                    limits = _spec_limits(
                        row, row_line, header, limit_columns, parse_value=parse_value
                    )
                    if specs.setdefault(spec_key, limits) != limits:
                        raise ValueError(
                            f"line {row_line}, column {spec_label!r}: conflicting limits for "
                            f"specification key {spec_key!r}. Use the same limits per key "
                            "or include the drawing revision in --spec-key."
                        )
                elif spec_key not in specs:
                    raise ValueError(
                        f"line {row_line}, column {spec_label!r}: no specification for {spec_key!r}. "
                        "Add a matching row to the specification CSV or correct the key."
                    )
                low, high = specs[spec_key]
                if with_recheck and (value < low or value > high):
                    trace = _group_key(row, row_line, header, trace_columns)
                    side = "Below" if value < low else "Above"
                    rechecks.append((*key, *trace, timestamp, value, low, high, side))
                if not args.recheck:
                    if key not in groups:
                        groups[key] = specs[spec_key], []
                    groups[key][1].append(value)
    if skipped:
        noun = (
            "reading with a blank or non-numeric value"
            if skipped == 1
            else ("readings with blank or non-numeric values")
        )
        if args.count_unusable:
            notes.append(f"Counted {skipped} {noun} as unusable.")
        else:
            notes.append(f"Skipped {skipped} {noun}.")
    if count == 0 and not unusable_counts:
        if first_skipped is not None:
            first_path, diagnostic = first_skipped
            raise ValueError(f"{first_path}: {diagnostic} No usable readings. {notes[-1]}")
        line, column = first_header
        names = ", ".join(str(path) for path in readings)
        if args.week is not None:
            raise ValueError(
                f"{names}: line {line}, column {column!r}: no readings in {args.week}. "
                "Choose an ISO week covered by the input CSV."
            )
        raise ValueError(
            f"{names}: line {line}, column {column!r}: add at least one measurement row."
        )
    unit = args.unit.strip()
    sources = (
        tuple(path.name for path in readings),
        args.specs.name if args.specs is not None else None,
    )
    if observed_limits is not None:
        write_observed_report(
            output,
            summary_keys,
            observed_groups,
            unit,
            observed_limits,
            sources[0],
            notes,
            percentiles=percentiles,
            unusable=unusable_counts if args.count_unusable else None,
        )
        return "\n".join((f"Usable readings in report: {count}.", *notes))
    if args.recheck:
        conclusion = write_recheck(
            output,
            recheck_header,
            rechecks,
            count=count,
            unit=unit,
            week=args.week,
            source_files=sources,
            notes=notes,
        )
        return "\n".join((conclusion, *notes))
    statuses, spc_warnings = (
        _read_spc(args.spc_status, args.group_by, args.week, groups)
        if args.spc_status is not None
        else ({}, [])
    )
    reports = [
        summarize_group(
            key,
            unit,
            limits,
            values,
            stability=statuses.get(key[1:], "Pending") if with_stability else None,
        )
        for key, (limits, values) in groups.items()
    ]
    conclusion = write_report(
        output,
        summary_keys,
        reports,
        source_files=sources
        if inline or args.date_column is not None or len(readings) > 1
        else None,
        spc_file=args.spc_status.name if args.spc_status is not None else None,
        spc_warnings=spc_warnings,
        reading=reading if with_stability else None,
        recheck=(recheck_header, rechecks, count) if args.handoff else None,
        recheck_output=args.recheck_output,
        notes=notes,
    )
    for warning in spc_warnings:
        warn(f"{args.spc_status}: {warning}")
    return "\n".join((conclusion, *notes))


def _scored_row(key: tuple[str, ...], fields: dict[str, str], line: int) -> ReportRow:
    def number(name: str) -> Decimal:
        return _decimal_value(fields[name], line, name)

    unit = fields["Unit"].strip()
    if not unit:
        raise ValueError(f"line {line}, column 'Unit': enter the measurement unit.")
    count_names = ("Sample count", "Observed below", "Observed above")
    count, below, above = counts = tuple(number(name) for name in count_names)
    for name, value in zip(count_names, counts, strict=True):
        if value < 0 or value != value.to_integral_value():
            raise ValueError(f"line {line}, column {name!r}: enter a nonnegative whole count.")
    if count == 0 or below + above > count:
        raise ValueError(
            f"line {line}, column 'Sample count': enter a positive count "
            "at least as large as the total observed outside the limits."
        )
    if number("Observed total") != below + above:
        raise ValueError(
            f"line {line}, column 'Observed total': enter the sum of Observed below and Observed above."
        )
    prediction = None
    if any(fields.get(name, "").strip() for name in PREDICTION_FIELDS):
        below_ppm, above_ppm, total_ppm = rates = tuple(float(number(name)) for name in PPM_FIELDS)
        for name, ppm in zip(PPM_FIELDS, rates, strict=True):
            if not 0 <= ppm <= 1_000_000:
                raise ValueError(f"line {line}, column {name!r}: enter a rate from 0 to 1000000.")
        prediction = Prediction(below_ppm, above_ppm, total_ppm, number("Ppk"))
    return ReportRow(
        key,
        unit,
        number("Lower limit"),
        number("Upper limit"),
        int(count),
        number("Mean"),
        number("Sample SD") if fields.get("Sample SD", "").strip() else None,
        int(below),
        int(above),
        prediction,
        _stability(fields[STABILITY], line, STABILITY) if STABILITY in fields else None,
    )


def _scored_report(path: Path) -> tuple[tuple[str, ...], list[ReportRow]]:
    with _export_records(path) as (line, header, rows):
        (unit,) = _export_columns(header, line, ["Unit"])
        keys = tuple(header[:unit])
        if not keys:
            raise ValueError(f"line {line}, column 'Unit': put the group keys before Unit.")
        normalized = {name.casefold() for name in header}
        omitted = set()
        if "sample sd" not in normalized:
            omitted.add("Sample SD")
        if normalized.isdisjoint(name.casefold() for name in PREDICTION_FIELDS):
            omitted.update(PREDICTION_FIELDS)
        fields = [name for name in CSV_FIELDS if name not in omitted]
        if any(name.casefold() == STABILITY.casefold() for name in header[unit + 1 :]):
            fields.append(STABILITY)
        indices = _export_columns(header, line, [*keys, *fields])
        result = [
            _scored_row(
                _group_key(row, row_line, header, indices[:unit]),
                {name: row[index] for name, index in zip(fields, indices[unit:], strict=True)},
                row_line,
            )
            for row_line, row in rows
        ]
        if not result:
            raise ValueError(f"line {line}, column 'Unit': add at least one scored group.")
    return keys, result


def _warn_identical_readings(readings: list[Path], warn: Callable[[str], None]) -> None:
    by_digest: dict[bytes, Path] = {}
    for path in readings:
        if not path.is_file():
            continue
        with path.open("rb") as source:
            digest = file_digest(source, "sha256").digest()
        first = by_digest.setdefault(digest, path)
        if first != path:
            warn(
                f"{path} has identical contents to {first}. "
                "Both files count toward the results. Remove one from the command to count it once."
            )


def _measurement_command(args: argparse.Namespace) -> int:
    handoff_warnings: list[str] = []

    def warn(message: str) -> None:
        line = f"gaussian-window: warning: {message}"
        if args.handoff:
            handoff_warnings.append(line)
        else:
            print(line, file=sys.stderr)

    try:
        observed_limits: tuple[Decimal | None, Decimal | None] | None = None
        observed_flag = ""
        if args.observed_range is not None:
            observed_limits = args.observed_range
            observed_flag = "--observed-range"
        elif args.observed_below is not None:
            observed_limits = (args.observed_below, None)
            observed_flag = "--observed-below"
        elif args.observed_above is not None:
            observed_limits = (None, args.observed_above)
            observed_flag = "--observed-above"
        if args.percentiles is not None:
            if observed_limits is None:
                raise ValueError(
                    "Use --percentiles with --observed-above, --observed-below, or --observed-range."
                )
            if len(set(args.percentiles)) != len(args.percentiles):
                raise ValueError("Give each --percentiles value once.")
        if args.count_unusable and observed_limits is None:
            raise ValueError("Use --count-unusable with an observed report option.")
        if observed_limits is not None:
            for option in (
                "specs",
                "spec_key",
                "lower_column",
                "upper_column",
                "spc_status",
                "recheck",
                "handoff",
            ):
                if getattr(args, option):
                    flag = "--" + option.replace("_", "-")
                    raise ValueError(f"Use {observed_flag} without {flag}.")
        recheck_output = args.recheck_output
        if recheck_output is not None:
            if not args.handoff:
                raise ValueError("Use --recheck-output with --handoff.")
            if recheck_output.suffix.casefold() != ".csv":
                raise ValueError(f"{recheck_output}: use a .csv file name with --recheck-output.")
        if args.trace_columns is not None and not (args.recheck or args.handoff):
            raise ValueError("Use --trace-columns with --recheck. It also works with --handoff.")
        if args.handoff and args.recheck:
            raise ValueError(
                "Use --handoff to include rechecks with the summary, or use --recheck."
            )
        if args.spc_status is not None and args.recheck:
            raise ValueError("Use --spc-status with a group summary or --handoff.")
        raw_options = {
            "group-by": args.group_by,
            "value-column": args.value_column,
            "unit": args.unit,
        }
        output = args.output
        suffix = output.suffix.casefold() if output is not None else ""
        raw = (
            args.specs is not None
            or observed_limits is not None
            or args.decimal_comma_csv
            or any(raw_options.values())
            or args.spec_key is not None
            or args.date_column is not None
            or args.week is not None
            or args.recheck
            or args.readings
            or args.spc_status is not None
            or args.handoff
        )
        if args.date_column is None and (args.week is not None or args.recheck):
            flag = "--recheck" if args.recheck else "--week"
            raise ValueError(f"Use --date-column with {flag}.")
        if args.day_first and not args.date_column:
            raise ValueError("Use --date-column with --day-first.")
        if (args.handoff or args.spc_status is not None) and args.week is None:
            flag = "--handoff" if args.handoff else "--spc-status"
            raise ValueError(f"Use --week with {flag} to select the report week.")
        for flag, value in (
            ("--quality", args.quality),
            ("--details", args.details),
            ("--loc-column", args.loc_column),
            ("--scale-column", args.scale_column),
            ("--prefix", args.prefix is not None),
        ):
            if value:
                raise ValueError(f"Use {flag} without --specs or --output.")
        if output is None or suffix not in {".csv", ".md"}:
            raise ValueError("Use --output with a .csv or .md file name.")
        if args.handoff and suffix != ".md":
            raise ValueError("Use --output with a .md file name for --handoff.")
        readings = [args.csv_file, *(args.readings or [])]
        if len({path.resolve() for path in readings}) != len(readings):
            raise ValueError("List each readings CSV once to avoid counting readings twice.")
        inputs = [*readings, *(path for path in (args.specs, args.spc_status) if path is not None)]
        if any(output.resolve() == path.resolve() for path in inputs):
            raise ValueError(f"{output}: choose an output file different from the input files.")
        if recheck_output is not None:
            for destination in (output, recheck_output):
                if not destination.parent.is_dir():
                    raise ValueError(f"{destination}: choose an output in an existing folder.")
                if destination.exists():
                    if not destination.is_file():
                        raise ValueError(f"{destination}: choose a regular file for output.")
                    others = [*inputs, recheck_output] if destination == output else inputs
                    if any(path.exists() and destination.samefile(path) for path in others):
                        raise ValueError(
                            f"{destination}: choose an output file different from the input "
                            "files and the other output."
                        )
            if recheck_output.resolve() in {path.resolve() for path in (*inputs, output)}:
                raise ValueError(
                    f"{recheck_output}: choose a recheck CSV different from the input files "
                    "and the Markdown output."
                )
        if not raw:
            if suffix != ".md" or args.lower_column or args.upper_column:
                raise ValueError(
                    "Use --group-by and --value-column for raw scoring, "
                    "or --output with .md for a scored CSV."
                )
            keys, rows = _scored_report(args.csv_file)
            conclusion = write_report(output, keys, rows)
        else:
            if args.specs is not None:
                raw_options["spec-key"] = args.spec_key
            for flag, value in raw_options.items():
                if not value or (isinstance(value, str) and not value.strip()):
                    if flag == "unit" and args.specs is not None:
                        raise ValueError(
                            "--specs requires --unit. Add the unit shared by the readings in "
                            f"{args.csv_file} and limits in {args.specs}, for example --unit mm."
                        )
                    scope = "with --specs" if args.specs is not None else "for raw measurements"
                    raise ValueError(f"Use --{flag} {scope}.")
            spec_keys = (args.spec_key or args.group_by) if observed_limits is None else []
            group_columns = {name.strip().casefold() for name in args.group_by}
            if any(name.strip().casefold() not in group_columns for name in spec_keys):
                raise ValueError("Include every --spec-key header in --group-by.")
            if len({name.strip().casefold() for name in spec_keys}) != len(spec_keys):
                raise ValueError("Select distinct headers for --spec-key.")
            lower = args.lower_column or []
            upper = args.upper_column or []
            for name, options in (("lower", lower), ("upper", upper)):
                if len({option.strip().casefold() for option in options}) > 1:
                    raise ValueError(f"Choose one header for --{name}-column.")
            if len(readings) > 1:
                _warn_identical_readings(readings, warn)
            overrides = (lower[0] if lower else None, upper[0] if upper else None)
            conclusion = _write_raw_report(
                args, readings, spec_keys, overrides, output, warn, observed_limits=observed_limits
            )
    except (OSError, ValueError) as exc:
        for warning in handoff_warnings:
            print(warning, file=sys.stderr)
        print(f"gaussian-window: {exc}", file=sys.stderr)
        return 2
    summary = f"{conclusion}\nWrote {output}"
    if recheck_output is not None:
        summary += f"\nWrote {recheck_output}"
    try:
        print(summary, flush=True)
    except UnicodeEncodeError:
        encoding = sys.stdout.encoding or "ascii"
        print(summary.encode(encoding, errors="backslashreplace").decode(encoding), flush=True)
    for warning in handoff_warnings:
        print(warning, file=sys.stderr)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="gaussian-window",
        description=(
            "Write a scored CSV to standard output. Use --quality, a column mapping or "
            "--prefix to show yield and tail PPM. Raw measurement reports can use inline limits "
            "or a separate --specs CSV. Use --observed-above for empirical percentiles and "
            "counts above a single threshold."
        ),
        epilog="To save the results, run gaussian-window input.csv > scored.csv",
    )
    parser.add_argument(
        "csv_file",
        type=Path,
        help=(
            "CSV with lower and upper limits, plus the process mean (loc) "
            "and standard deviation (scale) estimated before screening, "
            "or a raw measurement CSV"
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
    parser.add_argument(
        "--specs", type=Path, metavar="CSV", help="separate specification table for raw data"
    )
    parser.add_argument(
        "--readings",
        type=Path,
        action="append",
        metavar="CSV",
        help="add another raw export with the same mapped columns (repeatable)",
    )
    parser.add_argument(
        "--decimal-comma-csv",
        action="store_true",
        help="read raw measurement files with semicolon separators and decimal commas",
    )
    parser.add_argument(
        "--spc-status",
        type=Path,
        metavar="CSV",
        help=(
            "review decisions for --week, keyed by --group-by headers plus Status. "
            "Confirmed means the process is stable and a normal distribution fits the readings."
        ),
    )
    parser.add_argument(
        "--group-by", nargs="+", metavar="HEADER", help="measurement headers that identify a group"
    )
    parser.add_argument(
        "--spec-key",
        nargs="+",
        metavar="HEADER",
        help="group headers that identify a specification (defaults to --group-by for inline limits)",
    )
    parser.add_argument("--value-column", metavar="HEADER", help="header for the measured values")
    parser.add_argument("--date-column", metavar="HEADER", help="group the dates by ISO week")
    parser.add_argument(
        "--day-first",
        action="store_true",
        help="read day-first dates such as 30/11/2026 in --date-column",
    )
    parser.add_argument(
        "--week", type=_iso_week, metavar="YYYY-Www", help="include only this ISO week"
    )
    observed = parser.add_mutually_exclusive_group()
    observed.add_argument(
        "--observed-above",
        action="append",
        metavar="LIMIT",
        help="report P50, P90, and the observed share above LIMIT by group",
    )
    observed.add_argument(
        "--observed-below",
        action="append",
        metavar="LIMIT",
        help="report P50, P90, and the observed share below LIMIT by group",
    )
    observed.add_argument(
        "--observed-range",
        action="append",
        metavar="LOWER:UPPER",
        help="report percentiles and both tails by group, as in --observed-range=-60:300",
    )
    parser.add_argument(
        "--percentiles",
        nargs="+",
        action="extend",
        type=_percentile,
        metavar="P",
        help="choose whole percentiles from 1 to 100 for an observed report (default: 50 90)",
    )
    parser.add_argument(
        "--count-unusable",
        action="store_true",
        help="include unusable measurement counts by group in an observed report",
    )
    parser.add_argument(
        "--recheck",
        action="store_true",
        help="list out-of-spec readings for recheck instead of ranking groups",
    )
    parser.add_argument(
        "--handoff",
        action="store_true",
        help="write the group summary and rechecks for --week together in one .md file",
    )
    parser.add_argument(
        "--recheck-output",
        type=Path,
        metavar="CSV",
        help="with --handoff, put the recheck list in a separate CSV for Excel",
    )
    parser.add_argument(
        "--trace-columns",
        nargs="+",
        metavar="HEADER",
        help="one or more identifiers for --recheck or --handoff (default: Shift WorkOrder SerialNo)",
    )
    parser.add_argument(
        "--unit",
        help=(
            "measurement unit shared by the values and limits (required with --specs). "
            "Also required for inline limits and observed reports."
        ),
    )
    parser.add_argument(
        "--output", type=Path, metavar="FILE", help="write the measurement report to .csv or .md"
    )
    args = parser.parse_args()
    for option in ("observed_above", "observed_below"):
        values = getattr(args, option)
        if values is None:
            continue
        try:
            limits = [
                _observed_limit(value, decimal_comma_csv=args.decimal_comma_csv) for value in values
            ]
        except argparse.ArgumentTypeError as exc:
            parser.error(f"argument --{option.replace('_', '-')}: {exc}")
        setattr(args, option, limits[-1])
    if args.observed_range is not None:
        if len(args.observed_range) != 1:
            parser.error("argument --observed-range: give one LOWER:UPPER range.")
        endpoints = args.observed_range[0].split(":")
        if len(endpoints) != 2:
            parser.error(
                "argument --observed-range: use LOWER:UPPER, as in --observed-range=-60:300."
            )
        try:
            lower, upper = (
                _observed_limit(value, decimal_comma_csv=args.decimal_comma_csv)
                for value in endpoints
            )
        except argparse.ArgumentTypeError as exc:
            parser.error(f"argument --observed-range: {exc}")
        if lower >= upper:
            parser.error("argument --observed-range: LOWER must be less than UPPER.")
        args.observed_range = lower, upper
    if (
        args.recheck
        or args.handoff
        or args.decimal_comma_csv
        or args.day_first
        or args.count_unusable
        or any(
            getattr(args, option) is not None
            for option in (
                "specs",
                "group_by",
                "spec_key",
                "value_column",
                "date_column",
                "week",
                "observed_above",
                "observed_below",
                "observed_range",
                "percentiles",
                "trace_columns",
                "unit",
                "output",
                "readings",
                "spc_status",
                "recheck_output",
            )
        )
    ):
        return _measurement_command(args)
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
