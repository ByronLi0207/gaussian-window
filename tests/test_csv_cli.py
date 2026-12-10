import csv
import io
import math
import subprocess
import sys
from pathlib import Path

import pytest


def run_csv(path: Path) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(
        [sys.executable, "-m", "gaussian_window", str(path)],
        capture_output=True,
        check=False,
    )


def test_csv_help_explains_how_to_save_standard_output():
    result = subprocess.run(
        [sys.executable, "-m", "gaussian_window", "--help"],
        capture_output=True,
        check=False,
        text=True,
    )

    assert result.returncode == 0
    help_text = " ".join(result.stdout.split())
    assert "standard output" in help_text
    assert "gaussian-window input.csv > scored.csv" in help_text


def test_csv_preserves_headers_fields_and_record_order(tmp_path):
    path = tmp_path / "input data.csv"
    path.write_bytes(
        "\ufeffNote, Upper ,SCALE,lower,Loc\r\n"
        "\r\n"
        '"first, café\r\nrecord","1,500","1,000","1,000","1,250"\r\n'
        "second,+inf,2,-inf,3\r\n".encode("utf-8")
    )

    result = run_csv(path)

    assert result.returncode == 0, result.stderr.decode("utf-8")
    assert result.stderr == b""
    header, first, second = csv.reader(io.StringIO(result.stdout.decode("utf-8"), newline=""))
    assert header == ["Note", " Upper ", "SCALE", "lower", "Loc", "mean", "variance", "log_mass"]
    assert first[:5] == ["first, café\r\nrecord", "1,500", "1,000", "1,000", "1,250"]
    assert second[:5] == ["second", "+inf", "2", "-inf", "3"]
    mass = math.erf(0.25 / math.sqrt(2))
    density = math.exp(-(0.25**2) / 2) / math.sqrt(2 * math.pi)
    assert list(map(float, first[5:])) == pytest.approx(
        [1250, 1000**2 * (1 - 0.5 * density / mass), math.log(mass)], rel=1e-12
    )
    assert list(map(float, second[5:])) == [3, 4, 0]


def test_csv_preserves_an_unnamed_export_index(tmp_path):
    path = tmp_path / "export.csv"
    path.write_bytes(b"\xef\xbb\xbf, Lower ,upper,LOC,scale\r\n42,-inf,inf,8,2\r\n")

    result = run_csv(path)

    assert result.returncode == 0, result.stderr.decode("utf-8")
    header, row = csv.reader(io.StringIO(result.stdout.decode("utf-8"), newline=""))
    assert header == ["", " Lower ", "upper", "LOC", "scale", "mean", "variance", "log_mass"]
    assert row[:5] == ["42", "-inf", "inf", "8", "2"]
    assert list(map(float, row[5:])) == [8, 4, 0]


@pytest.mark.parametrize(
    ("record", "column"),
    [
        pytest.param("-1,1,0,0", "scale", id="zero-scale"),
        pytest.param("-1,1,0,-2", "scale", id="negative-scale"),
        pytest.param("-1,1,0,inf", "scale", id="infinite-scale"),
        pytest.param('-1,1,0,"1,00"', "scale", id="invalid-grouping"),
        pytest.param("-1,1,nan,1", "loc", id="nan-location"),
        pytest.param("-1,1,-inf,1", "loc", id="infinite-location"),
        pytest.param("nan,1,0,1", "lower", id="nan-bound"),
        pytest.param("-1,1e999,0,1", "upper", id="overflowing-bound"),
        pytest.param("1,1,0,1", "upper", id="empty-window"),
        pytest.param("-1,1,0,", "scale", id="empty-cell"),
    ],
)
def test_csv_rejects_invalid_values_without_partial_output(tmp_path, record, column):
    path = tmp_path / "invalid.csv"
    path.write_text(f"lower,upper,loc,scale\n-1,1,0,1\n{record}\n", encoding="utf-8")

    assert_csv_error(run_csv(path), 3, column)


def test_csv_reports_missing_required_header(tmp_path):
    path = tmp_path / "missing-header.csv"
    path.write_text("\nlower,upper,loc\n-1,1,0\n", encoding="utf-8")

    assert_csv_error(run_csv(path), 2, "scale")


def test_csv_explains_a_conflict_with_an_output_header(tmp_path):
    path = tmp_path / "conflicting-header.csv"
    path.write_text("Lower,Upper,Loc,Scale,Mean\n-1,1,0,1,0\n", encoding="utf-8")

    result = run_csv(path)

    assert_csv_error(result, 1, "Mean")
    diagnostic = result.stderr.decode("utf-8")
    assert "The output uses 'mean'" in diagnostic
    assert "Rename or remove this input column." in diagnostic


def test_csv_reports_physical_start_line_for_a_missing_field(tmp_path):
    path = tmp_path / "missing-field.csv"
    path.write_text(
        'lower,upper,loc,note,scale\n\n-1,1,0,"first\nrecord",1\n\n-1,1,0,"missing\nscale"\n',
        encoding="utf-8",
    )

    assert_csv_error(run_csv(path), 6, "scale")


def test_csv_reports_the_position_of_a_missing_unnamed_field(tmp_path):
    path = tmp_path / "missing-field.csv"
    path.write_text("lower,upper,loc,scale,\n-inf,inf,0,1\n", encoding="utf-8")

    result = run_csv(path)

    assert result.returncode == 2
    assert result.stdout == b""
    assert "line 2, column 5: missing field" in result.stderr.decode("utf-8")


def test_csv_explains_how_to_fix_a_blank_required_value(tmp_path):
    path = tmp_path / "missing-scale.csv"
    path.write_text("lower,upper,loc,scale\n-1,1,0, \n", encoding="utf-8")

    result = run_csv(path)

    assert_csv_error(result, 2, "scale")
    assert "missing value" in result.stderr.decode("utf-8")
    assert "Enter a number" in result.stderr.decode("utf-8")


@pytest.mark.parametrize("record", ['""', '"  "', '"\r\n"'])
def test_csv_distinguishes_quoted_empty_fields_from_blank_lines(tmp_path, record):
    path = tmp_path / "short-record.csv"
    path.write_bytes(f"lot,lower,upper,loc,scale\r\n \t\r\n{record}\r\n".encode())

    assert_csv_error(run_csv(path), 3, "lower")


def test_csv_explains_how_to_close_an_unterminated_quote(tmp_path):
    path = tmp_path / "unterminated-quote.csv"
    path.write_text('lower,upper,loc,scale,note\n-1,1,0,1,"unfinished\n', encoding="utf-8")

    result = run_csv(path)

    assert_csv_error(result, 2, "CSV record")
    assert "Close the field with a double quote" in result.stderr.decode("utf-8")


def test_csv_prompts_to_quote_a_thousands_separator(tmp_path):
    path = tmp_path / "unquoted.csv"
    path.write_text("lower,upper,loc,scale\n0,1,000,500,10\n", encoding="utf-8")

    result = run_csv(path)
    assert result.returncode == 2
    assert result.stdout == b""
    (diagnostic,) = result.stderr.decode("utf-8").splitlines()
    assert "line 2, column 5" in diagnostic
    assert "Match the number of fields in the header" in diagnostic
    assert "quote fields containing commas" in diagnostic


def assert_csv_error(result: subprocess.CompletedProcess[bytes], line: int, column: str) -> None:
    assert result.returncode == 2
    assert result.stdout == b""
    (diagnostic,) = result.stderr.decode("utf-8").splitlines()
    assert f"line {line}, column '{column}'" in diagnostic


def test_csv_moments_match_high_precision_normal_identities(tmp_path):
    mp = pytest.importorskip("mpmath")
    cases = [
        (-2.125, 3.75, 1.2, 2.3),
        (40.0, 40.000001, 0.0, 1.0),
        (-4.0, 7.0, 1.0, 0.75),
        (40.0, 42.0, 0.0, 1.0),
        (1000.0, 1000.002, 0.0, 1.0),
        (40.0, math.inf, 0.0, 1.0),
        (-math.inf, -40.0, 0.0, 1.0),
        (-math.inf, 3.25, 2.0, 1.5),
        (-9.0, 10.0, 0.0, 1.0),
    ]
    path = tmp_path / "moments.csv"
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["lower", "upper", "loc", "scale"])
        writer.writerows(cases)

    result = run_csv(path)

    assert result.returncode == 0, result.stderr.decode("utf-8")
    rows = csv.DictReader(io.StringIO(result.stdout.decode("utf-8"), newline=""))
    with mp.workdps(100):
        for row, case in zip(rows, cases, strict=True):
            lower, upper, loc, scale = map(mp.mpf, case)
            a, b = (lower - loc) / scale, (upper - loc) / scale

            def tail(x):
                return mp.erfc(x / mp.sqrt(2)) / 2

            def density(x):
                return mp.exp(-(x**2) / 2) / mp.sqrt(2 * mp.pi)

            if a >= 0:
                mass = tail(a) - tail(b)
                log_mass = mp.log(mass)
            elif b <= 0:
                mass = tail(-b) - tail(-a)
                log_mass = mp.log(mass)
            else:
                removed_mass = tail(-a) + tail(b)
                mass = 1 - removed_mass
                log_mass = mp.log1p(-removed_mass)

            mean = (density(a) - density(b)) / mass
            a_density = a * density(a) if mp.isfinite(a) else 0
            b_density = b * density(b) if mp.isfinite(b) else 0
            variance = 1 + (a_density - b_density) / mass - mean**2
            assert float(row["mean"]) == pytest.approx(float(loc + scale * mean), rel=3e-11, abs=0)
            assert float(row["variance"]) == pytest.approx(
                float(scale**2 * variance), rel=3e-10, abs=0
            )
            assert float(row["log_mass"]) == pytest.approx(float(log_mass), rel=3e-12, abs=0)
