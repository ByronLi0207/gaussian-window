import csv
import io
import json
import math
import shlex
import subprocess
import sys
from pathlib import Path

import pytest


def run_csv(path: Path, *options: str) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(
        [sys.executable, "-m", "gaussian_window", str(path), *options],
        capture_output=True,
        check=False,
    )


def test_readme_install_activates_venv_before_pip():
    repo = Path(__file__).resolve().parents[1]
    readme = (repo / "README.md").read_text(encoding="utf-8")
    install = readme.split("\n## Install\n", 1)[1]
    commands = install.split("```sh\n", 1)[1].split("\n```", 1)[0].splitlines()

    assert commands[:2] == ["python3 -m venv .venv", ". .venv/bin/activate"]
    assert commands[2].startswith("pip install git+")


def test_grid_frequency_example_converts_neso_records_with_python3(tmp_path):
    repo = Path(__file__).resolve().parents[1]
    case = (repo / "docs/case-grid-frequency.md").read_text(encoding="utf-8")
    commands = case.split("```sh\n", 1)[1].split("\n```", 1)[0]
    invocation = next(line for line in commands.splitlines() if line.endswith("> frequency.csv"))
    assert shlex.split(invocation)[0] == "python3"
    script = commands.split(f"{invocation}\n", 1)[1].split("\nPY\n", 1)[0]
    timestamp = "2021-01-01T00:00:00"
    payload = {"result": {"records": f"1,{timestamp},50.098\n"}}
    (tmp_path / "frequency.json").write_text(json.dumps(payload), encoding="utf-8")

    result = subprocess.run(
        [sys.executable, "-c", script], cwd=tmp_path, capture_output=True, check=True
    )

    rows = csv.reader(io.StringIO(result.stdout.decode("utf-8"), newline=""))
    assert [row for row in rows if row] == [
        ["record_id", "dtm", "f", "Day"],
        ["1", timestamp, "50.098", "2021-01-01"],
    ]


def test_readme_save_example_writes_quality_columns():
    repo = Path(__file__).resolve().parents[1]
    readme = (repo / "README.md").read_text(encoding="utf-8")
    row = next(line for line in readme.splitlines() if line.startswith("| [Save a scored CSV]"))
    command = row.split("`")[1].partition(" > ")[0]
    name, path, *options = shlex.split(command)
    assert name == "gaussian-window"

    result = run_csv(repo / path, *options)

    assert result.returncode == 0, result.stderr.decode("utf-8")
    header = next(csv.reader(io.StringIO(result.stdout.decode("utf-8"), newline="")))
    assert header[-3:] == ["yield_pct", "below_ppm", "above_ppm"]


def test_csv_help_explains_standard_output_and_prefixed_results():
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
    option_help = result.stdout.partition("\n  --prefix PREFIX")[2].partition("\n\n")[0]
    help_text = " ".join(option_help.split())
    assert "prefix the yield_pct, below_ppm and above_ppm headers" in help_text
    assert "Add --details to include prefixed mean, variance and log_mass" in help_text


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


@pytest.mark.parametrize("detail_options", [(), ("--details",)])
def test_quality_csv_maps_a_dirty_export_and_prefixes_all_results(tmp_path, detail_options):
    path = tmp_path / "quality export.csv"
    path.write_bytes(
        "\ufeff Lot , StdDev , lSl , Mean ,uSL,Note,YIELD_PCT\r\n"
        "\r\n"
        'QC-01,125,"1,125","1,250","1,500","first, café\r\nrecord",97\r\n'.encode("utf-8")
    )

    result = run_csv(
        path,
        "--lower-column",
        " lsl ",
        "--upper-column",
        "USL",
        "--loc-column",
        "mean",
        "--loc-column",
        " MEAN ",
        "--scale-column",
        "STDDEV",
        "--prefix",
        "qc_",
        *detail_options,
    )

    assert result.returncode == 0, result.stderr.decode("utf-8")
    assert result.stderr == b""
    header, row = csv.reader(io.StringIO(result.stdout.decode("utf-8"), newline=""))
    assert header[:7] == [" Lot ", " StdDev ", " lSl ", " Mean ", "uSL", "Note", "YIELD_PCT"]
    result_columns = ["qc_yield_pct", "qc_below_ppm", "qc_above_ppm"]
    if detail_options:
        result_columns.extend(["qc_mean", "qc_variance", "qc_log_mass"])
    assert header[7:] == result_columns
    assert row[:7] == ["QC-01", "125", "1,125", "1,250", "1,500", "first, café\r\nrecord", "97"]
    assert float(row[7]) == pytest.approx(81.85946141203637, rel=1e-12)


def test_quality_csv_rejects_a_prefixed_output_collision(tmp_path):
    path = tmp_path / "conflicting-output.csv"
    path.write_text("lower,upper,loc,scale, GW_YIELD_PCT \n-1,1,0,1,0\n", encoding="utf-8")

    result = run_csv(path, "--prefix", "gw_")

    assert result.returncode == 2
    assert result.stdout == b""
    diagnostic = result.stderr.decode("utf-8")
    assert path.name in diagnostic
    assert "line 1, column" in diagnostic
    assert "GW_YIELD_PCT" in diagnostic
    assert "--prefix" in diagnostic
    assert "--details" in diagnostic


@pytest.mark.parametrize("cell", ["0,125", "01,250", "1,25", "12,34,567", "1,2500"])
def test_quality_csv_rejects_malformed_thousands_groups(tmp_path, cell):
    path = tmp_path / "comma.csv"
    path.write_text(f'lower,upper,loc,scale\n9,11,10,"{cell}"\n', encoding="utf-8")

    result = run_csv(path, "--quality")

    assert_csv_error(result, 2, "scale")
    diagnostic = result.stderr.decode("utf-8")
    assert path.name in diagnostic
    assert "Use a decimal point" in diagnostic
    assert "0.125" in diagnostic
    assert "no leading zero" in diagnostic
    assert "groups of three digits" in diagnostic


@pytest.mark.parametrize(
    ("bad_value", "message"),
    [(" ", "Enter a number"), ('"1,00"', "groups of three digits")],
)
def test_quality_csv_identifies_a_bad_mapped_value(tmp_path, bad_value, message):
    path = tmp_path / "invalid-export.csv"
    path.write_text(
        f'lower,upper,Mean,StdDev,note\n-1,1,0,1,"first\nrecord"\n\n-1,1,0,{bad_value},second\n',
        encoding="utf-8",
    )

    result = run_csv(path, "--loc-column", "mean", "--scale-column", "stddev")

    assert_csv_error(result, 5, "StdDev")
    diagnostic = result.stderr.decode("utf-8")
    assert path.name in diagnostic
    assert message in diagnostic


def test_quality_csv_explains_how_to_fix_a_missing_mapped_header(tmp_path):
    path = tmp_path / "wrong-mapping.csv"
    path.write_text("\nlower,upper,Mean,scale\n-1,1,0,1\n", encoding="utf-8")

    result = run_csv(path, "--loc-column", "ProcessMean")

    assert_csv_error(result, 2, "ProcessMean")
    diagnostic = result.stderr.decode("utf-8")
    assert path.name in diagnostic
    assert "--loc-column" in diagnostic


@pytest.mark.parametrize(
    ("options", "column", "diagnostics"),
    [
        pytest.param(
            ("--loc-column", "loc", "--loc-column", "target"),
            "loc",
            ("'loc' and 'target'", "Choose one header"),
            id="conflicting-headers-for-one-role",
        ),
        pytest.param(
            ("--loc-column", "lower"),
            "lower",
            ("--lower-column", "Use a different header for each role"),
            id="one-header-for-two-roles",
        ),
    ],
)
def test_quality_csv_rejects_conflicting_header_mappings(tmp_path, options, column, diagnostics):
    path = tmp_path / "dup.csv"
    path.write_text("Lot,lower,upper,loc,scale,target\nB-22,9,11,10,0.125,11.5\n", encoding="utf-8")

    result = run_csv(path, "--quality", *options)

    assert_csv_error(result, 1, column)
    diagnostic = result.stderr.decode("utf-8")
    assert all(message in diagnostic for message in (path.name, "--loc-column", *diagnostics))


@pytest.mark.parametrize(
    ("grouped", "expected"),
    [
        ("1,250", 1250.0),
        ("12,480", 12480.0),
        ("1,250.5", 1250.5),
        ("+123,456", 123456.0),
        ("-1,250,000.5", -1250000.5),
    ],
)
def test_csv_reads_quoted_thousands_groups(tmp_path, grouped, expected):
    path = tmp_path / "grouped.csv"
    path.write_text(f'lower,upper,loc,scale\n-inf,inf,"{grouped}",1\n', encoding="utf-8")

    result = run_csv(path)

    assert result.returncode == 0, result.stderr.decode("utf-8")
    assert result.stderr == b""
    _, row = csv.reader(io.StringIO(result.stdout.decode("utf-8"), newline=""))
    assert row[:4] == ["-inf", "inf", grouped, "1"]
    assert float(row[4]) == expected


def test_quality_csv_is_invariant_to_a_large_common_origin(tmp_path):
    path = tmp_path / "epoch-ns.csv"
    path.write_text(
        "Lot,Unit,lower,upper,loc,scale\n"
        "SSR-12,ns,1699999999999999870,1700000000000000130,1700000000000000000,50\n"
        "SSR-12-centered,ns,-130,130,0,50\n",
        encoding="utf-8",
    )

    result = run_csv(path, "--quality")

    assert result.returncode == 0, result.stderr.decode("utf-8")
    _, epoch, centered = csv.reader(io.StringIO(result.stdout.decode("utf-8"), newline=""))
    assert epoch[:6] == [
        "SSR-12",
        "ns",
        "1699999999999999870",
        "1700000000000000130",
        "1700000000000000000",
        "50",
    ]
    assert epoch[6:] == centered[6:]
    tail = math.erfc(2.6 / math.sqrt(2)) / 2
    assert list(map(float, epoch[6:])) == pytest.approx(
        [100 * (1 - 2 * tail), 1e6 * tail, 1e6 * tail], rel=1e-12
    )  # math.erfc differs in the last digits between platforms


def test_csv_details_keep_a_one_sided_offset_at_a_large_common_origin(tmp_path):
    path = tmp_path / "shifted.csv"
    path.write_text(
        "lower,upper,loc,scale\n1.00000000000000000025e18,inf,1e18,0.125\n0.25,inf,0,0.125\n",
        encoding="utf-8",
    )

    result = run_csv(path, "--details")

    assert result.returncode == 0, result.stderr.decode("utf-8")
    _, shifted, centered = csv.reader(io.StringIO(result.stdout.decode("utf-8"), newline=""))
    assert shifted[:4] == ["1.00000000000000000025e18", "inf", "1e18", "0.125"]
    assert shifted[4:7] == centered[4:7]
    assert float(shifted[7]) == 1e18 + float(centered[7])
    assert shifted[8:] == centered[8:]


def test_quality_csv_scores_match_high_precision_normal_probabilities(tmp_path):
    mp = pytest.importorskip("mpmath")
    cases = [
        (-4.0, 7.0, 1.0, 0.75),
        (-9.0, 10.0, 0.0, 1.0),
        (-math.inf, math.inf, 0.0, 1.0),
        (-38.6, 38.6, 0.0, 1.0),
        (38.5, math.inf, 0.0, 1.0),
        (-math.inf, -9.0, 0.0, 1.0),
    ]
    path = tmp_path / "quality-scores.csv"
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["lower", "upper", "loc", "scale"])
        writer.writerows(cases)

    result = run_csv(path, "--quality")

    assert result.returncode == 0, result.stderr.decode("utf-8")
    rows = csv.DictReader(io.StringIO(result.stdout.decode("utf-8"), newline=""))
    assert rows.fieldnames == [
        "lower",
        "upper",
        "loc",
        "scale",
        "yield_pct",
        "below_ppm",
        "above_ppm",
    ]
    with mp.workdps(100):
        for row, case in zip(rows, cases, strict=True):
            lower, upper, loc, scale = map(mp.mpf, case)
            a, b = (lower - loc) / scale, (upper - loc) / scale
            below = mp.erfc(-a / mp.sqrt(2)) / 2
            above = mp.erfc(b / mp.sqrt(2)) / 2
            if a >= 0:
                mass = mp.erfc(a / mp.sqrt(2)) / 2 - above
            elif b <= 0:
                mass = mp.erfc(-b / mp.sqrt(2)) / 2 - below
            else:
                mass = 1 - below - above
            for column, reference in zip(
                ("yield_pct", "below_ppm", "above_ppm"),
                (100 * mass, 1_000_000 * below, 1_000_000 * above),
                strict=True,
            ):
                expected = float(reference)
                actual = float(row[column])
                assert (actual > 0) == (expected > 0), (case, column)
                assert actual == pytest.approx(expected, rel=3e-12, abs=math.ulp(expected)), (
                    case,
                    column,
                )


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


def test_csv_explains_required_model_input_for_raw_measurements(tmp_path):
    path = tmp_path / "FURNACE.DAT"
    path.write_text(
        "This is the Dataplot data file        FURNACE.DAT\n"
        "RUN   ZONE    WAFER    THICKNESS\n"
        " 1       1       1       546\n",
        encoding="utf-8",
    )

    result = run_csv(path, "--quality")

    assert_csv_error(result, 1, "lower")
    diagnostic = result.stderr.decode("utf-8")
    assert "one CSV row per process model" in diagnostic
    assert "limits, mean and standard deviation" in diagnostic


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
