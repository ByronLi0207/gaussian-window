import csv
import html
import math
import os
import statistics
import subprocess
import sys
from pathlib import Path

import pytest
from scipy.special import ndtr


def run_cli(*options, encoding="utf-8"):
    return subprocess.run(
        [sys.executable, "-m", "gaussian_window", *map(str, options)],
        capture_output=True,
        check=False,
        encoding=encoding,
        env=os.environ | {"PYTHONIOENCODING": encoding},
    )


def run_report(raw, specs, output, *options, encoding="utf-8"):
    return run_cli(
        raw,
        "--specs",
        specs,
        "--group-by",
        "Machine",
        "PartNo",
        "SpecRev",
        "--spec-key",
        "PartNo",
        "SpecRev",
        "--value-column",
        "OD_mm",
        "--unit",
        "mm",
        "--lower-column",
        "LSL_mm",
        "--upper-column",
        "USL_mm",
        "--output",
        output,
        *options,
        encoding=encoding,
    )


@pytest.mark.parametrize("extension", ["csv", "md"])
def test_observed_report_selects_percentiles_in_requested_order(tmp_path, extension):
    raw = tmp_path / "latency.csv"
    raw.write_text(
        "Route,Duration (ms)\n" + "".join(f"/checkout,{n}\n" for n in range(100, 0, -1)),
        encoding="utf-8",
    )
    output = tmp_path / f"weekly.{extension}"
    result = run_cli(
        raw,
        "--group-by",
        "Route",
        "--value-column",
        "Duration (ms)",
        "--unit",
        "ms",
        "--observed-above",
        "95",
        "--percentiles",
        "50",
        "99",
        "95",
        "--output",
        output,
    )

    assert result.returncode == 0, result.stderr
    report = output.read_text(encoding="utf-8-sig")
    if extension == "csv":
        assert report.splitlines() == [
            "Route,Unit,Threshold,Sample count,P50,P99,P95,Above threshold,Above threshold (%)",
            "/checkout,ms,95,100,50,99,95,5,5.00",
        ]
    else:
        assert "| P50 | P99 | P95 | Above threshold |" in report
        assert "| /checkout | ms | 95 | 100 | 50 | 99 | 95 | 5 | 5.00 |" in report


@pytest.mark.parametrize("extension", ["csv", "md"])
def test_observed_range_reports_both_sides_and_includes_endpoints(tmp_path, extension):
    raw = tmp_path / "bus.csv"
    raw.write_text(
        "Route,Departure Deviation (s)\n12,-61\n12,-60\n12,0\n12,300\n12,301\n12,420\n",
        encoding="utf-8",
    )
    output = tmp_path / f"bus-week.{extension}"
    result = run_cli(
        raw,
        "--group-by",
        "Route",
        "--value-column",
        "Departure Deviation (s)",
        "--unit",
        "s",
        "--observed-range=-60:300",
        "--output",
        output,
    )

    assert result.returncode == 0, result.stderr
    fields = [
        "Route",
        "Unit",
        "Lower threshold",
        "Upper threshold",
        "Sample count",
        "P50",
        "P90",
        "Below threshold",
        "Below threshold (%)",
        "Above threshold",
        "Above threshold (%)",
    ]
    values = ["12", "s", "-60", "300", "6", "0", "420", "1", "16.67", "2", "33.33"]
    report = output.read_text(encoding="utf-8-sig")
    if extension == "csv":
        assert list(csv.reader(report.splitlines())) == [fields, values]
    else:
        assert "| " + " | ".join(fields) + " |" in report
        assert "| " + " | ".join(values) + " |" in report


def test_day_first_keeps_print_checks_in_their_actual_week(tmp_path):
    raw = tmp_path / "press.csv"
    raw.write_text(
        "Press,Checked at,Mean Delta E00\n"
        "P-1,30/11/2026 07:30,1.2\n"
        "P-1,06/12/2026 10:10:00,2.6\n"
        "P-1,07/12/2026 07:15,3.9\n",
        encoding="utf-8",
    )
    output = tmp_path / "press-week.csv"
    result = run_cli(
        raw,
        "--group-by",
        "Press",
        "--value-column",
        "Mean Delta E00",
        "--date-column",
        "Checked at",
        "--day-first",
        "--week",
        "2026-W49",
        "--unit",
        "dE00",
        "--observed-above",
        "2.0",
        "--output",
        output,
    )

    assert result.returncode == 0, result.stderr
    assert output.read_text(encoding="utf-8-sig").splitlines()[1:] == [
        "2026-W49,P-1,dE00,2.0,2,1.2,2.6,1,50.00"
    ]


@pytest.mark.parametrize("extension", ["csv", "md"])
def test_observed_report_counts_strictly_below_negative_floor(tmp_path, extension):
    raw = tmp_path / "optics.csv"
    raw.write_text(
        "Port,TX Power,RX Power\n001,-3,-14.11\n001,-3,-14.10\n001,-3,-14.09\n001,-3,\n",
        encoding="utf-8",
    )
    output = tmp_path / f"weekly.{extension}"
    result = run_cli(
        raw,
        "--group-by",
        "Port",
        "--value-column",
        "RX Power",
        "--unit",
        "dBm",
        "--observed-below",
        "-14.10",
        "--output",
        output,
    )

    assert result.returncode == 0, result.stderr
    assert "Skipped 1 reading" in result.stdout
    report = output.read_text(encoding="utf-8-sig")
    if extension == "csv":
        assert report.splitlines() == [
            "Port,Unit,Threshold,Sample count,P50,P90,Below threshold,Below threshold (%)",
            "001,dBm,-14.10,3,-14.10,-14.09,1,33.33",
        ]
    else:
        assert "strictly below the threshold" in report
        assert "| 001 | dBm | -14.10 | 3 | -14.10 | -14.09 | 1 | 33.33 |" in report


@pytest.mark.parametrize("extension", ["csv", "md"])
def test_observed_report_counts_unusable_readings_and_keeps_unavailable_monitors(
    tmp_path, extension
):
    raw = tmp_path / "monitor.csv"
    raw.write_text(
        "Site Num,POC,Date Local,Sample Measurement,Qualifier\n"
        "9901,1,2026-12-06,0,\n"
        "9901,1,2026-12-06,0.067,1V\n"
        "9901,1,2026-12-06,,AN\n"
        "9901,2,2026-12-06,,AV\n"
        "9901,2,2026-12-07,,AV\n"
        "9901,3,2026-12-06,0.060,\n",
        encoding="utf-8",
    )
    output = tmp_path / f"monitor-week.{extension}"
    result = run_cli(
        raw,
        "--group-by",
        "Site Num",
        "POC",
        "--value-column",
        "Sample Measurement",
        "--date-column",
        "Date Local",
        "--week",
        "2026-W49",
        "--unit",
        "ppm",
        "--observed-above",
        "0.050",
        "--count-unusable",
        "--output",
        output,
    )

    assert result.returncode == 0, result.stderr
    assert "Usable readings in report: 3." in result.stdout
    values = [
        ["2026-W49", "9901", "1", "ppm", "0.050", "2", "1", "0", "0.067", "1", "50.00"],
        ["2026-W49", "9901", "2", "ppm", "0.050", "0", "1", "", "", "0", ""],
        ["2026-W49", "9901", "3", "ppm", "0.050", "1", "0", "0.060", "0.060", "1", "100.00"],
    ]
    report = output.read_text(encoding="utf-8-sig")
    if extension == "csv":
        header, *rows = csv.reader(report.splitlines())
        assert header[5:7] == ["Sample count", "Unusable count"]
        assert rows == values
    else:
        assert "| Sample count | Unusable count |" in report
        for row in values:
            assert "| " + " | ".join(row) + " |" in report


def run_observed_boundary(raw, output, *options):
    return run_cli(
        raw,
        "--group-by",
        "Group",
        "--value-column",
        "Reading",
        "--unit",
        "s",
        "--output",
        output,
        *options,
    )


def test_observed_range_preserves_decimal_comma_precision_at_both_edges(tmp_path):
    raw = tmp_path / "regional.csv"
    raw.write_bytes(
        (
            "\ufeffGroup;Reading;Value\r\n"
            '"Route–East; Extension";-0,500000000000000001;0\r\n'
            '"Route–East; Extension";-0,5;0\r\n'
            '"Route–East; Extension";0,5;0\r\n'
            '"Route–East; Extension";0,500000000000000001;0\r\n'
            "West–1;-0,5;0\r\n"
        ).encode("utf-8")
    )
    output = tmp_path / "boundary.csv"
    result = run_observed_boundary(
        raw,
        output,
        "--decimal-comma-csv",
        "--observed-range=-5e-1:0.5",
        "--percentiles",
        "1",
        "100",
    )

    assert result.returncode == 0, result.stderr
    assert output.read_text(encoding="utf-8-sig").splitlines()[1:] == [
        "Route–East; Extension,s,-0.5,0.5,4,-0.500000000000000001,0.500000000000000001,1,25.00,1,25.00",
        "West–1,s,-0.5,0.5,1,-0.5,-0.5,0,0.00,0,0.00",
    ]


@pytest.mark.parametrize(
    ("options", "diagnostic"),
    [
        (("--observed-range=3:2",), "LOWER must be less than UPPER"),
        (("--observed-range=-0:0",), "LOWER must be less than UPPER"),
        (("--observed-range=2",), "use LOWER:UPPER"),
        (("--observed-range=:3",), "enter a finite numeric threshold"),
        (("--observed-range=0:0e999999999999999999999999",), "enter a finite numeric threshold"),
        (("--observed-range=0:1,500", "--decimal-comma-csv"), "use a decimal point"),
        (("--observed-range=0:1", "--observed-above", "1"), "not allowed with argument"),
        (("--observed-range=0:1", "--observed-range=1:2"), "give one LOWER:UPPER range"),
        (("--observed-range=0:1", "--group-by", "Lower threshold"), "reserved report header"),
    ],
)
def test_observed_range_rejects_ambiguous_limits_or_output_headers(tmp_path, options, diagnostic):
    raw = tmp_path / "readings.csv"
    raw.write_text("Group,Reading,Lower threshold\nA,0.5,other\n", encoding="utf-8")
    output = tmp_path / "existing.csv"
    output.write_bytes(b"Previous report\n")
    result = run_observed_boundary(raw, output, *options)

    assert result.returncode == 2, result.stderr
    assert diagnostic in result.stderr
    assert "Traceback" not in result.stderr
    assert output.read_bytes() == b"Previous report\n"


def test_day_first_reads_one_unicode_row_at_an_iso_year_boundary(tmp_path):
    raw = tmp_path / "regional.csv"
    raw.write_bytes(
        "\ufeffGroup,Checked at,Date,Reading\r\nPress–01,01/01/2027 23:59:59,2030-01-01,2.5\r\n".encode(
            "utf-8"
        )
    )
    output = tmp_path / "boundary.csv"
    result = run_observed_boundary(
        raw,
        output,
        "--date-column",
        "Checked at",
        "--day-first",
        "--week",
        "2026-W53",
        "--observed-above",
        "2.0",
    )

    assert result.returncode == 0, result.stderr
    assert output.read_text(encoding="utf-8-sig").splitlines()[1:] == [
        "2026-W53,Press–01,s,2.0,1,2.5,2.5,1,100.00"
    ]


@pytest.mark.parametrize("bad_date", ["12/31/2026", "29/02/2025", "30/11/2026 24:00"])
def test_day_first_rejects_invalid_dates_without_switching_order(tmp_path, bad_date):
    raw = tmp_path / "regional.csv"
    raw.write_text(
        f"Group,Checked at,Date,Reading\nA,{bad_date},2026-12-01,2.5\n", encoding="utf-8"
    )
    output = tmp_path / "existing.csv"
    output.write_bytes(b"Previous report\n")
    result = run_observed_boundary(
        raw,
        output,
        "--date-column",
        "Checked at",
        "--day-first",
        "--week",
        "2026-W49",
        "--observed-above",
        "2.0",
    )

    assert result.returncode == 2, result.stderr
    assert "line 2, column 'Checked at': invalid date." in result.stderr
    assert "DD/MM/YYYY" in result.stderr
    assert output.read_bytes() == b"Previous report\n"


def test_day_first_allows_unambiguous_year_first_dates(tmp_path):
    raw = tmp_path / "regional.csv"
    raw.write_text(
        "Group,Date,Reading\nA,2027-01-03T23:59:59+01:00,1\nA,2027/01/02 12:00,3\n"
        "A,04/01/2027 00:00,5\n",
        encoding="utf-8",
    )
    output = tmp_path / "boundary.csv"
    result = run_observed_boundary(
        raw,
        output,
        "--date-column",
        "Date",
        "--day-first",
        "--observed-above",
        "2.0",
    )

    assert result.returncode == 0, result.stderr
    assert output.read_text(encoding="utf-8-sig").splitlines()[1:] == [
        "2026-W53,A,s,2.0,2,1,3,1,50.00",
        "2027-W01,A,s,2.0,1,5,5,1,100.00",
    ]


def test_count_unusable_keeps_text_markers_in_regional_exports(tmp_path):
    raw = tmp_path / "regional.csv"
    raw.write_bytes(
        (
            "\ufeffGroup;Recorded;Reading;Value\r\n"
            '"Café; East";06/12/2026;N/A;0,1\r\n'
            "North–1;06/12/2026;NaN;0,1\r\n"
        ).encode("utf-8")
    )
    extra = tmp_path / "second.csv"
    extra.write_text(
        'Group;Recorded;Reading;Value\n"Café; East";06/12/2026;0,0;N/A\n', encoding="utf-8"
    )
    output = tmp_path / "boundary.csv"
    result = run_observed_boundary(
        raw,
        output,
        "--readings",
        extra,
        "--decimal-comma-csv",
        "--date-column",
        "Recorded",
        "--day-first",
        "--observed-range=-0.1:0.1",
        "--count-unusable",
        "--percentiles",
        "100",
    )

    assert result.returncode == 0, result.stderr
    assert "Counted 2 readings" in result.stdout
    assert output.read_text(encoding="utf-8-sig").splitlines()[1:] == [
        "2026-W49,Café; East,s,-0.1,0.1,1,1,0.0,0,0.00,0,0.00",
        "2026-W49,North–1,s,-0.1,0.1,0,1,,0,,0,",
    ]


def test_count_unusable_writes_a_report_for_one_unavailable_group(tmp_path):
    raw = tmp_path / "outage.csv"
    raw.write_text("Group,Reading\nZone–1,\n", encoding="utf-8")
    output = tmp_path / "outage.csv.md"
    result = run_observed_boundary(raw, output, "--observed-below", "0", "--count-unusable")

    assert result.returncode == 0, result.stderr
    assert "Usable readings in report: 0." in result.stdout
    assert "| Zone–1 | s | 0 | 0 | 1 |  |  | 0 |  |" in output.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    ("data_row", "diagnostic"),
    [
        ("A;1.234", "use a decimal comma"),
        ("A;1 23,4", "groups of three digits"),
        (";", "column 'Group': enter a key value"),
    ],
)
def test_count_unusable_rejects_malformed_numbers_and_unassignable_rows(
    tmp_path, data_row, diagnostic
):
    raw = tmp_path / "regional.csv"
    raw.write_text(f"Group;Reading\nA;1,5\n{data_row}\n", encoding="utf-8")
    output = tmp_path / "existing.csv"
    output.write_bytes(b"Previous report\n")
    result = run_observed_boundary(
        raw,
        output,
        "--decimal-comma-csv",
        "--observed-above",
        "1.0",
        "--count-unusable",
    )

    assert result.returncode == 2, result.stderr
    assert "line 3" in result.stderr
    assert diagnostic in result.stderr
    assert output.read_bytes() == b"Previous report\n"


def test_observed_report_reads_semicolon_export_with_decimal_commas(tmp_path):
    raw = tmp_path / "meter.csv"
    raw.write_text(
        "Stamp;Site;Power (kW);Contract Demand (kW)\n"
        '2026-12-07;"Annex; B";74,950;90,000\n'
        '2026-12-08;"Annex; B";75,000;90,000\n'
        '2026-12-09;"Annex; B";75,001;90,000\n'
        '2026-12-10;"Annex; B";;90,000\n'
        '2026-12-14;"Annex; B";90,000;90,000\n',
        encoding="utf-8",
    )
    output = tmp_path / "weekly.csv"
    result = run_cli(
        raw,
        "--group-by",
        "Site",
        "--value-column",
        "Power (kW)",
        "--date-column",
        "Stamp",
        "--week",
        "2026-W50",
        "--unit",
        "kW",
        "--observed-above",
        "75",
        "--decimal-comma-csv",
        "--output",
        output,
    )

    assert result.returncode == 0, result.stderr
    assert "Skipped 1 reading" in result.stdout
    with output.open(encoding="utf-8-sig", newline="") as stream:
        [row] = csv.DictReader(stream)
    assert row["Site"] == "Annex; B"
    assert (row["Sample count"], row["P50"], row["P90"]) == ("3", "75.000", "75.001")
    assert (row["Above threshold"], row["Above threshold (%)"]) == ("1", "33.33")


def test_observed_percentile_endpoints_with_one_utf8_reading(tmp_path):
    raw = tmp_path / "latency.csv"
    raw.write_bytes(
        "\ufeffRoute,Latency (ms),Latency\r\nGET /caf\u00e9,1.234,999\r\n".encode("utf-8")
    )
    output = tmp_path / "weekly.csv"
    result = run_cli(
        raw,
        "--group-by",
        "Route",
        "--value-column",
        "Latency (ms)",
        "--unit",
        "ms",
        "--observed-above",
        "1.234",
        "--percentiles",
        "100",
        "1",
        "--output",
        output,
    )

    assert result.returncode == 0, result.stderr
    assert output.read_text(encoding="utf-8-sig").splitlines() == [
        "Route,Unit,Threshold,Sample count,P100,P1,Above threshold,Above threshold (%)",
        "GET /caf\u00e9,ms,1.234,1,1.234,1.234,0,0.00",
    ]


@pytest.mark.parametrize(
    ("options", "diagnostic"),
    [
        (["--percentiles", "0"], "whole percentile between 1 and 100"),
        (["--percentiles", "101"], "whole percentile between 1 and 100"),
        (["--percentiles", "99.9"], "whole percentile between 1 and 100"),
        (["--percentiles", "99", "--percentiles", "099"], "Give each --percentiles value once"),
        (["--percentiles", "99"], "column 'p99': reserved report header"),
    ],
)
def test_observed_percentiles_reject_invalid_or_ambiguous_columns(tmp_path, options, diagnostic):
    raw = tmp_path / "latency.csv"
    raw.write_text("p99,Latency\nSearch,101\n", encoding="utf-8")
    output = tmp_path / "weekly.csv"
    result = run_cli(
        raw,
        "--group-by",
        "P99",
        "--value-column",
        "Latency",
        "--unit",
        "ms",
        "--observed-above",
        "100",
        *options,
        "--output",
        output,
    )

    assert result.returncode == 2
    assert diagnostic in result.stderr
    assert not output.exists()


@pytest.mark.parametrize(
    ("floor", "readings", "expected"),
    [
        (
            "-14.10",
            ["-14.100000000000000000001", "-14.10", "-14.099999999999999999999"],
            ("3", "-14.10", "1", "33.33"),
        ),
        ("0", ["-0.0001"], ("1", "-0.0001", "1", "100.00")),
    ],
)
def test_observed_below_preserves_exact_comparison(tmp_path, floor, readings, expected):
    raw = tmp_path / "optics.csv"
    raw.write_text(
        "Port,Power,TX\n" + "".join(f"001,{value},-42\n" for value in readings), encoding="utf-8"
    )
    output = tmp_path / "weekly.csv"
    result = run_cli(
        raw,
        "--group-by",
        "Port",
        "--value-column",
        "Power",
        "--unit",
        "dBm",
        "--observed-below",
        floor,
        "--output",
        output,
    )

    assert result.returncode == 0, result.stderr
    with output.open(encoding="utf-8-sig", newline="") as stream:
        [row] = csv.DictReader(stream)
    fields = ("Sample count", "P50", "Below threshold", "Below threshold (%)")
    assert tuple(row[field] for field in fields) == expected


@pytest.mark.parametrize("source", ["reading", "locale-reading", "threshold"])
def test_observed_below_rejects_an_extreme_decimal_exponent_cleanly(tmp_path, source):
    raw = tmp_path / "optics.csv"
    extreme = "0e999999999999999999999999"
    floor = extreme if source == "threshold" else "-14.10"
    if source == "locale-reading":
        raw.write_text(f"Port;Power\n001;-15,0\n001;{extreme}\n", encoding="utf-8")
    else:
        raw.write_text(f"Port,Power\n001,-15.0\n001,{extreme}\n", encoding="utf-8")
    output = tmp_path / "weekly.csv"
    result = run_cli(
        raw,
        "--group-by",
        "Port",
        "--value-column",
        "Power",
        "--unit",
        "dBm",
        "--observed-below",
        floor,
        *(("--decimal-comma-csv",) if source == "locale-reading" else ()),
        "--output",
        output,
    )

    assert result.returncode == 2
    if source == "threshold":
        assert "argument --observed-below: enter a finite numeric threshold" in result.stderr
    else:
        assert "line 3, column 'Power':" in result.stderr
        assert "supported decimal range" in result.stderr
    assert "Traceback" not in result.stderr
    assert not output.exists()


def test_decimal_comma_csv_reads_grouped_digits_and_prefers_exact_limit_headers(tmp_path):
    raw = tmp_path / "meter.csv"
    raw.write_bytes(
        (
            "\ufeffSite;Power (kW);lower;upper;LSL;USL\r\n"
            '"Annex; \u00c9";1\u202f234,501;1\u00a0230,000;1\u00a0234,500;1,000;9\u202f999,000\r\n'
        ).encode("utf-8")
    )
    output = tmp_path / "weekly.csv"
    result = run_cli(
        raw,
        "--group-by",
        "Site",
        "--value-column",
        "Power (kW)",
        "--unit",
        "kW",
        "--decimal-comma-csv",
        "--output",
        output,
    )

    assert result.returncode == 0, result.stderr
    with output.open(encoding="utf-8-sig", newline="") as stream:
        [row] = csv.DictReader(stream)
    assert row["Site"] == "Annex; \u00c9"
    assert (row["Lower limit"], row["Upper limit"], row["Mean"]) == (
        "1230.000",
        "1234.500",
        "1234.501",
    )
    assert (row["Sample count"], row["Observed above"]) == ("1", "1")


@pytest.mark.parametrize(
    "bad_number", ["1.234", "1,234.5", "1\u202f23,50", "1\u202f234\u00a0567,50"]
)
def test_decimal_comma_csv_rejects_ambiguous_number_instead_of_a_partial_report(
    tmp_path, bad_number
):
    raw = tmp_path / "meter.csv"
    raw.write_text(f"Site;Power\nAnnex;1,234\nAnnex;{bad_number}\n", encoding="utf-8")
    output = tmp_path / "weekly.csv"
    output.write_text("existing report", encoding="utf-8")
    result = run_cli(
        raw,
        "--group-by",
        "Site",
        "--value-column",
        "Power",
        "--unit",
        "kW",
        "--observed-above",
        "1.233",
        "--decimal-comma-csv",
        "--output",
        output,
    )

    assert result.returncode == 2
    assert "line 3, column 'Power': use a decimal comma" in result.stderr
    assert output.read_text(encoding="utf-8") == "existing report"


@pytest.mark.parametrize("direction", ["--observed-above", "--observed-below"])
def test_decimal_comma_csv_rejects_ambiguous_command_line_threshold(tmp_path, direction):
    raw = tmp_path / "meter.csv"
    raw.write_text("Site;Power\nAnnex;75,100\n", encoding="utf-8")
    output = tmp_path / "weekly.csv"
    result = run_cli(
        raw,
        "--group-by",
        "Site",
        "--value-column",
        "Power",
        "--unit",
        "kW",
        direction,
        "75,001",
        "--decimal-comma-csv",
        "--output",
        output,
    )

    assert result.returncode == 2
    assert f"argument {direction}: use a decimal point" in result.stderr
    assert not output.exists()


def test_standard_observed_report_still_accepts_grouped_command_line_threshold(tmp_path):
    raw = tmp_path / "meter.csv"
    raw.write_text('Site,Power\nAnnex,"1,235"\n', encoding="utf-8")
    output = tmp_path / "weekly.csv"
    result = run_cli(
        raw,
        "--group-by",
        "Site",
        "--value-column",
        "Power",
        "--unit",
        "kW",
        "--observed-above",
        "1,234",
        "--output",
        output,
    )

    assert result.returncode == 0, result.stderr
    assert "Annex,kW,1234,1,1235,1235,1,100.00" in output.read_text(encoding="utf-8-sig")


@pytest.fixture
def exports(tmp_path):
    raw = tmp_path / "gage-export.csv"
    raw.write_bytes(
        (
            "\ufeff measuredAT , Machine ,PartNo,SpecRev,OD_MM\r\n"
            '2026-01-02,002,0007,D,"1,249"\r\n'
            '2026-01-03,002,0007,D,"1,250"\r\n'
            '2026-01-04,002,0007,D,"1,251"\r\n'
            '2025-12-29, LATHE-é ,0007,C,"1,248"\r\n'
            '12/30/2025 08:05:00, LATHE-é ,0007,C,"1,249"\r\n'
            "\r\n"
            '2025/12/31 22:30:00, LATHE-é ,0007,C,"1,250"\r\n'
            '2026-01-04T23:30:00-08:00, LATHE-é ,0007,C,"1,251"\r\n'
            '2026-01-04,AB,0007,C,"1,252"\r\n'
            '2026-01-04,AB,0007,C,"1,252"\r\n'
            '2026-01-04,SINGLE,0007,C,"1,253"\r\n'
            '2025-12-28,002,0007,D,"1,250"\r\n'
        ).encode("utf-8")
    )
    specs = tmp_path / "drawing-specs.csv"
    specs.write_text(
        'specREV, partno ,USL_mm, LSL_MM\nD,0007,"1,253","1,247"\nC,0007,"1,252","1,249"\n',
        encoding="utf-8",
    )
    return raw, specs


def read_report(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream)
        return rows.fieldnames, list(rows)


@pytest.mark.parametrize("extension", ["csv", "md"])
def test_weekly_observed_report_uses_waits_and_one_upper_threshold(tmp_path, extension):
    raw = tmp_path / "ed-waits.csv"
    raw.write_text(
        "Arrival Date/Time,Arrival Shift,Wait,PIA Wait (min)\n"
        "2026-11-29T23:59:00-08:00,Night,999,470\n"
        "2026-11-30T00:01:00-08:00,Night,999,120\n"
        "2026-12-01T21:00:00-08:00,Night,999,240\n"
        "2026-12-02T05:00:00-08:00,Night,999,30\n"
        "2026-12-03T05:00:00-08:00,Night,999,60\n"
        "2026-12-04T00:00:00-08:00,Night,999,\n"
        "2026-12-04T10:00:00-08:00,Day,999,35\n",
        encoding="utf-8",
    )
    output = tmp_path / f"ed-week.{extension}"
    result = run_cli(
        raw,
        "--observed-above",
        "120",
        "--group-by",
        "Arrival Shift",
        "--value-column",
        "PIA Wait (min)",
        "--date-column",
        "Arrival Date/Time",
        "--week",
        "2026-W49",
        "--unit",
        "min",
        "--output",
        output,
    )

    assert result.returncode == 0, result.stderr
    assert "Skipped 1 reading with a blank or non-numeric value." in result.stdout.splitlines()
    if extension == "csv":
        headers, [day, night] = read_report(output)
        assert headers == [
            "Week",
            "Arrival Shift",
            "Unit",
            "Threshold",
            "Sample count",
            "P50",
            "P90",
            "Above threshold",
            "Above threshold (%)",
        ]
        assert list(day.values()) == ["2026-W49", "Day", "min", "120", "1", "35", "35", "0", "0.00"]
        assert list(night.values()) == [
            "2026-W49",
            "Night",
            "min",
            "120",
            "4",
            "60",
            "240",
            "1",
            "25.00",
        ]
    else:
        report = output.read_text(encoding="utf-8")
        assert report.startswith("Readings from ed-waits.csv.\n")
        assert "Percentiles use nearest rank." in report
        assert "Skipped 1 reading with a blank or non-numeric value." in report
        assert "| 2026-W49 | Night | min | 120 | 4 | 60 | 240 | 1 | 25.00 |" in report
        assert "PPM" not in report and "Ppk" not in report


@pytest.mark.parametrize("spec_source", ["inline", "separate"])
def test_measurement_reads_nominal_and_tolerances(tmp_path, spec_source):
    raw = tmp_path / "cmm-export.csv"
    output = tmp_path / "cmm-week.csv"
    header = "MeasuredAt,Machine,PartNo,SpecRev,OD_mm,Probe"
    readings = [
        "12/07/2026 08:00,CMM-02,0007,C,24.92,Probe-A",
        "12/07/2026 08:10,CMM-02,0007,C,24.96,Probe-A",
        "12/07/2026 08:20,CMM-02,0007,C,25.00,Probe-A",
    ]
    spec_options = ()
    if spec_source == "inline":
        header += ",Nominal,LowTol,HighTol,Target,Lower Tolerance,Upper Tolerance,LSL,USL"
        readings = [f"{row},25.00,-0.05,+0.06,99.00,0.10,0.20,0,100" for row in readings]
        selection = "Limit columns in cmm-export.csv: Nominal, LowTol, HighTol."
    else:
        specs = tmp_path / "cmm-limits.csv"
        specs.write_text(
            "PartNo,SpecRev,Target,Lower Tolerance,Upper Tolerance\n0007,C,25.00,0.05,0.06\n",
            encoding="utf-8",
        )
        spec_options = ("--specs", specs, "--spec-key", "PartNo", "SpecRev")
        selection = "Limit columns in cmm-limits.csv: Target, Lower Tolerance, Upper Tolerance."
    raw.write_text("\n".join([header, *readings]) + "\n", encoding="utf-8")

    result = run_cli(
        raw,
        *spec_options,
        "--group-by",
        "Machine",
        "PartNo",
        "SpecRev",
        "--value-column",
        "OD_mm",
        "--date-column",
        "MeasuredAt",
        "--unit",
        "mm",
        "--output",
        output,
    )

    assert result.returncode == 0, result.stderr
    assert selection in result.stdout.splitlines()
    headers, [row] = read_report(output)
    assert "Probe" not in headers
    assert (row["Week"], row["PartNo"], row["Sample count"]) == ("2026-W50", "0007", "3")
    assert (row["Lower limit"], row["Upper limit"]) == ("24.95", "25.06")
    assert row["Observed below"] == "1"
    assert float(row["Ppk"]) == pytest.approx(1 / 12)


def test_measurement_skips_invalid_readings_and_reports_count(tmp_path):
    raw = tmp_path / "cmm-export.csv"
    raw.write_text(
        "MeasuredAt,Machine,PartNo,SpecRev,OD_mm\n"
        "12/07/2026 08:00,CMM-02,0007,C,24.92\n"
        "12/07/2026 08:10,CMM-02,0007,C,\n"
        "12/07/2026 08:20,CMM-02,0007,C,ERR\n"
        "12/07/2026 08:30,CMM-02,0007,C,24.96\n"
        "12/07/2026 08:40,CMM-02,0007,C,25.00\n"
        "12/14/2026 08:00,CMM-02,0007,C,ERR\n",
        encoding="utf-8",
    )
    specs = tmp_path / "cmm-limits.csv"
    specs.write_text("PartNo,SpecRev,LSL_mm,USL_mm\n0007,C,24.95,25.06\n", encoding="utf-8")
    output = tmp_path / "cmm-week.md"

    result = run_report(raw, specs, output, "--date-column", "MeasuredAt", "--week", "2026-W50")

    assert result.returncode == 0, result.stderr
    summary = "Skipped 2 readings with blank or non-numeric values."
    assert summary in result.stdout.splitlines()
    report = output.read_text(encoding="utf-8")
    assert summary in report.splitlines()
    assert "| CMM-02 | 0007 | C | 24.95 | 25.06 | 1/3 (1, 0) |" in report


def run_inline(raw, output, *options):
    return run_cli(
        raw,
        "--group-by",
        "Cell",
        "--value-column",
        "Reading",
        "--unit",
        "mm",
        "--output",
        output,
        *options,
    )


@pytest.mark.parametrize("source", ["inline", "separate"])
def test_measurement_requires_a_choice_between_aliased_limit_layouts(tmp_path, source):
    raw = tmp_path / "grinder.csv"
    output = tmp_path / "report.csv"
    fields = "LSL,USL,Nominal,Lower Tolerance,Upper Tolerance"
    limits = "79.5,80.5,80.00,-0.04,0.07"
    if source == "inline":
        raw.write_text(f"Cell,Reading,{fields}\nGrinder 4,79.94,{limits}\n", encoding="utf-8")
        specs = raw
        options = ()
    else:
        raw.write_text("Cell,Reading\nGrinder 4,79.94\n", encoding="utf-8")
        specs = tmp_path / "drawing.csv"
        specs.write_text(f"Cell,{fields}\nGrinder 4,{limits}\n", encoding="utf-8")
        options = ("--specs", specs, "--spec-key", "Cell")

    result = run_inline(raw, output, *options)

    assert result.returncode == 2
    assert specs.name in result.stderr
    assert "line 1, column 'LSL, USL, Nominal, Lower Tolerance, Upper Tolerance'" in result.stderr
    assert "--lower-column and --upper-column" in result.stderr
    assert not output.exists()

    result = run_inline(raw, output, *options, "--lower-column", "LSL", "--upper-column", "USL")
    assert result.returncode == 0, result.stderr
    _, [row] = read_report(output)
    assert (row["Lower limit"], row["Upper limit"], row["Observed total"]) == ("79.5", "80.5", "0")


def test_measurement_identifies_missing_tolerance_header(tmp_path):
    raw = tmp_path / "incomplete-drawing.csv"
    raw.write_text(
        "Cell,Reading,Target,Lower Tolerance\nGrinder 4,79.94,80.00,-0.04\n", encoding="utf-8"
    )

    result = run_inline(raw, tmp_path / "report.csv")

    assert result.returncode == 2
    assert "line 1, column 'hightol': missing specification columns" in result.stderr
    assert "Add the missing header" in result.stderr


def test_measurement_locates_first_unusable_reading_when_all_are_skipped(tmp_path):
    raw = tmp_path / "empty-cycle.csv"
    raw.write_text(
        "Time,Cell,Reading,Nominal,LowTol,HighTol\n\n"
        "2026-12-07T08:00,Optical 2,,20.00,-0.02,0.04\n"
        "2026-12-07T08:01,Optical 2,OVERRANGE,20.00,-0.02,0.04\n",
        encoding="utf-8",
    )

    result = run_inline(raw, tmp_path / "report.csv", "--date-column", "Time", "--week", "2026-W50")

    assert result.returncode == 2
    assert (
        "empty-cycle.csv: line 3, column 'Reading': missing value. Enter a number." in result.stderr
    )
    assert "No usable readings. Skipped 2 readings" in result.stderr


def test_measurement_without_week_filter_skips_an_aborted_cycle_with_no_date(tmp_path):
    raw = tmp_path / "aborted-cycle.csv"
    raw.write_text(
        "Time,Cell,Reading,Nominal,LowTol,HighTol\n"
        "2026-12-07T08:00,Optical 2,19.97,20.00,-0.02,0.04\n"
        ",Optical 2,ERR,,,\n"
        "2026-12-07T08:02,Optical 2,20.02,20.00,-0.02,0.04\n",
        encoding="utf-8",
    )
    output = tmp_path / "report.csv"

    result = run_inline(raw, output, "--date-column", "Time")

    assert result.returncode == 0, result.stderr
    assert "Skipped 1 reading with a blank or non-numeric value." in result.stdout
    _, [row] = read_report(output)
    assert (row["Week"], row["Sample count"], row["Observed below"]) == ("2026-W50", "2", "1")


@pytest.mark.parametrize("reading", ["1\u202f234,56", "1 234.56"])
def test_measurement_diagnoses_space_grouped_numbers_instead_of_skipping(tmp_path, reading):
    raw = tmp_path / "localized-thousands.csv"
    raw.write_text(
        "Cell,Reading,Nominal,LowTol,HighTol\n"
        "Bench 5,1234.43,1234.5,-0.05,0.08\n"
        f'Bench 5,"{reading}",1234.5,-0.05,0.08\n'
        "Bench 5,1234.52,1234.5,-0.05,0.08\n",
        encoding="utf-8",
    )
    output = tmp_path / "report.csv"

    result = run_inline(raw, output)

    assert result.returncode == 2
    assert "line 3, column 'Reading': Remove spaces used as thousands separators" in result.stderr
    assert "use a decimal point" in result.stderr
    assert not output.exists()


@pytest.mark.parametrize(
    ("reading", "nominal", "low_tol", "high_tol", "column", "diagnostic"),
    [
        pytest.param(
            "1e309", "25", "-1", "1", "Reading", "number is too large", id="overflow-reading"
        ),
        pytest.param(
            "1e308",
            "1e308",
            "-1e307",
            "1e308",
            "HighTol",
            "derived upper limit is too large",
            id="overflow-limit",
        ),
        pytest.param(
            "5e-324",
            "5e-324",
            "-4e-324",
            "5e-324",
            "LowTol",
            "derived lower limit is too small",
            id="underflow-limit",
        ),
    ],
)
def test_measurement_identifies_out_of_range_values(
    tmp_path, reading, nominal, low_tol, high_tol, column, diagnostic
):
    raw = tmp_path / "range.csv"
    raw.write_text(
        f"Cell,Reading,Nominal,LowTol,HighTol\n"
        f"Bench 5,{reading},{nominal},{low_tol},{high_tol}\n"
        f"Bench 5,{nominal},{nominal},{low_tol},{high_tol}\n",
        encoding="utf-8",
    )
    output = tmp_path / "report.csv"

    result = run_inline(raw, output)

    assert result.returncode == 2
    assert f"line 2, column {column!r}: {diagnostic}." in result.stderr
    assert "measurement units" in result.stderr
    assert not output.exists()


@pytest.mark.parametrize("report_kind", ["csv", "markdown", "reranked"])
def test_small_sample_ranking_cautions_in_terminal_and_markdown(tmp_path, report_kind):
    examples = Path(__file__).resolve().parents[1] / "examples"
    scored = tmp_path / "shaft-week.csv"
    output = scored if report_kind == "csv" else tmp_path / "shaft-week.md"
    result = run_report(
        examples / "gage-export.csv",
        examples / "shaft-specs.csv",
        scored if report_kind == "reranked" else output,
        "--date-column",
        "MeasuredAt",
    )
    assert result.returncode == 0, result.stderr
    if report_kind == "reranked":
        result = run_cli(scored, "--output", output)
        assert result.returncode == 0, result.stderr

    caveat = (
        "Predicted PPM and Ppk are point estimates. "
        "Rankings based on few readings per group are unreliable."
    )
    if output.suffix == ".md":
        preamble, _, _ = output.read_text(encoding="utf-8").partition("| Machine |")
        assert caveat in preamble
    lines = result.stdout.splitlines()
    assert lines[0].startswith("Highest predicted total: 2026-W49 / LATHE-03 /")
    assert lines[1:2] == [caveat]
    assert lines[-1].startswith("Wrote ") and Path(lines[-1].removeprefix("Wrote ")) == output


def test_measurement_csv_joins_by_revision_and_checks_observed_and_normal_tails(tmp_path, exports):
    output = tmp_path / "shaft-week.csv"
    result = run_report(*exports, output, "--date-column", "MeasuredAt")

    assert result.returncode == 0, result.stderr
    assert not result.stderr
    headline, _, destination = result.stdout.splitlines()
    assert "LATHE-é" in headline and "below" in headline and "PPM" in headline
    assert destination.startswith("Wrote ") and Path(destination.removeprefix("Wrote ")) == output
    assert output.read_bytes().startswith(b"\xef\xbb\xbf")
    headings, rows = read_report(output)
    assert headings == [
        "Week",
        "Machine",
        "PartNo",
        "SpecRev",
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
    ]
    worst, next_worst, constant, single, other_week = rows
    assert [row["Machine"] for row in rows] == [" LATHE-é ", "002", "AB", "SINGLE", "002"]
    assert worst["Week"] == "2026-W01" and other_week["Week"] == "2025-W52"
    assert [worst[key] for key in ("PartNo", "SpecRev", "Unit")] == ["0007", "C", "mm"]
    assert [float(worst[key]) for key in ("Lower limit", "Upper limit")] == [1249, 1252]
    assert [int(worst[key]) for key in ("Sample count", "Observed below", "Observed above")] == [
        4,
        1,
        0,
    ]
    assert worst["Observed total"] == "1"
    # The four offsets from 1249.5 have squared distances 2.25, 0.25, 0.25 and 2.25.
    sample_sd = math.sqrt(5 / 3)
    below, above = 1e6 * ndtr(-0.5 / sample_sd), 1e6 * ndtr(-2.5 / sample_sd)
    expected = [1249.5, sample_sd, below, above, below + above, 0.5 / (3 * sample_sd)]
    columns = ("Mean", "Sample SD", *headings[-4:])
    assert [float(worst[key]) for key in columns] == pytest.approx(expected, rel=1e-10)
    assert next_worst["SpecRev"] == "D" and float(next_worst["Upper limit"]) == 1253
    assert constant["Sample SD"] and float(constant["Sample SD"]) == 0
    assert constant["Observed total"] == "0" and single["Observed above"] == "1"
    assert single["Sample SD"] == ""
    for row in (constant, single, other_week):
        assert all(row[key] == "" for key in headings[-4:])


def test_measurement_markdown_ranks_and_labels_observed_counts(tmp_path, exports):
    raw, specs = exports
    raw.write_text(
        raw.read_text(encoding="utf-8-sig").replace(" LATHE-é ", "LATHÉ|01"), encoding="utf-8"
    )
    output = tmp_path / "weekly.md"
    result = run_report(raw, specs, output)

    assert result.returncode == 0, result.stderr
    assert not result.stderr
    preamble, _, table = output.read_text(encoding="utf-8").split("\n\n", maxsplit=2)
    units, observed = preamble.splitlines()
    header, rule, worst, runner_up, constant, single = table.splitlines()
    assert units == "Limits in mm."
    assert observed == "Observed shows out-of-spec count / sample count (below, above)."
    assert header == (
        "| Machine | PartNo | SpecRev | LSL | USL | Observed | Predicted total (PPM) | Ppk |"
    )
    assert rule.count("|") == header.count("|")
    assert "LATHÉ|01 | 0007 | C | 1249" in html.unescape(worst)
    assert worst.count("|") - worst.count(r"\|") == header.count("|")
    assert "1/4 (1, 0)" in worst and "0/4 (0, 0)" in runner_up
    assert "0/2 (0, 0)" in constant and "1/1 (0, 1)" in single
    worst_total, worst_direction = worst.split("|")[-3].strip().split(maxsplit=1)
    runner_up_total, runner_up_direction = runner_up.split("|")[-3].strip().split(maxsplit=1)
    assert float(worst_total) > float(runner_up_total)
    assert worst_direction == "(below)" and runner_up_direction == "(equal tails)"
    assert all(row.split("|")[-3].strip() == "" for row in (constant, single))


def test_measurement_markdown_keeps_existing_keys_that_match_short_headings(tmp_path, exports):
    raw, specs = exports
    raw.write_text("Week,lSl,uSl,Observed,OD_mm\n2026-W00,002,0007,D,1249\n", encoding="utf-8")
    specs.write_text("uSl,Observed,LSL_mm,USL_mm\n0007,D,1247,1253\n", encoding="utf-8")
    output = tmp_path / "weekly.md"
    result = run_report(
        raw,
        specs,
        output,
        "--group-by",
        "Week",
        "LSL",
        "USL",
        "Observed",
        "--spec-key",
        "USL",
        "Observed",
    )

    assert result.returncode == 0, result.stderr
    _, _, _, table_header, _, row = output.read_text(encoding="utf-8").splitlines()
    assert table_header == (
        "| Week | lSl | uSl | Observed | Lower limit | Upper limit | "
        "Observed out of spec (below, above) | Predicted total (PPM) | Ppk |"
    )
    assert row.startswith("| 2026-W00 |")


def test_measurement_reads_bom_with_non_ascii_keys_in_c_locale(tmp_path, exports, monkeypatch):
    monkeypatch.setenv("LC_ALL", "C")
    monkeypatch.setenv("PYTHONUTF8", "0")
    raw, specs = exports
    specs.write_text(specs.read_text(encoding="utf-8"), encoding="utf-8-sig")
    output = tmp_path / "weekly.csv"
    result = run_report(raw, specs, output, "--date-column", "MeasuredAt", encoding="ascii")

    assert result.returncode == 0, result.stderr
    headline = result.stdout.splitlines()[0]
    assert r"LATHE-\xe9" in headline
    _, [worst, *_] = read_report(output)
    assert worst["Machine"] == " LATHE-é "


@pytest.mark.parametrize("week", [None, "2026-W01"], ids=["multiple-weeks", "single-week"])
def test_scored_csv_can_be_reranked_as_a_markdown_table(tmp_path, exports, week):
    scored = tmp_path / "scored.csv"
    direct = tmp_path / "direct.md"
    date_options = ("--date-column", "MeasuredAt")
    if week is not None:
        date_options += ("--week", week)
    for path in (scored, direct):
        result = run_report(*exports, path, *date_options)
        assert result.returncode == 0, result.stderr
    with scored.open(encoding="utf-8-sig", newline="") as stream:
        header, first, second, *rest = csv.reader(stream)
    assert header[0] == "Week"
    with scored.open("w", encoding="utf-8", newline="") as stream:
        csv.writer(stream).writerows([header, second, first, *rest])

    output = tmp_path / "weekly.md"
    result = run_cli(scored, "--output", output)

    assert result.returncode == 0, result.stderr
    headline, _, destination = result.stdout.splitlines()
    assert "LATHE-é" in headline and "below" in headline
    assert destination.startswith("Wrote ") and Path(destination.removeprefix("Wrote ")) == output
    document = output.read_text(encoding="utf-8")
    source_and_fit = (
        "Readings from gage-export.csv. Limits from drawing-specs.csv.\n"
        "Predicted PPM assumes a normal distribution for each group, fitted using its "
        "sample mean and sample standard deviation.\n"
    )
    assert direct.read_text(encoding="utf-8") == document.replace(
        "Observed shows", f"{source_and_fit}Observed shows", 1
    )
    table_header = next(line for line in document.splitlines() if line.startswith("|"))
    if week is None:
        assert table_header.startswith("| Week | Machine |")
        assert "ISO week" not in document
        assert "| 2025-W52 |" in document and "| 2026-W01 |" in document
    else:
        assert document.startswith(f"ISO week {week}.\n\n")
        assert document.count(week) == 1
        assert table_header.startswith("| Machine |")


def test_weekly_markdown_escapes_source_filenames_above_the_table(tmp_path, exports):
    raw, specs = exports
    raw = raw.rename(tmp_path / "gage_[sample].csv")
    specs = specs.rename(tmp_path / "drawing & limits.csv")
    output = tmp_path / "weekly.md"
    result = run_report(raw, specs, output, "--date-column", "MeasuredAt", "--week", "2026-W01")

    assert result.returncode == 0, result.stderr
    document = output.read_text(encoding="utf-8")
    preamble, _, _ = document.partition("| Machine |")
    assert preamble.count("2026-W01") == 1
    filenames = next(line for line in preamble.splitlines() if line.startswith("Readings from"))
    assert "[" not in filenames and " & " not in filenames
    assert (
        html.unescape(filenames)
        == "Readings from gage_[sample].csv. Limits from drawing & limits.csv."
    )


def test_scored_csv_keeps_distinct_units_in_markdown(tmp_path, exports):
    scored = tmp_path / "scored.csv"
    result = run_report(*exports, scored)
    assert result.returncode == 0, result.stderr
    header, rows = read_report(scored)
    rows[1]["Unit"] = "in|alt"
    with scored.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=header)
        writer.writeheader()
        writer.writerows(rows)

    output = tmp_path / "weekly.md"
    result = run_cli(scored, "--output", output)

    assert result.returncode == 0, result.stderr
    observed, _, table = output.read_text(encoding="utf-8").split("\n\n", maxsplit=2)
    header, rule, worst, runner_up, *_ = table.splitlines()
    assert observed.startswith("Observed shows")
    assert "| Unit | LSL | USL |" in header
    assert "| C | mm | 1249 | 1252 |" in worst
    assert "| D | in|alt | 1247 | 1253 |" in html.unescape(runner_up)
    assert runner_up.count("|") == rule.count("|")


def test_markdown_round_trip_agrees_when_tail_rates_round_equal(tmp_path, exports):
    raw, specs = exports
    raw.write_text(
        "Machine,PartNo,SpecRev,OD_mm\n002,0007,D,1249\n002,0007,D,1251.00000000000001\n",
        encoding="utf-8",
    )
    scored = tmp_path / "scored.csv"
    direct = tmp_path / "direct.md"
    for output in (scored, direct):
        result = run_report(raw, specs, output)
        assert result.returncode == 0, result.stderr
    _, [row] = read_report(scored)
    assert row["Predicted below (PPM)"] == row["Predicted above (PPM)"]

    markdown = tmp_path / "from-csv.md"
    result = run_cli(scored, "--output", markdown)

    assert result.returncode == 0, result.stderr
    assert "(equal tails)" in markdown.read_text(encoding="utf-8")
    assert markdown.read_bytes() == direct.read_bytes()


@pytest.mark.parametrize(
    ("column", "value", "fix"),
    [
        pytest.param("Sample count", "0", "positive count", id="zero-count"),
        pytest.param("Observed below", "0.5", "whole count", id="fractional-count"),
        pytest.param("Predicted above (PPM)", "-1", "0 to 1000000", id="negative-rate"),
    ],
)
def test_scored_csv_names_invalid_input_cells(tmp_path, exports, column, value, fix):
    scored = tmp_path / "scored.csv"
    result = run_report(*exports, scored)
    assert result.returncode == 0, result.stderr
    header, rows = read_report(scored)
    rows[1][column] = value
    with scored.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=header)
        writer.writeheader()
        writer.writerows(rows)

    output = tmp_path / "invalid.md"
    result = run_cli(scored, "--output", output)

    assert result.returncode == 2 and not result.stdout
    assert scored.name in result.stderr and f"line 3, column {column!r}" in result.stderr
    assert fix in result.stderr
    assert not output.exists()


def test_measurement_report_explains_when_no_group_can_be_modeled(tmp_path, exports):
    raw, specs = exports
    raw.write_text("Machine,PartNo,SpecRev,OD_mm\n003,0007,C,1253\n", encoding="utf-8")
    output = tmp_path / "limited.csv"
    result = run_report(raw, specs, output)

    assert result.returncode == 0, result.stderr
    headline, destination = result.stdout.splitlines()
    assert "predict" in headline.casefold() or "normal" in headline.casefold()
    assert "highest" not in headline.casefold()
    assert destination.startswith("Wrote ") and Path(destination.removeprefix("Wrote ")) == output
    headings, [row] = read_report(output)
    assert "Week" not in headings
    assert "Sample SD" not in headings
    assert {
        "Ppk",
        "Predicted below (PPM)",
        "Predicted above (PPM)",
        "Predicted total (PPM)",
    }.isdisjoint(headings)
    assert row["Observed above"] == "1"
    direct = tmp_path / "direct.md"
    result = run_report(raw, specs, direct)
    assert result.returncode == 0, result.stderr
    markdown = tmp_path / "limited.md"
    result = run_cli(output, "--output", markdown)
    assert result.returncode == 0, result.stderr
    assert markdown.read_bytes() == direct.read_bytes()
    assert "Rankings based on few readings" not in markdown.read_text(encoding="utf-8")


def test_measurement_tied_predictions_keep_source_order_and_report_upper_risk(tmp_path, exports):
    raw, specs = exports
    raw.write_text(
        "Machine,PartNo,SpecRev,OD_mm\n"
        "ABOVE,0007,C,1252.5\n"
        "BELOW,0007,C,1247.5\n"
        "ABOVE,0007,C,1253.5\n"
        "BELOW,0007,C,1248.5\n",
        encoding="utf-8",
    )
    output = tmp_path / "tied.csv"
    result = run_report(raw, specs, output)

    assert result.returncode == 0, result.stderr
    headline = result.stdout.splitlines()[0]
    assert "ABOVE" in headline and "above" in headline
    _, [above, below] = read_report(output)
    assert (above["Machine"], below["Machine"]) == ("ABOVE", "BELOW")
    assert float(above["Predicted total (PPM)"]) == pytest.approx(
        float(below["Predicted total (PPM)"]), rel=1e-10
    )
    assert float(above["Ppk"]) == pytest.approx(-math.sqrt(2) / 3, rel=1e-10)


@pytest.mark.parametrize(
    ("source", "suffix", "column", "fix"),
    [
        pytest.param("raw", "2026-02-30,003,0007,C,1250", "MeasuredAt", "date", id="bad-date"),
        pytest.param("raw", '2026-01-02,003,0007,C,"1,25"', "OD_MM", "decimal", id="bad-number"),
        pytest.param("raw", "2026-01-02,003,0008,C,1250", "PartNo", "spec", id="unmatched-key"),
        pytest.param("raw", "2026-01-02,003,0007,C", "OD_MM", "field", id="missing-cell"),
        pytest.param("specs", "C,0007,1252,1249", "PartNo", "duplicate", id="duplicate-spec"),
        pytest.param("specs", "C,0008,1248,1252", "USL_mm", "greater", id="inverted-spec"),
    ],
)
def test_measurement_reports_bad_export_location_and_preserves_existing_report(
    tmp_path, exports, source, suffix, column, fix
):
    raw, specs = exports
    bad_input = raw if source == "raw" else specs
    original = bad_input.read_bytes()
    bad_line = len(original.splitlines()) + 1
    bad_input.write_bytes(original + f"{suffix}\n".encode())
    output = tmp_path / "existing.csv"
    output.write_bytes(b"earlier,report\n")

    result = run_report(raw, specs, output, "--date-column", "MeasuredAt")

    assert result.returncode == 2
    assert not result.stdout
    diagnostic = result.stderr.casefold()
    assert bad_input.name in diagnostic and f"line {bad_line}, column " in diagnostic
    assert column.casefold() in diagnostic and fix in diagnostic
    assert output.read_bytes() == b"earlier,report\n"


@pytest.mark.parametrize(
    ("contents", "column", "fix"),
    [
        pytest.param("Machine,PartNo,SpecRev,X\n", "OD_mm", "header", id="missing-header"),
        pytest.param("Machine,PartNo,SpecRev,OD_mm\n\n", "OD_mm", "measurement", id="no-data"),
    ],
)
def test_measurement_reports_incomplete_input(tmp_path, exports, contents, column, fix):
    raw, specs = exports
    raw.write_text(contents, encoding="utf-8")
    output = tmp_path / "never-created.csv"
    result = run_report(raw, specs, output)

    assert result.returncode == 2 and not result.stdout
    diagnostic = result.stderr.casefold()
    assert raw.name in diagnostic and "line " in diagnostic and "column" in diagnostic
    assert column.casefold() in diagnostic and fix in diagnostic
    assert not output.exists()


def test_measurement_report_explains_required_unit(tmp_path, exports):
    raw, specs = exports
    output = tmp_path / "report.csv"
    result = run_cli(
        raw,
        "--specs",
        specs,
        "--group-by",
        "Machine",
        "PartNo",
        "SpecRev",
        "--spec-key",
        "PartNo",
        "SpecRev",
        "--value-column",
        "OD_mm",
        "--output",
        output,
    )

    assert result.returncode == 2 and not result.stdout
    assert not output.exists()
    assert "--specs requires --unit" in result.stderr
    assert raw.name in result.stderr and specs.name in result.stderr
    assert "--unit mm" in result.stderr
    help_text = " ".join(run_cli("--help").stdout.split())
    assert "measurement unit shared by the values and limits (required with --specs)" in help_text


@pytest.mark.parametrize(
    ("options", "output_name", "diagnostic"),
    [
        pytest.param(("--details",), "report.csv", "--details", id="model-options"),
        pytest.param(("--spec-key", "SerialNo"), "report.csv", "--group-by", id="incomplete-key"),
        pytest.param((), "report.txt", ".md", id="unsupported-output"),
        pytest.param((), "gage-export.csv", "input", id="raw-overwrite"),
        pytest.param((), "drawing-specs.csv", "input", id="spec-overwrite"),
    ],
)
def test_measurement_report_rejects_invalid_options_and_keeps_inputs(
    tmp_path, exports, options, output_name, diagnostic
):
    raw, specs = exports
    original = raw.read_bytes(), specs.read_bytes()
    output = tmp_path / output_name
    result = run_report(raw, specs, output, *options)

    assert result.returncode == 2 and not result.stdout
    assert diagnostic in result.stderr.casefold()
    assert (raw.read_bytes(), specs.read_bytes()) == original
    if output not in exports:
        assert not output.exists()


@pytest.fixture
def recheck_exports(tmp_path):
    raw = tmp_path / "rolling.csv"
    raw.write_text(
        " TIMEstamp , MACHINE , shifT , workORDER ,PartNo,SpecRev,SerialNo,OD_mm\n"
        '2025-12-28,002,A,00016,0007,D,00008,"1,248"\n'
        '2025-12-29,002,A,00017,0007,C,00009,"1,248"\n'
        '12/30/2025 08:05:00,002,A,00017,0007,C,00010,"1,249"\n'
        "\n"
        '2025/12/31 22:30:00,002,B,00018,0007,C,00011,"1,251"\n'
        '2026-01-04T23:30:00-08:00,002,B,00018,0007,C,00012,"1,252.125"\n'
        '2026-01-05,002,A,00019,0007,C,00013,"1,250"\n',
        encoding="utf-8-sig",
    )
    specs = tmp_path / "limits.csv"
    specs.write_text(
        ' partno , SPECREV, LSL_mm,USL_MM\n0007,C,"1,249","1,251"\n0007,D,1249,1253\n',
        encoding="utf-8-sig",
    )
    return raw, specs


def test_recheck_csv_keeps_trace_keys_and_only_lists_actual_breaches(
    tmp_path, recheck_exports, monkeypatch
):
    monkeypatch.setenv("LC_ALL", "C")
    monkeypatch.setenv("PYTHONCOERCECLOCALE", "0")
    monkeypatch.setenv("PYTHONUTF8", "0")
    output = tmp_path / "recheck.csv"
    result = run_report(
        *recheck_exports, output, "--date-column", "timestamp", "--recheck", encoding="ascii"
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines()[0] == "3 of 6 readings outside limits (2 below, 1 above)."
    assert output.read_bytes().startswith(b"\xef\xbb\xbf")
    headings = (
        "Week,Machine,PartNo,SpecRev,Shift,WorkOrder,SerialNo,Timestamp,"
        "Reading (OD_mm),Lower limit,Upper limit,Outside limit,Unit"
    )
    assert output.read_text(encoding="utf-8-sig").splitlines() == [
        headings,
        "2025-W52,002,0007,D,A,00016,00008,2025-12-28,1248,1249,1253,Below,mm",
        "2026-W01,002,0007,C,A,00017,00009,2025-12-29,1248,1249,1251,Below,mm",
        "2026-W01,002,0007,C,B,00018,00012,2026-01-04T23:30:00-08:00,1252.125,1249,1251,Above,mm",
    ]


def test_recheck_markdown_uses_selected_iso_week_and_lists_run_details_once(
    tmp_path, recheck_exports
):
    output = tmp_path / "recheck.md"
    result = run_report(
        *recheck_exports, output, "--date-column", "timestamp", "--week", "2026-W01", "--recheck"
    )

    assert result.returncode == 0, result.stderr
    headline, destination = result.stdout.splitlines()
    assert headline == "2 of 4 readings outside limits (1 below, 1 above) in 2026-W01."
    assert destination.startswith("Wrote ") and Path(destination.removeprefix("Wrote ")) == output
    document = output.read_text(encoding="utf-8")
    assert document.startswith(headline + "\n")
    assert document.count("2026-W01") == 1
    assert "rolling.csv" in document and "limits.csv" in document and document.count(" mm") == 1
    table = [line for line in document.splitlines() if line.startswith("|")]
    assert len(table) == 4 and all(line.count("|") == 12 for line in table)
    assert table[0].startswith("| Machine |") and "| Unit |" not in table[0]
    assert "| 00009 | 2025-12-29 | 1248 | 1249 | 1251 | Below |" in table[2]
    assert "| 00012 | 2026-01-04T23:30:00-08:00 | 1252.125 | 1249 | 1251 | Above |" in table[3]


def test_recheck_markdown_keeps_week_keys_without_a_week_filter(tmp_path, recheck_exports):
    output = tmp_path / "recheck.md"
    result = run_report(*recheck_exports, output, "--date-column", "timestamp", "--recheck")

    assert result.returncode == 0, result.stderr
    document = output.read_text(encoding="utf-8")
    table = [line for line in document.splitlines() if line.startswith("|")]
    assert len(table) == 5 and all(line.count("|") == 13 for line in table)
    assert [line.split("|")[1].strip() for line in table] == [
        "Week",
        "---",
        "2025-W52",
        "2026-W01",
        "2026-W01",
    ]


@pytest.mark.parametrize("linked_directory", ["none", "report", "recheck"])
def test_handoff_shows_recheck_csv_path_relative_to_markdown(
    tmp_path, recheck_exports, monkeypatch, linked_directory
):
    output = tmp_path / "exports" / "reports" / "handoff.md"
    companion = tmp_path / "exports" / "recheck_lists" / "r.CSV"
    output.parent.mkdir(parents=True)
    companion.parent.mkdir()
    if linked_directory != "none":
        alias = tmp_path / "alias"
        target = output if linked_directory == "report" else companion
        try:
            alias.symlink_to(target.parent, target_is_directory=True)
        except (NotImplementedError, OSError) as error:
            pytest.skip(f"Directory symlinks are unavailable: {error}")
        if linked_directory == "report":
            output = alias / output.name
        else:
            companion = alias / companion.name
    monkeypatch.chdir(tmp_path)
    result = run_report(
        *recheck_exports,
        output.relative_to(tmp_path),
        "--date-column",
        "timestamp",
        "--week",
        "2026-W01",
        "--handoff",
        "--recheck-output",
        companion,
    )

    assert result.returncode == 0, result.stderr
    assert companion.is_file()
    prefix = "Recheck list: "
    reference = next(
        line for line in output.read_text(encoding="utf-8").splitlines() if line.startswith(prefix)
    )
    relative_path = Path(html.unescape(reference.removeprefix(prefix).removesuffix(".")))
    assert relative_path == Path("..", "recheck_lists", "r.CSV")
    assert (output.parent.resolve() / relative_path).samefile(companion)


def test_ranking_only_models_readings_in_requested_iso_week(tmp_path, recheck_exports):
    raw, specs = recheck_exports
    specs.write_text("PartNo,SpecRev,LSL_mm,USL_mm\n0007,C,1249,1251\n", encoding="utf-8")
    output = tmp_path / "rank.csv"
    result = run_report(raw, specs, output, "--date-column", "timestamp", "--week", "2026-W01")

    assert result.returncode == 0, result.stderr
    assert result.stdout.startswith("Highest predicted total: 2026-W01 / 002 / 0007 / C,")
    _, [row] = read_report(output)
    values = [1248, 1249, 1251, 1252.125]
    center, sd = statistics.mean(values), statistics.stdev(values)
    expected_ppm = 1e6 * (ndtr((1249 - center) / sd) + ndtr((center - 1251) / sd))
    assert row["Sample count"] == "4" and row["Observed total"] == "2"
    assert float(row["Predicted total (PPM)"]) == pytest.approx(expected_ppm, rel=1e-10)


def test_recheck_writes_header_when_all_readings_in_week_are_within_limits(
    tmp_path, recheck_exports
):
    output = tmp_path / "recheck.csv"
    result = run_report(
        *recheck_exports, output, "--date-column", "timestamp", "--week", "2026-W02", "--recheck"
    )

    assert result.returncode == 0, result.stderr
    assert (
        result.stdout.splitlines()[0]
        == "0 of 1 readings outside limits (0 below, 0 above) in 2026-W02."
    )
    headings, rows = read_report(output)
    assert "SerialNo" in headings and not rows


def test_recheck_keeps_shift_once_when_it_is_also_a_group_key(tmp_path, recheck_exports):
    output = tmp_path / "recheck.csv"
    result = run_report(
        *recheck_exports,
        output,
        "--date-column",
        "timestamp",
        "--recheck",
        "--group-by",
        "Machine",
        "PartNo",
        "SpecRev",
        "Shift",
    )

    assert result.returncode == 0, result.stderr
    headings, rows = read_report(output)
    assert [name for name in headings if name.casefold() == "shift"] == ["Shift"]
    assert [row["Shift"] for row in rows] == ["A", "A", "B"]


@pytest.fixture
def custom_trace_exports(recheck_exports):
    raw, specs = recheck_exports
    original = raw.read_text(encoding="utf-8-sig")
    raw.write_text(
        original.replace("shifT , workORDER", "Shift Code , JobNo").replace("SerialNo", "PieceID"),
        encoding="utf-8-sig",
    )
    return raw, specs


@pytest.mark.parametrize("suffix", ["csv", "md"])
def test_custom_trace_headers_keep_source_keys(tmp_path, custom_trace_exports, monkeypatch, suffix):
    monkeypatch.setenv("LC_ALL", "C")
    monkeypatch.setenv("PYTHONCOERCECLOCALE", "0")
    monkeypatch.setenv("PYTHONUTF8", "0")
    monkeypatch.chdir(tmp_path)
    output = tmp_path / f"recheck.{suffix}"
    result = run_report(
        *custom_trace_exports,
        output.name,
        "--date-column",
        "timestamp",
        "--week",
        "2026-W01",
        "--recheck",
        "--trace-columns",
        " shift code ",
        "JOBNO",
        "pieceid",
        "--group-by",
        "Machine",
        "PartNo",
        "SpecRev",
        "SHIFT CODE",
        encoding="ascii",
    )

    assert result.returncode == 0, result.stderr
    headline, destination = result.stdout.splitlines()
    # Of 1248, 1249, 1251 and 1252.125, only the first and last are outside [1249, 1251].
    assert headline == "2 of 4 readings outside limits (1 below, 1 above) in 2026-W01."
    assert destination.startswith("Wrote ")
    assert Path(destination.removeprefix("Wrote ")) == Path(output.name)
    if suffix == "csv":
        assert output.read_bytes().startswith(b"\xef\xbb\xbf")
        headings, rows = read_report(output)
        assert headings[:7] == [
            "Week",
            "Machine",
            "PartNo",
            "SpecRev",
            "Shift Code",
            "JobNo",
            "PieceID",
        ]
        assert [
            (row["Shift Code"], row["JobNo"], row["PieceID"], row["Outside limit"]) for row in rows
        ] == [("A", "00017", "00009", "Below"), ("B", "00018", "00012", "Above")]
    else:
        table = [
            line for line in output.read_text(encoding="utf-8").splitlines() if line.startswith("|")
        ]
        assert table[0].startswith("| Machine | PartNo | SpecRev | Shift Code | JobNo | PieceID |")
        assert table[0].count("Shift Code") == 1
        assert "| A | 00017 | 00009 | 2025-12-29 | 1248 | 1249 | 1251 | Below |" in table[2]
        assert "| B | 00018 | 00012 |" in table[3] and table[3].endswith("| Above |")


@pytest.mark.parametrize(
    ("selection", "diagnostic"),
    [
        (("Shift Code", "OrderID", "PieceID"), "column 'OrderID': missing required column"),
        (("Shift Code", "JobNo", "jobno"), "select distinct headers"),
        (("Shift Code", "JobNo", "OD_mm"), "Use a different header for the reading or date"),
        (("Shift Code", "JobNo", "Unit"), "column 'Unit': reserved recheck header"),
    ],
)
def test_custom_trace_rejects_invalid_headers(
    tmp_path, custom_trace_exports, selection, diagnostic
):
    raw, specs = custom_trace_exports
    if "Unit" in selection:
        header, *rows = raw.read_text(encoding="utf-8-sig").splitlines()
        unit_rows = [f"{row},mm" if row else row for row in rows]
        raw.write_text("\n".join([f"{header},Unit", *unit_rows]) + "\n", encoding="utf-8-sig")
    output = tmp_path / "recheck.csv"
    result = run_report(
        raw, specs, output, "--date-column", "timestamp", "--recheck", "--trace-columns", *selection
    )

    assert result.returncode == 2 and not result.stdout
    assert "rolling.csv: line 1, column " in result.stderr and diagnostic in result.stderr
    assert not output.exists()


def test_recheck_accepts_a_single_trace_header(tmp_path, custom_trace_exports):
    output = tmp_path / "recheck.csv"
    result = run_report(
        *custom_trace_exports,
        output,
        "--date-column",
        "timestamp",
        "--recheck",
        "--trace-columns",
        "PieceID",
    )

    assert result.returncode == 0, result.stderr
    headings, rows = read_report(output)
    assert headings[:6] == ["Week", "Machine", "PartNo", "SpecRev", "PieceID", "Timestamp"]
    assert [row["PieceID"] for row in rows] == ["00008", "00009", "00012"]


def test_custom_trace_requires_recheck(tmp_path, custom_trace_exports):
    output = tmp_path / "rank.csv"
    result = run_report(
        *custom_trace_exports, output, "--trace-columns", "Shift Code", "JobNo", "PieceID"
    )

    assert result.returncode == 2 and not result.stdout
    assert "Use --trace-columns with --recheck." in result.stderr
    assert not output.exists()


def test_custom_trace_reports_missing_key_on_outside_row(tmp_path, custom_trace_exports):
    raw, specs = custom_trace_exports
    original = raw.read_text(encoding="utf-8-sig")
    raw.write_text(original.replace(",00009,", ",,"), encoding="utf-8-sig")
    output = tmp_path / "recheck.md"
    output.write_text("Earlier report.\n", encoding="utf-8")
    result = run_report(
        raw,
        specs,
        output,
        "--date-column",
        "timestamp",
        "--recheck",
        "--trace-columns",
        "Shift Code",
        "JobNo",
        "PieceID",
    )

    assert result.returncode == 2 and not result.stdout
    assert "rolling.csv: line 3, column 'PieceID': enter a key value." in result.stderr
    assert output.read_text(encoding="utf-8") == "Earlier report.\n"


@pytest.mark.parametrize(
    ("options", "diagnostic"),
    [
        (("--recheck",), "--date-column"),
        (("--week", "2026-W01"), "--date-column"),
        (("--date-column", "timestamp", "--week", "2026-W1"), "YYYY-Www"),
        (("--date-column", "timestamp", "--week", "2025-W53"), "YYYY-Www"),
        (("--date-column", "timestamp", "--week", "2026-W03"), "column 'TIMEstamp'"),
    ],
)
def test_week_and_recheck_reject_invalid_requests(tmp_path, recheck_exports, options, diagnostic):
    output = tmp_path / "report.csv"
    result = run_report(*recheck_exports, output, *options)

    assert result.returncode == 2 and not result.stdout
    assert diagnostic in result.stderr
    assert not output.exists()


def test_recheck_rejects_missing_serial_on_an_outside_reading(tmp_path, recheck_exports):
    raw, specs = recheck_exports
    raw.write_text(
        raw.read_text(encoding="utf-8-sig").replace(",00009,", ",,"), encoding="utf-8-sig"
    )
    output = tmp_path / "recheck.csv"
    output.write_text("earlier report\n", encoding="utf-8")
    result = run_report(
        raw, specs, output, "--date-column", "timestamp", "--week", "2026-W01", "--recheck"
    )

    assert result.returncode == 2 and not result.stdout
    assert "rolling.csv" in result.stderr and "line 3, column 'SerialNo'" in result.stderr
    assert "enter a key value" in result.stderr
    assert output.read_text(encoding="utf-8") == "earlier report\n"


def test_inline_narrow_tolerance_preserves_mean_in_csv(tmp_path):
    raw = tmp_path / "interferometer-travel.csv"
    raw.write_text(
        "Station,Axis,Travel_pm,Nominal,LowTol,HighTol\n"
        'Interferometer-2,X,"1,234,567,890,121","1,234,567,890,125",-2,4\n'
        'Interferometer-2,X,"1,234,567,890,127","1,234,567,890,125",-2,4\n'
        'Interferometer-2,X,"1,234,567,890,133","1,234,567,890,125",-2,4\n',
        encoding="utf-8",
    )
    output = tmp_path / "travel-report.csv"

    result = run_cli(
        raw,
        "--group-by",
        "Station",
        "Axis",
        "--value-column",
        "Travel_pm",
        "--unit",
        "pm",
        "--output",
        output,
    )

    assert result.returncode == 0, result.stderr
    _, [row] = read_report(output)
    assert row["Lower limit"] == "1234567890123"
    assert row["Upper limit"] == "1234567890129"
    assert row["Mean"] == "1234567890127"
    assert row["Sample SD"] == "6"
    assert row["Observed below"] == row["Observed above"] == "1"
    assert float(row["Ppk"]) == pytest.approx(1 / 9)
