import csv
import html
import math
import subprocess
import sys
from pathlib import Path

import pytest


def run_cli(*options):
    return subprocess.run(
        [sys.executable, "-m", "gaussian_window", *map(str, options)],
        capture_output=True,
        check=False,
        text=True,
        encoding="utf-8",
    )


@pytest.fixture
def exports(tmp_path):
    first = tmp_path / "shift-A.csv"
    first.write_text(
        " Stamp ,Cell,Item,DrawingRev,ShiftCode,JobNo,PieceID,SampleID,GageID, OD_mm \n"
        '2026-12-07T06:00:00,LATHE-é,0007,C,A,WO-A,000001,S-A,G-01,"1,248"\n'
        '12/08/2026 06:05,LATHE-é,0007,C,A,WO-A,000002,S-A,G-01,"1,249"\n'
        '\n2026/12/09,LATHE-é,0007,C,A,WO-A,000003,S-A,G-01,"1,250"\n'
        '2026-12-10,LATHE-é,0007,C,A,WO-A,000004,S-A,G-01,"1,251"\n'
        '2026-12-11,MISSING,0007,C,A,WO-M,000005,S-M,G-01,"1,253"\n'
        '2026-12-06,LATHE-é,0007,C,A,WO-OLD,999999,S-OLD,G-01,"1,257"\n',
        encoding="utf-8-sig",
    )
    second = tmp_path / "shift-B.csv"
    second.write_text(
        " OD_MM ,pieceid, jobno,gAgeID,SaMpLeId, item ,stamp,shiftcode,drawingrev, cell\n"
        '"1,249",000006,WO-B,G-02,S-B,0007,2026-12-07T16:00:00,B,C,007\n'
        '"1,251",000007,WO-B,G-02,S-B,0007,2026-12-08T16:00:00,B,C,007\n'
        '"1,253",000008,WO-B,G-02,S-B,0007,2026-12-09T16:00:00,B,C,007\n'
        '"1,252",000009,WO-P,G-02,S-P,0007,2026-12-10T16:00:00,B,C,PENDING\n'
        '"1,252",000010,WO-P,G-02,S-P,0007,2026-12-11T16:00:00,B,C,PENDING\n',
        encoding="utf-8-sig",
    )
    specs = tmp_path / "limits.csv"
    specs.write_text(
        'item, DrawingRev ,LSL_mm,USL_mm\n0007,C,"1,249","1,252"\n',
        encoding="utf-8-sig",
    )
    spc = tmp_path / "spc.csv"
    spc.write_text(
        " STATus , shiftcode ,DRAWINGrev, item ,CeLL\n"
        "  cONFIRMED ,A,C,0007,LATHE-é\n"
        "\nOUT OF CONTROL,B,C,0007,007\n"
        "pending,B,C,0007,PENDING\n",
        encoding="utf-8-sig",
    )
    return first, second, specs, spc


def run_weekly(exports, output, *options, date=True, week=True):
    first, second, specs, _ = exports
    return run_cli(
        first,
        "--readings",
        second,
        "--specs",
        specs,
        "--group-by",
        "Cell",
        "Item",
        "DrawingRev",
        "ShiftCode",
        "--spec-key",
        "Item",
        "DrawingRev",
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
        *(("--date-column", "Stamp") if date else ()),
        *(("--week", "2026-W50") if week else ()),
        *options,
    )


def test_weekly_csv_keeps_spc_observed_counts_and_fitted_values(tmp_path, exports, monkeypatch):
    monkeypatch.setenv("LC_ALL", "C")
    monkeypatch.setenv("PYTHONUTF8", "0")
    monkeypatch.setenv("PYTHONIOENCODING", "ascii")
    monkeypatch.chdir(tmp_path)
    scored = tmp_path / "weekly.csv"
    result = run_weekly(exports, scored.name, "--spc-status", exports[-1])

    assert result.returncode == 0, result.stderr
    conclusion, destination = result.stdout.splitlines()
    assert "007" in conclusion and "PPM" in conclusion and "Out of control" in conclusion
    assert destination.startswith("Wrote ") and Path(destination.removeprefix("Wrote ")) == Path(
        scored.name
    )
    assert scored.read_bytes().startswith(b"\xef\xbb\xbf")
    with scored.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        assert reader.fieldnames[-3:] == ["Predicted total (PPM)", "Ppk", "Stability"]
        rows = {row["Cell"]: row for row in reader}
    assert {cell: row["Stability"] for cell, row in rows.items()} == {
        "LATHE-é": "Confirmed",
        "007": "Out of control",
        "MISSING": "Pending",
        "PENDING": "Pending",
    }
    assert all(row["Week"] == "2026-W50" and row["Item"] == "0007" for row in rows.values())
    confirmed = rows["LATHE-é"]
    assert [confirmed[key] for key in ("Sample count", "Observed below", "Observed above")] == [
        "4",
        "1",
        "0",
    ]
    # The mean is 1249.5 and the four squared offsets sum to five.
    sample_sd = math.sqrt(5 / 3)
    below = 500_000 * math.erfc(0.5 / (sample_sd * math.sqrt(2)))
    above = 500_000 * math.erfc(2.5 / (sample_sd * math.sqrt(2)))
    assert float(confirmed["Predicted total (PPM)"]) == pytest.approx(below + above)
    assert float(confirmed["Ppk"]) == pytest.approx(0.5 / (3 * sample_sd))
    assert rows["MISSING"]["Predicted total (PPM)"] == ""
    assert rows["MISSING"]["Observed total"] == "1"

    markdown = tmp_path / "reranked.md"
    reranked = run_cli(scored, "--output", markdown)
    assert reranked.returncode == 0, reranked.stderr
    table = markdown.read_text(encoding="utf-8")
    assert "| Ppk | Stability |" in table
    assert "| LATHE-é | 0007 | C | A |" in table and "| Confirmed |" in table
    assert "| 007 | 0007 | C | B |" in table and "| Out of control |" in table


def test_handoff_writes_both_tables_with_joint_provenance(tmp_path, exports):
    output = tmp_path / "handoff.md"
    result = run_weekly(
        exports,
        output,
        "--spc-status",
        exports[-1],
        "--handoff",
        "--trace-columns",
        "ShiftCode",
        "JobNo",
        "PieceID",
        "SampleID",
        "GageID",
    )

    assert result.returncode == 0, result.stderr
    assert not result.stderr
    lines = result.stdout.splitlines()
    assert "PPM" in lines[0] or "outside limits" in lines[0]
    assert lines[-1].startswith("Wrote ") and Path(lines[-1].removeprefix("Wrote ")) == output
    document = html.unescape(output.read_text(encoding="utf-8"))
    preamble, _, _ = document.partition("| Cell |")
    assert all(path.name in preamble for path in exports)
    assert "mm" in preamble
    assert document.count("2026-W50") == 1
    assert "3 of 10 readings outside limits (1 below, 2 above)" in document
    assert "| Ppk | Stability |" in document
    assert "| 007 | 0007 | C | B | 1249 | 1252 | 1/3 (0, 1) |" in document
    assert "| JobNo | PieceID | SampleID | GageID | Timestamp | Reading (OD_mm) |" in document
    assert "| LATHE-é | 0007 | C | A | WO-A | 000001 | S-A | G-01 |" in document
    assert "| 007 | 0007 | C | B | WO-B | 000008 | S-B | G-02 |" in document
    assert "999999" not in document
    assert sorted(path.name for path in tmp_path.iterdir()) == sorted(
        path.name for path in (*exports, output)
    )


def test_handoff_without_spc_marks_stability_pending_and_omits_old_readings(tmp_path, exports):
    output = tmp_path / "handoff.md"
    first, second, _, _ = exports
    first.write_text(
        "Stamp,Cell,Item,DrawingRev,ShiftCode,JobNo,PieceID,OD_mm\n"
        '2026-12-06,007,0007,C,A,WO-A,000001,"1,253"\n',
        encoding="utf-8",
    )
    with second.open("a", encoding="utf-8") as stream:
        stream.write('"1,248",000011,WO-B,G-02,S-B,0007,2026-12-12,B,C,MISSING\n')
    result = run_weekly(
        exports, output, "--handoff", "--trace-columns", "ShiftCode", "JobNo", "PieceID"
    )

    assert result.returncode == 0, result.stderr
    document = output.read_text(encoding="utf-8")
    assert "| Ppk | Stability |" in document
    assert document.count("| Pending |") == 3
    assert "2 of 6 readings outside limits (1 below, 1 above)" in document
    assert "000001" not in document


def test_weekly_csv_omits_empty_estimates_but_keeps_stability(tmp_path, exports):
    first, second, _, spc = exports
    headers, first_reading, *_ = first.read_text(encoding="utf-8-sig").splitlines()
    first.write_text(f"{headers}\n{first_reading}\n", encoding="utf-8-sig")
    second_header, *_ = second.read_text(encoding="utf-8-sig").splitlines()
    second.write_text(f"{second_header}\n", encoding="utf-8-sig")
    output = tmp_path / "weekly.csv"
    result = run_weekly(exports, output, "--spc-status", spc)

    assert result.returncode == 0, result.stderr
    assert result.stdout.startswith("No group has enough variation for a normal prediction.")
    with output.open(encoding="utf-8-sig", newline="") as stream:
        [row] = csv.DictReader(stream)
    assert "Sample SD" not in row and "Predicted total (PPM)" not in row and "Ppk" not in row
    assert row["Stability"] == "Confirmed" and row["Observed total"] == "1"


def test_spc_matches_keys_with_surrounding_spaces(tmp_path, exports):
    spc = exports[-1]
    spc.write_text(
        'Status,ShiftCode,DrawingRev,Item,Cell\n  Out of CONTROL  ," B ",C, 0007 ," 007  "\n',
        encoding="utf-8-sig",
    )
    output = tmp_path / "weekly.csv"
    result = run_weekly(exports, output, "--spc-status", spc)

    assert result.returncode == 0, result.stderr
    assert not result.stderr
    with output.open(encoding="utf-8-sig", newline="") as stream:
        rows = {row["Cell"]: row["Stability"] for row in csv.DictReader(stream)}
    assert rows["007"] == "Out of control"


@pytest.mark.parametrize("extension", ["csv", "md"])
def test_weekly_lists_each_unmatched_spc_row(tmp_path, exports, extension):
    spc = exports[-1]
    with spc.open("a", encoding="utf-8") as stream:
        stream.write("Out of control,B,C,0007,O07\n\nConfirmed,A,C,0007,OLD-CELL\n")
    output = tmp_path / f"weekly.{extension}"
    result = run_weekly(exports, output, "--spc-status", spc)

    assert result.returncode == 0, result.stderr
    diagnostics = result.stderr.splitlines()
    assert len(diagnostics) == 2
    for message, line, key, decision in zip(
        diagnostics, (6, 8), ("O07", "OLD-CELL"), ("Out of control", "Confirmed"), strict=True
    ):
        assert f"{spc}: line {line}" in message
        assert "column" in message.casefold() and "shiftcode" in message.casefold()
        assert key in message and decision in message and "2026-W50" in message
    if extension == "md":
        document = html.unescape(output.read_text(encoding="utf-8"))
        assert f"{spc.name}: line 6" in document and "O07" in document
        assert f"{spc.name}: line 8" in document and "OLD-CELL" in document
    else:
        with output.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        assert len(rows) == 4 and all(row["Week"] == "2026-W50" for row in rows)


def test_spc_warns_when_trimmed_key_matches_multiple_groups(tmp_path, exports):
    second, spc = exports[1], exports[-1]
    with second.open("a", encoding="utf-8") as stream:
        stream.write('"1,250",000011,WO-B,G-02,S-B,0007,2026-12-12,B,C,"007 "\n')
    spc.write_text(
        'Status,ShiftCode,DrawingRev,Item,Cell\nOut of control,B,C,0007," 007"\n',
        encoding="utf-8-sig",
    )
    output = tmp_path / "weekly.csv"
    result = run_weekly(exports, output, "--spc-status", spc)

    assert result.returncode == 0, result.stderr
    assert f"{spc}: line 2" in result.stderr and "multiple" in result.stderr
    with output.open(encoding="utf-8-sig", newline="") as stream:
        rows = {row["Cell"]: row["Stability"] for row in csv.DictReader(stream)}
    assert rows["007"] == rows["007 "] == "Pending"


@pytest.mark.parametrize(
    ("row", "detail", "hint"),
    [
        ("stable,A,C,0007,MISSING", "status", "confirmed"),
        ("Confirmed,B,C,0007,007", "duplicate", "one"),
        ("Confirmed,B,C,0007, 007 ", "duplicate", "one"),
    ],
)
def test_invalid_spc_reports_location_and_preserves_output(tmp_path, exports, row, detail, hint):
    spc = exports[-1]
    with spc.open("a", encoding="utf-8") as stream:
        stream.write(f"{row}\n")
    output = tmp_path / "weekly.csv"
    output.write_bytes(b"previous report\n")
    result = run_weekly(exports, output, "--spc-status", spc)

    assert result.returncode == 2
    assert not result.stdout
    assert f"{spc}: line 6, column" in result.stderr
    assert detail in result.stderr.casefold() and hint in result.stderr.casefold()
    assert output.read_bytes() == b"previous report\n"


def test_invalid_second_export_leaves_existing_handoff_in_place(tmp_path, exports):
    second = exports[1]
    with second.open("a", encoding="utf-8") as stream:
        stream.write('"12,45",000011,WO-B,G-02,S-B,0007,2026-12-12,B,C,007\n')
    output = tmp_path / "handoff.md"
    output.write_bytes(b"previous report\n")
    result = run_weekly(
        exports, output, "--handoff", "--trace-columns", "ShiftCode", "JobNo", "PieceID"
    )

    assert result.returncode == 2
    assert not result.stdout
    assert f"{second}: line 7, column 'OD_MM'" in result.stderr
    assert "thousands" in result.stderr.casefold()
    assert output.read_bytes() == b"previous report\n"


def test_weekly_rejects_duplicate_inputs_and_output_at_an_input_path(tmp_path, exports):
    first, second, _, spc = exports
    report = tmp_path / "weekly.csv"
    duplicate = run_weekly(exports, report, "--readings", first, "--spc-status", spc)
    assert duplicate.returncode == 2
    assert "List each readings CSV once" in duplicate.stderr
    assert not report.exists()

    original = second.read_bytes()
    overwrite = run_weekly(exports, second, "--spc-status", spc)
    assert overwrite.returncode == 2
    assert "different from the input files" in overwrite.stderr
    assert second.read_bytes() == original


@pytest.mark.parametrize(("source_index", "group", "samples"), [(0, "LATHE-é", 8), (1, "007", 6)])
def test_weekly_warns_about_identical_readings_files(
    tmp_path, exports, source_index, group, samples
):
    source = exports[source_index]
    copy = tmp_path / "copied-shift.csv"
    copy.write_bytes(source.read_bytes())
    output = tmp_path / "weekly.csv"
    result = run_weekly(exports, output, "--readings", copy)

    assert result.returncode == 0, result.stderr
    assert "identical" in result.stderr and "count" in result.stderr
    assert str(source) in result.stderr and str(copy) in result.stderr
    with output.open(encoding="utf-8-sig", newline="") as stream:
        counts = {row["Cell"]: int(row["Sample count"]) for row in csv.DictReader(stream)}
    assert counts[group] == samples


@pytest.mark.parametrize(
    ("suffix", "options", "date", "week", "expected"),
    [
        ("md", ("--spc-status",), True, False, "--week"),
        ("md", ("--recheck", "--spc-status"), True, True, "with a group summary"),
        ("csv", ("--handoff",), True, True, ".md"),
        ("md", ("--handoff",), False, True, "--date-column"),
        ("md", ("--handoff",), True, False, "--week"),
    ],
)
def test_weekly_flags_require_a_compatible_report(
    tmp_path, exports, suffix, options, date, week, expected
):
    path = tmp_path / f"report.{suffix}"
    if "--spc-status" in options:
        options += (exports[-1],)
    result = run_weekly(exports, path, *options, date=date, week=week)

    assert result.returncode == 2
    assert expected in result.stderr
    assert not path.exists()
