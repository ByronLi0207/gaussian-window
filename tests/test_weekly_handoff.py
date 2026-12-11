import csv
import html
import math
import os
import subprocess
import sys
from decimal import Decimal
from pathlib import Path
from statistics import NormalDist

import pytest

from gaussian_window._measurement_report import summarize_group, write_report


def run_cli(*options, combine_output=False, encoding="utf-8"):
    return subprocess.run(
        [sys.executable, "-m", "gaussian_window", *map(str, options)],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT if combine_output else subprocess.PIPE,
        check=False,
        encoding=encoding,
        env=os.environ | {"PYTHONIOENCODING": encoding},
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
        '"1,250",000009,WO-P,G-02,S-P,0007,2026-12-10T16:00:00,B,C,PENDING\n'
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


def run_weekly(
    exports, output, *options, date=True, week=True, combine_output=False, encoding="utf-8"
):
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
        combine_output=combine_output,
        encoding=encoding,
    )


def test_inline_report_capture_uses_utf8_under_legacy_parent(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONIOENCODING", "cp1252")
    raw = tmp_path / "gage-export.csv"
    machine = "Gage-\u00b5-\u03a9"
    raw.write_bytes(
        (
            '\ufeff" mAcHiNe "," lower limit "," UsL "," oD_mm ",Stamp\r\n'
            f'"{machine}","1,249.50","1,251.50","1,249.00",2026-12-07T08:30:00\r\n'
            "\r\n"
            f'"{machine}","1,249.50","1,251.50","1,250.00",2026-12-07T08:35:00\r\n'
            f'"{machine}","1,249.50","1,251.50","1,251.00",2026-12-07T08:40:00\r\n'
        ).encode()
    )
    output = tmp_path / "gage-report.csv"
    result = run_cli(
        raw,
        "--group-by",
        "Machine",
        "--value-column",
        "OD_mm",
        "--date-column",
        "Stamp",
        "--unit",
        "mm",
        "--output",
        output,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines()[0] == (
        f"Highest predicted total: 2026-W50 / {machine}, 375345 PPM (mostly below the lower limit)."
    )
    assert "Limit columns in gage-export.csv: lower limit, UsL." in result.stdout.splitlines()
    with output.open(encoding="utf-8-sig", newline="") as stream:
        [row] = csv.DictReader(stream)
    assert (row["Week"], row["mAcHiNe"], row["Sample count"]) == ("2026-W50", machine, "3")
    assert (row["Lower limit"], row["Upper limit"], row["Observed below"]) == (
        "1249.50",
        "1251.50",
        "1",
    )


def test_weekly_csv_keeps_spc_observed_counts_and_fitted_values(tmp_path, exports, monkeypatch):
    monkeypatch.setenv("LC_ALL", "C")
    monkeypatch.setenv("PYTHONUTF8", "0")
    monkeypatch.chdir(tmp_path)
    scored = tmp_path / "weekly.csv"
    result = run_weekly(exports, scored.name, "--spc-status", exports[-1], encoding="ascii")

    assert result.returncode == 0, result.stderr
    conclusion, _, destination = result.stdout.splitlines()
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
    assert float(rows["007"]["Predicted total (PPM)"]) > 0
    assert float(rows["PENDING"]["Predicted total (PPM)"]) > 0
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
    assert lines[0] == "3 of 10 readings outside limits (1 below, 2 above)."
    assert lines[-1].startswith("Wrote ") and Path(lines[-1].removeprefix("Wrote ")) == output
    document = html.unescape(output.read_text(encoding="utf-8"))
    preamble, _, _ = document.partition("| Cell |")
    assert all(path.name in preamble for path in exports)
    assert "mm" in preamble
    assert "Confirmed after checking that the process is stable" in preamble
    assert "normal distribution fits the readings" in preamble
    assert document.count("2026-W50") == 1
    assert "3 of 10 readings outside limits (1 below, 2 above)" in document
    group_summary = document.split("## Group summary\n\n")[1].split("\n## Readings to recheck")[0]
    headings, _, *summary_lines = group_summary.strip().splitlines()
    assert headings == (
        "| Cell | Item | DrawingRev | ShiftCode | Lower limit | Upper limit | "
        "Outside / checked (below, above) | Predicted total (PPM) | Ppk | SPC review |"
    )
    cells = [line.strip("|").strip().split(" | ") for line in summary_lines]
    assert [row[0] for row in cells] == ["MISSING", "007", "LATHE-é", "PENDING"]
    groups = {row[0]: row[4:] for row in cells}
    assert groups["007"] == ["1249", "1252", "1/3 (0, 1)", "—", "—", "Out of control"]
    assert groups["PENDING"] == ["1249", "1252", "0/2 (0, 0)", "—", "—", "Pending"]
    assert groups["MISSING"] == ["1249", "1252", "1/1 (0, 1)", "—", "—", "Pending"]
    lower, upper, observed, ppm, ppk, status = groups["LATHE-é"]
    assert (lower, upper, observed, status) == ("1249", "1252", "1/4 (1, 0)", "Confirmed")
    fitted = NormalDist.from_samples([1248, 1249, 1250, 1251])
    expected_ppm = (fitted.cdf(1249) + 1 - fitted.cdf(1252)) * 1_000_000
    expected_ppk = min(fitted.mean - 1249, 1252 - fitted.mean) / (3 * fitted.stdev)
    assert float(ppm.split()[0]) == pytest.approx(expected_ppm, abs=0.5)
    assert float(ppk) == pytest.approx(expected_ppk, abs=0.0005)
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
    assert "| Ppk | SPC review |" in document
    assert document.count("| — | — | Pending |") == 3
    assert "2 of 6 readings outside limits (1 below, 1 above)" in document
    assert "000001" not in document


def test_handoff_prints_observations_before_warnings(tmp_path, exports):
    first, second, _, spc = exports
    second.write_bytes(first.read_bytes())
    output = tmp_path / "handoff.md"
    result = run_weekly(
        exports,
        output,
        "--handoff",
        "--spc-status",
        spc,
        "--trace-columns",
        "PieceID",
        combine_output=True,
    )

    assert result.returncode == 0, result.stdout
    conclusion, destination, *warnings = result.stdout.splitlines()
    assert conclusion == "4 of 10 readings outside limits (2 below, 2 above)."
    assert destination == f"Wrote {output}"
    assert any("identical contents" in warning for warning in warnings)
    assert any("matches no readings group" in warning for warning in warnings)


def test_handoff_prints_collected_warnings_before_error(tmp_path, exports):
    first, second, specs, _ = exports
    second.write_bytes(first.read_bytes())
    specs.write_text("Item,DrawingRev,LSL_mm,USL_mm\n0008,C,1249,1252\n", encoding="utf-8-sig")
    result = run_weekly(exports, tmp_path / "handoff.md", "--handoff", "--trace-columns", "PieceID")

    assert result.returncode == 2
    assert not result.stdout
    diagnostics = result.stderr.splitlines()
    assert len(diagnostics) == 2, result.stderr
    warning, error = diagnostics
    assert warning.startswith("gaussian-window: warning: ")
    assert f"{second.name} has identical contents to " in warning
    assert f"{first.name}. Both files count" in warning
    assert f"{first.name}: line 2" in error and "no specification" in error


def test_handoff_can_send_one_recheck_csv_to_excel(tmp_path, exports, monkeypatch):
    monkeypatch.setenv("LC_ALL", "C")
    monkeypatch.setenv("PYTHONCOERCECLOCALE", "0")
    monkeypatch.setenv("PYTHONUTF8", "0")
    output = tmp_path / "handoff.md"
    companion = tmp_path / "rechecks.csv"
    traces = ("--trace-columns", "JobNo", "PieceID", "SampleID", "GageID")
    result = run_weekly(
        exports,
        output,
        "--spc-status",
        exports[-1],
        "--handoff",
        "--recheck-output",
        companion,
        *traces,
        encoding="ascii",
    )

    assert result.returncode == 0, result.stderr
    conclusion, *destinations = result.stdout.splitlines()
    assert conclusion == "3 of 10 readings outside limits (1 below, 2 above)."
    assert all(line.startswith("Wrote ") for line in destinations)
    assert [Path(line.removeprefix("Wrote ")) for line in destinations] == [output, companion]
    document = html.unescape(output.read_text(encoding="utf-8"))
    assert companion.name in document and conclusion in document
    assert "## Group summary" in document
    assert "| PieceID |" not in document and "000001" not in document

    assert companion.read_bytes().startswith(b"\xef\xbb\xbf")
    headings = (
        "Week,Cell,Item,DrawingRev,ShiftCode,JobNo,PieceID,SampleID,GageID,Timestamp,"
        "Reading (OD_mm),Lower limit,Upper limit,Outside limit,Unit"
    )
    assert companion.read_text(encoding="utf-8-sig").splitlines() == [
        headings,
        "2026-W50,LATHE-é,0007,C,A,WO-A,000001,S-A,G-01,2026-12-07T06:00:00,1248,1249,1252,Below,mm",
        "2026-W50,MISSING,0007,C,A,WO-M,000005,S-M,G-01,2026-12-11,1253,1249,1252,Above,mm",
        "2026-W50,007,0007,C,B,WO-B,000008,S-B,G-02,2026-12-09T16:00:00,1253,1249,1252,Above,mm",
    ]
    standalone = tmp_path / "standalone.csv"
    standalone_result = run_weekly(exports, standalone, "--recheck", *traces, encoding="ascii")
    assert standalone_result.returncode == 0, standalone_result.stderr
    assert companion.read_bytes() == standalone.read_bytes()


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


@pytest.mark.parametrize("write_companion", [False, True])
def test_invalid_second_export_leaves_existing_handoff_in_place(tmp_path, exports, write_companion):
    second = exports[1]
    with second.open("a", encoding="utf-8") as stream:
        stream.write('"12,45",000011,WO-B,G-02,S-B,0007,2026-12-12,B,C,007\n')
    output = tmp_path / "handoff.md"
    output.write_bytes(b"previous report\n")
    companion = tmp_path / "rechecks.csv"
    if write_companion:
        companion.write_bytes(b"previous rechecks\n")
    result = run_weekly(
        exports,
        output,
        "--handoff",
        "--trace-columns",
        "ShiftCode",
        "JobNo",
        "PieceID",
        *(("--recheck-output", companion) if write_companion else ()),
    )

    assert result.returncode == 2
    assert not result.stdout
    assert f"{second}: line 7, column 'OD_MM'" in result.stderr
    assert "thousands" in result.stderr.casefold()
    assert output.read_bytes() == b"previous report\n"
    if write_companion:
        assert companion.read_bytes() == b"previous rechecks\n"


def test_companion_requires_handoff(tmp_path, exports):
    companion = tmp_path / "rechecks.csv"
    result = run_cli(exports[0], "--recheck-output", companion)

    assert result.returncode == 2
    assert "--recheck-output" in result.stderr and "--handoff" in result.stderr
    assert not result.stdout and not companion.exists()


@pytest.mark.parametrize("name", ["rechecks.md", "missing/rechecks.csv", "folder.csv"])
def test_invalid_companion_destination_preserves_weekly_report(tmp_path, exports, name):
    output = tmp_path / "handoff.md"
    output.write_bytes(b"previous report\n")
    (tmp_path / "folder.csv").mkdir()
    companion = tmp_path / name
    result = run_weekly(
        exports, output, "--handoff", "--recheck-output", companion, "--trace-columns", "PieceID"
    )

    assert result.returncode == 2
    assert not result.stdout
    assert companion.name in result.stderr or "--recheck-output" in result.stderr
    assert not companion.is_file()
    assert output.read_bytes() == b"previous report\n"


@pytest.mark.parametrize("input_index", [0, 1, 2, 3])
def test_companion_rejects_input_paths(tmp_path, exports, input_index):
    output = tmp_path / "handoff.md"
    companion = exports[input_index]
    original = companion.read_bytes()
    result = run_weekly(
        exports,
        output,
        "--handoff",
        "--recheck-output",
        companion,
        "--spc-status",
        exports[-1],
        "--trace-columns",
        "PieceID",
    )

    assert result.returncode == 2
    assert not result.stdout
    assert str(companion) in result.stderr and "input" in result.stderr
    assert companion.read_bytes() == original
    assert not output.exists()


def test_handoff_rejects_aliased_companion(tmp_path, exports):
    output = tmp_path / "handoff.md"
    output.write_bytes(b"previous report\n")
    companion = tmp_path / "rechecks.csv"
    companion.hardlink_to(output)
    result = run_weekly(
        exports, output, "--handoff", "--recheck-output", companion, "--trace-columns", "PieceID"
    )

    assert result.returncode == 2
    assert not result.stdout
    assert "different" in result.stderr
    assert output.read_bytes() == companion.read_bytes() == b"previous report\n"


@pytest.mark.parametrize("previous_companion", [None, b"previous rechecks\n"])
def test_handoff_restores_outputs_if_markdown_replace_fails(
    tmp_path, monkeypatch, previous_companion
):
    output = tmp_path / "handoff.md"
    output.write_bytes(b"previous report\n")
    companion = tmp_path / "rechecks.csv"
    if previous_companion is not None:
        companion.write_bytes(previous_companion)
    replace = Path.replace

    def fail_markdown_replace(path, target):
        if target == output:
            raise OSError("simulated Markdown replace failure")
        return replace(path, target)

    monkeypatch.setattr(Path, "replace", fail_markdown_replace)
    key = ("2026-W50", "FILL-01")
    headings = ("Week", "Filler")
    row = summarize_group(
        key, "g", (Decimal(995), Decimal(1005)), [Decimal(1006)], stability="Pending"
    )
    with pytest.raises(OSError, match="simulated Markdown replace failure"):
        write_report(
            output,
            headings,
            [row],
            recheck=((*headings, "Outside limit"), [(*key, "Above")], 1),
            recheck_output=companion,
        )

    assert output.read_bytes() == b"previous report\n"
    if previous_companion is None:
        assert set(tmp_path.iterdir()) == {output}
    else:
        assert companion.read_bytes() == previous_companion
        assert set(tmp_path.iterdir()) == {output, companion}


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
