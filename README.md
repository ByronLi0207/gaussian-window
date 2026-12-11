# gaussian-window

Estimate what share of parts from a normal process meets inspection limits and how those parts vary.

[Open the calculator](https://byronli0207.github.io/gaussian-window/).

To estimate yield, put the specification limits, process mean and standard deviation in a CSV and [score it](#score-inspection-limits-from-a-csv). The browser calculator gives the mean and variance within a very narrow interval of a standard normal distribution.

## Score inspection limits from a CSV

After [installation](#install), run this command from the checkout to score the [example CSV](examples/inspection-windows.csv).

```sh
gaussian-window examples/inspection-windows.csv --quality
```

```csv
lot,Lower,Upper,Loc,Scale,yield_pct,below_ppm,above_ppm
SH-17,"1,249.50","1,250.50","1,250.00",0.125,99.99366575163337,31.671241833119957,31.671241833119957
SH-18,"1,250.390","1,250.395","1,250.00",0.125,0.011540950544391576,999095.7448001802,788.8456943759683
SH-19,"1,249.70",inf,"1,250.00",0.125,99.18024640753957,8197.535924604279,0.0
```

The output keeps the input columns and appends the estimated percent within spec and the estimated parts per million below and above spec.

SH-18 illustrates very low yield. Its 0.005 mm tolerance band is much narrower than the 0.125 mm process standard deviation and lies above the process mean.

## Install

The package requires Python 3.11 or newer and installs NumPy.

On macOS or Linux, create and activate a virtual environment before installing.
If `python3 --version` reports a version below 3.11, install Python 3.11 or newer
and use its command (for example, `python3.13`) in the first line below.

```sh
python3 -m venv .venv
. .venv/bin/activate
pip install git+https://github.com/ByronLi0207/gaussian-window
```

Clone the repository to get the example CSV, browser calculator and validation materials.

```sh
git clone https://github.com/ByronLi0207/gaussian-window.git
cd gaussian-window
```

If you have [uv](https://docs.astral.sh/uv/), you can run the command without a separate install. uv picks a suitable Python.

```sh
uvx --from git+https://github.com/ByronLi0207/gaussian-window gaussian-window --help
```

## More commands

After [installation](#install), run these examples from the root of the cloned repository.

| Task | Command |
| --- | --- |
| [Add the mean and variance within limits](docs/details.md#add-conditional-moments) | `gaussian-window examples/inspection-windows.csv --details` |
| [Save a scored CSV](docs/details.md#save-a-scored-csv) | `gaussian-window examples/inspection-windows.csv --quality > scored.csv` |
| [Rank machine groups from gage readings](docs/details.md#report-raw-gage-readings) | `gaussian-window examples/gage-export.csv --specs examples/shaft-specs.csv --group-by Machine PartNo SpecRev --spec-key PartNo SpecRev --value-column OD_mm --date-column MeasuredAt --unit mm --lower-column LSL_mm --upper-column USL_mm --output shaft-week.csv` |
| [Estimate wafer yield from real data](docs/case-furnace.md#estimate-yield) | `gaussian-window examples/furnace-input.csv --quality` |
| [Open the browser calculator for very narrow intervals](docs/details.md#use-the-browser-calculator) | `open docs/index.html` |

After ranking the gage groups, [list individual readings for recheck](docs/details.md#list-readings-for-recheck) or [use your export's trace headers](docs/details.md#recheck-with-your-export-headers). For handoff, [combine shift exports and add SPC status](docs/details.md#prepare-a-weekly-shift-handoff) or [export a weekly report and recheck CSV together](docs/details.md#export-a-weekly-filling-report-and-recheck-csv).

See the [inspection workflows](docs/details.md#inspection-workflows) for full commands and example outputs.

The [numerical methods and validation guide](docs/details.md#numerical-methods-and-validation) covers the browser calculator, Python API and accuracy checks. The derivation is in the [technical note](paper/technical-note.md).

## Tests

Contributors can find the test command under [Reproduction](docs/details.md#reproduction).

MIT license.

The weather validation uses January 2024 hourly temperature data from Environment and Climate Change Canada under the Open Government Licence – Canada. [Data source and licence](https://github.com/ByronLi0207/gaussian-window/blob/main/validation/data/README.md)

Developed with AI coding assistants under the author's direction.
