# gaussian-window

Rank gage groups by predicted out-of-spec parts per million (PPM) and review Ppk for each group.

## Rank gage readings by predicted PPM

After [installation](#install), run this [CMM export example](examples/cmm-export.csv) from the checkout.

```sh
gaussian-window examples/cmm-export.csv --group-by Machine PartNo SpecRev \
  --spec-key PartNo SpecRev --value-column OD_mm --date-column MeasuredAt \
  --unit mm --output cmm-week.md
```

The report includes observed misses and estimates of PPM and Ppk by group. [Read inline specifications or use a separate limits CSV](docs/details.md#report-raw-gage-readings).

## Score inspection limits from a CSV

For a CSV with specification limits, process mean and standard deviation, run this command from the checkout.

```sh
gaussian-window examples/inspection-windows.csv --quality
```

The command appends estimated yield and PPM below and above spec. [See example output](docs/details.md#save-a-scored-csv).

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
| [Estimate wafer yield from real data](docs/case-furnace.md#estimate-yield) | `gaussian-window examples/furnace-input.csv --quality` |
| [Open the browser calculator for very narrow intervals](docs/details.md#use-the-browser-calculator) | `open docs/index.html` |

After ranking the gage groups, [list individual readings for recheck](docs/details.md#list-readings-for-recheck) or [use your export's trace headers](docs/details.md#recheck-with-your-export-headers). For handoff, [combine shift exports and add SPC status](docs/details.md#prepare-a-weekly-shift-handoff) or [export a weekly report and recheck CSV together](docs/details.md#export-a-weekly-filling-report-and-recheck-csv).

See the [inspection workflows](docs/details.md#inspection-workflows) for full commands and example outputs.

[Open the browser calculator](https://byronli0207.github.io/gaussian-window/) for narrow-window moments. The [numerical methods and validation guide](docs/details.md#numerical-methods-and-validation) covers the Python API and accuracy checks. The derivation is in the [technical note](paper/technical-note.md).

## Tests

Contributors can find the test command under [Reproduction](docs/details.md#reproduction).

MIT license.

The weather validation uses January 2024 hourly temperature data from Environment and Climate Change Canada under the Open Government Licence – Canada. [Data source and licence](https://github.com/ByronLi0207/gaussian-window/blob/main/validation/data/README.md)

Developed with AI coding assistants under the author's direction.
