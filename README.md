# gaussian-window

Estimate what share of parts from a normal process meets inspection limits and how those parts vary.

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

For a weekly report from raw gage readings, see the [shaft diameter example](docs/details.md#report-raw-gage-readings).

## Install

The package requires Python 3.11 or newer and installs NumPy.

```sh
pip install git+https://github.com/ByronLi0207/gaussian-window
```

Clone the repository to get the example CSV, browser calculator and validation materials.

```sh
git clone https://github.com/ByronLi0207/gaussian-window.git
cd gaussian-window
```

## More commands

Run these commands from the checkout with the package installed.

| Task | Command | How to use it |
| --- | --- | --- |
| Rank machine groups from raw gage readings | `gaussian-window examples/gage-export.csv --specs examples/shaft-specs.csv --group-by Machine PartNo SpecRev --spec-key PartNo SpecRev --value-column OD_mm --date-column MeasuredAt --unit mm --lower-column LSL_mm --upper-column USL_mm --output shaft-week.csv` | [Report raw gage readings](docs/details.md#report-raw-gage-readings) |
| List out-of-spec readings for recheck | `gaussian-window examples/gage-rolling.csv --specs examples/gage-rolling-specs.csv --group-by Machine PartNo SpecRev --spec-key PartNo SpecRev --value-column OD_mm --date-column Timestamp --unit mm --lower-column LSL_mm --upper-column USL_mm --week 2026-W49 --recheck --output shaft-recheck.csv` | [List readings for recheck](docs/details.md#list-readings-for-recheck) |
| Estimate yield from measured wafer thicknesses | `gaussian-window examples/furnace-input.csv --quality` | [Furnace oxide thickness case](docs/case-furnace.md) |
| Save mean, variance and log mass | `gaussian-window examples/inspection-windows.csv > scored.csv` | [Save a scored CSV](docs/details.md#save-a-scored-csv) |
| Include conditional moments in a quality report | `gaussian-window examples/inspection-windows.csv --details` | [Get a quality report](docs/details.md#get-a-quality-report) |
| Get a quality report with different input headers | `gaussian-window examples/quality-export.csv --lower-column LSL --upper-column USL --loc-column Mean --scale-column StdDev` | [Map your CSV headers](docs/details.md#map-your-csv-headers) |
| Prefix quality and conditional result headers | `gaussian-window examples/inspection-windows.csv --details --prefix gw_` | [Get a quality report](docs/details.md#get-a-quality-report) |
| Open the browser calculator on macOS | `open docs/index.html` | [Use the browser calculator](docs/details.md#use-the-browser-calculator) |
| Compute moments for a narrow interval in Python | `python -c 'from gaussian_window import window_moments; print(window_moments(40, 40.000001))'` | [Compute moments in Python](docs/details.md#compute-moments-in-python) |
| Set a tolerance or a fixed quadrature order | `python -c 'from gaussian_window import window_moments; print(window_moments(5, 5.00001, rtol=1e-12))'` or `python -c 'from gaussian_window import window_moments; print(window_moments(5, 5.00001, order=4))'` | [Batch inputs and explicit widths](docs/details.md#batch-inputs-and-explicit-widths) |
| Keep a width too small to add to the lower bound | `python -c 'from gaussian_window import window_moments_from_width; print(window_moments_from_width(40.0, 1e-16))'` | [Batch inputs and explicit widths](docs/details.md#batch-inputs-and-explicit-widths) |
| Compare probabilities for two windows with the same lower bound | `python -c 'from gaussian_window import window_log_mass_ratio_from_width; print(window_log_mass_ratio_from_width(1e8, 1.1e-9, 1e-9))'` | [Log mass ratios with a common anchor](docs/details.md#log-mass-ratios-with-a-common-anchor) |

`--prefix` by itself selects `yield_pct`, `below_ppm` and `above_ppm`. Add `--details` to include `mean`, `variance` and `log_mass`. If an input header matches a result header, rename the input header or choose a prefix that avoids the match.

## CSV input

- Use `lower` and `upper` for limits, and `loc` and `scale` for the process mean and positive standard deviation.
- Use measurement units for all four values. Use `-inf` or `inf` for an open lower or upper bound.
- Use UTF-8 and quote fields containing commas. A BOM, CRLF and blank lines are accepted.
- Use a period as the decimal point, as in `0.125`. Use commas only to group thousands in the integer part, as in `"1,250.00"`.
- Header matching ignores case and surrounding spaces. Use a different header for each role. Each row needs all four values.
- On invalid input the command exits with status 2 and writes no CSV. Row errors identify the file, line and column.

## Assumptions and limits

- Estimate the process mean and standard deviation before screening. Check that the process is stable and the normal model fits.
- Estimates from accepted parts alone can misstate yield.
- The CSV command accepts narrow, wide and one-sided windows.
- The Python functions require finite windows where the highest density is at most e times the lowest density. Inputs outside this range raise `ValueError`.
- For extreme inputs, binary64 rounding can yield a variance of zero or a log mass of `-inf`.

[Input details](docs/details.md#prepare-a-csv) · [Validation and error bounds](docs/details.md#validation) · [Technical note](paper/technical-note.md)

## Tests

Run from the checkout with Python 3.13, [uv](https://docs.astral.sh/uv/) and Node.js. If the install environment is active, run `deactivate` first.

```sh
make checks
```

MIT license.

The weather validation uses January 2024 hourly temperature data from Environment and Climate Change Canada under the Open Government Licence – Canada. [Data source and licence](https://github.com/ByronLi0207/gaussian-window/blob/main/validation/data/README.md)

Developed with AI coding assistants under the author's direction.
