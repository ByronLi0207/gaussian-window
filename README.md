# gaussian-window

Quality engineers can use gaussian-window to estimate what share of parts from a normal process meets inspection limits and how those parts vary.
The Python functions help developers compute the probability, mean and variance within narrow standard-normal intervals where the usual formulas lose precision.

![Variance from SciPy, this package and the high-precision reference for the interval from 40 to 40.000001.](https://raw.githubusercontent.com/ByronLi0207/gaussian-window/main/validation/figures/accuracy_atlas.png)

## Install

The package requires Python 3.11 or newer and installs NumPy.

```sh
pip install git+https://github.com/ByronLi0207/gaussian-window
```

The example CSV, the browser calculator and the validation materials are in the repository. Clone it to use them.

## Score inspection limits from a CSV

From the checkout, score the [example CSV](examples/inspection-windows.csv).

```sh
gaussian-window examples/inspection-windows.csv
```

```csv
lot,Lower,Upper,Loc,Scale,mean,variance,log_mass
SH-17,"1,249.50","1,250.50","1,250.00",0.125,1250.0,0.015608270162069907,-6.334448988607816e-05
SH-18,"1,250.390","1,250.395","1,250.00",0.125,1250.39244768321,2.0815802358421605e-06,-9.067023837751126
SH-19,"1,249.70",inf,"1,250.00",0.125,1250.0028224534503,0.014770297721396451,-0.008231320482321551
```

The output keeps the input columns and appends `mean` and `variance` for parts within the limits, in measurement units and squared units respectively.
`log_mass` is the natural log of the probability that a part meets the limits.
For SH-18, `100 * exp(log_mass)` gives about 0.01154% within the limits.

## More commands

Run the shell examples with repository paths from the checkout. The Python sections show what to import.

| Task | Command | How to use it |
| --- | --- | --- |
| Save scores and read the file | `gaussian-window input.csv > scored.csv` then `cat scored.csv` | [Save a scored CSV](docs/details.md#save-a-scored-csv) |
| Get yield and parts per million outside spec | `gaussian-window examples/inspection-windows.csv --quality` | [Get a quality report](docs/details.md#get-a-quality-report) |
| Include conditional moments in that report | `gaussian-window examples/inspection-windows.csv --details` | [Get a quality report](docs/details.md#get-a-quality-report) |
| Use different input headers | `gaussian-window examples/quality-export.csv` `--lower-column LSL` `--upper-column USL` `--loc-column Mean` `--scale-column StdDev` | [Map your CSV headers](docs/details.md#map-your-csv-headers) |
| Add a prefix to result headers | `gaussian-window examples/inspection-windows.csv --prefix gw_` | [Map your CSV headers](docs/details.md#map-your-csv-headers) |
| Open the browser calculator on macOS | `open docs/index.html` | [Use the browser calculator](docs/details.md#use-the-browser-calculator) |
| Compute moments for a narrow interval in Python | `window_moments(40, 40.000001)` | [Compute moments in Python](docs/details.md#compute-moments-in-python) |
| Set a tolerance or a fixed quadrature order | `window_moments(5, 5.00001, rtol=1e-12)` or `window_moments(5, 5.00001, order=4)` | [Batch inputs and explicit widths](docs/details.md#batch-inputs-and-explicit-widths) |
| Keep a width too small to add to the lower bound | `window_moments_from_width(40.0, 1e-16)` | [Batch inputs and explicit widths](docs/details.md#batch-inputs-and-explicit-widths) |
| Compare probabilities for two windows with the same lower bound | `window_log_mass_ratio_from_width(1e8, 1.1e-9, 1e-9)` | [Log mass ratios with a common anchor](docs/details.md#log-mass-ratios-with-a-common-anchor) |
| Repeat the portable validation | `make all` | [Reproduction](docs/details.md#reproduction) |
| Repeat the validation with native comparators | `make all-native` | [Reproduction](docs/details.md#reproduction) |
| Redraw the figures from saved results | `make figures` | [Reproduction](docs/details.md#reproduction) |
| Run tests, lint and type checks | `deactivate` if the install environment is active, then `make checks` | [Reproduction](docs/details.md#reproduction) |
| Build and check the packages | `make build` | [Reproduction](docs/details.md#reproduction) |

## CSV input

- Use `lower` and `upper` for limits, and `loc` and `scale` for the process mean and positive standard deviation.
- Use measurement units for all four values. Use `-inf` or `inf` for an open lower or upper bound.
- Use UTF-8 and quote fields containing commas. A BOM, CRLF and blank lines are accepted.
- Header matching ignores case and surrounding spaces. Each row needs all four values.
- On invalid input the command exits with status 2 and writes no CSV. Row errors identify the file, line and column.

## Assumptions and limits

- Estimate the process mean and standard deviation before screening. Check that the process is stable and the normal model fits.
- Estimates from accepted parts alone can misstate yield.
- The CSV command accepts narrow, wide and one-sided windows. Use it for wide or open-ended intervals.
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
