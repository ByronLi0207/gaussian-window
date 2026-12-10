# gaussian-window

Quality engineers can use gaussian-window to estimate what share of parts from a normal process meets inspection limits and how those parts vary. The Python functions help developers compute the probability, mean and variance within narrow standard-normal intervals where the usual formulas lose precision.

## Install

The package requires Python 3.11 or newer and installs NumPy.

```sh
pip install git+https://github.com/ByronLi0207/gaussian-window
```

The example CSV, the browser calculator and the validation materials are in the repository. Clone it to use them.

## Score inspection limits from a CSV

Supply four columns in measurement units. `lower` and `upper` are the specification limits. `loc` and `scale` are the process mean and positive standard deviation. Estimate them from representative measurements taken before screening. Check that the process is stable and the normal model fits those measurements. Estimates from accepted parts alone can misstate yield. [NIST process capability handbook](https://www.itl.nist.gov/div898/handbook/pmc/section1/pmc16.htm)

The command writes the scored CSV to standard output. It accepts narrow, wide and one-sided windows. Use `-inf` for an open lower bound and `inf` for an open upper bound.

```sh
gaussian-window input.csv > scored.csv
```

Run the command on the [example CSV](examples/inspection-windows.csv) and read the results in `scored.csv`.

```sh
gaussian-window examples/inspection-windows.csv > scored.csv
cat scored.csv
```

```csv
lot,Lower,Upper,Loc,Scale,mean,variance,log_mass
SH-17,"1,249.50","1,250.50","1,250.00",0.125,1250.0,0.015608270162069907,-6.334448988607816e-05
SH-18,"1,250.390","1,250.395","1,250.00",0.125,1250.39244768321,2.0815802358421605e-06,-9.067023837751126
SH-19,"1,249.70",inf,"1,250.00",0.125,1250.0028224534503,0.014770297721396451,-0.008231320482321551
```

The output keeps the input columns and appends `mean` and `variance` for parts within the limits, in measurement units and squared units respectively. `log_mass` is the natural log of the probability that a part meets the limits. For SH-18, `100 * exp(log_mass)` gives about 0.01154% within the limits.

Header matching ignores case and surrounding spaces. If an input header matches a result header, use `--prefix` or rename the input header.

Use UTF-8. A BOM, CRLF and blank lines are accepted. Quote fields containing commas, including numbers with thousands separators. Each row needs all four numeric values. On invalid input the command exits with status 2 and writes no CSV. Row errors identify the file, line and column.

For extreme inputs, binary64 rounding can yield a variance of zero or a log mass of `-inf`.

### Quality report and column mapping

Use `--quality` with the standard headers, or select your export headers with the column options below. The report keeps the source columns and appends `yield_pct` for percent within spec, then `below_ppm` and `above_ppm` for parts per million beyond each limit.

Run from the root of a cloned repository. This [synthetic fill-weight export](examples/quality-export.csv) uses grams.

```sh
gaussian-window examples/quality-export.csv --lower-column LSL --upper-column USL --loc-column Mean --scale-column StdDev --prefix gw_
```

```csv
Lot,LSL,USL,Mean,StdDev,Unit,gw_yield_pct,gw_below_ppm,gw_above_ppm
F24-017,"1,245.00","1,255.00","1,250.00",0.750,g,99.99999999738321,1.3083924686053005e-05,1.3083924686053005e-05
F24-018,"1,245.00","1,255.00","1,253.25",0.850,g,98.0244426611219,1.4230151887996854e-16,19755.57338878103
F24-019,"1,245.00",inf,"1,246.50",0.500,g,99.86501019683699,1349.8980316300956,0.0
```

Use `--details` to append `mean`, `variance` and `log_mass`. The prefix applies to every result header and includes any separator you supply. Small rates can appear in scientific notation. Values below the floating-point range may round to zero.

## Browser calculator

Open `docs/index.html` from the checkout and use the calculator at the top. Run `open docs/index.html` on macOS. Use the CSV command for wide or open-ended intervals. [Calculator source](https://github.com/ByronLi0207/gaussian-window/blob/main/docs/index.html)

## Python functions

```python
from gaussian_window import window_moments

m = window_moments(40, 40.000001)
print(m.mean)       # 40.000000499996666
print(m.variance)   # 8.333333290587095e-14
print(m.log_mass)   # -814.7344690936271
```

Here the variance cannot exceed one quarter of the squared interval width, about 2.5e-13. On this input, SciPy 1.18.1's `scipy.stats.truncnorm.stats` returned 7.73e-06.

![Variance from SciPy, this package and the high-precision reference for the interval from 40 to 40.000001.](https://raw.githubusercontent.com/ByronLi0207/gaussian-window/main/validation/figures/accuracy_atlas.png)

The Python functions accept scalars or broadcastable arrays. They require finite windows where the highest density is at most e times the lowest density. Inputs outside this range raise `ValueError`. Use `window_moments_from_width(a, width)` when adding the width to `a` rounds back to `a`. Use `window_log_mass_ratio_from_width(a, w1, w2)` for the log probability ratio of two intervals with the same lower end.

For a normal variable with mean μ and standard deviation σ, pass (a − μ)/σ and (b − μ)/σ. Convert the returned mean to μ + σ × mean and the variance to σ² × variance. Use the log mass as returned.

On a synthetic stress grid of 81 narrow intervals, `scipy.stats.truncnorm.stats` returned an impossible variance in 60. The CSV tests include independent high-precision checks for wide and one-sided cases. [Validation and error bounds](https://github.com/ByronLi0207/gaussian-window/blob/main/docs/details.md) · [Technical note](https://github.com/ByronLi0207/gaussian-window/blob/main/paper/technical-note.md)

## Tests

Run from the checkout with Python 3.13, [uv](https://docs.astral.sh/uv/) and Node.js. If the install environment is active, run `deactivate` first.

```sh
make checks
```

MIT license.

The weather validation uses January 2024 hourly temperature data from Environment and Climate Change Canada under the Open Government Licence – Canada. [Data source and licence](https://github.com/ByronLi0207/gaussian-window/blob/main/validation/data/README.md)

Developed with AI coding assistants under the author's direction.
