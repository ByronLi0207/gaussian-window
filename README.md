# gaussian-window

Mean, variance and log probability of a standard normal variable restricted to a narrow interval [a, b]. The usual formulas subtract nearly equal numbers and fail when the interval is short or far in the tail. This package avoids that.

```python
from gaussian_window import window_moments

m = window_moments(40, 40.000001)
m.mean       # 40.000000499996666
m.variance   # 8.333333290587095e-14
m.log_mass   # -814.7344690936271, the log of P(40 < Z < 40.000001)
```

For the same interval, `scipy.stats.truncnorm.stats(40, 40.000001, moments="v")` returns 7.73e-06. That cannot be right: a variable confined to an interval of width w has variance at most w²/4, which here is 2.5e-13.

![Variance reported for the interval from 40 to 40.000001. SciPy's truncnorm.stats gives 7.73e-06, above the ceiling of 2.5e-13; this package and a high-precision reference give 8.33e-14.](validation/figures/accuracy_atlas.png)

## Install

```sh
pip install git+https://github.com/ByronLi0207/gaussian-window
```

Python 3.11 or newer, with NumPy.

## Use

All functions accept arrays and return one value per interval.

```python
import numpy as np
from gaussian_window import window_moments, window_moments_from_width

m = window_moments(np.array([3.0, 8.0]), np.array([3.1, 8.01]))
m.mean       # array([3.04746311, 8.0049333 ])
m.variance   # array([8.29197478e-04, 8.33063626e-06])

# When a + width would round back to a, pass the width itself
window_moments_from_width(1e20, 1e-22).variance   # 8.33329166683201e-46
```

`window_log_mass_ratio_from_width(a, w1, w2)` gives the log of the ratio of two interval probabilities that share the lower end. The result object also carries error bounds for the quadrature; see [docs/details.md](docs/details.md).

For a normal variable with mean μ and standard deviation σ, pass (a − μ)/σ and (b − μ)/σ, then scale the mean by σ and the variance by σ².

## Score inspection limits from a CSV

The CSV command takes `lower`, `upper`, `loc` and `scale` in measurement units. The scale is the positive standard deviation. The command handles narrow, wide and one-sided windows. Use `-inf` or `inf` for an open bound.

From the checkout, run the installed command on the [example](examples/inspection-windows.csv).

```sh
gaussian-window examples/inspection-windows.csv
```

```csv
lot,Lower,Upper,Loc,Scale,mean,variance,log_mass
SH-17,"1,249.50","1,250.50","1,250.00",0.125,1250.0,0.015608270162069907,-6.334448988607816e-05
SH-18,"1,250.390","1,250.395","1,250.00",0.125,1250.39244768321,2.0815802358421605e-06,-9.067023837751126
SH-19,"1,249.70",inf,"1,250.00",0.125,1250.0028224534503,0.014770297721396451,-0.008231320482321551
```

The command preserves source fields and appends the conditional mean, variance and natural log of the acceptance probability. Headers are case-insensitive. UTF-8 with BOM, CRLF and blank lines are accepted. Quote numbers with thousands separators. Invalid rows report the line and column and exit with status 2.

## When to use it

Use it for narrow intervals: the normal density may change by at most a factor of e between a and b. Wider intervals raise `ValueError`, and for those the standard formulas in SciPy are fine.

In a set of 81 narrow test intervals, `scipy.stats.truncnorm.stats` returned an impossible variance in 60. The newer `scipy.stats.truncate(Normal()).variance()` did so in 38 on Apple Silicon and 37 on Linux x86-64. The runs are described in [docs/details.md](docs/details.md), and the method in [paper/technical-note.md](paper/technical-note.md).

## Tests

```sh
make checks
```

This needs [uv](https://docs.astral.sh/uv/) and Node.js. MIT license.

Developed with AI coding assistants under the author's direction.
