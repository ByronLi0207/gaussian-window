# gaussian-window

Mean, variance and log probability of a standard normal variable restricted to a narrow interval [a, b]. The usual formulas subtract nearly equal numbers and fail when the interval is short or far in the tail. This package avoids that.

```python
from gaussian_window import window_moments

m = window_moments(40, 40.000001)
print(m.mean)       # 40.000000499996666
print(m.variance)   # 8.333333290587095e-14
print(m.log_mass)   # -814.7344690936271, the log of P(40 < Z < 40.000001)
```

In SciPy 1.18.1, `scipy.stats.truncnorm.stats(40, 40.000001, moments="v")` returns 7.73e-06. A variable confined to an interval of width w has variance at most w²/4. Here that limit is 2.5e-13.

![Variance reported for the interval from 40 to 40.000001. SciPy's truncnorm.stats gives 7.73e-06, above the ceiling of 2.5e-13; this package and a high-precision reference give 8.33e-14.](validation/figures/accuracy_atlas.png)

## Install

The package requires Python 3.11 or newer and installs NumPy. These commands use Python 3.13 on macOS or Linux.

```sh
python3.13 -m venv .venv
source .venv/bin/activate
pip install git+https://github.com/ByronLi0207/gaussian-window
```

## Use

The Python functions accept scalars or broadcastable arrays.

```python
import numpy as np
from gaussian_window import window_moments, window_moments_from_width

m = window_moments(np.array([3.0, 8.0]), np.array([3.1, 8.01]))
print(m.mean)       # [3.04746311 8.0049333 ]
print(m.variance)   # [8.29197478e-04 8.33063626e-06]

# When a + width would round back to a, pass the width itself
print(window_moments_from_width(1e20, 1e-22).variance)   # 8.33329166683201e-46
```

`window_log_mass_ratio_from_width(a, w1, w2)` gives the log of the ratio of two interval probabilities that share the lower end. The moment functions also return quadrature error bounds. See [docs/details.md](docs/details.md).

For a normal variable with mean μ and standard deviation σ, pass (a − μ)/σ and (b − μ)/σ. Convert the returned mean to μ + σ × mean and the variance to σ² × variance. Use the log mass as returned.

## Score inspection limits from a CSV

The CSV command takes `lower`, `upper`, `loc` and `scale` in measurement units. The scale is the positive standard deviation. The command handles narrow, wide and one-sided windows. Use `-inf` for an open lower bound and `inf` for an open upper bound.

Clone the repo to get the [example CSV](examples/inspection-windows.csv), then run the installed command.

```sh
git clone https://github.com/ByronLi0207/gaussian-window
cd gaussian-window
gaussian-window examples/inspection-windows.csv
```

```csv
lot,Lower,Upper,Loc,Scale,mean,variance,log_mass
SH-17,"1,249.50","1,250.50","1,250.00",0.125,1250.0,0.015608270162069907,-6.334448988607816e-05
SH-18,"1,250.390","1,250.395","1,250.00",0.125,1250.39244768321,2.0815802358421605e-06,-9.067023837751126
SH-19,"1,249.70",inf,"1,250.00",0.125,1250.0028224534503,0.014770297721396451,-0.008231320482321551
```

The command preserves source fields and appends the conditional mean, variance and natural log of the acceptance probability. It matches the required headers without regard to case or surrounding spaces and preserves extra columns, including unnamed export columns.

Use UTF-8. A BOM, CRLF and blank lines are accepted. Quote fields containing commas, including numbers with thousands separators. Each row needs all four numeric values. On invalid input the command exits with status 2 and writes no CSV. Row errors identify the line and, when available, the column.

For extreme inputs, binary64 rounding can yield a variance of zero or a log mass of `-inf`.

## Python function limits

The Python functions require finite windows where the highest density is at most e times the lowest density. Inputs outside this range raise `ValueError`. The CSV command also accepts wider and open-ended windows.

In a set of 81 narrow test intervals, `scipy.stats.truncnorm.stats` returned an impossible variance in 60. With `scipy.stats.truncate` and `scipy.stats.Normal`, 38 variances were impossible on Apple Silicon and 37 on Linux x86-64. See the [validation runs](docs/details.md) and the [technical note](paper/technical-note.md).

## Tests

Run from the checkout with Python 3.13, [uv](https://docs.astral.sh/uv/) and Node.js. If the install environment is active, run `deactivate` first.

```sh
make checks
```

MIT license.

Developed with AI coding assistants under the author's direction.
