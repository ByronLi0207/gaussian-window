# Gaussian Window: details

How to score inspection limits from a CSV, use the browser and Python examples, and reproduce the validation runs.

## Prepare a CSV

Supply four columns in measurement units. `lower` and `upper` are the specification limits. `loc` and `scale` are the process mean and positive standard deviation. Estimate them from representative measurements taken before screening. Check that the process is stable and the normal model fits those measurements. Estimates from accepted parts alone can misstate yield. [NIST process capability handbook](https://www.itl.nist.gov/div898/handbook/pmc/section1/pmc16.htm)

Header matching ignores case and surrounding spaces. If an input header matches a result header, use `--prefix` or rename the input header.

Use UTF-8. A BOM, CRLF and blank lines are accepted. Quote fields containing commas, including numbers with thousands separators. Each row needs all four numeric values. On invalid input the command exits with status 2 and writes no CSV. Row errors identify the file, line and column.

For extreme inputs, binary64 rounding can yield a variance of zero or a log mass of `-inf`.

## Save a scored CSV

The command writes the scored CSV to standard output. It accepts narrow, wide and one-sided windows. Use `-inf` for an open lower bound and `inf` for an open upper bound.

```sh
gaussian-window input.csv > scored.csv
```

Run the command on the [example CSV](../examples/inspection-windows.csv) and read the results in `scored.csv`.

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

## Get a quality report

Use `--quality` with the standard headers, or select your export headers with the column options below. The report keeps the source columns and appends `yield_pct` for percent within spec, then `below_ppm` and `above_ppm` for parts per million beyond each limit.

```sh
gaussian-window examples/inspection-windows.csv --quality
```

Use `--details` to append `mean`, `variance` and `log_mass`. The prefix applies to every result header and includes any separator you supply. Small rates can appear in scientific notation. Values below the floating-point range may round to zero.

```sh
gaussian-window examples/inspection-windows.csv --details
```

## Map your CSV headers

Run from the root of a cloned repository. This [synthetic fill-weight export](../examples/quality-export.csv) uses grams.

```sh
gaussian-window examples/quality-export.csv --lower-column LSL --upper-column USL --loc-column Mean --scale-column StdDev --prefix gw_
```

```csv
Lot,LSL,USL,Mean,StdDev,Unit,gw_yield_pct,gw_below_ppm,gw_above_ppm
F24-017,"1,245.00","1,255.00","1,250.00",0.750,g,99.99999999738321,1.3083924686053005e-05,1.3083924686053005e-05
F24-018,"1,245.00","1,255.00","1,253.25",0.850,g,98.0244426611219,1.4230151887996854e-16,19755.57338878103
F24-019,"1,245.00",inf,"1,246.50",0.500,g,99.86501019683699,1349.8980316300956,0.0
```

## Use the browser calculator

Open `docs/index.html` from the checkout and use the calculator at the top. Run `open docs/index.html` on macOS. Use the CSV command for wide or open-ended intervals. [Calculator source](index.html)

## Compute moments in Python

```python
from gaussian_window import window_moments

m = window_moments(40, 40.000001)
print(m.mean)       # 40.000000499996666
print(m.variance)   # 8.333333290587095e-14
print(m.log_mass)   # -814.7344690936271
```

Here the variance cannot exceed one quarter of the squared interval width, about 2.5e-13. On this input, SciPy 1.18.1's `scipy.stats.truncnorm.stats` returned 7.73e-06.

![Variance from SciPy, this package and the high-precision reference for the interval from 40 to 40.000001.](../validation/figures/accuracy_atlas.png)

The Python functions accept scalars or broadcastable arrays. They require finite windows where the highest density is at most e times the lowest density. Inputs outside this range raise `ValueError`. Use `window_moments_from_width(a, width)` when adding the width to `a` rounds back to `a`. Use `window_log_mass_ratio_from_width(a, w1, w2)` for the log probability ratio of two intervals with the same lower end.

For a normal variable with mean μ and standard deviation σ, pass (a − μ)/σ and (b − μ)/σ. Convert the returned mean to μ + σ × mean and the variance to σ² × variance. Use the log mass as returned.

On a synthetic stress grid of 81 narrow intervals, `scipy.stats.truncnorm.stats` returned an impossible variance in 60. The CSV tests include independent high-precision checks for wide and one-sided cases. [Validation and error bounds](#validation) · [Technical note](../paper/technical-note.md)

### Batch inputs and explicit widths

The functions accept broadcastable real inputs and evaluate them in binary64. Both endpoints must be finite and distinct, and the drop from the highest to the lowest log density on each window must be at most one. Inputs with masked values raise `ValueError`.

```python
from gaussian_window import window_moments, window_moments_from_width

batch = window_moments([5.0, 40.0], [5.00001, 40.000001], rtol=1e-12)
print(batch.mean_u, batch.variance, batch.order)

# Keep the conceptual width when a separate upper endpoint would round to a.
window = window_moments_from_width(40.0, 1e-16)
print(window.log_mass, window.log_variance)
```

```text
[0.49999583 0.49999667] [8.33333333e-12 8.33333329e-14] 4
-837.7603000211094 -76.16762962559747
```

| Output | Meaning |
| --- | --- |
| `mean`, `variance` | Conditional moments on the standard-normal scale |
| `mean_u`, `variance_u` | Conditional moments of the position as a fraction of the interval width |
| `log_mass`, `log_variance` | Natural logarithms of mass and original-scale variance |
| `order`, `log_density_drop` | Common number of quadrature nodes and drop for each input |
| `variance_quadrature_rel_bound`, `variance_quadrature_abs_bound` | Exact-arithmetic truncation bounds evaluated in binary64 |
| `log_variance_quadrature_rel_bound`, `log_variance_quadrature_abs_bound` | Natural logarithms of those bounds |

`rtol` is a positive relative variance quadrature target at most one. The package searches up to 64 nodes for a common batch order and checks borderline comparisons on the critical windows using exact binary64 inputs. Pass `order=` to study a fixed rule even when it exceeds the requested error budget. Scalar calls return scalar fields, and array calls return fields with the broadcast shape. Unsupported windows raise `ValueError`. For a nonstandard normal, first standardize the endpoints (or anchor and width), then map the conditional mean and variance back with the location and scale. Use the standardized log mass directly.

### Log mass ratios with a common anchor

Use this API when the individual log masses are so large in magnitude that subtracting them loses the difference.

```python
from gaussian_window import window_log_mass_ratio_from_width

print(window_log_mass_ratio_from_width(1e8, 1.1e-9, 1e-9))
```

```text
0.09039766369399264
```

The ratio API factors out the common anchor density, then compares the widths and their scaled integrals. Both windows must lie within the supported density drop. This example returns about 0.0904. [Matched high-precision ratios](../validation/mass_ratio.csv)

## Numerical method

With $h=b-a$, use $u=(x-a)/h$ and divide the density by its value at the mode within the window. Integrate the scaled density and its positively weighted centered squared deviations. In particular, the unscaled variance is

$$
h^2\min_{c\in[0,1]}\frac{\int_0^1 (u-c)^2 e^{-D(u)}\,du}{\int_0^1 e^{-D(u)}\,du}.
$$

Here $D(u)$ is the log-density drop from the mode. Positivity and polynomial exactness give a uniform bound on the quadratic expectations before minimization. The resulting variance bound informs order selection. [Full derivation and formulas](../paper/technical-note.md)

## Validation

- The [matched-input accuracy table](../validation/accuracy.csv) records log-mass, mean, and variance differences against a high-precision reference. Cases include nearly symmetric windows crossing zero and explicit widths far smaller than the spacing of the tail anchor. The [bound study](../validation/bound_study.csv) varies order where the truncation error can be measured independently of binary64 arithmetic.
- The [comparison guide](../validation/README.md#comparators-and-timing) covers SciPy, R `truncnorm`, the stable truncated Gaussian Torch package, and Apache Commons Statistics. The timing study uses warmed scalar calls and three batch sizes. It includes a wider holdout and compares equal-output fixed Gauss–Legendre and density series alongside the adaptive and native implementations. Reports list the observed errors, output fields, and timings for each workload.
- The [statistical checks](../validation/README.md#statistical-consequences) examine a hard-truncated Gaussian location likelihood with known scale, and a separate rounded-temperature working likelihood. They compare Wald and likelihood-ratio coverage on paired fits, including uniform and linear-tilt variance controls. The linear-tilt control and the adaptive reference give the same coverage decisions in these simulations. A separate rounded-weather example checks a scaled adaptive fallback and a common-anchor score.

## Limitations

The Python functions use finite narrow windows and return a variance quadrature bound and local or log-scale outputs. The bound excludes floating-point rounding. The [CSV command](../README.md#score-inspection-limits-from-a-csv) also accepts wide and open-ended windows and returns moments in measurement units. Endpoint rounding, subnormal variance, and finite representation of log mass are described in the [technical note](../paper/technical-note.md#inputs-and-numerical-comparisons).

## Reproduction

```sh
make all
```

`make all` rebuilds the portable comparisons, inferential results, figures, and browser data. `make all-native` adds the pinned R, Torch, and Java comparisons on the benchmark platform and records their tables in `validation/native/`. Use `make all` to restore the portable view after a native run. Use `make figures` to redraw the figures from the recorded validation tables. Timing results and figures can vary with the machine and fonts. The [validation guide](../validation/README.md) lists prerequisites and explains how to export individual simulation results.

If the install environment is active, run `deactivate` first. Run `make checks` for tests, lint, and types. Run `make build` to build and check the wheel and source distribution.
