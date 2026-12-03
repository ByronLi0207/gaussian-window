# Gaussian Window: Moments of a narrow normal interval

![Reported variances and the support-based ceiling for a narrow standard-normal interval](validation/figures/accuracy_atlas.png)

<sub>Figure 1. Conditional variance estimates for [40, 40.000001], evaluated at matched binary64 endpoints.</sub>

Gaussian Window computes log probability mass, conditional mean, and conditional variance for narrow standard-normal intervals. SciPy's `scipy.stats.truncnorm.stats` returned 60 impossible variances in 81 stress-test windows. On the same inputs, `scipy.stats.truncate(Normal()).variance()` returned 38 variances above the ceiling on the Apple Silicon benchmark configuration and 37 in a Linux x86-64 run. The [interactive comparison](docs/index.html) shows the three quantities and lets you evaluate your own interval. [Recorded test results](validation/summary.json)

## Installation

From a local checkout with Python 3.13 and uv available, install the package in its locked environment. [uv installation](https://docs.astral.sh/uv/)

```sh
uv sync --locked
```

## Usage

Evaluate the conditional variance for the interval in Figure 1.

```sh
uv run --locked python - <<'PY'
from gaussian_window import window_moments

result = window_moments(40, 40.000001)
print(result.variance)
PY
```

Open [`docs/index.html`](docs/index.html) from the checkout to use the interactive comparison offline. It can be served from the `docs/` directory of a static host. The [recorded parity check](validation/demo_parity.csv) compares its JavaScript kernel with the Python package.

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

The ratio API factors out the common anchor density, then compares the widths and their scaled integrals. Both windows must lie within the supported density drop. This example returns about 0.0904. [Matched high-precision ratios](validation/mass_ratio.csv)

## Numerical method

With $h=b-a$, use $u=(x-a)/h$ and divide the density by its value at the mode within the window. Integrate the scaled density and its positively weighted centered squared deviations. In particular, the unscaled variance is

$$
h^2\min_{c\in[0,1]}\frac{\int_0^1 (u-c)^2 e^{-D(u)}\,du}{\int_0^1 e^{-D(u)}\,du}.
$$

Here $D(u)$ is the log-density drop from the mode. Positivity and polynomial exactness give a uniform bound on the quadratic expectations before minimization. The resulting variance bound informs order selection. [Full derivation and formulas](paper/technical-note.md)

## Validation

- The [matched-input accuracy table](validation/accuracy.csv) records log-mass, mean, and variance differences against a high-precision reference. Cases include nearly symmetric windows crossing zero and explicit widths far smaller than the spacing of the tail anchor. The [bound study](validation/bound_study.csv) varies order where the truncation error can be measured independently of binary64 arithmetic.
- The [comparison guide](validation/README.md#comparators-and-timing) covers SciPy, R `truncnorm`, the stable truncated Gaussian Torch package, and Apache Commons Statistics. The timing study uses warmed scalar calls and three batch sizes. It includes a wider holdout and compares equal-output fixed Gauss–Legendre and density series alongside the adaptive and native implementations. Reports list the observed errors, output fields, and timings for each workload.
- The [statistical checks](validation/README.md#statistical-consequences) examine a hard-truncated Gaussian location likelihood with known scale, and a separate rounded-temperature working likelihood. They compare Wald and likelihood-ratio coverage on paired fits, including uniform and linear-tilt variance controls. The linear-tilt control and the adaptive reference give the same coverage decisions in these simulations. A separate rounded-weather example checks a scaled adaptive fallback and a common-anchor score.

## Limitations

The runtime has a narrow scope. General truncated-normal software offers intervals with large density drops, infinite endpoints, distributions and samplers. This package uses finite narrow windows and returns a variance quadrature target and local or log-scale outputs. The bound excludes floating-point rounding. Endpoint rounding, subnormal variance, and finite representation of log mass are described in the [technical note](paper/technical-note.md#inputs-and-numerical-comparisons).

## Reproduction

```sh
make all
```

`make all` rebuilds the portable comparisons, inferential results, figures, and browser data. `make all-native` adds the pinned R, Torch, and Java comparisons on the benchmark platform and records their tables in `validation/native/`. Use `make all` to restore the portable view after a native run. Use `make figures` to redraw the figures and portfolio cover from the recorded validation tables. The [validation guide](validation/README.md) lists prerequisites and explains the benchmark conditions. Use `make verify-artifacts` to check the recorded validation snapshot, `make checks` for tests, lint, and types, and `make build` for the wheel and source distribution. [Portfolio cover](validation/figures/cover.png) A rebuild rewrites the three timing tables (`validation/benchmark.csv`, `validation/benchmark_repetitions.csv`, `validation/threshold_benchmark.csv`) with timings from the current machine; every other tracked output is reproduced exactly.

## Citation and licences

Cite the software using the [citation metadata](CITATION.cff). The source fixture is bundled with its [data licence](validation/data/README.md). [Changelog](CHANGELOG.md) · [MIT licence](LICENSE)
