# Numerical validation

Run from the repository root after syncing the locked validation environment. The portable comparison uses NumPy, SciPy and mpmath.

```sh
python validation/accuracy.py --core-only
python validation/benchmark.py --core-only
python validation/plot_numerics.py
```

The full comparison was run on Apple Silicon with CPython 3.13 and R 4.5.2. The bootstrap downloads the comparison-only runtime dependencies into `.validation-deps/`. A working R installation and C compiler are prerequisites for the R comparison. The locked Torch wheel and Temurin archive target Apple Silicon with macOS 14 or newer. Omit `--native` to use any provisioned optional baselines or pass `--core-only` to use just the portable baselines.

```sh
python validation/setup_native.py r torch apache
python validation/accuracy.py --native
python validation/benchmark.py --native
python validation/plot_numerics.py
```

## Inputs and reference

- [accuracy.csv](accuracy.csv) preserves all fixture inputs, per-method estimates and errors. The endpoints are transmitted to R and Java as exact hexadecimal floats. The `a_hex` and `b_hex` fields encode the same Python floats that reach SciPy and Torch. For `anchor_width` rows, the definition is the pair `a_hex,width_hex` and the exact-real upper endpoint is their sum. The displayed `b` is rounded for convenience. Comparators with endpoint-only APIs are blank for anchor-width rows.
- The reference imports binary64 inputs exactly. The endpoint oracle uses closed-form mass and moments at 110 decimal digits, with complementary error functions for same-sign intervals and local integration for tiny widths. Explicit-width inputs always use local integration. This avoids collapsing the endpoint or subtracting raw moments in extreme tails. Decimal exports retain up to 80 significant digits, including natural-scale variances whose binary64 projection rounds to zero.
- [input_definitions.csv](input_definitions.csv) recomputes the showcase from exact nominal decimal endpoints and from exact binary64 endpoints. The two references describe distinct intervals.
- [domain_cases.csv](domain_cases.csv) records machine neighbors on both sides of the density-drop limit, alongside invalid input checks. [summary.json](summary.json) records the tested versions, counts and error summaries. The original stress-grid counts apply to the `grid=yes` subset.

## Comparison adapters

| Method | Comparison outputs |
| --- | --- |
| SciPy | `truncnorm.stats(moments="mv")` returns moments. Log mass is composed from public normal CDF and log-CDF functions, reflecting survival probabilities for same-sign positive endpoints. |
| Scaled QUADPACK | Three adaptive integrations on the unit interval compute the scaled normalizer, local first moment and centered local variance. Absolute and relative integration tolerances are each `2e-14`. The mass is restored in log space. |
| Scaled SciPy `quad_vec` | One adaptive vector integration evaluates the scaled normalizer and local first moment. A second evaluates the centered local variance. Both use the maximum norm over components and tolerances of `2e-14`. |
| R truncnorm | Native `etruncnorm` and `vtruncnorm` return mean and variance. Its API exposes conditional distribution functions. The table leaves unconditional log mass blank. |
| stable-trunc-gaussian | The PyPI distribution runs on native CPU Torch with float64 tensors. Its parallel interface returns mean, variance and `log_Z`. The scalar benchmark additionally times the sequential mean and variance interface. |
| Apache Commons Statistics | `TruncatedNormalDistribution` computes mean and variance. Log mass is formed by taking the logarithm of the parent `NormalDistribution.probability`. Constructor rejections are recorded separately from nonpositive, above-ceiling or nonfinite returns. |

The local-mean estimate from an endpoint comparator is its returned mean minus the lower endpoint, divided by the actual width. This faithfully exposes absolute-mean rounding when a native method has no local-relative output. Relative variance error is measured against the reference in local coordinates, with an additional original-scale column. The support ceiling is one quarter of the squared input width. On the original grid, invalid returned values are nonfinite, nonpositive or above that ceiling. The separate unusable-outcome count also includes Apache construction rejections.

Sources for the comparisons include [SciPy 1.18.1](https://github.com/scipy/scipy/blob/v1.18.1/scipy/stats/_continuous_distns.py), [QUADPACK interface](https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.quad.html), [CRAN truncnorm](https://cran.r-project.org/package=truncnorm), [stable-trunc-gaussian 1.3.9](https://pypi.org/project/stable-trunc-gaussian/1.3.9/) and [Apache Commons Statistics 1.3](https://commons.apache.org/proper/commons-statistics/commons-statistics-distribution/javadocs/api-1.3/org/apache/commons/statistics/distribution/TruncatedNormalDistribution.html).

## Bound and cost

[bound_study.csv](bound_study.csv) compares the theoretical bound, the error of high-precision Gauss–Legendre quadrature and total binary64 error. The last column measures the gap between the binary64 evaluation and the same quadrature rule in high precision. In particular the theoretical truncation bound can be smaller than total binary64 error. The [bound study figure](bound_study.png) shows this on a window near the density-drop limit. [tolerance_study.csv](tolerance_study.csv) shows how the requested quadrature tolerance selects the smallest supported order meeting the theoretical bound.

[benchmark.csv](benchmark.csv) records per-method outputs and observed error context beside the median and interquartile timing range. The scalar case is the sloped tail window `[8, 8.1]`. Batches of 16, 128, and 1,024 windows start at the scalar case and fill from the original stress grid. Each method’s errors use its actual outputs at that workload and high-precision decimal targets. Some comparators return invalid values on these windows. Native process startup, subprocess transport and file I/O are outside the timed sections. Python package and adaptive quadrature include the costs of their full result objects. R and the sequential Torch interface return fewer outputs. [benchmark_repetitions.csv](benchmark_repetitions.csv) preserves the measured durations and [benchmark_metadata.json](benchmark_metadata.json) records the runtime and batch inputs. The speed ratios describe these workloads and the measured runtime.
