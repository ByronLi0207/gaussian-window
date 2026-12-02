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
- The reference imports binary64 inputs exactly. The endpoint oracle uses 110 decimal digits of working precision. It applies complementary error functions to same-sign closed forms and uses local integration for windows narrower than `1e-12` times the maximum of one and the two endpoint magnitudes. Explicit-width inputs always use local integration. This avoids collapsing the endpoint or subtracting raw moments in extreme tails. Decimal exports retain up to 80 significant digits, including natural-scale variances whose binary64 projection rounds to zero.
- [input_definitions.csv](input_definitions.csv) recomputes the showcase from exact nominal decimal endpoints and from exact binary64 endpoints. The two references describe distinct intervals.
- [domain_cases.csv](domain_cases.csv) records machine neighbors on both sides of the density-drop limit, alongside invalid input checks. [summary.json](summary.json) records the tested versions, counts and error summaries. The original stress-grid counts apply to the `grid=yes` subset.

## Comparison adapters

| Method | Comparison outputs |
| --- | --- |
| SciPy legacy moments | `truncnorm.stats(moments="mv")` returns moments. Log mass is composed from public normal CDF and log-CDF functions, reflecting survival probabilities for same-sign positive endpoints. |
| SciPy distribution object | `scipy.stats.truncate(Normal(), lb=a, ub=b)` with the default `mean()` and `variance()` methods. Its compared outputs omit unconditional log mass. |
| Scaled QUADPACK | Three adaptive integrations compute the mode-scaled normalizer, first moment and centered variance. The integration coordinate uses the smaller of the window width and the mode's effective tail width, preventing a narrow boundary layer from being missed. Absolute and relative integration tolerances are each `2e-14`. The mass is restored in log space. |
| Scaled SciPy `quad_vec` | One adaptive vector integration evaluates the scaled normalizer and local first moment. A second evaluates the centered local variance. Both use the maximum norm over components and tolerances of `2e-14`. |
| Fixed Gauss–Legendre | A standalone rule evaluates log mass and local mean and variance at the common node count. Calibration uses separate high-drop and crossing fixtures. |
| Fixed density series | Expands the density about the interval midpoint, then integrates the polynomial analytically. The adapter returns log mass, normalized mean, and normalized variance. |
| R truncnorm | Native `etruncnorm` and `vtruncnorm` return mean and variance. Its API exposes conditional distribution functions. The table leaves unconditional log mass blank. |
| stable-trunc-gaussian | The PyPI distribution runs on native CPU Torch with float64 tensors. Its parallel interface returns mean, variance and `log_Z`. The scalar benchmark additionally times the sequential mean and variance interface. |
| Apache Commons Statistics | `TruncatedNormalDistribution` computes mean and variance. Log mass is formed by taking the logarithm of the parent `NormalDistribution.probability`. Constructor rejections are recorded separately from nonpositive, above-ceiling or nonfinite returns. |

The local-mean estimate from an endpoint comparator is its returned mean minus the lower endpoint, divided by the actual width. This faithfully exposes absolute-mean rounding when a native method has no local-relative output. Relative variance error is measured against the reference in local coordinates, with an additional original-scale column. The support ceiling is one quarter of the squared input width. On the original grid, invalid returned values are nonfinite, nonpositive or above that ceiling. The separate unusable-outcome count also includes Apache construction rejections.

Sources for the comparisons include [SciPy 1.18.1](https://github.com/scipy/scipy/blob/v1.18.1/scipy/stats/_continuous_distns.py), [QUADPACK interface](https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.quad.html), [CRAN truncnorm](https://cran.r-project.org/package=truncnorm), [stable-trunc-gaussian 1.3.9](https://pypi.org/project/stable-trunc-gaussian/1.3.9/) and [Apache Commons Statistics 1.3](https://commons.apache.org/proper/commons-statistics/commons-statistics-distribution/javadocs/api-1.3/org/apache/commons/statistics/distribution/TruncatedNormalDistribution.html).

## Bound and cost

[bound_study.csv](bound_study.csv) compares the theoretical bound, the error of high-precision Gauss–Legendre quadrature and total binary64 error. The last column measures the gap between the binary64 evaluation and the same quadrature rule in high precision. In particular the theoretical truncation bound can be smaller than total binary64 error. The [bound study figure](bound_study.png) shows this on a window near the density-drop limit. [tolerance_study.csv](tolerance_study.csv) shows how the requested quadrature tolerance selects the smallest supported order meeting the theoretical bound.

[benchmark.csv](benchmark.csv) records per-method outputs and observed error context beside the median and interquartile timing range. The scalar case is the sloped tail window `[8, 8.1]`. Batches of 81, 324, and 1,296 windows repeat the entire stress grid. A separate 128-window holdout workload includes wider and crossing cases. Python timings shuffle method order within each repetition with a fixed seed. The Java benchmark warms at least 500,000 window calls per workload and times at least 60,000 per repetition. The last-to-first ratio and raw repetitions remain available to inspect timing drift. Each method’s errors use its actual outputs at that workload and high-precision decimal targets. Some comparators return invalid values on these windows. Native process startup, subprocess transport and file I/O are outside the timed sections. Python package and adaptive quadrature include the costs of their full result objects. R and the sequential Torch interface return fewer outputs. [benchmark_repetitions.csv](benchmark_repetitions.csv) preserves the measured durations and [benchmark_metadata.json](benchmark_metadata.json) records the runtime and batch inputs. The speed ratios describe these workloads and the measured runtime.

### Fixed density series

Let $s=a+h/2$, $q=h/2$, and $x=s+qt$ with $t\in[-1,1]$. The density relative to the midpoint is $g(t)=\exp(At+Bt^2/2)$, where $A=-sq$ and $B=-q^2$. Its Taylor coefficients satisfy $g_0=1$, $g_{-1}=0$ and $kg_k=Ag_{k-1}+Bg_{k-2}$ from $g'(t)=(A+Bt)g(t)$. Odd terms integrate to zero over the midpoint coordinate. The zeroth, first and second polynomial moments provide the mass and local moments. The matched fixed Gauss–Legendre adapter returns the same three fields. Neither fixed adapter performs bound selection or computes original-scale outputs. Calibration and each timed workload require all three fields to be finite on every row and to meet the same error targets. [Calibration table](fixed_order_calibration.csv)

### Observed floating-point error budget

The bound study compares the 250-digit integral, the Gauss–Legendre rule constructed at 250 digits, the exact stored binary64 nodes and weights evaluated at 250 digits, and the package's binary64 evaluation. Successive absolute differences separate quadrature error, rule encoding, and evaluation arithmetic. Dividing each difference by the reference variance puts them on the same scale. Their sum bounds the absolute observed discrepancy by the triangle inequality on that fixture. [Bound and error data](bound_study.csv)

### Common-anchor probability ratios

The two absolute log masses can collapse to the same binary64 number or each be too large in magnitude to represent. The ratio adapter cancels their common anchor density analytically. It computes the normalization change from the factored nodewise exponent differences with `expm1` and `log1p`, and uses a relative width difference for nearby widths. [Independent high-precision comparison](mass_ratio.csv)
