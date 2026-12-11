# Validation guide

## Reproduction

From the checkout, `make all` uses the locked Python environment, verifies the bundled public fixture, measures the accuracy and benchmark workloads, fits the likelihood examples, compares the JavaScript and Python kernels, and builds the figures. The runner expects Python 3.13, `uv`, Node.js 22 or later, and Make on a POSIX host. `make all COMPARATORS=--core-only` selects the portable Python comparisons explicitly. The default uses the portable profile regardless of which optional baselines are installed. Timing values vary between runs.

`make all-native` provisions and requires all recorded native comparisons on the benchmark configuration, Apple Silicon with CPython 3.13, R 4.5.2, and a C compiler. It uses a project-local R library and the pinned native wheel and Java artifacts. The native setup needs network access the first time. The native run writes copies of the extended accuracy and benchmark tables to the local `validation/native/` directory. A subsequent `make all` restores the portable figures and browser data. On other configurations the portable run checks the package, SciPy, and scaled adaptive quadrature. [Native setup](setup_native.py) · [Native wheel lock](requirements-native-macos-arm64.txt) · [Python lock](../uv.lock)

Run `make checks` for tests, lint, and type checking. Run `make build` to build and check the source distribution and wheel. Run `make figures` to redraw the figures from the saved tables. The full validation run is manual. Timing results and figures can vary with the machine and fonts.

To run just the numerical comparison, activate the locked environment and use these commands from the checkout.

```sh
python validation/accuracy.py --core-only
python validation/benchmark.py --core-only
python validation/plot_numerics.py
```

For the native comparison, the pinned Torch wheel and Temurin archive require Apple Silicon with macOS 14 or newer. Omit `--native` to use any optional baselines already installed.

```sh
python validation/setup_native.py r torch apache
python validation/accuracy.py --native
python validation/benchmark.py --native
python validation/plot_numerics.py
```

## Matched-input accuracy

![Variance from SciPy, this package and the high-precision reference for the interval from 40 to 40.000001.](figures/accuracy_atlas.png)

The predeclared stress grid crosses nominal widths and standard-normal anchors, then applies the supported log-density-drop filter. It deliberately samples cancellation regimes. The extended table includes reflections, windows crossing zero, stronger slopes near the density limit, adjacent floats, explicit widths with collapsed binary endpoints, and small variances that underflow on the original scale.

- [Accuracy CSV](accuracy.csv) records inputs, method availability and rowwise errors. Python, R and Java use the same binary64 endpoints recorded in `a_hex` and `b_hex`. For `anchor_width` rows, `a_hex` and `width_hex` define the input and `b` is the rounded sum. Endpoint-only methods skip those rows. The 110-digit reference imports the floats exactly, uses complementary error functions in same-sign closed forms, and switches to local integration for widths below `1e-12` times the maximum of one and the endpoint magnitudes. It always uses local integration for explicit widths. Fields ending in `_decimal` retain up to 80 digits.
- `log_mass_abs_error` is on the log-probability scale, `mean_u_abs_error` is in fractions of the interval width, and `variance_u_rel_error` uses normalized-position variance. For endpoint comparators the local mean is the returned mean minus the lower endpoint, divided by the actual width. Original-scale mean columns expose cancellation near zero. Normalized variance remains measurable when the original-scale variance underflows.
- [Summary](summary.json) reports maxima, denominators and baseline versions. The original stress grid is the `grid=yes` subset and has positive representable variances bounded by the squared width divided by four. Construction rejections, numerical failures and impossible variances have separate counts. [Domain cases](domain_cases.csv) includes float neighbors on both sides of the density-drop limit and invalid inputs.
- [Endpoint definition check](input_definitions.csv) treats the headline interval both as exact decimal endpoints and as the exact real values represented by binary64. The relative change in reference variance is about \(5.05\times10^{-9}\). The main tables compare methods using the latter definition. The explicit-width rows preserve the exact binary64 width as a separate input.
- [Bound study](bound_study.csv) checks that two independently evaluated 250-digit references agree well below the reported Gauss–Legendre rule error. For the near-limit quadratic case at order 14, the exact-arithmetic bound is about \(2.13\times10^{-13}\), the resolved quadrature error is about \(4.18\times10^{-26}\), and the total binary64 discrepancy is about \(9.31\times10^{-16}\). It compares the reference, the rule constructed at 250 digits, the exact binary64 rule evaluated at 250 digits, and the package's binary64 evaluation. Successive absolute differences divided by the reference variance quantify truncation, rule encoding and evaluation errors. Their sum bounds the observed discrepancy on each fixture. [Bound study figure](bound_study.png) · [Selected order by tolerance](tolerance_study.csv) · [Derivation](../paper/technical-note.md)

### Comparators and timing

| Method | Comparison outputs |
| --- | --- |
| SciPy legacy moments | `truncnorm.stats(moments="mv")` returns moments. Log mass comes from public normal CDF and log-CDF functions, using reflected survival probabilities for positive endpoints. |
| SciPy distribution object | `scipy.stats.truncate(Normal(), lb=a, ub=b)` uses its default `mean()` and `variance()` methods. |
| Scaled QUADPACK | Three adaptive integrations compute the mode-scaled normalizer, local first moment and centered variance. The coordinate scale is the smaller of the window width and the mode's effective tail width. The mass is restored in log space. |
| Scaled SciPy `quad_vec` | One adaptive integration computes the normalizer and local first moment and a second computes the centered local variance. Both use the maximum norm over components on a mesh shared by the windows. |
| Fixed Gauss–Legendre | A standalone fixed-order rule returns log mass, local mean and local variance. |
| Fixed density series | The same three outputs come from integrating a polynomial approximation of the midpoint-scaled density. |
| R truncnorm | `etruncnorm` and `vtruncnorm` return mean and variance. |
| stable-trunc-gaussian | The parallel interface uses native CPU Torch with float64 tensors and returns mean, variance and `log_Z`. The scalar comparison also times its sequential mean and variance interface. |
| Apache Commons Statistics | `TruncatedNormalDistribution` returns mean and variance. Log mass is the logarithm of the parent `NormalDistribution.probability`. The constructor can reject very small interval probabilities. |

Both adaptive quadrature comparisons request absolute and relative tolerances of `2e-14`. The benchmark records solver status, estimated error and evaluation count for each `quad_vec` call. Status 2 indicates roundoff at the requested tolerance, and the timing and independent comparison remain available. [SciPy vector quadrature interface](https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.quad_vec.html)

The scalar case is the sloped interval \([8,8.1]\), which makes the R uniform fallback's error visible. Batches of 81, 324, and 1,296 repeat the entire stress grid. A separate 128-window batch repeats an eight-case holdout of wider, sloped, and reflected or crossing windows. Python methods are interleaved in independently shuffled blocks using a fixed seed. The repetition table retains each method's position within the block. R and Java time the same input arrays in warmed processes. Java warms at least 500,000 window calls per workload and times at least 60,000 per repetition. Timing excludes dependency import, report generation, process startup, and subprocess transport. Errors compare the actual outputs for each workload against the high-precision decimal reference. [Median and interquartile timings](benchmark.csv) · [Per-run samples](benchmark_repetitions.csv) · [Benchmark conditions](benchmark_metadata.json)

Calibration uses separate high-drop and crossing fixtures and chooses the first Gauss–Legendre order and density-series degree that return all three finite outputs and meet the empirical error targets on every fixture. The targets are $10^{-10}$ for absolute log-mass error and $10^{-14}$ for absolute local-mean and relative local-variance errors. The script rechecks both choices on the timed grid and wider holdout. The package's adaptive order also evaluates a per-window analytic bound. [Calibration data](fixed_order_calibration.csv) · [Benchmark conditions](benchmark_metadata.json)

For the density series, let $s=a+h/2$, $q=h/2$, and $x=s+qt$ for $t\in[-1,1]$. The density relative to the midpoint is $g(t)=\exp(At+Bt^2/2)$, where $A=-sq$ and $B=-q^2$. Its coefficients satisfy $g_0=1$, $g_{-1}=0$ and $kg_k=Ag_{k-1}+Bg_{k-2}$ by differentiating $g$. Odd terms integrate to zero on the symmetric interval. The zeroth, first and second polynomial moments give the mass and local moments.

The threshold benchmark times the same output and the same chosen order at two tolerances. Each array has one boundary window. The exact window count is audited separately outside the timing loop. The table records 1,296 and 20,000 window runs. [Threshold benchmark](threshold_benchmark.csv)

The normalizer-refined bound yields a lower order on some cases in the tolerance table. For the near-limit window at relative tolerance `2e-13`, the public rule uses 15 nodes and the refined bound would select 14. Both the Python and browser adaptive selectors use the public bound. [Order and error comparisons](tolerance_study.csv)

Primary implementation references. [SciPy distribution source](https://github.com/scipy/scipy/blob/v1.18.1/scipy/stats/_continuous_distns.py) · [SciPy distribution-object truncation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.truncate.html) · [R truncnorm source](https://github.com/olafmersmann/truncnorm/blob/master/src/truncnorm.c) · [Stable truncated Gaussian release](https://pypi.org/project/stable-trunc-gaussian/1.3.9/) · [Apache Commons Statistics source](https://commons.apache.org/proper/commons-statistics/commons-statistics-distribution/apidocs/src-html/org/apache/commons/statistics/distribution/TruncatedNormalDistribution.html) · [SciPy quadrature interface](https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.quad.html)

### Common-anchor probability ratios

The ratio adapter cancels the common anchor density analytically, uses `expm1` and `log1p` for the factored nodewise exponent differences, and uses a relative width difference for nearby widths. [Independent high-precision comparison](mass_ratio.csv) · [Derivation](../paper/technical-note.md#log-probability-ratios-under-a-shared-anchor)

## Statistical consequences

![Hard-window coverage and an ordinary rounded-weather fit](figures/inference.png)

### Exact observations after hard selection

The deterministic grid starts with fixed normal location and known unit scale. For an exact observation conditional on being in the window, observed location information per selected observation equals the conditional variance. [Curvature table](hard_window_curvature.csv)

The simulation uses deliberately oversampled windows. Uniform rejection in local coordinates draws from the exact conditional density without waiting for events this rare in an unselected normal sample. These are controlled stress experiments rather than estimates of measurement prevalence. The natural local-slope parameter is $\eta=(\mu-A)h$ for unit scale and fixed lower endpoint $A$ and width $h$. Each design uses 600 independent repetitions with fixed seed streams. The four narrow-window stress designs use 512 conditional observations per fit. The sensitivity experiment uses width 0.01 and crosses generating slopes −0.65, 0, and 0.65 with sample sizes 128 and 1,024. A common unconstrained maximum likelihood fit uses independent adaptive integration and a bracket that expands when needed. Selected likelihood normalizers, optima, and variances are checked against 80-digit integration.

To isolate the moment calculation, the Wald methods for each repetition use the same fit and aligned binary64 standardized endpoints to compute curvature. The recorded width-alignment drift is distinct from the baseline's variance discrepancy. The exercise uses nominal 95% pointwise Wald intervals in the local parameter. `available_intervals` counts positive finite variance outputs, including values above the support ceiling, so the consequences of using those values are observable. `possible_moment_outputs` separately counts estimates that respect the support bound. `coverage_given_available` and its binomial Monte Carlo standard error use the available count as their denominator. Separate 95% Wilson intervals describe simulation uncertainty among available intervals and over all replicates. Overall coverage counts failures to return an interval in the denominator, including fits outside the package’s supported density drop. Such fits remain in the independent and SciPy comparisons. The bias in the common fit is reported with its Monte Carlo standard error.

In the window with lower endpoint 5 and nominal width \(10^{-5}\), the package and reference intervals both covered in 575 of 600 repetitions. SciPy produced 237 positive finite values in this setting, with one interval covering, and all 237 of those variance values exceeded the support ceiling. The baseline's positive outputs are useful as a diagnostic of how a downstream curvature calculation can fail. This is a fixed-window, weak-information example. It does not model how much information remains in an unfiltered sample. [Coverage and Monte Carlo errors](hard_window_coverage.csv) · [Seed and settings](inference_summary.json)

Individual simulation results are available on request. Run from the checkout to rebuild the summaries and save the individual rows to `replications.csv`.

```sh
uv run --locked --all-groups python validation/inference.py --replications replications.csv
```

```text
Finished the simulations and weather fits. See validation/inference_summary.json.
Saved individual simulation results to replications.csv.
```

The labels in the coverage figure use the generating lower and upper endpoints. The fitted standardized lower endpoint varies with the fitted location. In the window generated from lower endpoint 40 and nominal width $10^{-6}$, the median absolute fitted lower endpoint is about 99,353. The package covered in 567 of 600 fits, with a 95% Monte Carlo Wilson interval of 92.4% to 96.1%. SciPy covered in 0 of 600 fits, with a 95% Monte Carlo upper endpoint of about 0.64%.

The likelihood-ratio interval uses the common local likelihood without differentiating the moment estimate. Coverage is tested by comparing $2n[(\widehat\eta-\eta_0)\bar u-\log J(\widehat\eta)+\log J(\eta_0)]$ with the nominal 95% chi-square cutoff with one degree of freedom. Here $J(\eta)=\int_0^1\exp(\eta u-h^2u^2/2)\,du$. In the far-tail design the likelihood-ratio interval covers in 566 of 600 fits, compared with 567 for the adaptive-reference Wald interval. The paired difference is −0.167 percentage points with paired Monte Carlo standard error 0.167 points. The paired table reports both the all-fit contrast, which codes unavailable intervals as uncovered, and the contrast among fits on which both methods return an interval. It uses the signed per-fit indicator difference and a conservative 95% interval from exact binomial intervals for the two discordant categories with Bonferroni adjustment. [Paired coverage and uncertainty](hard_window_paired.csv)

The endpoint sensitivity check holds the same far-tail fits fixed and moves both fitted endpoints by one binary64 step in either direction. All 600 represented widths remain the same. Every SciPy result is finite, while the number that are positive is 206 at the original endpoints, 171 after moving down, and 168 after moving up. None of those positive SciPy values is within the support ceiling. The package has 600 support-compatible variances in all three comparisons and covers in 567 fits each time. [Endpoint sensitivity table](endpoint_sensitivity.csv)

In the slope sensitivity comparison, 77 and 83 of the 600 fits at slopes $-0.65$ and $0.65$ with 128 observations exceeded the package's supported density drop. With 1,024 observations, only one fit across the two corresponding designs exceeded the limit. The separate validation policy uses the package only for supported fits and otherwise evaluates the same aligned window by scaled adaptive integration. At 128 observations the package alone covers in 510 and 494 fits of 600 when unavailable fits count as uncovered. The fallback policy produces 600 intervals in both designs and improves those totals to 573 and 566, matching the likelihood-ratio totals for these designs. These policy results include the independently measured fallback route. The package itself retains its narrow-window scope. [Coverage and scope by design](hard_window_coverage.csv)

Two stable variance controls keep the same fit and use the uniform conditional variance $h^2/12$ or the variance of the linear-tilt model on the local interval. The latter drops the quadratic term in the local log density, retaining the slope $\eta=-ah$ at the aligned lower endpoint. Its local variance is $1/\eta^2-e^{-|\eta|}/(1-e^{-|\eta|})^2$, using a series near the uniform limit. Across 6,000 fits the uniform approximation misses coverage in 10 fits covered by adaptive Wald, including 2 of the original 2,400 narrow-window fits. The linear-tilt control agrees on all coverage decisions, with maximum relative variance difference about $1.09\times10^{-5}$ here. This experiment establishes a benefit against the failing legacy moment call and measures how much of that benefit is available from stable approximations. [Paired results](hard_window_paired.csv) · [Coverage results](hard_window_coverage.csv)

### Rounded observation events

The public temperature example uses published decimal records as centers of hypothetical 0.1 °C bins, with a common plug-in scale. The reference evaluates fixed bin and scale inputs and solves the location score in 80-digit arithmetic. The fitted reference is 3.835 °C after display rounding. Holding each binary64 score and its bracket fixed while tightening the root tolerance changes the largest method discrepancy from about \(4.80\times10^{-14}\) to \(8.06\times10^{-15}\) °C. The result table separates the signed solver residual from the score arithmetic error using the high-precision curvature and reports the linearization remainder. [Ordinary-bin fit table](weather_fit.csv) · [Data source, assumptions, and licence](data/README.md)

The selected-bin example uses the five recorded bin centers from −0.2 to +0.2 °C, containing 20 records. The likelihood conditions on selection in the union of those rounded bins. At the optimum the package is used for the individual bins, and the scaled adaptive fallback is used for the common selection normalizer. Using one common anchor for the local selection score reduces the policy's location error from about \(2.40\times10^{-11}\) to \(5.15\times10^{-14}\) °C at the same root tolerance. The fitted local slope is about −1.559 with model-based standard error 0.841. The selection band's log-density drop at the reference fit is about 1.563. The narrow selection leaves weak information about the latent unselected location, with a model-based standard error of about 62 °C. The selected fit serves as a numerical check of the conditional likelihood. The fixed plug-in scale and time dependence limit interpretation. [Selected-bin fit table](weather_selected_fit.csv)

## Browser parity

The static demo executes a JavaScript translation of the numerical algorithm with the exported Python quadrature rules. The comparison submits the original stress grid and edge fixtures through the JavaScript entry point and the installed Python package. It compares numerical fields, selected order, underflow classifications, and input rejections. The static data include the independently measured comparators and omit unavailable methods from the controls and the validation table. The table is regenerated from the run summary. The plotted error compares the actual browser binary64 value against the exported decimal reference, preserving discrepancies below a binary64 spacing. The calculator can copy or download its inputs and results in binary64 round-trip decimal form. The selected grid row can also be copied, including the high-precision decimal references. [Per-field parity CSV](demo_parity.csv) · [Parity summary](demo_parity.json) · [Demo](../docs/index.html)

Run `uv run --locked --all-groups python validation/demo_parity.py` to repeat the Python and Node comparison. To check the calculator in a browser, open `docs/index.html` from the checkout. Submit the default window and expand the details. Then try `[-4, 4]` and check that the error points to the CSV command for wider windows.
