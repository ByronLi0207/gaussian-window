"""Measure the inferential consequences of moment error on matched inputs."""

from __future__ import annotations

import csv
import json
import math
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import mpmath as mp
import numpy as np
from baselines import adaptive_moments as scaled_adaptive_moments
from baselines import scipy_log_mass
from numpy.typing import NDArray
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import ndtri
from scipy.stats import beta, truncnorm

from gaussian_window import window_moments, window_moments_from_width

HERE = Path(__file__).resolve().parent
SEED = 129749
REPLICATES = 600
OBSERVATIONS = 512
NOMINAL_COVERAGE = 0.95
WALD_QUANTILE = float(ndtri((1 + NOMINAL_COVERAGE) / 2))
LR_CUTOFF = WALD_QUANTILE**2
MP_DIGITS = 80
HARD_ANCHORS = (0.0, 5.0, 8.0, 20.0, 40.0)
HARD_WIDTHS = (1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8)
SIMULATION_WINDOWS = ((5.0, 1e-3), (5.0, 1e-5), (8.0, 1e-6), (40.0, 1e-6))
SLOPE_GRID = (-0.65, 0.0, 0.65)
SLOPE_SAMPLE_SIZES = (128, 1024)
SLOPE_WIDTH = 0.01
BIN_WIDTH_C = 0.1
SELECTED_CENTERS_C = (-0.2, 0.2)
WEATHER_SOLVER_XTOL = 1e-14
WEATHER_LOOSE_SOLVER_XTOL = 2e-12
WEATHER_SOLVER_RTOL = 4 * np.finfo(float).eps
PAIRED_CONTRASTS = (
    ("gaussian_window", "scipy"),
    ("gaussian_window_adaptive_fallback", "gaussian_window"),
    ("likelihood_ratio", "adaptive_reference"),
    ("uniform_variance", "adaptive_reference"),
    ("linear_tilt_variance", "adaptive_reference"),
)


def write_table(name: str, rows: list[dict]) -> None:
    with (HERE / name).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def scipy_moments(a: NDArray, b: NDArray) -> tuple[NDArray, NDArray]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mean, variance = truncnorm.stats(a, b, moments="mv")
    return np.asarray(mean), np.asarray(variance)


def adaptive_moments(density: Callable[[float], float], limit: float) -> tuple[float, float, float]:
    def integrate(moment: int) -> float:
        return quad(
            lambda u: u**moment * density(u),
            0,
            limit,
            epsabs=2e-13,
            epsrel=2e-13,
        )[0]

    mass = integrate(0)
    mean = integrate(1) / mass
    return math.log(mass), mean, integrate(2) / mass - mean**2


def local_reference(eta: float, width: float) -> tuple[float, float, float]:
    """Independent adaptive integrals for the local log normalizer and moments."""
    curvature = width**2
    rate = max(-eta, eta - curvature)
    if rate <= 64:
        return adaptive_moments(lambda u: math.exp(u * (eta - 0.5 * curvature * u)), 1)

    # Scale the distance from the modal endpoint so steep densities do not
    # disappear at the adaptive rule's nodes. Beyond distance 80, the scaled
    # integrand is bounded above by exp(-80) and decays at least exponentially.
    reflected = eta > 0
    log_mass, mean, variance = adaptive_moments(
        lambda t: math.exp(-t - 0.5 * curvature * (t / rate) ** 2), min(80.0, rate)
    )
    offset = eta - 0.5 * curvature if reflected else 0.0
    mean = 1 - mean / rate if reflected else mean / rate
    return offset + (log_mass - math.log(rate)), mean, variance / rate / rate


def slope_score(eta: float, width: float, sample_mean: float) -> float:
    return local_reference(eta, width)[1] - sample_mean


def fit_slope(width: float, sample_mean: float) -> float:
    """Invert the strictly increasing mean on the unconstrained local slope."""
    if not 0 < sample_mean < 1:
        raise ValueError("The local sample mean must lie strictly between zero and one")
    if not 0 < width <= 2 * math.sqrt(2):
        raise ValueError("The hard-window width must be positive and at most 2√2")
    midpoint = 0.5 * width**2
    if sample_mean == 0.5:
        return midpoint

    # Preserve the original bracket when it already contains the root. This
    # keeps the frozen stress scenarios comparable across report revisions.
    args = (width, sample_mean)
    if slope_score(-0.95, *args) <= 0 <= slope_score(0.95, *args):
        return brentq(slope_score, -0.95, 0.95, args=args, xtol=1e-13)

    # After reflection, the fitted root is below the symmetric slope. The
    # objective compares the smaller tail mean directly near the endpoints.
    reflected = sample_mean > 0.5
    target = 1 - sample_mean if reflected else sample_mean
    distance = 1.0
    args = (width, target)
    while slope_score(midpoint - distance, *args) > 0:
        distance *= 2
        if not math.isfinite(distance):
            raise ValueError("Cannot bracket a finite slope for this local sample mean")
    root = brentq(slope_score, midpoint - distance, midpoint, args=args, xtol=1e-13)
    return width**2 - root if reflected else root


def high_precision_local(eta: mp.mpf, width: mp.mpf) -> tuple[mp.mpf, mp.mpf, mp.mpf]:
    def density(u: mp.mpf) -> mp.mpf:
        return mp.exp(u * (eta - width**2 * u / 2))

    mass = mp.quad(density, [0, 1])
    mean = mp.quad(lambda u: u * density(u), [0, 1]) / mass
    var = mp.quad(lambda u: (u - mean) ** 2 * density(u), [0, 1]) / mass
    return mp.log(mass), mean, var


def high_precision_variance(a: float, b: float) -> float:
    with mp.workdps(MP_DIGITS):
        lo, hi = mp.mpf(a), mp.mpf(b)
        width = hi - lo
        _, _, var = high_precision_local(-lo * width, width)
        return float(var * width**2)


def sample_means(
    a: float, width: float, seed: np.random.SeedSequence, observations: int = OBSERVATIONS
) -> NDArray[np.float64]:
    """Draw exact conditional samples by uniform rejection in local coordinates."""
    rng = np.random.default_rng(seed)
    remaining = REPLICATES * observations
    mode = min(1.0, max(0.0, -a / width))
    peak = -width * mode * (a + 0.5 * width * mode)
    batches = []
    while remaining:
        size = max(64, 2 * remaining)
        proposals = rng.random(size)
        log_acceptance = -width * proposals * (a + 0.5 * width * proposals) - peak
        accepted = proposals[np.log(rng.random(size)) <= log_acceptance][:remaining]
        batches.append(accepted)
        remaining -= len(accepted)
    return np.concatenate(batches).reshape(REPLICATES, observations).mean(axis=1)


def finite_or_empty(value: float) -> float | None:
    return float(value) if math.isfinite(value) else None


def binomial_metrics(successes: int, total: int) -> tuple[float | None, ...]:
    if total == 0:
        return (None, None, None, None)
    p = successes / total
    mcse = math.sqrt(p * (1 - p) / total)
    z = WALD_QUANTILE
    divisor = 1 + z**2 / total
    center = (p + z**2 / (2 * total)) / divisor
    radius = z * math.sqrt(mcse**2 + z**2 / (4 * total**2)) / divisor
    lower = 0.0 if successes == 0 else max(0.0, center - radius)
    upper = 1.0 if successes == total else min(1.0, center + radius)
    return p, mcse, lower, upper


def coverage_metrics(successes: int, available: int, replicates: int) -> dict[str, float | None]:
    names = (
        "coverage_given_available",
        "coverage_mcse_given_available",
        "coverage_mc95_lower",
        "coverage_mc95_upper",
        "covered_over_all_replicates",
        "coverage_mcse_over_all_replicates",
        "coverage_over_all_mc95_lower",
        "coverage_over_all_mc95_upper",
    )
    values = binomial_metrics(successes, available) + binomial_metrics(successes, replicates)
    return dict(zip(names, values, strict=True))


def paired_coverage(
    first_covered: NDArray,
    second_covered: NDArray,
    first_available: NDArray,
    second_available: NDArray,
) -> list[dict]:
    """Compare paired coverage with explicit all-fit and both-available denominators."""
    first = first_covered & first_available
    second = second_covered & second_available
    common = first_available & second_available
    tail = (1 - NOMINAL_COVERAGE) / 4

    def category_interval(count: int, size: int) -> tuple[float, float]:
        # Allocate half of the total error budget to each discordance category.
        lower = 0.0 if count == 0 else float(beta.ppf(tail, count, size - count + 1))
        upper = 1.0 if count == size else float(beta.isf(tail, count + 1, size - count))
        return lower, upper

    context = {
        "replicates": len(first),
        "first_available": int(first_available.sum()),
        "second_available": int(second_available.sum()),
        "n_both_available": int(common.sum()),
    }
    rows = []
    for denominator, mask in (("all_replicates", np.ones_like(common)), ("both_available", common)):
        x, y = first[mask], second[mask]
        size = len(x)
        plus = int((x & ~y).sum())
        minus = int((y & ~x).sum())
        difference = (plus - minus) / size if size else None
        delta = x.astype(int) - y.astype(int)
        mcse = float(delta.std(ddof=1) / math.sqrt(size)) if size > 1 else None
        lower, upper = None, None
        if size:
            plus_l, plus_u = category_interval(plus, size)
            minus_l, minus_u = category_interval(minus, size)
            lower, upper = plus_l - minus_u, plus_u - minus_l
        rows.append(
            {
                **context,
                "denominator": denominator,
                "n_pairs": size,
                "first_only_covered": plus,
                "second_only_covered": minus,
                "both_covered": int((x & y).sum()),
                "neither_covered": int((~x & ~y).sum()),
                "coverage_difference": difference,
                "paired_mcse": mcse,
                "coverage_diff_mc95_lower": lower,
                "coverage_diff_mc95_upper": upper,
            }
        )
    return rows


def likelihood_ratio_statistics(
    fits: NDArray, means: NDArray, eta_true: float, width: float, observations: int
) -> NDArray:
    """Evaluate the profile likelihood-ratio statistic at the generating slope."""
    true_normalizer = local_reference(eta_true, width)[0]
    fitted_normalizers = np.asarray([local_reference(eta, width)[0] for eta in fits])
    statistics = (
        2 * observations * ((fits - eta_true) * means - fitted_normalizers + true_normalizer)
    )
    if np.any(statistics < -1e-10):
        raise ValueError("A fitted likelihood is below the likelihood at the generating slope")
    return np.maximum(statistics, 0.0)


def linear_tilt_unit_variance(slopes: NDArray) -> NDArray:
    """Variance on [0,1] under density proportional to exp(slope*u)."""
    t = np.abs(np.asarray(slopes, dtype=float))
    result = np.empty_like(t)
    small = t <= 0.5
    # The second derivative of log(expm1(t)/t) has these Bernoulli
    # coefficients B_(2k)*(2k−1)/(2k)! for powers t^(2k−2).
    bernoulli_pairs = (
        (1, 6),
        (-1, 30),
        (1, 42),
        (-1, 30),
        (5, 66),
        (-691, 2730),
        (7, 6),
        (-3617, 510),
    )
    coefficients = [
        (p / q) * (2 * k - 1) / math.factorial(2 * k)
        for k, (p, q) in enumerate(bernoulli_pairs, start=1)
    ]
    result[small] = np.polynomial.polynomial.polyval(t[small] ** 2, coefficients)
    large = t[~small]
    result[~small] = (1 / large) ** 2 - np.exp(-large) / (-np.expm1(-large)) ** 2
    return result


def curvature_grid() -> list[dict]:
    rows = []
    for a in HARD_ANCHORS:
        for nominal_width in HARD_WIDTHS:
            b = a + nominal_width
            width = b - a
            baseline = float(scipy_moments(np.asarray(a), np.asarray(b))[1])
            proposed = float(window_moments(a, b).variance)
            reference = high_precision_variance(a, b)
            ceiling = width**2 / 4
            rows.append(
                {
                    "a": a,
                    "b": b,
                    "nominal_width": nominal_width,
                    "binary_width": width,
                    "observations": OBSERVATIONS,
                    "variance_ceiling": ceiling,
                    "reference_information": OBSERVATIONS * reference,
                    "package_information": OBSERVATIONS * proposed,
                    "scipy_information": finite_or_empty(OBSERVATIONS * baseline),
                    "reference_mu_se": 1 / math.sqrt(OBSERVATIONS * reference),
                    "package_mu_se": 1 / math.sqrt(OBSERVATIONS * proposed),
                    "scipy_mu_se": (
                        1 / math.sqrt(OBSERVATIONS * baseline) if 0 < baseline < math.inf else None
                    ),
                    "scipy_se_ratio": math.sqrt(reference / baseline)
                    if 0 < baseline < math.inf
                    else None,
                    "scipy_variance_possible": math.isfinite(baseline) and 0 < baseline <= ceiling,
                }
            )
    return rows


@dataclass(frozen=True)
class CoverageDesign:
    family: str
    generated_lower: float
    nominal_width: float
    observations: int


def coverage_designs() -> list[CoverageDesign]:
    # Append the sensitivity cases so the stress cases keep their seed streams.
    stress = [
        CoverageDesign("narrow_window_stress", a, h, OBSERVATIONS) for a, h in SIMULATION_WINDOWS
    ]
    sensitivity = [
        CoverageDesign("slope_sample_size", -eta / SLOPE_WIDTH, SLOPE_WIDTH, observations)
        for observations in SLOPE_SAMPLE_SIZES
        for eta in SLOPE_GRID
    ]
    return stress + sensitivity


def fitted_window_scope(lower: NDArray, upper: NDArray) -> tuple[NDArray, NDArray]:
    """Separate each aligned fitted window's density drop from package eligibility."""
    mode = np.abs(np.clip(0.0, lower, upper))
    radius = np.maximum(np.abs(lower), np.abs(upper))
    drop = (radius - mode) * (0.5 * radius + 0.5 * mode)
    eligible = drop <= 1.0
    # At the boundary let the package check the exact binary64 interval.
    for index in np.flatnonzero(np.abs(drop - 1.0) <= 8 * np.finfo(float).eps):
        try:
            window_moments(lower[index], upper[index])
        except ValueError:
            eligible[index] = False
        else:
            eligible[index] = True
    return drop, eligible


def variance_status(variances: NDArray, widths: NDArray) -> tuple[NDArray, NDArray, NDArray]:
    finite = np.isfinite(variances)
    positive = finite & (variances > 0)
    possible = positive & (variances <= widths**2 / 4)
    return finite, positive, possible


def fill_outside_scope(
    lower: NDArray, upper: NDArray, package_vars: NDArray, package_in_scope: NDArray
) -> NDArray:
    """Use centered adaptive quadrature only for windows outside package scope."""
    result = package_vars.copy()
    for i in np.flatnonzero(~package_in_scope):
        a, b = float(lower[i]), float(upper[i])
        result[i] = scaled_adaptive_moments(a, b - a).variance
    return result


def coverage_rows() -> tuple[list[dict], list[dict], list[dict]]:
    summaries, details, contrasts = [], [], []
    designs = coverage_designs()
    seeds = np.random.SeedSequence(SEED).spawn(len(designs))
    for design, seed in zip(designs, seeds, strict=True):
        a, nominal_width = design.generated_lower, design.nominal_width
        generated_upper = a + nominal_width
        width = generated_upper - a
        eta_true = -a * width
        means = sample_means(a, width, seed, design.observations)
        fits = np.array([fit_slope(width, float(mean)) for mean in means])

        # Use one shared fit and the same binary64 standardized endpoints for
        # every curvature implementation. Record the resulting width drift.
        lower = -fits / width
        upper = lower + width
        aligned_width = upper - lower
        if np.any(aligned_width <= 0) or not np.all(np.isfinite(lower) & np.isfinite(upper)):
            raise ValueError("A declared coverage design produced invalid aligned endpoints")
        fitted_drop, package_in_scope = fitted_window_scope(lower, upper)
        outside_package_scope = int((~package_in_scope).sum())
        median_abs_fitted_lower = float(np.median(np.abs(lower)))
        ref_vars = np.array(
            [
                w**2 * local_reference(-lo * w, w)[2]
                for lo, w in zip(lower, aligned_width, strict=True)
            ]
        )
        package_vars = np.full(REPLICATES, np.nan)
        package_vars[package_in_scope] = np.asarray(
            window_moments(lower[package_in_scope], upper[package_in_scope]).variance
        )
        policy_vars = fill_outside_scope(lower, upper, package_vars, package_in_scope)
        scipy_vars = scipy_moments(lower, upper)[1]
        uniform_vars = aligned_width**2 / 12
        tilt_vars = aligned_width**2 * linear_tilt_unit_variance(-lower * aligned_width)
        likelihood_ratios = likelihood_ratio_statistics(
            fits, means, eta_true, width, design.observations
        )

        mle_errors, ll_errors, ref_errors, lr_errors = [], [], [], []
        with mp.workdps(MP_DIGITS):
            mp_width = mp.mpf(width)
            mp_truth = -mp.mpf(a) * mp_width
            mp_true_j = high_precision_local(mp_truth, mp_width)[0]
            for i in (0, REPLICATES // 2, REPLICATES - 1):
                target = mp.mpf(float(means[i]))
                e = float(fits[i])
                mp_eta = mp.findroot(
                    lambda q, w=mp_width, y=target: high_precision_local(q, w)[1] - y, e
                )
                exact_log_j = high_precision_local(mp.mpf(e), mp_width)[0]
                mle_errors.append(abs(e - float(mp_eta)))
                ll_errors.append(abs(local_reference(e, width)[0] - float(exact_log_j)))
                ref = high_precision_variance(float(lower[i]), float(upper[i]))
                ref_errors.append(abs(float(ref_vars[i]) / ref - 1))
                mp_fit_j = high_precision_local(mp_eta, mp_width)[0]
                mp_lr = (
                    2 * design.observations * ((mp_eta - mp_truth) * target - mp_fit_j + mp_true_j)
                )
                lr_errors.append(abs(float(likelihood_ratios[i]) - float(mp_lr)))
        assert max(mle_errors) < 1e-11
        assert max(ll_errors) < 1e-12
        assert max(ref_errors) < 1e-12
        assert max(lr_errors) < 1e-10
        assert (
            np.max(abs(package_vars[package_in_scope] / ref_vars[package_in_scope] - 1), initial=0)
            < 1e-12
        )
        assert np.max(abs(policy_vars / ref_vars - 1)) < 1e-12

        outcomes = {}
        reference_se = width / np.sqrt(design.observations * ref_vars)
        for method, variance_outputs in (
            ("adaptive_reference", ref_vars),
            ("gaussian_window", package_vars),
            ("gaussian_window_adaptive_fallback", policy_vars),
            ("scipy", scipy_vars),
            ("uniform_variance", uniform_vars),
            ("linear_tilt_variance", tilt_vars),
            ("likelihood_ratio", None),
        ):
            fallback_rows = (~package_in_scope) & (method == "gaussian_window_adaptive_fallback")
            ses = np.full(REPLICATES, np.nan)
            if variance_outputs is None:
                variances = np.full(REPLICATES, np.nan)
                finite = possible = np.zeros(REPLICATES, dtype=bool)
                available = np.isfinite(likelihood_ratios)
                covered = available & (likelihood_ratios <= LR_CUTOFF)
            else:
                variances = variance_outputs
                finite, available, possible = variance_status(variances, aligned_width)
                ses[available] = width / np.sqrt(design.observations * variances[available])
                covered = available & (abs(fits - eta_true) <= WALD_QUANTILE * ses)
            outcomes[method] = covered, available
            count = int(available.sum())
            cover_count = int(covered.sum())
            summaries.append(
                {
                    "a": a,
                    "generated_upper": generated_upper,
                    "nominal_width": nominal_width,
                    "binary_width": width,
                    "simulation_family": design.family,
                    "method": method,
                    "interval_kind": "likelihood_ratio" if variance_outputs is None else "wald",
                    "seed": SEED,
                    "child_seed_index": seed.spawn_key[0],
                    "replicates": REPLICATES,
                    "sample_size": design.observations,
                    "eta_true": eta_true,
                    "mle_bias_eta": float(np.mean(fits - eta_true)),
                    "mle_bias_mcse_eta": float(np.std(fits, ddof=1) / math.sqrt(REPLICATES)),
                    "available_intervals": count,
                    "finite_variance_outputs": int(finite.sum())
                    if variance_outputs is not None
                    else None,
                    "possible_moment_outputs": int(possible.sum())
                    if variance_outputs is not None
                    else None,
                    "outside_package_scope_fits": outside_package_scope,
                    "adaptive_fallback_calls": int(fallback_rows.sum()),
                    "median_abs_fitted_lower": median_abs_fitted_lower,
                    "max_fitted_log_density_drop": float(np.max(fitted_drop)),
                    "covered": cover_count,
                    **coverage_metrics(cover_count, count, REPLICATES),
                    "median_se_ratio": float(np.median(ses[available] / reference_se[available]))
                    if count and variance_outputs is not None
                    else None,
                    "max_variance_rel_error_vs_adaptive": (
                        float(np.max(abs(variances[available] / ref_vars[available] - 1)))
                        if count and variance_outputs is not None
                        else None
                    ),
                    "max_alignment_width_rel_error": float(np.max(abs(aligned_width / width - 1))),
                    "high_precision_digits": MP_DIGITS,
                    "high_precision_spot_checks": len(mle_errors),
                    "max_mle_abs_error_vs_mp": max(mle_errors),
                    "max_log_normalizer_abs_error_vs_mp": max(ll_errors),
                    "max_reference_var_rel_error_vs_mp": max(ref_errors),
                    "max_lr_statistic_abs_error_vs_mp": max(lr_errors),
                }
            )
            for i, estimate in enumerate(fits):
                details.append(
                    {
                        "a": a,
                        "generated_upper": generated_upper,
                        "nominal_width": nominal_width,
                        "simulation_family": design.family,
                        "sample_size": design.observations,
                        "method": method,
                        "replicate": i + 1,
                        "eta_hat": float(estimate),
                        "sample_mean_u": float(means[i]),
                        "lr_statistic_at_truth": float(likelihood_ratios[i]),
                        "aligned_a": float(lower[i]),
                        "aligned_b": float(upper[i]),
                        "fitted_log_density_drop": float(fitted_drop[i]),
                        "package_in_scope": bool(package_in_scope[i]),
                        "variance": finite_or_empty(variances[i]),
                        "se_eta": finite_or_empty(ses[i]),
                        "available": bool(available[i]),
                        "finite_variance": bool(finite[i])
                        if variance_outputs is not None
                        else None,
                        "possible_variance": bool(possible[i])
                        if variance_outputs is not None
                        else None,
                        "used_adaptive_fallback": bool(fallback_rows[i]),
                        "covered": bool(covered[i]),
                    }
                )
        for first, second in PAIRED_CONTRASTS:
            first_covered, first_available = outcomes[first]
            second_covered, second_available = outcomes[second]
            pair_rows = paired_coverage(
                first_covered, second_covered, first_available, second_available
            )
            contrasts.extend(
                {
                    "simulation_family": design.family,
                    "generated_lower": a,
                    "generated_upper": generated_upper,
                    "nominal_width": nominal_width,
                    "sample_size": design.observations,
                    "eta_true": eta_true,
                    "first_method": first,
                    "second_method": second,
                    **row,
                }
                for row in pair_rows
            )
    return summaries, details, contrasts


def endpoint_sensitivity(replications: list[dict]) -> list[dict]:
    """Hold the refits fixed and perturb the matched evaluation endpoints."""
    generated_a, nominal_width = SIMULATION_WINDOWS[-1]
    selected = [
        row
        for row in replications
        if row["method"] == "scipy"
        and row["a"] == generated_a
        and row["nominal_width"] == nominal_width
    ]
    lower = np.array([row["aligned_a"] for row in selected])
    upper = np.array([row["aligned_b"] for row in selected])
    original_width = upper - lower
    generated_width = (generated_a + nominal_width) - generated_a
    eta_true = -generated_a * generated_width
    fits = np.array([row["eta_hat"] for row in selected])
    baseline = {}
    summaries = []
    for name, direction in (
        ("original", None),
        ("one_ulp_down", -math.inf),
        ("one_ulp_up", math.inf),
    ):
        a, b = (
            (lower, upper)
            if direction is None
            else (np.nextafter(lower, direction), np.nextafter(upper, direction))
        )
        width = b - a
        for method, variances in (
            ("gaussian_window", np.asarray(window_moments(a, b).variance)),
            ("scipy", scipy_moments(a, b)[1]),
        ):
            finite, positive, possible = variance_status(variances, width)
            if direction is None:
                baseline[method] = (variances, positive)
            initial, initial_positive = baseline[method]
            common = positive & initial_positive
            relative_change = np.max(abs(variances[common] / initial[common] - 1), initial=0.0)
            se = generated_width / np.sqrt(OBSERVATIONS * variances[positive])
            covered = abs(fits[positive] - eta_true) <= WALD_QUANTILE * se
            summaries.append(
                {
                    "generated_lower": generated_a,
                    "generated_upper": generated_a + nominal_width,
                    "shift": name,
                    "method": method,
                    "replicates": len(fits),
                    "unchanged_binary_widths": int(np.count_nonzero(width == original_width)),
                    "finite_variance_outputs": int(finite.sum()),
                    "positive_finite_variance_outputs": int(positive.sum()),
                    "support_compatible_variance_outputs": int(possible.sum()),
                    "positive_status_changes_vs_original": int(
                        (positive != initial_positive).sum()
                    ),
                    "max_relative_variance_change_among_common_positive": float(relative_change),
                    "covered_over_all_replicates": int(covered.sum()),
                }
            )
    return summaries


@dataclass(frozen=True)
class FitInputs:
    bins: NDArray[np.float64]
    counts: NDArray[np.int64]
    scale: float
    selected_centers: tuple[float, float] | None = None


def weather_terms(inputs: FitInputs) -> tuple[NDArray, NDArray, NDArray]:
    if inputs.selected_centers is None:
        return inputs.bins, inputs.bins, inputs.counts
    first, last = inputs.selected_centers
    return (
        np.append(inputs.bins, first),
        np.append(inputs.bins, last),
        np.append(inputs.counts, -inputs.counts.sum()),
    )


def mp_bin_moments(a: mp.mpf, b: mp.mpf) -> tuple[mp.mpf, mp.mpf, mp.mpf]:
    s2 = mp.sqrt(2)
    if a >= 0:
        mass = (mp.erfc(a / s2) - mp.erfc(b / s2)) / 2
    elif b <= 0:
        mass = (mp.erfc(-b / s2) - mp.erfc(-a / s2)) / 2
    else:
        mass = (mp.erf(b / s2) - mp.erf(a / s2)) / 2
    normalizer = mp.sqrt(2 * mp.pi) * mass
    left, right = mp.exp(-(a**2) / 2), mp.exp(-(b**2) / 2)
    mean = (left - right) / normalizer
    variance = 1 + (a * left - b * right) / normalizer - mean**2
    return mp.log(mass), mean, variance


def weather_moments(a: NDArray, b: NDArray, method: str) -> tuple[NDArray, NDArray, NDArray]:
    if method == "gaussian_window":
        result = window_moments(a, b)
        return np.asarray(result.log_mass), np.asarray(result.mean), np.asarray(result.variance)
    if method == "scipy":
        mean, var = scipy_moments(a, b)
        return scipy_log_mass(a, b), mean, var
    if method == "gaussian_window_adaptive_fallback":
        eligible = fitted_window_scope(a, b)[1]
        mass, mean, variance = (np.empty_like(a) for _ in range(3))
        in_scope = window_moments(a[eligible], b[eligible])
        mass[eligible], mean[eligible], variance[eligible] = (
            in_scope.log_mass,
            in_scope.mean,
            in_scope.variance,
        )
        for i in np.flatnonzero(~eligible):
            width = float(b[i] - a[i])
            result = scaled_adaptive_moments(float(a[i]), width)
            mass[i] = result.log_mass
            mean[i] = a[i] + width * result.mean_u
            variance[i] = result.variance
        return mass, mean, variance
    if method == "old_endpoint_rounded_reference":
        with mp.workdps(MP_DIGITS):
            values = np.array(
                [
                    tuple(float(x) for x in mp_bin_moments(mp.mpf(float(lo)), mp.mpf(float(hi))))
                    for lo, hi in zip(a, b, strict=True)
                ]
            )
        return values[:, 0], values[:, 1], values[:, 2]
    raise ValueError(f"Unknown weather moment method {method!r}")


def weather_endpoints(location: float, inputs: FitInputs) -> tuple[NDArray, NDArray, NDArray]:
    left, right, counts = weather_terms(inputs)
    half = BIN_WIDTH_C / 2
    return (left - half - location) / inputs.scale, (right + half - location) / inputs.scale, counts


def selected_weather_common_anchor(
    location: float, inputs: FitInputs, method: str
) -> tuple[float, float, float]:
    """Calculate the selected likelihood score in one local selection coordinate."""
    if inputs.selected_centers is None:
        raise ValueError("A selected weather likelihood needs a selection window")
    first, last = inputs.selected_centers
    selection_width = (last - first) + BIN_WIDTH_C
    left, right, counts = weather_terms(inputs)
    offsets = left - first
    widths = (right - left) + BIN_WIDTH_C
    anchor = (first - BIN_WIDTH_C / 2 - location) / inputs.scale
    lower = anchor + offsets / inputs.scale
    standardized_widths = widths / inputs.scale
    if method == "scipy":
        # SciPy's published backend returns an absolute standardized mean.
        upper = lower + standardized_widths
        mass, mean, variance = weather_moments(lower, upper, method)
        width_in_binary64 = upper - lower
        means_u = (mean - lower) / width_in_binary64
        variances_u = variance / width_in_binary64**2
    elif method in ("gaussian_window", "gaussian_window_adaptive_fallback"):
        rows = []
        for lo, width in zip(lower, standardized_widths, strict=True):
            try:
                moments = window_moments_from_width(float(lo), float(width))
            except ValueError as exc:
                if method != "gaussian_window_adaptive_fallback" or "log-density drop" not in str(
                    exc
                ):
                    raise
                moments = scaled_adaptive_moments(float(lo), float(width))
            rows.append((moments.log_mass, moments.mean_u, moments.variance_u))
        mass, means_u, variances_u = np.asarray(rows).T
    else:
        raise ValueError(f"Unknown selected weather moment method {method!r}")

    # The final row is the selection interval. On U=(T−A)/H, the bin mean
    # has an offset and a bin-width multiple of its unit-coordinate mean.
    # All score terms share this anchor before the signed sum is evaluated.
    width_ratios = widths[:-1] / selection_width
    centered_means = offsets[:-1] / selection_width - means_u[-1] + width_ratios * means_u[:-1]
    centered_variances = width_ratios**2 * variances_u[:-1] - variances_u[-1]
    derivative_scale = selection_width / inputs.scale**2
    bin_counts = counts[:-1]
    return (
        math.fsum(bin_counts * (mass[:-1] - mass[-1])),
        derivative_scale * math.fsum(bin_counts * centered_means),
        derivative_scale**2 * math.fsum(bin_counts * centered_variances),
    )


def rounded_likelihood(
    location: float, inputs: FitInputs, method: str, *, common_anchor: bool = True
) -> tuple[float, float, float]:
    if inputs.selected_centers is not None and common_anchor:
        return selected_weather_common_anchor(location, inputs, method)
    lower, upper, counts = weather_endpoints(location, inputs)
    mass, mean, var = weather_moments(lower, upper, method)
    return (
        float(counts @ mass),
        float(counts @ mean) / inputs.scale,
        float(counts @ (var - 1)) / inputs.scale**2,
    )


def mp_rounded_likelihood(location: mp.mpf, inputs: FitInputs) -> tuple[mp.mpf, mp.mpf, mp.mpf]:
    scale = mp.mpf(inputs.scale)
    half = mp.mpf(BIN_WIDTH_C) / 2
    starts, stops, counts = weather_terms(inputs)
    rows = []
    for left, right, count in zip(starts, stops, counts, strict=True):
        a = (mp.mpf(float(left)) - half - location) / scale
        b = (mp.mpf(float(right)) + half - location) / scale
        mass, mean, variance = mp_bin_moments(a, b)
        rows.append((int(count) * mass, int(count) * mean, int(count) * (variance - 1)))
    ll, score, hessian = (mp.fsum(column) for column in zip(*rows, strict=True))
    return ll, score / scale, hessian / scale**2


def weather_location_error_components(
    fit: float | None,
    binary_score: float | None,
    reference: mp.mpf,
    reference_hessian: mp.mpf,
    inputs: FitInputs,
    *,
    prefix: str = "",
) -> dict[str, float | None]:
    names = (
        "exact_score_at_fit",
        "binary64_score_at_fit",
        "binary64_score_minus_exact_at_fit",
        "signed_location_error_c",
        "solver_residual_location_component_c",
        "score_arithmetic_location_component_c",
        "location_linearization_remainder_c",
    )
    keys = tuple(prefix + name for name in names)
    if fit is None or binary_score is None:
        return dict.fromkeys(keys)
    location = mp.mpf(fit)
    exact_score = mp_rounded_likelihood(location, inputs)[1]
    score_delta = mp.mpf(binary_score) - exact_score
    signed_error = location - reference
    # The exact score at the fit is its binary64 residual minus the score
    # evaluation error. Divide both terms by the same exact local slope.
    residual_effect = mp.mpf(binary_score) / reference_hessian
    arithmetic_effect = -score_delta / reference_hessian
    remainder = signed_error - residual_effect - arithmetic_effect
    measured = (
        exact_score,
        binary_score,
        score_delta,
        signed_error,
        residual_effect,
        arithmetic_effect,
        remainder,
    )
    return dict(zip(keys, (float(x) for x in measured), strict=True))


def weather_fit(*, selected: bool = False) -> list[dict]:
    source = HERE / "data" / "hourly_temperature_2024_01.csv"
    with source.open(encoding="utf-8-sig", newline="") as stream:
        data = np.array(
            [float(row["Temp (°C)"]) for row in csv.DictReader(stream) if row["Temp (°C)"]]
        )
    scale = float(data.std(ddof=1))
    centers = SELECTED_CENTERS_C if selected else None
    if centers is not None:
        data = data[(data >= centers[0]) & (data <= centers[1])]
    bins, counts = np.unique(data, return_counts=True)
    inputs = FitInputs(bins, counts, scale, centers)
    center = float(data.mean())
    half = BIN_WIDTH_C / 2
    selection = (centers[0] - half, centers[1] + half) if centers is not None else (None, None)
    step = scale if centers is None else 2 * scale**2 / (centers[1] - centers[0] + BIN_WIDTH_C)
    bracket = center - step, center + step
    with mp.workdps(MP_DIGITS):

        def score(mu: mp.mpf) -> mp.mpf:
            return mp_rounded_likelihood(mu, inputs)[1]

        mp_bracket = tuple(mp.mpf(x) for x in bracket)
        assert score(mp_bracket[0]) > 0 > score(mp_bracket[1])
        reference = mp.findroot(score, mp_bracket, tol=mp.mpf("1e-72"))
        ref_ll, ref_score, ref_hessian = mp_rounded_likelihood(reference, inputs)
        assert mp_bracket[0] < reference < mp_bracket[1] and abs(ref_score) < mp.mpf("1e-60")
        ref_se = 1 / mp.sqrt(-ref_hessian)

        old_error = None
        if not selected:
            old_root = brentq(
                lambda mu: rounded_likelihood(mu, inputs, "old_endpoint_rounded_reference")[1],
                *bracket,
            )
            old_error = float(abs(mp.mpf(old_root) - reference))

        def result_row(
            method: str,
            fit: float | mp.mpf,
            ll: float | mp.mpf,
            score_at_fit: float | mp.mpf,
            hessian: float | mp.mpf,
            se: float | mp.mpf,
            *,
            loose_fit: float | None = None,
            loose_score: float | None = None,
            split_anchor_fit: float | None = None,
        ) -> dict:
            fallback_calls, selection_fallback = 0, False
            selection_drop, local_slope, local_slope_se = None, None, None
            if centers is not None:
                lower, upper, _ = weather_endpoints(float(fit), inputs)
                drops, eligible = fitted_window_scope(lower, upper)
                selection_drop = float(drops[-1])
                if method == "gaussian_window_adaptive_fallback":
                    fallback_calls = int((~eligible).sum())
                    selection_fallback = bool(not eligible[-1])
                selection_a = mp.mpf(centers[0]) - mp.mpf(BIN_WIDTH_C) / 2
                selection_h = mp.mpf(centers[1]) - mp.mpf(centers[0]) + mp.mpf(BIN_WIDTH_C)
                slope_scale = selection_h / mp.mpf(scale) ** 2
                local_slope = float((fit - selection_a) * slope_scale)
                local_slope_se = float(se * slope_scale)
            is_reference = method == "mp_reference"
            return {
                "method": method,
                "observations": len(data),
                "unique_bins": len(bins),
                "bin_width_c": BIN_WIDTH_C,
                "plugin_scale_c": scale,
                "selection_lower_c": selection[0],
                "selection_upper_c": selection[1],
                "selection_log_density_drop_at_fit": selection_drop,
                "selected_local_slope_hat": local_slope,
                "selected_local_slope_se": local_slope_se,
                "location_hat_c": float(fit),
                "log_likelihood": float(ll),
                "location_score": float(score_at_fit),
                "location_hessian": float(hessian),
                "model_based_se_c": float(se),
                "adaptive_fallback_calls_at_fit": fallback_calls,
                "selection_used_fallback_at_fit": selection_fallback,
                "selected_score_coordinate": (
                    ("high_precision_reference" if is_reference else "common_selection_window")
                    if selected
                    else None
                ),
                "old_split_anchor_location_hat_c": split_anchor_fit,
                "old_split_anchor_location_error_c": (
                    None
                    if split_anchor_fit is None
                    else float(abs(mp.mpf(split_anchor_fit) - reference))
                ),
                "reference_decimal_digits": MP_DIGITS,
                "reference_location_hat_c_decimal": mp.nstr(reference, MP_DIGITS),
                "reference_score_residual_abs": mp.nstr(abs(ref_score), 8),
                "old_endpoint_rounded_reference_location_error_c": old_error,
                "solver_xtol_c": None if is_reference else WEATHER_SOLVER_XTOL,
                "solver_rtol": None if is_reference else WEATHER_SOLVER_RTOL,
                "loose_solver_xtol_c": None if is_reference else WEATHER_LOOSE_SOLVER_XTOL,
                "loose_solver_location_hat_c": loose_fit,
                "loose_solver_abs_error_vs_mp_c": (
                    None if loose_fit is None else float(abs(mp.mpf(loose_fit) - reference))
                ),
                "location_abs_error_vs_mp": (
                    0.0 if is_reference else float(abs(mp.mpf(fit) - reference))
                ),
                "log_likelihood_abs_error_vs_mp": float(abs(mp.mpf(ll) - ref_ll)),
                "se_abs_error_vs_mp": float(abs(mp.mpf(se) - ref_se)),
                **weather_location_error_components(
                    None if is_reference else float(fit),
                    None if is_reference else float(score_at_fit),
                    reference,
                    ref_hessian,
                    inputs,
                ),
                **weather_location_error_components(
                    loose_fit, loose_score, reference, ref_hessian, inputs, prefix="loose_"
                ),
            }

        rows = [result_row("mp_reference", reference, ref_ll, ref_score, ref_hessian, ref_se)]
        package_method = "gaussian_window_adaptive_fallback" if selected else "gaussian_window"
        for method in (package_method, "scipy"):

            def binary_score(mu: float, backend: str = method) -> float:
                return rounded_likelihood(mu, inputs, backend)[1]

            fit = brentq(binary_score, *bracket, xtol=WEATHER_SOLVER_XTOL, rtol=WEATHER_SOLVER_RTOL)
            loose_fit = brentq(
                binary_score, *bracket, xtol=WEATHER_LOOSE_SOLVER_XTOL, rtol=WEATHER_SOLVER_RTOL
            )
            split_anchor_fit = None
            if selected:
                split_anchor_fit = brentq(
                    lambda mu, backend: rounded_likelihood(
                        mu, inputs, backend, common_anchor=False
                    )[1],
                    *bracket,
                    args=(method,),
                    xtol=WEATHER_SOLVER_XTOL,
                    rtol=WEATHER_SOLVER_RTOL,
                )
            ll, score_at_fit, hessian = rounded_likelihood(fit, inputs, method)
            rows.append(
                result_row(
                    method,
                    fit,
                    ll,
                    score_at_fit,
                    hessian,
                    1 / math.sqrt(-hessian),
                    loose_fit=loose_fit,
                    loose_score=binary_score(loose_fit),
                    split_anchor_fit=split_anchor_fit,
                )
            )

    assert rows[1]["location_abs_error_vs_mp"] < 1e-9
    assert rows[1]["se_abs_error_vs_mp"] < (1e-8 if selected else 1e-10)
    return rows


def main() -> None:
    grid = curvature_grid()
    coverage, replications, contrasts = coverage_rows()
    sensitivity = endpoint_sensitivity(replications)
    weather = weather_fit()
    weather_selected = weather_fit(selected=True)
    write_table("hard_window_curvature.csv", grid)
    write_table("hard_window_coverage.csv", coverage)
    write_table("hard_window_replications.csv", replications)
    write_table("hard_window_paired.csv", contrasts)
    write_table("endpoint_sensitivity.csv", sensitivity)
    write_table("weather_fit.csv", weather)
    write_table("weather_selected_fit.csv", weather_selected)
    summary = {
        "seed": SEED,
        "replicates_per_design": REPLICATES,
        "narrow_window_observations_per_replicate": OBSERVATIONS,
        "nominal_coverage": NOMINAL_COVERAGE,
        "likelihood_ratio_chi_square_cutoff": LR_CUTOFF,
        "paired_coverage_intervals": (
            "Bonferroni combination of exact binomial intervals for the two discordance categories"
        ),
        "reference_decimal_digits": MP_DIGITS,
        "nominal_location_grid_cases": len(grid),
        "hard_window_cases": len(coverage_designs()),
        "narrow_window_cases": len(SIMULATION_WINDOWS),
        "slope_sample_size_grid": {
            "target_slopes": SLOPE_GRID,
            "sample_sizes": SLOPE_SAMPLE_SIZES,
            "nominal_width": SLOPE_WIDTH,
            "cases": len(SLOPE_GRID) * len(SLOPE_SAMPLE_SIZES),
        },
        "nominal_impossible_scipy_moments": sum(not row["scipy_variance_possible"] for row in grid),
        "weather": weather,
        "weather_selected": weather_selected,
        "coverage": coverage,
        "endpoint_sensitivity": sensitivity,
    }
    (HERE / "inference_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    print(f"Validated {len(grid)} curvature rows and {len(replications)} simulation/method rows.")
    for row in coverage:
        print(
            f"a={row['a']:g}, width={row['nominal_width']:g}, n={row['sample_size']}, "
            f"{row['method']}: "
            f"{row['covered']}/{row['available_intervals']} available intervals covered"
        )
    print(f"Fitted the rounded-temperature likelihood to {weather[0]['observations']} records.")
    print(
        f"Fitted the selected-temperature likelihood to {weather_selected[0]['observations']} records."
    )


if __name__ == "__main__":
    main()
