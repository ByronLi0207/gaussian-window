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
from numpy.typing import NDArray
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import log_ndtr, ndtri
from scipy.stats import truncnorm

from gaussian_window import window_moments

HERE = Path(__file__).resolve().parent
SEED = 129749
REPLICATES = 600
OBSERVATIONS = 512
NOMINAL_COVERAGE = 0.95
WALD_QUANTILE = float(ndtri((1 + NOMINAL_COVERAGE) / 2))
MP_DIGITS = 80
HARD_ANCHORS = (0.0, 5.0, 8.0, 20.0, 40.0)
HARD_WIDTHS = (1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8)
SIMULATION_WINDOWS = ((5.0, 1e-3), (5.0, 1e-5), (8.0, 1e-6), (40.0, 1e-6))
SLOPE_GRID = (-0.65, 0.0, 0.65)
SLOPE_SAMPLE_SIZES = (128, 1024)
SLOPE_WIDTH = 0.01
BIN_WIDTH_C = 0.1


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


def adaptive_moments(
    density: Callable[[float], float], limit: float
) -> tuple[float, float, float]:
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
    stress = [CoverageDesign("narrow_window_stress", a, h, OBSERVATIONS) for a, h in SIMULATION_WINDOWS]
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


def coverage_rows() -> tuple[list[dict], list[dict]]:
    summaries, details = [], []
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
        scipy_vars = scipy_moments(lower, upper)[1]

        mle_errors, ll_errors, ref_errors = [], [], []
        with mp.workdps(MP_DIGITS):
            mp_width = mp.mpf(width)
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
        assert max(mle_errors) < 1e-11
        assert max(ll_errors) < 1e-12
        assert max(ref_errors) < 1e-12
        assert np.max(
            abs(package_vars[package_in_scope] / ref_vars[package_in_scope] - 1), initial=0
        ) < 1e-12

        for method, variances in (
            ("adaptive_reference", ref_vars),
            ("gaussian_window", package_vars),
            ("scipy", scipy_vars),
        ):
            available = np.isfinite(variances) & (variances > 0)
            possible = available & (variances <= aligned_width**2 / 4)
            ses = np.full(REPLICATES, np.nan)
            ses[available] = width / np.sqrt(design.observations * variances[available])
            reference_se = width / np.sqrt(design.observations * ref_vars)
            covered = available & (abs(fits - eta_true) <= WALD_QUANTILE * ses)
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
                    "seed": SEED,
                    "child_seed_index": seed.spawn_key[0],
                    "replicates": REPLICATES,
                    "sample_size": design.observations,
                    "eta_true": eta_true,
                    "mle_bias_eta": float(np.mean(fits - eta_true)),
                    "mle_bias_mcse_eta": float(np.std(fits, ddof=1) / math.sqrt(REPLICATES)),
                    "available_intervals": count,
                    "possible_moment_outputs": int(possible.sum()),
                    "outside_package_scope_fits": outside_package_scope,
                    "median_abs_fitted_lower": median_abs_fitted_lower,
                    "max_fitted_log_density_drop": float(np.max(fitted_drop)),
                    "covered": cover_count,
                    **coverage_metrics(cover_count, count, REPLICATES),
                    "median_se_ratio": float(np.median(ses[available] / reference_se[available]))
                    if count
                    else None,
                    "max_alignment_width_rel_error": float(np.max(abs(aligned_width / width - 1))),
                    "high_precision_digits": MP_DIGITS,
                    "high_precision_spot_checks": len(mle_errors),
                    "max_mle_abs_error_vs_mp": max(mle_errors),
                    "max_log_normalizer_abs_error_vs_mp": max(ll_errors),
                    "max_reference_var_rel_error_vs_mp": max(ref_errors),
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
                        "aligned_a": float(lower[i]),
                        "aligned_b": float(upper[i]),
                        "fitted_log_density_drop": float(fitted_drop[i]),
                        "package_in_scope": bool(package_in_scope[i]),
                        "variance": finite_or_empty(variances[i]),
                        "se_eta": finite_or_empty(ses[i]),
                        "available": bool(available[i]),
                        "possible_variance": bool(possible[i]),
                        "covered": bool(covered[i]),
                    }
                )
    return summaries, details


@dataclass(frozen=True)
class FitInputs:
    bins: NDArray[np.float64]
    counts: NDArray[np.int64]
    scale: float


def weather_moments(a: NDArray, b: NDArray, method: str) -> tuple[NDArray, NDArray, NDArray]:
    if method == "gaussian_window":
        result = window_moments(a, b)
        return np.asarray(result.log_mass), np.asarray(result.mean), np.asarray(result.variance)
    if method == "scipy":
        lower = np.where(a > 0, -b, a)
        upper = np.where(a > 0, -a, b)
        big = log_ndtr(upper)
        mass = big + np.log(-np.expm1(log_ndtr(lower) - big))
        mean, var = scipy_moments(a, b)
        return mass, mean, var
    rows = []
    with mp.workdps(MP_DIGITS):
        s2, norm = mp.sqrt(2), mp.sqrt(2 * mp.pi)
        for lo, hi in zip(a, b, strict=True):
            l, u = mp.mpf(float(lo)), mp.mpf(float(hi))
            mass = (mp.erf(u / s2) - mp.erf(l / s2)) / 2
            x, y = mp.exp(-(l**2) / 2) / norm, mp.exp(-(u**2) / 2) / norm
            m = (x - y) / mass
            v = 1 + (l * x - u * y) / mass - m**2
            rows.append((float(mp.log(mass)), float(m), float(v)))
    values = np.array(rows)
    return values[:, 0], values[:, 1], values[:, 2]


def rounded_likelihood(
    location: float, inputs: FitInputs, method: str
) -> tuple[float, float, float]:
    half = BIN_WIDTH_C / 2
    lower = (inputs.bins - half - location) / inputs.scale
    upper = (inputs.bins + half - location) / inputs.scale
    mass, mean, var = weather_moments(lower, upper, method)
    return (
        float(inputs.counts @ mass),
        float(inputs.counts @ mean) / inputs.scale,
        float(inputs.counts @ (var - 1)) / inputs.scale**2,
    )


def weather_fit() -> list[dict]:
    source = HERE / "data" / "hourly_temperature_2024_01.csv"
    with source.open(encoding="utf-8-sig", newline="") as stream:
        data = np.array(
            [float(row["Temp (°C)"]) for row in csv.DictReader(stream) if row["Temp (°C)"]]
        )
    bins, counts = np.unique(data, return_counts=True)
    scale = float(data.std(ddof=1))
    inputs = FitInputs(bins, counts, scale)
    center = float(data.mean())
    rows = []
    for method in ("mp_reference", "gaussian_window", "scipy"):
        fit = brentq(
            lambda mu, backend: rounded_likelihood(mu, inputs, backend)[1],
            center - scale,
            center + scale,
            args=(method,),
        )
        ll, score, hessian = rounded_likelihood(fit, inputs, method)
        rows.append(
            {
                "method": method,
                "observations": len(data),
                "unique_bins": len(bins),
                "bin_width_c": BIN_WIDTH_C,
                "plugin_scale_c": scale,
                "location_hat_c": fit,
                "log_likelihood": ll,
                "location_score": score,
                "location_hessian": hessian,
                "model_based_se_c": 1 / math.sqrt(-hessian),
            }
        )
    ref = rows[0]
    for row in rows:
        row["location_abs_error_vs_mp"] = abs(row["location_hat_c"] - ref["location_hat_c"])
        row["log_likelihood_abs_error_vs_mp"] = abs(row["log_likelihood"] - ref["log_likelihood"])
        row["se_abs_error_vs_mp"] = abs(row["model_based_se_c"] - ref["model_based_se_c"])
    assert rows[1]["location_abs_error_vs_mp"] < 1e-9
    assert rows[1]["se_abs_error_vs_mp"] < 1e-10
    return rows


def main() -> None:
    grid = curvature_grid()
    coverage, replications = coverage_rows()
    weather = weather_fit()
    write_table("hard_window_curvature.csv", grid)
    write_table("hard_window_coverage.csv", coverage)
    write_table("hard_window_replications.csv", replications)
    write_table("weather_fit.csv", weather)
    summary = {
        "seed": SEED,
        "replicates_per_design": REPLICATES,
        "narrow_window_observations_per_replicate": OBSERVATIONS,
        "nominal_coverage": NOMINAL_COVERAGE,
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
        "coverage": coverage,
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


if __name__ == "__main__":
    main()
