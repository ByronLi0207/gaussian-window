"""Adapters to installed comparisons and a scaled adaptive quadrature baseline."""

import csv
import importlib.metadata
import io
import math
import os
import subprocess
import sys
import warnings
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy import stats
from scipy.integrate import quad, quad_vec
from scipy.special import erf, log_ndtr
from scipy.stats import truncnorm
from setup_native import DEPS, HERE, JDK_HOME, local_env

LOG_SQRT_2PI = math.log(2 * math.pi) / 2
ADAPTIVE_TOL = 2e-14


@dataclass(frozen=True)
class AdaptiveMoments:
    log_mass: float
    mean_u: float
    variance_u: float
    variance: float


def adaptive_moments(a, width):
    """Integrate around the density mode in units of its effective tail width."""
    a, width = float(a), float(width)
    if not math.isfinite(a) or not math.isfinite(width) or width <= 0:
        raise ValueError("Adaptive moments require a finite anchor and positive finite width")
    if a >= 0:
        mode, lower, upper, mode_u = a, 0.0, width, 0.0
    elif -a >= width:
        mode, lower, upper, mode_u = a + width, -width, 0.0, 1.0
    else:
        mode, lower, upper, mode_u = 0.0, a, a + width, -a / width
    scale = min(width, 1 / max(1, abs(mode)))
    # Past this limit the one-sided tail is at most exp(-64) or is
    # Gaussian with unit physical scale. The omitted second moment is
    # far below the integration tolerance in either case.
    start, end = max(-64.0, lower / scale), min(64.0, upper / scale)
    linear = mode * scale
    quadratic = 0.5 * scale * scale

    def density(t):
        return math.exp(-t * (linear + quadratic * t))

    options = {"epsabs": ADAPTIVE_TOL, "epsrel": ADAPTIVE_TOL}
    normalizer = quad(density, start, end, **options)[0]
    center = quad(lambda t: t * density(t), start, end, **options)[0] / normalizer
    variance_scaled = (
        quad(lambda t: (t - center) ** 2 * density(t), start, end, **options)[0] / normalizer
    )
    fraction = scale / width
    mean_u = mode_u + fraction * center
    variance_u = (fraction * variance_scaled) * fraction
    variance = (scale * variance_scaled) * scale
    log_mass = (-0.5 * mode) * mode + (math.log(scale) - LOG_SQRT_2PI + math.log(normalizer))
    return AdaptiveMoments(log_mass, mean_u, variance_u, variance)


def adaptive_batch_moments(a, b):
    """Integrate a vector of windows with a shared adaptive mesh."""
    width = b - a
    mode = np.maximum(a, np.minimum(b, 0))
    left_shift = a - mode
    options = {"epsabs": ADAPTIVE_TOL, "epsrel": ADAPTIVE_TOL, "norm": "max"}

    def density(u):
        shift = left_shift + width * u
        return np.exp(-shift * (mode + 0.5 * shift))

    def mass_and_first(u):
        values = density(u)
        return np.stack((values, u * values))

    (normalizer, first), first_error, first_info = quad_vec(
        mass_and_first, 0, 1, full_output=True, **options
    )
    mean_u = first / normalizer
    centered, variance_error, variance_info = quad_vec(
        lambda u: (u - mean_u) ** 2 * density(u), 0, 1, full_output=True, **options
    )
    variance_u = centered / normalizer
    log_mass = (-0.5 * mode) * mode - LOG_SQRT_2PI + np.log(width) + np.log(normalizer)
    diagnostics = {
        "quad_vec_mass_first_status": first_info.status,
        "quad_vec_mass_first_error_estimate": first_error,
        "quad_vec_mass_first_evaluations": first_info.neval,
        "quad_vec_variance_status": variance_info.status,
        "quad_vec_variance_error_estimate": variance_error,
        "quad_vec_variance_evaluations": variance_info.neval,
    }
    return (log_mass, mean_u, variance_u, (width * variance_u) * width), diagnostics


def midpoint_density(a, b):
    """Exponent A*t + B*t**2/2 about the midpoint, with t in [-1, 1]."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    width = b - a
    half = 0.5 * width
    anchor_linear = a * half
    half_square = half * half
    linear = -(anchor_linear + half_square)
    quadratic = -half_square
    log_scale = (-0.5 * a) * a
    offset = np.log(width) - LOG_SQRT_2PI - anchor_linear - 0.5 * half_square
    return linear, quadratic, log_scale, offset


def fixed_series_moments(a, b, degree):
    """Integrate the midpoint density polynomial and its first two moments."""
    linear, quadratic, log_scale, offset = midpoint_density(a, b)
    previous, coefficient = np.zeros_like(linear), np.ones_like(linear)
    mass = coefficient.copy()
    first = np.zeros_like(coefficient)
    second = coefficient / 3
    for order in range(1, degree + 1):
        previous, coefficient = coefficient, (linear * coefficient + quadratic * previous) / order
        if order % 2 == 0:
            mass += coefficient / (order + 1)
            second += coefficient / (order + 3)
        else:
            first += coefficient / (order + 2)
    center = first / mass
    return (
        log_scale + (offset + np.log(mass)),
        0.5 * (1 + center),
        0.25 * (second / mass - center**2),
    )


@lru_cache
def fixed_gauss_rule(order):
    nodes, weights = np.polynomial.legendre.leggauss(order)
    return nodes, weights / 2


def fixed_gauss_moments(a, b, order):
    """Integrate the same three fields with a fixed Gauss–Legendre rule."""
    linear, quadratic, log_scale, offset = midpoint_density(a, b)
    nodes, weights = fixed_gauss_rule(order)
    density = np.exp(nodes * (linear[..., None] + 0.5 * quadratic[..., None] * nodes))
    weight = weights * density
    mass = np.sum(weight, axis=-1)
    center = np.sum(weight * nodes, axis=-1) / mass
    variance = np.sum(weight * (nodes - center[..., None]) ** 2, axis=-1) / mass
    return log_scale + (offset + np.log(mass)), 0.5 * (1 + center), 0.25 * variance


def scipy_log_mass(a, b):
    """Normal log-CDF/survival differences evaluated with SciPy public functions."""
    a, b = np.broadcast_arrays(np.asarray(a, dtype=float), np.asarray(b, dtype=float))
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        lo = log_ndtr(np.minimum(a, -b))
        hi = log_ndtr(np.minimum(b, -a))
        # In either same-sign tail the larger log-CDF is the nearer-to-zero end.
        same_side = (a >= 0) | (b <= 0)
        mass = hi + np.log(-np.expm1(lo - hi))
        # Across zero the two error functions have the same sign and add.
        root_two = math.sqrt(2)
        crossing_mass = np.log(erf(b / root_two) + erf(-a / root_two)) - math.log(2)
        # Near zero the maximum relative variation in density is below
        # one binary64 epsilon. The log-width form also handles subnormals.
        tiny_center = np.maximum(np.abs(a), np.abs(b)) < 1e-8
        return np.where(
            tiny_center, np.log(b - a) - LOG_SQRT_2PI, np.where(same_side, mass, crossing_mass)
        )


def scipy_moments(a, b):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return truncnorm.stats(a, b, moments="mv")


def scipy_truncate_moments(a, b):
    """Use SciPy's distribution-object interface with its default moment methods."""
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        window = stats.truncate(stats.Normal(), lb=a, ub=b)
        return window.mean(), window.variance()


def decimal_field(text):
    return math.nan if text in ("", "NA", "NaN") else float.fromhex(text)


def serialized_endpoints(a, b):
    return "a,b\n" + "".join(
        f"{float(left).hex()},{float(right).hex()}\n" for left, right in zip(a, b, strict=True)
    )


def run_external(command, a, b):
    env = local_env()
    process = subprocess.run(
        command,
        input=serialized_endpoints(a, b),
        encoding="utf-8",
        capture_output=True,
        env=env,
        check=False,
    )
    if process.returncode:
        raise RuntimeError(
            f"{command[0].split(os.sep)[-1]} baseline failed: {process.stderr.strip()}"
        )
    return list(csv.DictReader(io.StringIO(process.stdout))), process.stderr.strip()


def r_available():
    return (DEPS / "R-library" / "truncnorm" / "DESCRIPTION").is_file()


def r_moments(a, b):
    rows, version = run_external(["Rscript", "--vanilla", str(HERE / "compare.R")], a, b)
    means = np.array([decimal_field(row["mean"]) for row in rows])
    variances = np.array([decimal_field(row["variance"]) for row in rows])
    return means, variances, version


def apache_available():
    return (DEPS / "classes" / "CompareApache.class").is_file()


def apache_command():
    classpath = os.pathsep.join((str(DEPS / "classes"), str(DEPS / "jars" / "*")))
    return [
        str(JDK_HOME / "bin" / "java"),
        "-XX:ActiveProcessorCount=1",
        "-cp",
        classpath,
        "CompareApache",
    ]


def apache_moments(a, b):
    rows, java_version = run_external(apache_command(), a, b)
    means = np.array([decimal_field(row["mean"]) for row in rows])
    variances = np.array([decimal_field(row["variance"]) for row in rows])
    masses = np.array([decimal_field(row["log_mass"]) for row in rows])
    return means, variances, masses, [row["status"] for row in rows], java_version


def stable_available():
    return (DEPS / "stable" / "stable_trunc_gaussian").is_dir()


def stable_implementation():
    # The comparison runtime is isolated from the package's dependency set.
    sys.path.insert(0, str(DEPS / "stable"))
    import torch
    from stable_trunc_gaussian import SeqTruncatedGaussian, TruncatedGaussian

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    info = {
        "stable_trunc_gaussian": importlib.metadata.version("stable-trunc-gaussian"),
        "torch": torch.__version__,
        "device": "cpu",
        "dtype": "float64",
    }

    def moments(a, b, *, scalar=False):
        with torch.inference_mode():

            def convert(value):
                return torch.as_tensor(value, dtype=torch.float64, device="cpu")

            cls = SeqTruncatedGaussian if scalar else TruncatedGaussian
            distribution = cls(convert(0), convert(1), convert(a), convert(b))
            log_mass = None if scalar else distribution.log_Z.numpy()
            return distribution.mean.numpy(), distribution.variance.numpy(), log_mass

    return moments, info
