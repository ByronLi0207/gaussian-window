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

import numpy as np
from scipy.integrate import quad, quad_vec
from scipy.special import log_ndtr, ndtr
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
    """Three QUADPACK integrations in the same unit coordinate as the package."""
    if a >= 0:
        mode = a
        left_shift = 0.0
    elif -a >= width:
        mode = a + width
        left_shift = -width
    else:
        mode = 0.0
        left_shift = a

    def density(u):
        shift = left_shift + width * u
        return math.exp(-shift * (mode + 0.5 * shift))

    normalizer = quad(density, 0, 1, epsabs=ADAPTIVE_TOL, epsrel=ADAPTIVE_TOL)[0]
    mean_u = (
        quad(lambda u: u * density(u), 0, 1, epsabs=ADAPTIVE_TOL, epsrel=ADAPTIVE_TOL)[0]
        / normalizer
    )
    variance_u = (
        quad(
            lambda u: (u - mean_u) ** 2 * density(u), 0, 1, epsabs=ADAPTIVE_TOL, epsrel=ADAPTIVE_TOL
        )[0]
        / normalizer
    )
    log_mass = (-0.5 * mode) * mode - LOG_SQRT_2PI + math.log(width) + math.log(normalizer)
    return AdaptiveMoments(log_mass, mean_u, variance_u, (width * variance_u) * width)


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


def fixed_series_moments(a, b, degree):
    """Polynomial baseline for the narrow, nonnegative benchmark windows."""
    width = b - a
    linear = -a * width
    quadratic = -(width * width)
    previous, coefficient = np.zeros_like(width), np.ones_like(width)
    mass = coefficient.copy()
    first = 0.5 * coefficient
    centered_second = coefficient / 12
    for order in range(1, degree + 1):
        previous, coefficient = coefficient, (linear * coefficient + quadratic * previous) / order
        mass += coefficient / (order + 1)
        first += coefficient / (order + 2)
        integral = 1 / (order + 3) - 1 / (order + 2) + 0.25 / (order + 1)
        centered_second += integral * coefficient
    mean_u = first / mass
    variance_u = centered_second / mass - (mean_u - 0.5) ** 2
    log_mass = (-0.5 * a) * a - LOG_SQRT_2PI + np.log(width) + np.log(mass)
    return log_mass, mean_u, variance_u


def scipy_log_mass(a, b):
    """Normal log-CDF/survival differences evaluated with SciPy public functions."""
    a, b = np.broadcast_arrays(np.asarray(a, dtype=float), np.asarray(b, dtype=float))
    with np.errstate(divide="ignore", invalid="ignore"):
        lo = log_ndtr(np.minimum(a, -b))
        hi = log_ndtr(np.minimum(b, -a))
        # In either same-sign tail the larger log-CDF is the nearer-to-zero end.
        same_side = (a >= 0) | (b <= 0)
        mass = hi + np.log(-np.expm1(lo - hi))
        crossing_mass = np.log1p(-ndtr(a) - ndtr(-b))
        return np.where(same_side, mass, crossing_mass)


def scipy_moments(a, b):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return truncnorm.stats(a, b, moments="mv")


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
