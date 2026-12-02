"""Time scalar and batched moments and audit the outputs at each workload size."""

import argparse
import csv
import json
import platform
import statistics
import sys
from time import perf_counter_ns

import mpmath as mp
import numpy as np
from accuracy import REFERENCE_DPS, error_abs, error_relative, write_csv
from baselines import (
    ADAPTIVE_TOL,
    adaptive_batch_moments,
    adaptive_moments,
    apache_available,
    apache_command,
    apache_moments,
    r_available,
    r_moments,
    run_external,
    scipy_log_mass,
    scipy_moments,
    stable_available,
    stable_implementation,
)
from setup_native import HERE

from gaussian_window import window_moments

SAMPLES = 7
BATCH_SIZES = (16, 128, 1024)
METHOD_OUTPUTS = {
    "package": "log_mass,mean,local_mean,variance,local_variance,log_variance,bounds",
    "scipy": "log_mass,mean,variance",
    "quadpack": "log_mass,local_mean,variance,local_variance",
    "quad_vec": "log_mass,local_mean,variance,local_variance",
    "r": "mean,variance",
    "stable": "log_mass,mean,variance",
    "stable_seq": "mean,variance",
    "apache": "log_mass,mean,variance",
}


def read_grid():
    with (HERE / "accuracy.csv").open(newline="", encoding="utf-8") as stream:
        grid = [row for row in csv.DictReader(stream) if row["grid"] == "yes"]
    assert len(grid) == 81
    scalar = next(row for row in grid if float(row["a"]) == 8 and float(row["b"]) == 8.1)
    batch = [scalar] + [grid[index % len(grid)] for index in range(BATCH_SIZES[-1] - 1)]
    return scalar, batch


def endpoint_arrays(rows):
    return (
        np.array([float.fromhex(row["a_hex"]) for row in rows]),
        np.array([float.fromhex(row["b_hex"]) for row in rows]),
    )


def sample(function, iterations):
    outputs = function()
    for _ in range(2):
        function()
    times = []
    for _ in range(SAMPLES):
        start = perf_counter_ns()
        for _ in range(iterations):
            function()
        times.append((perf_counter_ns() - start) / iterations)
    return times, outputs


def measured_quality(rows, log_mass, mean_u, variance_u):
    quality = {}
    with mp.workdps(REFERENCE_DPS):
        for field, values, key, measure_error in (
            ("log_mass", log_mass, "log_mass_abs_error", error_abs),
            ("mean_u", mean_u, "mean_u_abs_error", error_abs),
            ("variance_u", variance_u, "variance_u_rel_error", error_relative),
        ):
            errors = []
            if values is not None:
                for row, value in zip(rows, np.ravel(values), strict=True):
                    target = mp.mpf(row[f"reference_{field}_decimal"])
                    error = measure_error(float(value), target)
                    if error is not None:
                        errors.append(error)
            quality[f"finite_{key}_records"] = len(errors)
            quality[f"max_{key}"] = max(errors, default=None)
    return quality


def endpoint_quality(rows, a, b, mean, variance, log_mass):
    width = b - a
    return measured_quality(rows, log_mass, (mean - a) / width, variance / width / width)


def package_quality(rows, result):
    return measured_quality(rows, result.log_mass, result.mean_u, result.variance_u)


def quadpack_batch(a, b):
    records = [adaptive_moments(x, y - x) for x, y in zip(a, b, strict=True)]
    return tuple(
        [getattr(record, field) for record in records]
        for field in ("log_mass", "mean_u", "variance_u", "variance")
    )


def scipy_values(a, b):
    mean, variance = scipy_moments(a, b)
    return mean, variance, scipy_log_mass(a, b)


def external_samples(command, a, b, scalar):
    rows, version = run_external(command, a, b)
    assert len(rows) == SAMPLES
    field = "scalar_ns" if scalar else "batch_ns"
    return [float(row[field]) for row in rows], version


def timed_workload(rows, scalar, native, strict, stable_moments):
    a, b = endpoint_arrays(rows)
    x, y = (float(a[0]), float(b[0])) if scalar else (a, b)
    width = y - x

    def quadpack_values():
        if scalar:
            result = adaptive_moments(x, width)
            return result.log_mass, result.mean_u, result.variance_u, result.variance
        return quadpack_batch(a, b)

    def time_endpoint_method(function, loops):
        times, outputs = sample(function, loops)
        return times, endpoint_quality(rows, a, b, *outputs)

    times, result = sample(lambda: window_moments(x, y), 350 if scalar else 45)
    timed = {"package": (times, package_quality(rows, result))}
    timed["scipy"] = time_endpoint_method(lambda: scipy_values(x, y), 120 if scalar else 3)
    times, outputs = sample(quadpack_values, 120 if scalar else 3)
    timed["quadpack"] = times, measured_quality(rows, *outputs[:3])
    if not scalar:
        times, outputs = sample(lambda: adaptive_batch_moments(a, b), 15)
        timed["quad_vec"] = times, measured_quality(rows, *outputs[:3])
    native_info = {"r": None, "apache": None}
    if stable_moments is not None:
        timed["stable"] = time_endpoint_method(lambda: stable_moments(x, y), 75 if scalar else 20)
        if scalar:
            timed["stable_seq"] = time_endpoint_method(
                lambda: stable_moments(x, y, scalar=True), 75
            )
    if native and r_available():
        command = [
            "Rscript",
            "--vanilla",
            str(HERE / "compare.R"),
            "--benchmark",
            str(SAMPLES),
            "1300",
        ]
        times, native_info["r"] = external_samples(command, a, b, scalar)
        mean, variance, _version = r_moments(a, b)
        timed["r"] = times, endpoint_quality(rows, a, b, mean, variance, None)
    if native and apache_available():
        times, version = external_samples(
            [*apache_command(), "--benchmark", str(SAMPLES)], a, b, scalar
        )
        mean, variance, log_mass, _status, _version = apache_moments(a, b)
        timed["apache"] = times, endpoint_quality(rows, a, b, mean, variance, log_mass)
        native_info["apache"] = {"distribution": "1.3", "java": version}
    if strict and (stable_moments is None or any(value is None for value in native_info.values())):
        raise RuntimeError("Run setup_native.py before the full comparison")
    return timed, native_info, int(result.order)


def benchmark(native, strict):
    scalar, batch = read_grid()
    stable = stable_version = None
    if native and stable_available():
        stable, stable_version = stable_implementation()
    results, repetitions = [], []
    orders = {}
    for label, rows in [("scalar", [scalar]), *((f"batch_{n}", batch[:n]) for n in BATCH_SIZES)]:
        count = len(rows)
        timed, native_info, orders[label] = timed_workload(
            rows, label == "scalar", native, strict, stable
        )
        for method, (measured, quality) in timed.items():
            repetitions.extend(
                {
                    "method": method,
                    "workload": label,
                    "repeat": index,
                    "windows": count,
                    "elapsed_ns_per_call": time_ns,
                }
                for index, time_ns in enumerate(measured, start=1)
            )
            results.append(
                {
                    "method": method,
                    "workload": label,
                    "outputs": METHOD_OUTPUTS[method],
                    "windows": count,
                    "repeats": len(measured),
                    "median_ns_per_call": statistics.median(measured),
                    "median_ns_per_window": statistics.median(measured) / count,
                    "q25_ns_per_call": float(np.percentile(measured, 25)),
                    "q75_ns_per_call": float(np.percentile(measured, 75)),
                    **quality,
                }
            )
    metadata = {
        "platform": platform.system(),
        "machine": platform.machine(),
        "python": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        "numpy": np.__version__,
        "repeats": SAMPLES,
        "timing": "warmed in-process wall-clock time, excluding setup, process startup and I/O",
        "scalar_case_id": scalar["case_id"],
        "batch_window_counts": list(BATCH_SIZES),
        "largest_batch_case_ids": [row["case_id"] for row in batch],
        "package_orders": orders,
        "adaptive_epsabs_and_epsrel": ADAPTIVE_TOL,
        "vector_adaptive_error_norm": "max",
        "native": {**native_info, "stable": stable_version},
    }
    return results, repetitions, metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--native", action="store_true", help="require native comparisons")
    options.add_argument("--core-only", action="store_true", help="skip native comparisons")
    args = parser.parse_args()
    rows, repetitions, metadata = benchmark(not args.core_only, args.native)
    write_csv("benchmark.csv", rows)
    write_csv("benchmark_repetitions.csv", repetitions)
    (HERE / "benchmark_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    for row in rows:
        print(
            f"{row['method']:>11}  {row['workload']:>10}   "
            f"{row['median_ns_per_window'] / 1000:9.3f} µs/window"
        )


if __name__ == "__main__":
    main()
