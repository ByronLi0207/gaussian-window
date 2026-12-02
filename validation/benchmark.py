"""Time scalar and batched moments and audit the outputs at each workload size."""

import argparse
import csv
import json
import math
import platform
import random
import statistics
import sys
from time import perf_counter_ns
from unittest.mock import patch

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
    fixed_gauss_moments,
    fixed_series_moments,
    r_available,
    r_moments,
    run_external,
    scipy_log_mass,
    scipy_moments,
    stable_available,
    stable_implementation,
)
from setup_native import HERE

from gaussian_window import _core, window_moments

SAMPLES = 7
BENCHMARK_SEED = 741093
GRID_SIZE = 81
BATCH_SIZES = (GRID_SIZE, 4 * GRID_SIZE, 16 * GRID_SIZE)
EMPIRICAL_TARGETS = {
    "max_log_mass_abs_error": 1e-10,
    "max_mean_u_abs_error": 1e-14,
    "max_variance_u_rel_error": 1e-14,
}
FIXED_METHODS = {
    "fixed_gauss": ("nodes", range(2, 25)),
    "fixed_series": ("degree", range(2, 49)),
}
VECTOR_FIELDS = (
    "quad_vec_mass_first_status",
    "quad_vec_mass_first_error_estimate",
    "quad_vec_mass_first_evaluations",
    "quad_vec_variance_status",
    "quad_vec_variance_error_estimate",
    "quad_vec_variance_evaluations",
)
METHOD_OUTPUTS = {
    "package": "log_mass,mean,local_mean,variance,local_variance,log_variance,bounds",
    "scipy": "log_mass,mean,variance",
    "quadpack": "log_mass,local_mean,variance,local_variance",
    "quad_vec": "log_mass,local_mean,variance,local_variance",
    "fixed_gauss": "log_mass,local_mean,local_variance",
    "fixed_series": "log_mass,local_mean,local_variance",
    "r": "mean,variance",
    "stable": "log_mass,mean,variance",
    "stable_seq": "mean,variance",
    "apache": "log_mass,mean,variance",
}


def read_accuracy():
    with (HERE / "accuracy.csv").open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def read_grid():
    grid = [row for row in read_accuracy() if row["grid"] == "yes"]
    assert len(grid) == GRID_SIZE
    index = next(i for i, row in enumerate(grid) if float(row["a"]) == 8 and float(row["b"]) == 8.1)
    cycle = [grid[index], *grid[:index], *grid[index + 1 :]]
    return cycle[0], cycle * (BATCH_SIZES[-1] // GRID_SIZE)


def endpoint_arrays(rows):
    return (
        np.array([float.fromhex(row["a_hex"]) for row in rows]),
        np.array([float.fromhex(row["b_hex"]) for row in rows]),
    )


def sample_interleaved(operations, rng):
    """Warm and measure Python methods in seeded, independently shuffled blocks."""
    results = {method: ([], function(), []) for method, (function, _) in operations.items()}
    for function, _ in operations.values():
        for _ in range(2):
            function()
    for _ in range(SAMPLES):
        order = list(operations)
        rng.shuffle(order)
        for position, method in enumerate(order, start=1):
            function, iterations = operations[method]
            start = perf_counter_ns()
            for _ in range(iterations):
                function()
            measured, _, positions = results[method]
            measured.append((perf_counter_ns() - start) / iterations)
            positions.append(position)
    return results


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


def meets_empirical_targets(quality, windows):
    return all(
        quality[f"finite_{key.removeprefix('max_')}_records"] == windows
        and quality[key] is not None
        and quality[key] <= target
        for key, target in EMPIRICAL_TARGETS.items()
    )


def fixed_values(method, a, b, resolution):
    if method == "fixed_gauss":
        return fixed_gauss_moments(a, b, resolution)
    return fixed_series_moments(a, b, resolution)


def calibrate_fixed_methods():
    calibration = [
        row
        for row in read_accuracy()
        if row["api"] == "endpoints" and row["group"] in ("high_drop", "crossing")
    ]
    a, b = endpoint_arrays(calibration)
    chosen = {}
    records = []
    for method, (resolution_kind, candidates) in FIXED_METHODS.items():
        for resolution in candidates:
            quality = measured_quality(calibration, *fixed_values(method, a, b, resolution))
            passes = meets_empirical_targets(quality, len(calibration))
            records.append(
                {
                    "method": method,
                    "resolution_kind": resolution_kind,
                    "resolution": resolution,
                    "calibration_windows": len(calibration),
                    "meets_all_targets": passes,
                    **quality,
                }
            )
            if passes:
                chosen[method] = resolution
                break
        else:
            raise ArithmeticError(f"No {method} resolution met the calibration targets")
    return chosen, records, [row["case_id"] for row in calibration]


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


def timed_workload(rows, scalar, native, strict, stable_moments, fixed_resolutions, rng):
    a, b = endpoint_arrays(rows)
    x, y = (float(a[0]), float(b[0])) if scalar else (a, b)
    width = y - x

    def quadpack_values():
        if scalar:
            result = adaptive_moments(x, width)
            return result.log_mass, result.mean_u, result.variance_u, result.variance
        return quadpack_batch(a, b)

    operations = {
        "package": (lambda: window_moments(x, y), 350 if scalar else 45),
        "scipy": (lambda: scipy_values(x, y), 120 if scalar else 3),
        "quadpack": (quadpack_values, 120 if scalar else 3),
    }
    for method, resolution in fixed_resolutions.items():
        operations[method] = (
            lambda method=method, resolution=resolution: fixed_values(method, x, y, resolution),
            120 if scalar else 30,
        )
    if not scalar:
        operations["quad_vec"] = (lambda: adaptive_batch_moments(a, b), 15)
    if stable_moments is not None:
        operations["stable"] = (lambda: stable_moments(x, y), 75 if scalar else 20)
        if scalar:
            operations["stable_seq"] = (lambda: stable_moments(x, y, scalar=True), 75)

    measured = sample_interleaved(operations, rng)
    timed = {}
    for method, (times, values, positions) in measured.items():
        if method == "package":
            package_order = int(values.order)
            quality = package_quality(rows, values)
        elif method == "quad_vec":
            outputs, diagnostics = values
            quality = {**measured_quality(rows, *outputs[:3]), **diagnostics}
        elif method == "quadpack" or method in fixed_resolutions:
            quality = measured_quality(rows, *values[:3])
            if method in fixed_resolutions and not meets_empirical_targets(quality, len(rows)):
                raise ArithmeticError(
                    f"Calibrated {method} did not meet targets on the timed windows"
                )
        else:
            quality = endpoint_quality(rows, a, b, *values)
        timed[method] = times, quality, positions

    native_info = {"r": None, "apache": None}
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
        timed["r"] = times, endpoint_quality(rows, a, b, mean, variance, None), [None] * SAMPLES
    if native and apache_available():
        times, version = external_samples(
            [*apache_command(), "--benchmark", str(SAMPLES)], a, b, scalar
        )
        mean, variance, log_mass, _status, _version = apache_moments(a, b)
        timed["apache"] = (
            times,
            endpoint_quality(rows, a, b, mean, variance, log_mass),
            [None] * SAMPLES,
        )
        native_info["apache"] = {"distribution": "1.3", "java": version}
    if strict and (stable_moments is None or any(value is None for value in native_info.values())):
        raise RuntimeError("Run setup_native.py before the full comparison")
    return timed, native_info, package_order


def benchmark(native, strict):
    scalar, batch = read_grid()
    stable = stable_version = None
    if native and stable_available():
        stable, stable_version = stable_implementation()
    fixed_resolutions, fixed_calibration, calibration_case_ids = calibrate_fixed_methods()
    results, repetitions = [], []
    orders = {}
    mixed = [row for row in read_accuracy() if row["group"] == "benchmark_domain"]
    if not mixed:
        raise ArithmeticError("Regenerate accuracy.csv to include the mixed-domain workload")
    rng = random.Random(BENCHMARK_SEED)
    workloads = [
        ("scalar", [scalar]),
        *((f"batch_{n}", batch[:n]) for n in BATCH_SIZES),
        (f"mixed_{16 * len(mixed)}", mixed * 16),
    ]
    for label, rows in workloads:
        count = len(rows)
        timed, native_info, orders[label] = timed_workload(
            rows, label == "scalar", native, strict, stable, fixed_resolutions, rng
        )
        for method, (measured, quality, positions) in timed.items():
            repetitions.extend(
                {
                    "method": method,
                    "workload": label,
                    "repeat": index,
                    "windows": count,
                    "elapsed_ns_per_call": time_ns,
                    "position_within_python_repetition": position,
                }
                for index, (time_ns, position) in enumerate(
                    zip(measured, positions, strict=True), start=1
                )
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
                    "last_to_first_time_ratio": measured[-1] / measured[0],
                    "fixed_resolution": fixed_resolutions.get(method),
                    **dict.fromkeys(VECTOR_FIELDS),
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
        "mixed_batch_case_ids": [row["case_id"] for row in mixed],
        "mixed_batch_grid_repetitions": 16,
        "python_measurement_order_seed": BENCHMARK_SEED,
        "native_measurement_order": "R and Java use their own warmed process",
        "equal_output_methods": list(FIXED_METHODS),
        "batch_window_counts": list(BATCH_SIZES),
        "batch_cycle_case_ids": [row["case_id"] for row in batch[:GRID_SIZE]],
        "fixed_baseline_empirical_targets": EMPIRICAL_TARGETS,
        "fixed_baseline_calibration_case_ids": calibration_case_ids,
        "fixed_baseline_resolutions": fixed_resolutions,
        "apache_warmup_windows_per_workload_at_least": 500_000,
        "apache_measured_windows_per_repetition_at_least": 60_000,
        "package_orders": orders,
        "adaptive_epsabs_and_epsrel": ADAPTIVE_TOL,
        "vector_adaptive_error_norm": "max",
        "native": {**native_info, "stable": stable_version},
    }
    return results, repetitions, metadata, fixed_calibration


def threshold_benchmark():
    """Time identical inputs and output contracts on either side of the exact-check guard."""
    selected_order = 13
    with mp.workdps(110):
        drop = mp.mpf("0.5")
        delta = (
            2 * mp.exp(drop) * (drop / 2) ** (selected_order - 1) / mp.factorial(selected_order - 1)
        )
        bound = float(delta * (2 + delta))
    tolerances = {"ordinary": bound * 1.01, "near_threshold": math.nextafter(bound, math.inf)}
    rng = random.Random(BENCHMARK_SEED)
    rows = []
    for count in (1296, 20_000):
        lower = np.zeros(count)
        upper = np.linspace(0.02, 0.35, count)
        upper[-1] = 1.0
        operations = {
            label: (
                lambda rtol=rtol, lower=lower, upper=upper: window_moments(lower, upper, rtol=rtol),
                10 if count < 2000 else 4,
            )
            for label, rtol in tolerances.items()
        }
        samples = sample_interleaved(operations, rng)
        expected = samples["ordinary"][1]
        for label, (times, results, _) in samples.items():
            assert expected.order == results.order == selected_order
            for quantity in ("log_mass", "mean", "variance", "mean_u", "variance_u"):
                np.testing.assert_array_equal(
                    getattr(results, quantity), getattr(expected, quantity)
                )
            with patch.object(_core, "_exact_density_drop", wraps=_core._exact_density_drop) as spy:
                operations[label][0]()
            rows.append(
                {
                    "windows": count,
                    "tolerance_profile": label,
                    "rtol": tolerances[label],
                    "selected_order": results.order,
                    "exact_drop_rows": spy.call_count,
                    "repeats": SAMPLES,
                    "median_ns_per_call": statistics.median(times),
                    "q25_ns_per_call": float(np.percentile(times, 25)),
                    "q75_ns_per_call": float(np.percentile(times, 75)),
                }
            )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--native", action="store_true", help="require native comparisons")
    options.add_argument("--core-only", action="store_true", help="skip native comparisons")
    args = parser.parse_args()
    rows, repetitions, metadata, calibration = benchmark(not args.core_only, args.native)
    write_csv("benchmark.csv", rows)
    write_csv("benchmark_repetitions.csv", repetitions)
    write_csv("fixed_order_calibration.csv", calibration)
    write_csv("threshold_benchmark.csv", threshold_benchmark())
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
