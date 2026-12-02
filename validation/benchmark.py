"""Measure warmed scalar and batch operations on the audited accuracy inputs."""

import argparse
import csv
import json
import math
import platform
import statistics
import sys
from time import perf_counter_ns

import numpy as np
from baselines import (
    adaptive_moments,
    apache_available,
    apache_command,
    r_available,
    run_external,
    scipy_log_mass,
    scipy_moments,
    stable_available,
    stable_implementation,
)
from setup_native import HERE

from gaussian_window import window_moments

SAMPLES = 7
BATCH_SIZE = 1024
METHOD_OUTPUTS = {
    "package": "log_mass,mean,local_mean,variance,local_variance,log_variance,bounds",
    "scipy": "log_mass,mean,variance",
    "quadpack": "log_mass,local_mean,variance,local_variance",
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
    rows = [scalar] + [grid[index % len(grid)] for index in range(BATCH_SIZE - 1)]
    return scalar, rows


def endpoint_arrays(rows):
    return (
        np.array([float(row["a"]) for row in rows]),
        np.array([float(row["b"]) for row in rows]),
    )


def sample(function, iterations):
    for _ in range(3):
        function()
    times = []
    for _ in range(SAMPLES):
        start = perf_counter_ns()
        for _ in range(iterations):
            function()
        times.append((perf_counter_ns() - start) / iterations)
    return times


def method_quality(rows, method):
    errors = {}
    for field in ("log_mass_abs_error", "mean_u_abs_error", "variance_u_rel_error"):
        key = f"{method}_{field}"
        samples = [float(row[key]) for row in rows if row.get(key, "").strip()]
        finite = [value for value in samples if math.isfinite(value)]
        errors[f"finite_{field}_records"] = len(finite)
        errors[f"max_{field}"] = max(finite, default=None)
    return errors


def package_batch_quality(rows, a, b):
    result = window_moments(a, b)
    output = {}
    for field, key, relative in (
        ("log_mass", "log_mass_abs_error", False),
        ("mean_u", "mean_u_abs_error", False),
        ("variance_u", "variance_u_rel_error", True),
    ):
        references = np.array([float(row[f"reference_{field}"]) for row in rows])
        measured = np.asarray(getattr(result, field))
        errors = measured / references - 1 if relative else measured - references
        output[f"finite_{key}_records"] = int(np.count_nonzero(np.isfinite(errors)))
        output[f"max_{key}"] = float(np.max(np.abs(errors)))
    return output


def sequential_quality(row, outputs):
    mean, variance, _ = outputs
    lower, width = float(row["a"]), float(row["width"])
    reference_mean = float(row["reference_mean_u"])
    reference_variance = float(row["reference_variance_u"])
    return {
        "finite_log_mass_abs_error_records": 0,
        "max_log_mass_abs_error": None,
        "finite_mean_u_abs_error_records": 1,
        "max_mean_u_abs_error": abs((float(mean) - lower) / width - reference_mean),
        "finite_variance_u_rel_error_records": 1,
        "max_variance_u_rel_error": abs(float(variance) / width / width / reference_variance - 1),
    }


def external_samples(command, a, b):
    rows, version = run_external(command, a, b)
    assert len(rows) == SAMPLES
    return (
        [float(row["scalar_ns"]) for row in rows],
        [float(row["batch_ns"]) for row in rows],
        version,
    )


def timed_methods(a, b, native, strict):
    sa, sb = float(a[0]), float(b[0])
    widths = b - a

    def scipy_values(x, y):
        mean, variance = scipy_moments(x, y)
        return scipy_log_mass(x, y), mean, variance

    timed = {
        "package": (
            sample(lambda: window_moments(sa, sb), 350),
            sample(lambda: window_moments(a, b), 45),
        ),
        "scipy": (sample(lambda: scipy_values(sa, sb), 120), sample(lambda: scipy_values(a, b), 2)),
        "quadpack": (
            sample(lambda: adaptive_moments(sa, sb - sa), 120),
            sample(lambda: [adaptive_moments(x, w) for x, w in zip(a, widths, strict=True)], 2),
        ),
    }
    native_info = {"r": None, "stable": None, "apache": None}
    sequential = None
    if native and r_available():
        command = [
            "Rscript",
            "--vanilla",
            str(HERE / "compare.R"),
            "--benchmark",
            str(SAMPLES),
            "1300",
        ]
        scalar, batch, native_info["r"] = external_samples(command, a, b)
        timed["r"] = scalar, batch
    if native and stable_available():
        moments, native_info["stable"] = stable_implementation()
        timed["stable"] = (sample(lambda: moments(sa, sb), 75), sample(lambda: moments(a, b), 20))
        timed["stable_seq"] = (sample(lambda: moments(sa, sb, scalar=True), 75), None)
        sequential = moments(sa, sb, scalar=True)
    if native and apache_available():
        scalar, batch, version = external_samples(
            [*apache_command(), "--benchmark", str(SAMPLES)], a, b
        )
        timed["apache"] = scalar, batch
        native_info["apache"] = {"distribution": "1.3", "java": version}
    if strict and any(value is None for value in native_info.values()):
        raise RuntimeError("Run setup_native.py before the full comparison")
    return timed, native_info, sequential


def make_benchmark_rows(times, scalar, batch, endpoint_a, endpoint_b, sequential):
    summary, repetitions = [], []
    for method, workloads in times.items():
        for measured, label, inputs in zip(workloads, ("scalar", "batch"), ([scalar], batch)):
            if measured is None:
                continue
            if method == "package" and label == "batch":
                quality = package_batch_quality(inputs, endpoint_a, endpoint_b)
            elif method == "stable_seq":
                quality = sequential_quality(scalar, sequential)
            else:
                quality = method_quality(inputs, method)
            count = len(inputs)
            for index, time_ns in enumerate(measured):
                repetitions.append(
                    {
                        "method": method,
                        "workload": label,
                        "repeat": index + 1,
                        "windows": count,
                        "elapsed_ns_per_call": time_ns,
                    }
                )
            summary.append(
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
    return summary, repetitions


def write_csv(name, rows):
    with (HERE / name).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group()
    options.add_argument(
        "--native", action="store_true", help="require all installed native comparisons"
    )
    options.add_argument(
        "--core-only", action="store_true", help="skip optional native comparisons"
    )
    args = parser.parse_args()
    scalar, batch = read_grid()
    a, b = endpoint_arrays(batch)
    times, native, sequential = timed_methods(a, b, not args.core_only, args.native)
    rows, repetitions = make_benchmark_rows(times, scalar, batch, a, b, sequential)
    write_csv("benchmark.csv", rows)
    write_csv("benchmark_repetitions.csv", repetitions)
    metadata = {
        "platform": platform.system(),
        "machine": platform.machine(),
        "python": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        "numpy": np.__version__,
        "repeats": SAMPLES,
        "timing": "warmed in-process wall-clock time, excluding setup, process startup and I/O",
        "scalar_case_id": scalar["case_id"],
        "batch_windows": BATCH_SIZE,
        "batch_case_ids": [row["case_id"] for row in batch],
        "batch_package_order": int(window_moments(a, b).order),
        "native": native,
    }
    (HERE / "benchmark_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    for row in rows:
        print(
            f"{row['method']:>11}  {row['workload']:>6}   "
            f"{row['median_ns_per_window'] / 1000:9.3f} µs/window"
        )


if __name__ == "__main__":
    main()
