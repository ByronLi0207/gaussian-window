"""Check the bytes of the recorded portable and native validation snapshots."""

import argparse
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "validation" / "artifact_checksums.sha256"
ARTIFACTS = (
    "docs/quadrature-rules.js",
    "docs/validation-grid.js",
    "validation/accuracy.csv",
    "validation/benchmark.csv",
    "validation/benchmark_metadata.json",
    "validation/benchmark_repetitions.csv",
    "validation/bound_study.csv",
    "validation/bound_study.png",
    "validation/data/hourly_temperature_2024_01.csv",
    "validation/demo_parity.csv",
    "validation/demo_parity.json",
    "validation/domain_cases.csv",
    "validation/endpoint_sensitivity.csv",
    "validation/figures/accuracy_atlas.png",
    "validation/figures/cover.png",
    "validation/figures/inference.png",
    "validation/fixed_order_calibration.csv",
    "validation/hard_window_coverage.csv",
    "validation/hard_window_curvature.csv",
    "validation/hard_window_paired.csv",
    "validation/hard_window_replications.csv",
    "validation/inference_summary.json",
    "validation/input_definitions.csv",
    "validation/mass_ratio.csv",
    "validation/native/accuracy.csv",
    "validation/native/benchmark.csv",
    "validation/native/benchmark_metadata.json",
    "validation/native/benchmark_repetitions.csv",
    "validation/native/summary.json",
    "validation/summary.json",
    "validation/threshold_benchmark.csv",
    "validation/tolerance_study.csv",
    "validation/weather_fit.csv",
    "validation/weather_selected_fit.csv",
)


def measurements():
    return {
        name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in sorted(ARTIFACTS)
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="record the current artifact bytes")
    options = parser.parse_args()
    checksums = measurements()
    if options.write:
        MANIFEST.write_text(
            "".join(f"{digest}  {name}\n" for name, digest in checksums.items()), encoding="utf-8"
        )
        print(f"Recorded {len(checksums)} artifact checksums.")
        return
    recorded = {
        name: digest
        for digest, name in (line.split("  ", 1) for line in MANIFEST.read_text().splitlines())
    }
    mismatches = [
        name
        for name in sorted(checksums.keys() | recorded.keys())
        if checksums.get(name) != recorded.get(name)
    ]
    if mismatches:
        raise SystemExit("Artifact checksum mismatch: " + ", ".join(mismatches))
    print(f"Verified {len(checksums)} artifact checksums.")


if __name__ == "__main__":
    main()
