import csv
from pathlib import Path

import pytest

mp = pytest.importorskip("mpmath")
np = pytest.importorskip("numpy")
pytest.importorskip("scipy")

from accuracy import Case, mp_quadrature, reference
from benchmark import endpoint_arrays, package_quality, read_grid

from gaussian_window import window_moments

VALIDATION_DIR = Path(__file__).resolve().parents[1] / "validation"


@pytest.mark.parametrize("anchor", [1e18, -1e18])
def test_reference_uses_exact_width_in_extreme_tails(anchor):
    case = Case.anchored("extreme-tail", anchor, 1e-19)
    with mp.workdps(110):
        _, mean, variance, width = reference(case)
    with mp.workdps(150):
        # Integrate with the anchor as reference and avoid forming a + width.
        a, h = mp.mpf(anchor), mp.mpf(case.width)

        def density(u):
            return mp.exp(-(a * h) * u - (h * u) ** 2 / 2)

        normalizer = mp.quad(density, [0, 1])
        expected_mean = mp.quad(lambda u: u * density(u), [0, 1]) / normalizer
        expected_variance = (
            mp.quad(lambda u: (u - expected_mean) ** 2 * density(u), [0, 1]) / normalizer
        )
        assert width == h
        assert abs(mean - expected_mean) < mp.mpf("1e-100")
        assert abs(variance - expected_variance) < mp.mpf("1e-100")
        assert 0 < variance < mp.mpf(1) / 4


def test_batch_log_mass_error_is_against_unrounded_reference():
    _, rows = read_grid()
    a, b = endpoint_arrays(rows)
    result = window_moments(a, b)
    with mp.workdps(110):
        # Re-evaluate each distinct exact input without using the benchmark's CSV
        # reference values. Repeated windows share the independent calculation.
        targets = {}
        for left, right in zip(a, b, strict=True):
            key = (float(left), float(right))
            if key not in targets:
                case = Case.endpoints("test", "test", *key)
                targets[key] = mp_quadrature(case)[0]
        expected = max(
            float(abs(mp.mpf(float(estimate)) - targets[float(left), float(right)]))
            for estimate, left, right in zip(np.asarray(result.log_mass), a, b, strict=True)
        )
    quality = package_quality(rows, result)
    assert quality["finite_log_mass_abs_error_records"] == len(rows)
    assert quality["max_log_mass_abs_error"] == pytest.approx(expected, rel=1e-12, abs=0)


def test_accuracy_decimal_field_roundtrips_without_binary64_projection():
    with (VALIDATION_DIR / "accuracy.csv").open(newline="", encoding="utf-8") as stream:
        row = next(item for item in csv.DictReader(stream) if item["case_id"] == "grid-1000-1e-06")
    with mp.workdps(110):
        expected = reference(Case.endpoints("test", "test", float(row["a"]), float(row["b"])))[0]
        decimal = mp.mpf(row["reference_log_mass_decimal"])
        assert abs(decimal - expected) < mp.mpf("1e-65")
        assert mp.mpf(float(row["reference_log_mass"])) != decimal


def test_unreadable_font_uses_available_fallback(monkeypatch, tmp_path):
    import os
    import runpy

    # This test needs only the bundled DejaVu fonts. Keep its cache local.
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path))
    monkeypatch.setenv("MPL_IGNORE_SYSTEM_FONTS", "1")
    matplotlib = pytest.importorskip("matplotlib")
    from matplotlib import font_manager

    matplotlib.use("Agg")
    managers = [font for font in font_manager.fontManager.ttflist if font.name.startswith("DejaVu")]
    exists = os.path.exists

    def candidate_exists(path):
        return str(path).endswith("Arial.ttf") or exists(path)

    def unusable_font(path):
        raise RuntimeError(f"Cannot load font {path}")

    monkeypatch.setattr(os.path, "exists", candidate_exists)
    monkeypatch.setattr(font_manager.fontManager, "addfont", unusable_font)
    monkeypatch.setattr(font_manager.fontManager, "ttflist", managers)
    result = runpy.run_path(str(VALIDATION_DIR / "figure_style.py"))
    assert result["SANS"] == "DejaVu Sans"
    assert result["SERIF"] == "DejaVu Serif"


def test_headline_bound_study_resolves_tenth_order_error():
    from accuracy import bound_study

    target = next(
        row for row in bound_study() if row["case_id"] == "headline-narrow" and row["order"] == 10
    )
    case = Case.endpoints("test", "test", 40.0, 40.000001)
    with mp.workdps(270):
        expected = float(abs(mp_quadrature(case, order=10)[2] / reference(case)[2] - 1))
    assert 1e-107 < expected < 1e-105
    assert target["high_precision_rule_relative_error"] == pytest.approx(expected, rel=1e-10, abs=0)
    component_sum = (
        target["high_precision_rule_relative_error"]
        + target["stored_rule_relative_error_component"]
        + target["arithmetic_relative_error_component"]
    )
    assert target["observed_relative_error_component_sum"] == pytest.approx(component_sum, abs=0)
    assert target["binary64_relative_error_total"] <= component_sum * (1 + 1e-15)


def test_benchmark_batch_sizes_preserve_identical_fixture_mix():
    from collections import Counter

    from benchmark import BATCH_SIZES

    _, rows = read_grid()
    fixture_count = 81
    counts = Counter(row["case_id"] for row in rows[:fixture_count])
    assert len(counts) == fixture_count
    for size in BATCH_SIZES:
        assert size % fixture_count == 0
        assert Counter(row["case_id"] for row in rows[:size]) == {
            label: size // fixture_count for label in counts
        }


def test_vector_quadrature_reports_both_solver_statuses(monkeypatch):
    from types import SimpleNamespace

    import baselines

    quad = baselines.quad_vec
    calls = []

    def integration(function, a, b, *, full_output=False, **options):
        value, error = quad(function, a, b, **options)
        calls.append(full_output)
        if not full_output:
            return value, error
        return value, error, SimpleNamespace(status=2, neval=21)

    monkeypatch.setattr(baselines, "quad_vec", integration)
    values, diagnostics = baselines.adaptive_batch_moments(np.array([0.0]), np.array([0.1]))
    assert len(values) == 4
    assert calls == [True, True]
    assert diagnostics["quad_vec_mass_first_status"] == diagnostics["quad_vec_variance_status"] == 2
    assert diagnostics["quad_vec_mass_first_evaluations"] == 21
    assert diagnostics["quad_vec_variance_error_estimate"] > 0


def test_fixed_methods_calibrate_off_grid_then_meet_same_timed_targets():
    from benchmark import (
        calibrate_fixed_methods,
        fixed_values,
        measured_quality,
        meets_empirical_targets,
    )

    choices, calibration, calibration_ids = calibrate_fixed_methods()
    _, repeated = read_grid()
    grid = repeated[:81]
    assert set(calibration_ids).isdisjoint(row["case_id"] for row in grid)
    a, b = endpoint_arrays(grid)
    for method, resolution in choices.items():
        tested = [record for record in calibration if record["method"] == method]
        assert tested[-1]["resolution"] == resolution
        assert tested[-1]["meets_all_targets"]
        assert all(not record["meets_all_targets"] for record in tested[:-1])
        assert meets_empirical_targets(
            measured_quality(grid, *fixed_values(method, a, b, resolution)), len(grid)
        )


@pytest.mark.parametrize(("anchor", "width"), [(1e8, 0.01), (1e6, 2.0), (-1e6 - 2, 2.0)])
def test_scaled_adaptive_fallback_resolves_a_steep_tail(anchor, width):
    from baselines import adaptive_moments

    result = adaptive_moments(anchor, width)
    with mp.workdps(90):
        rate = mp.mpf(abs(anchor if anchor > 0 else anchor + width))

        def density(t):
            return mp.exp(-t - (t / rate) ** 2 / 2)

        z = mp.quad(density, [0, 1, 10, 100])
        mean = mp.quad(lambda t: t * density(t), [0, 1, 10, 100]) / z
        var = mp.quad(lambda t: (t - mean) ** 2 * density(t), [0, 1, 10, 100]) / z
        log_mass = -(rate**2) / 2 - mp.log(2 * mp.pi) / 2 - mp.log(rate) + mp.log(z)
        expected_mean_u = mean / (mp.mpf(width) * rate)
        if anchor < 0:
            expected_mean_u = 1 - expected_mean_u
        assert result.log_mass == float(log_mass)
        assert result.mean_u == pytest.approx(float(expected_mean_u), rel=1e-13, abs=0)
        assert result.variance == pytest.approx(float(var / rate**2), rel=1e-13, abs=0)


@pytest.mark.parametrize("radius", [1e-80, float.fromhex("0x0.0000000000001p-1022")])
def test_scipy_log_mass_keeps_tiny_crossing_intervals(radius):
    from baselines import scipy_log_mass

    with mp.workdps(90):
        expected = float(mp.log(mp.erf(mp.mpf(radius) / mp.sqrt(2))))
    assert scipy_log_mass(-radius, radius) == pytest.approx(expected, rel=0, abs=2e-13)


def test_empirical_targets_require_finite_results_for_every_window():
    from benchmark import measured_quality, meets_empirical_targets

    target = {f"reference_{name}_decimal": "0.5" for name in ("log_mass", "mean_u", "variance_u")}
    good = [0.5, 0.5]
    incomplete = [0.5, float("nan")]
    quality = measured_quality([target, target], good, good, incomplete)
    assert quality["finite_variance_u_rel_error_records"] == 1
    assert quality["max_variance_u_rel_error"] == 0
    assert not meets_empirical_targets(quality, 2)


def test_calibrated_fixed_methods_cover_the_wider_holdout_window():
    from benchmark import calibrate_fixed_methods, fixed_values

    case = Case.endpoints("holdout", "test", 0.0, 1.4)
    with mp.workdps(110):
        oracle = float(reference(case)[2])
    old_variance = float(case.moments(order=7).variance_u)
    assert abs(old_variance / oracle - 1) > 1e-12
    choices, _, _ = calibrate_fixed_methods()
    for method, resolution in choices.items():
        log_mass, mean, variance = fixed_values(method, case.a, case.b, resolution)
        assert np.isfinite(log_mass)
        assert 0 < mean < 1
        assert abs(float(variance) / oracle - 1) <= 1e-14


def test_interleaved_timings_use_seeded_order_for_each_repetition():
    from random import Random

    from benchmark import SAMPLES, sample_interleaved

    operations = {key: (lambda: 1, 1) for key in "abc"}
    measured = sample_interleaved(operations, Random(2026))
    repeated = sample_interleaved(operations, Random(2026))
    positions = [item[2] for item in measured.values()]
    assert positions == [item[2] for item in repeated.values()]
    assert all(set(block) == {1, 2, 3} for block in zip(*positions, strict=True))
    assert any(len(set(path)) > 1 for path in positions)
    assert all(len(item[0]) == SAMPLES for item in measured.values())


def test_scipy_truncate_has_its_own_matched_variance_count():
    from baselines import scipy_truncate_moments
    from scipy import stats

    if not hasattr(stats, "truncate"):
        pytest.skip("This SciPy does not provide the distribution-object API")
    _, repeated = read_grid()
    grid = repeated[:81]
    a, b = endpoint_arrays(grid)
    means, actual = scipy_truncate_moments(a, b)
    ceilings = ((b - a) / 2) ** 2
    assert means.shape == actual.shape == (81,)
    np.testing.assert_array_equal(actual, stats.truncate(stats.Normal(), lb=a, ub=b).variance())
    # SciPy's own variance exceeds the width bound on 38 of the 81 windows on Apple
    # Silicon and on 37 on Linux x86-64; the count depends on the platform's libm.
    assert np.count_nonzero(actual > ceilings) in (37, 38)
    assert np.count_nonzero(actual <= 0) == 0


def test_adjacent_window_reference_preserves_decimal_output_precision():
    case = Case.endpoints("adjacent", "test", 0.5, np.nextafter(0.5, 1.0))
    with mp.workdps(110):
        actual = reference(case)[2]
    with mp.workdps(180):
        target = mp_quadrature(case)[2]
        assert abs(actual / target - 1) < mp.mpf("1e-90")
