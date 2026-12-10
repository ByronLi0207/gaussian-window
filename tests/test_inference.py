import json
import math
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mpmath")
pytest.importorskip("scipy")

import inference


def _recorded(section: str) -> list[dict]:
    summary = Path(inference.__file__).with_name("inference_summary.json")
    return json.loads(summary.read_text())[section]


@pytest.mark.parametrize("sample_mean", [0.42, 0.58])
def test_narrow_window_fit_brackets_valid_slope_near_density_limit(sample_mean: float) -> None:
    width = 1e-6
    fitted = inference.fit_slope(width, sample_mean)

    assert 0.95 < abs(fitted) < 1.0
    assert inference.local_reference(fitted, width)[1] == pytest.approx(sample_mean, abs=2e-15)


def test_outside_package_scope_keeps_unconstrained_fit() -> None:
    width = 0.01
    fitted = inference.fit_slope(width, 0.65)
    assert fitted > 1.0
    assert inference.local_reference(fitted, width)[1] == pytest.approx(0.65, abs=2e-15)


def test_fitted_windows_respect_the_exact_binary64_scope() -> None:
    upper = math.sqrt(2)
    _, eligible = inference.fitted_window_scope(
        np.zeros(2), np.asarray([math.nextafter(upper, 0), upper])
    )
    assert eligible.tolist() == [True, False]


def test_rejection_sampler_centers_the_density_for_an_increasing_window() -> None:
    sample_size = 16
    means = inference.sample_means(-65, 0.01, np.random.SeedSequence(761), sample_size)
    _, expected, variance = inference.local_reference(0.65, 0.01)
    sampling_error = math.sqrt(variance / (len(means) * sample_size))

    assert abs(means.mean() - expected) < 4 * sampling_error


@pytest.mark.parametrize("sample_mean", [1e-3, 1 - 1e-3])
def test_root_solver_handles_a_density_concentrated_at_an_endpoint(sample_mean: float) -> None:
    fitted = inference.fit_slope(1e-6, sample_mean)
    assert abs(fitted) == pytest.approx(1000, rel=5e-14)


@pytest.mark.parametrize("sample_mean", [0, 1, -1, math.nan, math.inf])
def test_root_solver_requires_interior_sample_mean(sample_mean: float) -> None:
    with pytest.raises(ValueError, match="sample mean"):
        inference.fit_slope(1e-6, sample_mean)


def test_all_repetitions_wilson_interval_includes_unavailable_intervals() -> None:
    result = inference.coverage_metrics(successes=1, available=237, replicates=600)
    assert result["coverage_given_available"] == pytest.approx(1 / 237)
    assert result["covered_over_all_replicates"] == pytest.approx(1 / 600)
    assert result["coverage_over_all_mc95_lower"] < 1 / 600
    assert result["coverage_over_all_mc95_upper"] < result["coverage_mc95_upper"]


def test_all_repetitions_wilson_interval_retains_zero_successes() -> None:
    result = inference.coverage_metrics(successes=0, available=0, replicates=600)
    assert result["coverage_given_available"] is None
    assert result["coverage_mc95_upper"] is None
    assert result["covered_over_all_replicates"] == 0
    assert result["coverage_over_all_mc95_lower"] == 0.0
    normal_95 = 1.959963984540054
    assert result["coverage_over_all_mc95_upper"] == pytest.approx(
        normal_95**2 / (600 + normal_95**2), rel=5e-14
    )


def test_all_repetitions_wilson_interval_ends_at_one_for_full_coverage() -> None:
    result = inference.coverage_metrics(successes=600, available=600, replicates=600)
    assert result["coverage_over_all_mc95_upper"] == 1.0
    assert result["coverage_mc95_upper"] == 1.0


def test_finite_positive_and_support_counts_are_separate() -> None:
    finite, positive, possible = inference.variance_status(
        np.array([np.nan, np.inf, -0.1, 0, 0.1, 0.3]), np.ones(6)
    )
    assert finite.sum() == 4
    assert positive.sum() == 2
    assert possible.sum() == 1


def test_adaptive_policy_preserves_package_results_and_handles_outside_scope() -> None:
    lower = np.array([0.0, 150.0])
    upper = lower + 0.01
    package = np.array([inference.window_moments(lower[0], upper[0]).variance, np.nan])
    policy = inference.fill_outside_scope(lower, upper, package, np.array([True, False]))

    assert policy[0] == package[0]
    assert policy[1] == pytest.approx(
        inference.high_precision_variance(lower[1], upper[1]), rel=2e-13
    )


def test_weather_reference_solves_the_score_before_rounding() -> None:
    reference, package, scipy = inference.weather_fit()
    assert reference["method"] == "mp_reference"
    assert reference["reference_decimal_digits"] >= 80
    assert float(reference["reference_score_residual_abs"]) < 1e-60
    assert abs(reference["location_hat_c"] - 3.834770888983893) < 4e-15
    assert reference["old_endpoint_rounded_reference_location_error_c"] > 2e-14
    assert max(package["location_abs_error_vs_mp"], scipy["location_abs_error_vs_mp"]) < 1e-12


def test_selected_temperature_likelihood_exercises_adaptive_fallback() -> None:
    reference, policy, scipy = inference.weather_fit(selected=True)
    assert reference["observations"] == 20
    assert reference["selection_lower_c"] == -0.25
    assert reference["selection_upper_c"] == 0.25
    assert policy["selection_used_fallback_at_fit"] is True
    assert policy["selection_log_density_drop_at_fit"] > 1
    assert abs(reference["selected_local_slope_hat"]) > 1
    assert 0 < reference["selected_local_slope_se"] < 1
    assert abs(policy["location_hat_c"] - reference["location_hat_c"]) < 1e-9
    assert abs(scipy["location_hat_c"] - reference["location_hat_c"]) < 1e-8


def test_weather_decomposes_location_error_for_the_same_binary64_score() -> None:
    _, package, scipy = inference.weather_fit()
    assert package["solver_xtol_c"] == 1e-14
    assert package["loose_solver_xtol_c"] == 2e-12
    # Where the loose solver stops depends on the CPU, so its lower bound is
    # checked on the recorded run.
    assert math.isfinite(package["loose_solver_abs_error_vs_mp_c"])
    assert _recorded("weather")[1]["loose_solver_abs_error_vs_mp_c"] > 2e-14
    assert package["location_abs_error_vs_mp"] < 1e-14
    assert scipy["location_abs_error_vs_mp"] < scipy["loose_solver_abs_error_vs_mp_c"]
    for row in (package, scipy):
        for prefix in ("", "loose_"):
            actual = row[f"{prefix}signed_location_error_c"]
            termination = row[f"{prefix}solver_residual_location_component_c"]
            arithmetic = row[f"{prefix}score_arithmetic_location_component_c"]
            assert termination + arithmetic == pytest.approx(actual, abs=2e-26)


def test_likelihood_ratio_compares_the_same_local_likelihood_at_fit_and_truth() -> None:
    fits = np.array([0.0, 1.0])
    means = np.array([0.5, 1 / np.expm1(1)])
    results = inference.likelihood_ratio_statistics(fits, means, 0.0, 1e-6, 128)
    exponential_limit = 2 * 128 * (means[1] - math.log(math.expm1(1)))
    assert results[0] == 0.0
    assert results[1] == pytest.approx(exponential_limit, abs=2e-11)


def test_paired_coverage_tracks_availability_and_paired_monte_carlo_error() -> None:
    rows = inference.paired_coverage(
        np.array([True, False, True, True]),
        np.array([False, True, True, True]),
        np.array([True, True, True, False]),
        np.ones(4, dtype=bool),
    )
    all_fits, both = rows
    assert all_fits["n_pairs"] == 4
    assert all_fits["n_both_available"] == 3
    assert all_fits["first_only_covered"] == 1
    assert all_fits["second_only_covered"] == 2
    assert all_fits["coverage_difference"] == -0.25
    assert all_fits["paired_mcse"] == pytest.approx(np.std([1, -1, 0, -1], ddof=1) / 2)
    assert both["n_pairs"] == 3
    assert both["coverage_difference"] == 0
    assert both["paired_mcse"] == pytest.approx(1 / math.sqrt(3))


def test_paired_confidence_interval_remains_nonzero_at_all_ties() -> None:
    all_ties = np.ones(600, dtype=bool)
    row = inference.paired_coverage(all_ties, all_ties, all_ties, all_ties)[0]
    upper = 1 - (0.05 / 4) ** (1 / 600)
    assert row["paired_mcse"] == 0
    assert row["coverage_diff_mc95_lower"] == pytest.approx(-upper)
    assert row["coverage_diff_mc95_upper"] == pytest.approx(upper)


def test_linear_tilt_variance_matches_high_precision_through_switch_and_reflection() -> None:
    slopes = np.array([0.0, 1e-12, -0.5, 0.5000000000000001, 2.0, -2.0])
    comparison = []
    with inference.mp.workdps(80):
        for slope in slopes:
            _, _, variance = inference.high_precision_local(inference.mp.mpf(float(slope)), 0)
            comparison.append(float(variance))
    np.testing.assert_allclose(inference.linear_tilt_unit_variance(slopes), comparison, rtol=3e-14)


def test_selected_policy_score_uses_the_common_anchor_and_reduces_root_error() -> None:
    _, policy, _ = inference.weather_fit(selected=True)
    assert policy["selected_score_coordinate"] == "common_selection_window"
    assert policy["location_abs_error_vs_mp"] < 2e-12
    # The size of the old method's rounding error depends on the CPU, so the
    # comparison uses the recorded run instead of this machine's value.
    assert math.isfinite(policy["old_split_anchor_location_error_c"])
    recorded = _recorded("weather_selected")[1]
    assert recorded["method"] == policy["method"]
    assert (
        recorded["old_split_anchor_location_error_c"] > 1e-11 > recorded["location_abs_error_vs_mp"]
    )
