import math
from collections import UserList
from dataclasses import FrozenInstanceError
from datetime import date, timedelta
from unittest.mock import patch

import numpy as np
import pytest

from gaussian_window import WindowMoments, _core, window_moments, window_moments_from_width


def test_narrow_far_tail_regression() -> None:
    result = window_moments(40, 40.000001)
    width = 40.000001 - 40

    assert isinstance(result, WindowMoments)
    assert isinstance(result.mean_u, float)
    assert result.mean_u == pytest.approx(0.4999966666666335, abs=3e-15)
    assert result.variance == pytest.approx(8.3333332905871e-14, rel=3e-14, abs=0)
    assert result.log_mass == pytest.approx(-814.7344690936271, abs=2e-13)
    assert result.log_variance == pytest.approx(math.log(result.variance), abs=5e-14)
    assert 0 < result.variance < width**2 / 4
    assert 0 < result.variance_quadrature_rel_bound <= 1e-12
    assert result.variance_quadrature_abs_bound == pytest.approx(
        result.variance * result.variance_quadrature_rel_bound, rel=4e-14, abs=0
    )
    with pytest.raises(FrozenInstanceError):
        result.order = 99


def test_adaptive_order_is_smallest_common_order() -> None:
    rtol = 1e-10
    left = np.asarray([0.0, 8.0, 40.0])
    right = np.asarray([0.1, 8.1, 40.000001])
    result = window_moments(left, right, rtol=rtol)
    assert result.order == max(window_moments(a, b, rtol=rtol).order for a, b in zip(left, right))
    assert np.max(result.variance_quadrature_rel_bound) <= rtol
    previous = window_moments(left, right, order=result.order - 1)
    assert np.max(previous.variance_quadrature_rel_bound) > rtol


def test_coarse_rule_bounds_visible_truncation_error() -> None:
    coarse = window_moments(-1.25, 1.25, order=2)
    fine = window_moments(-1.25, 1.25, order=32)

    assert coarse.mean == fine.mean == 0.0
    discrepancy = abs(coarse.variance - fine.variance)
    assert discrepancy > 1e-3
    assert discrepancy <= coarse.variance_quadrature_abs_bound
    assert discrepancy / fine.variance <= coarse.variance_quadrature_rel_bound


def test_broadcasting_and_left_right_reflection() -> None:
    a = np.asarray([[0.0], [0.2], [0.3]])
    b = np.asarray([0.5, 1.0])
    right = window_moments(a, b, order=14)
    left = window_moments(-b, -a, order=14)

    assert np.shape(right.variance) == (3, 2)
    assert np.asarray(right.variance).dtype == np.float64
    np.testing.assert_allclose(left.mean_u, 1 - np.asarray(right.mean_u), rtol=0, atol=4e-16)
    np.testing.assert_allclose(right.variance, left.variance, rtol=5e-15, atol=0)
    np.testing.assert_allclose(right.log_mass, left.log_mass, rtol=0, atol=9e-16)


def test_mean_preserves_one_ulp_asymmetry_across_zero() -> None:
    upper = math.nextafter(1.0, math.inf)
    # Closed-form conditional normal mean at the exact binary64 endpoints,
    # evaluated independently in 80-decimal-digit arithmetic.
    expected = 7.870092413622207e-17
    result = window_moments([-1.0, -upper], [upper, 1.0])

    np.testing.assert_allclose(result.mean, [expected, -expected], rtol=2e-14, atol=0)


def test_anchored_crossing_mean_uses_unrounded_midpoint() -> None:
    anchor = -math.nextafter(1.0, 0.0)
    # The width defines an upper endpoint halfway between two binary64 values.
    assert anchor + 2.0 == 1.0
    result = window_moments_from_width(anchor, 2.0)
    assert result.mean == pytest.approx(7.870092413622207e-17, rel=2e-14, abs=0)


def test_tiny_crossing_window_retains_representable_nonzero_mean() -> None:
    upper = math.nextafter(1e-200, math.inf)
    result = window_moments(-1e-200, upper)
    assert result.mean == pytest.approx(7.252088799648895e-217, rel=2e-14, abs=0)


def test_crossing_mean_respects_explicit_coarse_rule() -> None:
    a, b = -1.3, 0.5
    midpoint = (a + b) / 2
    radius = (b - a) / (2 * math.sqrt(3))
    left_node, right_node = midpoint - radius, midpoint + radius
    left_weight = math.exp(-0.5 * left_node**2)
    right_weight = math.exp(-0.5 * right_node**2)
    expected = (left_node * left_weight + right_node * right_weight) / (left_weight + right_weight)

    assert window_moments(a, b, order=2).mean == pytest.approx(expected, abs=2e-16)


def test_strict_binary_endpoint_density_boundary() -> None:
    just_outside = math.sqrt(2)
    just_inside = math.nextafter(just_outside, 0)

    with pytest.raises(ValueError, match="log-density drop"):
        window_moments(0, just_outside)
    assert window_moments(0, just_inside).log_density_drop <= 1
    assert window_moments(-just_inside, just_inside).log_density_drop <= 1


def test_adjacent_float_endpoints_keep_positive_variance() -> None:
    a = 40.0
    b = math.nextafter(a, math.inf)
    result = window_moments(a, b)
    anchored = window_moments_from_width(a, b - a)

    assert result.mean in (a, b)
    assert result.variance == pytest.approx((b - a) ** 2 / 12, rel=1e-12, abs=0)
    assert result == anchored


@pytest.mark.parametrize("anchor", [40.0, -40.0])
def test_explicit_width_survives_collapsed_endpoint(anchor: float) -> None:
    width = 1e-16
    assert anchor + width == anchor
    with pytest.raises(ValueError, match="a < b"):
        window_moments(anchor, anchor + width)
    result = window_moments_from_width(anchor, width)

    assert result.mean == anchor
    assert result.variance == pytest.approx(width**2 / 12, rel=2e-14, abs=0)
    assert 0.0 < result.mean_u < 1.0
    assert math.isfinite(result.log_mass)


def test_underflow_log_outputs_are_preserved() -> None:
    width = math.ulp(0.0)
    result = window_moments(0, width)

    assert result.variance == 0.0
    assert result.log_variance == pytest.approx(2 * math.log(width) - math.log(12), abs=3e-13)
    assert result.log_mass == pytest.approx(math.log(width) - math.log(2 * math.pi) / 2, abs=2e-13)
    assert math.isfinite(result.log_variance_quadrature_rel_bound)
    assert math.isfinite(result.log_variance_quadrature_abs_bound)


def test_absolute_bound_can_underflow_without_variance_underflow() -> None:
    result = window_moments(0.0, 1e-90)

    assert result.variance > 0
    assert result.variance_quadrature_rel_bound > 0
    assert result.variance_quadrature_abs_bound == 0.0
    assert math.isfinite(result.log_variance_quadrature_abs_bound)
    assert result.log_variance_quadrature_abs_bound == (
        result.log_variance + result.log_variance_quadrature_rel_bound
    )


@pytest.mark.parametrize(
    "a,h,collapsed,log_mass,mean_u,variance_u",
    [
        (-1e8, 6.7e-9, True, -5000000000000019.0, 0.5554200221003862, 0.08149571935819513),
        (
            -9e7,
            7.599592208862305e-9,
            False,
            -4050000000000019.5,
            0.5565574424338153,
            0.08141974317903879,
        ),
    ],
)
def test_explicit_width_negative_tail_mass_uses_unrounded_endpoint(
    a: float, h: float, collapsed: bool, log_mass: float, mean_u: float, variance_u: float
) -> None:
    # References were computed by integrating the anchor-scaled density
    # on [0, 1] using the exact binary64 inputs in high precision.
    result = window_moments_from_width(a, h)
    assert (a + h == a) == collapsed
    assert result.log_mass == log_mass
    assert result.mean_u == pytest.approx(mean_u, abs=2e-15)
    assert result.variance_u == pytest.approx(variance_u, abs=2e-15)


def test_large_anchor_tiny_width_avoids_underflow_in_local_density() -> None:
    result = window_moments_from_width(1e308, 1e-308, order=16)
    # Density in local coordinates approaches the exponential rate-one density.
    normalizer = 1 - math.exp(-1)
    expected_mean = (1 - 2 * math.exp(-1)) / normalizer
    expected_var = (2 - 5 * math.exp(-1)) / normalizer - expected_mean**2

    assert result.log_density_drop == pytest.approx(1, abs=2e-16)
    assert result.mean_u == pytest.approx(expected_mean, abs=2e-15)
    assert result.variance_u == pytest.approx(expected_var, abs=2e-15)
    assert result.variance == 0.0
    assert math.isfinite(result.log_variance)
    assert result.log_mass == -math.inf


@pytest.mark.parametrize("a,b", [(0, 0), (2, 1), (0, math.inf), (math.nan, 1)])
def test_invalid_endpoint_order_or_value(a: float, b: float) -> None:
    with pytest.raises(ValueError, match="a < b"):
        window_moments(a, b)


@pytest.mark.parametrize("width", [-1.0, 0.0, math.inf, math.nan])
def test_invalid_width(width: float) -> None:
    with pytest.raises(ValueError, match="width"):
        window_moments_from_width(0, width)


def test_unsupported_density_span_rejects_whole_batch() -> None:
    with pytest.raises(ValueError, match="log-density drop"):
        window_moments(np.array([0.0, 100.0]), np.array([0.1, 100.1]))


@pytest.mark.parametrize(
    "rtol", [0, -1, 1.01, math.nan, math.inf, True, None, 1e-12j, "1e-12", np.array("1e-12")]
)
def test_invalid_relative_tolerance(rtol: float) -> None:
    with pytest.raises(ValueError, match="rtol"):
        window_moments(0, 1, rtol=rtol)


def test_numeric_zero_dimensional_tolerance_is_accepted() -> None:
    assert window_moments(0, 1, rtol=np.array(1e-8)).order == window_moments(0, 1, rtol=1e-8).order


@pytest.mark.parametrize(
    "tol,order",
    [(3.3502436023257945e-12, 9), (3.3502436023258006e-12, 9), (3.350243602325801e-12, 8)],
)
def test_adaptive_order_compares_exact_bound_near_rounded_tolerance(tol: float, order: int) -> None:
    # The exact order-eight bound at d=1/8 is 3.35024360232580097678...e-12.
    assert window_moments(0.0, 0.5, rtol=tol).order == order
    assert window_moments_from_width(0.0, 0.5, rtol=tol).order == order
    assert window_moments([0.0, 0.0], [0.1, 0.5], rtol=tol).order == order


def test_adaptive_order_compares_unrounded_subnormal_bound() -> None:
    smallest = math.ulp(0.0)
    upper = 2.0**-537  # 2*d is exactly the smallest subnormal, but B_2 > 2*d.
    assert window_moments(0.0, upper, rtol=smallest).order == 3
    assert window_moments(0.0, upper, rtol=2 * smallest).order == 2


def test_reported_bound_respects_exactly_verified_tolerance() -> None:
    tol = 0.008872314962568708  # Least binary64 value above the exact order-three bound.
    adaptive = window_moments(0.0, 0.5, rtol=tol)
    assert adaptive.order == 3
    assert adaptive.variance_quadrature_rel_bound <= tol
    assert adaptive.log_variance_quadrature_rel_bound <= math.log(tol)
    assert adaptive.variance_quadrature_abs_bound == pytest.approx(
        adaptive.variance * adaptive.variance_quadrature_rel_bound, rel=1e-14, abs=0
    )


def test_near_tolerance_batch_rechecks_only_possible_maxima() -> None:
    upper = np.linspace(0.01, 0.2, 1296)
    threshold = float.fromhex("0x1.52daa2a400380p+0")
    upper[-2:] = threshold
    with patch.object(_core, "_exact_density_drop", wraps=_core._exact_density_drop) as exact_drop:
        batch = window_moments(np.zeros_like(upper), upper)
        assert exact_drop.call_count == 1
    assert batch.order == window_moments(0, threshold).order == 13


def test_near_tolerance_batch_preserves_rounded_maximum_ties() -> None:
    high, h = 0.49, 0.25
    near_tie = math.nextafter(high, math.inf)
    # The two supplied intervals have the same rounded float64 density drop.
    low = window_moments_from_width(high, h, order=8).log_density_drop
    high_drop = window_moments_from_width(near_tie, h, order=8).log_density_drop
    assert low == high_drop
    tol = 6.7883273729054135e-6
    assert window_moments_from_width(high, h, rtol=tol).order == 5
    assert window_moments_from_width(near_tie, h, rtol=tol).order == 6
    assert window_moments_from_width([high, near_tie], h, rtol=tol).order == 6


def test_natural_variance_rounds_across_the_least_subnormal_threshold() -> None:
    anchor = float.fromhex("0x1.05e4917a489b9p+535")
    width = float.fromhex("0x1.3cab8758419d5p-536")
    # An 85-digit integration gives natural variance 0.5000000000000000665878
    # in units of the least subnormal. The previous width is below one half.
    reduced = math.nextafter(width, 0)
    assert window_moments_from_width(anchor, reduced).variance == 0
    assert window_moments_from_width(anchor, width).variance == math.ulp(0.0)


@pytest.mark.parametrize("anchor_multiple", [0, 1, 3])
def test_smallest_width_means_round_toward_mode_and_reflect(anchor_multiple: int) -> None:
    width = math.ulp(0.0)
    a = anchor_multiple * width
    b = a + width
    for right, left in (
        (window_moments(a, b), window_moments(-b, -a)),
        (window_moments_from_width(a, width), window_moments_from_width(-b, width)),
    ):
        assert right.mean == a
        assert left.mean == -a
        assert math.copysign(1, left.mean) == -1


def test_smallest_width_can_leave_negative_anchor_unchanged() -> None:
    a = math.nextafter(-float.fromhex("0x1.0p-1021"), -math.inf)
    width = math.ulp(0.0)
    assert a + width != a  # The rounded upper endpoint lies two subnormals away.
    assert window_moments_from_width(a, width).mean == a


def test_smallest_positive_window_rounds_to_positive_zero() -> None:
    width = math.ulp(0.0)
    assert math.copysign(1, window_moments(-0.0, width).mean) == 1
    assert math.copysign(1, window_moments_from_width(-0.0, width).mean) == 1


@pytest.mark.parametrize(
    "a,b,expected",
    [
        (0.01, math.nextafter(0.01, math.inf), 0.01),
        (0.0, 3 * math.ulp(0.0), math.ulp(0.0)),
        (-math.ulp(0.0), 4 * math.ulp(0.0), math.ulp(0.0)),
    ],
)
def test_tiny_mean_rounds_to_mode_side_of_exact_midpoint(
    a: float, b: float, expected: float
) -> None:
    width = b - a
    assert window_moments(a, b).mean == expected
    assert window_moments(-b, -a).mean == -expected
    assert window_moments_from_width(a, width).mean == expected
    assert window_moments_from_width(-b, width).mean == -expected


def test_explicit_width_can_move_mean_to_other_side_of_adjacent_endpoint_midpoint() -> None:
    a = 0.01
    b = math.nextafter(a, math.inf)
    gap = b - a
    # These exact widths round to the same upper endpoint. Their exact
    # midpoints lie on opposite sides of the rounding threshold by more
    # than the tiny Gaussian displacement.
    smaller, larger = math.nextafter(gap, 0), math.nextafter(gap, math.inf)
    assert a + smaller == a + larger == b
    assert window_moments_from_width(a, smaller).mean == a
    assert window_moments_from_width(a, larger).mean == b


def test_flat_window_over_many_ulps_preserves_midpoint_direction() -> None:
    a = 0.01
    ulp = math.ulp(a)
    b = a + 513 * ulp
    result = window_moments(a, b)
    assert result.mean == a + 256 * ulp
    assert window_moments(-b, -a).mean == -result.mean


def test_tolerance_below_supported_order_and_explicit_override() -> None:
    tolerance = math.ulp(0.0)
    with pytest.raises(ValueError, match="rtol cannot be reached"):
        window_moments(0.0, 1.4, rtol=tolerance)

    explicit = window_moments(0.0, 1.4, rtol=tolerance, order=2)
    assert explicit.order == 2
    assert explicit.variance_quadrature_rel_bound > tolerance


@pytest.mark.parametrize("order", [-1, 0, 1, 2.5, 65, True])
def test_invalid_order(order: int) -> None:
    with pytest.raises(ValueError, match="order"):
        window_moments(0, 1, order=order)


def test_broadcasting_empty_input() -> None:
    result = window_moments(np.empty((0, 2)), 1)

    assert result.order == 2
    assert np.shape(result.variance) == (0, 2)


def test_complex_and_incompatible_shapes_are_rejected() -> None:
    with pytest.raises(ValueError, match="a must be real"):
        window_moments([1j], 1)
    with pytest.raises(ValueError, match="shape mismatch"):
        window_moments(np.zeros(2), np.ones(3))


@pytest.mark.parametrize(
    "complex_object",
    [
        np.array(np.complex128(0.5 + 2j), dtype=object),
        np.array([0.0, np.complex64(0.5 + 2j)], dtype=object),
        np.array(np.complex64(0.5 + 0j), dtype=object),
    ],
)
def test_complex_scalars_in_object_arrays_are_rejected(complex_object: np.ndarray) -> None:
    with pytest.raises(ValueError, match="a must be real"):
        window_moments(complex_object, 1.0)
    with pytest.raises(ValueError, match="width must be real"):
        window_moments_from_width(0.0, complex_object)


def test_complex_zero_dimensional_arrays_in_object_arrays_are_rejected() -> None:
    endpoints = np.empty(1, dtype=object)
    endpoints[0] = np.array(0.5 + 2j)
    with pytest.raises(ValueError, match="b must be real"):
        window_moments(0.0, endpoints)


def test_real_scalars_in_object_arrays_are_accepted() -> None:
    endpoints = np.array([np.float64(0.5), 0.6], dtype=object)
    np.testing.assert_array_equal(
        window_moments(0.0, endpoints).mean, window_moments(0.0, [0.5, 0.6]).mean
    )


def test_masked_entries_are_rejected_before_binary64_conversion() -> None:
    lower = np.ma.array([0.0, 0.2], mask=[True, False])
    with pytest.raises(ValueError, match="masked"):
        window_moments(lower, 0.5)
    with pytest.raises(ValueError, match="masked"):
        window_moments_from_width(0.0, lower)
    with pytest.raises(ValueError, match="masked"):
        window_moments(0.0, np.ma.masked)


def test_masked_parameters_are_rejected() -> None:
    with pytest.raises(ValueError, match="rtol"):
        window_moments(0.0, 0.5, rtol=np.ma.array(1e-12, mask=True))
    with pytest.raises(ValueError, match="order"):
        window_moments(0.0, 0.5, order=np.ma.array(8, mask=True))


def test_arrays_with_false_masks_preserve_their_values() -> None:
    lower = np.ma.array([0.0, 0.2], mask=[False, False])
    np.testing.assert_array_equal(
        window_moments(lower, 0.5).mean, window_moments(lower.data, 0.5).mean
    )


def test_nested_object_arrays_cannot_hide_complex_scalars() -> None:
    boxed = np.empty(1, dtype=object)
    boxed[0] = np.array(np.complex128(0.5 + 2j), dtype=object)
    with pytest.raises(ValueError, match="b must be real"):
        window_moments(0.0, boxed)


def test_nested_array_structures_cannot_hide_masks() -> None:
    boxed = np.empty(1, dtype=object)
    boxed[0] = np.ma.array(0.5, mask=True)
    with pytest.raises(ValueError, match="masked"):
        window_moments(0.0, boxed)
    with pytest.raises(ValueError, match="masked"):
        window_moments(0.0, [np.ma.array([0.5, 0.6], mask=[False, True])])


def test_userlist_validates_nested_masks_before_numpy_conversion() -> None:
    with pytest.raises(ValueError, match="masked"):
        window_moments(0.0, UserList([np.ma.array([0.5, 0.6], mask=[True, False])]))
    unmasked = UserList([np.ma.array([0.5, 0.6], mask=[False, False])])
    np.testing.assert_array_equal(
        window_moments(0.0, unmasked).mean, window_moments(0.0, [[0.5, 0.6]]).mean
    )


@pytest.mark.parametrize("missing", [False, True])
def test_array_protocol_preserves_mask_until_validation(missing: bool) -> None:
    class WrappedEndpoints:
        def __array__(self, dtype=None, copy=None):
            return np.ma.array([0.0, 0.2], dtype=dtype, mask=[missing, False])

    wrapped = WrappedEndpoints()
    if missing:
        with pytest.raises(ValueError, match="masked"):
            window_moments(wrapped, 0.5)
        with pytest.raises(ValueError, match="masked"):
            window_moments(UserList([wrapped]), 0.5)
    else:
        np.testing.assert_array_equal(
            window_moments(wrapped, 0.5).mean, window_moments([0.0, 0.2], 0.5).mean
        )
        np.testing.assert_array_equal(
            window_moments(UserList([wrapped]), 0.5).mean,
            window_moments([[0.0, 0.2]], 0.5).mean,
        )


@pytest.mark.parametrize(
    "temporal",
    [
        np.datetime64("1970-01-02"),
        np.timedelta64(1, "D"),
        np.timedelta64(1, "ns"),
        np.array([np.timedelta64(1, "D")]),
        np.array([np.datetime64("1970-01-02")], dtype=object),
        UserList([np.array(np.timedelta64(1, "ns"), dtype=object)]),
        [date(1970, 1, 2)],
        [timedelta(days=1)],
    ],
)
def test_temporal_values_cannot_become_unitless_endpoints_or_widths(temporal) -> None:
    with pytest.raises(ValueError, match="datetime or timedelta"):
        window_moments(0.0, temporal)
    with pytest.raises(ValueError, match="datetime or timedelta"):
        window_moments_from_width(0.0, temporal)
