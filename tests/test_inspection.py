import math

import pytest

from gaussian_window._inspection import inspection_moments


@pytest.mark.parametrize(
    ("limits", "loc", "scale", "expected"),
    [
        pytest.param((-1, 1), 1e-20, 1, 2.91125094772793e-21, id="narrow"),
        pytest.param((-2, 2), -1e-20, 1, -7.73741303549923e-21, id="wide"),
        pytest.param((-1, 1), 0.5, 1e12, 1.66666666666667e-25, id="almost-flat"),
        pytest.param((-1, 1), 10, 1e12, 3.33333333333333e-24, id="one-sided-in-normal-units"),
        pytest.param((-1, 1), 1e308, 1e308, 3.33333333333333e-309, id="subnormal-mean"),
    ],
)
def test_inspection_mean_preserves_small_tilt_in_measurement_units(limits, loc, scale, expected):
    # To first order in loc, a symmetric window has mean loc * Var(X | window)/scale**2.
    # The two almost flat densities have conditional variance 1/3 to this precision.
    mean, _, _ = inspection_moments(*limits, loc, scale)

    assert mean == pytest.approx(expected, rel=3e-13, abs=0)


@pytest.mark.parametrize(("lower", "expected_variance"), [(0.0, 8.35e-322), (-1e-160, 3.335e-321)])
def test_inspection_log_mass_survives_subnormal_standardized_width(lower, expected_variance):
    upper = 1e-160
    scale = 1e163
    _, variance, log_mass = inspection_moments(lower, upper, 0.0, scale)

    expected = math.log(upper - lower) - math.log(scale) - 0.5 * math.log(2 * math.pi)
    assert log_mass == pytest.approx(expected, rel=0, abs=2e-13)
    assert variance == expected_variance
