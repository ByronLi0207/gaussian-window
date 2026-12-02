import math

import numpy as np
import pytest

import gaussian_window as gw


@pytest.mark.parametrize(
    ("anchor", "high", "low", "expected"),
    [
        (1e8, 1.1e-9, 1e-9, 0.090397663693992651),
        (-1e8, 1.1e-9, 1e-9, 0.100397663693992637),
    ],
)
def test_log_mass_ratio_survives_loss_in_individual_logs(anchor, high, low, expected):
    # Independent local quadrature on the exact binary64 inputs at 85 decimal digits.
    full_difference = (
        gw.window_moments_from_width(anchor, high).log_mass
        - gw.window_moments_from_width(anchor, low).log_mass
    )
    assert abs(full_difference - expected) > 0.05
    stable = gw.window_log_mass_ratio_from_width(anchor, high, low)
    assert stable == pytest.approx(expected, rel=3e-15)
    assert gw.window_log_mass_ratio_from_width(anchor, low, high) == pytest.approx(
        -stable, rel=3e-15
    )


def test_mass_ratio_preserves_adjacent_widths_and_broadcasts():
    width = 2.0**-500
    next_width = math.nextafter(width, math.inf)
    result = gw.window_log_mass_ratio_from_width([0.0, 0.0], [next_width, width], width)
    np.testing.assert_array_equal(result, [math.log1p(2.0**-52), 0.0])


def test_mass_ratio_remains_finite_when_both_absolute_logs_overflow():
    anchor, width = 1e160, 1e-161
    assert gw.window_moments_from_width(anchor, width).log_mass == -math.inf
    ratio = gw.window_log_mass_ratio_from_width(anchor, 1.1 * width, width)
    leading_law = math.log(math.expm1(-anchor * (1.1 * width)) / math.expm1(-anchor * width))
    assert ratio == pytest.approx(leading_law, rel=3e-15)


def test_mass_ratio_checks_both_windows_against_the_domain():
    with pytest.raises(ValueError, match="log-density drop"):
        gw.window_log_mass_ratio_from_width(40.0, 1e-6, 1.0)
    with pytest.raises(ValueError, match="positive width"):
        gw.window_log_mass_ratio_from_width(40.0, 0.0, 1e-6)
