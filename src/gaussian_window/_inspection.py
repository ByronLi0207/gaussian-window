"""Normal model calculations in measurement units for the CSV command."""

import math
from sys import float_info

import numpy as np

from ._core import _LOG_SQRT_2PI, _FloatArray, _rule, window_moments, window_moments_from_width


class _StandardizedEndpointError(ValueError):
    def __init__(self, column: str) -> None:
        super().__init__("standardized endpoint is out of range")
        self.column = column


def _scaled_difference(high: float, low: float, scale: float) -> float:
    difference = high - low
    if math.isinf(difference):
        return high / scale - low / scale
    return difference / scale


def _width_times(lower: float, upper: float, factor: float) -> float:
    width = upper - lower
    if math.isinf(width):
        return upper * factor - lower * factor
    return width * factor


def _restore_small_tilt_mean(
    mean: float, lower: float, upper: float, loc: float, scale: float, deviation: float
) -> float:
    if lower < 0.0 < upper and math.isfinite(lower) and math.isfinite(upper):
        midpoint = 0.5 * (lower + upper)
        half_width = 0.5 * upper - 0.5 * lower
        gap = _scaled_difference(loc, midpoint, scale)
        if abs(gap * (half_width / scale)) <= 1e-8:
            # About the measurement midpoint, the first-order mean shift is
            # (loc - midpoint) * variance / scale**2. The relative correction
            # is quadratic in the tilt, below working precision here.
            return midpoint + (gap * deviation) * (deviation / scale)
    return mean


def _flat_window(
    lower: float, upper: float, loc: float, scale: float, near: float
) -> tuple[float, float, float]:
    # A subnormal standardized width loses relative precision. Work with
    # the measurement width and separate logarithms. At this scale any
    # significant tilt requires a tail with an unrepresentable log mass
    # and a measurement width whose variance underflows.
    width = upper - lower
    deviation = width / math.sqrt(12.0)
    log_density = -(0.5 * near) * near - _LOG_SQRT_2PI
    mean = _restore_small_tilt_mean(lower + 0.5 * width, lower, upper, loc, scale, deviation)
    return mean, deviation * deviation, log_density + math.log(width) - math.log(scale)


def _quadrature(length: float, linear: float, quadratic: float) -> tuple[_FloatArray, _FloatArray]:
    # In these coordinates the omitted density is bounded by exp(-t)
    # beyond 64. Split the retained range so nodes resolve the mode.
    length = min(length, 64.0)
    panels = max(1, math.ceil(length / 2.0))
    nodes, weights = _rule(16)
    step = length / panels
    points = (np.arange(panels)[:, None] + nodes) * step
    weighted = (step * weights) * np.exp(-points * (linear + quadratic * points))
    return points.ravel(), weighted.ravel()


def _wide_crossing(
    left: float, right: float, lower: float, upper: float, loc: float, scale: float
) -> tuple[float, float, float]:
    negative, negative_weights = _quadrature(left, 0.0, 0.5)
    positive, positive_weights = _quadrature(right, 0.0, 0.5)
    points = np.concatenate((-negative, positive))
    weights = np.concatenate((negative_weights, positive_weights))
    mass = float(weights.sum())
    near, far = sorted((left, right))
    center = 0.0
    if near != far:
        # The first moment is a difference of boundary densities. Form
        # that difference before rounding two nearly equal densities.
        distance = far - near
        drop = distance * (near + 0.5 * distance)
        first = math.exp(-(0.5 * near) * near) * -math.expm1(-drop)
        center = math.copysign(first / mass, right - left)
    deviation = scale * math.sqrt(float(np.dot(weights, (points - center) ** 2)) / mass)
    removed = 0.5 * (math.erfc(left / math.sqrt(2)) + math.erfc(right / math.sqrt(2)))
    log_mass = math.log1p(-removed)
    mean = _restore_small_tilt_mean(loc + scale * center, lower, upper, loc, scale, deviation)
    return mean, deviation * deviation, log_mass


def _wide_tail(near: float, width: float) -> tuple[float, float, float]:
    # Reflect left tails and integrate away from the closest endpoint in
    # units of 1/max(1, near) standard deviations.
    factor = 1.0 / max(1.0, near)
    points, weights = _quadrature(width / factor, min(near, 1.0), 0.5 * factor * factor)
    mass = float(weights.sum())
    center = float(np.dot(weights, points)) / mass
    variance = float(np.dot(weights, (points - center) ** 2)) / mass
    log_mass = -(0.5 * near) * near + (math.log(factor) + math.log(mass) - _LOG_SQRT_2PI)
    return factor * center, factor * math.sqrt(variance), log_mass


def _tail_ppm(distance: float) -> float:
    if distance >= 37.0 and math.isfinite(distance):
        # Apply the scale in log space before the unscaled tail loses precision.
        _, _, log_tail = _wide_tail(distance, math.inf)
        return math.exp(log_tail + math.log(1_000_000))
    return 500_000 * math.erfc(distance / math.sqrt(2))


def inspection_quality(
    lower: float, upper: float, loc: float, scale: float, log_mass: float
) -> tuple[float, float, float]:
    """Return in-spec percent and the two out-of-spec rates in parts per million."""
    if log_mass < math.log(float_info.min):
        yield_pct = math.exp(log_mass + math.log(100))
    else:
        yield_pct = 100 * math.exp(log_mass)
    below = 0.0 if lower == -math.inf else _tail_ppm(_scaled_difference(loc, lower, scale))
    above = 0.0 if upper == math.inf else _tail_ppm(_scaled_difference(upper, loc, scale))
    return yield_pct, below, above


def inspection_moments(
    lower: float, upper: float, loc: float, scale: float
) -> tuple[float, float, float]:
    """Return conditional mean, variance and log mass for validated CSV inputs."""
    if lower == -math.inf and upper == math.inf:
        return loc, scale * scale, 0.0

    if lower < loc < upper:
        left = _scaled_difference(loc, lower, scale)
        right = _scaled_difference(upper, loc, scale)
        if left + right < float_info.min:
            return _flat_window(lower, upper, loc, scale, 0.0)
        if max(left, right) < 1.5:
            try:
                result = window_moments(-left, right)
            except ValueError:
                pass  # The public kernel enforces its exact narrow-domain boundary.
            else:
                deviation = _width_times(lower, upper, math.sqrt(float(result.variance_u)))
                mean = _restore_small_tilt_mean(
                    loc + scale * float(result.mean), lower, upper, loc, scale, deviation
                )
                return mean, deviation * deviation, float(result.log_mass)
        return _wide_crossing(left, right, lower, upper, loc, scale)

    reflected = upper <= loc
    anchor = upper if reflected else lower
    sign = -1.0 if reflected else 1.0
    near = (
        _scaled_difference(loc, upper, scale)
        if reflected
        else _scaled_difference(lower, loc, scale)
    )
    if not math.isfinite(near):
        column = "upper" if reflected else "lower"
        raise _StandardizedEndpointError(column)
    width = _scaled_difference(upper, lower, scale)
    if width < float_info.min:
        return _flat_window(lower, upper, loc, scale, near)
    if width * (near + 0.5 * width) <= 1.0:
        try:
            result = window_moments_from_width(near, width)
        except ValueError:
            pass
        else:
            offset = _width_times(lower, upper, float(result.mean_u))
            deviation = _width_times(lower, upper, math.sqrt(float(result.variance_u)))
            mean = _restore_small_tilt_mean(
                anchor + sign * offset, lower, upper, loc, scale, deviation
            )
            return mean, deviation * deviation, float(result.log_mass)
    center, deviation, log_mass = _wide_tail(near, width)
    deviation *= scale
    return anchor + sign * (scale * center), deviation * deviation, log_mass
