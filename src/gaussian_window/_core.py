"""Evaluate Gaussian window moments by positive quadrature in local coordinates."""

import math
import operator
from collections import UserString
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from fractions import Fraction
from functools import lru_cache
from itertools import islice

import numpy as np
import numpy.typing as npt
from numpy.polynomial.legendre import leggauss

_FloatArray = npt.NDArray[np.float64]
_Value = float | _FloatArray
_LOG_2 = math.log(2.0)
_LOG_SQRT_2PI = math.log(2.0 * math.pi) / 2.0
_MAX_ORDER = 64
_F64 = np.finfo(np.float64)
_BOUNDARY_ROUNDOFF = 8.0 * _F64.eps
_ORDER_ROUNDOFF = 128.0 * _F64.eps


@dataclass(frozen=True, slots=True)
class WindowMoments:
    """Standard-normal quantities conditional on a finite window.

    Each numeric field is a float for scalar input or an array with the
    broadcast input shape. ``mean_u`` and ``variance_u`` use the local
    coordinate ``u = (x - a) / width``. ``order`` is the common node count.

    ``variance_quadrature_rel_bound`` is a relative error bound, with either
    the true or the quadrature variance as denominator in exact arithmetic.
    ``variance_quadrature_abs_bound`` is the relative bound multiplied by the
    quadrature variance. The bounds exclude floating-point error and their
    reported values are computed in binary64. Near an adaptive tolerance
    threshold, an exact comparison can limit rounding of the reported bound
    to that verified tolerance. The natural logarithms retain
    both bounds even when their ordinary values underflow to zero. The
    absolute bound can underflow even if variance and the relative bound
    are representable. Near a subnormal rounding boundary, the natural-scale
    variance is refined separately from the local quadrature. ``log_density_drop``
    is the maximum log density
    minus the minimum log density on the window.
    """

    mean: _Value
    mean_u: _Value
    variance: _Value
    variance_u: _Value
    log_variance: _Value
    log_mass: _Value
    order: int
    log_density_drop: _Value
    variance_quadrature_rel_bound: _Value
    variance_quadrature_abs_bound: _Value
    log_variance_quadrature_rel_bound: _Value
    log_variance_quadrature_abs_bound: _Value


@lru_cache(maxsize=_MAX_ORDER - 1)
def _rule(order: int) -> tuple[_FloatArray, _FloatArray]:
    """Return the binary64 Gauss–Legendre nodes and weights on [0, 1]."""
    nodes, weights = leggauss(order)
    unit_nodes = (nodes + 1.0) / 2.0
    unit_weights = weights / 2.0
    unit_nodes.flags.writeable = False
    unit_weights.flags.writeable = False
    return unit_nodes, unit_weights


def _validate_array_contents(value: object, name: str) -> None:
    pending = [value]
    seen: set[int] = set()
    children: Iterable[object]
    while pending:
        candidate = pending.pop()
        if isinstance(candidate, np.ndarray):
            if np.ma.is_masked(candidate):
                raise ValueError(f"{name} must not contain masked values")
            if candidate.dtype.kind in "Mm":
                raise ValueError(f"{name} must not contain datetime or timedelta values")
            if np.iscomplexobj(candidate):
                raise ValueError(f"{name} must be real")
            if candidate.dtype.kind != "O":
                continue
            children = candidate.flat
        elif isinstance(candidate, Sequence) and not isinstance(
            candidate, (str, UserString, bytes, bytearray, memoryview, range)
        ):
            children = islice(candidate, len(candidate))
        else:
            if isinstance(candidate, (date, timedelta, np.datetime64, np.timedelta64)):
                raise ValueError(f"{name} must not contain datetime or timedelta values")  # noqa: TRY004
            if isinstance(candidate, (complex, np.complexfloating)):
                # Complex inputs use the same public error as complex arrays.
                raise ValueError(f"{name} must be real")  # noqa: TRY004
            if (
                id(candidate) not in seen
                and not isinstance(candidate, np.generic)
                and hasattr(candidate, "__array__")
            ):
                seen.add(id(candidate))
                try:
                    pending.append(np.asanyarray(candidate))
                except (TypeError, ValueError, OverflowError) as exc:
                    raise ValueError(
                        f"{name} must be convertible to a real binary64 array"
                    ) from exc
            continue
        if id(candidate) not in seen:
            seen.add(id(candidate))
            pending.extend(children)


def _array(value: npt.ArrayLike, name: str) -> _FloatArray:
    # NumPy can silently discard masks while coercing nested sequences.
    if isinstance(value, (Sequence, np.ma.MaskedArray)):
        _validate_array_contents(value, name)
    message = f"{name} must be convertible to a real binary64 array"
    try:
        array = np.asanyarray(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(message) from exc
    _validate_array_contents(array, name)
    try:
        return np.asarray(array, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(message) from exc


def _value(array: _FloatArray) -> _Value:
    return float(array) if array.ndim == 0 else array


def _exact_density_drop(a: float, second: float, from_width: bool) -> Fraction:
    lower = Fraction(a)
    upper = lower + Fraction(second) if from_width else Fraction(second)
    mode = max(lower, min(upper, Fraction(0)))
    return (max(lower * lower, upper * upper) - mode * mode) / 2


def _check_density_drop(
    drop: _FloatArray, a: _FloatArray, second: _FloatArray, from_width: bool
) -> _FloatArray:
    message = "Each window must have a log-density drop no greater than 1"
    if np.any(~np.isfinite(drop) | (drop > 1.0 + _BOUNDARY_ROUNDOFF)):
        raise ValueError(message)

    # Resolve cases near the domain boundary on the actual binary64 input,
    # including the unrounded upper endpoint in the width interface.
    boundary = np.flatnonzero(np.abs(drop - 1.0) <= _BOUNDARY_ROUNDOFF)
    if boundary.size:
        drop = np.array(drop, copy=True)
        for index in boundary:
            exact = _exact_density_drop(float(a.flat[index]), float(second.flat[index]), from_width)
            if exact > 1:
                raise ValueError(message)
            drop.flat[index] = float(exact)
    return drop


def _log_relative_bound(drop: _Value, log_drop: _Value, order: int) -> _FloatArray:
    power = order - 1
    log_delta = _LOG_2 + drop + power * (log_drop - _LOG_2) - math.lgamma(power + 1)
    return log_delta + np.logaddexp(_LOG_2, log_delta)


def _exact_bound_fits(drop: Fraction, order: int, tolerance: Fraction) -> bool:
    """Compare the analytical bound with a rational enclosure of exp(drop)."""
    power = order - 1
    base = 2 * (drop / 2) ** power / math.factorial(power)
    partial = term = Fraction(1)
    for index in range(1, 129):
        lower_delta = base * partial
        if lower_delta * (2 + lower_delta) > tolerance:
            return False
        term *= drop / index
        # After the first omitted term, successive ratios are at most d/(index+1).
        upper_delta = base * (partial + term / (1 - drop / (index + 1)))
        if upper_delta * (2 + upper_delta) <= tolerance:
            return True
        partial += term
    return False  # An unresolved comparison cannot certify that this order fits.


def _exact_maximum_drop(
    a: _FloatArray, second: _FloatArray, drops: _FloatArray, maximum: float, from_width: bool
) -> Fraction:
    # The rounded drop uses a short sequence of nonnegative products and
    # sums. Allow for roundoff on both a candidate and the largest estimate,
    # including absolute error from subnormal operations. Keep all ties.
    radius = 64.0 * _F64.eps * maximum + 32.0 * _F64.smallest_subnormal
    possible = np.flatnonzero(drops >= maximum - radius)
    pairs = {(float(a.flat[i]), float(second.flat[i])) for i in possible}
    return max(_exact_density_drop(left, right, from_width) for left, right in pairs)


def _select_order(
    drop: _FloatArray,
    log_drop: _FloatArray,
    rtol: float,
    order: int | None,
    a: _FloatArray,
    second: _FloatArray,
    from_width: bool,
) -> tuple[int, bool]:
    message = "rtol must be a real scalar in (0, 1]"
    if np.ma.is_masked(rtol):
        raise ValueError(message)
    try:
        tolerance = np.asanyarray(rtol)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(message) from exc
    if tolerance.ndim != 0 or tolerance.dtype.kind not in "fiu" or np.ma.is_masked(tolerance):
        raise ValueError(message)
    tolerance_f64 = float(tolerance)
    if not 0.0 < tolerance_f64 <= 1.0:
        raise ValueError(message)
    if order is not None:
        if np.ma.is_masked(order):
            raise ValueError(f"order must be an integer from 2 to {_MAX_ORDER}")
        try:
            chosen = operator.index(order)
        except TypeError as exc:
            raise ValueError(f"order must be an integer from 2 to {_MAX_ORDER}") from exc
        if isinstance(order, (bool, np.bool_)) or not 2 <= chosen <= _MAX_ORDER:
            raise ValueError(f"order must be an integer from 2 to {_MAX_ORDER}")
        return chosen, False

    log_target = math.log(tolerance_f64)
    max_drop = float(np.max(drop, initial=0))
    max_log_drop = float(np.max(log_drop, initial=-math.inf))
    if drop.size == 0:
        return 2, False
    exact_drop = None
    for chosen in range(2, _MAX_ORDER + 1):
        estimate = float(_log_relative_bound(max_drop, max_log_drop, chosen))
        guard = _ORDER_ROUNDOFF * (1 + abs(estimate) + abs(log_target))
        if estimate < log_target - guard:
            return chosen, False
        if estimate <= log_target + guard:
            if exact_drop is None:
                exact_drop = _exact_maximum_drop(a, second, drop, max_drop, from_width)
            if _exact_bound_fits(exact_drop, chosen, Fraction(tolerance_f64)):
                return chosen, True
    raise ValueError(f"rtol cannot be reached with at most {_MAX_ORDER} nodes")


def _crossing_mean(
    twice_midpoint: _FloatArray,
    width: _FloatArray,
    nodes: _FloatArray,
    weight: _FloatArray,
    normalizer: _FloatArray,
) -> _FloatArray:
    # A symmetric quadrature pair at m ± d has weighted mean
    # m - d*tanh(m*d). Factor m before summing the pairs to retain the
    # asymmetric part even if the normalized mean rounds to one half.
    distance = width[..., None] * (nodes - 0.5)
    tilt = (0.5 * twice_midpoint[..., None]) * distance
    tanhc = np.divide(np.tanh(tilt), tilt, out=np.ones_like(tilt), where=tilt != 0)
    coefficient = np.sum(weight * (1.0 - distance**2 * tanhc), axis=-1) / normalizer
    return twice_midpoint * (0.5 * coefficient)


def _restore_midpoint_mean(
    anchor: float, second: float, displacement_u: float, from_width: bool
) -> float:
    lower = Fraction(anchor)
    width = Fraction(second) if from_width else Fraction(second) - lower
    midpoint = lower + width / 2
    displacement = width * Fraction(displacement_u)
    shifted = midpoint + displacement if midpoint < 0 else midpoint - displacement
    nearest = float(shifted)
    if not displacement and midpoint:
        # A vanished tilt still shifts the mean toward zero. Choose that
        # side when the unshifted exact midpoint is itself a rounding tie.
        toward_zero = math.nextafter(nearest, 0.0)
        if 2 * midpoint == Fraction(nearest) + Fraction(toward_zero):
            return toward_zero
    return nearest


def _trunc_div(numerator: int, denominator: int) -> int:
    quotient = abs(numerator) // denominator
    return -quotient if numerator < 0 else quotient


def _refine_subnormal_variance(anchor: float, width: float) -> float:
    # At subnormal variance scales the quadratic exponent is below the
    # 160-bit working resolution. Integrate the linear tilt's Taylor series
    # on [0,1] before rounding the result to the subnormal grid.
    scale = 1 << 160
    exact_width = Fraction(width)
    tilt = int(Fraction(anchor) * exact_width * scale)
    mass = first = second = 0
    term = scale
    for index in range(64):
        mass += _trunc_div(term, index + 1)
        first += _trunc_div(term, index + 2)
        second += _trunc_div(term, index + 3)
        term = _trunc_div(-tilt * term, scale * (index + 1))
        if term == 0:
            break
    local_variance = Fraction(mass * second - first**2, mass**2)
    return float(exact_width**2 * local_variance)


def _natural_variance(a: _FloatArray, width: _FloatArray, local: _FloatArray) -> _FloatArray:
    variance = np.asarray(width * (width * local))
    small = np.flatnonzero((variance <= _F64.tiny) & (width < 2.0**-500))
    if small.size:
        scaled_width = np.ldexp(width.flat[small], 537)
        units = scaled_width * (scaled_width * local.flat[small])
        near_half = abs(units - np.floor(units) - 0.5) <= 64.0 * _F64.eps * np.maximum(1, units)
        for i in small[near_half]:
            variance.flat[i] = _refine_subnormal_variance(float(a.flat[i]), float(width.flat[i]))
    return variance


def _evaluate(
    a: _FloatArray, second: _FloatArray, *, from_width: bool, rtol: float, order: int | None
) -> WindowMoments:
    if from_width:
        if np.any(~np.isfinite(a) | ~np.isfinite(second) | (second <= 0.0)):
            raise ValueError("Require a finite anchor and a finite positive width")
        b = a + second
        width = second
    else:
        b = second
        if np.any(~np.isfinite(a) | ~np.isfinite(b) | (a >= b)):
            raise ValueError("Require finite endpoints with a < b")
        width = b - a

    left_tail = b <= 0.0
    crosses_mode = (a < 0.0) & (b > 0.0)
    mode = np.where(a >= 0.0, a, np.minimum(b, 0.0))
    radius = np.maximum(np.abs(a), np.abs(b))
    linear = width * np.abs(mode)
    quadratic = width * (0.5 * width)
    drop = np.where(crosses_mode, radius * (0.5 * radius), linear + quadratic)
    drop = _check_density_drop(drop, a, second, from_width)

    log_width = np.log(width)
    log_drop = np.log(drop)
    if np.any(drop < _F64.tiny):
        # The drop can underflow without the log of the bound underflowing.
        fallback = np.where(
            crosses_mode,
            2.0 * np.log(radius) - _LOG_2,
            log_width + np.logaddexp(np.log(np.abs(mode)), log_width - _LOG_2),
        )
        log_drop = np.where(drop < _F64.tiny, fallback, log_drop)
    chosen, verified_tolerance = _select_order(drop, log_drop, rtol, order, a, second, from_width)
    nodes, weights = _rule(chosen)

    # For one-sided windows, use h*|mode| before multiplying by a node.
    # This preserves the density tilt when h*node would be subnormal.
    distance = np.where(left_tail[..., None], 1.0 - nodes, nodes) if np.any(left_tail) else nodes
    exponent = distance * (linear[..., None] + distance * quadratic[..., None])
    if np.any(crosses_mode):
        position = (1.0 - nodes) * a[..., None] + nodes * b[..., None]
        exponent = np.where(crosses_mode[..., None], (0.5 * position) * position, exponent)
    weight = weights * np.exp(-exponent)
    normalizer = np.sum(weight, axis=-1)
    mean_u = np.sum(weight * nodes, axis=-1) / normalizer
    symmetric = (width == -2.0 * a) if from_width else (a == -b)
    mean_u = np.where(symmetric, 0.5, mean_u)
    mean = np.asarray(a + width * mean_u)
    crossing = crosses_mode & ~symmetric
    if np.any(crossing):
        lower, length = a[crossing], width[crossing]
        twice_midpoint = length + 2.0 * lower if from_width else lower + b[crossing]
        mean[crossing] = _crossing_mean(
            twice_midpoint, length, nodes, weight[crossing], normalizer[crossing]
        )
    # Restore from an exact midpoint when a width spans only a few floats
    # or the conditional local mean can round to one half. Widths wholly
    # inside the anchor's rounding cell already round correctly to it.
    narrow = (~symmetric) & (width >= 0.25 * _F64.eps * np.abs(a))
    narrow &= (width <= 8 * _F64.eps * radius) | (drop <= 8 * _F64.eps)
    if np.any(narrow):
        lower, length, upper = a[narrow], width[narrow], b[narrow]
        twice_midpoint = length + 2.0 * lower if from_width else lower + upper
        # For a node pair at m ± h*t, its local displacement from the
        # midpoint has magnitude t*tanh(|m|*h*t), even when u rounds to 1/2.
        slope = np.where(
            crosses_mode[narrow], (0.5 * np.abs(twice_midpoint)) * length, drop[narrow]
        )
        offset = nodes - 0.5
        shift = np.sum(weight[narrow] * (offset * np.tanh(slope[:, None] * offset)), axis=-1)
        mean[narrow] = [
            _restore_midpoint_mean(float(left), float(right), float(delta), from_width)
            for left, right, delta in zip(
                lower, second[narrow], shift / normalizer[narrow], strict=True
            )
        ]
    centered = nodes - mean_u[..., None]
    variance_u = np.sum(weight * centered**2, axis=-1) / normalizer

    log_variance = 2.0 * log_width + np.log(variance_u)
    log_rel_bound = _log_relative_bound(drop, log_drop, chosen)
    if verified_tolerance:
        # Here the exact analytical bound is at most rtol, even if evaluating
        # its binary64 approximation would round to a larger value.
        log_rel_bound = np.minimum(log_rel_bound, math.log(float(rtol)))
    rel_bound = np.exp(log_rel_bound)
    if verified_tolerance:
        rel_bound = np.minimum(rel_bound, float(rtol))
    log_abs_bound = log_variance + log_rel_bound
    log_mass_offset = log_width + np.log(normalizer) - _LOG_SQRT_2PI
    if from_width and np.any(left_tail):
        # In a negative one-sided window the mode is at the unrounded upper
        # endpoint. Use the exact lower anchor and add the small density drop
        # to the offset instead of squaring a rounded upper endpoint.
        mode = np.where(left_tail, a, mode)
        log_mass_offset += np.where(left_tail, drop, 0.0)
    return WindowMoments(
        mean=_value(np.where(symmetric, 0.0, mean)),
        mean_u=_value(mean_u),
        variance=_value(_natural_variance(a, width, variance_u)),
        variance_u=_value(variance_u),
        log_variance=_value(log_variance),
        log_mass=_value(-(0.5 * mode) * mode + log_mass_offset),
        order=chosen,
        log_density_drop=_value(drop),
        variance_quadrature_rel_bound=_value(rel_bound),
        variance_quadrature_abs_bound=_value(np.exp(log_abs_bound)),
        log_variance_quadrature_rel_bound=_value(log_rel_bound),
        log_variance_quadrature_abs_bound=_value(log_abs_bound),
    )


def window_moments(
    a: npt.ArrayLike, b: npt.ArrayLike, *, rtol: float = 1e-12, order: int | None = None
) -> WindowMoments:
    """Return conditional moments and log mass for ``a <= Z <= b``.

    ``Z`` is standard normal. Inputs broadcast as binary64 and must satisfy
    finite ``a < b`` and a log-density drop of at most one. The whole call
    raises ``ValueError`` when a window is outside the domain. A zero-width
    pair produced by input rounding can be supplied through
    :func:`window_moments_from_width` if the original positive width is known.

    ``rtol`` is the requested relative quadrature-error limit for variance.
    It must be in ``(0, 1]``. The default algorithm uses the smallest common
    order from 2 to 64 that meets the requested quadrature limit. Set ``order``
    to an integer in that range to override automatic selection. The returned
    bounds describe exact arithmetic, with no floating-point certification.

    Log mass is a natural logarithm. If its magnitude exceeds the binary64
    range, it is ``-inf``. If variance underflows, use ``log_variance`` or
    ``variance_u``. The ordinary conditional mean can round to an endpoint
    when no interior number can represent it. ``mean_u`` retains its position
    inside the window. Original-scale restoration can retain the small
    displacement from the midpoint even when ``mean_u`` rounds to one half.
    """
    lower, upper = np.broadcast_arrays(_array(a, "a"), _array(b, "b"))
    with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
        return _evaluate(lower, upper, from_width=False, rtol=rtol, order=order)


def window_moments_from_width(
    a: npt.ArrayLike, width: npt.ArrayLike, *, rtol: float = 1e-12, order: int | None = None
) -> WindowMoments:
    """Evaluate a window from a lower endpoint and its positive width.

    ``a`` and ``width`` are converted to binary64 independently and treated
    as the inputs defining the mathematical interval ``[a, a + width]``.
    This preserves a valid interval even when computing ``a + width`` as a
    binary64 endpoint would round back to ``a``. The supported density range,
    broadcasting, relative tolerance and output semantics are the same as in
    :func:`window_moments`.
    """
    lower, length = np.broadcast_arrays(_array(a, "a"), _array(width, "width"))
    with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
        return _evaluate(lower, length, from_width=True, rtol=rtol, order=order)
