"""Stable probability comparisons for windows with a common anchor."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from ._core import _array, _rule, _value, window_moments_from_width


def window_log_mass_ratio_from_width(
    a: npt.ArrayLike,
    numerator_width: npt.ArrayLike,
    denominator_width: npt.ArrayLike,
    *,
    rtol: float = 1e-12,
    order: int | None = None,
) -> float | npt.NDArray[np.float64]:
    """Return log(P(a <= Z <= a + numerator_width) / P(a <= Z <= a + denominator_width)).

    Inputs broadcast and both windows must satisfy the same restrictions as
    :func:`window_moments_from_width`. The common log density at the anchor
    cancels before evaluation. The ratio remains usable when the individual
    log masses cannot be distinguished in binary64 or are both negative
    infinity. A single quadrature order serves both windows. The tolerance
    retains its variance-quadrature meaning.
    """
    anchor, numerator, denominator = np.broadcast_arrays(
        _array(a, "a"),
        _array(numerator_width, "numerator_width"),
        _array(denominator_width, "denominator_width"),
    )
    widths = np.stack((numerator, denominator))
    chosen = window_moments_from_width(anchor, widths, rtol=rtol, order=order).order
    nodes, weights = _rule(chosen)
    with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
        width_delta = numerator - denominator
        fraction = width_delta / denominator
        log_width_ratio = np.where(
            np.abs(fraction) <= 0.5,
            np.log1p(fraction),
            np.log(numerator) - np.log(denominator),
        )
        denominator_exponent = -(anchor * denominator)[..., None] * nodes
        denominator_exponent -= (0.5 * denominator * denominator)[..., None] * nodes**2
        exponent_delta = -(anchor * width_delta)[..., None] * nodes
        exponent_delta -= (width_delta * ((numerator + denominator) * 0.5))[..., None] * nodes**2
        base_weight = weights * np.exp(denominator_exponent)
        change = np.sum(base_weight * np.expm1(exponent_delta), axis=-1)
        normalizer = np.sum(base_weight, axis=-1)
        return _value(np.asarray(log_width_ratio + np.log1p(change / normalizer)))
