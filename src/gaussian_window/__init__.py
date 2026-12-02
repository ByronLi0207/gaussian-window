"""Stable probability mass and moments of narrow standard-normal windows."""

from ._core import WindowMoments, window_moments, window_moments_from_width
from ._mass import window_log_mass_ratio_from_width

__all__ = [
    "WindowMoments",
    "window_log_mass_ratio_from_width",
    "window_moments",
    "window_moments_from_width",
]
