"""Shared style and layout for the validation figures."""

import os
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

COLORS = {
    "ink": "#2a2a2a",       # headline and labels
    "dek": "#565656",       # description line
    "muted": "#818181",     # notes, source, axis text
    "grid": "#d9d9d9",
    "main": "#006699",      # the one data colour
    "contrast": "#c0504d",  # a value to single out (use sparingly)
}

# Fonts are registered from explicit files so that bold and italic faces resolve
# the same way on every matplotlib version. Arial and Georgia ship with macOS and
# Windows; on other systems the metric-compatible Liberation faces or DejaVu are used.
_FONT_DIRS = ["/System/Library/Fonts/Supplemental", "/Library/Fonts", "C:/Windows/Fonts",
              "/usr/share/fonts/truetype/liberation", "/usr/share/fonts/truetype/msttcorefonts"]
_FONT_FILES = ["Arial.ttf", "Arial Bold.ttf", "Arial Italic.ttf", "Georgia.ttf", "Georgia Italic.ttf",
               "arial.ttf", "arialbd.ttf", "georgia.ttf", "georgiai.ttf",
               "LiberationSans-Regular.ttf", "LiberationSans-Bold.ttf", "LiberationSerif-Italic.ttf"]
for _d in _FONT_DIRS:
    for _f in _FONT_FILES:
        _p = os.path.join(_d, _f)
        if os.path.exists(_p):
            try:
                font_manager.fontManager.addfont(_p)
            except Exception:
                pass


def _first_available(names):
    have = {f.name for f in font_manager.fontManager.ttflist}
    for n in names:
        if n in have:
            return n
    return names[-1]


SANS = _first_available(["Arial", "Liberation Sans", "DejaVu Sans"])
SERIF = _first_available(["Georgia", "Liberation Serif", "DejaVu Serif"])


def style_axes(ax, u=1.0, grid_axis="x"):
    """Plain axes: no box, light dotted grid on one axis, small grey tick labels."""
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0, labelsize=9.5 * u, colors=COLORS["muted"])
    for lab in ax.get_xticklabels() + ax.get_yticklabels():
        lab.set_family(SANS)
    ax.set_axisbelow(True)
    ax.grid(False)
    if grid_axis:
        ax.grid(axis=grid_axis, color=COLORS["grid"], lw=0.7 * u, linestyle=(0, (2, 2)))
    ax.set_facecolor("white")


def new_figure(
    title,
    subtitle,
    width_px=1600,
    height_px=1200,
    dpi=200,
    title_chars=46,
    subtitle_chars=78,
    plot_bottom=0.24,
):
    """Create the page and return (fig, ax). Sizes scale with the width."""
    fig = plt.figure(figsize=(width_px / dpi, height_px / dpi), dpi=dpi, facecolor="white")
    u = width_px / 1600.0  # scale unit
    left, right = 0.07, 0.93
    title_lines = textwrap.wrap(title, title_chars, break_long_words=False)
    sub_lines = textwrap.wrap(subtitle, subtitle_chars, break_on_hyphens=False)
    if len(title_lines) > 3 or len(sub_lines) > 2:
        raise ValueError("The figure title or subtitle needs a shorter line break")
    y = 0.925
    t_size, s_size = 17.5 * u, 11.0 * u

    def line_height(points):
        return points * 1.22 / 72 * dpi / height_px

    for ln in title_lines:
        fig.text(
            left,
            y,
            ln,
            fontsize=t_size,
            fontweight="bold",
            color=COLORS["ink"],
            family=SANS,
            va="top",
            ha="left",
        )
        y -= line_height(t_size)
    y -= 0.012
    for ln in sub_lines:
        fig.text(
            left,
            y,
            ln,
            fontsize=s_size,
            style="italic",
            color=COLORS["dek"],
            family=SERIF,
            va="top",
            ha="left",
        )
        y -= line_height(s_size)
    top = y - 0.03
    ax = fig.add_axes([left + 0.02, plot_bottom, right - left - 0.03, top - plot_bottom])
    fig._layout = {"left": left, "right": right, "u": u, "ax": ax, "w": width_px}
    style_axes(ax, u)
    return fig, ax


def finish(fig, note, source, credit, path, *, footer_size=10.4):
    """Add the optional note, source and credit lines, then save."""
    L = fig._layout
    u = L["u"]
    # keep long category labels inside the left margin
    fig.canvas.draw()
    ax = L["ax"]
    box = ax.get_tightbbox(fig.canvas.get_renderer())
    overflow = (L["left"] * L["w"] - box.x0) / L["w"]
    if overflow > 0:
        pos = ax.get_position()
        ax.set_position([pos.x0 + overflow, pos.y0, pos.width - overflow, pos.height])
    note_lines = note.splitlines() if note else []
    line_fraction = footer_size * u / (72 * fig.get_figheight())
    footer_step = max(0.026, 1.2 * line_fraction)
    source_top = max(0.092, 0.052 + 1.25 * line_fraction)
    y = source_top + footer_step * len(note_lines)
    for index, line in enumerate(note_lines):
        fig.text(
            L["left"],
            y,
            ("Note: " if index == 0 else "") + line,
            fontsize=footer_size * u,
            color=COLORS["dek"],
            family=SANS,
            va="top",
        )
        y -= footer_step
    if source:
        fig.text(
            L["left"],
            y,
            "Source: " + source,
            fontsize=footer_size * u,
            color=COLORS["dek"],
            family=SANS,
            va="top",
        )
    if credit:
        fig.text(
            L["left"],
            0.052,
            credit,
            fontsize=8.8 * u,
            fontweight="bold",
            color=COLORS["ink"],
            family=SANS,
            va="top",
        )
    fig.savefig(path, dpi=fig.dpi, facecolor="white")
    plt.close(fig)
