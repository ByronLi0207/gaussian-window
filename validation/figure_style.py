"""Editorial figure layout for README lead figures and portfolio covers.

The layout follows the chart conventions used by survey and data-journalism
publishers: a white page, a headline that states the finding, a one-line
description of what is measured, the chart itself with direct labels, and a
source line. There is no decoration: no gradients, cards, shadows or badges.

Usage
-----
    from figure_style import new_figure, finish, style_axes, COLORS

    fig, ax = new_figure(
        title="Checking 20 times raised false positives from 4.3% to 19.4%",
        subtitle="% of 4,000 replays with no true effect that were declared significant",
    )
    ...draw on ax with matplotlib...
    finish(fig, note="Nominal level 5%.", source="deliverables/sample-results.json",
           credit="ByronLi0207/experiment-workbench", path="cover.png")

Python 3.9 compatible. Requires matplotlib only.
"""

import os
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

# Colors from the visual reference set.
COLORS = {
    "ink": "#2a2a2a",  # headline and labels
    "dek": "#565656",  # description line
    "muted": "#818181",  # notes, source, axis text
    "grid": "#d9d9d9",
    "main": "#006699",  # the one data colour
    "second": "#949d48",  # a second category, only if the data has one
    "contrast": "#c0504d",  # a value to single out (use sparingly)
    "neutral": "#b3b3b3",  # context series
}

# Fonts are registered from explicit files so that bold and italic faces resolve
# the same way on every matplotlib version. Arial and Georgia ship with macOS and
# Windows; on other systems the metric-compatible Liberation faces or DejaVu are used.
_FONT_DIRS = [
    "/System/Library/Fonts/Supplemental",
    "/Library/Fonts",
    "C:/Windows/Fonts",
    "/usr/share/fonts/truetype/liberation",
    "/usr/share/fonts/truetype/liberation2",
    "/usr/share/fonts/truetype/msttcorefonts",
]
_FONT_FILES = [
    "Arial.ttf",
    "Arial Bold.ttf",
    "Arial Italic.ttf",
    "Georgia.ttf",
    "Georgia Italic.ttf",
    "arial.ttf",
    "arialbd.ttf",
    "georgia.ttf",
    "georgiai.ttf",
    "LiberationSans-Regular.ttf",
    "LiberationSans-Bold.ttf",
    "LiberationSerif-Italic.ttf",
]
for _d in _FONT_DIRS:
    for _f in _FONT_FILES:
        _p = os.path.join(_d, _f)
        if os.path.exists(_p):
            try:
                font_manager.fontManager.addfont(_p)
            except (OSError, RuntimeError):
                # An installed face can be unreadable. Keep the available fallback.
                continue


def _first_available(names):
    have = {f.name for f in font_manager.fontManager.ttflist}
    for n in names:
        if n in have:
            return n
    return names[-1]


SANS = _first_available(["Arial", "Liberation Sans", "DejaVu Sans"])
SERIF = _first_available(["Georgia", "Liberation Serif", "DejaVu Serif"])


def new_figure(
    title,
    subtitle,
    width_px=1600,
    height_px=1200,
    dpi=200,
    title_chars=46,
    subtitle_chars=78,
    plot_bottom=0.21,
):
    """Create the page and return (fig, ax). Sizes scale with the width."""
    fig = plt.figure(figsize=(width_px / dpi, height_px / dpi), dpi=dpi, facecolor="white")
    u = width_px / 1600.0  # scale unit
    left, right = 0.07, 0.93
    # rules at top and bottom, as in the reference charts
    fig.add_artist(plt.Line2D([left, right], [0.955, 0.955], color=COLORS["ink"], lw=0.8 * u))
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


def finish(fig, note, source, credit, path, *, footer_size=8.6):
    """Add the note/source block and the credit line, then save."""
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
    note_lines = note.splitlines()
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
            color=COLORS["muted"],
            family=SANS,
            va="top",
        )
        y -= footer_step
    fig.text(
        L["left"],
        y,
        "Source: " + source,
        fontsize=footer_size * u,
        color=COLORS["muted"],
        family=SANS,
        va="top",
    )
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
    fig.add_artist(
        plt.Line2D([L["left"], L["right"]], [0.022, 0.022], color=COLORS["ink"], lw=0.8 * u)
    )
    fig.savefig(path, dpi=fig.dpi, facecolor="white")
    plt.close(fig)


def label_bars(ax, bars, fmt="{:.1f}", u=1.0, pad=0.6):
    """Write each value at the end of its horizontal bar (no legend, no value axis needed)."""
    for b in bars:
        w = b.get_width()
        ax.text(
            w + pad,
            b.get_y() + b.get_height() / 2,
            fmt.format(w),
            va="center",
            ha="left",
            fontsize=10.5 * u,
            color=COLORS["ink"],
            family=SANS,
        )
