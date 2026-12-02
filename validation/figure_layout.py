"""Project figure spacing and typography built on the shared chart template."""

import textwrap

from figure_style import COLORS, SANS, SERIF, plt, style_axes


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


def finish(fig, note, source, credit, path, *, footer_size=10.4):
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
            color=COLORS["dek"],
            family=SANS,
            va="top",
        )
        y -= footer_step
    fig.text(
        L["left"],
        y,
        "Source: " + source,
        fontsize=footer_size * u,
        color=COLORS["dek"],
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
