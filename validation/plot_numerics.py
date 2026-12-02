"""Plot recorded quadrature and binary64 errors near the input-domain limit."""

from __future__ import annotations

import csv

from figure_layout import finish, new_figure
from figure_style import COLORS, SANS, style_axes
from make_figures import CREDIT, HERE, scientific
from matplotlib.ticker import NullLocator


def main() -> None:
    with (HERE / "bound_study.csv").open(newline="", encoding="utf-8") as stream:
        rows = [row for row in csv.DictReader(stream) if row["case_id"] == "quadratic-near-limit"]
    orders = [int(row["order"]) for row in rows]
    terminal_order = orders[-1]
    terminal_error = float(rows[-1]["binary64_relative_error_total"])
    fig, ax = new_figure(
        title=(
            f"At {terminal_order} nodes, binary64 variance error was about "
            f"{scientific(terminal_error, decimals=0)}."
        ),
        subtitle="Relative variance error by Gauss–Legendre order near the log-density drop limit",
        height_px=1000,
        title_chars=48,
    )
    series = (
        ("package_relative_bound", "Theoretical bound", COLORS["dek"], "s", -3, (6, 10)),
        (
            "high_precision_rule_relative_error",
            "High-precision rule",
            COLORS["ink"],
            "o",
            -1,
            (6, 3),
        ),
        ("binary64_relative_error_total", "Binary64 total", COLORS["main"], "D", -1, (6, 5)),
    )
    for field, label, color, marker, index, offset in series:
        values = [float(row[field]) for row in rows]
        ax.semilogy(
            orders,
            values,
            color=color,
            marker=marker,
            lw=1.2,
            ms=4.2,
            markerfacecolor="white",
        )
        value = values[index]
        ax.annotate(
            f"{label}\n{scientific(value)}",
            (orders[index], value),
            xytext=offset,
            textcoords="offset points",
            va="bottom" if label == "Theoretical bound" else "center",
            fontsize=9,
            color=color,
            family=SANS,
            linespacing=1.2,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.0},
        )
    ax.set_xticks(orders)
    ax.set_xlim(1.25, terminal_order + 4.3)
    ax.set_yticks(
        [10.0**power for power in range(0, -31, -5)],
        [rf"$10^{{{power}}}$" for power in range(0, -31, -5)],
    )
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_ylim(2e-32, 1e2)
    style_axes(ax, grid_axis="y")
    ax.set_xlabel("Gauss–Legendre nodes", color=COLORS["dek"], family=SANS, fontsize=9.5)
    finish(
        fig,
        note="The bound controls quadrature error in exact arithmetic. Total error includes rounding.",
        source="validation/bound_study.csv (quadratic-near-limit)",
        credit=CREDIT,
        path=HERE / "bound_study.png",
    )
    print("Rendered validation/bound_study.png")


if __name__ == "__main__":
    main()
