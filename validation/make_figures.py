"""Render the README atlas and inference evidence from the recorded tables."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter

HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "figures"
INK = "#172d28"
MUTED = "#52645c"
PAPER = "#f5f3eb"
GREEN = "#cbe4d7"
OCHRE = "#f0d38b"
RED = "#a63e2d"
LINE = "#c7cec4"
PALE = "#e9e7dd"


def table(name: str) -> list[dict[str, str]]:
    with (HERE / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def scientific(number: float) -> str:
    shown, exponent = f"{number:.2e}".split("e")
    return rf"${shown}\,\times\,10^{{{int(exponent)}}}$"


def category(row: dict[str, str]) -> int:
    variance = float(row["scipy_variance"])
    if not 0 < variance <= float(row["variance_ceiling"]):
        return 3
    if abs(variance / float(row["reference_variance"]) - 1) >= 0.01:
        return 2
    return 1


def accuracy_atlas() -> None:
    grid = [row for row in table("accuracy.csv") if row["grid"] == "yes"]
    data = json.loads((HERE / "summary.json").read_text(encoding="utf-8"))
    anchors = sorted({float(row["a"]) for row in grid})
    widths = sorted({float(row["nominal_width"]) for row in grid}, reverse=True)
    cell = next(row for row in grid if row["case_id"] == "grid-40-1e-06")
    status = np.zeros((len(anchors), len(widths)), dtype=int)
    for row in grid:
        i = anchors.index(float(row["a"]))
        j = widths.index(float(row["nominal_width"]))
        status[i, j] = category(row)
    count = int(np.count_nonzero(status == 3))
    assert count == data["grid_impossible_scipy_variances"]
    assert len(grid) == data["input_grid_cases"]

    fig = plt.figure(figsize=(13.6, 6.3), facecolor=PAPER)
    fig.text(0.044, 0.905, "A variance that cannot exist", fontsize=34, weight="bold", color=INK)
    fig.text(
        0.047,
        0.828,
        f"SciPy {data['provenance']['scipy']} returned {count} impossible variances "
        f"in {len(grid)} stress-test windows.",
        fontsize=14,
        color=MUTED,
    )
    ax = fig.add_axes((0.105, 0.245, 0.564, 0.498), facecolor=PAPER)
    ax.imshow(
        status,
        cmap=ListedColormap([PALE, GREEN, OCHRE, RED]),
        vmin=0,
        vmax=3,
        interpolation="nearest",
        aspect="auto",
    )
    ax.set_xticks(
        range(len(widths)), [rf"$10^{{{round(np.log10(w))}}}$" for w in widths], fontsize=10
    )
    ax.set_yticks(range(len(anchors)), [f"{value:g}" for value in anchors], fontsize=11)
    ax.set_xlabel("Nominal interval width", fontsize=12, color=INK, labelpad=8)
    ax.set_ylabel("Standard-normal lower endpoint", fontsize=12, color=INK, labelpad=9)
    ax.tick_params(length=0, colors=INK, pad=6)
    ax.set_xticks(np.arange(-0.5, len(widths), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(anchors), 1), minor=True)
    ax.grid(which="minor", color=PAPER, linewidth=2.2)
    ax.tick_params(which="minor", bottom=False, left=False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for i, j in np.argwhere(status > 0):
        kind = status[i, j]
        ax.text(
            j,
            i,
            {1: "·", 2: "≈", 3: "×"}[kind],
            ha="center",
            va="center",
            fontsize=11,
            weight="bold",
            color="white" if kind == 3 else INK,
        )
    chosen_x, chosen_y = widths.index(1e-6), anchors.index(40.0)
    ax.scatter(
        [chosen_x],
        [chosen_y],
        facecolors="none",
        edgecolors="white",
        marker="s",
        linewidths=1.3,
        s=310,
    )

    panel = fig.add_axes((0.707, 0.242, 0.25, 0.505), facecolor="#fcfaf3")
    panel.set_xticks([])
    panel.set_yticks([])
    for spine in panel.spines.values():
        spine.set_color(LINE)
    panel.text(0.08, 0.88, "Selected window", color=MUTED, fontsize=11, weight="bold")
    panel.text(
        0.08, 0.77, f"[{float(cell['a']):g}, {float(cell['b']):.6f}]", color=INK, fontsize=16
    )
    for i, (label, column, color) in enumerate(
        [
            ("Variance ceiling", "variance_ceiling", INK),
            ("High-precision reference", "reference_variance", INK),
            ("Gaussian Window", "package_variance", INK),
            ("SciPy", "scipy_variance", RED),
        ]
    ):
        y = 0.64 - i * 0.135
        panel.axhline(y + 0.07, xmin=0.08, xmax=0.92, color=LINE, linewidth=0.7)
        panel.text(0.08, y, label, color=color, fontsize=10, va="center")
        panel.text(
            0.92,
            y,
            scientific(float(cell[column])),
            color=color,
            fontsize=12,
            va="center",
            ha="right",
        )
    panel.text(0.08, 0.07, "Ceiling = squared width / 4", color=MUTED, fontsize=9.5)

    legend = [
        Patch(color=color, label=label)
        for color, label in [
            (GREEN, "Below 1% relative error"),
            (OCHRE, "At least 1% relative error"),
            (RED, "Impossible variance"),
            (PALE, "Outside grid scope"),
        ]
    ]
    fig.legend(
        handles=legend,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.07),
        ncols=4,
        frameon=False,
        fontsize=10.5,
        labelcolor=INK,
    )
    fig.text(
        0.047,
        0.057,
        "Matched binary64 endpoints · stress cases, with separate public-data validation",
        fontsize=9,
        color=MUTED,
    )
    fig.savefig(OUTPUT / "accuracy_atlas.png", dpi=125)
    plt.close(fig)


def inference_figure() -> None:
    summary = json.loads((HERE / "inference_summary.json").read_text(encoding="utf-8"))
    baseline = [row for row in summary["coverage"] if row["method"] == "scipy"]
    proposed = [row for row in summary["coverage"] if row["method"] == "gaussian_window"]
    weather = summary["weather"]
    if len(proposed) != len(baseline):
        raise ValueError("Coverage methods have different case grids.")
    fig, (ax, side) = plt.subplots(
        1,
        2,
        figsize=(12.6, 5.5),
        gridspec_kw={"width_ratios": [2.3, 1]},
        facecolor=PAPER,
        layout="constrained",
    )
    fig.suptitle(
        "A moment error can change inference",
        x=0.026,
        ha="left",
        color=INK,
        fontsize=24,
        weight="bold",
    )
    ax.set_facecolor(PAPER)
    side.set_facecolor(PAPER)
    labels = [f"a={r['a']:g}, h={r['nominal_width']:g}" for r in baseline]
    centers = np.arange(len(labels))
    offset = 0.165
    for rows, delta, color, name in [
        (baseline, -offset, RED, "SciPy"),
        (proposed, offset, "#2d624e", "Gaussian Window"),
    ]:
        available = [row["available_intervals"] / row["replicates"] for row in rows]
        covered = [row["covered_over_all_replicates"] for row in rows]
        ax.barh(
            centers + delta, available, height=0.27, color="none", edgecolor=color, linewidth=1.5
        )
        ax.barh(centers + delta, covered, height=0.27, color=color, label=name, alpha=0.87)
    ax.axvline(summary["nominal_coverage"], color=MUTED, linestyle="--", linewidth=1)
    ax.text(
        summary["nominal_coverage"],
        1.01,
        f"Nominal {summary['nominal_coverage']:.0%}",
        transform=ax.get_xaxis_transform(),
        ha="right",
        color=MUTED,
        fontsize=9,
    )
    ax.set_title("Hard truncation · common fitted location", loc="left", color=INK, fontsize=13)
    ax.set_yticks(centers, labels, fontsize=10)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.01)
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_xlabel(
        "Share of all replicates   ·   outline = finite interval   ·   fill = covered", fontsize=10
    )
    ax.grid(axis="x", color=LINE, linewidth=0.5)
    ax.set_axisbelow(True)
    for name in ("top", "right", "left"):
        ax.spines[name].set_visible(False)
    ax.spines["bottom"].set_color(LINE)
    side.axis("off")
    side.text(0.04, 0.97, "Rounded temperature", va="top", color=INK, fontsize=13, weight="bold")
    side.text(0.04, 0.82, f"{weather[0]['observations']} public records", color=MUTED, fontsize=12)
    side.text(
        0.04, 0.64, f"{weather[0]['location_hat_c']:.3f} °C", color=INK, fontsize=26, weight="bold"
    )
    side.text(0.04, 0.57, "Reference fitted location", color=MUTED, fontsize=10)
    discrepancy = max(row["location_abs_error_vs_mp"] for row in weather)
    side.text(0.04, 0.40, scientific(discrepancy) + " °C", color=INK, fontsize=18)
    side.text(0.04, 0.32, "Largest fit difference vs. reference", color=MUTED, fontsize=10)
    side.text(
        0.04,
        0.20,
        "An illustrative working likelihood\nwith a fixed plug-in scale.",
        color=MUTED,
        fontsize=10,
        linespacing=1.4,
    )
    handles, labels = ax.get_legend_handles_labels()
    side.legend(
        handles,
        labels,
        loc="lower left",
        bbox_to_anchor=(0.01, 0.015),
        frameon=False,
        fontsize=9.5,
        labelcolor=INK,
    )
    fig.savefig(OUTPUT / "inference.png", dpi=125)
    plt.close(fig)


def main() -> None:
    plt.switch_backend("Agg")
    OUTPUT.mkdir(exist_ok=True)
    accuracy_atlas()
    inference_figure()
    print("Rendered validation/figures/accuracy_atlas.png and inference.png")


if __name__ == "__main__":
    main()
