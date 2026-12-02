"""Plot the error-bound study on the high-curvature window near the domain limit."""

import csv
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    os.environ.setdefault("MPLCONFIGDIR", str(HERE.parent / ".cache" / "matplotlib"))
    os.environ.setdefault("MPLBACKEND", "Agg")
    import matplotlib.pyplot as plt

    with (HERE / "bound_study.csv").open(newline="", encoding="utf-8") as stream:
        rows = [row for row in csv.DictReader(stream) if row["case_id"] == "quadratic-near-limit"]
    orders = [int(row["order"]) for row in rows]
    palette = {
        "ink": "#162824",
        "paper": "#f6f3eb",
        "grid": "#daddd3",
        "muted": "#4e615a",
        "green": "#1d6659",
        "orange": "#a13724",
    }
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 12,
            "text.color": palette["ink"],
            "axes.labelcolor": palette["ink"],
            "xtick.color": palette["muted"],
            "ytick.color": palette["muted"],
            "mathtext.default": "regular",
        }
    )
    fig, ax = plt.subplots(figsize=(10.5, 5.6), dpi=144, facecolor=palette["paper"])
    ax.set_facecolor(palette["paper"])
    fig.text(0.125, 0.925, "When rounding overtakes quadrature error", weight="bold", size=20)
    fig.text(
        0.125,
        0.865,
        "A standard-normal window with nearly one unit of log-density drop",
        color=palette["muted"],
        size=11,
    )
    series = (
        ("package_relative_bound", "Theoretical quadrature bound", palette["green"], "s"),
        ("high_precision_rule_relative_error", "High-precision rule error", palette["ink"], "o"),
        ("binary64_relative_error_total", "Total binary64 error", palette["orange"], "D"),
    )
    for field, label, color, marker in series:
        ax.semilogy(
            orders,
            [float(row[field]) for row in rows],
            label=label,
            color=color,
            marker=marker,
            linewidth=1.9,
            markersize=5,
            markeredgewidth=1.5,
            markerfacecolor=palette["paper"],
        )
    ax.set_xticks(orders)
    ax.set_xlabel("Gauss–Legendre nodes")
    ax.set_ylabel("Relative variance error")
    ax.grid(axis="y", color=palette["grid"], lw=0.7)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(palette["muted"])
    ax.legend(loc="lower left", frameon=False, fontsize=10)
    fig.subplots_adjust(top=0.81, bottom=0.15, left=0.125, right=0.96)
    fig.savefig(HERE / "bound_study.png", facecolor=fig.get_facecolor())
    plt.close(fig)


if __name__ == "__main__":
    main()
