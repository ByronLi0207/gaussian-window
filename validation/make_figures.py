"""Render the README figure, portfolio cover, and inference figure from frozen results."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from figure_layout import finish, new_figure
from figure_style import COLORS, SANS, label_bars, style_axes
from matplotlib.ticker import NullLocator

HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "figures"
CREDIT = "ByronLi0207/gaussian-window"


def read_table(name: str) -> list[dict[str, str]]:
    with (HERE / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def scientific(number: float, decimals: int = 2) -> str:
    mantissa, exponent = f"{number:.{decimals}e}".split("e")
    return rf"${mantissa}\,\times\,10^{{{int(exponent)}}}$"


def accuracy_atlas() -> None:
    row = next(row for row in read_table("accuracy.csv") if row["case_id"] == "grid-40-1e-06")
    scipy = float(row["scipy_variance"])
    ceiling = float(row["variance_ceiling"])
    reference = float(row["reference_variance"])
    package = float(row["package_variance"])
    ratio_millions = round(scipy / ceiling / 1e6)
    fig, ax = new_figure(
        title=f"SciPy returned a variance about {ratio_millions} million times the ceiling.",
        subtitle=(
            f"Conditional variance on [{float(row['a']):g}, {row['b']}] "
            "using matched binary64 endpoints"
        ),
        height_px=1000,
        title_chars=43,
    )

    values = (scipy, ceiling, reference, package)
    names = ("SciPy", "Variance ceiling", "High-precision reference", "Gaussian Window")
    colors = (COLORS["contrast"], COLORS["dek"], COLORS["ink"], COLORS["main"])
    ax.set_xscale("log")
    ax.set_xticks(
        [10.0**power for power in (-13, -11, -9, -7, -5)],
        [rf"$10^{{{power}}}$" for power in (-13, -11, -9, -7, -5)],
    )
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlim(reference / 3, scipy * 180)
    ax.set_yticks(range(len(names)), names)
    ax.set_ylim(len(names) - 0.5, -0.5)
    style_axes(ax)
    ax.tick_params(axis="y", labelsize=11, colors=COLORS["ink"], pad=10)
    ax.axvline(ceiling, color=COLORS["muted"], lw=0.9, linestyle=(0, (3, 3)))
    for index, (value, color) in enumerate(zip(values, colors, strict=True)):
        if index == 1:
            marker, facecolor = "D", "white"
        elif index == 2:
            marker, facecolor = "o", "white"
        else:
            marker, facecolor = "o", color
        ax.scatter(
            value,
            index,
            s=42,
            marker=marker,
            facecolor=facecolor,
            edgecolor=color,
            linewidth=1.1,
            zorder=3,
        )
        ax.annotate(
            scientific(value),
            (value, index),
            xytext=(8, 0),
            textcoords="offset points",
            va="center",
            color=color,
            fontsize=11,
            family=SANS,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.0},
        )
    ax.set_xlabel("Variance (log scale)", color=COLORS["dek"], family=SANS, fontsize=9.5)
    finish(
        fig,
        note="The ceiling is the squared window width divided by four.",
        source=f"validation/accuracy.csv ({row['case_id']})",
        credit=CREDIT,
        path=OUTPUT / "accuracy_atlas.png",
    )


def portfolio_cover() -> None:
    summary = json.loads((HERE / "summary.json").read_text(encoding="utf-8"))
    counts = summary["grid_impossible_variances"]
    total = summary["input_grid_cases"]
    fig, ax = new_figure(
        title=(
            f"SciPy returned {counts['scipy']} impossible variances "
            f"and Gaussian Window returned {counts['package']}."
        ),
        subtitle=f"Number of windows with an impossible variance across {total} matched stress tests",
        height_px=1000,
        title_chars=47,
    )

    methods = [("SciPy", counts["scipy"], COLORS["dek"])]
    if counts["r"] is not None:
        methods.append(("R truncnorm", counts["r"], COLORS["neutral"]))
    methods.append(("Gaussian Window", counts["package"], COLORS["main"]))
    names, values, colors = zip(*methods, strict=True)
    bars = ax.barh(names, values, color=colors, height=0.60)
    label_bars(ax, bars, fmt="{:.0f}", u=1.12, pad=1.6)
    for index, value in enumerate(values):
        if value == 0:
            ax.scatter(0, index, s=22, color=colors[index], zorder=3, clip_on=False)
    ax.set_xlim(0, total)
    ax.set_ylim(len(names) - 0.46, -0.54)
    ax.set_xticks([])
    style_axes(ax, grid_axis=None)
    ax.axvline(0, color=COLORS["grid"], lw=0.7, zorder=0)
    ax.tick_params(axis="y", labelsize=12.5, colors=COLORS["ink"], pad=10)
    finish(
        fig,
        note="Counts include nonpositive, nonfinite, and above-ceiling variances.",
        source="validation/summary.json (original stress grid)",
        credit=CREDIT,
        path=OUTPUT / "cover.png",
        footer_size=11.4,
    )


def inference_figure() -> None:
    summary = json.loads((HERE / "inference_summary.json").read_text(encoding="utf-8"))
    cases = [row for row in summary["coverage"] if row["simulation_family"] == "narrow_window_stress"]
    baseline = [row for row in cases if row["method"] == "scipy"]
    proposed = [row for row in cases if row["method"] == "gaussian_window"]
    matched = list(zip(baseline, proposed, strict=True))
    if not all(
        (left["a"], left["nominal_width"]) == (right["a"], right["nominal_width"])
        for left, right in matched
    ):
        raise ValueError("The coverage cases are not aligned.")
    scipy, package = matched[-1]
    x_key = "covered_over_all_replicates"
    title = (
        f"In the far-tail case, Gaussian Window covered {package[x_key]:.1%} "
        f"and SciPy covered {scipy[x_key]:.0%}."
    )
    nominal = summary["nominal_coverage"]
    fig, ax = new_figure(
        title=title,
        subtitle=(
            f"Share of {package['replicates']} simulated refits covering the true location "
            f"at nominal {nominal:.0%}, by generated window"
        ),
        height_px=1360,
        title_chars=51,
        plot_bottom=0.355,
    )

    labels = [
        f"[{row['a']:g}, {row['generated_upper']}]\n"
        f"Median |fitted lower| {row['median_abs_fitted_lower']:,.0f}"
        for row in proposed
    ]
    y = range(len(labels))
    ax.set_yticks(y, labels)
    ax.set_xlim(-3, 132)
    ax.set_ylim(len(labels) - 0.37, -0.66)
    ax.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    style_axes(ax)
    ax.tick_params(axis="y", labelsize=10, colors=COLORS["ink"], pad=10)
    for index, (left, right) in enumerate(matched):
        estimates = (left[x_key] * 100, right[x_key] * 100)
        available = tuple(
            row["available_intervals"] / row["replicates"] * 100 for row in (left, right)
        )
        ax.hlines(index, min(estimates), max(available), color=COLORS["grid"], lw=1.3)
        for row, value, positive, name, color in zip(
            (left, right),
            estimates,
            available,
            ("SciPy", "Gaussian Window"),
            (COLORS["dek"], COLORS["main"]),
            strict=True,
        ):
            ax.hlines(
                index,
                100 * row["coverage_over_all_mc95_lower"],
                100 * row["coverage_over_all_mc95_upper"],
                color=color,
                lw=1.5,
                zorder=2,
            )
            ax.scatter(value, index, color=color, s=28, zorder=3, edgecolor="white", lw=0.4)
            ax.scatter(positive, index, facecolor="white", edgecolor=color, s=28, lw=1, zorder=3)
            shown = f"{value:.1f}%" if value else "0%"
            ax.annotate(
                f"{name} {shown}",
                (value, index),
                xytext=(4, 8),
                textcoords="offset points",
                va="center",
                color=color,
                fontsize=9,
                family=SANS,
            )
            positive_label = f"{positive:.0f}%" if positive == 100 else f"{positive:.1f}%"
            ax.annotate(
                f"{positive_label} positive",
                (positive, index),
                xytext=(-4 if name == "SciPy" else 4, -8),
                textcoords="offset points",
                va="center",
                ha="right" if name == "SciPy" else "left",
                color=color,
                fontsize=8.4,
                family=SANS,
            )
    slope_grid = summary["slope_sample_size_grid"]
    small_n = min(slope_grid["sample_sizes"])
    sensitivity = [
        row for row in summary["coverage"]
        if row["simulation_family"] == "slope_sample_size"
        and row["sample_size"] == small_n
        and row["eta_true"] != 0
    ]
    matched_sensitivity = {(row["child_seed_index"], row["method"]): row for row in sensitivity}
    fig.text(
        0.07, 0.295,
        f"All-fit coverage at width {slope_grid['nominal_width']:g} with {small_n} observations",
        family=SANS, fontsize=13, va="top", weight="bold", color=COLORS["ink"],
    )
    scope_cases = sorted(
        (row for row in sensitivity if row["method"] == "gaussian_window"),
        key=lambda row: row["eta_true"],
    )
    for index, row in enumerate(scope_cases):
        key = row["child_seed_index"]
        policy = matched_sensitivity[key, "gaussian_window_adaptive_fallback"]
        likelihood = matched_sensitivity[key, "likelihood_ratio"]
        total = row["replicates"]
        fig.text(
            0.07, 0.254 - 0.035 * index,
            f"Slope {row['eta_true']:+.2f}    {row['outside_package_scope_fits']}/{total} outside scope    "
            f"Package {row['covered'] / total:.1%}    With fallback {policy['covered'] / total:.1%}    "
            f"Likelihood ratio {likelihood['covered'] / total:.1%}",
            family=SANS, fontsize=10.5, va="top", color=COLORS["ink"],
        )
    weather = summary["weather"]
    reference_weather = next(row for row in weather if row["method"] == "mp_reference")
    gap = max(row["location_abs_error_vs_mp"] for row in weather)
    finish(
        fig,
        note=(
            "Brackets show the generating window. The median uses each refit's standardized lower bound.\n"
            "Dots give all-fit coverage with 95% Monte Carlo intervals. Rings show positive finite variances.\n"
            f"For {reference_weather['observations']} rounded temperatures, the fitted reference "
            f"was {reference_weather['location_hat_c']:.3f} °C. Largest gap {scientific(gap)} °C."
        ),
        source="validation/inference_summary.json",
        credit=CREDIT,
        path=OUTPUT / "inference.png",
    )


def main() -> None:
    OUTPUT.mkdir(exist_ok=True)
    accuracy_atlas()
    portfolio_cover()
    inference_figure()
    print("Rendered validation/figures/accuracy_atlas.png, cover.png and inference.png")


if __name__ == "__main__":
    main()
