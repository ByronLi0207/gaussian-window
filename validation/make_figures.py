"""Render the README figure, portfolio cover, and inference figure from frozen results."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from figure_layout import finish, new_figure
from figure_style import COLORS, SANS, style_axes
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
        title=f"The legacy SciPy moment call returned a variance about {ratio_millions} million times the ceiling.",
        subtitle=(
            f"Conditional variance on [{float(row['a']):g}, {row['b']}] "
            "using matched binary64 endpoints"
        ),
        height_px=1000,
        title_chars=53,
    )

    values = (scipy, ceiling, reference, package)
    names = (
        "SciPy truncnorm.stats",
        "Variance ceiling",
        "High-precision reference",
        "Gaussian Window",
    )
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
        source="validation/accuracy.csv",
        credit=CREDIT,
        path=OUTPUT / "accuracy_atlas.png",
    )


def portfolio_cover() -> None:
    summary = json.loads((HERE / "summary.json").read_text(encoding="utf-8"))
    counts = summary["grid_impossible_variances"]
    breakdown = summary["grid_variance_failure_breakdown"]
    total = summary["input_grid_cases"]
    fig, ax = new_figure(
        title=f"The legacy SciPy call returned {counts['scipy']} impossible variances.",
        subtitle=f"Windows with impossible conditional variances out of {total} matched stress windows",
        height_px=960,
        title_chars=49,
    )
    rows = [("SciPy truncnorm.stats", "scipy")]
    if counts.get("scipy_truncate") is not None:
        rows.append(("SciPy stats.truncate", "scipy_truncate"))
    rows.append(("Gaussian Window", "package"))
    for index, (_, method) in enumerate(rows):
        values = breakdown[method]
        above = values["above_ceiling"]
        other = values["nonpositive"] + values["nonfinite"]
        if above:
            ax.barh(index, above, color=COLORS["dek"], height=0.67)
            ax.text(
                above / 2,
                index,
                f"{above} above",
                color="white",
                family=SANS,
                fontsize=11.4,
                va="center",
                ha="center",
            )
        if other:
            ax.barh(index, other, left=above, color=COLORS["neutral"], height=0.67)
            label = "other" if values["nonfinite"] else "nonpositive"
            ax.text(
                above + other / 2,
                index,
                f"{other} {label}",
                color=COLORS["ink"],
                family=SANS,
                fontsize=11.4,
                va="center",
                ha="center",
            )
        if not (above or other):
            ax.scatter(0, index, s=26, color=COLORS["main"], zorder=3, clip_on=False)
            ax.text(
                1.3,
                index,
                "0",
                color=COLORS["main"],
                family=SANS,
                fontsize=13,
                fontweight="bold",
                va="center",
            )
    ax.set_yticks(range(len(rows)), [name for name, _ in rows])
    ax.set_xlim(0, total)
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_xticks([])
    style_axes(ax, grid_axis=None)
    ax.axvline(0, color=COLORS["grid"], lw=0.7, zorder=0)
    ax.tick_params(axis="y", labelsize=12, colors=COLORS["ink"], pad=10)
    finish(
        fig,
        note="The ceiling is width squared divided by four. Zero is marked with a dot.",
        source="validation/summary.json",
        credit=CREDIT,
        path=OUTPUT / "cover.png",
        footer_size=11.8,
    )


def inference_figure() -> None:
    summary = json.loads((HERE / "inference_summary.json").read_text(encoding="utf-8"))
    cases = [
        row for row in summary["coverage"] if row["simulation_family"] == "narrow_window_stress"
    ]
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
        f"Far-tail coverage was {package[x_key]:.1%} with Gaussian Window "
        f"and {scipy[x_key]:.0%} with SciPy truncnorm.stats."
    )
    nominal = summary["nominal_coverage"]
    fig, ax = new_figure(
        title=title,
        subtitle=(
            f"Share of {package['replicates']} simulated refits covering the true location "
            f"at nominal {nominal:.0%}, by generated window"
        ),
        height_px=1770,
        title_chars=51,
        plot_bottom=0.51,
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
    stable_methods = (
        ("adaptive_reference", "Adaptive Wald"),
        ("likelihood_ratio", "Likelihood ratio"),
        ("uniform_variance", "Uniform"),
        ("linear_tilt_variance", "Linear tilt"),
    )
    stable = {(row["child_seed_index"], row["method"]): row for row in cases}
    fig.text(
        0.07,
        0.45,
        f"Coverage on {package['replicates']} paired refits per generating window",
        family=SANS,
        fontsize=13,
        va="top",
        weight="bold",
        color=COLORS["ink"],
    )
    columns = (0.07, 0.35, 0.50, 0.66, 0.80)
    headings = ("Generating window", *(label for _, label in stable_methods))
    for x, label in zip(columns, headings, strict=True):
        fig.text(
            x,
            0.415,
            label,
            family=SANS,
            fontsize=10.5,
            va="top",
            weight="bold",
            color=COLORS["ink"],
        )
    for index, row in enumerate(proposed):
        key = row["child_seed_index"]
        values = [f"[{row['a']:g}, {row['generated_upper']}]"]
        for method, _ in stable_methods:
            result = stable[key, method]
            values.append(f"{result['covered']}/{result['replicates']}")
        for x, value in zip(columns, values, strict=True):
            fig.text(
                x,
                0.388 - 0.027 * index,
                value,
                family=SANS,
                fontsize=10.5,
                va="top",
                color=COLORS["ink"],
            )

    slope_grid = summary["slope_sample_size_grid"]
    small_n = min(slope_grid["sample_sizes"])
    sensitivity = [
        row
        for row in summary["coverage"]
        if row["simulation_family"] == "slope_sample_size"
        and row["sample_size"] == small_n
        and row["eta_true"] != 0
    ]
    matched_sensitivity = {(row["child_seed_index"], row["method"]): row for row in sensitivity}
    fig.text(
        0.07,
        0.265,
        f"All-fit coverage at width {slope_grid['nominal_width']:g} with {small_n} observations",
        family=SANS,
        fontsize=13,
        va="top",
        weight="bold",
        color=COLORS["ink"],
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
            0.07,
            0.229 - 0.029 * index,
            f"Slope {row['eta_true']:+.2f}    {row['outside_package_scope_fits']}/{total} outside scope    "
            f"Package {row['covered'] / total:.1%}    With fallback {policy['covered'] / total:.1%}    "
            f"Likelihood ratio {likelihood['covered'] / total:.1%}",
            family=SANS,
            fontsize=10.5,
            va="top",
            color=COLORS["ink"],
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
