"""Generate rowwise accuracy, native comparisons, and an error-bound study."""

import argparse
import csv
import json
import math
import warnings
from dataclasses import dataclass

import mpmath as mp
import numpy as np
import scipy
from baselines import (
    adaptive_moments,
    apache_available,
    apache_moments,
    r_available,
    r_moments,
    scipy_log_mass,
    scipy_moments,
    scipy_truncate_moments,
    stable_available,
    stable_implementation,
)
from scipy import stats
from setup_native import HERE

from gaussian_window import (
    window_log_mass_ratio_from_width,
    window_moments,
    window_moments_from_width,
)
from gaussian_window._core import _rule

REFERENCE_DPS = 110
BOUND_STUDY_DPS = 250
REFERENCE_EXPORT_DIGITS = 80
ANCHORS = (0, 1, 5, 8, 20, 40, 100, 1000)
WIDTHS = tuple(10.0**exponent for exponent in range(-1, -12, -1))


@dataclass(frozen=True)
class Case:
    case_id: str
    group: str
    a: float
    b: float
    width: float
    api: str = "endpoints"
    nominal_width: float | None = None

    @classmethod
    def endpoints(cls, case_id, group, a, b, nominal_width=None):
        return cls(case_id, group, float(a), float(b), float(b - a), "endpoints", nominal_width)

    @classmethod
    def anchored(cls, case_id, a, width):
        return cls(case_id, "anchored", float(a), float(a + width), float(width), "anchor_width")

    def moments(self, **kwargs):
        if self.api == "anchor_width":
            return window_moments_from_width(self.a, self.width, **kwargs)
        return window_moments(self.a, self.b, **kwargs)


def make_cases():
    grid = []
    for a in ANCHORS:
        for width in WIDTHS:
            b = a + width
            if (b - a) * (a + 0.5 * (b - a)) <= 1:
                grid.append(Case.endpoints(f"grid-{a}-{width:g}", "stress_grid", a, b, width))
    assert len(grid) == 81
    reflected = [
        Case.endpoints(f"reflect-{row.case_id}", "reflection", -row.b, -row.a) for row in grid
    ]
    boundary = []
    for a in (0, 1, 8, 40, 1000):
        for drop in (0.5, 0.9, 0.99, 0.999999):
            width = 2 * drop / (a + math.sqrt(a * a + 2 * drop))
            boundary.append(Case.endpoints(f"drop-{a}-{drop:g}", "high_drop", a, a + width))
    crossing = [
        Case.endpoints(f"cross-{index}", "crossing", a, b)
        for index, (a, b) in enumerate(
            (
                (-1.4, 1.4),
                (-0.7, 0.05),
                (-1e-16, 0.9),
                (-1.4, 1e-8),
                (-1e-5, 4e-6),
                (-1e-12, 3e-11),
                (-1e-80, 1e-80),
            )
        )
    ]
    just_right = math.nextafter(1.0, math.inf)
    crossing.extend(
        [
            Case.endpoints("cross-near-symmetry", "crossing", -1.0, just_right),
            Case.endpoints("cross-near-symmetry-reflected", "crossing", -just_right, 1.0),
        ]
    )
    adjacent = [
        Case.endpoints(f"adjacent-{index}", "adjacent", a, math.nextafter(a, math.inf))
        for index, a in enumerate((0.0, 0.5, 1.0, 40.0, -40.0, 1000.0))
    ]
    underflow = [
        Case.endpoints("variance-underflow", "underflow", 0.0, 1e-170),
        Case.endpoints("mass-underflow", "underflow", 80.0, 80.005),
        Case.endpoints("crossing-underflow", "underflow", -1e-200, 1e-200),
    ]
    anchored = [
        Case.anchored("anchor-rounded-endpoint", 40.0, 2**-55),
        Case.anchored("anchor-reflected", -40.0, 2**-55),
        Case.anchored("anchor-input-not-endpoint-width", 40.0, 1e-6),
        Case.anchored("anchor-underflow", 0.0, 1e-180),
        Case.anchored("anchor-crossing", -0.1, 0.23333),
        Case.anchored("anchor-extreme-tail", 1e18, 1e-19),
        Case.anchored("anchor-extreme-left-tail", -1e18, 1e-19),
    ]
    # These held-out cases exercise wider, sloped, reflected, and crossing windows.
    benchmark_domain = [
        Case.endpoints(f"mixed-{index}", "benchmark_domain", a, b)
        for index, (a, b) in enumerate(
            (
                (0, 1.4),
                (-1.38, -0.14),
                (-1.35, 1.12),
                (-0.61, 1.4),
                (0.11, 1.35),
                (2, 2.42),
                (9, 9.1),
                (-500.0018, -500),
            )
        )
    ]
    return (
        grid + reflected + boundary + crossing + adjacent + underflow + anchored + benchmark_domain
    )


def mp_input(case):
    a = mp.mpf(case.a)
    if case.api == "anchor_width":
        width = mp.mpf(case.width)
        b = a + width
    else:
        b = mp.mpf(case.b)
        width = b - a
    mode = max(a, min(mp.mpf(0), b))
    return a, b, width, mode


def mp_quadrature(case, order=None, *, stored_binary64_rule=False):
    """Return local moments by adaptive high precision or fixed-rule quadrature."""
    a = mp.mpf(case.a)
    width = mp.mpf(case.width) if case.api == "anchor_width" else mp.mpf(case.b) - a
    if a >= 0:
        mode, left_shift = a, mp.mpf(0)
    elif -a >= width:
        mode, left_shift = a + width, -width
    else:
        mode, left_shift = mp.mpf(0), a

    def density(u):
        shift = left_shift + width * u
        return mp.exp(-shift * (mode + shift / 2))

    if order is None:

        def apply(function):
            return mp.quad(function, [0, 1])
    else:
        if stored_binary64_rule:
            points64, weights64 = _rule(order)
            nodes = [mp.mpf(float(point)) for point in points64]
            weights = [mp.mpf(float(weight)) for weight in weights64]
        else:
            points, legendre_weights = mp.gauss_quadrature(order, "legendre")
            nodes = [(node + 1) / 2 for node in points]
            weights = [weight / 2 for weight in legendre_weights]

        def apply(function):
            return mp.fsum(
                weight * function(node) for node, weight in zip(nodes, weights, strict=True)
            )

    normalizer = apply(density)
    mean = apply(lambda u: u * density(u)) / normalizer
    variance = apply(lambda u: (u - mean) ** 2 * density(u)) / normalizer
    log_mass = -(mode**2) / 2 - mp.log(2 * mp.pi) / 2 + mp.log(width) + mp.log(normalizer)
    return log_mass, mean, variance, width


def reference(case):
    """High-precision reference at the exact inputs represented by the caller."""
    # Explicit widths need not be resolvable in the tail's absolute coordinates.
    # Integrate in local coordinates before forming tail probabilities or moments.
    if case.api == "anchor_width":
        return mp_quadrature(case)
    a, b, width, _mode = mp_input(case)
    if width < mp.mpf("1e-12") * max(1, abs(a), abs(b)):
        return mp_quadrature(case)
    return analytic_reference(a, b, width)


def analytic_reference(a, b, width):
    sqrt2 = mp.sqrt(2)
    if a >= 0:
        mass = (mp.erfc(a / sqrt2) - mp.erfc(b / sqrt2)) / 2
    elif b <= 0:
        mass = (mp.erfc(-b / sqrt2) - mp.erfc(-a / sqrt2)) / 2
    else:
        mass = (mp.erf(b / sqrt2) - mp.erf(a / sqrt2)) / 2
    pdf_a = mp.exp(-(a**2) / 2) / mp.sqrt(2 * mp.pi)
    pdf_b = mp.exp(-(b**2) / 2) / mp.sqrt(2 * mp.pi)
    mean = (pdf_a - pdf_b) / mass
    variance = 1 + (a * pdf_a - b * pdf_b) / mass - mean**2
    return mp.log(mass), (mean - a) / width, variance / width**2, width


def input_definitions():
    case = Case.endpoints("headline", "definitions", 40, 40.000001)
    lower_decimal = mp.mpf("40")
    upper_decimal = mp.mpf("40.000001")
    decimal_width = upper_decimal - lower_decimal
    decimal_variance = (
        analytic_reference(lower_decimal, upper_decimal, decimal_width)[2] * decimal_width**2
    )
    exact_lower, exact_upper, binary_width, _ = mp_input(case)
    binary_variance = reference(case)[2] * binary_width**2
    definitions = []
    for label, low, high, width, variance in (
        ("nominal-decimal", lower_decimal, upper_decimal, decimal_width, decimal_variance),
        ("exact-binary64-endpoints", exact_lower, exact_upper, binary_width, binary_variance),
    ):
        definitions.append(
            {
                "input_definition": label,
                "exact_lower": mp.nstr(low, 60),
                "exact_upper": mp.nstr(high, 60),
                "exact_width": mp.nstr(width, 60),
                "reference_variance": mp.nstr(variance, 40),
                "relative_variance_difference_from_nominal_decimal": float(
                    abs(variance / decimal_variance - 1)
                ),
            }
        )
    return definitions


def mass_ratio_study():
    cases = (
        ("tail-close-widths", 1e8, 1.1e-9, 1e-9),
        ("reflected-tail-close-widths", -1e8, 1.1e-9, 1e-9),
        ("adjacent-widths", 0.0, math.nextafter(2.0**-500, math.inf), 2.0**-500),
        ("absolute-logs-overflow", 1e160, 1.1e-161, 1e-161),
    )
    rows = []
    for label, anchor, numerator, denominator in cases:
        a = mp.mpf(anchor)

        def local_mass(width, a=a):
            h = mp.mpf(width)
            return h * mp.quad(lambda u: mp.exp(-(h * u) * (a + h * u / 2)), [0, 1])

        target = mp.log(local_mass(numerator) / local_mass(denominator))
        result = window_log_mass_ratio_from_width(anchor, numerator, denominator)
        full_logs = window_moments_from_width(anchor, [numerator, denominator]).log_mass
        difference = None
        if np.all(np.isfinite(full_logs)):
            difference = float(full_logs[0]) - float(full_logs[1])
        rows.append(
            {
                "case_id": label,
                "anchor": anchor,
                "numerator_width": numerator,
                "denominator_width": denominator,
                "reference_log_ratio": mp.nstr(target, REFERENCE_EXPORT_DIGITS),
                "reported_log_ratio": float(result),
                "difference_of_absolute_logs": difference,
                "ratio_abs_error": error_abs(float(result), target),
            }
        )
    return rows


def tolerance_study():
    sloped = Case.endpoints("sloped-tail", "tolerance", 8, 8.1)
    near_limit = Case.endpoints("near-density-limit", "tolerance", 0, math.sqrt(2) * (1 - 1e-12))
    narrow = Case.endpoints("headline-narrow", "tolerance", 40, 40.000001)
    rows = []
    for case in (sloped, near_limit, narrow):
        target = reference(case)[2]
        a, b, _, mode = mp_input(case)
        exact_drop = (max(a * a, b * b) - mode * mode) / 2
        for tolerance in (1e-3, 1e-6, 1e-9, 1e-12, 2e-13, 1e-15, 1e-18, 1e-24):
            result = case.moments(rtol=tolerance)
            rel_bound = float(result.variance_quadrature_rel_bound)
            order = int(result.order)
            assert rel_bound <= tolerance
            if order > 2:
                previous = case.moments(order=order - 1)
                assert float(previous.variance_quadrature_rel_bound) > tolerance
            refined_order = next(
                n
                for n in range(2, 65)
                if refined_variance_bound(exact_drop, n) <= mp.mpf(tolerance)
            )
            refined_result = case.moments(order=refined_order)
            rows.append(
                {
                    "case_id": case.case_id,
                    "target_relative_quadrature_tolerance": tolerance,
                    "order": order,
                    "drop": float(result.log_density_drop),
                    "package_relative_bound": rel_bound,
                    "binary64_relative_error_total": error_relative(
                        float(result.variance_u), target
                    ),
                    "refined_normalizer_order": refined_order,
                    "refined_normalizer_bound": float(
                        refined_variance_bound(exact_drop, refined_order)
                    ),
                    "refined_order_binary64_relative_error": error_relative(
                        float(refined_result.variance_u), target
                    ),
                }
            )
    return rows


def log_width_variance(value, width):
    return 2 * math.log(width) + math.log(value) if value > 0 else math.nan


def error_abs(estimate, target):
    if estimate is not None and math.isfinite(estimate):
        return float(abs(mp.mpf(estimate) - target))
    return None


def error_relative(estimate, target):
    if estimate is not None and math.isfinite(estimate):
        return float(abs(mp.mpf(estimate) / target - 1))
    return None


def native_data(cases, use_native, strict):
    indices = [index for index, case in enumerate(cases) if case.api == "endpoints"]
    a = np.array([cases[index].a for index in indices])
    b = np.array([cases[index].b for index in indices])
    means, variances = scipy_moments(a, b)
    masses = scipy_log_mass(a, b)
    methods = {"scipy": list(zip(means, variances, masses, strict=True))}
    provenance = {
        "scipy": scipy.__version__,
        "scipy_truncate": None,
        "mpmath": mp.__version__,
        "numpy": np.__version__,
        "r": None,
        "stable": None,
        "apache": None,
    }
    statuses = {}
    if hasattr(stats, "truncate") and hasattr(stats, "Normal"):
        truncate_mean, truncate_var = scipy_truncate_moments(a, b)
        methods["scipy_truncate"] = list(
            zip(truncate_mean, truncate_var, [None] * len(a), strict=True)
        )
        provenance["scipy_truncate"] = scipy.__version__
    if use_native and r_available():
        means, variances, provenance["r"] = r_moments(a, b)
        methods["r"] = list(zip(means, variances, [None] * len(means), strict=True))
    if use_native and stable_available():
        moments, provenance["stable"] = stable_implementation()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            means, variances, masses = moments(a, b)
        methods["stable"] = list(zip(means, variances, masses, strict=True))
    if use_native and apache_available():
        means, variances, masses, statuses["apache"], version = apache_moments(a, b)
        provenance["apache"] = {"distribution": "1.3", "java": version}
        methods["apache"] = list(zip(means, variances, masses, strict=True))
    if strict and not {"r", "stable", "apache"}.issubset(methods):
        missing = sorted({"r", "stable", "apache"} - methods.keys())
        raise RuntimeError(f"Native comparisons unavailable: {', '.join(missing)}")
    return indices, methods, statuses, provenance


def add_metrics(row, prefix, log_mass, mean_u, variance_u, variance, ref):
    ref_log_mass, ref_mean_u, ref_variance_u, width = ref
    for field, value in (
        ("log_mass", log_mass),
        ("mean_u", mean_u),
        ("variance_u", variance_u),
        ("variance", variance),
    ):
        row[f"{prefix}_{field}"] = value
    row[f"{prefix}_log_mass_abs_error"] = error_abs(log_mass, ref_log_mass)
    row[f"{prefix}_mean_u_abs_error"] = error_abs(mean_u, ref_mean_u)
    row[f"{prefix}_variance_u_rel_error"] = error_relative(variance_u, ref_variance_u)
    row[f"{prefix}_variance_rel_error"] = error_relative(variance, ref_variance_u * width**2)


def external_metrics(case, raw):
    mean, variance, log_mass = (None if value is None else float(value) for value in raw)
    if variance is None or not math.isfinite(variance):
        variance_u = variance
    else:
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            variance_u = float(np.divide(np.divide(variance, case.width), case.width))
    mean_u = (mean - case.a) / case.width if mean is not None else None
    return log_mass, mean_u, variance_u, variance


def accuracy_rows(cases, native, strict):
    endpoint_indices, data, statuses, provenance = native_data(cases, native, strict)
    positions = {case_index: index for index, case_index in enumerate(endpoint_indices)}
    rows = []
    for index, case in enumerate(cases):
        result = case.moments()
        log_mass, mean_u, variance_u, width = ref = reference(case)
        ref_variance = variance_u * width**2
        row = {
            "case_id": case.case_id,
            "grid": "yes" if case.group == "stress_grid" else "no",
            "group": case.group,
            "a": case.a,
            "b": case.b,
            "width": case.width,
            "nominal_width": case.nominal_width,
            "a_hex": case.a.hex(),
            "b_hex": case.b.hex(),
            "width_hex": case.width.hex(),
            "api": case.api,
            "order": int(result.order),
            "drop": float(result.log_density_drop),
            "reference_log_mass": float(log_mass),
            "reference_mean_u": float(mean_u),
            "reference_variance_u": float(variance_u),
            "reference_variance": float(ref_variance),
            "reference_log_mass_decimal": mp.nstr(log_mass, REFERENCE_EXPORT_DIGITS),
            "reference_mean_u_decimal": mp.nstr(mean_u, REFERENCE_EXPORT_DIGITS),
            "reference_variance_u_decimal": mp.nstr(variance_u, REFERENCE_EXPORT_DIGITS),
            "reference_variance_decimal": mp.nstr(ref_variance, REFERENCE_EXPORT_DIGITS),
            "reference_log_variance": float(mp.log(ref_variance)),
            "variance_ceiling": float(width**2 / 4),
            "package_rel_bound": float(result.variance_quadrature_rel_bound),
            "package_abs_bound": float(result.variance_quadrature_abs_bound),
            "package_log_variance": float(result.log_variance),
            "package_log_variance_abs_error": error_abs(
                float(result.log_variance), mp.log(ref_variance)
            ),
        }
        # The absolute mean can be much smaller than either endpoint.
        reference_mean = mp.mpf(case.a) + width * mean_u
        row["reference_mean"] = float(reference_mean)
        row["reference_mean_decimal"] = mp.nstr(reference_mean, REFERENCE_EXPORT_DIGITS)
        row["package_mean"] = float(result.mean)
        row["package_mean_abs_error"] = error_abs(float(result.mean), reference_mean)
        add_metrics(
            row,
            "package",
            *(
                float(getattr(result, field))
                for field in ("log_mass", "mean_u", "variance_u", "variance")
            ),
            ref,
        )
        quadpack = adaptive_moments(case.a, case.width)
        add_metrics(
            row,
            "quadpack",
            quadpack.log_mass,
            quadpack.mean_u,
            quadpack.variance_u,
            quadpack.variance,
            ref,
        )
        for prefix in ("scipy", "scipy_truncate", "r", "stable", "apache"):
            position = positions.get(index)
            if position is not None and prefix in data:
                add_metrics(row, prefix, *external_metrics(case, data[prefix][position]), ref)
            else:
                add_metrics(row, prefix, None, None, None, None, ref)
        row["apache_status"] = (
            statuses["apache"][positions[index]]
            if index in positions and "apache" in statuses
            else None
        )
        rows.append(row)
    return rows, provenance


def refined_variance_bound(drop, order):
    """Exact-arithmetic ratio bound using the spare degree for the normalizer."""
    half_drop = drop / 2
    delta_moment = 2 * mp.exp(drop) * half_drop ** (order - 1) / mp.factorial(order - 1)
    delta_normalizer = delta_moment * half_drop / order
    return delta_moment + delta_normalizer + delta_moment * delta_normalizer


def bound_study():
    cases = [
        Case.endpoints("quadratic-near-limit", "bound", 0, math.sqrt(2.0) * (1 - 1e-12)),
        Case.endpoints(
            "tail-near-limit", "bound", 40, 40 + 2 / (40 + math.sqrt(1602)) * (1 - 1e-12)
        ),
        Case.endpoints("cross-near-limit", "bound", -math.sqrt(2.0) * (1 - 1e-12), 0.24),
        Case.endpoints("headline-narrow", "bound", 40, 40.000001),
    ]
    rows = []
    with mp.workdps(BOUND_STUDY_DPS):
        for case in cases:
            a, b, _width, mode = mp_input(case)
            drop = (max(a * a, b * b) - mode * mode) / 2
            # The adaptive local integral and the closed form carry unrelated
            # cancellation. Their agreement must resolve the error being reported.
            true_var = mp_quadrature(case)[2]
            oracle_gap = abs(reference(case)[2] / true_var - 1)
            for order in (2, 3, 4, 6, 8, 10, 12, 14, 16):
                result = case.moments(order=order)
                mp_fixed = mp_quadrature(case, order=order)[2]
                stored_rule = mp_quadrature(case, order=order, stored_binary64_rule=True)[2]
                binary64_var = mp.mpf(float(result.variance_u))
                exact_rule_error = abs(mp_fixed - true_var) / true_var
                stored_rule_error = abs(stored_rule - mp_fixed) / true_var
                arithmetic_error = abs(binary64_var - stored_rule) / true_var
                observed_budget = exact_rule_error + stored_rule_error + arithmetic_error
                assert abs(binary64_var - true_var) / true_var <= observed_budget + mp.eps
                if exact_rule_error <= 100 * max(oracle_gap, mp.eps):
                    raise ArithmeticError(
                        f"Reference precision does not resolve {case.case_id}, order {order}"
                    )
                rel_bound = float(result.variance_quadrature_rel_bound)
                refined = refined_variance_bound(drop, order)
                assert abs(mp_fixed - true_var) / min(mp_fixed, true_var) <= refined
                if math.isfinite(rel_bound):
                    assert refined <= rel_bound
                rows.append(
                    {
                        "case_id": case.case_id,
                        "a": case.a,
                        "b": case.b,
                        "order": order,
                        "drop": float(result.log_density_drop),
                        "package_relative_bound": rel_bound,
                        "package_absolute_bound": float(result.variance_quadrature_abs_bound),
                        "refined_relative_bound": float(refined),
                        "reference_decimal_digits": BOUND_STUDY_DPS,
                        "reference_relative_crosscheck_gap": float(oracle_gap),
                        "high_precision_rule_relative_error": float(exact_rule_error),
                        "stored_rule_relative_error_component": float(stored_rule_error),
                        "arithmetic_relative_error_component": float(arithmetic_error),
                        "observed_relative_error_component_sum": float(observed_budget),
                        "binary64_relative_error_total": error_relative(
                            float(result.variance_u), true_var
                        ),
                        "binary64_vs_high_precision_rule_relative_error": error_relative(
                            float(result.variance_u), mp_fixed
                        ),
                    }
                )
    return rows


def domain_cases():
    cases = []
    # The binary64 neighbors of sqrt(2) straddle the analytical drop q = 1.
    edge = math.sqrt(2.0)
    for factor in (math.nextafter(edge, 0), edge, math.nextafter(edge, math.inf)):
        case = Case.endpoints(f"drop-boundary-{factor.hex()}", "domain", 0, factor)
        cases.append((case, None))
    cases.extend(
        [
            (Case.endpoints("equal-endpoints", "domain", 40, 40), True),
            (Case.endpoints("reversed-endpoints", "domain", 1, 0), True),
            (Case.endpoints("nonfinite-endpoints", "domain", 0, math.inf), True),
            (Case.anchored("zero-width", 40, 0), True),
        ]
    )
    rows = []
    for case, invalid in cases:
        try:
            result = case.moments()
            actual = "accepted"
            drop = float(result.log_density_drop)
        except ValueError:
            actual = "rejected"
            drop = None
        if invalid is not None:
            assert (actual == "rejected") == invalid
        true_drop = None if invalid else mp.mpf(case.b) ** 2 / 2
        rows.append(
            {
                "case_id": case.case_id,
                "a": case.a,
                "b": case.b,
                "api": case.api,
                "width": case.width,
                "exact_log_density_drop": None if true_drop is None else mp.nstr(true_drop, 40),
                "computed_drop": drop,
                "status": actual,
            }
        )
    assert rows[0]["status"] == "accepted" and rows[2]["status"] == "rejected"
    return rows


def write_csv(name, rows):
    with (HERE / name).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def describe_method(rows, prefix):
    metrics = {}
    for field in ("log_mass_abs_error", "mean_u_abs_error", "variance_u_rel_error"):
        errors = [row[f"{prefix}_{field}"] for row in rows]
        finite = [value for value in errors if value is not None and math.isfinite(value)]
        metrics[field] = {
            "finite": len(finite),
            "max": max(finite, default=None),
            "median": float(np.median(finite)) if finite else None,
        }
    return metrics


def json_float(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def summary(rows, provenance):
    grid = [row for row in rows if row["grid"] == "yes"]
    showcase = next(row for row in grid if row["a"] == 40 and row["nominal_width"] == 1e-6)
    lead = next(row for row in grid if row["a"] == 8 and row["nominal_width"] == 0.1)
    methods = ("package", "quadpack", "scipy", "scipy_truncate", "r", "stable", "apache")
    invalid = {}
    unusable = {}
    failures = {}
    for prefix in methods:
        measured = any(row[f"{prefix}_variance"] is not None for row in grid)
        failure = {"above_ceiling": 0, "nonpositive": 0, "nonfinite": 0, "rejected": 0}
        for row in grid:
            value = row[f"{prefix}_variance"]
            if prefix == "apache" and row["apache_status"] == "rejected":
                failure["rejected"] += 1
            elif value is None:
                continue
            elif not math.isfinite(value):
                failure["nonfinite"] += 1
            elif value <= 0:
                failure["nonpositive"] += 1
            elif value > row["variance_ceiling"]:
                failure["above_ceiling"] += 1
        invalid[prefix] = sum(failure.values()) - failure["rejected"] if measured else None
        unusable[prefix] = sum(failure.values()) if measured else None
        failures[prefix] = failure if measured else None
    return {
        "input_grid_cases": len(grid),
        "input_cases_total": len(rows),
        "group_counts": {
            group: sum(row["group"] == group for row in rows)
            for group in sorted({row["group"] for row in rows})
        },
        "reference_decimal_digits": REFERENCE_DPS,
        "provenance": provenance,
        "grid_impossible_variances": invalid,
        "grid_unusable_variance_outcomes": unusable,
        "grid_variance_failure_breakdown": failures,
        "grid_impossible_scipy_variances": invalid["scipy"],
        "grid_impossible_scipy_truncate_variances": invalid["scipy_truncate"],
        "grid_impossible_r_variances": invalid["r"],
        "grid_variance_max_relative_error_window": max(
            row["package_variance_rel_error"] for row in grid
        ),
        "metrics_all_rows": {prefix: describe_method(rows, prefix) for prefix in methods},
        "metrics_original_grid": {prefix: describe_method(grid, prefix) for prefix in methods},
        "apache_rejected_endpoint_cases": (
            sum(row["apache_status"] == "rejected" for row in rows)
            if provenance["apache"]
            else None
        ),
        "showcase": {key: json_float(value) for key, value in showcase.items()},
        "sloped_tail_example": {key: json_float(value) for key, value in lead.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group()
    options.add_argument(
        "--native", action="store_true", help="require all installed native comparisons"
    )
    options.add_argument(
        "--core-only", action="store_true", help="skip optional native comparisons"
    )
    args = parser.parse_args()
    with mp.workdps(REFERENCE_DPS):
        rows, provenance = accuracy_rows(make_cases(), not args.core_only, args.native)
        results = summary(rows, provenance)
        study = bound_study()
        domains = domain_cases()
        definitions = input_definitions()
        tolerances = tolerance_study()
        ratios = mass_ratio_study()
        results["headline_input_definition_relative_variance_difference"] = definitions[1][
            "relative_variance_difference_from_nominal_decimal"
        ]
    assert results["input_grid_cases"] == 81
    assert results["grid_impossible_variances"]["package"] == 0
    assert results["grid_impossible_variances"]["quadpack"] == 0
    assert results["metrics_all_rows"]["package"]["variance_u_rel_error"]["max"] < 1e-11
    write_csv("accuracy.csv", rows)
    write_csv("bound_study.csv", study)
    write_csv("domain_cases.csv", domains)
    write_csv("input_definitions.csv", definitions)
    write_csv("tolerance_study.csv", tolerances)
    write_csv("mass_ratio.csv", ratios)
    text = json.dumps(results, indent=2, allow_nan=False) + "\n"
    (HERE / "summary.json").write_text(text, encoding="utf-8")
    print(f"{len(rows)} accuracy rows, {len(study)} bound-study rows, {len(domains)} domain rows")
    print(
        "Invalid returned variances:",
        json.dumps(results["grid_impossible_variances"], sort_keys=True),
    )
    print(
        "Unusable outcomes including rejections:",
        json.dumps(results["grid_unusable_variance_outcomes"], sort_keys=True),
    )


if __name__ == "__main__":
    main()
