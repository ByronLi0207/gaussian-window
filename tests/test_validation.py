import csv
from pathlib import Path

import pytest

mp = pytest.importorskip("mpmath")
np = pytest.importorskip("numpy")
pytest.importorskip("scipy")

from accuracy import Case, mp_quadrature, reference
from benchmark import endpoint_arrays, package_quality, read_grid

from gaussian_window import window_moments

VALIDATION_DIR = Path(__file__).resolve().parents[1] / "validation"


@pytest.mark.parametrize("anchor", [1e18, -1e18])
def test_reference_uses_exact_width_in_extreme_tails(anchor):
    case = Case.anchored("extreme-tail", anchor, 1e-19)
    with mp.workdps(110):
        _, mean, variance, width = reference(case)
    with mp.workdps(150):
        # Integrate with the anchor as reference and avoid forming a + width.
        a, h = mp.mpf(anchor), mp.mpf(case.width)

        def density(u):
            return mp.exp(-(a * h) * u - (h * u) ** 2 / 2)

        normalizer = mp.quad(density, [0, 1])
        expected_mean = mp.quad(lambda u: u * density(u), [0, 1]) / normalizer
        expected_variance = (
            mp.quad(lambda u: (u - expected_mean) ** 2 * density(u), [0, 1]) / normalizer
        )
        assert width == h
        assert abs(mean - expected_mean) < mp.mpf("1e-100")
        assert abs(variance - expected_variance) < mp.mpf("1e-100")
        assert 0 < variance < mp.mpf(1) / 4


def test_batch_log_mass_error_is_against_unrounded_reference():
    _, rows = read_grid()
    a, b = endpoint_arrays(rows)
    result = window_moments(a, b)
    with mp.workdps(110):
        # Re-evaluate each distinct exact input without using the benchmark's CSV
        # reference values. Repeated windows share the independent calculation.
        targets = {}
        for left, right in zip(a, b, strict=True):
            key = (float(left), float(right))
            if key not in targets:
                case = Case.endpoints("test", "test", *key)
                targets[key] = mp_quadrature(case)[0]
        expected = max(
            float(abs(mp.mpf(float(estimate)) - targets[float(left), float(right)]))
            for estimate, left, right in zip(np.asarray(result.log_mass), a, b, strict=True)
        )
    quality = package_quality(rows, result)
    assert quality["finite_log_mass_abs_error_records"] == len(rows)
    assert quality["max_log_mass_abs_error"] == pytest.approx(expected, rel=1e-12, abs=0)


def test_accuracy_decimal_field_roundtrips_without_binary64_projection():
    with (VALIDATION_DIR / "accuracy.csv").open(newline="", encoding="utf-8") as stream:
        row = next(item for item in csv.DictReader(stream) if item["case_id"] == "grid-1000-1e-06")
    with mp.workdps(110):
        expected = reference(Case.endpoints("test", "test", float(row["a"]), float(row["b"])))[0]
        decimal = mp.mpf(row["reference_log_mass_decimal"])
        assert abs(decimal - expected) < mp.mpf("1e-65")
        assert mp.mpf(float(row["reference_log_mass"])) != decimal


def test_unreadable_font_uses_available_fallback(monkeypatch):
    import os
    import runpy

    matplotlib = pytest.importorskip("matplotlib")
    from matplotlib import font_manager

    matplotlib.use("Agg")
    managers = [font for font in font_manager.fontManager.ttflist if font.name.startswith("DejaVu")]
    exists = os.path.exists

    def candidate_exists(path):
        return str(path).endswith("Arial.ttf") or exists(path)

    def unusable_font(path):
        raise RuntimeError(f"Cannot load font {path}")

    monkeypatch.setattr(os.path, "exists", candidate_exists)
    monkeypatch.setattr(font_manager.fontManager, "addfont", unusable_font)
    monkeypatch.setattr(font_manager.fontManager, "ttflist", managers)
    result = runpy.run_path(str(VALIDATION_DIR / "figure_style.py"))
    assert result["SANS"] == "DejaVu Sans"
    assert result["SERIF"] == "DejaVu Serif"
