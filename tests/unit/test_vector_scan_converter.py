import numpy as np

from experiments.vector_scan_converter import render_grid
from experiments.scan_converter_ablation import render_grid as render_supersampled_grid
from utils.font_registry import get_font_path


def test_zero_directional_adjustment_preserves_scan_origin():
    font_path = get_font_path("ArialMT")
    baseline = render_grid(font_path, supersample=4)
    directional = render_grid(font_path, supersample=4, directional_adjustments_px=(0.0, 0.0, 0.0, 0.0))
    assert np.array_equal(directional, baseline)


def test_explicit_fine_grid_binarization_matches_zero_optical_adjustment():
    font_path = get_font_path("ArialMT")
    explicit = render_supersampled_grid(font_path, 4, binarize_fine_grid=True)
    legacy_equivalent = render_supersampled_grid(font_path, 4, optical_adjustments_px=(0.0, 0.0, 0.0, 0.0))
    assert np.array_equal(explicit, legacy_equivalent)
