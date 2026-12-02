import numpy as np

from experiments.cooltype_optical_compensation import (
    adjust_high_resolution_bitmap,
    adjust_high_resolution_bitmap_directional,
    balanced_dither_pattern,
    optical_adjustment,
    patent_stem_adjustment,
    scaled_stem_width,
)


def test_scaled_stem_width_uses_quarter_pixel_quantization():
    assert scaled_stem_width(46, 1000, 26) == 1.25


def test_balanced_pattern_preserves_sum_and_adjacent_bound():
    pattern = balanced_dither_pattern(8, 5)
    assert sum(pattern) == 8
    assert max(pattern) - min(pattern) <= 1


def test_optical_adjustment_is_inverse_and_bounded():
    assert optical_adjustment(1.0, 0.4) == 0.4
    assert optical_adjustment(0.5, 0.4) == 0.5
    assert optical_adjustment(2.0, 0.4) == 0.2


def test_bitmap_adjustment_marks_transition_pixels():
    bitmap = np.zeros((4, 7), dtype=np.uint8)
    bitmap[:, 3] = 255
    adjusted = adjust_high_resolution_bitmap(bitmap, horizontal_total=4, vertical_total=0, grid_ratio=4)
    assert np.all(adjusted[:, 2:5] == 255)


def test_directional_adjustment_only_marks_requested_side():
    bitmap = np.zeros((4, 7), dtype=np.uint8)
    bitmap[:, 3] = 255
    adjusted = adjust_high_resolution_bitmap_directional(bitmap, 4, 0, 0, 0, 4)
    assert np.all(adjusted[:, 2:4] == 255)
    assert not np.any(adjusted[:, 4:])


def test_dither_phase_moves_the_adjusted_scanline():
    bitmap = np.zeros((4, 7), dtype=np.uint8)
    bitmap[:, 3] = 255
    first = adjust_high_resolution_bitmap_directional(bitmap, 1, 0, 0, 0, 4)
    shifted = adjust_high_resolution_bitmap_directional(bitmap, 1, 0, 0, 0, 4, horizontal_phase=1)
    assert not np.array_equal(first, shifted)
    assert np.count_nonzero(first) == np.count_nonzero(shifted)


def test_patent_truetype_grayscale_table():
    assert patent_stem_adjustment(0.0) == 4 / 16
    assert patent_stem_adjustment(3 / 16) == 3 / 16
    assert patent_stem_adjustment(8 / 16) == 1 / 16
    assert patent_stem_adjustment(9 / 16) == 0.0
    assert patent_stem_adjustment(2.0) == 0.0
