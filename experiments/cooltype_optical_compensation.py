# -*- coding: utf-8 -*-
"""Patent-informed high-resolution optical compensation primitives.

Based on Adobe US7719536B2 / US7580039B2. This remains an isolated research
implementation and is not used by the application runtime.
"""

from __future__ import annotations

import numpy as np


# Adobe US7719536B2, FIG. 8D: TrueType gray-scale, values in 1/16 px.
TRUETYPE_GRAYSCALE_ADJUSTMENT_16THS = (4, 4, 4, 3, 2, 2, 1, 1, 1, 0)
# FIG. 8E: TrueType sub-pixel rendering, values in 1/16 px.
TRUETYPE_SUBPIXEL_ADJUSTMENT_16THS = (3, 3, 3, 3, 3, 2, 2, 2, 2, 2, 2, 1, 1, 0)


def patent_stem_adjustment(stem_width_px: float, subpixel: bool = False) -> float:
    """Look up Adobe's published TrueType adjustment table."""
    if stem_width_px < 0:
        raise ValueError("stem_width_px must be non-negative")
    table = TRUETYPE_SUBPIXEL_ADJUSTMENT_16THS if subpixel else TRUETYPE_GRAYSCALE_ADJUSTMENT_16THS
    scaled_16ths = int(round(float(stem_width_px) * 16.0))
    adjustment_16ths = table[scaled_16ths] if scaled_16ths < len(table) else 0
    return adjustment_16ths / 16.0


def scaled_stem_width(stem_units: float, units_per_em: float, ppem: float) -> float:
    """Scale a font stem and quantize it to the documented quarter pixel."""
    if units_per_em <= 0 or ppem <= 0:
        raise ValueError("units_per_em and ppem must be positive")
    pixels = float(stem_units) / float(units_per_em) * float(ppem)
    return round(pixels * 4.0) / 4.0


def optical_adjustment(stem_width_px: float, strength: float, maximum_px: float = 0.5) -> float:
    """Inverse-width optical compensation, constrained to a safe maximum."""
    if stem_width_px <= 0 or strength < 0 or maximum_px < 0:
        raise ValueError("width must be positive and adjustment parameters non-negative")
    return min(float(maximum_px), float(strength) / float(stem_width_px))


def balanced_dither_pattern(total_fine_pixels: int, rows_per_device_pixel: int) -> tuple[int, ...]:
    """Distribute adjustment so adjacent scanlines differ by at most one pixel."""
    if rows_per_device_pixel <= 0:
        raise ValueError("rows_per_device_pixel must be positive")
    sign = -1 if total_fine_pixels < 0 else 1
    total = abs(int(total_fine_pixels))
    base, remainder = divmod(total, rows_per_device_pixel)
    pattern = []
    error = 0
    for _ in range(rows_per_device_pixel):
        value = base
        error += remainder
        if error >= rows_per_device_pixel:
            value += 1
            error -= rows_per_device_pixel
        pattern.append(sign * value)
    return tuple(pattern)


def adjust_high_resolution_bitmap(
    bitmap: np.ndarray,
    horizontal_total: int,
    vertical_total: int,
    grid_ratio: int,
) -> np.ndarray:
    """Mark/erase fine pixels at each row/column transition using dither patterns."""
    return adjust_high_resolution_bitmap_directional(
        bitmap,
        left_total=horizontal_total,
        right_total=horizontal_total,
        up_total=vertical_total,
        down_total=vertical_total,
        grid_ratio=grid_ratio,
    )


def adjust_high_resolution_bitmap_directional(
    bitmap: np.ndarray,
    left_total: int,
    right_total: int,
    up_total: int,
    down_total: int,
    grid_ratio: int,
    horizontal_phase: int = 0,
    vertical_phase: int = 0,
) -> np.ndarray:
    """Apply independent transition adjustments in the four cardinal directions."""
    if bitmap.ndim != 2:
        raise ValueError("bitmap must be two-dimensional")
    source = bitmap > 0
    result = source.copy()
    left = balanced_dither_pattern(left_total, grid_ratio)
    right = balanced_dither_pattern(right_total, grid_ratio)
    up = balanced_dither_pattern(up_total, grid_ratio)
    down = balanced_dither_pattern(down_total, grid_ratio)
    for y in range(result.shape[0]):
        index = (y + int(horizontal_phase)) % grid_ratio
        result[y] = _adjust_line_directional(result[y], left[index], right[index])
    for x in range(result.shape[1]):
        index = (x + int(vertical_phase)) % grid_ratio
        result[:, x] = _adjust_line_directional(result[:, x], up[index], down[index])
    return result.astype(np.uint8) * 255


def _adjust_line(line: np.ndarray, amount: int) -> np.ndarray:
    return _adjust_line_directional(line, amount, amount)


def _adjust_line_directional(line: np.ndarray, negative_side: int, positive_side: int) -> np.ndarray:
    adjusted = line.copy()
    for amount, negative in ((int(negative_side), True), (int(positive_side), False)):
        for shift in range(1, abs(amount) + 1):
            shifted = np.zeros_like(line)
            if negative:
                shifted[:-shift] = line[shift:]
            else:
                shifted[shift:] = line[:-shift]
            if amount > 0:
                adjusted |= shifted
            else:
                adjusted &= shifted
    return adjusted
