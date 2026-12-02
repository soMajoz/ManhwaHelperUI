# -*- coding: utf-8 -*-
"""Independent Bézier outline scan-converter; no FreeType bitmap coverage."""

from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import freetype
import numpy as np
from PIL import Image

from experiments.cooltype_compat_lab import GLYPH_GRID_TEXT, PHASE_COUNT
from experiments.cooltype_optical_compensation import adjust_high_resolution_bitmap_directional
from experiments.outline_coverage_ablation import evaluate
from utils.font_registry import get_font_path


def _curve_steps(points: list[np.ndarray], supersample: int) -> int:
    length = sum(float(np.linalg.norm(b - a)) for a, b in zip(points, points[1:]))
    return max(2, min(64, int(math.ceil(length * supersample / 3.0))))


def flatten_outline(outline, supersample: int) -> list[np.ndarray]:
    contours: list[list[np.ndarray]] = []
    current: list[np.ndarray] = []
    cursor = np.zeros(2, dtype=np.float64)

    def point(vector) -> np.ndarray:
        return np.array([float(vector.x) / 64.0, float(vector.y) / 64.0])

    def move_to(vector, _context) -> None:
        nonlocal current, cursor
        if current:
            contours.append(current)
        cursor = point(vector)
        current = [cursor.copy()]

    def line_to(vector, _context) -> None:
        nonlocal cursor
        cursor = point(vector)
        current.append(cursor.copy())

    def conic_to(control, vector, _context) -> None:
        nonlocal cursor
        start, middle, end = cursor.copy(), point(control), point(vector)
        steps = _curve_steps([start, middle, end], supersample)
        for index in range(1, steps + 1):
            t = index / steps
            current.append((1 - t) ** 2 * start + 2 * (1 - t) * t * middle + t * t * end)
        cursor = end

    def cubic_to(control1, control2, vector, _context) -> None:
        nonlocal cursor
        start, first, second, end = cursor.copy(), point(control1), point(control2), point(vector)
        steps = _curve_steps([start, first, second, end], supersample)
        for index in range(1, steps + 1):
            t = index / steps
            current.append(
                (1 - t) ** 3 * start
                + 3 * (1 - t) ** 2 * t * first
                + 3 * (1 - t) * t ** 2 * second
                + t ** 3 * end
            )
        cursor = end

    outline.decompose(None, move_to, line_to, conic_to, cubic_to)
    if current:
        contours.append(current)
    return [np.asarray(contour) for contour in contours if len(contour) >= 3]


def render_grid(
    font_path: str,
    supersample: int = 8,
    horizontal_adjustment_px: float = 0.0,
    vertical_adjustment_px: float = 0.0,
    directional_adjustments_px: tuple[float, float, float, float] | None = None,
    horizontal_dither_phase: int = 0,
    vertical_dither_phase: int = 0,
) -> np.ndarray:
    tile_w, tile_h, left, baseline = 80, 70, 20, 50
    canvas = np.zeros((tile_h * PHASE_COUNT, tile_w * len(GLYPH_GRID_TEXT)), dtype=np.uint8)
    face = freetype.Face(font_path)
    face.set_char_size(30 * 64, 30 * 64, 72, 72)
    matrix = freetype.Matrix(65536, 0, 0, 65536)
    flags = freetype.FT_LOAD_DEFAULT | freetype.FT_LOAD_NO_HINTING | freetype.FT_LOAD_NO_BITMAP
    for phase in range(PHASE_COUNT):
        face.set_transform(matrix, freetype.Vector(phase, 0))
        for glyph_index, glyph in enumerate(GLYPH_GRID_TEXT):
            face.load_char(glyph, flags)
            contours = flatten_outline(face.glyph.outline, supersample)
            high = np.zeros((tile_h * supersample, tile_w * supersample), dtype=np.uint8)
            polygons = []
            for contour in contours:
                xy = np.empty_like(contour)
                xy[:, 0] = (left + contour[:, 0]) * supersample
                xy[:, 1] = (baseline - contour[:, 1]) * supersample
                polygons.append(np.rint(xy).astype(np.int32))
            if polygons:
                cv2.fillPoly(high, polygons, 255, lineType=cv2.LINE_8)
            if horizontal_adjustment_px or vertical_adjustment_px or directional_adjustments_px:
                adjust_left, adjust_right, adjust_up, adjust_down = directional_adjustments_px or (
                    horizontal_adjustment_px,
                    horizontal_adjustment_px,
                    vertical_adjustment_px,
                    vertical_adjustment_px,
                )
                high = adjust_high_resolution_bitmap_directional(
                    high,
                    left_total=int(round(adjust_left * supersample * supersample)),
                    right_total=int(round(adjust_right * supersample * supersample)),
                    up_total=int(round(adjust_up * supersample * supersample)),
                    down_total=int(round(adjust_down * supersample * supersample)),
                    grid_ratio=supersample,
                    horizontal_phase=horizontal_dither_phase,
                    vertical_phase=vertical_dither_phase,
                )
            tile = cv2.resize(high, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
            y1, x1 = phase * tile_h, glyph_index * tile_w
            canvas[y1:y1 + tile_h, x1:x1 + tile_w] = tile
    return canvas


def main() -> int:
    root = Path("tmp/cooltype_glyph_grid")
    report = {}
    for font_name, slug in (("ArialMT", "arial"), ("Georgia", "georgia"), ("Verdana", "verdana")):
        reference = np.asarray(Image.open(root / f"photoshop_{slug}_strong.png").convert("RGBA"))[:, :, 3]
        report[slug] = {}
        for supersample in (4, 8, 16):
            agreement, iou = evaluate(reference, render_grid(get_font_path(font_name), supersample))
            report[slug][str(supersample)] = {"collision_agreement": agreement, "mean_iou": iou}
    (root / "vector_scan_converter.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
