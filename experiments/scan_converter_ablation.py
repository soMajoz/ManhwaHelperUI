# -*- coding: utf-8 -*-
"""Evaluate high-resolution outline scan conversion against CoolType Strong."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import cv2
from PIL import Image

from core.typesetting.layout import PlacedLine
from core.typesetting.shaper import AdvancedTextShaper
from core.typesetting.style import TypesetTextStyle
from experiments.cooltype_compat_lab import GLYPH_GRID_TEXT, PHASE_COUNT, SPARSE_GLYPH_GRID_TEXT, SPARSE_PHASES
from experiments.offline_photoshop_collision_engine import SupersampledPhaseGlyphRenderer
from experiments.outline_coverage_ablation import evaluate
from utils.font_registry import get_font_path


def render_grid(
    font_path: str,
    supersample: int,
    resolve_offset_x_px: float = 0.0,
    resolve_offset_y_px: float = 0.0,
    resolve_interpolation: int = cv2.INTER_AREA,
    resolve_blur_sigma_px: float = 0.0,
    optical_adjustments_px: tuple[float, float, float, float] | None = None,
    binarize_fine_grid: bool = False,
    horizontal_dither_phase: int = 0,
    vertical_dither_phase: int = 0,
    font_size_pt: float = 30.0,
) -> np.ndarray:
    canvas = np.zeros((70 * PHASE_COUNT, 80 * len(GLYPH_GRID_TEXT)), dtype=np.uint8)
    style = TypesetTextStyle(font_path=font_path, font_size_pt=font_size_pt)
    renderer = SupersampledPhaseGlyphRenderer(
        font_path,
        style,
        dpi=72,
        supersample=supersample,
        resolve_offset_x_px=resolve_offset_x_px,
        resolve_offset_y_px=resolve_offset_y_px,
        resolve_interpolation=resolve_interpolation,
        resolve_blur_sigma_px=resolve_blur_sigma_px,
        optical_adjustments_px=optical_adjustments_px,
        binarize_fine_grid=binarize_fine_grid,
        horizontal_dither_phase=horizontal_dither_phase,
        vertical_dither_phase=vertical_dither_phase,
    )
    try:
        for glyph_index, text in enumerate(GLYPH_GRID_TEXT):
            atoms, _, _, _ = AdvancedTextShaper(font_path, style, dpi=72).shape_to_atoms(text, calc_tight_bounds=True)
            for phase in range(PHASE_COUNT):
                line = PlacedLine(phase * 70 + 50, glyph_index * 80 + 20 + phase / 64, atoms, sum(a.advance_px for a in atoms))
                renderer.render_line_to_buffer(line, canvas, canvas.shape[1], canvas.shape[0], 0, 0)
    finally:
        renderer.close()
    return canvas


def render_sparse_grid(
    font_path: str,
    supersample: int = 16,
    binarize_fine_grid: bool = True,
    font_size_pt: float = 30.0,
) -> np.ndarray:
    tile_w, tile_h, left, baseline = 80, 70, 20, 50
    canvas = np.zeros((tile_h * len(SPARSE_PHASES), tile_w * len(SPARSE_GLYPH_GRID_TEXT)), dtype=np.uint8)
    style = TypesetTextStyle(font_path=font_path, font_size_pt=font_size_pt)
    renderer = SupersampledPhaseGlyphRenderer(
        font_path,
        style,
        dpi=72,
        supersample=supersample,
        binarize_fine_grid=binarize_fine_grid,
    )
    try:
        for glyph_index, text in enumerate(SPARSE_GLYPH_GRID_TEXT):
            atoms, _, _, _ = AdvancedTextShaper(font_path, style, dpi=72).shape_to_atoms(text, calc_tight_bounds=True)
            for row, phase in enumerate(SPARSE_PHASES):
                line = PlacedLine(row * tile_h + baseline, glyph_index * tile_w + left + phase / 64, atoms, sum(a.advance_px for a in atoms))
                renderer.render_line_to_buffer(line, canvas, canvas.shape[1], canvas.shape[0], 0, 0)
    finally:
        renderer.close()
    return canvas


def main() -> int:
    root = Path("tmp/cooltype_glyph_grid")
    report = {}
    for font_name, slug in (("ArialMT", "arial"), ("Georgia", "georgia"), ("Verdana", "verdana")):
        reference = np.asarray(Image.open(root / f"photoshop_{slug}_strong.png").convert("RGBA"))[:, :, 3]
        report[slug] = {}
        for supersample in (2, 4, 8, 16):
            agreement, iou = evaluate(reference, render_grid(get_font_path(font_name), supersample))
            report[slug][str(supersample)] = {"collision_agreement": agreement, "mean_iou": iou}
    output = root / "scan_converter_ablation.json"
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
