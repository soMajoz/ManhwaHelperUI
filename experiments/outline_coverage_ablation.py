# -*- coding: utf-8 -*-
"""Test tiny pre-raster outline expansion as a CoolType coverage model."""

from __future__ import annotations

import ctypes
import json
from pathlib import Path

import freetype
import numpy as np
from PIL import Image

from core.typesetting.layout import PlacedLine
from core.typesetting.shaper import AdvancedTextShaper
from core.typesetting.style import TypesetTextStyle
from experiments.cooltype_compat_lab import GLYPH_GRID_TEXT, PHASE_COUNT, _iou, tiled_collision_probe_agreement
from experiments.offline_photoshop_collision_engine import PhaseAwareOfflineGlyphRenderer
from utils.font_registry import get_font_path


class ExpandedOutlineRenderer(PhaseAwareOfflineGlyphRenderer):
    def __init__(self, *args, strength_26_6: int, **kwargs):
        super().__init__(*args, **kwargs)
        self.strength_26_6 = strength_26_6

    def _load_glyph_with_style(self, face, glyph_id: int) -> None:
        flags = freetype.FT_LOAD_DEFAULT | freetype.FT_LOAD_NO_HINTING | freetype.FT_LOAD_NO_BITMAP
        face.load_glyph(glyph_id, flags)
        if self.strength_26_6 and face.glyph.format == freetype.FT_GLYPH_FORMAT_OUTLINE:
            freetype.FT_Outline_Embolden(
                ctypes.byref(face.glyph.outline._FT_Outline), self.strength_26_6
            )
        face.glyph.render(freetype.FT_RENDER_MODE_NORMAL)


def render_grid(font_path: str, strength: int) -> np.ndarray:
    canvas = np.zeros((70 * PHASE_COUNT, 80 * len(GLYPH_GRID_TEXT)), dtype=np.uint8)
    style = TypesetTextStyle(font_path=font_path, font_size_pt=30.0)
    renderer = ExpandedOutlineRenderer(font_path, style, dpi=72, strength_26_6=strength)
    try:
        for glyph_index, text in enumerate(GLYPH_GRID_TEXT):
            atoms, _, _, _ = AdvancedTextShaper(font_path, style, dpi=72).shape_to_atoms(text, calc_tight_bounds=True)
            for phase in range(PHASE_COUNT):
                line = PlacedLine(phase * 70 + 50, glyph_index * 80 + 20 + phase / 64, atoms, sum(a.advance_px for a in atoms))
                renderer.render_line_to_buffer(line, canvas, canvas.shape[1], canvas.shape[0], 0, 0)
    finally:
        renderer.close()
    return canvas


def evaluate(reference: np.ndarray, local: np.ndarray) -> tuple[float, float]:
    """Oracle-only ablation: selects a threshold from the supplied reference.

    Never use this function as a holdout/parity gate. Use
    ``frozen_phase_threshold_gate.evaluate_frozen`` for independent validation.
    """
    thresholds = (1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 80, 96, 128)
    matches = tests = 0
    ious = []
    for phase in range(PHASE_COUNT):
        y = slice(phase * 70, (phase + 1) * 70)
        ref = reference[y] > 0
        ranked = []
        for threshold in thresholds:
            candidate = local[y] >= threshold
            m, t = tiled_collision_probe_agreement(ref, candidate, 80)
            ranked.append((m / t, _iou(ref, candidate), m, t))
        _, iou, m, t = max(ranked)
        matches += m; tests += t; ious.append(iou)
    return matches / tests, float(np.mean(ious))


def main() -> int:
    root = Path("tmp/cooltype_glyph_grid")
    report = {}
    for font_name, slug in (("ArialMT", "arial"), ("Georgia", "georgia"), ("Verdana", "verdana")):
        reference = np.asarray(Image.open(root / f"photoshop_{slug}_strong.png").convert("RGBA"))[:, :, 3]
        report[slug] = {}
        for strength in (0, 1, 2, 3, 4):
            agreement, iou = evaluate(reference, render_grid(get_font_path(font_name), strength))
            report[slug][str(strength)] = {"collision_agreement": agreement, "mean_iou": iou}
    output = root / "outline_coverage_ablation.json"
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
