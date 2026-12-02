# -*- coding: utf-8 -*-
"""Offline ablation: can FreeType LCD coverage explain CoolType edge support?"""

from __future__ import annotations

import argparse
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


class LCDGlyphRenderer(PhaseAwareOfflineGlyphRenderer):
    def __init__(self, *args, reduction: str = "max", vertical: bool = False, **kwargs):
        super().__init__(*args, **kwargs)
        self.reduction = reduction
        self.vertical = vertical

    def _load_glyph_with_style(self, face, glyph_id: int) -> None:
        flags = freetype.FT_LOAD_DEFAULT | freetype.FT_LOAD_NO_HINTING | freetype.FT_LOAD_NO_BITMAP
        face.load_glyph(glyph_id, flags)
        mode = freetype.FT_RENDER_MODE_LCD_V if self.vertical else freetype.FT_RENDER_MODE_LCD
        face.glyph.render(mode)

    def _blit_glyph_bitmap(self, bitmap, x0, y0, buffer, buf_w, buf_h, color_rgba) -> None:
        raw = np.asarray(bitmap.buffer, dtype=np.uint8).reshape(int(bitmap.rows), int(bitmap.pitch))[:, : int(bitmap.width)]
        if self.vertical:
            usable = raw[: raw.shape[0] // 3 * 3]
            channels = usable.reshape(usable.shape[0] // 3, 3, usable.shape[1])
            mask = self._reduce(channels, axis=1)
        else:
            usable = raw[:, : raw.shape[1] // 3 * 3]
            channels = usable.reshape(usable.shape[0], usable.shape[1] // 3, 3)
            mask = self._reduce(channels, axis=2)
        y1, x1 = max(0, y0), max(0, x0)
        y2, x2 = min(buf_h, y0 + mask.shape[0]), min(buf_w, x0 + mask.shape[1])
        if y2 <= y1 or x2 <= x1:
            return
        source = mask[y1-y0:y2-y0, x1-x0:x2-x0]
        buffer[y1:y2, x1:x2] = np.maximum(buffer[y1:y2, x1:x2], source)

    def _reduce(self, channels: np.ndarray, axis: int) -> np.ndarray:
        if self.reduction == "mean":
            return np.rint(channels.mean(axis=axis)).astype(np.uint8)
        if self.reduction == "luma":
            weights = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
            return np.rint(np.sum(channels * weights.reshape((1, 1, 3)), axis=axis)).astype(np.uint8)
        return channels.max(axis=axis).astype(np.uint8)


def render_grid(font_path: str, reduction: str, vertical: bool = False) -> np.ndarray:
    tile_w, tile_h, left, baseline = 80, 70, 20, 50
    canvas = np.zeros((tile_h * PHASE_COUNT, tile_w * len(GLYPH_GRID_TEXT)), dtype=np.uint8)
    style = TypesetTextStyle(font_path=font_path, font_size_pt=30.0)
    renderer = LCDGlyphRenderer(font_path, style, dpi=72, reduction=reduction, vertical=vertical)
    try:
        for glyph_index, glyph_text in enumerate(GLYPH_GRID_TEXT):
            atoms, _, _, _ = AdvancedTextShaper(font_path, style, dpi=72).shape_to_atoms(glyph_text, calc_tight_bounds=True)
            for phase in range(PHASE_COUNT):
                line = PlacedLine(phase * tile_h + baseline, glyph_index * tile_w + left + phase / 64.0, atoms, sum(a.advance_px for a in atoms))
                renderer.render_line_to_buffer(line, canvas, canvas.shape[1], canvas.shape[0], 0, 0)
    finally:
        renderer.close()
    return canvas


def evaluate(reference: np.ndarray, local: np.ndarray) -> dict:
    thresholds = (1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 80, 96, 128)
    matches = tests = 0
    ious: list[float] = []
    selected: list[int] = []
    for phase in range(PHASE_COUNT):
        y = slice(phase * 70, (phase + 1) * 70)
        ref = reference[y] > 0
        ranked = []
        for threshold in thresholds:
            candidate = local[y] >= threshold
            m, t = tiled_collision_probe_agreement(ref, candidate, 80)
            ranked.append((m / t, _iou(ref, candidate), threshold, m, t))
        agreement, iou, threshold, m, t = max(ranked)
        matches += m; tests += t; ious.append(iou); selected.append(threshold)
    return {"collision_agreement": matches / tests, "mean_iou": float(np.mean(ious)), "thresholds": selected}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", type=Path, default=Path("tmp/cooltype_glyph_grid/photoshop_arial_strong.png"))
    parser.add_argument("--output", type=Path, default=Path("tmp/cooltype_glyph_grid/lcd_coverage_ablation.json"))
    args = parser.parse_args()
    reference = np.asarray(Image.open(args.reference).convert("RGBA"))[:, :, 3]
    font_path = get_font_path("ArialMT")
    report = {}
    for vertical, reduction in ((False, "max"), (False, "mean"), (False, "luma"), (True, "max")):
        name = ("lcd_v_" if vertical else "lcd_") + reduction
        report[name] = evaluate(reference, render_grid(font_path, reduction, vertical))
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
