# -*- coding: utf-8 -*-
"""Choose a FreeType hinting policy on two fonts and verify held-out Verdana."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from core.typesetting.layout import PlacedLine
from core.typesetting.shaper import AdvancedTextShaper
from core.typesetting.style import TypesetTextStyle
from experiments.cooltype_compat_lab import GLYPH_GRID_TEXT, PHASE_COUNT
from experiments.offline_photoshop_collision_engine import HintedPhaseGlyphRenderer
from experiments.outline_coverage_ablation import evaluate
from utils.font_registry import get_font_path


MODES = ("none", "light", "normal")


def render_grid(font_path: str, mode: str) -> np.ndarray:
    canvas = np.zeros((70 * PHASE_COUNT, 80 * len(GLYPH_GRID_TEXT)), dtype=np.uint8)
    style = TypesetTextStyle(font_path=font_path, font_size_pt=30.0)
    renderer = HintedPhaseGlyphRenderer(font_path, style, dpi=72, hint_mode=mode)
    try:
        for glyph_index, text in enumerate(GLYPH_GRID_TEXT):
            atoms, _, _, _ = AdvancedTextShaper(font_path, style, dpi=72).shape_to_atoms(text, calc_tight_bounds=True)
            for phase in range(PHASE_COUNT):
                line = PlacedLine(phase * 70 + 50, glyph_index * 80 + 20 + phase / 64, atoms, sum(a.advance_px for a in atoms))
                renderer.render_line_to_buffer(line, canvas, canvas.shape[1], canvas.shape[0], 0, 0)
    finally:
        renderer.close()
    return canvas


def evaluate_font(root: Path, font_name: str, slug: str) -> dict:
    reference = np.asarray(Image.open(root / f"photoshop_{slug}_strong.png").convert("RGBA"))[:, :, 3]
    result = {}
    for mode in MODES:
        agreement, iou = evaluate(reference, render_grid(get_font_path(font_name), mode))
        result[mode] = {"collision_agreement": agreement, "mean_iou": iou}
    return result


def main() -> int:
    root = Path("tmp/cooltype_glyph_grid")
    arial = evaluate_font(root, "ArialMT", "arial")
    georgia = evaluate_font(root, "Georgia", "georgia")
    selected = max(MODES, key=lambda mode: (
        (arial[mode]["collision_agreement"] + georgia[mode]["collision_agreement"]) / 2,
        (arial[mode]["mean_iou"] + georgia[mode]["mean_iou"]) / 2,
    ))
    verdana = evaluate_font(root, "Verdana", "verdana")
    report = {
        "train_fonts": ["ArialMT", "Georgia"],
        "heldout_font": "Verdana",
        "selected_mode": selected,
        "arial": arial,
        "georgia": georgia,
        "verdana_holdout": verdana,
        "selected": {"arial": arial[selected], "georgia": georgia[selected], "verdana": verdana[selected]},
    }
    (root / "hinting_holdout.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"selected_mode": selected, "selected": report["selected"], "verdana_all": verdana}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
