# -*- coding: utf-8 -*-
"""Validate Adobe's published TrueType stem table at 12 pt."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from experiments.cooltype_optical_compensation import patent_stem_adjustment
from experiments.outline_coverage_ablation import evaluate
from experiments.scan_converter_ablation import render_grid
from experiments.support_function_holdout import estimate_standard_stems
from utils.font_registry import get_font_path


def evaluate_font(root: Path, font_name: str, slug: str) -> dict:
    font_path = get_font_path(font_name)
    reference = np.asarray(Image.open(root / f"photoshop_{slug}_12pt_strong.png").convert("RGBA"))[:, :, 3]
    vertical_stem, horizontal_stem = estimate_standard_stems(font_path, 12.0)
    adjustment_x = patent_stem_adjustment(vertical_stem)
    adjustment_y = patent_stem_adjustment(horizontal_stem)
    masks = {
        "raw": render_grid(font_path, 16, font_size_pt=12.0),
        "binary": render_grid(font_path, 16, binarize_fine_grid=True, font_size_pt=12.0),
        "patent_table": render_grid(
            font_path,
            16,
            optical_adjustments_px=(adjustment_x, adjustment_x, adjustment_y, adjustment_y),
            binarize_fine_grid=True,
            font_size_pt=12.0,
        ),
    }
    result = {"vertical_stem_px": vertical_stem, "horizontal_stem_px": horizontal_stem, "adjustment_x_px": adjustment_x, "adjustment_y_px": adjustment_y}
    tests = 64 * 4 * 144
    for name, mask in masks.items():
        agreement, iou = evaluate(reference, mask)
        result[name] = {"collision_agreement": agreement, "mean_iou": iou, "probe_mismatches": round((1-agreement)*tests)}
    return result


def main() -> int:
    root = Path("tmp/cooltype_glyph_grid")
    report = {
        "discovery_arial": evaluate_font(root, "ArialMT", "arial"),
        "heldout_verdana": evaluate_font(root, "Verdana", "verdana"),
    }
    (root / "patent_table_12pt_holdout.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
