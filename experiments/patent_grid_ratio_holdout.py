# -*- coding: utf-8 -*-
"""Select Adobe-style fine grid and compensation on validation, then hold out."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from experiments.cooltype_optical_compensation import optical_adjustment
from experiments.outline_coverage_ablation import evaluate
from experiments.support_function_holdout import estimate_standard_stems
from experiments.vector_scan_converter import render_grid
from utils.font_registry import get_font_path


GRIDS = (4, 8, 16)
STRENGTHS = (0.0, 0.025, 0.05, 0.075, 0.1)


def evaluate_case(reference, font_path: str, grid: int, strength: float) -> dict:
    vertical_stem, horizontal_stem = estimate_standard_stems(font_path)
    horizontal = optical_adjustment(vertical_stem, strength, 0.25)
    vertical = optical_adjustment(horizontal_stem, strength, 0.25)
    agreement, iou = evaluate(reference, render_grid(font_path, grid, horizontal, vertical))
    return {"collision_agreement": agreement, "mean_iou": iou}


def main() -> int:
    root = Path("tmp/cooltype_glyph_grid")
    times_path = get_font_path("TimesNewRomanPSMT")
    times_ref = np.asarray(Image.open(root / "photoshop_times_strong.png").convert("RGBA"))[:, :, 3]
    validation = {}
    for grid in GRIDS:
        for strength in STRENGTHS:
            validation[f"{grid}:{strength}"] = evaluate_case(times_ref, times_path, grid, strength)
    selected = max(validation, key=lambda key: (
        validation[key]["collision_agreement"], validation[key]["mean_iou"]
    ))
    grid_text, strength_text = selected.split(":")
    grid, strength = int(grid_text), float(strength_text)
    verdana_path = get_font_path("Verdana")
    verdana_ref = np.asarray(Image.open(root / "photoshop_verdana_strong.png").convert("RGBA"))[:, :, 3]
    heldout = evaluate_case(verdana_ref, verdana_path, grid, strength)
    heldout_baseline = evaluate_case(verdana_ref, verdana_path, grid, 0.0)
    report = {
        "validation_font": "TimesNewRomanPSMT",
        "heldout_font": "Verdana",
        "selected_grid": grid,
        "selected_strength": strength,
        "validation": validation,
        "heldout_baseline": heldout_baseline,
        "heldout_selected": heldout,
    }
    (root / "patent_grid_ratio_holdout.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "validation"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
