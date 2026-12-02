# -*- coding: utf-8 -*-
"""Select independent X/Y compensation and fine-grid dither phases."""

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


STRENGTHS = (0.0, 0.025, 0.05)
PHASES = (0, 4, 8, 12)


def evaluate_case(reference, font_path: str, strength_x: float, strength_y: float, phase_x: int, phase_y: int) -> dict:
    vertical_stem, horizontal_stem = estimate_standard_stems(font_path)
    adjustment_x = optical_adjustment(vertical_stem, strength_x, 0.25)
    adjustment_y = optical_adjustment(horizontal_stem, strength_y, 0.25)
    mask = render_grid(
        font_path,
        supersample=16,
        directional_adjustments_px=(adjustment_x, adjustment_x, adjustment_y, adjustment_y),
        horizontal_dither_phase=phase_x,
        vertical_dither_phase=phase_y,
    )
    agreement, iou = evaluate(reference, mask)
    return {"collision_agreement": agreement, "mean_iou": iou}


def main() -> int:
    root = Path("tmp/cooltype_glyph_grid")
    times_path = get_font_path("TimesNewRomanPSMT")
    times_ref = np.asarray(Image.open(root / "photoshop_times_strong.png").convert("RGBA"))[:, :, 3]
    strengths = {}
    for strength_x in STRENGTHS:
        for strength_y in STRENGTHS:
            key = f"{strength_x}:{strength_y}"
            strengths[key] = evaluate_case(times_ref, times_path, strength_x, strength_y, 0, 0)
    selected_strengths = max(strengths, key=lambda key: (
        strengths[key]["collision_agreement"], strengths[key]["mean_iou"]
    ))
    strength_x, strength_y = (float(value) for value in selected_strengths.split(":"))
    phases = {}
    for phase_x in PHASES:
        for phase_y in PHASES:
            key = f"{phase_x}:{phase_y}"
            phases[key] = evaluate_case(times_ref, times_path, strength_x, strength_y, phase_x, phase_y)
    selected_phases = max(phases, key=lambda key: (
        phases[key]["collision_agreement"], phases[key]["mean_iou"]
    ))
    phase_x, phase_y = (int(value) for value in selected_phases.split(":"))
    verdana_path = get_font_path("Verdana")
    verdana_ref = np.asarray(Image.open(root / "photoshop_verdana_strong.png").convert("RGBA"))[:, :, 3]
    heldout_baseline = evaluate_case(verdana_ref, verdana_path, 0, 0, 0, 0)
    heldout_selected = evaluate_case(verdana_ref, verdana_path, strength_x, strength_y, phase_x, phase_y)
    report = {
        "validation_font": "TimesNewRomanPSMT",
        "heldout_font": "Verdana",
        "selected_strength_x": strength_x,
        "selected_strength_y": strength_y,
        "selected_phase_x": phase_x,
        "selected_phase_y": phase_y,
        "strength_search": strengths,
        "phase_search": phases,
        "heldout_baseline": heldout_baseline,
        "heldout_selected": heldout_selected,
    }
    (root / "patent_xy_phase_holdout.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if not key.endswith("search")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
