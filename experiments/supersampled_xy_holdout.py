# -*- coding: utf-8 -*-
"""Tune patent X/Y strengths on supersampled validation and hold out Verdana."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from experiments.cooltype_optical_compensation import optical_adjustment
from experiments.outline_coverage_ablation import evaluate
from experiments.scan_converter_ablation import render_grid
from experiments.support_function_holdout import estimate_standard_stems
from utils.font_registry import get_font_path


X_STRENGTHS = (0.025, 0.05, 0.075)
Y_STRENGTHS = (0.0, 0.025, 0.05)


def evaluate_case(reference, font_path: str, strength_x: float, strength_y: float) -> dict:
    vertical_stem, horizontal_stem = estimate_standard_stems(font_path)
    x = optical_adjustment(vertical_stem, strength_x, 0.25)
    y = optical_adjustment(horizontal_stem, strength_y, 0.25) if strength_y else 0.0
    agreement, iou = evaluate(reference, render_grid(
        font_path,
        16,
        optical_adjustments_px=(x, x, y, y),
        binarize_fine_grid=True,
    ))
    tests = 64 * 4 * 144
    return {"collision_agreement": agreement, "mean_iou": iou, "probe_mismatches": round((1-agreement)*tests)}


def evaluate_raw(reference, font_path: str) -> dict:
    agreement, iou = evaluate(reference, render_grid(font_path, 16))
    tests = 64 * 4 * 144
    return {"collision_agreement": agreement, "mean_iou": iou, "probe_mismatches": round((1-agreement)*tests)}


def main() -> int:
    root = Path("tmp/cooltype_glyph_grid")
    times_path = get_font_path("TimesNewRomanPSMT")
    times_ref = np.asarray(Image.open(root / "photoshop_times_strong.png").convert("RGBA"))[:, :, 3]
    validation = {}
    for sx in X_STRENGTHS:
        for sy in Y_STRENGTHS:
            validation[f"{sx}:{sy}"] = evaluate_case(times_ref, times_path, sx, sy)
    selected = max(validation, key=lambda key: (validation[key]["collision_agreement"], validation[key]["mean_iou"]))
    sx, sy = (float(value) for value in selected.split(":"))
    verdana_path = get_font_path("Verdana")
    verdana_ref = np.asarray(Image.open(root / "photoshop_verdana_strong.png").convert("RGBA"))[:, :, 3]
    heldout_raw = evaluate_raw(verdana_ref, verdana_path)
    heldout_binary = evaluate_case(verdana_ref, verdana_path, 0.0, 0.0)
    heldout_selected = evaluate_case(verdana_ref, verdana_path, sx, sy)
    report = {
        "validation_font": "TimesNewRomanPSMT",
        "heldout_font": "Verdana",
        "selected_strength_x": sx,
        "selected_strength_y": sy,
        "validation": validation,
        "heldout_raw_supersampled": heldout_raw,
        "heldout_binary_fine_grid": heldout_binary,
        "heldout_selected": heldout_selected,
    }
    (root / "supersampled_xy_holdout.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "validation"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
