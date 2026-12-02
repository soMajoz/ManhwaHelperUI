# -*- coding: utf-8 -*-
"""Select one of Adobe's four-direction optical compensation profiles."""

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


PROFILES = {
    "none": (0, 0, 0, 0),
    "all": (1, 1, 1, 1),
    "horizontal": (1, 1, 0, 0),
    "vertical": (0, 0, 1, 1),
    "left": (1, 0, 0, 0),
    "right": (0, 1, 0, 0),
    "up": (0, 0, 1, 0),
    "down": (0, 0, 0, 1),
    "left_up": (1, 0, 1, 0),
    "right_up": (0, 1, 1, 0),
    "left_down": (1, 0, 0, 1),
    "right_down": (0, 1, 0, 1),
}


def evaluate_profile(reference, font_path: str, profile: tuple[int, int, int, int]) -> dict:
    vertical_stem, horizontal_stem = estimate_standard_stems(font_path)
    x = optical_adjustment(vertical_stem, 0.025, 0.25)
    y = optical_adjustment(horizontal_stem, 0.025, 0.25)
    left, right, up, down = profile
    adjustments = (left * x, right * x, up * y, down * y)
    mask = render_grid(font_path, 16, directional_adjustments_px=adjustments)
    agreement, iou = evaluate(reference, mask)
    return {"collision_agreement": agreement, "mean_iou": iou, "adjustments_px": adjustments}


def main() -> int:
    root = Path("tmp/cooltype_glyph_grid")
    times_path = get_font_path("TimesNewRomanPSMT")
    times_ref = np.asarray(Image.open(root / "photoshop_times_strong.png").convert("RGBA"))[:, :, 3]
    validation = {name: evaluate_profile(times_ref, times_path, profile) for name, profile in PROFILES.items()}
    selected = max(validation, key=lambda name: (validation[name]["collision_agreement"], validation[name]["mean_iou"]))
    verdana_path = get_font_path("Verdana")
    verdana_ref = np.asarray(Image.open(root / "photoshop_verdana_strong.png").convert("RGBA"))[:, :, 3]
    heldout_baseline = evaluate_profile(verdana_ref, verdana_path, PROFILES["none"])
    heldout_selected = evaluate_profile(verdana_ref, verdana_path, PROFILES[selected])
    report = {
        "validation_font": "TimesNewRomanPSMT",
        "heldout_font": "Verdana",
        "strength": 0.025,
        "selected_profile": selected,
        "validation": validation,
        "heldout_baseline": heldout_baseline,
        "heldout_selected": heldout_selected,
    }
    (root / "patent_directional_holdout.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "validation"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
