# -*- coding: utf-8 -*-
"""Apply the validated patent compensation to FreeType supersampled coverage."""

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


def evaluate_font(root: Path, font_name: str, slug: str) -> dict:
    font_path = get_font_path(font_name)
    reference = np.asarray(Image.open(root / f"photoshop_{slug}_strong.png").convert("RGBA"))[:, :, 3]
    vertical_stem, horizontal_stem = estimate_standard_stems(font_path)
    x = optical_adjustment(vertical_stem, 0.05, 0.25)
    y = optical_adjustment(horizontal_stem, 0.025, 0.25)
    baseline = evaluate(reference, render_grid(font_path, 16))
    compensated = evaluate(
        reference,
        render_grid(font_path, 16, optical_adjustments_px=(x, x, y, y)),
    )
    probe_tests = 64 * 4 * 144
    return {
        "adjustments_px": [x, x, y, y],
        "baseline": {"collision_agreement": baseline[0], "mean_iou": baseline[1], "probe_mismatches": round((1.0 - baseline[0]) * probe_tests)},
        "compensated": {"collision_agreement": compensated[0], "mean_iou": compensated[1], "probe_mismatches": round((1.0 - compensated[0]) * probe_tests)},
    }


def main() -> int:
    root = Path("tmp/cooltype_glyph_grid")
    report = {
        "discovery_arial": evaluate_font(root, "ArialMT", "arial"),
        "discovery_georgia": evaluate_font(root, "Georgia", "georgia"),
        "validation": evaluate_font(root, "TimesNewRomanPSMT", "times"),
        "heldout": evaluate_font(root, "Verdana", "verdana"),
    }
    (root / "supersampled_patent_holdout.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
