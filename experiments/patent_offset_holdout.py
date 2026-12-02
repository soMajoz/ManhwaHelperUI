# -*- coding: utf-8 -*-
"""Test the patent's one-fine-pixel pre-adjustment raster offset."""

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


OFFSETS = (-1 / 16, 0.0, 1 / 16)


def evaluate_case(reference, font_path: str, offset_x: float, offset_y: float) -> dict:
    vertical_stem, _ = estimate_standard_stems(font_path)
    x = optical_adjustment(vertical_stem, 0.05, 0.25)
    mask = render_grid(
        font_path,
        16,
        resolve_offset_x_px=offset_x,
        resolve_offset_y_px=offset_y,
        optical_adjustments_px=(x, x, 0.0, 0.0),
        binarize_fine_grid=True,
    )
    agreement, iou = evaluate(reference, mask)
    tests = 64 * 4 * 144
    return {"collision_agreement": agreement, "mean_iou": iou, "probe_mismatches": round((1-agreement)*tests)}


def main() -> int:
    root = Path("tmp/cooltype_glyph_grid")
    times_path = get_font_path("TimesNewRomanPSMT")
    times_ref = np.asarray(Image.open(root / "photoshop_times_strong.png").convert("RGBA"))[:, :, 3]
    validation = {}
    for offset_x in OFFSETS:
        for offset_y in OFFSETS:
            validation[f"{offset_x}:{offset_y}"] = evaluate_case(times_ref, times_path, offset_x, offset_y)
    selected = max(validation, key=lambda key: (validation[key]["collision_agreement"], validation[key]["mean_iou"]))
    offset_x, offset_y = (float(value) for value in selected.split(":"))
    verdana_path = get_font_path("Verdana")
    verdana_ref = np.asarray(Image.open(root / "photoshop_verdana_strong.png").convert("RGBA"))[:, :, 3]
    heldout = evaluate_case(verdana_ref, verdana_path, offset_x, offset_y)
    report = {
        "validation_font": "TimesNewRomanPSMT",
        "heldout_font": "Verdana",
        "selected_offset_x_px": offset_x,
        "selected_offset_y_px": offset_y,
        "validation": validation,
        "heldout": heldout,
    }
    (root / "patent_offset_holdout.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "validation"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
