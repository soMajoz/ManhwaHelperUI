# -*- coding: utf-8 -*-
"""Fit patent-style inverse-stem optical compensation with strict holdouts."""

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


STRENGTHS = (0.0, 0.05, 0.1, 0.15, 0.2, 0.3)


def evaluate_font(root: Path, font_name: str, slug: str) -> dict:
    font_path = get_font_path(font_name)
    reference = np.asarray(Image.open(root / f"photoshop_{slug}_strong.png").convert("RGBA"))[:, :, 3]
    vertical_stem, horizontal_stem = estimate_standard_stems(font_path)
    result = {}
    for strength in STRENGTHS:
        horizontal = optical_adjustment(vertical_stem, strength, maximum_px=0.25)
        vertical = optical_adjustment(horizontal_stem, strength, maximum_px=0.25)
        agreement, iou = evaluate(
            reference,
            render_grid(
                font_path,
                supersample=16,
                horizontal_adjustment_px=horizontal,
                vertical_adjustment_px=vertical,
            ),
        )
        result[str(strength)] = {
            "collision_agreement": agreement,
            "mean_iou": iou,
            "horizontal_adjustment_px": horizontal,
            "vertical_adjustment_px": vertical,
        }
    return result


def main() -> int:
    root = Path("tmp/cooltype_glyph_grid")
    discovery_specs = (
        ("ArialMT", "arial"),
        ("Georgia", "georgia"),
        ("Impact", "impact"),
        ("ComicSansMS", "comic"),
    )
    discovery = {slug: evaluate_font(root, font, slug) for font, slug in discovery_specs}
    validation = evaluate_font(root, "TimesNewRomanPSMT", "times")
    selected = max(STRENGTHS, key=lambda strength: (
        validation[str(strength)]["collision_agreement"],
        validation[str(strength)]["mean_iou"],
    ))
    heldout = evaluate_font(root, "Verdana", "verdana")
    key = str(selected)
    report = {
        "discovery_fonts": [font for font, _ in discovery_specs],
        "validation_font": "TimesNewRomanPSMT",
        "heldout_font": "Verdana",
        "selected_strength": selected,
        "discovery": discovery,
        "validation": validation,
        "heldout": heldout,
        "selected": {
            "discovery_mean": float(np.mean([result[key]["collision_agreement"] for result in discovery.values()])),
            "validation": validation[key],
            "heldout": heldout[key],
        },
    }
    (root / "patent_optical_compensation_holdout.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"selected_strength": selected, "selected": report["selected"], "validation_all": validation, "heldout_all": heldout}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
