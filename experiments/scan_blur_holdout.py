# -*- coding: utf-8 -*-
"""Select a font-agnostic prefilter width and verify it on held-out Verdana."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from experiments.outline_coverage_ablation import evaluate
from experiments.scan_converter_ablation import render_grid
from utils.font_registry import get_font_path


SIGMAS = (0.0, 0.0625, 0.125, 0.1875, 0.25)


def evaluate_font(root: Path, font_name: str, slug: str) -> dict:
    reference = np.asarray(Image.open(root / f"photoshop_{slug}_strong.png").convert("RGBA"))[:, :, 3]
    result = {}
    for sigma in SIGMAS:
        agreement, iou = evaluate(
            reference,
            render_grid(get_font_path(font_name), 8, resolve_blur_sigma_px=sigma),
        )
        result[str(sigma)] = {"collision_agreement": agreement, "mean_iou": iou}
    return result


def main() -> int:
    root = Path("tmp/cooltype_glyph_grid")
    arial = evaluate_font(root, "ArialMT", "arial")
    georgia = evaluate_font(root, "Georgia", "georgia")
    selected = max(SIGMAS, key=lambda sigma: (
        (arial[str(sigma)]["collision_agreement"] + georgia[str(sigma)]["collision_agreement"]) / 2,
        (arial[str(sigma)]["mean_iou"] + georgia[str(sigma)]["mean_iou"]) / 2,
    ))
    verdana = evaluate_font(root, "Verdana", "verdana")
    key = str(selected)
    report = {
        "train_fonts": ["ArialMT", "Georgia"],
        "heldout_font": "Verdana",
        "selected_sigma_px": selected,
        "arial": arial,
        "georgia": georgia,
        "verdana_holdout": verdana,
        "selected": {"arial": arial[key], "georgia": georgia[key], "verdana": verdana[key]},
    }
    (root / "scan_blur_holdout.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"selected_sigma_px": selected, "selected": report["selected"], "verdana_all": verdana}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
