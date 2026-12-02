# -*- coding: utf-8 -*-
"""Select a downsample kernel on two fonts and verify it on held-out Verdana."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from experiments.outline_coverage_ablation import evaluate
from experiments.scan_converter_ablation import render_grid
from utils.font_registry import get_font_path


FILTERS = {
    "area": cv2.INTER_AREA,
    "linear": cv2.INTER_LINEAR,
    "cubic": cv2.INTER_CUBIC,
    "lanczos4": cv2.INTER_LANCZOS4,
}


def evaluate_font(root: Path, font_name: str, slug: str) -> dict:
    reference = np.asarray(Image.open(root / f"photoshop_{slug}_strong.png").convert("RGBA"))[:, :, 3]
    result = {}
    for name, interpolation in FILTERS.items():
        agreement, iou = evaluate(
            reference,
            render_grid(get_font_path(font_name), 8, resolve_interpolation=interpolation),
        )
        result[name] = {"collision_agreement": agreement, "mean_iou": iou}
    return result


def main() -> int:
    root = Path("tmp/cooltype_glyph_grid")
    arial = evaluate_font(root, "ArialMT", "arial")
    georgia = evaluate_font(root, "Georgia", "georgia")
    selected = max(FILTERS, key=lambda name: (
        (arial[name]["collision_agreement"] + georgia[name]["collision_agreement"]) / 2,
        (arial[name]["mean_iou"] + georgia[name]["mean_iou"]) / 2,
    ))
    verdana = evaluate_font(root, "Verdana", "verdana")
    report = {
        "train_fonts": ["ArialMT", "Georgia"],
        "heldout_font": "Verdana",
        "selected_filter": selected,
        "arial": arial,
        "georgia": georgia,
        "verdana_holdout": verdana,
        "selected": {"arial": arial[selected], "georgia": georgia[selected], "verdana": verdana[selected]},
    }
    (root / "scan_filter_holdout.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"selected_filter": selected, "selected": report["selected"], "verdana_all": verdana}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
