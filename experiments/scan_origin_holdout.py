# -*- coding: utf-8 -*-
"""Select a font-agnostic scan resolve origin and test it on held-out Verdana."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from experiments.outline_coverage_ablation import evaluate
from experiments.scan_converter_ablation import render_grid
from utils.font_registry import get_font_path


OFFSETS = (-0.5, -0.25, -0.125, 0.0, 0.125, 0.25, 0.5)


def evaluate_font(root: Path, font_name: str, slug: str) -> dict[str, dict]:
    reference = np.asarray(Image.open(root / f"photoshop_{slug}_strong.png").convert("RGBA"))[:, :, 3]
    result = {}
    for offset in OFFSETS:
        agreement, iou = evaluate(
            reference,
            render_grid(get_font_path(font_name), 8, resolve_offset_x_px=offset),
        )
        result[str(offset)] = {"collision_agreement": agreement, "mean_iou": iou}
    return result


def main() -> int:
    root = Path("tmp/cooltype_glyph_grid")
    arial = evaluate_font(root, "ArialMT", "arial")
    georgia = evaluate_font(root, "Georgia", "georgia")
    ranked = []
    for offset in OFFSETS:
        key = str(offset)
        ranked.append((
            (arial[key]["collision_agreement"] + georgia[key]["collision_agreement"]) / 2,
            (arial[key]["mean_iou"] + georgia[key]["mean_iou"]) / 2,
            -abs(offset),
            offset,
        ))
    selected = max(ranked)[3]
    verdana = evaluate_font(root, "Verdana", "verdana")
    report = {
        "train_fonts": ["ArialMT", "Georgia"],
        "heldout_font": "Verdana",
        "selected_offset_x_px": selected,
        "arial": arial,
        "georgia": georgia,
        "verdana_holdout": verdana,
        "selected": {
            "arial": arial[str(selected)],
            "georgia": georgia[str(selected)],
            "verdana": verdana[str(selected)],
        },
    }
    output = root / "scan_origin_holdout.json"
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({
        "selected_offset_x_px": selected,
        "selected": report["selected"],
        "verdana_all": verdana,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
