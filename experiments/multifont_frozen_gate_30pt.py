# -*- coding: utf-8 -*-
"""Honest multi-font frozen-threshold gate for the 30 pt Strong atlas."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from experiments.frozen_phase_threshold_gate import evaluate_frozen, fit_thresholds
from experiments.scan_converter_ablation import render_grid
from utils.font_registry import get_font_path


DISCOVERY = (
    ("ArialMT", "arial"),
    ("Georgia", "georgia"),
    ("Impact", "impact"),
    ("ComicSansMS", "comic"),
    ("TrebuchetMS", "trebuchet"),
)


def load(root: Path, font_name: str, slug: str):
    reference = np.asarray(Image.open(root / f"photoshop_{slug}_strong.png").convert("RGBA"))[:, :, 3]
    local = render_grid(get_font_path(font_name), 16, binarize_fine_grid=True)
    return reference, local


def main() -> int:
    root = Path("tmp/cooltype_glyph_grid")
    discovery = [load(root, font, slug) for font, slug in DISCOVERY]
    discovery_reference = np.concatenate([item[0] for item in discovery], axis=1)
    discovery_local = np.concatenate([item[1] for item in discovery], axis=1)
    thresholds = fit_thresholds(discovery_reference, discovery_local)
    times = load(root, "TimesNewRomanPSMT", "times")
    verdana = load(root, "Verdana", "verdana")
    baseline = [1] * 64
    report = {
        "discovery_fonts": [font for font, _ in DISCOVERY],
        "validation_font": "TimesNewRomanPSMT",
        "heldout_font": "Verdana",
        "thresholds": thresholds,
        "discovery_frozen": evaluate_frozen(discovery_reference, discovery_local, thresholds),
        "validation_fixed_1": evaluate_frozen(*times, baseline),
        "validation_frozen": evaluate_frozen(*times, thresholds),
        "heldout_fixed_1": evaluate_frozen(*verdana, baseline),
        "heldout_frozen": evaluate_frozen(*verdana, thresholds),
    }
    (root / "multifont_frozen_gate_30pt.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "thresholds"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
