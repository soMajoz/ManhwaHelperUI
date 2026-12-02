# -*- coding: utf-8 -*-
"""Fit phase thresholds on discovery data and freeze them for font holdout."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from experiments.cooltype_compat_lab import PHASE_COUNT, _iou, tiled_collision_probe_agreement
from experiments.scan_converter_ablation import render_grid
from utils.font_registry import get_font_path


THRESHOLDS = (1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 80, 96, 128)


def fit_thresholds(reference: np.ndarray, local: np.ndarray) -> list[int]:
    selected = []
    for phase in range(PHASE_COUNT):
        y = slice(phase * 70, (phase + 1) * 70)
        target = reference[y] > 0
        ranked = []
        for threshold in THRESHOLDS:
            candidate = local[y] >= threshold
            matches, tests = tiled_collision_probe_agreement(target, candidate, 80)
            ranked.append((matches / tests, _iou(target, candidate), -threshold, threshold))
        selected.append(max(ranked)[3])
    return selected


def evaluate_frozen(reference: np.ndarray, local: np.ndarray, thresholds: list[int]) -> dict:
    if len(thresholds) != PHASE_COUNT:
        raise ValueError("exactly 64 frozen thresholds are required")
    matches = tests = intersections = unions = 0
    for phase, threshold in enumerate(thresholds):
        y = slice(phase * 70, (phase + 1) * 70)
        target = reference[y] > 0
        candidate = local[y] >= threshold
        m, t = tiled_collision_probe_agreement(target, candidate, 80)
        matches += m; tests += t
        intersections += int(np.count_nonzero(target & candidate))
        unions += int(np.count_nonzero(target | candidate))
    return {
        "collision_agreement": matches / tests,
        "probe_matches": matches,
        "probe_tests": tests,
        "probe_mismatches": tests - matches,
        "binary_iou": intersections / unions,
    }


def main() -> int:
    root = Path("tmp/cooltype_glyph_grid")
    discovery_ref = np.asarray(Image.open(root / "photoshop_arial_12pt_strong.png").convert("RGBA"))[:, :, 3]
    discovery_local = render_grid(get_font_path("ArialMT"), 16, binarize_fine_grid=True, font_size_pt=12)
    thresholds = fit_thresholds(discovery_ref, discovery_local)
    heldout_ref = np.asarray(Image.open(root / "photoshop_verdana_12pt_strong.png").convert("RGBA"))[:, :, 3]
    heldout_local = render_grid(get_font_path("Verdana"), 16, binarize_fine_grid=True, font_size_pt=12)
    report = {
        "discovery_font": "ArialMT",
        "heldout_font": "Verdana",
        "font_size_pt": 12,
        "thresholds": thresholds,
        "discovery": evaluate_frozen(discovery_ref, discovery_local, thresholds),
        "heldout": evaluate_frozen(heldout_ref, heldout_local, thresholds),
    }
    (root / "frozen_phase_threshold_12pt.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "thresholds"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
