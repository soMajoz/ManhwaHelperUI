# -*- coding: utf-8 -*-
"""Learn phase-only scan-converter settings and verify them on a fresh font."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from experiments.cooltype_compat_lab import PHASE_COUNT, _iou, tiled_collision_probe_agreement
from experiments.scan_converter_ablation import render_grid
from utils.font_registry import get_font_path


SUPERSAMPLES = (2, 4, 8, 16)
THRESHOLDS = (1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 80, 96, 128)


def load(font_name: str, slug: str, root: Path):
    reference = np.asarray(Image.open(root / f"photoshop_{slug}_strong.png").convert("RGBA"))[:, :, 3]
    grids = {ss: render_grid(get_font_path(font_name), ss) for ss in SUPERSAMPLES}
    return reference, grids


def learn_phase_model(samples) -> list[dict]:
    model = []
    for phase in range(PHASE_COUNT):
        y = slice(phase * 70, (phase + 1) * 70)
        ranked = []
        for ss in SUPERSAMPLES:
            for threshold in THRESHOLDS:
                matches = tests = 0
                ious = []
                for reference, grids in samples:
                    target = reference[y] > 0
                    candidate = grids[ss][y] >= threshold
                    m, t = tiled_collision_probe_agreement(target, candidate, 80)
                    matches += m; tests += t; ious.append(_iou(target, candidate))
                ranked.append((matches / tests, float(np.mean(ious)), -ss, ss, threshold))
        best = max(ranked)
        model.append({"supersample": best[3], "threshold": best[4]})
    return model


def evaluate(sample, model) -> dict:
    reference, grids = sample
    matches = tests = 0
    ious = []
    failures = 0
    for phase, setting in enumerate(model):
        y = slice(phase * 70, (phase + 1) * 70)
        target = reference[y] > 0
        candidate = grids[setting["supersample"]][y] >= setting["threshold"]
        m, t = tiled_collision_probe_agreement(target, candidate, 80)
        matches += m; tests += t; ious.append(_iou(target, candidate))
        failures += int(m != t)
    return {"collision_agreement": matches / tests, "mean_iou": float(np.mean(ious)), "failing_phases": failures}


def main() -> int:
    root = Path("tmp/cooltype_glyph_grid")
    arial = load("ArialMT", "arial", root)
    georgia = load("Georgia", "georgia", root)
    model = learn_phase_model([arial, georgia])
    verdana = load("Verdana", "verdana", root)
    report = {
        "train_fonts": ["ArialMT", "Georgia"],
        "heldout_font": "Verdana",
        "model": model,
        "arial": evaluate(arial, model),
        "georgia": evaluate(georgia, model),
        "verdana_holdout": evaluate(verdana, model),
    }
    output = root / "scan_converter_phase_holdout.json"
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "model"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
