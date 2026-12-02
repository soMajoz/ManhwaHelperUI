# -*- coding: utf-8 -*-
"""Can Photoshop Strong support be predicted from Photoshop Smooth alone?"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.ensemble import HistGradientBoostingClassifier

from experiments.geometry_coverage_v2 import _pixel_features
from experiments.cooltype_compat_lab import collision_probe_agreement


def load_font(root: Path, slug: str):
    smooth = np.asarray(Image.open(root / f"photoshop_{slug}_smooth.png").convert("RGBA"))[:, :, 3]
    strong = np.asarray(Image.open(root / f"photoshop_{slug}_strong.png").convert("RGBA"))[:, :, 3]
    rows = []
    for phase in range(64):
        for glyph in range(4):
            y1, y2 = phase * 70, (phase + 1) * 70
            x1, x2 = glyph * 80, (glyph + 1) * 80
            source = smooth[y1:y2, x1:x2]
            target = strong[y1:y2, x1:x2] > 0
            features, coords = _pixel_features(source, phase)
            labels = target[coords[:, 0], coords[:, 1]]
            rows.append((features, labels, coords, target, source > 0))
    return rows


def predict(model, rows, threshold: float):
    result = []
    for features, _, coords, target, smooth in rows:
        candidate = np.zeros_like(target)
        selected = coords[model.predict_proba(features)[:, 1] >= threshold]
        candidate[selected[:, 0], selected[:, 1]] = True
        result.append((target, candidate, smooth))
    return result


def score(rows, index: int) -> dict:
    matches = tests = intersections = unions = 0
    for target, prediction, smooth in rows:
        candidate = (prediction, smooth)[index]
        m, t = collision_probe_agreement(target, candidate)
        matches += m; tests += t
        intersections += int(np.count_nonzero(target & candidate))
        unions += int(np.count_nonzero(target | candidate))
    return {"collision_agreement": matches / tests, "binary_iou": intersections / unions}


def main() -> int:
    root = Path("tmp/cooltype_glyph_grid")
    train = load_font(root, "arial")
    validation = load_font(root, "georgia")
    x = np.concatenate([row[0] for row in train])
    y = np.concatenate([row[1] for row in train])
    model = HistGradientBoostingClassifier(
        max_iter=200,
        learning_rate=0.08,
        max_leaf_nodes=15,
        min_samples_leaf=30,
        l2_regularization=1.0,
        class_weight="balanced",
        random_state=2027,
    ).fit(x, y)
    ranked = []
    for threshold in np.linspace(0.1, 0.95, 18):
        metrics = score(predict(model, validation, float(threshold)), 0)
        ranked.append((metrics["collision_agreement"], metrics["binary_iou"], float(threshold)))
    threshold = max(ranked)[2]
    heldout = load_font(root, "verdana")
    train_pred, validation_pred, heldout_pred = predict(model, train, threshold), predict(model, validation, threshold), predict(model, heldout, threshold)
    report = {
        "train_font": "ArialMT",
        "validation_font": "Georgia",
        "heldout_font": "Verdana",
        "threshold": threshold,
        "train_smooth_baseline": score(train_pred, 1),
        "train_model": score(train_pred, 0),
        "validation_smooth_baseline": score(validation_pred, 1),
        "validation_model": score(validation_pred, 0),
        "heldout_smooth_baseline": score(heldout_pred, 1),
        "heldout_model": score(heldout_pred, 0),
    }
    (root / "photoshop_aa_policy_holdout.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
