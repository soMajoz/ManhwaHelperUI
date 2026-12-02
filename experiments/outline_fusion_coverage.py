# -*- coding: utf-8 -*-
"""Fuse FreeType and independent vector coverage with strict font holdout."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from sklearn.ensemble import HistGradientBoostingClassifier

from experiments.cooltype_compat_lab import GLYPH_GRID_TEXT, PHASE_COUNT, collision_probe_agreement, render_local_glyph_phase_grid
from experiments.geometry_coverage_v2 import _pixel_features
from experiments.vector_scan_converter import render_grid as render_vector_grid
from utils.font_registry import get_font_path


def _sample_window(mask: np.ndarray, coords: np.ndarray) -> np.ndarray:
    values = mask.astype(np.float32) / 255.0
    padded = np.pad(values, 2)
    ys, xs = coords[:, 0], coords[:, 1]
    columns = [padded[ys + dy, xs + dx] for dy in range(5) for dx in range(5)]
    gx = cv2.Sobel(values, cv2.CV_32F, 1, 0, ksize=3)[ys, xs]
    gy = cv2.Sobel(values, cv2.CV_32F, 0, 1, ksize=3)[ys, xs]
    return np.column_stack(columns + [gx, gy, np.hypot(gx, gy)])


def load_font(root: Path, font_name: str, slug: str):
    font_path = get_font_path(font_name)
    reference = np.asarray(Image.open(root / f"photoshop_{slug}_strong.png").convert("RGBA"))[:, :, 3]
    freetype_grid = render_local_glyph_phase_grid(font_path, 30, 72)
    vector_grid = render_vector_grid(font_path, 16)
    rows = []
    for phase in range(PHASE_COUNT):
        for glyph_index in range(len(GLYPH_GRID_TEXT)):
            y1, y2 = phase * 70, (phase + 1) * 70
            x1, x2 = glyph_index * 80, (glyph_index + 1) * 80
            local = freetype_grid[y1:y2, x1:x2]
            vector = vector_grid[y1:y2, x1:x2]
            target = reference[y1:y2, x1:x2] > 0
            local_features, coords = _pixel_features(local, phase)
            vector_features = _sample_window(vector, coords)
            features = np.column_stack((local_features, vector_features, vector[coords[:, 0], coords[:, 1]] / 255.0))
            labels = target[coords[:, 0], coords[:, 1]]
            rows.append((features, labels, coords, target, local > 0))
    return rows


def predict(model, rows, threshold: float):
    result = []
    for features, _, coords, target, baseline in rows:
        candidate = np.zeros_like(target)
        selected = coords[model.predict_proba(features)[:, 1] >= threshold]
        candidate[selected[:, 0], selected[:, 1]] = True
        result.append((target, candidate, baseline))
    return result


def score(rows, index: int) -> dict:
    matches = tests = intersections = unions = 0
    for target, prediction, baseline in rows:
        candidate = (prediction, baseline)[index]
        m, t = collision_probe_agreement(target, candidate)
        matches += m; tests += t
        intersections += int(np.count_nonzero(target & candidate))
        unions += int(np.count_nonzero(target | candidate))
    return {"collision_agreement": matches / tests, "binary_iou": intersections / unions}


def main() -> int:
    root = Path("tmp/cooltype_glyph_grid")
    train = load_font(root, "ArialMT", "arial")
    validation = load_font(root, "Georgia", "georgia")
    x = np.concatenate([row[0] for row in train])
    y = np.concatenate([row[1] for row in train])
    model = HistGradientBoostingClassifier(
        max_iter=240,
        learning_rate=0.06,
        max_leaf_nodes=15,
        min_samples_leaf=30,
        l2_regularization=1.5,
        class_weight="balanced",
        random_state=2029,
    ).fit(x, y)
    ranked = []
    for threshold in np.linspace(0.1, 0.95, 18):
        metrics = score(predict(model, validation, float(threshold)), 0)
        ranked.append((metrics["collision_agreement"], metrics["binary_iou"], float(threshold)))
    threshold = max(ranked)[2]
    heldout = load_font(root, "Verdana", "verdana")
    train_pred = predict(model, train, threshold)
    validation_pred = predict(model, validation, threshold)
    heldout_pred = predict(model, heldout, threshold)
    report = {
        "train_font": "ArialMT",
        "validation_font": "Georgia",
        "heldout_font": "Verdana",
        "threshold": threshold,
        "feature_count": int(x.shape[1]),
        "train_baseline": score(train_pred, 1),
        "train_model": score(train_pred, 0),
        "validation_baseline": score(validation_pred, 1),
        "validation_model": score(validation_pred, 0),
        "heldout_baseline": score(heldout_pred, 1),
        "heldout_model": score(heldout_pred, 0),
    }
    (root / "outline_fusion_coverage.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
