# -*- coding: utf-8 -*-
"""Leave-one-font-out local edge classifier for CoolType support coverage."""

from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from sklearn.ensemble import HistGradientBoostingClassifier

from experiments.cooltype_compat_lab import (
    GLYPH_GRID_TEXT,
    PHASE_COUNT,
    _iou,
    render_local_glyph_phase_grid,
    tiled_collision_probe_agreement,
)
from utils.font_registry import get_font_path


TILE_W, TILE_H = 80, 70


def _pixel_features(local: np.ndarray, phase: int) -> tuple[np.ndarray, np.ndarray]:
    alpha = local.astype(np.float32) / 255.0
    support = (local > 0).astype(np.uint8)
    roi = cv2.dilate(support, np.ones((5, 5), np.uint8)) > 0
    ys, xs = np.nonzero(roi)
    padded = np.pad(alpha, 2)
    windows = [padded[ys + dy, xs + dx] for dy in range(5) for dx in range(5)]
    distance_in = cv2.distanceTransform(support, cv2.DIST_L2, 3)[ys, xs]
    distance_out = cv2.distanceTransform(1 - support, cv2.DIST_L2, 3)[ys, xs]
    gx = cv2.Sobel(alpha, cv2.CV_32F, 1, 0, ksize=3)[ys, xs]
    gy = cv2.Sobel(alpha, cv2.CV_32F, 0, 1, ksize=3)[ys, xs]
    angle = phase * 2.0 * math.pi / PHASE_COUNT
    columns = windows + [
        gx,
        gy,
        np.hypot(gx, gy),
        distance_in,
        distance_out,
        np.full(len(xs), math.sin(angle), np.float32),
        np.full(len(xs), math.cos(angle), np.float32),
        (xs.astype(np.float32) % 1.0),
        (ys.astype(np.float32) % 1.0),
    ]
    return np.column_stack(columns), np.column_stack((ys, xs))


def load_font(reference_path: Path, font_name: str):
    reference = np.asarray(Image.open(reference_path).convert("RGBA"))[:, :, 3]
    local = render_local_glyph_phase_grid(get_font_path(font_name), 30, 72)
    rows = []
    for phase in range(PHASE_COUNT):
        for glyph_index in range(len(GLYPH_GRID_TEXT)):
            y1, y2 = phase * TILE_H, (phase + 1) * TILE_H
            x1, x2 = glyph_index * TILE_W, (glyph_index + 1) * TILE_W
            src, target = local[y1:y2, x1:x2], reference[y1:y2, x1:x2] > 0
            features, coords = _pixel_features(src, phase)
            labels = target[coords[:, 0], coords[:, 1]]
            rows.append((features, labels, coords, target, src))
    return rows


def predict_tiles(model, rows, probability_threshold: float):
    output = []
    for features, _, coords, target, src in rows:
        candidate = np.zeros_like(target)
        probability = model.predict_proba(features)[:, 1]
        selected = coords[probability >= probability_threshold]
        candidate[selected[:, 0], selected[:, 1]] = True
        output.append((target, candidate, src > 0))
    return output


def score(tiles, candidate_index: int) -> dict:
    matches = tests = intersections = unions = 0
    for target, candidate, baseline in tiles:
        mask = (candidate, baseline)[candidate_index]
        m, t = tiled_collision_probe_agreement(target, mask, TILE_W)
        matches += m; tests += t
        intersections += int(np.count_nonzero(target & mask))
        unions += int(np.count_nonzero(target | mask))
    return {
        "collision_agreement": matches / tests,
        "binary_iou": intersections / unions if unions else 1.0,
    }


def main() -> int:
    root = Path("tmp/cooltype_glyph_grid")
    train_rows = load_font(root / "photoshop_arial_strong.png", "ArialMT")
    validation_rows = load_font(root / "photoshop_georgia_strong.png", "Georgia")
    x_train = np.concatenate([row[0] for row in train_rows])
    y_train = np.concatenate([row[1] for row in train_rows])
    model = HistGradientBoostingClassifier(
        max_iter=180,
        learning_rate=0.08,
        max_leaf_nodes=15,
        min_samples_leaf=30,
        l2_regularization=1.0,
        class_weight="balanced",
        random_state=2026,
    ).fit(x_train, y_train)
    ranked = []
    for threshold in np.linspace(0.1, 0.9, 17):
        metrics = score(predict_tiles(model, validation_rows, float(threshold)), 0)
        ranked.append((metrics["collision_agreement"], metrics["binary_iou"], float(threshold)))
    _, _, threshold = max(ranked)
    train_tiles = predict_tiles(model, train_rows, threshold)
    validation_tiles = predict_tiles(model, validation_rows, threshold)
    heldout_rows = load_font(root / "photoshop_verdana_strong.png", "Verdana")
    heldout_tiles = predict_tiles(model, heldout_rows, threshold)
    report = {
        "train_fonts": ["ArialMT"],
        "validation_font": "Georgia",
        "heldout_font": "Verdana",
        "training_pixels": int(len(x_train)),
        "probability_threshold": threshold,
        "train_baseline": score(train_tiles, 1),
        "train_model": score(train_tiles, 0),
        "validation_baseline": score(validation_tiles, 1),
        "validation_model": score(validation_tiles, 0),
        "heldout_baseline": score(heldout_tiles, 1),
        "heldout_model": score(heldout_tiles, 0),
    }
    output = root / "geometry_coverage_v2.json"
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
