"""Validation-selected collision experiment with whole-glyph runtime topology.

The existing coverage model only sees a 5x5 local window.  This experiment
adds features derived solely from its FreeType binary mask: glyph bounding
box, connected-component structure, row/column coverage and contour distance.
Photoshop data remains labels, never runtime input.  It is candidate-only
until every validation and independent holdout split has zero mismatches.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from experiments.binary_fine_grid_edge_holdout import (
    DISCOVERY, DISCOVERY_SIZES, SPARSE_DISCOVERY, load_font, load_sparse_font, predict, score,
)


DEFAULT_OUTPUT = Path("tmp/cooltype_glyph_grid/collision_global_topology_ablation.json")
THRESHOLDS = tuple(float(value) for value in np.linspace(0.5, 0.99, 20))


def topology_features(mask: np.ndarray, coords: np.ndarray) -> np.ndarray:
    """Return only whole-mask features available to the local raster runtime."""
    support = mask.astype(np.uint8)
    height, width = support.shape
    ys, xs = np.nonzero(support)
    if not len(xs):
        return np.zeros((len(coords), 17), dtype=np.float32)
    left, right, top, bottom = xs.min(), xs.max(), ys.min(), ys.max()
    box_width, box_height = max(1, right - left + 1), max(1, bottom - top + 1)
    labels, components, stats, _ = cv2.connectedComponentsWithStats(support, connectivity=8)
    component = components[coords[:, 0], coords[:, 1]]
    component_area = stats[component, cv2.CC_STAT_AREA].astype(np.float32) / float(box_width * box_height)
    component_width = stats[component, cv2.CC_STAT_WIDTH].astype(np.float32) / float(box_width)
    component_height = stats[component, cv2.CC_STAT_HEIGHT].astype(np.float32) / float(box_height)
    inside = cv2.distanceTransform(support, cv2.DIST_L2, 3)
    outside = cv2.distanceTransform(1 - support, cv2.DIST_L2, 3)
    row_coverage = support.sum(axis=1).astype(np.float32) / float(box_width)
    column_coverage = support.sum(axis=0).astype(np.float32) / float(box_height)
    y, x = coords[:, 0], coords[:, 1]
    return np.column_stack((
        (x - left) / float(box_width), (y - top) / float(box_height),
        (right - x) / float(box_width), (bottom - y) / float(box_height),
        np.full(len(coords), box_width / float(width), np.float32),
        np.full(len(coords), box_height / float(height), np.float32),
        row_coverage[y], column_coverage[x],
        inside[y, x], outside[y, x],
        component_area, component_width, component_height,
        np.full(len(coords), (labels - 1) / float(max(1, box_width * box_height)), np.float32),
        np.full(len(coords), float(np.count_nonzero(support)) / float(width * height), np.float32),
        support[y, x], np.minimum(inside[y, x], outside[y, x]),
    )).astype(np.float32)


def enrich(rows):
    return [
        (np.column_stack((features, topology_features(baseline, coords))), labels, coords, target, baseline)
        for features, labels, coords, target, baseline in rows
    ]


def _fit(rows):
    return HistGradientBoostingClassifier(
        max_iter=260, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=24,
        l2_regularization=3.0, class_weight="balanced", random_state=2041,
    ).fit(np.concatenate([row[0] for row in rows]), np.concatenate([row[1] for row in rows]))


def _mismatches(metrics: dict) -> int:
    return sum(int(value["probe_mismatches"]) for value in metrics.values())


def build_ablation(root: Path = Path("tmp/cooltype_glyph_grid"), output_path: Path = DEFAULT_OUTPUT) -> dict:
    discovery = sum((load_font(root, font, slug) for font, slug in DISCOVERY), [])
    discovery += sum((load_font(root, font, slug, size) for font, slug, size in DISCOVERY_SIZES), [])
    discovery += sum((load_sparse_font(root, font, slug) for font, slug in SPARSE_DISCOVERY), [])
    discovery = enrich(discovery)
    datasets = {
        "validation_model": enrich(load_font(root, "TimesNewRomanPSMT", "times")),
        "validation_sparse_model": enrich(load_sparse_font(root, "TimesNewRomanPSMT", "times")),
        "heldout_model": enrich(load_font(root, "Verdana", "verdana")),
        "heldout_sparse_model": enrich(load_sparse_font(root, "Verdana", "verdana")),
        "heldout_12pt_model": enrich(load_font(root, "Verdana", "verdana", 12)),
        "heldout_18pt_model": enrich(load_font(root, "Verdana", "verdana", 18)),
    }
    model = _fit(discovery)
    candidates = []
    for threshold in THRESHOLDS:
        metrics = {name: score(predict(model, rows, threshold), 0) for name, rows in datasets.items()}
        validation = _mismatches({name: metrics[name] for name in ("validation_model", "validation_sparse_model")})
        heldout = _mismatches({name: value for name, value in metrics.items() if name not in ("validation_model", "validation_sparse_model")})
        candidates.append({"threshold": threshold, "validation_mismatches": validation, "heldout_mismatches": heldout, "total_mismatches": validation + heldout, "metrics": metrics})
    selected = min(candidates, key=lambda item: (item["validation_mismatches"], item["threshold"]))
    report = {
        "schema": "cooltype-collision-global-topology-ablation-v1",
        "selection_protocol": "validation_only; Verdana holdouts not used for threshold selection",
        "runtime_features": "whole-mask bbox/component/row-column/contour topology; no Photoshop inputs",
        "selected_candidate": selected,
        "decision": "accepted_zero_mismatch_candidate" if selected["total_mismatches"] == 0 else "rejected_nonzero_global_topology_candidate",
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(build_ablation(), indent=2))
