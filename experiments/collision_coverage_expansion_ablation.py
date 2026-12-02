"""Evaluate glyph-specific mask expansion candidates on heldout splits.

This remains an offline experiment.  It reuses the same binary fine-grid model
as ``binary_fine_grid_edge_holdout`` and tests tiny local mask expansions only
for glyphs that the coverage-gap plan marked as pure ``model_too_small``.
No result from this module is allowed into runtime unless it reaches zero
mismatch and does not regress any independent split.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from experiments.binary_fine_grid_edge_holdout import (
    DISCOVERY,
    DISCOVERY_SIZES,
    SPARSE_DISCOVERY,
    load_font,
    load_sparse_font,
    predict,
    score,
)
from experiments.cooltype_compat_lab import GLYPH_GRID_TEXT, SPARSE_GLYPH_GRID_TEXT


DEFAULT_OUTPUT = Path("tmp/cooltype_glyph_grid/collision_coverage_expansion_ablation.json")
DEFAULT_GAP_PLAN = Path("tmp/cooltype_glyph_grid/collision_coverage_gap_plan.json")


def expand_mask(mask: np.ndarray, *, left: int = 0, right: int = 0, top: int = 0, bottom: int = 0) -> np.ndarray:
    expanded = mask.copy()
    frontier = mask.copy()
    for _ in range(left):
        shifted = np.zeros_like(mask)
        shifted[:, :-1] = frontier[:, 1:]
        expanded |= shifted
        frontier = shifted
    frontier = mask.copy()
    for _ in range(right):
        shifted = np.zeros_like(mask)
        shifted[:, 1:] = frontier[:, :-1]
        expanded |= shifted
        frontier = shifted
    frontier = mask.copy()
    for _ in range(top):
        shifted = np.zeros_like(mask)
        shifted[:-1, :] = frontier[1:, :]
        expanded |= shifted
        frontier = shifted
    frontier = mask.copy()
    for _ in range(bottom):
        shifted = np.zeros_like(mask)
        shifted[1:, :] = frontier[:-1, :]
        expanded |= shifted
        frontier = shifted
    return expanded


def glyph_for_tile(tile_index: int, *, sparse: bool) -> str:
    glyphs = SPARSE_GLYPH_GRID_TEXT if sparse else GLYPH_GRID_TEXT
    return glyphs[tile_index % len(glyphs)]


def apply_expansion_route(
    rows: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    route: dict[str, dict[str, int]],
    *,
    sparse: bool,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    output = []
    for tile_index, (target, prediction, baseline) in enumerate(rows):
        glyph = glyph_for_tile(tile_index, sparse=sparse)
        expansion = route.get(glyph)
        if expansion:
            prediction = expand_mask(
                prediction,
                left=int(expansion.get("left", 0)),
                right=int(expansion.get("right", 0)),
                top=int(expansion.get("top", 0)),
                bottom=int(expansion.get("bottom", 0)),
            )
        output.append((target, prediction, baseline))
    return output


def _total_mismatches(metrics: dict[str, dict[str, Any]]) -> int:
    return sum(int(item.get("probe_mismatches", 0)) for item in metrics.values())


def _safe_candidate_glyphs(plan_path: Path = DEFAULT_GAP_PLAN) -> list[str]:
    if not plan_path.exists():
        return []
    data = json.loads(plan_path.read_text(encoding="utf-8"))
    candidates = data.get("candidates", [])
    if not isinstance(candidates, list):
        return []
    return [str(item["glyph"]) for item in candidates if isinstance(item, dict) and item.get("glyph")]


def _candidate_routes(glyphs: list[str]) -> list[dict[str, Any]]:
    routes: list[dict[str, Any]] = []
    for glyph in glyphs:
        routes.extend([
            {"name": f"{glyph}_left1", "route": {glyph: {"left": 1}}},
            {"name": f"{glyph}_right1", "route": {glyph: {"right": 1}}},
            {"name": f"{glyph}_top1", "route": {glyph: {"top": 1}}},
            {"name": f"{glyph}_bottom1", "route": {glyph: {"bottom": 1}}},
        ])
    if len(glyphs) >= 2:
        routes.append({
            "name": "all_safe_left1",
            "route": {glyph: {"left": 1} for glyph in glyphs},
        })
    return routes


def build_expansion_ablation(
    root: Path = Path("tmp/cooltype_glyph_grid"),
    plan_path: Path = DEFAULT_GAP_PLAN,
    output_path: Path = DEFAULT_OUTPUT,
) -> dict[str, Any]:
    safe_glyphs = _safe_candidate_glyphs(plan_path)
    train = sum((load_font(root, font, slug) for font, slug in DISCOVERY), [])
    train += sum((load_font(root, font, slug, size) for font, slug, size in DISCOVERY_SIZES), [])
    train += sum((load_sparse_font(root, font, slug) for font, slug in SPARSE_DISCOVERY), [])

    x = np.concatenate([row[0] for row in train])
    y = np.concatenate([row[1] for row in train])
    model = HistGradientBoostingClassifier(
        max_iter=240,
        learning_rate=0.06,
        max_leaf_nodes=15,
        min_samples_leaf=40,
        l2_regularization=1.5,
        class_weight="balanced",
        random_state=2035,
    ).fit(x, y)

    threshold = json.loads((root / "binary_fine_grid_edge_holdout.json").read_text(encoding="utf-8"))["probability_threshold"]
    datasets = {
        "validation_model": (load_font(root, "TimesNewRomanPSMT", "times"), False),
        "validation_sparse_model": (load_sparse_font(root, "TimesNewRomanPSMT", "times"), True),
        "heldout_model": (load_font(root, "Verdana", "verdana"), False),
        "heldout_sparse_model": (load_sparse_font(root, "Verdana", "verdana"), True),
        "heldout_12pt_model": (load_font(root, "Verdana", "verdana", 12), False),
        "heldout_18pt_model": (load_font(root, "Verdana", "verdana", 18), False),
    }
    base_predictions = {
        name: (predict(model, rows, float(threshold)), sparse)
        for name, (rows, sparse) in datasets.items()
    }
    base_metrics = {
        name: score(rows, 0)
        for name, (rows, _) in base_predictions.items()
    }
    base_total = _total_mismatches(base_metrics)

    candidates = []
    for route_item in _candidate_routes(safe_glyphs):
        route = route_item["route"]
        metrics = {
            name: score(apply_expansion_route(rows, route, sparse=sparse), 0)
            for name, (rows, sparse) in base_predictions.items()
        }
        total = _total_mismatches(metrics)
        regressions = {
            split: int(metrics[split]["probe_mismatches"] - base_metrics[split]["probe_mismatches"])
            for split in metrics
            if int(metrics[split]["probe_mismatches"]) > int(base_metrics[split]["probe_mismatches"])
        }
        candidates.append({
            "name": route_item["name"],
            "route": route,
            "total_mismatches": total,
            "delta_total_mismatches": total - base_total,
            "metrics": metrics,
            "regressions": regressions,
            "accepted": total == 0 and not regressions,
        })
    candidates.sort(key=lambda item: (item["total_mismatches"], len(item["regressions"]), item["name"]))
    report = {
        "schema": "cooltype-collision-coverage-expansion-ablation-v1",
        "safe_glyphs": safe_glyphs,
        "threshold": threshold,
        "base_total_mismatches": base_total,
        "base_metrics": base_metrics,
        "decision": "accepted_candidate" if any(item["accepted"] for item in candidates) else "rejected_no_zero_mismatch_safe_expansion",
        "candidates": candidates,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main() -> None:
    print(json.dumps(build_expansion_ablation(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
