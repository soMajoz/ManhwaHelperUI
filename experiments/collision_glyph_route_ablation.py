"""Ablate glyph-specific collision thresholds without touching runtime.

The goal is not to tune the production engine.  This is a fail-closed
experiment: a route is accepted only if it removes validation mismatches and
does not make any heldout split worse.  Otherwise the report records the route
as rejected, so we do not accidentally replace CoolType parity with overfit
threshold folklore.
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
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
from experiments.cooltype_compat_lab import GLYPH_GRID_TEXT, PHASE_COUNT, SPARSE_GLYPH_GRID_TEXT, SPARSE_PHASES


DEFAULT_OUTPUT = Path("tmp/cooltype_glyph_grid/collision_glyph_route_ablation.json")
DEFAULT_HOLDOUT_REPORT = Path("tmp/cooltype_glyph_grid/binary_fine_grid_edge_holdout.json")
SEARCH_THRESHOLDS = tuple(float(value) for value in np.linspace(0.5, 0.99, 20))


def _glyph_for_tile(tile_index: int, *, sparse: bool) -> str:
    glyphs = SPARSE_GLYPH_GRID_TEXT if sparse else GLYPH_GRID_TEXT
    return glyphs[tile_index % len(glyphs)]


def predict_with_glyph_thresholds(
    model: HistGradientBoostingClassifier,
    rows: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    base_threshold: float,
    glyph_thresholds: dict[str, float],
    *,
    sparse: bool = False,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    output = []
    for tile_index, (features, _, coords, target, baseline) in enumerate(rows):
        threshold = glyph_thresholds.get(_glyph_for_tile(tile_index, sparse=sparse), base_threshold)
        candidate = np.zeros_like(target)
        selected = coords[model.predict_proba(features)[:, 1] >= threshold]
        candidate[selected[:, 0], selected[:, 1]] = True
        output.append((target, candidate, baseline))
    return output


def _precompute_probabilities(
    model: HistGradientBoostingClassifier,
    rows: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    return [
        (model.predict_proba(features)[:, 1], coords, target, baseline)
        for features, _, coords, target, baseline in rows
    ]


def _predictions_from_probabilities(
    cached_rows: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    base_threshold: float,
    glyph_thresholds: dict[str, float],
    *,
    sparse: bool = False,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    output = []
    for tile_index, (probabilities, coords, target, baseline) in enumerate(cached_rows):
        threshold = glyph_thresholds.get(_glyph_for_tile(tile_index, sparse=sparse), base_threshold)
        candidate = np.zeros_like(target)
        selected = coords[probabilities >= threshold]
        candidate[selected[:, 0], selected[:, 1]] = True
        output.append((target, candidate, baseline))
    return output


def _total_mismatches(metrics: dict[str, dict[str, Any]], split_names: tuple[str, ...]) -> int:
    return sum(int(metrics[name]["probe_mismatches"]) for name in split_names)


def _metrics_for_route(
    model: HistGradientBoostingClassifier,
    datasets: dict[str, tuple[list, bool]],
    base_threshold: float,
    glyph_thresholds: dict[str, float],
) -> dict[str, dict[str, Any]]:
    return {
        name: score(predict_with_glyph_thresholds(model, rows, base_threshold, glyph_thresholds, sparse=sparse), 0)
        for name, (rows, sparse) in datasets.items()
    }


def _metrics_for_cached_route(
    cached_datasets: dict[str, tuple[list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]], bool]],
    base_threshold: float,
    glyph_thresholds: dict[str, float],
) -> dict[str, dict[str, Any]]:
    return {
        name: score(_predictions_from_probabilities(rows, base_threshold, glyph_thresholds, sparse=sparse), 0)
        for name, (rows, sparse) in cached_datasets.items()
    }


def build_glyph_route_ablation(root: Path = Path("tmp/cooltype_glyph_grid"), output_path: Path = DEFAULT_OUTPUT) -> dict[str, Any]:
    train = sum((load_font(root, font, slug) for font, slug in DISCOVERY), [])
    train += sum((load_font(root, font, slug, size) for font, slug, size in DISCOVERY_SIZES), [])
    train += sum((load_sparse_font(root, font, slug) for font, slug in SPARSE_DISCOVERY), [])

    validation = load_font(root, "TimesNewRomanPSMT", "times")
    validation_sparse = load_sparse_font(root, "TimesNewRomanPSMT", "times")
    heldout = load_font(root, "Verdana", "verdana")
    heldout_sparse = load_sparse_font(root, "Verdana", "verdana")
    heldout_12 = load_font(root, "Verdana", "verdana", 12)
    heldout_18 = load_font(root, "Verdana", "verdana", 18)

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

    datasets = {
        "validation_model": (validation, False),
        "validation_sparse_model": (validation_sparse, True),
        "heldout_model": (heldout, False),
        "heldout_sparse_model": (heldout_sparse, True),
        "heldout_12pt_model": (heldout_12, False),
        "heldout_18pt_model": (heldout_18, False),
    }
    cached_datasets = {
        name: (_precompute_probabilities(model, rows), sparse)
        for name, (rows, sparse) in datasets.items()
    }
    validation_splits = ("validation_model", "validation_sparse_model")
    heldout_splits = ("heldout_model", "heldout_sparse_model", "heldout_12pt_model", "heldout_18pt_model")

    ranked = []
    for threshold in SEARCH_THRESHOLDS:
        metrics = _metrics_for_cached_route(cached_datasets, threshold, {})
        full_metrics = metrics["validation_model"]
        sparse_metrics = metrics["validation_sparse_model"]
        ranked.append((
            -full_metrics["probe_mismatches"] - sparse_metrics["probe_mismatches"],
            (full_metrics["binary_iou"] + sparse_metrics["binary_iou"]) / 2,
            threshold,
        ))
    base_threshold = max(ranked)[2]

    base_metrics = _metrics_for_cached_route(cached_datasets, base_threshold, {})
    base_validation_mismatches = _total_mismatches(base_metrics, validation_splits)
    base_heldout_mismatches = _total_mismatches(base_metrics, heldout_splits)

    target_glyphs = tuple(dict.fromkeys(GLYPH_GRID_TEXT + SPARSE_GLYPH_GRID_TEXT))
    candidates = []
    for glyph in target_glyphs:
        best_for_glyph: dict[str, Any] | None = None
        for threshold in SEARCH_THRESHOLDS:
            route = {glyph: threshold}
            metrics = _metrics_for_cached_route(cached_datasets, base_threshold, route)
            validation_mismatches = _total_mismatches(metrics, validation_splits)
            heldout_mismatches = _total_mismatches(metrics, heldout_splits)
            candidate = {
                "glyph": glyph,
                "threshold": threshold,
                "validation_mismatches": validation_mismatches,
                "heldout_mismatches": heldout_mismatches,
                "validation_delta": validation_mismatches - base_validation_mismatches,
                "heldout_delta": heldout_mismatches - base_heldout_mismatches,
                "metrics": metrics,
            }
            if best_for_glyph is None or (
                candidate["validation_mismatches"],
                candidate["heldout_mismatches"],
                abs(candidate["threshold"] - base_threshold),
            ) < (
                best_for_glyph["validation_mismatches"],
                best_for_glyph["heldout_mismatches"],
                abs(best_for_glyph["threshold"] - base_threshold),
            ):
                best_for_glyph = candidate
        assert best_for_glyph is not None
        candidates.append(best_for_glyph)
    candidates.sort(key=lambda item: (item["validation_delta"], item["heldout_delta"], item["glyph"]))

    accepted = [
        item for item in candidates
        if item["validation_mismatches"] == 0 and item["heldout_delta"] <= 0
    ]
    report = {
        "schema": "cooltype-collision-glyph-route-ablation-v1",
        "base_threshold": base_threshold,
        "base_validation_mismatches": base_validation_mismatches,
        "base_heldout_mismatches": base_heldout_mismatches,
        "base_metrics": base_metrics,
        "decision": "accepted_candidate" if accepted else "rejected_no_zero_mismatch_holdout_safe_route",
        "accepted_routes": accepted,
        "best_candidates": candidates,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def _direction_for_tile(tile: dict[str, Any]) -> str:
    extra_pixels = int(tile.get("extra_pixels", 0) or 0)
    missing_pixels = int(tile.get("missing_pixels", 0) or 0)
    if extra_pixels > 0 and missing_pixels > 0:
        return "mixed_edge"
    if extra_pixels > 0:
        return "model_too_large"
    if missing_pixels > 0:
        return "model_too_small"
    return "decision_only"


def build_glyph_route_plan_from_report(
    report_path: Path = DEFAULT_HOLDOUT_REPORT,
    output_path: Path = DEFAULT_OUTPUT,
) -> dict[str, Any]:
    """Build a fast, non-fitting route plan from existing mismatch diagnostics."""

    report = json.loads(report_path.read_text(encoding="utf-8"))
    diagnostics = report.get("mismatch_diagnostics", {})
    if not isinstance(diagnostics, dict):
        diagnostics = {}

    glyph_counts: Counter[str] = Counter()
    glyph_direction_counts: dict[str, Counter[str]] = defaultdict(Counter)
    glyph_split_counts: dict[str, Counter[str]] = defaultdict(Counter)
    for split, split_diagnostics in diagnostics.items():
        if not isinstance(split_diagnostics, dict):
            continue
        tiles = split_diagnostics.get("tiles", [])
        if not isinstance(tiles, list):
            continue
        for tile in tiles:
            if not isinstance(tile, dict):
                continue
            mismatches = int(tile.get("probe_mismatches", 0) or 0)
            if mismatches <= 0:
                continue
            glyph = str(tile.get("glyph", ""))
            direction = _direction_for_tile(tile)
            glyph_counts[glyph] += mismatches
            glyph_direction_counts[glyph][direction] += mismatches
            glyph_split_counts[glyph][split] += mismatches

    route_plan = []
    for glyph, total in sorted(glyph_counts.items(), key=lambda item: (-item[1], item[0])):
        directions = glyph_direction_counts[glyph]
        dominant_direction, dominant_count = max(directions.items(), key=lambda item: (item[1], item[0]))
        if dominant_direction == "model_too_small":
            proposed_action = "lower_threshold_or_expand_coverage_for_glyph"
        elif dominant_direction == "model_too_large":
            proposed_action = "raise_threshold_or_shrink_coverage_for_glyph"
        elif dominant_direction == "mixed_edge":
            proposed_action = "inspect_phase_coverage_filter_before_threshold_tuning"
        else:
            proposed_action = "inspect_collision_policy_not_alpha_coverage"
        route_plan.append({
            "glyph": glyph,
            "total_mismatches": int(total),
            "dominant_direction": dominant_direction,
            "dominant_mismatches": int(dominant_count),
            "dominance": dominant_count / total,
            "directions": dict(sorted(directions.items())),
            "splits": dict(sorted(glyph_split_counts[glyph].items())),
            "proposed_action": proposed_action,
            "safe_to_autotune_threshold": dominant_direction in {"model_too_small", "model_too_large"} and dominant_count == total,
        })

    result = {
        "schema": "cooltype-collision-glyph-route-plan-v1",
        "source": str(report_path).replace("\\", "/"),
        "mode": "fast_existing_report_no_refit",
        "note": "This does not fit coefficients. It only ranks safe next experiments from existing diagnostics.",
        "route_plan": route_plan,
        "autotune_candidates": [item for item in route_plan if item["safe_to_autotune_threshold"]],
        "full_ablation_command": "python -m experiments.collision_glyph_route_ablation --full",
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


def main() -> None:
    if "--full" in sys.argv:
        print(json.dumps(build_glyph_route_ablation(), indent=2, ensure_ascii=False))
    else:
        print(json.dumps(build_glyph_route_plan_from_report(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
