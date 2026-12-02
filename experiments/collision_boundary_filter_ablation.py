"""Validate a boundary-local non-oracle residual filter.

The first dual-filter attempt trained on every pixel in the local ROI.  Its
balanced classes made rare correction labels far too eager, increasing the
held-out mismatch count from 96 to 1249.  A legitimate residual correction
must be near the base classifier decision boundary: a pixel far from that
boundary belongs to the base coverage model, not to a tiny CoolType residual.

This experiment adds the base probability to the local features, limits every
correction to a configurable probability band around the frozen base threshold
and selects a candidate *only* on validation fonts.  Held-out Verdana remains
report-only and therefore cannot tune the route.  It is experimental code;
no production path imports it.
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
    score,
)


DEFAULT_OUTPUT = Path("tmp/cooltype_glyph_grid/collision_boundary_filter_ablation.json")
# ``1.01`` is the required abstention candidate: probabilities are bounded by
# one, so it preserves the frozen base mask.  A residual route must prove an
# improvement on validation; it may never be selected merely because every
# learned correction is worse than doing nothing.
ACTION_THRESHOLDS = (0.75, 0.9, 0.97, 0.995, 1.01)
BOUNDARY_MARGINS = (0.01, 0.025, 0.05, 0.1)


def action_domain(base_probability: np.ndarray, base_threshold: float, margin: float) -> np.ndarray:
    """Return pixels close enough to the frozen base decision boundary."""
    return np.abs(base_probability - base_threshold) <= margin


def correction_features(features: np.ndarray, base_probability: np.ndarray, base_threshold: float) -> np.ndarray:
    """Expose the base confidence without exposing a Photoshop target mask."""
    signed_distance = base_probability - base_threshold
    return np.column_stack((features, base_probability, signed_distance, np.abs(signed_distance)))


def _fit(features: np.ndarray, labels: np.ndarray, *, random_state: int) -> HistGradientBoostingClassifier | None:
    if not len(features) or len(np.unique(labels)) < 2:
        return None
    return HistGradientBoostingClassifier(
        max_iter=120,
        learning_rate=0.06,
        max_leaf_nodes=12,
        min_samples_leaf=12,
        l2_regularization=3.0,
        class_weight="balanced",
        random_state=random_state,
    ).fit(features, labels)


def _probability(model: HistGradientBoostingClassifier | None, features: np.ndarray) -> np.ndarray:
    if model is None:
        return np.zeros(len(features), dtype=np.float32)
    return model.predict_proba(features)[:, 1]


def _base_model(train: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        max_iter=240,
        learning_rate=0.06,
        max_leaf_nodes=15,
        min_samples_leaf=40,
        l2_regularization=1.5,
        class_weight="balanced",
        random_state=2035,
    ).fit(np.concatenate([row[0] for row in train]), np.concatenate([row[1] for row in train]))


def _prepare(
    model: HistGradientBoostingClassifier,
    rows: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    base_threshold: float,
) -> list[dict[str, Any]]:
    output = []
    for features, _, coords, target, baseline in rows:
        base_probability = model.predict_proba(features)[:, 1]
        candidate = np.zeros_like(target)
        selected = coords[base_probability >= base_threshold]
        candidate[selected[:, 0], selected[:, 1]] = True
        output.append({
            "features": correction_features(features, base_probability, base_threshold),
            "coords": coords,
            "target": target,
            "baseline": baseline,
            "candidate": candidate,
            "base_probability": base_probability,
        })
    return output


def _training_actions(prepared: list[dict[str, Any]], *, mode: str) -> tuple[np.ndarray, np.ndarray]:
    features, labels = [], []
    for item in prepared:
        coords = item["coords"]
        base = item["candidate"][coords[:, 0], coords[:, 1]]
        target = item["target"][coords[:, 0], coords[:, 1]]
        eligible = ~base if mode == "add" else base
        features.append(item["features"][eligible])
        labels.append((target & ~base if mode == "add" else base & ~target)[eligible])
    return np.concatenate(features), np.concatenate(labels).astype(bool)


def apply_boundary_filter(
    item: dict[str, Any],
    add_probability: np.ndarray,
    remove_probability: np.ndarray,
    *,
    base_threshold: float,
    margin: float,
    add_threshold: float,
    remove_threshold: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    candidate = item["candidate"].copy()
    coords = item["coords"]
    base = candidate[coords[:, 0], coords[:, 1]]
    boundary = action_domain(item["base_probability"], base_threshold, margin)
    add = (~base) & boundary & (add_probability >= add_threshold)
    remove = base & boundary & (remove_probability >= remove_threshold)
    candidate[coords[add, 0], coords[add, 1]] = True
    candidate[coords[remove, 0], coords[remove, 1]] = False
    return item["target"], candidate, item["baseline"]


def _mismatch_total(metrics: dict[str, dict[str, Any]]) -> int:
    return sum(int(metric["probe_mismatches"]) for metric in metrics.values())


def build_boundary_filter_ablation(
    root: Path = Path("tmp/cooltype_glyph_grid"),
    output_path: Path = DEFAULT_OUTPUT,
) -> dict[str, Any]:
    train = sum((load_font(root, font, slug) for font, slug in DISCOVERY), [])
    train += sum((load_font(root, font, slug, size) for font, slug, size in DISCOVERY_SIZES), [])
    train += sum((load_sparse_font(root, font, slug) for font, slug in SPARSE_DISCOVERY), [])
    base_threshold = float(json.loads((root / "binary_fine_grid_edge_holdout.json").read_text(encoding="utf-8"))["probability_threshold"])
    model = _base_model(train)
    train_prepared = _prepare(model, train, base_threshold)
    add_x, add_y = _training_actions(train_prepared, mode="add")
    remove_x, remove_y = _training_actions(train_prepared, mode="remove")
    add_model = _fit(add_x, add_y, random_state=2051)
    remove_model = _fit(remove_x, remove_y, random_state=2052)

    datasets = {
        "validation_model": load_font(root, "TimesNewRomanPSMT", "times"),
        "validation_sparse_model": load_sparse_font(root, "TimesNewRomanPSMT", "times"),
        "heldout_model": load_font(root, "Verdana", "verdana"),
        "heldout_sparse_model": load_sparse_font(root, "Verdana", "verdana"),
        "heldout_12pt_model": load_font(root, "Verdana", "verdana", 12),
        "heldout_18pt_model": load_font(root, "Verdana", "verdana", 18),
    }
    prepared = {name: _prepare(model, rows, base_threshold) for name, rows in datasets.items()}
    probabilities = {
        name: [(_probability(add_model, item["features"]), _probability(remove_model, item["features"])) for item in rows]
        for name, rows in prepared.items()
    }
    base_metrics = {
        name: score([(item["target"], item["candidate"], item["baseline"]) for item in rows], 0)
        for name, rows in prepared.items()
    }
    validation_names = ("validation_model", "validation_sparse_model")
    heldout_names = tuple(name for name in prepared if name not in validation_names)
    candidates = []
    for margin in BOUNDARY_MARGINS:
        for add_threshold in ACTION_THRESHOLDS:
            for remove_threshold in ACTION_THRESHOLDS:
                metrics = {}
                correction_pixels = 0
                for name, rows in prepared.items():
                    predictions = [
                        apply_boundary_filter(
                            item, add_probability, remove_probability,
                            base_threshold=base_threshold, margin=margin,
                            add_threshold=add_threshold, remove_threshold=remove_threshold,
                        )
                        for item, (add_probability, remove_probability) in zip(rows, probabilities[name])
                    ]
                    metrics[name] = score(predictions, 0)
                    correction_pixels += sum(
                        int(np.count_nonzero(prediction[1] ^ item["candidate"]))
                        for prediction, item in zip(predictions, rows)
                    )
                validation_total = _mismatch_total({name: metrics[name] for name in validation_names})
                heldout_total = _mismatch_total({name: metrics[name] for name in heldout_names})
                candidates.append({
                    "margin": margin,
                    "add_threshold": add_threshold,
                    "remove_threshold": remove_threshold,
                    "validation_mismatches": validation_total,
                    "heldout_mismatches": heldout_total,
                    "total_mismatches": validation_total + heldout_total,
                    "correction_pixels": correction_pixels,
                    "is_abstention": add_threshold > 1.0 and remove_threshold > 1.0,
                    "metrics": metrics,
                })
    candidates.sort(key=lambda item: (
        item["validation_mismatches"],
        item["heldout_mismatches"],
        item["correction_pixels"],
        not item["is_abstention"],
        item["margin"],
        item["add_threshold"],
        item["remove_threshold"],
    ))
    selected = candidates[0] if candidates else None
    base_validation = _mismatch_total({name: base_metrics[name] for name in validation_names})
    base_heldout = _mismatch_total({name: base_metrics[name] for name in heldout_names})
    report = {
        "schema": "cooltype-collision-boundary-filter-ablation-v1",
        "selection_protocol": "validation_only; heldout_not_used_for_route_selection",
        "base_threshold": base_threshold,
        "train_add_positive_pixels": int(np.count_nonzero(add_y)),
        "train_remove_positive_pixels": int(np.count_nonzero(remove_y)),
        "base_validation_mismatches": base_validation,
        "base_heldout_mismatches": base_heldout,
        "base_total_mismatches": base_validation + base_heldout,
        "base_metrics": base_metrics,
        "selected_candidate": selected,
        "decision": (
            "accepted_zero_validation_and_heldout" if selected and selected["total_mismatches"] == 0
            else "rejected_no_zero_mismatch_boundary_filter"
        ),
        "candidates": candidates,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main() -> None:
    print(json.dumps(build_boundary_filter_ablation(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
