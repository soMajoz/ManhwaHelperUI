"""A geometry-routed, non-oracle residual correction experiment.

This is deliberately more constrained than the earlier global and
boundary-probability filters.  At runtime it receives only the local renderer
features, a frozen base-model probability and the base candidate mask.  It
derives inside/outside distance from that candidate and can edit only a small
band around its contour.  Photoshop target pixels are used solely as offline
training labels.

Candidate selection is validation-only.  Verdana reports remain immutable
heldout evidence and cannot influence threshold, band width, or route choice.
No production module imports this experiment.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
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


DEFAULT_OUTPUT = Path("tmp/cooltype_glyph_grid/collision_phase_local_residual_ablation.json")
CORRECTION_THRESHOLDS = (0.25, 0.5, 0.75, 0.9, 0.97, 1.01)
ROUTE_BAND_WIDTHS = (1.05, 1.5, 2.1)
NEGATIVE_TO_POSITIVE_RATIO = 32


def candidate_distance_features(candidate: np.ndarray, coords: np.ndarray) -> np.ndarray:
    """Return runtime-safe contour distances for an ``(y, x)`` coordinate list."""
    mask = candidate.astype(np.uint8)
    inside = cv2.distanceTransform(mask, cv2.DIST_L2, 3)
    outside = cv2.distanceTransform(1 - mask, cv2.DIST_L2, 3)
    return np.column_stack((
        mask[coords[:, 0], coords[:, 1]],
        inside[coords[:, 0], coords[:, 1]],
        outside[coords[:, 0], coords[:, 1]],
        np.minimum(inside[coords[:, 0], coords[:, 1]], outside[coords[:, 0], coords[:, 1]]),
    )).astype(np.float32)


def runtime_route_features(
    features: np.ndarray,
    base_probability: np.ndarray,
    base_threshold: float,
    candidate: np.ndarray,
    coords: np.ndarray,
) -> np.ndarray:
    """Build residual features without reading a Photoshop target mask."""
    signed_distance = base_probability - base_threshold
    geometry = candidate_distance_features(candidate, coords)
    return np.column_stack((
        features,
        base_probability,
        signed_distance,
        np.abs(signed_distance),
        geometry,
    ))


def route_band(candidate: np.ndarray, coords: np.ndarray, width: float) -> np.ndarray:
    """Allow corrections only inside or immediately outside the base contour."""
    geometry = candidate_distance_features(candidate, coords)
    # The fourth column is zero for both sides because the opposite distance is
    # zero.  Select distance from the side the pixel currently belongs to.
    current = geometry[:, 0].astype(bool)
    side_distance = np.where(current, geometry[:, 1], geometry[:, 2])
    return side_distance <= width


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
    threshold: float,
) -> list[dict[str, Any]]:
    prepared = []
    for features, _, coords, target, baseline in rows:
        probability = model.predict_proba(features)[:, 1]
        candidate = np.zeros_like(target)
        selected = coords[probability >= threshold]
        candidate[selected[:, 0], selected[:, 1]] = True
        prepared.append({
            "features": runtime_route_features(features, probability, threshold, candidate, coords),
            "coords": coords,
            "target": target,
            "baseline": baseline,
            "candidate": candidate,
        })
    return prepared


def _actions(
    prepared: list[dict[str, Any]], *, mode: str, width: float,
) -> tuple[np.ndarray, np.ndarray]:
    features, labels = [], []
    for item in prepared:
        coords = item["coords"]
        base = item["candidate"][coords[:, 0], coords[:, 1]]
        target = item["target"][coords[:, 0], coords[:, 1]]
        eligible = (~base if mode == "add" else base) & route_band(item["candidate"], coords, width)
        correction = (target & ~base) if mode == "add" else (base & ~target)
        features.append(item["features"][eligible])
        labels.append(correction[eligible])
    return np.concatenate(features), np.concatenate(labels).astype(bool)


def _fit_calibrated(features: np.ndarray, labels: np.ndarray, *, random_state: int) -> HistGradientBoostingClassifier | None:
    """Fit with deterministic hard-negative sampling, not class balancing.

    The former global filter used ``class_weight='balanced'`` on tiny residual
    classes and emitted thousands of false edits.  Here the positive base rate
    remains meaningful while retaining enough negatives around the same local
    contour topology.
    """
    positives = np.flatnonzero(labels)
    negatives = np.flatnonzero(~labels)
    if not len(positives) or not len(negatives):
        return None
    rng = np.random.default_rng(random_state)
    keep_negative_count = min(len(negatives), len(positives) * NEGATIVE_TO_POSITIVE_RATIO)
    sampled = np.concatenate((positives, rng.choice(negatives, size=keep_negative_count, replace=False)))
    rng.shuffle(sampled)
    return HistGradientBoostingClassifier(
        max_iter=160,
        learning_rate=0.05,
        max_leaf_nodes=12,
        min_samples_leaf=10,
        l2_regularization=4.0,
        random_state=random_state,
    ).fit(features[sampled], labels[sampled])


def _probability(model: HistGradientBoostingClassifier | None, features: np.ndarray) -> np.ndarray:
    return model.predict_proba(features)[:, 1] if model is not None else np.zeros(len(features), dtype=np.float32)


def apply_phase_local_filter(
    item: dict[str, Any],
    add_probability: np.ndarray,
    remove_probability: np.ndarray,
    *,
    width: float,
    add_threshold: float,
    remove_threshold: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    candidate = item["candidate"].copy()
    coords = item["coords"]
    base = candidate[coords[:, 0], coords[:, 1]]
    band = route_band(candidate, coords, width)
    add = (~base) & band & (add_probability >= add_threshold)
    remove = base & band & (remove_probability >= remove_threshold)
    candidate[coords[add, 0], coords[add, 1]] = True
    candidate[coords[remove, 0], coords[remove, 1]] = False
    return item["target"], candidate, item["baseline"]


def _mismatches(metrics: dict[str, dict[str, Any]]) -> int:
    return sum(int(value["probe_mismatches"]) for value in metrics.values())


def build_phase_local_residual_ablation(
    root: Path = Path("tmp/cooltype_glyph_grid"),
    output_path: Path = DEFAULT_OUTPUT,
) -> dict[str, Any]:
    train = sum((load_font(root, font, slug) for font, slug in DISCOVERY), [])
    train += sum((load_font(root, font, slug, size) for font, slug, size in DISCOVERY_SIZES), [])
    train += sum((load_sparse_font(root, font, slug) for font, slug in SPARSE_DISCOVERY), [])
    threshold = float(json.loads((root / "binary_fine_grid_edge_holdout.json").read_text(encoding="utf-8"))["probability_threshold"])
    base_model = _base_model(train)
    train_prepared = _prepare(base_model, train, threshold)
    raw_datasets = {
        "validation_model": load_font(root, "TimesNewRomanPSMT", "times"),
        "validation_sparse_model": load_sparse_font(root, "TimesNewRomanPSMT", "times"),
        "heldout_model": load_font(root, "Verdana", "verdana"),
        "heldout_sparse_model": load_sparse_font(root, "Verdana", "verdana"),
        "heldout_12pt_model": load_font(root, "Verdana", "verdana", 12),
        "heldout_18pt_model": load_font(root, "Verdana", "verdana", 18),
    }
    datasets = {name: _prepare(base_model, rows, threshold) for name, rows in raw_datasets.items()}
    validation_names = ("validation_model", "validation_sparse_model")
    heldout_names = tuple(name for name in datasets if name not in validation_names)
    base_metrics = {
        name: score([(item["target"], item["candidate"], item["baseline"]) for item in rows], 0)
        for name, rows in datasets.items()
    }
    candidates = []
    training_counts: dict[str, dict[str, int]] = {}
    for width in ROUTE_BAND_WIDTHS:
        add_features, add_labels = _actions(train_prepared, mode="add", width=width)
        remove_features, remove_labels = _actions(train_prepared, mode="remove", width=width)
        training_counts[str(width)] = {
            "add_positive_pixels": int(np.count_nonzero(add_labels)),
            "remove_positive_pixels": int(np.count_nonzero(remove_labels)),
        }
        add_model = _fit_calibrated(add_features, add_labels, random_state=2081 + int(width * 100))
        remove_model = _fit_calibrated(remove_features, remove_labels, random_state=2091 + int(width * 100))
        probabilities = {
            name: [(_probability(add_model, item["features"]), _probability(remove_model, item["features"])) for item in rows]
            for name, rows in datasets.items()
        }
        for add_threshold in CORRECTION_THRESHOLDS:
            for remove_threshold in CORRECTION_THRESHOLDS:
                metrics = {}
                correction_pixels = 0
                for name, rows in datasets.items():
                    predictions = [
                        apply_phase_local_filter(
                            item, add_probability, remove_probability,
                            width=width,
                            add_threshold=add_threshold,
                            remove_threshold=remove_threshold,
                        )
                        for item, (add_probability, remove_probability) in zip(rows, probabilities[name])
                    ]
                    metrics[name] = score(predictions, 0)
                    correction_pixels += sum(
                        int(np.count_nonzero(prediction[1] ^ item["candidate"]))
                        for prediction, item in zip(predictions, rows)
                    )
                validation_mismatches = _mismatches({name: metrics[name] for name in validation_names})
                heldout_mismatches = _mismatches({name: metrics[name] for name in heldout_names})
                candidates.append({
                    "width": width,
                    "add_threshold": add_threshold,
                    "remove_threshold": remove_threshold,
                    "validation_mismatches": validation_mismatches,
                    "heldout_mismatches": heldout_mismatches,
                    "total_mismatches": validation_mismatches + heldout_mismatches,
                    "correction_pixels": correction_pixels,
                    "is_abstention": add_threshold > 1.0 and remove_threshold > 1.0,
                    "metrics": metrics,
                })
    # Crucially, heldout values do not appear in this ordering.
    candidates.sort(key=lambda item: (
        item["validation_mismatches"],
        item["correction_pixels"],
        not item["is_abstention"],
        item["width"],
        item["add_threshold"],
        item["remove_threshold"],
    ))
    selected = candidates[0] if candidates else None
    base_validation = _mismatches({name: base_metrics[name] for name in validation_names})
    base_heldout = _mismatches({name: base_metrics[name] for name in heldout_names})
    report = {
        "schema": "cooltype-collision-phase-local-residual-ablation-v1",
        "selection_protocol": "validation_only; heldout_not_used_for_route_selection",
        "base_threshold": threshold,
        "route_band_widths": list(ROUTE_BAND_WIDTHS),
        "negative_to_positive_ratio": NEGATIVE_TO_POSITIVE_RATIO,
        "training_counts": training_counts,
        "base_validation_mismatches": base_validation,
        "base_heldout_mismatches": base_heldout,
        "base_total_mismatches": base_validation + base_heldout,
        "base_metrics": base_metrics,
        "selected_candidate": selected,
        "decision": (
            "accepted_zero_validation_and_heldout" if selected and selected["total_mismatches"] == 0
            else "rejected_no_zero_mismatch_phase_local_filter"
        ),
        "candidates": candidates,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main() -> None:
    print(json.dumps(build_phase_local_residual_ablation(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
