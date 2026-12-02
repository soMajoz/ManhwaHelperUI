"""Oracle patch ablation for CoolType collision residuals.

This experiment is intentionally non-runtime: it uses Photoshop-derived target
masks to add exact missing pixels and/or remove exact extra pixels in selected
residual classes.  The point is diagnostic only.  If an oracle patch reaches
zero, then the blocker is coverage-filter parity; if it does not, collision
policy is also implicated.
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
from experiments.collision_phase_residual_plan import residual_class
from experiments.collision_coverage_expansion_ablation import glyph_for_tile


DEFAULT_OUTPUT = Path("tmp/cooltype_glyph_grid/collision_oracle_patch_ablation.json")


def patch_missing_pixels(
    rows: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    *,
    allowed_classes: set[str] | None = None,
    allowed_glyphs: set[str] | None = None,
    sparse: bool = False,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    return patch_residual_pixels(
        rows,
        allowed_classes=allowed_classes,
        allowed_glyphs=allowed_glyphs,
        sparse=sparse,
        add_missing=True,
        remove_extra=False,
    )


def patch_residual_pixels(
    rows: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    *,
    allowed_classes: set[str] | None = None,
    allowed_glyphs: set[str] | None = None,
    sparse: bool = False,
    add_missing: bool = True,
    remove_extra: bool = False,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    patched = []
    for tile_index, (target, prediction, baseline) in enumerate(rows):
        glyph = glyph_for_tile(tile_index, sparse=sparse)
        missing = target & ~prediction
        extra = prediction & ~target
        tile = {
            "glyph": glyph,
            "extra_pixels": int(np.count_nonzero(extra)),
            "missing_pixels": int(np.count_nonzero(missing)),
            "missing_bbox": _bbox(missing),
            "extra_bbox": _bbox(extra),
            "target_bbox": _bbox(target),
        }
        klass = residual_class(tile)
        should_patch = (add_missing and bool(np.any(missing))) or (remove_extra and bool(np.any(extra)))
        if allowed_classes is not None:
            should_patch = should_patch and klass in allowed_classes
        if allowed_glyphs is not None:
            should_patch = should_patch and glyph in allowed_glyphs
        if should_patch:
            if add_missing:
                prediction = prediction | missing
            if remove_extra:
                prediction = prediction & ~extra
        patched.append((target, prediction, baseline))
    return patched


def _bbox(mask: np.ndarray) -> list[int] | None:
    ys, xs = np.where(mask)
    if not len(xs):
        return None
    return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]


def _total_mismatches(metrics: dict[str, dict[str, Any]]) -> int:
    return sum(int(item.get("probe_mismatches", 0)) for item in metrics.values())


def build_oracle_patch_ablation(
    root: Path = Path("tmp/cooltype_glyph_grid"),
    output_path: Path = DEFAULT_OUTPUT,
) -> dict[str, Any]:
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
    base_metrics = {name: score(rows, 0) for name, (rows, _) in base_predictions.items()}
    base_total = _total_mismatches(base_metrics)

    routes = [
        {
            "name": "missing_edge_only",
            "allowed_classes": {"missing_edge_coverage"},
            "allowed_glyphs": None,
            "add_missing": True,
            "remove_extra": False,
        },
        {
            "name": "all_missing_only",
            "allowed_classes": None,
            "allowed_glyphs": None,
            "add_missing": True,
            "remove_extra": False,
        },
        {
            "name": "remove_extra_only",
            "allowed_classes": None,
            "allowed_glyphs": None,
            "add_missing": False,
            "remove_extra": True,
        },
        {
            "name": "all_missing_and_remove_extra",
            "allowed_classes": None,
            "allowed_glyphs": None,
            "add_missing": True,
            "remove_extra": True,
        },
        {
            "name": "mixed_filter_missing_only",
            "allowed_classes": {"mixed_edge_filter", "mixed_interior_filter"},
            "allowed_glyphs": None,
            "add_missing": True,
            "remove_extra": False,
        },
        {
            "name": "mixed_filter_full_oracle",
            "allowed_classes": {"mixed_edge_filter", "mixed_interior_filter"},
            "allowed_glyphs": None,
            "add_missing": True,
            "remove_extra": True,
        },
    ]
    candidates = []
    for route in routes:
        metrics = {
            name: score(
                patch_residual_pixels(
                    rows,
                    allowed_classes=route["allowed_classes"],
                    allowed_glyphs=route["allowed_glyphs"],
                    sparse=sparse,
                    add_missing=route["add_missing"],
                    remove_extra=route["remove_extra"],
                ),
                0,
            )
            for name, (rows, sparse) in base_predictions.items()
        }
        total = _total_mismatches(metrics)
        candidates.append({
            "name": route["name"],
            "total_mismatches": total,
            "delta_total_mismatches": total - base_total,
            "add_missing": route["add_missing"],
            "remove_extra": route["remove_extra"],
            "metrics": metrics,
            "reaches_zero": total == 0,
        })
    candidates.sort(key=lambda item: (item["total_mismatches"], item["name"]))
    report = {
        "schema": "cooltype-collision-oracle-patch-ablation-v1",
        "threshold": threshold,
        "base_total_mismatches": base_total,
        "base_metrics": base_metrics,
        "decision": "oracle_filter_patch_reaches_zero" if any(item["reaches_zero"] for item in candidates) else "oracle_filter_patch_still_not_zero",
        "candidates": candidates,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main() -> None:
    print(json.dumps(build_oracle_patch_ablation(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
