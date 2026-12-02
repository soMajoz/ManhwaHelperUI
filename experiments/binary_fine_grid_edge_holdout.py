# -*- coding: utf-8 -*-
"""Geometry-aware edge policy over binary fine-grid alpha with strict holdout."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.ensemble import HistGradientBoostingClassifier

from experiments.cooltype_compat_lab import GLYPH_GRID_TEXT, PHASE_COUNT, SPARSE_GLYPH_GRID_TEXT, SPARSE_PHASES, collision_probe_agreement
from experiments.geometry_coverage_v2 import _pixel_features
from experiments.scan_converter_ablation import render_grid, render_sparse_grid
from experiments.support_function_holdout import estimate_standard_stems
from utils.font_registry import get_font_path


DISCOVERY = (("ArialMT", "arial"), ("Georgia", "georgia"), ("Impact", "impact"), ("ComicSansMS", "comic"), ("TrebuchetMS", "trebuchet"))
DISCOVERY_SIZES: tuple[tuple[str, str, float], ...] = ()
SPARSE_DISCOVERY = (("ArialMT", "arial"), ("Georgia", "georgia"))


def global_alpha_features(mask: np.ndarray) -> list[float]:
    values = mask[mask > 0].astype(np.float32)
    if not len(values):
        return [0.0] * 12
    return [
        float(values.mean()), float(values.std()),
        *[float(value) for value in np.percentile(values, (10, 25, 50, 75, 90))],
        float(np.mean(values <= 1)), float(np.mean(values <= 4)),
        float(np.mean(values <= 8)), float(np.mean(values <= 16)),
        float(len(values) / mask.size),
    ]


def standardized_alpha_features(mask: np.ndarray, sparse: bool) -> list[float]:
    if sparse:
        standardized = mask[:, : 80 * len(GLYPH_GRID_TEXT)]
    else:
        standardized = np.concatenate([
            mask[phase * 70:(phase + 1) * 70, : 80 * len(GLYPH_GRID_TEXT)]
            for phase in SPARSE_PHASES
        ], axis=0)
    return global_alpha_features(standardized)


def load_font(root: Path, font_name: str, slug: str, font_size_pt: float = 30.0):
    font_path = get_font_path(font_name)
    size_suffix = "" if font_size_pt == 30 else f"_{int(font_size_pt)}pt"
    reference = np.asarray(Image.open(root / f"photoshop_{slug}{size_suffix}_strong.png").convert("RGBA"))[:, :, 3]
    local = render_grid(font_path, 16, binarize_fine_grid=True, font_size_pt=font_size_pt)
    vertical_stem, horizontal_stem = estimate_standard_stems(font_path, font_size_pt)
    rows = []
    for phase in range(PHASE_COUNT):
        for glyph_index in range(len(GLYPH_GRID_TEXT)):
            y1, y2 = phase * 70, (phase + 1) * 70
            x1, x2 = glyph_index * 80, (glyph_index + 1) * 80
            source = local[y1:y2, x1:x2]
            target = reference[y1:y2, x1:x2] > 0
            features, coords = _pixel_features(source, phase)
            global_features = np.tile([
                vertical_stem,
                horizontal_stem,
                font_size_pt,
                1.0 / max(font_size_pt, 1.0),
                vertical_stem / max(font_size_pt, 1.0),
                horizontal_stem / max(font_size_pt, 1.0),
            ], (len(features), 1))
            features = np.column_stack((features, global_features))
            labels = target[coords[:, 0], coords[:, 1]]
            rows.append((features, labels, coords, target, source >= 1))
    return rows


def load_sparse_font(root: Path, font_name: str, slug: str, reference_filename: str | None = None, font_path_override: str | None = None):
    font_path = font_path_override or get_font_path(font_name)
    filename = reference_filename or f"photoshop_{slug}_strong.png"
    reference = np.asarray(Image.open(root.parent / "cooltype_sparse" / filename).convert("RGBA"))[:, :, 3]
    local = render_sparse_grid(font_path)
    vertical_stem, horizontal_stem = estimate_standard_stems(font_path)
    rows = []
    for row_index, phase in enumerate(SPARSE_PHASES):
        for glyph_index in range(len(SPARSE_GLYPH_GRID_TEXT)):
            y1, y2 = row_index * 70, (row_index + 1) * 70
            x1, x2 = glyph_index * 80, (glyph_index + 1) * 80
            source = local[y1:y2, x1:x2]
            target = reference[y1:y2, x1:x2] > 0
            features, coords = _pixel_features(source, phase)
            global_features = np.tile([vertical_stem, horizontal_stem, 30.0, 1 / 30.0, vertical_stem / 30.0, horizontal_stem / 30.0], (len(features), 1))
            rows.append((np.column_stack((features, global_features)), target[coords[:, 0], coords[:, 1]], coords, target, source >= 1))
    return rows


def predict(model, rows, threshold: float):
    output = []
    for features, _, coords, target, baseline in rows:
        candidate = np.zeros_like(target)
        selected = coords[model.predict_proba(features)[:, 1] >= threshold]
        candidate[selected[:, 0], selected[:, 1]] = True
        output.append((target, candidate, baseline))
    return output


def score(rows, index: int) -> dict:
    matches = tests = intersections = unions = 0
    for target, prediction, baseline in rows:
        candidate = (prediction, baseline)[index]
        m, t = collision_probe_agreement(target, candidate)
        matches += m; tests += t
        intersections += int(np.count_nonzero(target & candidate))
        unions += int(np.count_nonzero(target | candidate))
    return {"collision_agreement": matches / tests, "probe_mismatches": tests - matches, "binary_iou": intersections / unions}


def mismatch_tiles(rows, index: int, *, sparse: bool = False) -> list[dict]:
    glyphs = SPARSE_GLYPH_GRID_TEXT if sparse else GLYPH_GRID_TEXT
    phases = SPARSE_PHASES if sparse else tuple(range(PHASE_COUNT))
    details = []

    def bbox(mask: np.ndarray) -> list[int] | None:
        ys, xs = np.where(mask)
        if not len(xs):
            return None
        return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]

    for tile_index, (target, prediction, baseline) in enumerate(rows):
        candidate = (prediction, baseline)[index]
        matches, tests = collision_probe_agreement(target, candidate)
        if matches != tests:
            phase_index = tile_index // len(glyphs)
            glyph_index = tile_index % len(glyphs)
            extra = candidate & ~target
            missing = target & ~candidate
            details.append({
                "phase": phases[phase_index],
                "glyph": glyphs[glyph_index],
                "probe_mismatches": tests - matches,
                "extra_pixels": int(np.count_nonzero(extra)),
                "missing_pixels": int(np.count_nonzero(missing)),
                "extra_bbox": bbox(extra),
                "missing_bbox": bbox(missing),
                "target_bbox": bbox(target),
                "candidate_bbox": bbox(candidate),
            })
    return details


def mismatch_summary(details: list[dict]) -> dict:
    by_glyph: dict[str, int] = {}
    by_phase: dict[str, int] = {}
    for item in details:
        by_glyph[item["glyph"]] = by_glyph.get(item["glyph"], 0) + int(item["probe_mismatches"])
        phase = str(item["phase"])
        by_phase[phase] = by_phase.get(phase, 0) + int(item["probe_mismatches"])
    return {
        "tiles": len(details),
        "mismatches": sum(int(item["probe_mismatches"]) for item in details),
        "by_glyph": dict(sorted(by_glyph.items(), key=lambda item: (-item[1], item[0]))),
        "by_phase": dict(sorted(by_phase.items(), key=lambda item: (-item[1], int(item[0])))),
    }


def main() -> int:
    root = Path("tmp/cooltype_glyph_grid")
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
        max_iter=240, learning_rate=0.06, max_leaf_nodes=15, min_samples_leaf=40,
        l2_regularization=1.5, class_weight="balanced", random_state=2035,
    ).fit(x, y)
    ranked = []
    for threshold in np.linspace(0.5, 0.99, 20):
        full_metrics = score(predict(model, validation, float(threshold)), 0)
        sparse_metrics = score(predict(model, validation_sparse, float(threshold)), 0)
        total_mismatches = full_metrics["probe_mismatches"] + sparse_metrics["probe_mismatches"]
        ranked.append((-total_mismatches, (full_metrics["binary_iou"] + sparse_metrics["binary_iou"]) / 2, float(threshold)))
    threshold = max(ranked)[2]
    validation_prediction = predict(model, validation, threshold)
    heldout_prediction = predict(model, heldout, threshold)
    validation_sparse_prediction = predict(model, validation_sparse, threshold)
    heldout_sparse_prediction = predict(model, heldout_sparse, threshold)
    heldout_12_prediction = predict(model, heldout_12, threshold)
    heldout_18_prediction = predict(model, heldout_18, threshold)
    report = {
        "discovery_fonts": [font for font, _ in DISCOVERY],
        "additional_discovery_sizes": [{"font": font, "size_pt": size} for font, _, size in DISCOVERY_SIZES],
        "sparse_discovery_fonts": [font for font, _ in SPARSE_DISCOVERY],
        "validation_font": "TimesNewRomanPSMT",
        "heldout_font": "Verdana",
        "probability_threshold": threshold,
        "validation_baseline": score(validation_prediction, 1),
        "validation_model": score(validation_prediction, 0),
        "validation_sparse_baseline": score(validation_sparse_prediction, 1),
        "validation_sparse_model": score(validation_sparse_prediction, 0),
        "heldout_baseline": score(heldout_prediction, 1),
        "heldout_model": score(heldout_prediction, 0),
        "heldout_sparse_baseline": score(heldout_sparse_prediction, 1),
        "heldout_sparse_model": score(heldout_sparse_prediction, 0),
        "heldout_12pt_baseline": score(heldout_12_prediction, 1),
        "heldout_12pt_model": score(heldout_12_prediction, 0),
        "heldout_18pt_baseline": score(heldout_18_prediction, 1),
        "heldout_18pt_model": score(heldout_18_prediction, 0),
    }
    diagnostics = {
        "validation_model": mismatch_tiles(validation_prediction, 0),
        "validation_sparse_model": mismatch_tiles(validation_sparse_prediction, 0, sparse=True),
        "heldout_model": mismatch_tiles(heldout_prediction, 0),
        "heldout_sparse_model": mismatch_tiles(heldout_sparse_prediction, 0, sparse=True),
        "heldout_12pt_model": mismatch_tiles(heldout_12_prediction, 0),
        "heldout_18pt_model": mismatch_tiles(heldout_18_prediction, 0),
    }
    report["mismatch_diagnostics"] = {
        name: {"summary": mismatch_summary(details), "tiles": details}
        for name, details in diagnostics.items()
    }
    # Backward-compatible keys used by older notes.
    report["heldout_12pt_mismatch_tiles"] = diagnostics["heldout_12pt_model"]
    report["heldout_18pt_mismatch_tiles"] = diagnostics["heldout_18pt_model"]
    report["heldout_30pt_mismatch_tiles"] = diagnostics["heldout_model"]
    (root / "binary_fine_grid_edge_holdout.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
