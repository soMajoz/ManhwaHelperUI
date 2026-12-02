"""Evaluate an outline-aware collision residual model without runtime changes.

The earlier predictors could see a pixel neighbourhood and coarse font-level
facts only.  This experiment supplies locally reproducible per-glyph outline
metrics (contours, extrema, instruction size, advance and signed area) plus
the existing phase-aware FreeType coverage.  Photoshop remains an offline
label source; no model is installed unless every frozen split is exact.
"""

from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from fontTools.ttLib import TTFont
from PIL import Image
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
from experiments.collision_outline_holdout import ROOT as FROZEN_HOLDOUT_ROOT, verify_holdout
from experiments.cooltype_compat_lab import GLYPH_GRID_TEXT, PHASE_COUNT
from experiments.geometry_coverage_v2 import _pixel_features
from experiments.local_cooltype_api import FontFaceIdentity
from experiments.scan_converter_ablation import render_grid
from experiments.support_function_holdout import estimate_standard_stems
from utils.font_registry import get_font_path


DEFAULT_ROOT = Path("tmp/cooltype_glyph_grid")
DEFAULT_OUTPUT = DEFAULT_ROOT / "collision_outline_feature_ablation.json"
DEFAULT_CORPUS_MANIFEST = DEFAULT_ROOT / "collision_outline_corpus_manifest.json"
THRESHOLDS = tuple(float(value) for value in np.linspace(0.5, 0.99, 20))
FEATURE_SCHEMA = (
    "glyph_id_norm", "advance_norm", "lsb_norm", "bbox_width_norm", "bbox_height_norm",
    "bbox_center_x_norm", "bbox_center_y_norm", "contour_count", "point_count_norm",
    "on_curve_ratio", "composite_count", "instruction_bytes_norm", "abs_area_norm",
    "largest_contour_area_norm", "perimeter_norm", "empty_outline",
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _polygon_area(points: np.ndarray) -> float:
    if len(points) < 3:
        return 0.0
    x = points[:, 0].astype(np.float64)
    y = points[:, 1].astype(np.float64)
    return float((np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2.0)


def _polygon_perimeter(points: np.ndarray) -> float:
    if len(points) < 2:
        return 0.0
    delta = points.astype(np.float64) - np.roll(points.astype(np.float64), -1, axis=0)
    return float(np.hypot(delta[:, 0], delta[:, 1]).sum())


@lru_cache(maxsize=128)
def glyph_outline_features(font_path: str, character: str) -> np.ndarray:
    """Return deterministic, non-categorical features of one local glyph."""
    font = TTFont(font_path, lazy=True)
    try:
        units = float(font["head"].unitsPerEm)
        cmap = font.getBestCmap() or {}
        glyph_name = cmap.get(ord(character), ".notdef")
        glyph_id = float(font.getGlyphID(glyph_name)) / max(len(font.getGlyphOrder()), 1)
        advance, lsb = font["hmtx"][glyph_name] if "hmtx" in font else (0, 0)
        values = [glyph_id, float(advance) / units, float(lsb) / units]
        if "glyf" not in font:
            return np.asarray(values + [0.0] * (len(FEATURE_SCHEMA) - len(values)), dtype=np.float32)
        glyph = font["glyf"][glyph_name]
        glyph.recalcBounds(font["glyf"])
        x_min, y_min = float(getattr(glyph, "xMin", 0)), float(getattr(glyph, "yMin", 0))
        x_max, y_max = float(getattr(glyph, "xMax", 0)), float(getattr(glyph, "yMax", 0))
        values.extend(((x_max - x_min) / units, (y_max - y_min) / units, (x_min + x_max) / (2 * units), (y_min + y_max) / (2 * units)))
        is_composite = bool(glyph.isComposite())
        components = float(len(getattr(glyph, "components", ()) or ())) if is_composite else 0.0
        if is_composite:
            # Composite outlines can still be measured after fontTools expands
            # coordinates, but their bytecode belongs to the parent glyph.
            coordinates, end_points, flags = glyph.getCoordinates(font["glyf"])
        elif int(getattr(glyph, "numberOfContours", 0)) > 0:
            coordinates, end_points, flags = glyph.getCoordinates(font["glyf"])
        else:
            coordinates, end_points, flags = np.empty((0, 2)), [], []
        coords = np.asarray(coordinates, dtype=np.float64)
        contour_count = float(len(end_points))
        point_count = float(len(coords)) / units
        flags_array = np.asarray(flags, dtype=np.uint8)
        on_curve_ratio = float(np.mean((flags_array & 1) != 0)) if len(flags_array) else 0.0
        instruction_bytes = 0.0
        try:
            instruction_bytes = float(len(glyph.program.getBytecode())) / units
        except Exception:
            pass
        areas: list[float] = []
        perimeter = 0.0
        start = 0
        for endpoint in end_points:
            contour = coords[start:int(endpoint) + 1]
            areas.append(abs(_polygon_area(contour)))
            perimeter += _polygon_perimeter(contour)
            start = int(endpoint) + 1
        total_area = sum(areas) / (units * units)
        largest_area = max(areas, default=0.0) / (units * units)
        values.extend((
            contour_count, point_count, on_curve_ratio, components, instruction_bytes,
            total_area, largest_area, perimeter / units, 1.0 if not len(coords) else 0.0,
        ))
        result = np.asarray(values, dtype=np.float32)
        if result.shape != (len(FEATURE_SCHEMA),):
            raise RuntimeError("outline feature schema drift")
        return result
    finally:
        font.close()


def _glyph_for_tile(tile_index: int, *, sparse: bool) -> str:
    from experiments.cooltype_compat_lab import SPARSE_GLYPH_GRID_TEXT
    glyphs = SPARSE_GLYPH_GRID_TEXT if sparse else GLYPH_GRID_TEXT
    return glyphs[tile_index % len(glyphs)]


def enrich(rows: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]], font_name: str, *, sparse: bool = False) -> list:
    font_path = get_font_path(font_name)
    return [
        (np.column_stack((features, np.tile(glyph_outline_features(font_path, _glyph_for_tile(index, sparse=sparse)), (len(features), 1)))), labels, coords, target, baseline)
        for index, (features, labels, coords, target, baseline) in enumerate(rows)
    ]


def load_frozen_full_holdout() -> list:
    """Load Tahoma only after the freeze and its PNG checksum verify locally."""
    verified = verify_holdout(FROZEN_HOLDOUT_ROOT)
    contract = verified["freeze"]["contract"]
    font_path = str(contract["font_identity"]["path"])
    reference = np.asarray(Image.open(verified["reference_path"]).convert("RGBA"))[:, :, 3]
    local = render_grid(font_path, 16, binarize_fine_grid=True, font_size_pt=float(contract["font_size_pt"]))
    stem_x, stem_y = estimate_standard_stems(font_path, float(contract["font_size_pt"]))
    rows = []
    for phase in range(PHASE_COUNT):
        for glyph_index in range(len(GLYPH_GRID_TEXT)):
            y1, y2 = phase * 70, (phase + 1) * 70
            x1, x2 = glyph_index * 80, (glyph_index + 1) * 80
            source, target = local[y1:y2, x1:x2], reference[y1:y2, x1:x2] > 0
            features, coords = _pixel_features(source, phase)
            globals_ = np.tile([stem_x, stem_y, 30.0, 1 / 30.0, stem_x / 30.0, stem_y / 30.0], (len(features), 1))
            rows.append((np.column_stack((features, globals_)), target[coords[:, 0], coords[:, 1]], coords, target, source >= 1))
    return enrich(rows, str(contract["font_name"]))


def _reference_file(root: Path, slug: str, size_pt: float = 30.0) -> Path:
    suffix = "" if size_pt == 30.0 else f"_{int(size_pt)}pt"
    return root / f"photoshop_{slug}{suffix}_strong.png"


def build_corpus_manifest(root: Path = DEFAULT_ROOT, output_path: Path = DEFAULT_CORPUS_MANIFEST) -> dict[str, Any]:
    discovery = [(font, slug, 30.0) for font, slug in DISCOVERY]
    discovery += [(font, slug, size) for font, slug, size in DISCOVERY_SIZES]
    discovery += [(font, slug, 30.0) for font, slug in SPARSE_DISCOVERY]
    seen: set[tuple[str, str, float, str]] = set()
    entries = []
    for font, slug, size in discovery:
        sparse = (font, slug) in SPARSE_DISCOVERY and size == 30.0
        reference = (root.parent / "cooltype_sparse" / f"photoshop_{slug}_strong.png") if sparse else _reference_file(root, slug, size)
        key = (font, slug, size, str(reference))
        if key in seen:
            continue
        seen.add(key)
        identity = FontFaceIdentity.from_file(get_font_path(font))
        entries.append({
            "role": "discovery_only", "font_name": font, "font_sha256": identity.sha256,
            "postscript_name": identity.postscript_name, "font_size_pt": size,
            "reference": str(reference).replace("\\", "/"), "reference_sha256": _sha256(reference),
            "sparse": sparse,
        })
    payload = {
        "schema": "cooltype-outline-feature-corpus-v1",
        "feature_schema": list(FEATURE_SCHEMA),
        "source": "FreeType local coverage + local TrueType glyph outlines + offline Photoshop labels",
        "discovery_entries": entries,
        "exclusions": ["TimesNewRomanPSMT validation", "Verdana heldouts", "sealed Tahoma holdout"],
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def _mismatches(metrics: dict[str, dict[str, Any]], names: tuple[str, ...]) -> int:
    return sum(int(metrics[name]["probe_mismatches"]) for name in names)


def build_ablation(root: Path = DEFAULT_ROOT, output_path: Path = DEFAULT_OUTPUT) -> dict[str, Any]:
    corpus = build_corpus_manifest(root)
    train = sum((enrich(load_font(root, font, slug), font) for font, slug in DISCOVERY), [])
    train += sum((enrich(load_font(root, font, slug, size), font) for font, slug, size in DISCOVERY_SIZES), [])
    train += sum((enrich(load_sparse_font(root, font, slug), font, sparse=True) for font, slug in SPARSE_DISCOVERY), [])
    datasets = {
        "validation_full": enrich(load_font(root, "TimesNewRomanPSMT", "times"), "TimesNewRomanPSMT"),
        "validation_sparse": enrich(load_sparse_font(root, "TimesNewRomanPSMT", "times"), "TimesNewRomanPSMT", sparse=True),
        "heldout_verdana_full": enrich(load_font(root, "Verdana", "verdana"), "Verdana"),
        "heldout_verdana_sparse": enrich(load_sparse_font(root, "Verdana", "verdana"), "Verdana", sparse=True),
        "heldout_verdana_12pt": enrich(load_font(root, "Verdana", "verdana", 12), "Verdana"),
        "heldout_verdana_18pt": enrich(load_font(root, "Verdana", "verdana", 18), "Verdana"),
        "heldout_tahoma_frozen": load_frozen_full_holdout(),
    }
    model = HistGradientBoostingClassifier(
        max_iter=280, learning_rate=0.055, max_leaf_nodes=20, min_samples_leaf=40,
        l2_regularization=1.5, class_weight="balanced", random_state=2063,
    ).fit(np.concatenate([row[0] for row in train]), np.concatenate([row[1] for row in train]))
    candidates = []
    validation_names = ("validation_full", "validation_sparse")
    heldout_names = tuple(name for name in datasets if name not in validation_names)
    for threshold in THRESHOLDS:
        metrics = {name: score(predict(model, rows, threshold), 0) for name, rows in datasets.items()}
        candidates.append({
            "threshold": threshold,
            "validation_mismatches": _mismatches(metrics, validation_names),
            "heldout_mismatches": _mismatches(metrics, heldout_names),
            "metrics": metrics,
        })
    selected = min(candidates, key=lambda item: (item["validation_mismatches"], item["threshold"]))
    result = {
        "schema": "cooltype-collision-outline-feature-ablation-v1",
        "selection_protocol": "threshold selected only by TimesNewRomanPSMT validation; Verdana and sealed Tahoma excluded",
        "feature_schema": list(FEATURE_SCHEMA),
        "corpus_manifest_sha256": _sha256(DEFAULT_CORPUS_MANIFEST),
        "frozen_holdout": verify_holdout(FROZEN_HOLDOUT_ROOT)["report"],
        "selected_candidate": selected,
        "decision": "accepted_zero_mismatch_candidate" if selected["validation_mismatches"] == 0 and selected["heldout_mismatches"] == 0 else "rejected_nonzero_outline_candidate",
        "runtime_action": "none; experiment only",
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    print(json.dumps(build_ablation(), ensure_ascii=False, indent=2))
