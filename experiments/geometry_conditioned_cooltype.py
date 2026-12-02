# -*- coding: utf-8 -*-
"""Leave-one-font-out test for geometry-conditioned CoolType corrections."""

from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import freetype
from PIL import Image
from sklearn.ensemble import RandomForestClassifier

from experiments.cooltype_compat_lab import GLYPH_GRID_TEXT, PHASE_COUNT, _boundary_agreement, _iou, _morph, _shift, render_local_glyph_phase_grid
from utils.font_registry import get_font_path


THRESHOLDS = (1, 4, 8, 12, 16, 24, 32, 48, 64)
TILE_W, TILE_H = 80, 70


def extract_features(mask: np.ndarray, phase: int) -> list[float]:
    binary = mask > 0
    ys, xs = np.nonzero(binary)
    if not len(xs):
        return [0.0] * 19
    crop = mask[ys.min():ys.max()+1, xs.min():xs.max()+1]
    crop_binary = crop > 0
    contours, hierarchy = cv2.findContours(crop_binary.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    perimeter = sum(cv2.arcLength(contour, True) for contour in contours)
    holes = 0 if hierarchy is None else int(np.count_nonzero(hierarchy[0, :, 3] >= 0))
    nonzero = crop[crop > 0].astype(np.float32)
    return [
        math.sin(phase * 2 * math.pi / PHASE_COUNT), math.cos(phase * 2 * math.pi / PHASE_COUNT),
        float(crop.shape[1]), float(crop.shape[0]), float(crop.shape[1] / max(crop.shape[0], 1)),
        float(np.count_nonzero(crop_binary)), float(np.mean(crop_binary)), float(perimeter), float(perimeter / max(np.count_nonzero(crop_binary), 1)),
        float(holes), float(len(contours)), float(nonzero.mean()), float(nonzero.std()),
        float(np.percentile(nonzero, 10)), float(np.percentile(nonzero, 25)), float(np.percentile(nonzero, 50)), float(np.percentile(nonzero, 75)), float(np.percentile(nonzero, 90)),
        float(np.count_nonzero(cv2.Canny(crop, 32, 96))),
    ]


@lru_cache(maxsize=4096)
def extract_outline_features(font_path: str, glyph_text: str, phase: int) -> tuple[float, ...]:
    face = freetype.Face(font_path)
    face.set_char_size(30 * 64, 30 * 64, 72, 72)
    face.set_transform(freetype.Matrix(65536, 0, 0, 65536), freetype.Vector(int(phase), 0))
    face.load_char(glyph_text, freetype.FT_LOAD_DEFAULT | freetype.FT_LOAD_NO_HINTING | freetype.FT_LOAD_NO_BITMAP)
    outline = face.glyph.outline
    points = np.asarray(outline.points, dtype=np.float64) / 64.0
    tags = np.asarray(outline.tags, dtype=np.int32)
    if not len(points):
        return tuple([0.0] * 48)
    min_x, min_y = points.min(axis=0); max_x, max_y = points.max(axis=0)
    width, height = max(max_x-min_x, 1e-6), max(max_y-min_y, 1e-6)
    features: list[float] = [float(len(points)), float(len(outline.contours)), width, height, width/height]
    features.extend([min_x % 1.0, min_y % 1.0, max_x % 1.0, max_y % 1.0])
    features.extend([float(np.mean(points[:, 0] % 1.0)), float(np.std(points[:, 0] % 1.0)), float(np.mean(points[:, 1] % 1.0)), float(np.std(points[:, 1] % 1.0))])
    edge_masks = [points[:, 0] <= min_x+1.0, points[:, 1] <= min_y+1.0, points[:, 0] >= max_x-1.0, points[:, 1] >= max_y-1.0]
    for edge_mask in edge_masks:
        edge_points = points[edge_mask]; edge_tags = tags[edge_mask]
        if len(edge_points):
            features.extend([float(len(edge_points)), float(np.mean((edge_tags & 1) != 0)), float(np.mean(edge_points[:, 0] % 1.0)), float(np.std(edge_points[:, 0] % 1.0)), float(np.mean(edge_points[:, 1] % 1.0)), float(np.std(edge_points[:, 1] % 1.0))])
        else:
            features.extend([0.0] * 6)
    deltas = np.roll(points, -1, axis=0) - points
    lengths = np.hypot(deltas[:, 0], deltas[:, 1]); valid = lengths > 1e-6
    angles = np.arctan2(np.abs(deltas[valid, 1]), np.abs(deltas[valid, 0]) + 1e-9) if np.any(valid) else np.asarray([0.0])
    features.extend([float(np.mean(lengths)), float(np.std(lengths)), float(np.mean(angles < math.pi/6)), float(np.mean(angles > math.pi/3)), float(np.mean((tags & 1) != 0))])
    # Stable fixed length for sklearn, with room for future outline features.
    features = (features + [0.0] * 48)[:48]
    return tuple(features)


def best_correction(reference: np.ndarray, local: np.ndarray) -> tuple[int, int, int, int]:
    best_key = None
    best = (0, 0, 0, 1)
    reference_binary = reference > 0
    for morph in (-1, 0, 1):
        shaped = _morph(local, morph)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                shifted = _shift(shaped, dx, dy)
                for threshold in THRESHOLDS:
                    candidate = shifted >= threshold
                    matches, tests = _boundary_agreement(reference_binary, candidate)
                    agreement = matches / tests if tests else 1.0
                    key = (agreement, _iou(reference_binary, candidate), -abs(dx)-abs(dy)-abs(morph), -threshold)
                    if best_key is None or key > best_key:
                        best_key = key; best = (dx, dy, morph, threshold)
    return best


def build_dataset(reference_path: Path, font_path: str):
    reference = np.asarray(Image.open(reference_path).convert("RGBA"))[:, :, 3]
    local = render_local_glyph_phase_grid(font_path, 30.0, 72.0)
    features, labels = [], []
    for phase in range(PHASE_COUNT):
        for glyph_index in range(len(GLYPH_GRID_TEXT)):
            x1, x2 = glyph_index*TILE_W, (glyph_index+1)*TILE_W
            y1, y2 = phase*TILE_H, (phase+1)*TILE_H
            tile_local, tile_reference = local[y1:y2, x1:x2], reference[y1:y2, x1:x2]
            features.append(extract_features(tile_local, phase))
            dx, dy, morph, threshold = best_correction(tile_reference, tile_local)
            labels.append([dx+1, dy+1, morph+1, THRESHOLDS.index(threshold)])
    return np.asarray(features), np.asarray(labels), reference, local


def _bounds(mask: np.ndarray):
    ys, xs = np.nonzero(mask)
    return None if not len(xs) else (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))


def edge_label(reference: np.ndarray, local: np.ndarray) -> tuple[int, int, int, int, int]:
    ref_bounds, local_bounds = _bounds(reference), _bounds(local)
    if ref_bounds is None or local_bounds is None:
        return 0, 0, 0, 0, 1
    left = int(np.clip(-(local_bounds[0] - ref_bounds[0]), -1, 1))
    top = int(np.clip(-(local_bounds[1] - ref_bounds[1]), -1, 1))
    right = int(np.clip(local_bounds[2] - ref_bounds[2], -1, 1))
    bottom = int(np.clip(local_bounds[3] - ref_bounds[3], -1, 1))
    adjusted = _adjust_edges(local, left, top, right, bottom)
    threshold = max(THRESHOLDS, key=lambda value: (_iou(reference > 0, adjusted >= value), -value))
    return left, top, right, bottom, threshold


def build_edge_dataset(reference_path: Path, font_path: str, include_outline: bool = False):
    reference = np.asarray(Image.open(reference_path).convert("RGBA"))[:, :, 3]
    local = render_local_glyph_phase_grid(font_path, 30.0, 72.0)
    features, labels = [], []
    for phase in range(PHASE_COUNT):
        for glyph_index in range(len(GLYPH_GRID_TEXT)):
            x1, x2 = glyph_index*TILE_W, (glyph_index+1)*TILE_W; y1, y2 = phase*TILE_H, (phase+1)*TILE_H
            src, ref = local[y1:y2, x1:x2], reference[y1:y2, x1:x2]
            row_features = extract_features(src, phase)
            if include_outline:
                row_features += list(extract_outline_features(font_path, GLYPH_GRID_TEXT[glyph_index], phase))
            features.append(row_features)
            left, top, right, bottom, threshold = edge_label(ref, src)
            labels.append([left+1, top+1, right+1, bottom+1, THRESHOLDS.index(threshold)])
    return np.asarray(features), np.asarray(labels), reference, local


def evaluate_edge_model(model, reference: np.ndarray, local: np.ndarray, font_path: str | None = None) -> dict:
    matches = tests = intersections = unions = 0
    for phase in range(PHASE_COUNT):
        for glyph_index in range(len(GLYPH_GRID_TEXT)):
            x1, x2 = glyph_index*TILE_W, (glyph_index+1)*TILE_W; y1, y2 = phase*TILE_H, (phase+1)*TILE_H
            src, ref = local[y1:y2, x1:x2], reference[y1:y2, x1:x2] > 0
            row_features = extract_features(src, phase)
            if font_path:
                row_features += list(extract_outline_features(font_path, GLYPH_GRID_TEXT[glyph_index], phase))
            predicted = model.predict(np.asarray([row_features]))[0]
            left, top, right, bottom = (int(value)-1 for value in predicted[:4]); threshold = THRESHOLDS[int(predicted[4])]
            candidate = _adjust_edges(src, left, top, right, bottom) >= threshold
            m, t = _boundary_agreement(ref, candidate); matches += m; tests += t
            intersections += int(np.count_nonzero(ref & candidate)); unions += int(np.count_nonzero(ref | candidate))
    return {"collision_decision_agreement": matches/tests, "binary_iou": intersections/unions}


def evaluate_model(model, reference: np.ndarray, local: np.ndarray) -> dict:
    matches = tests = intersections = unions = 0
    exact_labels = 0
    samples = 0
    for phase in range(PHASE_COUNT):
        for glyph_index in range(len(GLYPH_GRID_TEXT)):
            x1, x2 = glyph_index*TILE_W, (glyph_index+1)*TILE_W
            y1, y2 = phase*TILE_H, (phase+1)*TILE_H
            tile_local, tile_reference = local[y1:y2, x1:x2], reference[y1:y2, x1:x2]
            predicted = model.predict(np.asarray([extract_features(tile_local, phase)]))[0]
            dx, dy, morph, threshold = int(predicted[0])-1, int(predicted[1])-1, int(predicted[2])-1, THRESHOLDS[int(predicted[3])]
            candidate = _shift(_morph(tile_local, morph), dx, dy) >= threshold
            target = tile_reference > 0
            m, t = _boundary_agreement(target, candidate); matches += m; tests += t
            intersections += int(np.count_nonzero(target & candidate)); unions += int(np.count_nonzero(target | candidate))
            exact_labels += int(tuple(best_correction(tile_reference, tile_local)) == (dx, dy, morph, threshold)); samples += 1
    return {"samples": samples, "binary_iou": intersections/unions if unions else 1.0, "collision_decision_agreement": matches/tests if tests else 1.0, "exact_parameter_accuracy": exact_labels/samples}


def evaluate_baseline_and_oracle(reference: np.ndarray, local: np.ndarray) -> tuple[dict, dict]:
    totals = {"baseline": [0, 0, 0, 0], "oracle": [0, 0, 0, 0]}
    for phase in range(PHASE_COUNT):
        for glyph_index in range(len(GLYPH_GRID_TEXT)):
            x1, x2 = glyph_index*TILE_W, (glyph_index+1)*TILE_W
            y1, y2 = phase*TILE_H, (phase+1)*TILE_H
            src, ref = local[y1:y2, x1:x2], reference[y1:y2, x1:x2] > 0
            dx, dy, morph, threshold = best_correction(reference[y1:y2, x1:x2], src)
            candidates = {"baseline": src > 0, "oracle": _shift(_morph(src, morph), dx, dy) >= threshold}
            for name, candidate in candidates.items():
                m, t = _boundary_agreement(ref, candidate)
                totals[name][0] += m; totals[name][1] += t
                totals[name][2] += int(np.count_nonzero(ref & candidate)); totals[name][3] += int(np.count_nonzero(ref | candidate))
    def result(values):
        return {"collision_decision_agreement": values[0]/values[1], "binary_iou": values[2]/values[3]}
    return result(totals["baseline"]), result(totals["oracle"])


def _adjust_edges(mask: np.ndarray, left: int, top: int, right: int, bottom: int) -> np.ndarray:
    result = mask.copy()
    # -1 expands outward; +1 removes one directional boundary pixel.
    for value, dx, dy in ((left, -1, 0), (right, 1, 0), (top, 0, -1), (bottom, 0, 1)):
        if value < 0:
            result = np.maximum(result, _shift(result, dx, dy))
        elif value > 0:
            result = np.minimum(result, _shift(result, -dx, -dy))
    return result


def best_edge_correction(reference: np.ndarray, local: np.ndarray):
    target = reference > 0
    best_key = None; best = (0, 0, 0, 0, 1)
    for left in (-1, 0, 1):
        for top in (-1, 0, 1):
            for right in (-1, 0, 1):
                for bottom in (-1, 0, 1):
                    adjusted = _adjust_edges(local, left, top, right, bottom)
                    for threshold in THRESHOLDS:
                        candidate = adjusted >= threshold
                        m, t = _boundary_agreement(target, candidate)
                        agreement = m/t if t else 1.0
                        key = (agreement, _iou(target, candidate), -(abs(left)+abs(top)+abs(right)+abs(bottom)))
                        if best_key is None or key > best_key:
                            best_key = key; best = (left, top, right, bottom, threshold)
    return best


def evaluate_edge_oracle(reference: np.ndarray, local: np.ndarray) -> dict:
    matches = tests = intersections = unions = 0
    for phase in range(PHASE_COUNT):
        for glyph_index in range(len(GLYPH_GRID_TEXT)):
            x1, x2 = glyph_index*TILE_W, (glyph_index+1)*TILE_W; y1, y2 = phase*TILE_H, (phase+1)*TILE_H
            src, ref = local[y1:y2, x1:x2], reference[y1:y2, x1:x2] > 0
            left, top, right, bottom, threshold = best_edge_correction(reference[y1:y2, x1:x2], src)
            candidate = _adjust_edges(src, left, top, right, bottom) >= threshold
            m, t = _boundary_agreement(ref, candidate); matches += m; tests += t
            intersections += int(np.count_nonzero(ref & candidate)); unions += int(np.count_nonzero(ref | candidate))
    return {"collision_decision_agreement": matches/tests, "binary_iou": intersections/unions}


def main() -> int:
    root = Path("tmp/geometry_conditioned_cooltype")
    train_names = ["2v_CCWildWordsRoman", "ArialMT", "ComicSansMS", "Impact"]
    train_specs = [
        (Path("tmp/cooltype_glyph_grid/photoshop_smooth.png"), get_font_path("2v_CCWildWordsRoman")),
        (Path("tmp/cooltype_glyph_grid/photoshop_arial_smooth.png"), get_font_path("ArialMT")),
        (Path("tmp/cooltype_glyph_grid/photoshop_comic_smooth.png"), get_font_path("ComicSansMS")),
        (Path("tmp/cooltype_glyph_grid/photoshop_impact_smooth.png"), get_font_path("Impact")),
    ]
    train_sets = [build_dataset(path, font) for path, font in train_specs]
    x_train = np.concatenate([item[0] for item in train_sets]); y_train = np.concatenate([item[1] for item in train_sets])
    model = RandomForestClassifier(n_estimators=240, min_samples_leaf=3, max_features="sqrt", class_weight="balanced", random_state=42, n_jobs=-1)
    model.fit(x_train, y_train)
    x_test, y_test, reference, local = build_dataset(Path("tmp/cooltype_glyph_grid/photoshop_georgia_smooth.png"), get_font_path("Georgia"))
    baseline, oracle = evaluate_baseline_and_oracle(reference, local)
    edge_train_sets = [build_edge_dataset(path, font) for path, font in train_specs]
    edge_model = RandomForestClassifier(n_estimators=320, min_samples_leaf=2, max_features="sqrt", class_weight="balanced", random_state=84, n_jobs=-1)
    edge_model.fit(np.concatenate([item[0] for item in edge_train_sets]), np.concatenate([item[1] for item in edge_train_sets]))
    _, _, edge_reference, edge_local = build_edge_dataset(Path("tmp/cooltype_glyph_grid/photoshop_georgia_smooth.png"), get_font_path("Georgia"))
    report = {"train_fonts": train_names, "held_out_font": "Georgia", "train_samples": int(len(x_train)), "baseline": baseline, "geometry_model": evaluate_model(model, reference, local), "oracle": oracle, "asymmetric_edge_model": evaluate_edge_model(edge_model, edge_reference, edge_local), "asymmetric_edge_oracle": evaluate_edge_oracle(reference, local)}
    root.mkdir(parents=True, exist_ok=True); (root / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
