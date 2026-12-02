# -*- coding: utf-8 -*-
"""Predict collision-relevant support extrema with a strict font holdout."""

from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path

import freetype
import numpy as np
from PIL import Image
from sklearn.ensemble import ExtraTreesRegressor

from experiments.cooltype_compat_lab import GLYPH_GRID_TEXT, PHASE_COUNT, render_local_glyph_phase_grid
from experiments.geometry_conditioned_cooltype import extract_features, extract_outline_features
from experiments.vector_scan_converter import flatten_outline
from utils.font_registry import get_font_path


ANGLES = tuple(np.linspace(0.0, math.pi, 16, endpoint=False))


def _longest_runs(binary: np.ndarray, axis: int) -> list[int]:
    lines = binary if axis == 1 else binary.T
    runs = []
    for line in lines:
        padded = np.pad(line.astype(np.int8), 1)
        changes = np.diff(padded)
        starts = np.flatnonzero(changes == 1)
        ends = np.flatnonzero(changes == -1)
        if len(starts):
            runs.append(int(np.max(ends - starts)))
    return runs


@lru_cache(maxsize=128)
def estimate_standard_stems(font_path: str, font_size_pt: float = 30.0) -> tuple[float, float]:
    face = freetype.Face(font_path)
    face.set_char_size(int(round(font_size_pt * 64)), int(round(font_size_pt * 64)), 72, 72)
    flags = freetype.FT_LOAD_DEFAULT | freetype.FT_LOAD_NO_HINTING | freetype.FT_LOAD_NO_BITMAP

    def bitmap(character: str) -> np.ndarray:
        face.load_char(character, flags)
        face.glyph.render(freetype.FT_RENDER_MODE_NORMAL)
        slot = face.glyph.bitmap
        raw = np.asarray(slot.buffer, dtype=np.uint8).reshape(int(slot.rows), int(slot.pitch))
        return raw[:, : int(slot.width)] > 0

    lower_l = bitmap("l")
    capital_h = bitmap("H")
    column_heights = np.count_nonzero(lower_l, axis=0)
    tall_columns = column_heights >= max(1.0, float(column_heights.max()) * 0.6)
    vertical_runs = _longest_runs(tall_columns[None, :], axis=1)
    horizontal_runs = _longest_runs(capital_h, axis=0)
    vertical = float(max(vertical_runs, default=1))
    horizontal = float(min(horizontal_runs, default=vertical))
    return vertical, horizontal


def _extrema(mask: np.ndarray, angle: float) -> tuple[float, float]:
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return 0.0, 0.0
    projection = xs * math.cos(angle) + ys * math.sin(angle)
    return float(projection.min()), float(projection.max())


def _outline_edge_features(contours: list[np.ndarray], angle: float, high: bool) -> list[float]:
    if not contours:
        return [0.0] * 14
    normal = np.array([math.cos(angle), math.sin(angle)])
    tangent_axis = np.array([-normal[1], normal[0]])
    points = np.concatenate(contours)
    projection = points @ normal
    tangent = points @ tangent_axis
    extreme = float(projection.max() if high else projection.min())
    distance = extreme - projection if high else projection - extreme
    features: list[float] = []
    for width in (0.25, 0.5, 1.0):
        selected = tangent[distance <= width]
        features.extend([
            float(len(selected)),
            float(np.std(selected)) if len(selected) else 0.0,
            float(np.ptp(selected)) if len(selected) else 0.0,
        ])
    best_contour = min(
        contours,
        key=lambda contour: float(np.min(np.abs((contour @ normal) - extreme))),
    )
    values = best_contour @ normal
    index = int(np.argmax(values) if high else np.argmin(values))
    previous = best_contour[(index - 1) % len(best_contour)]
    current = best_contour[index]
    following = best_contour[(index + 1) % len(best_contour)]
    incoming = current - previous
    outgoing = following - current
    incoming /= max(float(np.linalg.norm(incoming)), 1e-9)
    outgoing /= max(float(np.linalg.norm(outgoing)), 1e-9)
    features.extend([
        float(incoming @ outgoing),
        float(incoming[0] * outgoing[1] - incoming[1] * outgoing[0]),
        float(abs(incoming @ normal)),
        float(abs(outgoing @ normal)),
        extreme - math.floor(extreme),
    ])
    return features


def load_font(root: Path, font_name: str, slug: str):
    font_path = get_font_path(font_name)
    reference = np.asarray(Image.open(root / f"photoshop_{slug}_strong.png").convert("RGBA"))[:, :, 3] > 0
    local = render_local_glyph_phase_grid(font_path, 30, 72) > 0
    vertical_stem, horizontal_stem = estimate_standard_stems(font_path)
    stem_features = [
        vertical_stem,
        horizontal_stem,
        round(vertical_stem * 4.0) / 4.0,
        round(horizontal_stem * 4.0) / 4.0,
        1.0 / max(vertical_stem, 0.25),
        1.0 / max(horizontal_stem, 0.25),
    ]
    face = freetype.Face(font_path)
    face.set_char_size(30 * 64, 30 * 64, 72, 72)
    matrix = freetype.Matrix(65536, 0, 0, 65536)
    flags = freetype.FT_LOAD_DEFAULT | freetype.FT_LOAD_NO_HINTING | freetype.FT_LOAD_NO_BITMAP
    rows = []
    for phase in range(PHASE_COUNT):
        face.set_transform(matrix, freetype.Vector(phase, 0))
        for glyph_index, glyph in enumerate(GLYPH_GRID_TEXT):
            y1, y2 = phase * 70, (phase + 1) * 70
            x1, x2 = glyph_index * 80, (glyph_index + 1) * 80
            source = local[y1:y2, x1:x2]
            target = reference[y1:y2, x1:x2]
            base = extract_features(source.astype(np.uint8) * 255, phase)
            base += list(extract_outline_features(font_path, glyph, phase))
            base += stem_features
            face.load_char(glyph, flags)
            contours = flatten_outline(face.glyph.outline, 16)
            for angle in ANGLES:
                local_low, local_high = _extrema(source, angle)
                ref_low, ref_high = _extrema(target, angle)
                features = base + [
                    math.sin(angle), math.cos(angle),
                    local_low, local_high, local_high - local_low,
                ]
                features += _outline_edge_features(contours, angle, high=False)
                features += _outline_edge_features(contours, angle, high=True)
                rows.append((features, ref_low - local_low, ref_high - local_high, ref_low, ref_high, local_low, local_high))
    return rows


def evaluate(rows, low_model=None, high_model=None, deadband: float = 0.0) -> dict:
    exact_low = exact_high = matches = tests = 0
    absolute_error = []
    if low_model is None:
        low_corrections = np.zeros(len(rows))
        high_corrections = np.zeros(len(rows))
    else:
        vectors = np.asarray([row[0] for row in rows])
        low_corrections = low_model.predict(vectors)
        high_corrections = high_model.predict(vectors)
        if deadband:
            low_corrections[np.abs(low_corrections) < deadband] = 0.0
            high_corrections[np.abs(high_corrections) < deadband] = 0.0
    for row, low_correction, high_correction in zip(rows, low_corrections, high_corrections):
        _, low_delta, high_delta, ref_low, ref_high, local_low, local_high = row
        predicted_low = local_low + float(low_correction)
        predicted_high = local_high + float(high_correction)
        exact_low += int(abs(predicted_low - ref_low) < 0.25)
        exact_high += int(abs(predicted_high - ref_high) < 0.25)
        absolute_error.extend((abs(predicted_low - ref_low), abs(predicted_high - ref_high)))
        for delta in (-3, -2, -1, 0, 1, 2, 3):
            low_boundary = ref_low + delta
            high_boundary = ref_high - delta
            matches += int((ref_low < low_boundary) == (predicted_low < low_boundary)); tests += 1
            matches += int((ref_high > high_boundary) == (predicted_high > high_boundary)); tests += 1
    endpoints = len(rows) * 2
    return {
        "probe_agreement": matches / tests,
        "probe_matches": matches,
        "probe_tests": tests,
        "probe_mismatches": tests - matches,
        "exact_extrema_0_25px": (exact_low + exact_high) / endpoints,
        "mean_absolute_error_px": float(np.mean(absolute_error)),
        "max_absolute_error_px": float(np.max(absolute_error)),
    }


def mismatch_details(rows, low_model, high_model, deadband: float) -> list[dict]:
    vectors = np.asarray([row[0] for row in rows])
    low_corrections = low_model.predict(vectors)
    high_corrections = high_model.predict(vectors)
    low_corrections[np.abs(low_corrections) < deadband] = 0.0
    high_corrections[np.abs(high_corrections) < deadband] = 0.0
    details = []
    for index, (row, low_correction, high_correction) in enumerate(zip(rows, low_corrections, high_corrections)):
        _, _, _, ref_low, ref_high, local_low, local_high = row
        predicted_low = local_low + float(low_correction)
        predicted_high = local_high + float(high_correction)
        phase = index // (len(GLYPH_GRID_TEXT) * len(ANGLES))
        remainder = index % (len(GLYPH_GRID_TEXT) * len(ANGLES))
        glyph_index = remainder // len(ANGLES)
        angle_index = remainder % len(ANGLES)
        for delta in (-3, -2, -1, 0, 1, 2, 3):
            low_boundary = ref_low + delta
            high_boundary = ref_high - delta
            if (ref_low < low_boundary) != (predicted_low < low_boundary):
                details.append({"phase": phase, "glyph": GLYPH_GRID_TEXT[glyph_index], "angle_index": angle_index, "side": "low", "delta": delta})
            if (ref_high > high_boundary) != (predicted_high > high_boundary):
                details.append({"phase": phase, "glyph": GLYPH_GRID_TEXT[glyph_index], "angle_index": angle_index, "side": "high", "delta": delta})
    return details


def main() -> int:
    root = Path("tmp/cooltype_glyph_grid")
    train_specs = (
        ("ArialMT", "arial"),
        ("Georgia", "georgia"),
        ("Impact", "impact"),
        ("ComicSansMS", "comic"),
    )
    train = sum((load_font(root, font_name, slug) for font_name, slug in train_specs), [])
    validation = load_font(root, "TrebuchetMS", "trebuchet")
    heldout = load_font(root, "Verdana", "verdana")
    x = np.asarray([row[0] for row in train])
    low_y = np.asarray([row[1] for row in train])
    high_y = np.asarray([row[2] for row in train])
    settings = dict(n_estimators=320, min_samples_leaf=4, max_features=0.7, n_jobs=-1, random_state=2031)
    low_model = ExtraTreesRegressor(**settings).fit(x, low_y)
    high_model = ExtraTreesRegressor(**{**settings, "random_state": 2032}).fit(x, high_y)
    deadbands = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75)
    selected_deadband = max(
        deadbands,
        key=lambda value: (
            evaluate(validation, low_model, high_model, value)["probe_agreement"],
            -value,
        ),
    )
    report = {
        "train_fonts": [font_name for font_name, _ in train_specs],
        "heldout_font": "Verdana",
        "validation_font": "TrebuchetMS",
        "train_rows": len(train),
        "selected_deadband_px": selected_deadband,
        "train_baseline": evaluate(train),
        "train_model": evaluate(train, low_model, high_model, selected_deadband),
        "validation_baseline": evaluate(validation),
        "validation_model": evaluate(validation, low_model, high_model, selected_deadband),
        "heldout_baseline": evaluate(heldout),
        "heldout_model": evaluate(heldout, low_model, high_model, selected_deadband),
        "heldout_mismatch_details": mismatch_details(heldout, low_model, high_model, selected_deadband),
    }
    (root / "support_function_holdout.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
