# -*- coding: utf-8 -*-
"""Falsifiable test of a Photoshop-measured glyph/pair atlas.

Photoshop produces disposable measurements (single glyphs, adjacent pairs and
held-out full strings). Reconstruction uses only the saved PNG atlas.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from experiments.compare_photoshop_collision_parity import ParityCase, capture_photoshop_masks
from utils.font_registry import get_font_path


FONT_NAME = "2v_CCWildWordsRoman"
SIZE_PT = 30.0
TEST_STRINGS = ("АБРАКАДАБРА", "ПРОВЕРКА!", "КОЛЛИЗИЯ?", "ТИХИЙЁЖ")


def build_measurement_cases() -> tuple[list[ParityCase], dict[str, str]]:
    font_path = get_font_path(FONT_NAME)
    symbols = sorted(set("".join(TEST_STRINGS)))
    pairs = sorted(set(text[index:index + 2] for text in TEST_STRINGS for index in range(len(text) - 1)))
    texts = symbols + pairs + list(TEST_STRINGS)
    ids: dict[str, str] = {}
    cases: list[ParityCase] = []
    for index, text in enumerate(texts):
        case_id = f"atlas_{index:03d}"
        ids[text] = case_id
        cases.append(ParityCase(case_id, text, FONT_NAME, font_path, SIZE_PT, 72.0))
    return cases, ids


def run_experiment(root: Path) -> dict:
    cases, ids = build_measurement_cases()
    reference_dir = root / "photoshop"
    capture_photoshop_masks(cases, reference_dir)
    masks = {text: _load_mask(reference_dir / f"{case_id}.png") for text, case_id in ids.items()}
    pair_models = {pair: _fit_pair(pair, masks[pair[0]], masks[pair[1]], masks[pair]) for pair in ids if len(pair) == 2}

    rows = []
    for text in TEST_STRINGS:
        reconstructed = _reconstruct(text, masks, pair_models)
        reconstructed_pairs = _reconstruct_from_pair_bitmaps(text, masks, pair_models)
        reference = masks[text]
        row = _metrics(text, reference, reconstructed)
        pair_row = _metrics(text, reference, reconstructed_pairs)
        row.update({f"pair_bitmap_{key}": value for key, value in pair_row.items() if key != "text"})
        rows.append(row)

    report = {
        "font": FONT_NAME,
        "size_pt": SIZE_PT,
        "strings": len(rows),
        "glyphs": len([key for key in ids if len(key) == 1]),
        "pairs": len(pair_models),
        "mean_binary_iou": float(np.mean([row["binary_iou"] for row in rows])),
        "min_binary_iou": min(row["binary_iou"] for row in rows),
        "mean_exact_alpha_pixel_ratio": float(np.mean([row["exact_alpha_pixel_ratio"] for row in rows])),
        "mean_pair_bitmap_iou": float(np.mean([row["pair_bitmap_binary_iou"] for row in rows])),
        "mean_pair_bitmap_exact_alpha_pixel_ratio": float(np.mean([row["pair_bitmap_exact_alpha_pixel_ratio"] for row in rows])),
        "glyph_collision_decision_agreement": sum(row["collision_decision_matches"] for row in rows) / sum(row["collision_decision_tests"] for row in rows),
        "pair_bitmap_collision_decision_agreement": sum(row["pair_bitmap_collision_decision_matches"] for row in rows) / sum(row["pair_bitmap_collision_decision_tests"] for row in rows),
        "all_pixels_exact": all(row["exact_alpha_pixel_ratio"] == 1.0 for row in rows),
        "rows": rows,
        "pair_models": pair_models,
    }
    root.mkdir(parents=True, exist_ok=True)
    (root / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def _fit_pair(pair: str, first: np.ndarray, second: np.ndarray, target: np.ndarray) -> dict:
    best = None
    for dx in range(0, 101):
        for dy in range(-2, 3):
            combined = np.maximum(first, _shift(second, dx, dy))
            score = _iou(combined > 0, target > 0)
            candidate = (score, -abs(dy), -dx, dx, dy)
            if best is None or candidate > best:
                best = candidate
    assert best is not None
    return {"advance_x": best[3], "offset_y": best[4], "pair_fit_iou": best[0]}


def _reconstruct(text: str, masks: dict[str, np.ndarray], pair_models: dict[str, dict]) -> np.ndarray:
    canvas = np.zeros_like(next(iter(masks.values())))
    x = 0
    y = 0
    canvas = np.maximum(canvas, masks[text[0]])
    for index in range(1, len(text)):
        model = pair_models[text[index - 1:index + 1]]
        x += int(model["advance_x"])
        y += int(model["offset_y"])
        canvas = np.maximum(canvas, _shift(masks[text[index]], x, y))
    return canvas


def _reconstruct_from_pair_bitmaps(text: str, masks: dict[str, np.ndarray], pair_models: dict[str, dict]) -> np.ndarray:
    if len(text) < 2:
        return masks[text].copy()
    canvas = np.zeros_like(next(iter(masks.values())))
    x = 0
    y = 0
    for index in range(len(text) - 1):
        pair = text[index:index + 2]
        canvas = np.maximum(canvas, _shift(masks[pair], x, y))
        model = pair_models[pair]
        x += int(model["advance_x"])
        y += int(model["offset_y"])
    return canvas


def _metrics(text: str, reference: np.ndarray, reconstructed: np.ndarray) -> dict:
    exact = float(np.mean(reference == reconstructed))
    matches = tests = 0
    bounds = _bounds(reference)
    if bounds:
        for side in range(4):
            for delta in range(-4, 5):
                rect = list(bounds); rect[side] += delta
                matches += int(_outside_rect(reference > 0, rect) == _outside_rect(reconstructed > 0, rect))
                tests += 1
    return {
        "text": text,
        "binary_iou": _iou(reference > 0, reconstructed > 0),
        "exact_alpha_pixel_ratio": exact,
        "different_pixels": int(np.count_nonzero(reference != reconstructed)),
        "reference_ink_pixels": int(np.count_nonzero(reference)),
        "reconstructed_ink_pixels": int(np.count_nonzero(reconstructed)),
        "collision_decision_matches": matches,
        "collision_decision_tests": tests,
        "collision_decision_agreement": matches / tests if tests else 1.0,
    }


def _shift(mask: np.ndarray, dx: int, dy: int) -> np.ndarray:
    result = np.zeros_like(mask)
    src_x1, src_x2 = max(0, -dx), min(mask.shape[1], mask.shape[1] - dx)
    src_y1, src_y2 = max(0, -dy), min(mask.shape[0], mask.shape[0] - dy)
    if src_x1 < src_x2 and src_y1 < src_y2:
        result[src_y1 + dy:src_y2 + dy, src_x1 + dx:src_x2 + dx] = mask[src_y1:src_y2, src_x1:src_x2]
    return result


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    union = int(np.count_nonzero(a | b))
    return int(np.count_nonzero(a & b)) / union if union else 1.0


def _load_mask(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGBA"))[:, :, 3]


def _bounds(mask: np.ndarray) -> list[int] | None:
    ys, xs = np.nonzero(mask)
    return None if not len(xs) else [int(xs.min()), int(ys.min()), int(xs.max() + 1), int(ys.max() + 1)]


def _outside_rect(mask: np.ndarray, rect: list[int]) -> bool:
    left, top, right, bottom = rect
    inside = np.zeros_like(mask, dtype=bool)
    inside[max(0, top):min(mask.shape[0], bottom), max(0, left):min(mask.shape[1], right)] = True
    return bool(np.any(mask & ~inside))


def main() -> int:
    report = run_experiment(Path("tmp/photoshop_glyph_atlas_theory"))
    print(json.dumps({key: value for key, value in report.items() if key not in {"rows", "pair_models"}}, ensure_ascii=False, indent=2))
    for row in report["rows"]:
        print(f"{row['text']}: glyphIoU={row['binary_iou']:.6f}, pairIoU={row['pair_bitmap_binary_iou']:.6f}, pairExact={row['pair_bitmap_exact_alpha_pixel_ratio']:.6f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
