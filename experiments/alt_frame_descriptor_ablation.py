# -*- coding: utf-8 -*-
"""Ablate descriptor-box-inspired Alt-frame predictors.

Photoshop descriptors expose a text ``boundingBox.bottom`` value that is close
to paragraph frame inset for some fonts.  This experiment checks whether that
observable can replace the current OS/2/hhea model without using fresh holdout
for fitting.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from fontTools.ttLib import TTFont

from experiments.local_alt_frame_predictor import LINE_COUNTS, font_index, predict_min_height, reference_cap_height


FEATURE_SETS = (
    ("typo_ascent", "typo_gap", "cap_ref", "hhea_descent"),
    ("typo_ascent", "typo_gap", "s_cap", "cap_ref", "hhea_descent", "has_s_cap"),
    ("typo_ascent", "typo_gap", "s_cap", "sx_height", "cap_ref", "hhea_descent", "has_s_cap"),
)


def _parse_row(row: dict) -> tuple[str, float, int, float]:
    if "font" in row:
        return row["font"], float(row["fontSize"]), int(row["lineCount"]), float(row["leading"])
    font, size, index = row["id"].rsplit("_", 2)
    size = float(size)
    return font, size, LINE_COUNTS[int(index)], size * 1.2


def _metrics(font_name: str) -> dict[str, float]:
    path, face_index = font_index()[font_name]
    font = TTFont(path, fontNumber=face_index, lazy=True)
    try:
        units = float(font["head"].unitsPerEm)
        os2, hhea = font["OS/2"], font["hhea"]
        return {
            "hhea_descent": -hhea.descent / units,
            "typo_ascent": os2.sTypoAscender / units,
            "typo_gap": os2.sTypoLineGap / units,
            "s_cap": getattr(os2, "sCapHeight", 0) / units,
            "sx_height": getattr(os2, "sxHeight", 0) / units,
            "cap_ref": reference_cap_height(font_name),
            "has_s_cap": 1.0 if getattr(os2, "sCapHeight", 0) > 0 else 0.0,
        }
    finally:
        font.close()


def _features(font_name: str, names: tuple[str, ...], cache: dict[str, dict[str, float]]) -> list[float]:
    cache.setdefault(font_name, _metrics(font_name))
    return [cache[font_name][name] for name in names] + [1.0]


def _fit(names: tuple[str, ...], targets: dict[str, float], cache: dict[str, dict[str, float]]) -> np.ndarray:
    x = np.asarray([_features(font, names, cache) for font in targets])
    y = np.asarray([targets[font] for font in targets])
    return np.linalg.lstsq(x, y, rcond=None)[0]


def _score(rows: list[dict], names: tuple[str, ...], coefficients: np.ndarray, cache: dict[str, dict[str, float]]) -> dict:
    details = []
    for row in rows:
        font_name, size, line_count, leading = _parse_row(row)
        ratio = float(np.dot(_features(font_name, names, cache), coefficients))
        predicted = math.ceil((leading * (line_count - 1) + size * ratio) * 64.0) / 64.0
        signed_error = row["minH"] - predicted
        details.append({"id": row["id"], "actual": row["minH"], "predicted": predicted, "signed_error": signed_error, "error": abs(signed_error)})
    errors = [item["error"] for item in details]
    return {"mae_px": sum(errors) / len(errors), "max_error_px": max(errors), "details": details}


def run(root: Path = Path("tmp/alt_frame_probe")) -> dict:
    train_rows = json.loads((root / "report.json").read_text(encoding="utf-8"))
    fresh_rows = json.loads((root / "fresh_holdout.json").read_text(encoding="utf-8"))
    descriptor_boxes = json.loads((root / "descriptor_boxes.json").read_text(encoding="utf-8"))
    base_coefficients = json.loads((root / "predictor.json").read_text(encoding="utf-8"))["coefficients"]
    actual_targets: dict[str, list[float]] = {}
    for row in train_rows:
        font_name, size, line_count, leading = _parse_row(row)
        if size == 30.0 and line_count in (1, 2):
            actual_targets.setdefault(font_name, []).append((row["minH"] - leading * (line_count - 1)) / size)
    targets = {
        "actual_30pt_frame_ratio": {font: sum(values) / len(values) for font, values in actual_targets.items()},
        "descriptor_bbox_bottom_ratio": {font: box["bottom"] / 30.0 for font, box in descriptor_boxes.items()},
    }
    cache: dict[str, dict[str, float]] = {}
    candidates = []
    for target_name, target_values in targets.items():
        for names in FEATURE_SETS:
            coefficients = _fit(names, target_values, cache)
            candidates.append({
                "target": target_name,
                "feature_names": names,
                "coefficients": coefficients.tolist(),
                "train": _score(train_rows, names, coefficients, cache),
                "fresh": _score(fresh_rows, names, coefficients, cache),
            })
    base_details = []
    for row in fresh_rows:
        font_name, size, line_count, leading = _parse_row(row)
        predicted = predict_min_height(font_name, size, leading, line_count, base_coefficients)
        signed_error = row["minH"] - predicted
        base_details.append({"id": row["id"], "actual": row["minH"], "predicted": predicted, "signed_error": signed_error, "error": abs(signed_error)})
    base_errors = [item["error"] for item in base_details]
    base_fresh = {"mae_px": sum(base_errors) / len(base_errors), "max_error_px": max(base_errors), "details": base_details}
    best = min(candidates, key=lambda item: item["fresh"]["max_error_px"])
    report = {
        "schema": "alt-frame-descriptor-ablation-v1",
        "base_fresh": base_fresh,
        "best_candidate": best,
        "decision": "rejected" if best["fresh"]["max_error_px"] >= base_fresh["max_error_px"] else "candidate_only",
        "reason": "Descriptor-box surrogate does not improve truly-fresh max error" if best["fresh"]["max_error_px"] >= base_fresh["max_error_px"] else "Improves fresh holdout but still needs independent validation",
    }
    output = root / "alt_frame_descriptor_ablation.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False, indent=2))
