# -*- coding: utf-8 -*-
"""Ablate local Alt-frame residual corrections without touching the runtime.

The current first-principles frame model is close but does not meet the final
1/64 px gate on truly-fresh fonts.  This experiment trains residual candidates
only on the existing calibration corpus and evaluates them on fresh holdout.
If a candidate worsens holdout, it is explicitly rejected.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from fontTools.ttLib import TTFont

from experiments.local_alt_frame_predictor import LINE_COUNTS, font_index, predict_min_height, reference_cap_height


FEATURES = (
    "hhea_descent", "typo_ascent", "typo_descent", "typo_gap",
    "s_cap", "sx_height", "cap_ref", "has_s_cap", "head_y_max", "head_y_min",
    "size_ratio", "line_count", "bias",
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
        os2, hhea, head = font["OS/2"], font["hhea"], font["head"]
        return {
            "hhea_descent": -hhea.descent / units,
            "typo_ascent": os2.sTypoAscender / units,
            "typo_descent": -os2.sTypoDescender / units,
            "typo_gap": os2.sTypoLineGap / units,
            "s_cap": getattr(os2, "sCapHeight", 0) / units,
            "sx_height": getattr(os2, "sxHeight", 0) / units,
            "cap_ref": reference_cap_height(font_name),
            "has_s_cap": 1.0 if getattr(os2, "sCapHeight", 0) > 0 else 0.0,
            "head_y_max": head.yMax / units,
            "head_y_min": -head.yMin / units,
        }
    finally:
        font.close()


def _features(row: dict, cache: dict[str, dict[str, float]]) -> list[float]:
    font_name, size, line_count, _ = _parse_row(row)
    cache.setdefault(font_name, _metrics(font_name))
    values = cache[font_name]
    return [
        values["hhea_descent"], values["typo_ascent"], values["typo_descent"], values["typo_gap"],
        values["s_cap"], values["sx_height"], values["cap_ref"], values["has_s_cap"],
        values["head_y_max"], values["head_y_min"], size / 30.0, float(line_count), 1.0,
    ]


def _base_prediction(row: dict, coefficients: list[float]) -> float:
    font_name, size, line_count, leading = _parse_row(row)
    return predict_min_height(font_name, size, leading, line_count, coefficients)


def _score(rows: list[dict], coefficients: list[float], residual: np.ndarray | None, cache: dict[str, dict[str, float]]) -> dict:
    details = []
    for row in rows:
        predicted = _base_prediction(row, coefficients)
        if residual is not None:
            predicted = math.ceil((predicted + float(np.dot(_features(row, cache), residual))) * 64.0) / 64.0
        signed_error = row["minH"] - predicted
        details.append({"id": row["id"], "actual": row["minH"], "predicted": predicted, "signed_error": signed_error, "error": abs(signed_error)})
    errors = [item["error"] for item in details]
    return {"mae_px": sum(errors) / len(errors), "max_error_px": max(errors), "details": details}


def run(root: Path = Path("tmp/alt_frame_probe")) -> dict:
    model = json.loads((root / "predictor.json").read_text(encoding="utf-8"))
    coefficients = model["coefficients"]
    train_rows = json.loads((root / "report.json").read_text(encoding="utf-8"))
    fresh_rows = json.loads((root / "fresh_holdout.json").read_text(encoding="utf-8"))
    cache: dict[str, dict[str, float]] = {}
    base_train = _score(train_rows, coefficients, None, cache)
    base_fresh = _score(fresh_rows, coefficients, None, cache)
    x = np.asarray([_features(row, cache) for row in train_rows])
    y = np.asarray([row["minH"] - _base_prediction(row, coefficients) for row in train_rows])
    candidates = []
    for ridge in (0.0, 1e-3, 1e-2, 1e-1, 1.0, 10.0):
        penalty = np.eye(x.shape[1]) * ridge
        penalty[-1, -1] = 0.0
        residual = np.linalg.solve(x.T @ x + penalty, x.T @ y)
        candidates.append({
            "ridge": ridge,
            "coefficients": residual.tolist(),
            "train": _score(train_rows, coefficients, residual, cache),
            "fresh": _score(fresh_rows, coefficients, residual, cache),
        })
    best = min(candidates, key=lambda item: item["fresh"]["max_error_px"])
    report = {
        "schema": "alt-frame-residual-ablation-v1",
        "feature_names": FEATURES,
        "base": {"train": base_train, "fresh": base_fresh},
        "best_candidate": best,
        "decision": "rejected" if best["fresh"]["max_error_px"] >= base_fresh["max_error_px"] else "candidate_only",
        "reason": "Residual model trained on calibration corpus does not improve truly-fresh max error" if best["fresh"]["max_error_px"] >= base_fresh["max_error_px"] else "Improves fresh holdout but still requires independent validation",
    }
    output = root / "alt_frame_residual_ablation.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False, indent=2))
