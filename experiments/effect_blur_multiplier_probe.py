"""Fit the local blur extent against already captured Photoshop parameter cases.

This is an offline analysis only: it reuses PNGs produced by
``preset_font_effect_collision_holdout`` and never asks Photoshop to render.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from experiments.compare_photoshop_collision_parity import ParityCase, render_local_mask
from experiments.local_cooltype_api import EffectSpec, _kernel, _spread_blur
from experiments.preset_font_boundary_audit import classify_binary_difference
from experiments.preset_font_effect_collision_holdout import INTERMEDIATE_EFFECTS, MISSING_INTEGER_EFFECTS, OPACITY_EFFECTS, PARAMETER_EFFECTS, TEXT


MULTIPLIERS = (0.70, 0.71, 0.72, 0.73, 0.74, 0.75, 0.76, 0.78, 0.80)
TARGET_EFFECTS = {"glow5_opacity_25", "glow5_opacity_50"}
CAPTURE_ROOT = Path("tmp/preset_font_effect_opacity_holdout")
EFFECT_SPECS = PARAMETER_EFFECTS | INTERMEDIATE_EFFECTS | MISSING_INTEGER_EFFECTS | OPACITY_EFFECTS


def _effects_with_blur_multiplier(base: np.ndarray, spec: EffectSpec, multiplier: float) -> np.ndarray:
    output = np.zeros_like(base)
    if spec.stroke_px > 0:
        output = np.maximum(output, cv2.dilate(base, _kernel(spec.stroke_px)))
    if spec.glow_opacity > 0 and spec.glow_size_px > 0:
        glow = _spread_blur(base, spec.glow_size_px * multiplier, spec.glow_spread)
        output = np.maximum(output, np.rint(glow * min(1.0, spec.glow_opacity)).astype(np.uint8))
    if spec.shadow_opacity > 0:
        shadow = _spread_blur(base, spec.shadow_size_px * multiplier, spec.shadow_spread)
        angle = math.radians(max(-180.0, min(180.0, float(spec.shadow_angle_deg))))
        matrix = np.float32([[1, 0, -spec.shadow_distance_px * math.cos(angle)],
                             [0, 1, spec.shadow_distance_px * math.sin(angle)]])
        shadow = cv2.warpAffine(shadow, matrix, (base.shape[1], base.shape[0]), borderValue=0)
        output = np.maximum(output, np.rint(shadow * min(1.0, spec.shadow_opacity)).astype(np.uint8))
    return output


def run(catalog_path: str | Path, output: str | Path) -> dict:
    catalog_path = Path(catalog_path)
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    root = CAPTURE_ROOT
    rows = []
    for multiplier in MULTIPLIERS:
        cases = []
        for item in catalog["profiles"]:
            job, face = item["job"], item["job"]["font_identity"]
            phases = json.loads((catalog_path.parent / item["profile_file"]).read_text(encoding="utf-8"))["phases"]
            for effect_name in TARGET_EFFECTS:
                case_id = f"{job['font_name']}_{float(job['font_size_pt']):g}pt_{effect_name}"
                ps = np.asarray(Image.open(root / "photoshop" / f"{case_id}.png").convert("RGBA"))[:, :, 3]
                case = ParityCase(case_id, TEXT, face["postscript_name"], face["path"], float(job["font_size_pt"]), 72.0)
                base = render_local_mask(case, width=ps.shape[1], height=ps.shape[0], phase_filters=phases)
                local = np.maximum(base, _effects_with_blur_multiplier(base, EFFECT_SPECS[effect_name], multiplier)) > 0
                difference = classify_binary_difference(ps > 0, local)
                cases.append({"id": case_id, "effect": effect_name, **difference})
        rows.append({
            "blur_multiplier": multiplier,
            "passed_cases": sum(case["mutual_support_within_1px"] for case in cases),
            "total_cases": len(cases),
            "max_reference_outside_local_1px_pixels": max(case["reference_outside_local_1px_pixels"] for case in cases),
            "max_local_outside_reference_1px_pixels": max(case["local_outside_reference_1px_pixels"] for case in cases),
            "by_effect": {
                effect: sum(case["mutual_support_within_1px"] for case in cases if case["effect"] == effect)
                for effect in TARGET_EFFECTS
            },
            "failed": [case["id"] for case in cases if not case["mutual_support_within_1px"]],
        })
    report = {"kind": "offline_effect_blur_multiplier_probe", "rows": rows}
    Path(output).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(run("tmp/preset_font_calibration/profile_catalog.json", "tmp/effect_blur_multiplier_probe.json"), ensure_ascii=False, indent=2))
