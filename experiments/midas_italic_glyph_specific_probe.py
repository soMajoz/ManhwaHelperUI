"""Evaluate one Midas faux-italic profile with glyph-specific phase filters."""
from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np
from PIL import Image
from fontTools.ttLib import TTFont

from experiments.cooltype_compat_lab import _fit_phase
from experiments.local_cooltype_api import LocalTextSpec, phase_profile_runtime_key
from experiments.midas_style_aware_holdout import COEFFICIENTS, TEXT as ORIGINAL_TEXT
from experiments.preset_font_multiline_effect_holdout import _best_aligned_difference
from experiments.preset_font_profile_catalog import engine_from_catalog
from experiments.styled_glyph_phase_calibration import render_styled_local_glyph_phase_grid


TRAIN_GLYPHS = "ABCDVQWYM456?"
GLYPH_SHEAR_DEG = {"A": 9, "B": 9, "C": 10, "D": 12, "V": 9, "Q": 8, "W": 10, "Y": 9, "M": 11, "4": 14, "5": 9, "6": 9, "?": 10}
CHECKS = {
    "seen_original": ORIGINAL_TEXT,
    "seen_previous_independent": "WQMY 456?\rWQMY 456?\rWQMY 456?\rWQMY 456?",
    "unseen_holdout": "NZHL 789!\rNZHL 789!\rNZHL 789!\rNZHL 789!",
}


def _fit_task(task: tuple[str, int, np.ndarray, np.ndarray]) -> tuple[str, int, dict]:
    glyph, phase, reference, local = task
    return glyph, phase, asdict(_fit_phase(reference, local, tile_width=80))


def _glyph_ids(font_path: str) -> dict[str, int]:
    font = TTFont(font_path, lazy=True)
    try:
        cmap = font.getBestCmap() or {}
        return {char: int(font.getGlyphID(cmap[ord(char)])) for char in TRAIN_GLYPHS}
    finally:
        font.close()


def run(scope_path: str | Path, base_catalog: str | Path, broad_root: str | Path, output: str | Path) -> dict:
    scope = json.loads(Path(scope_path).read_text(encoding="utf-8"))
    job = next(item for item in scope["calibration_jobs"] if item["font_name"] == "midas_speech" and item["font_size_pt"] == 20.0 and item["faux_italic"])
    broad_root = Path(broad_root)
    calibration = broad_root / "calibration"
    reference = np.asarray(Image.open(calibration / "photoshop_glyph_grid.png").convert("RGBA"))[:, :, 3]
    local = render_styled_local_glyph_phase_grid(job["font_identity"]["path"], 20.0, 72.0, horizontal_scale=85.0, faux_italic=True, glyphs=TRAIN_GLYPHS)
    profile_path = Path(output).with_suffix("") / "glyph_phase_filters.json"
    if profile_path.exists():
        raw = json.loads(profile_path.read_text(encoding="utf-8"))
        glyph_filters = {int(key): value for key, value in raw["glyph_filters"].items()}
    else:
        tasks = []
        for glyph_index, glyph in enumerate(TRAIN_GLYPHS):
            x1, x2 = glyph_index * 80, (glyph_index + 1) * 80
            for phase in range(64):
                y1, y2 = phase * 70, (phase + 1) * 70
                tasks.append((glyph, phase, reference[y1:y2, x1:x2], local[y1:y2, x1:x2]))
        by_glyph = {glyph: [None] * 64 for glyph in TRAIN_GLYPHS}
        workers = min(8, max(1, (os.cpu_count() or 2) - 1))
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for glyph, phase, fitted in pool.map(_fit_task, tasks, chunksize=8):
                by_glyph[glyph][phase] = fitted
        glyph_ids = _glyph_ids(job["font_identity"]["path"])
        glyph_filters = {glyph_ids[glyph]: filters for glyph, filters in by_glyph.items()}
        profile_path.parent.mkdir(parents=True, exist_ok=True)
        profile_path.write_text(json.dumps({"glyph_filters": {str(key): value for key, value in glyph_filters.items()}}, ensure_ascii=False), encoding="utf-8")

    generic = json.loads((calibration / "local_profile.json").read_text(encoding="utf-8"))["phases"]
    engine = engine_from_catalog(base_catalog, COEFFICIENTS)
    identity = engine.font_manifest.get(job["font_identity"]["postscript_name"])
    key = phase_profile_runtime_key(identity, "smooth", 20.0, 72.0, 85.0, 100.0, False, True, 0.0)
    engine.phase_profiles[key] = generic
    engine.glyph_phase_profiles[key] = glyph_filters
    glyph_ids = _glyph_ids(job["font_identity"]["path"])
    engine.glyph_shear_angles[key] = {glyph_ids[glyph]: angle for glyph, angle in GLYPH_SHEAR_DEG.items()}
    rows = []
    for name, text in CHECKS.items():
        local_mask = engine.evaluate(LocalTextSpec(text, "midas_speech", 20.0, 760.0, 24.0, anti_alias="smooth", horizontal_scale=85.0, faux_italic=True)).visual_mask > 0
        ref_path = broad_root / "photoshop" / f"midas_italic_{name}.png"
        reference_mask = np.asarray(Image.open(ref_path).convert("RGBA"))[:, :, 3] > 0
        row = _best_aligned_difference(reference_mask, local_mask)
        row["id"] = name
        rows.append(row)
    report = {"kind": "post_freeze_midas_italic_glyph_specific_probe", "trained_glyph_count": len(glyph_filters), "results": rows, "all_mutual_support_within_1px": all(row["mutual_support_within_1px"] for row in rows)}
    Path(output).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(run("tmp/preset_font_training_scope_style_aware_probe.json", "tmp/preset_font_calibration/profile_catalog.json", "tmp/midas_italic_broad_glyph_probe", "tmp/midas_italic_glyph_specific_probe.json"), ensure_ascii=False, indent=2))
