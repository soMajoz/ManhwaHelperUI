"""Test whether a styled phase grid needs glyphs from the real face coverage."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from experiments.local_cooltype_api import LocalTextSpec, phase_profile_runtime_key
from experiments.midas_style_aware_holdout import _bounds
from experiments.preset_font_effect_collision_holdout import _capture
from experiments.preset_font_glyph_calibration import _job_key, _slug
from experiments.preset_font_multiline_effect_holdout import COEFFICIENTS, _best_aligned_difference
from experiments.preset_font_profile_catalog import engine_from_catalog
from experiments.styled_glyph_phase_calibration import capture_styled_glyph_phase_grid, fit_styled_glyph_grid_profile


TRAIN_GLYPHS = "ABCV"
HOLDOUT_TEXT = "WQMY 456?\rWQMY 456?\rWQMY 456?\rWQMY 456?"


def run(scope_path: str | Path, base_catalog: str | Path, output: str | Path) -> dict:
    scope_path = Path(scope_path)
    scope = json.loads(scope_path.read_text(encoding="utf-8"))
    job = next(job for job in scope["calibration_jobs"] if job["font_name"] == "midas_speech" and job["font_size_pt"] == 20.0)
    root = Path(output).with_suffix("")
    calibration_root = root / "calibration"
    chunks = []
    for start in range(0, 64, 16):
        chunk = calibration_root / f"phase_{start:04d}.png"
        if not chunk.exists():
            capture_styled_glyph_phase_grid(
                chunk, job["font_name"], job["font_size_pt"], 72.0, job["anti_alias"],
                horizontal_scale=job["horizontal_scale"], vertical_scale=job["vertical_scale"],
                faux_bold=job["faux_bold"], faux_italic=job["faux_italic"], baseline_shift=job["baseline_shift"],
                glyphs=TRAIN_GLYPHS, phase_count=64, phase_start=start, phase_rows=16,
            )
        chunks.append((start, Image.open(chunk).convert("RGBA").copy()))
    reference = calibration_root / "photoshop_glyph_grid.png"
    if not reference.exists():
        stitched = Image.new("RGBA", (80 * len(TRAIN_GLYPHS), 70 * 64), (0, 0, 0, 0))
        for start, image in chunks:
            stitched.paste(image, (0, start * 70))
        stitched.save(reference)
    profile_path = calibration_root / "local_profile.json"
    if not profile_path.exists():
        fit_styled_glyph_grid_profile(
            reference, job["font_name"], job["font_identity"]["path"], job["font_size_pt"], 72.0,
            profile_path, job["anti_alias"], horizontal_scale=job["horizontal_scale"],
            vertical_scale=job["vertical_scale"], faux_bold=job["faux_bold"], faux_italic=job["faux_italic"],
            baseline_shift=job["baseline_shift"], glyphs=TRAIN_GLYPHS,
        )
    profile = json.loads(profile_path.read_text(encoding="utf-8"))
    engine = engine_from_catalog(base_catalog, COEFFICIENTS)
    identity = engine.font_manifest.get(job["font_identity"]["postscript_name"])
    key = phase_profile_runtime_key(identity, job["anti_alias"], job["font_size_pt"], 72.0,
                                    job["horizontal_scale"], job["vertical_scale"], job["faux_bold"], job["faux_italic"], job["baseline_shift"])
    engine.phase_profiles[key] = profile["phases"]
    case = {
        "id": "midas_20_85_italic_independent_glyph_holdout", "text": HOLDOUT_TEXT,
        "font": job["font_identity"]["postscript_name"], "size": job["font_size_pt"], "leading": 24.0,
        "canvas_width": 900, "canvas_height": 480, "x": 80, "y": 90,
        "horizontal_scale": 85.0, "vertical_scale": 100.0, "faux_italic": True,
    }
    case["path"] = str((root / "photoshop" / f"{case['id']}.png").resolve())
    _capture([case], root / "photoshop")
    local = engine.evaluate(LocalTextSpec(
        HOLDOUT_TEXT, job["font_identity"]["postscript_name"], 20.0, 760.0, 24.0,
        anti_alias="smooth", horizontal_scale=85.0, faux_italic=True,
    ))
    ps = np.asarray(Image.open(root / "photoshop" / f"{case['id']}.png").convert("RGBA"))[:, :, 3] > 0
    row = _best_aligned_difference(ps, local.visual_mask > 0)
    row.update({"train_glyphs": TRAIN_GLYPHS, "holdout_text": HOLDOUT_TEXT, "local_line_count": local.line_count})
    report = {"kind": "post_freeze_midas_italic_glyph_coverage_probe", "result": row}
    Path(output).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(run(
        "tmp/preset_font_training_scope_style_aware_probe.json", "tmp/preset_font_calibration/profile_catalog.json",
        "tmp/midas_italic_glyph_coverage_probe.json",
    ), ensure_ascii=False, indent=2))
