"""Test one broader offline faux-italic profile against unseen glyphs."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from experiments.local_cooltype_api import LocalTextSpec, phase_profile_runtime_key
from experiments.midas_style_aware_holdout import COEFFICIENTS, TEXT as ORIGINAL_TEXT
from experiments.preset_font_effect_collision_holdout import _capture
from experiments.preset_font_glyph_calibration import _job_key, _slug
from experiments.preset_font_multiline_effect_holdout import _best_aligned_difference
from experiments.preset_font_profile_catalog import engine_from_catalog
from experiments.styled_glyph_phase_calibration import capture_styled_glyph_phase_grid, fit_styled_glyph_grid_profile


# Covers the two prior probes without building a text-specific model.  The
# separate holdout deliberately contains none of these glyphs.
TRAIN_GLYPHS = "ABCDVQWYM456?"
HOLDOUT_TEXT = "NZHL 789!\rNZHL 789!\rNZHL 789!\rNZHL 789!"


def run(scope_path: str | Path, base_catalog: str | Path, output: str | Path) -> dict:
    scope = json.loads(Path(scope_path).read_text(encoding="utf-8"))
    job = next(
        item for item in scope["calibration_jobs"]
        if item["font_name"] == "midas_speech" and item["font_size_pt"] == 20.0 and item["faux_italic"]
    )
    root = Path(output).with_suffix("")
    calibration = root / "calibration"
    chunks = []
    # A 13-glyph × 16-phase document can make Photoshop retain several GB of
    # transient layer memory.  Keep the already captured first 16 rows, then
    # use four-row resumable chunks for the remainder.
    chunk_plan = [
        (0, 16),
        *[(start, 4) for start in range(16, 44, 4)],
        # Photoshop retained memory after roughly six four-row documents on
        # this host.  The final 20 phases are therefore single-row captures.
        *[(start, 1) for start in range(44, 64)],
    ]
    for start, rows in chunk_plan:
        path = calibration / f"phase_{start:04d}.png"
        if not path.exists():
            capture_styled_glyph_phase_grid(
                path, job["font_name"], job["font_size_pt"], 72.0, job["anti_alias"],
                horizontal_scale=job["horizontal_scale"], vertical_scale=job["vertical_scale"],
                faux_bold=job["faux_bold"], faux_italic=job["faux_italic"], baseline_shift=job["baseline_shift"],
                glyphs=TRAIN_GLYPHS, phase_count=64, phase_start=start, phase_rows=rows,
            )
        chunks.append((start, Image.open(path).convert("RGBA").copy()))
    reference_grid = calibration / "photoshop_glyph_grid.png"
    if not reference_grid.exists():
        stitched = Image.new("RGBA", (80 * len(TRAIN_GLYPHS), 70 * 64), (0, 0, 0, 0))
        for start, image in chunks:
            stitched.paste(image, (0, start * 70))
        stitched.save(reference_grid)
    profile_path = calibration / "local_profile.json"
    if not profile_path.exists():
        fit_styled_glyph_grid_profile(
            reference_grid, job["font_name"], job["font_identity"]["path"], job["font_size_pt"], 72.0,
            profile_path, job["anti_alias"], horizontal_scale=job["horizontal_scale"],
            vertical_scale=job["vertical_scale"], faux_bold=job["faux_bold"], faux_italic=job["faux_italic"],
            baseline_shift=job["baseline_shift"], glyphs=TRAIN_GLYPHS,
        )
    profile = json.loads(profile_path.read_text(encoding="utf-8"))
    engine = engine_from_catalog(base_catalog, COEFFICIENTS)
    identity = engine.font_manifest.get(job["font_identity"]["postscript_name"])
    key = phase_profile_runtime_key(
        identity, job["anti_alias"], job["font_size_pt"], 72.0,
        job["horizontal_scale"], job["vertical_scale"], job["faux_bold"], job["faux_italic"], job["baseline_shift"],
    )
    engine.phase_profiles[key] = profile["phases"]
    checks = {
        "seen_original": ORIGINAL_TEXT,
        "seen_previous_independent": "WQMY 456?\rWQMY 456?\rWQMY 456?\rWQMY 456?",
        "unseen_holdout": HOLDOUT_TEXT,
    }
    cases = []
    for name, text in checks.items():
        case = {
            "id": f"midas_italic_{name}", "text": text, "font": job["font_identity"]["postscript_name"], "size": 20.0,
            "leading": 24.0, "canvas_width": 900, "canvas_height": 480, "x": 80, "y": 90,
            "horizontal_scale": 85.0, "vertical_scale": 100.0, "faux_italic": True,
        }
        case["path"] = str((root / "photoshop" / f"{case['id']}.png").resolve())
        cases.append(case)
    _capture(cases, root / "photoshop")
    rows = []
    for case in cases:
        local = engine.evaluate(LocalTextSpec(
            case["text"], case["font"], 20.0, 760.0, 24.0, anti_alias="smooth",
            horizontal_scale=85.0, faux_italic=True,
        ))
        reference = np.asarray(Image.open(case["path"]).convert("RGBA"))[:, :, 3] > 0
        row = _best_aligned_difference(reference, local.visual_mask > 0)
        row.update({"id": case["id"], "local_line_count": local.line_count})
        rows.append(row)
    report = {
        "kind": "post_freeze_midas_italic_broad_glyph_probe", "train_glyphs": TRAIN_GLYPHS,
        "unseen_holdout_text": HOLDOUT_TEXT, "results": rows,
        "all_mutual_support_within_1px": all(row["mutual_support_within_1px"] for row in rows),
    }
    Path(output).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(run(
        "tmp/preset_font_training_scope_style_aware_probe.json",
        "tmp/preset_font_calibration/profile_catalog.json",
        "tmp/midas_italic_broad_glyph_probe.json",
    ), ensure_ascii=False, indent=2))
