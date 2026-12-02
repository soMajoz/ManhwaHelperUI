"""Fresh Photoshop validation for current 85%-scale Midas preset styles."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from experiments.local_cooltype_api import LocalTextSpec, phase_profile_runtime_key, _bounds
from experiments.preset_font_effect_collision_holdout import _capture
from experiments.preset_font_glyph_calibration import _job_key, _slug
from experiments.preset_font_multiline_effect_holdout import COEFFICIENTS, _best_aligned_difference
from experiments.preset_font_profile_catalog import engine_from_catalog


TEXT = "ABCD AVAVA 223?\rABCD AVAVA 223?\rABCD AVAVA 223?\rABCD AVAVA 223?"


def run(style_scope: str | Path, profile_root: str | Path, base_catalog: str | Path, output: str | Path) -> dict:
    style_scope = Path(style_scope)
    scope = json.loads(style_scope.read_text(encoding="utf-8"))
    jobs = [job for job in scope["calibration_jobs"] if job["font_name"] == "midas_speech"]
    if len(jobs) != 2:
        raise LookupError("expected exactly two current Midas speech styles")
    engine = engine_from_catalog(base_catalog, COEFFICIENTS)
    for job in jobs:
        identity = engine.font_manifest.get(job["font_identity"]["postscript_name"])
        profile_path = Path(profile_root) / f"{_slug(job['font_name'])}_{_job_key(job)}" / "local_profile.json"
        profile = json.loads(profile_path.read_text(encoding="utf-8"))
        if len(profile.get("phases", [])) != 64:
            raise LookupError(f"missing complete style-aware profile: {profile_path}")
        key = phase_profile_runtime_key(
            identity, job["anti_alias"], job["font_size_pt"], 72.0,
            job["horizontal_scale"], job["vertical_scale"], job["faux_bold"], job["faux_italic"], job["baseline_shift"],
        )
        engine.phase_profiles[key] = profile["phases"]
    root = Path(output).with_suffix("")
    payload = []
    by_id = {}
    for job in jobs:
        case_id = f"midas_{int(job['font_size_pt'])}_85_{'italic' if job['faux_italic'] else 'regular'}_four_lines"
        case = {
            "id": case_id, "text": TEXT, "font": job["font_identity"]["postscript_name"], "size": job["font_size_pt"],
            "leading": float(job["font_size_pt"]) * 1.2, "canvas_width": 900, "canvas_height": 480, "x": 80, "y": 90,
            "horizontal_scale": job["horizontal_scale"], "vertical_scale": job["vertical_scale"],
            "faux_bold": job["faux_bold"], "faux_italic": job["faux_italic"], "baseline_shift": job["baseline_shift"],
        }
        case["path"] = str((root / "photoshop" / f"{case_id}.png").resolve())
        payload.append(case); by_id[case_id] = job
    _capture(payload, root / "photoshop")
    rows = []
    for case in payload:
        job = by_id[case["id"]]
        local = engine.evaluate(LocalTextSpec(
            TEXT, job["font_identity"]["postscript_name"], float(job["font_size_pt"]), 760.0, float(case["leading"]),
            anti_alias=job["anti_alias"], horizontal_scale=job["horizontal_scale"], vertical_scale=job["vertical_scale"],
            faux_bold=job["faux_bold"], faux_italic=job["faux_italic"], baseline_shift=job["baseline_shift"],
        ))
        ps = np.asarray(Image.open(root / "photoshop" / f"{case['id']}.png").convert("RGBA"))[:, :, 3] > 0
        row = _best_aligned_difference(ps, local.visual_mask > 0)
        row.update({"id": case["id"], "local_line_count": local.line_count, "photoshop_bounds": _bounds(ps), "local_bounds": _bounds(local.visual_mask > 0)})
        rows.append(row)
    report = {
        "kind": "post_freeze_midas_style_aware_holdout", "cases": rows,
        "all_local_four_lines": all(row["local_line_count"] == 4 for row in rows),
        "all_mutual_support_within_1px": all(row["mutual_support_within_1px"] for row in rows),
    }
    Path(output).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(run(
        "tmp/preset_font_training_scope_style_aware_probe.json", "tmp/preset_font_calibration_style_aware_probe",
        "tmp/preset_font_calibration/profile_catalog.json", "tmp/midas_style_aware_holdout.json",
    ), ensure_ascii=False, indent=2))
