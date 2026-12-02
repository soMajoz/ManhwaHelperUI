"""Independent real-preset layout holdout for the 24pt Midas speech style.

This stays in ``experiments`` deliberately: a passing run is evidence for an
integration gate, not permission to route production text through the model.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from experiments.local_cooltype_api import LocalTextSpec
from experiments.midas_style_aware_holdout import COEFFICIENTS
from experiments.preset_font_effect_collision_holdout import _capture
from experiments.preset_font_glyph_calibration import _job_key, _slug
from experiments.preset_font_multiline_effect_holdout import _best_aligned_difference
from experiments.preset_font_profile_catalog import engine_from_catalog
from experiments.local_cooltype_api import phase_profile_runtime_key


# Every character is present in the exact Midas face.  This avoids silently
# measuring a Photoshop fallback face while still varying natural wrapping.
TEXTS = [
    "ABCD AVAVA 223? " * 2,
    "AVAVA ABCD 223? " * 3,
    "223? ABCD AVAVA " * 3,
    "ABCD 223? AVAVA " * 4,
    "AVAVA 223? ABCD " * 4,
    "ABCD AVAVA\r223? ABCD\rAVAVA 223?",
    "223? AVAVA\rABCD 223?\rAVAVA ABCD",
    "ABCD ABCD AVAVA 223? " * 2,
    "AVAVA AVAVA ABCD 223? " * 2,
    "223? 223? ABCD AVAVA " * 2,
    "ABCD AVAVA 223? ABCD AVAVA",
    "AVAVA ABCD AVAVA 223? ABCD",
    "223? ABCD 223? AVAVA ABCD",
    "ABCD 223? ABCD AVAVA 223?",
    "AVAVA 223? AVAVA ABCD 223?",
]


def run(scope_path: str | Path, profile_root: str | Path, base_catalog: str | Path, output: str | Path) -> dict:
    scope = json.loads(Path(scope_path).read_text(encoding="utf-8"))
    job = next(
        item for item in scope["calibration_jobs"]
        if item["font_name"] == "midas_speech" and item["font_size_pt"] == 24.0 and not item["faux_italic"]
    )
    engine = engine_from_catalog(base_catalog, COEFFICIENTS)
    identity = engine.font_manifest.get(job["font_identity"]["postscript_name"])
    profile_path = Path(profile_root) / f"{_slug(job['font_name'])}_{_job_key(job)}" / "local_profile.json"
    profile = json.loads(profile_path.read_text(encoding="utf-8"))
    key = phase_profile_runtime_key(
        identity, job["anti_alias"], job["font_size_pt"], 72.0,
        job["horizontal_scale"], job["vertical_scale"], job["faux_bold"], job["faux_italic"], job["baseline_shift"],
    )
    engine.phase_profiles[key] = profile["phases"]

    root = Path(output).with_suffix("")
    cases: list[dict] = []
    for number, text in enumerate(TEXTS, 1):
        case = {
            "id": f"midas24_centered_wrapped_{number:02d}", "text": text,
            "font": job["font_identity"]["postscript_name"], "size": 24.0,
            "leading": 28.8, "canvas_width": 600, "canvas_height": 440, "x": 80, "y": 70,
            "text_width": 260, "text_height": 340, "justification": "center",
            "horizontal_scale": 85.0, "vertical_scale": 100.0,
            "faux_bold": False, "faux_italic": False, "baseline_shift": 0.0,
        }
        case["path"] = str((root / "photoshop" / f"{case['id']}.png").resolve())
        cases.append(case)
    _capture(cases, root / "photoshop")

    rows = []
    for case in cases:
        local = engine.evaluate(LocalTextSpec(
            case["text"], case["font"], 24.0, 260.0, 28.8,
            anti_alias="smooth", horizontal_scale=85.0, justification="center",
        ))
        reference = np.asarray(Image.open(case["path"]).convert("RGBA"))[:, :, 3] > 0
        row = _best_aligned_difference(reference, local.visual_mask > 0)
        row.update({"id": case["id"], "local_line_count": local.line_count})
        rows.append(row)
    report = {
        "kind": "post_freeze_midas24_centered_wrapped_holdout",
        "case_count": len(rows), "cases": rows,
        "all_mutual_support_within_1px": all(row["mutual_support_within_1px"] for row in rows),
    }
    Path(output).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(run(
        "tmp/preset_font_training_scope_style_aware_probe.json",
        "tmp/preset_font_calibration_style_aware_probe",
        "tmp/preset_font_calibration/profile_catalog.json",
        "tmp/midas24_centered_wrapped_holdout.json",
    ), ensure_ascii=False, indent=2))
