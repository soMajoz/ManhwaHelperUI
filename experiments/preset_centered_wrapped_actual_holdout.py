"""Fresh, real-style centered paragraph holdout for current usable presets.

Photoshop is used only to create this offline validation artifact.  The local
engine is evaluated without Photoshop and every row must satisfy mutual
one-pixel collision support.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from experiments.local_cooltype_api import EffectSpec, LocalTextSpec, phase_profile_runtime_key
from experiments.midas_centered_wrapped_holdout import TEXTS
from experiments.midas_style_aware_holdout import COEFFICIENTS
from experiments.preset_font_effect_collision_holdout import _capture
from experiments.preset_font_glyph_calibration import _job_key, _slug
from experiments.preset_font_multiline_effect_holdout import _best_aligned_difference
from experiments.preset_font_profile_catalog import engine_from_catalog


def _style_effect(presets: dict, job: dict) -> EffectSpec:
    """Return the effect fields of the current preset use for this raster job."""
    for preset in presets.values():
        for style in preset.get("styles", {}).values():
            if (
                style.get("font_name") == job["font_name"]
                and float(style.get("font_size", 0)) == float(job["font_size_pt"])
                and float(style.get("horizontal_scale", 100)) == float(job["horizontal_scale"])
                and bool(style.get("faux_italic", False)) == bool(job["faux_italic"])
            ):
                stroke = style.get("stroke", {})
                glow = style.get("glow", {})
                return EffectSpec(
                    stroke_px=float(stroke.get("size", 0)) if stroke.get("enabled") else 0.0,
                    glow_size_px=float(glow.get("size", 0)) if glow.get("enabled") else 0.0,
                    glow_opacity=float(glow.get("opacity", 0)) / 100.0 if glow.get("enabled") else 0.0,
                )
    raise LookupError(f"no exact current preset style for {job['font_name']}")


def _install_current_midas_regular_profile(engine, job: dict, root: Path) -> None:
    identity = engine.font_manifest.get(job["font_identity"]["postscript_name"])
    path = root / f"{_slug(job['font_name'])}_{_job_key(job)}" / "local_profile.json"
    profile = json.loads(path.read_text(encoding="utf-8"))
    if len(profile.get("phases", [])) != 64:
        raise LookupError(f"incomplete styled profile: {path}")
    key = phase_profile_runtime_key(
        identity, job["anti_alias"], job["font_size_pt"], 72.0,
        job["horizontal_scale"], job["vertical_scale"], job["faux_bold"], job["faux_italic"], job["baseline_shift"],
    )
    engine.phase_profiles[key] = profile["phases"]


def run(scope_path: str | Path, profile_root: str | Path, base_catalog: str | Path, presets_path: str | Path, output: str | Path) -> dict:
    scope = json.loads(Path(scope_path).read_text(encoding="utf-8"))
    presets = json.loads(Path(presets_path).read_text(encoding="utf-8"))
    # Faux italic is intentionally excluded: it is a known non-passing
    # configuration tested by its own independent calibration probe.
    jobs = [job for job in scope["calibration_jobs"] if not job["faux_italic"]]
    engine = engine_from_catalog(base_catalog, COEFFICIENTS)
    for job in jobs:
        if job["font_name"] == "midas_speech":
            _install_current_midas_regular_profile(engine, job, Path(profile_root))

    root = Path(output).with_suffix("")
    cases: list[dict] = []
    metadata: dict[str, tuple[dict, EffectSpec]] = {}
    for job in jobs:
        effect = _style_effect(presets, job)
        for number, text in enumerate(TEXTS, 1):
            case_id = f"{_slug(job['font_name'])}_{int(job['font_size_pt'])}_{number:02d}"
            case = {
                "id": case_id, "text": text, "font": job["font_identity"]["postscript_name"], "size": job["font_size_pt"],
                "leading": float(job["font_size_pt"]) * 1.2, "canvas_width": 600, "canvas_height": 540,
                "x": 80, "y": 70, "text_width": 260, "text_height": 420, "justification": "center",
                "horizontal_scale": job["horizontal_scale"], "vertical_scale": job["vertical_scale"],
                "faux_bold": job["faux_bold"], "faux_italic": job["faux_italic"], "baseline_shift": job["baseline_shift"],
                "stroke_px": effect.stroke_px, "glow_size_px": effect.glow_size_px, "glow_opacity": effect.glow_opacity,
            }
            case["path"] = str((root / "photoshop" / f"{case_id}.png").resolve())
            cases.append(case)
            metadata[case_id] = (job, effect)
    _capture(cases, root / "photoshop")

    rows = []
    for case in cases:
        job, effect = metadata[case["id"]]
        local = engine.evaluate(LocalTextSpec(
            case["text"], case["font"], float(job["font_size_pt"]), 260.0, float(case["leading"]),
            anti_alias=job["anti_alias"], effects=effect, horizontal_scale=job["horizontal_scale"],
            vertical_scale=job["vertical_scale"], faux_bold=job["faux_bold"], faux_italic=job["faux_italic"],
            baseline_shift=job["baseline_shift"], justification="center",
        ))
        reference = np.asarray(Image.open(case["path"]).convert("RGBA"))[:, :, 3] > 0
        row = _best_aligned_difference(reference, local.visual_mask > 0)
        row.update({"id": case["id"], "font_name": job["font_name"], "local_line_count": local.line_count})
        rows.append(row)
    report = {
        "kind": "post_freeze_actual_preset_centered_wrapped_holdout",
        "usable_job_count": len(jobs), "case_count": len(rows), "excluded": ["midas_speech 20pt fauxItalic", "ShantellSans-Regular exact face missing"],
        "cases": rows, "all_mutual_support_within_1px": all(row["mutual_support_within_1px"] for row in rows),
    }
    Path(output).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(run(
        "tmp/preset_font_training_scope_style_aware_probe.json",
        "tmp/preset_font_calibration_style_aware_probe",
        "tmp/preset_font_calibration/profile_catalog.json",
        "presets.json",
        "tmp/preset_centered_wrapped_actual_holdout.json",
    ), ensure_ascii=False, indent=2))
