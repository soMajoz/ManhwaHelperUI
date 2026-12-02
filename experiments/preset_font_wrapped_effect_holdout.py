"""Photoshop holdout for automatic four-line paragraph wrapping with effects."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from experiments.local_cooltype_api import EffectSpec, LocalTextSpec, _bounds
from experiments.preset_font_effect_collision_holdout import _capture
from experiments.preset_font_multiline_effect_holdout import COEFFICIENTS, _best_aligned_difference
from experiments.preset_font_profile_catalog import engine_from_catalog


TEXT = "ABCD AVAVA 223? ABCD AVAVA 223? ABCD AVAVA 223? ABCD AVAVA 223?"
EFFECTS = EffectSpec(
    stroke_px=3.0,
    shadow_distance_px=4.0,
    shadow_angle_deg=120.0,
    shadow_size_px=4.0,
    shadow_opacity=1.0,
    glow_size_px=5.0,
    glow_opacity=1.0,
)


def _find_four_line_width(engine, postscript_name: str, size: float, anti_alias: str, leading: float) -> int:
    """Choose a local width that yields exactly four automatic wrapped lines."""
    wide = engine.evaluate(LocalTextSpec(TEXT, postscript_name, size, 1600.0, leading, anti_alias=anti_alias, effects=EFFECTS))
    bounds = wide.visual_bounds
    if bounds is None:
        raise RuntimeError("wide text probe was empty")
    estimate = max(50, int(round((bounds[2] - bounds[0]) / 4.0)))
    candidates = range(max(30, estimate - 120), estimate + 121)
    matches = [width for width in candidates if engine.evaluate(
        LocalTextSpec(TEXT, postscript_name, size, float(width), leading, anti_alias=anti_alias, effects=EFFECTS)
    ).line_count == 4]
    if not matches:
        raise LookupError(f"no four-line local width near {estimate}px for {postscript_name}")
    return matches[len(matches) // 2]


def run(profile_catalog: str | Path, output: str | Path) -> dict:
    catalog_path = Path(profile_catalog)
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    engine = engine_from_catalog(catalog_path, COEFFICIENTS)
    root = Path(output).with_suffix("")
    cases: list[dict] = []
    by_id: dict[str, dict] = {}
    for item in catalog["profiles"]:
        job, face = item["job"], item["job"]["font_identity"]
        leading = float(job["font_size_pt"]) * 1.2
        text_width = _find_four_line_width(engine, face["postscript_name"], float(job["font_size_pt"]), str(job["anti_alias"]), leading)
        case_id = f"{job['font_name']}_{float(job['font_size_pt']):g}pt_wrapped_four_lines_combined"
        case = {
            "id": case_id, "text": TEXT, "font": face["postscript_name"], "size": job["font_size_pt"],
            "leading": leading, "text_width": text_width, "text_height": 400,
            "canvas_width": 900, "canvas_height": 480, "x": 80, "y": 70,
            "stroke_px": EFFECTS.stroke_px, "shadow_distance_px": EFFECTS.shadow_distance_px,
            "shadow_angle_deg": EFFECTS.shadow_angle_deg, "shadow_size_px": EFFECTS.shadow_size_px,
            "shadow_opacity": EFFECTS.shadow_opacity, "glow_size_px": EFFECTS.glow_size_px,
            "glow_opacity": EFFECTS.glow_opacity,
        }
        case["path"] = str((root / "photoshop" / f"{case_id}.png").resolve())
        cases.append(case)
        by_id[case_id] = item
    _capture(cases, root / "photoshop")
    rows = []
    for case in cases:
        item = by_id[case["id"]]
        job, face = item["job"], item["job"]["font_identity"]
        local = engine.evaluate(LocalTextSpec(
            TEXT, face["postscript_name"], float(job["font_size_pt"]), float(case["text_width"]), float(case["leading"]),
            anti_alias=str(job["anti_alias"]), effects=EFFECTS,
        ))
        ps = np.asarray(Image.open(root / "photoshop" / f"{case['id']}.png").convert("RGBA"))[:, :, 3] > 0
        row = _best_aligned_difference(ps, local.visual_mask > 0)
        row.update({
            "id": case["id"], "font_size_pt": job["font_size_pt"], "text_width_px": case["text_width"],
            "local_line_count": local.line_count,
            "photoshop_bounds": _bounds(ps), "local_bounds": _bounds(local.visual_mask > 0),
        })
        rows.append(row)
    report = {
        "kind": "post_freeze_preset_wrapped_combined_effect_holdout",
        "line_count_required": 4,
        "cases": rows,
        "all_local_four_lines": all(row["local_line_count"] == 4 for row in rows),
        "all_mutual_support_within_1px": all(row["mutual_support_within_1px"] for row in rows),
    }
    Path(output).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(run("tmp/preset_font_calibration/profile_catalog.json", "tmp/preset_font_wrapped_effect_holdout.json"), ensure_ascii=False, indent=2))
