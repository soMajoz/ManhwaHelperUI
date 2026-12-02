"""Fresh Photoshop parity holdout for four explicit lines with combined effects."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from experiments.local_cooltype_api import EffectSpec, LocalTextSpec, _bounds
from experiments.preset_font_boundary_audit import classify_binary_difference
from experiments.preset_font_effect_collision_holdout import _capture
from experiments.preset_font_profile_catalog import engine_from_catalog


# Native to every measured primary face; U+0031 is deliberately excluded
# because midas_speech would make Photoshop silently substitute Myriad Pro.
TEXT = "ABCD AVAVA 223?\rABCD AVAVA 223?\rABCD AVAVA 223?\rABCD AVAVA 223?"
EFFECTS = EffectSpec(
    stroke_px=3.0,
    shadow_distance_px=4.0,
    shadow_angle_deg=120.0,
    shadow_size_px=4.0,
    shadow_opacity=1.0,
    glow_size_px=5.0,
    glow_opacity=1.0,
)
COEFFICIENTS = [0.0, 0.0, 0.0, 0.0, 0.75]


def _crop(mask: np.ndarray) -> np.ndarray:
    bounds = _bounds(mask)
    if bounds is None:
        raise ValueError("empty collision mask")
    left, top, right, bottom = bounds
    return mask[top:bottom, left:right]


def _paste(canvas: np.ndarray, mask: np.ndarray, x: int, y: int) -> None:
    canvas[y:y + mask.shape[0], x:x + mask.shape[1]] |= mask


def _best_aligned_difference(reference: np.ndarray, local: np.ndarray) -> dict:
    """Compare ink support after only a small global origin adjustment.

    The two engines have different canvas origins, so a translation is not a
    rendering concession.  Per-line or per-glyph movement is never allowed.
    """
    reference, local = _crop(reference), _crop(local)
    pad = 10
    height = max(reference.shape[0], local.shape[0]) + 2 * pad + 12
    width = max(reference.shape[1], local.shape[1]) + 2 * pad + 12
    best: tuple[tuple[int, int, int], dict] | None = None
    for dy in range(-6, 7):
        for dx in range(-6, 7):
            ref_canvas = np.zeros((height, width), dtype=bool)
            local_canvas = np.zeros_like(ref_canvas)
            _paste(ref_canvas, reference, pad, pad)
            _paste(local_canvas, local, pad + dx, pad + dy)
            row = classify_binary_difference(ref_canvas, local_canvas)
            score = (
                row["reference_outside_local_1px_pixels"] + row["local_outside_reference_1px_pixels"],
                row["mismatch_pixels"],
                abs(dx) + abs(dy),
            )
            if best is None or score < best[0]:
                best = (score, {**row, "alignment_dx": dx, "alignment_dy": dy})
    assert best is not None
    return best[1]


def run(profile_catalog: str | Path, output: str | Path) -> dict:
    catalog_path = Path(profile_catalog)
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    engine = engine_from_catalog(catalog_path, COEFFICIENTS)
    root = Path(output).with_suffix("")
    cases: list[dict] = []
    by_id: dict[str, dict] = {}
    for item in catalog["profiles"]:
        job, face = item["job"], item["job"]["font_identity"]
        case_id = f"{job['font_name']}_{float(job['font_size_pt']):g}pt_four_lines_combined"
        leading = float(job["font_size_pt"]) * 1.2
        case = {
            "id": case_id, "text": TEXT, "font": face["postscript_name"], "size": job["font_size_pt"],
            "leading": leading, "canvas_width": 900, "canvas_height": 480, "x": 80, "y": 90,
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
            TEXT, face["postscript_name"], float(job["font_size_pt"]), 760.0, float(case["leading"]),
            anti_alias=str(job["anti_alias"]), effects=EFFECTS,
        ))
        ps = np.asarray(Image.open(root / "photoshop" / f"{case['id']}.png").convert("RGBA"))[:, :, 3] > 0
        row = _best_aligned_difference(ps, local.visual_mask > 0)
        row.update({
            "id": case["id"], "font_size_pt": job["font_size_pt"],
            "local_line_count": local.line_count,
            "photoshop_bounds": _bounds(ps), "local_bounds": _bounds(local.visual_mask > 0),
        })
        rows.append(row)
    report = {
        "kind": "post_freeze_preset_multiline_combined_effect_holdout",
        "line_count_required": 4,
        "cases": rows,
        "all_local_four_lines": all(row["local_line_count"] == 4 for row in rows),
        "all_mutual_support_within_1px": all(row["mutual_support_within_1px"] for row in rows),
    }
    Path(output).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(run("tmp/preset_font_calibration/profile_catalog.json", "tmp/preset_font_multiline_effect_holdout.json"), ensure_ascii=False, indent=2))
