"""Fresh long-line collision-mask holdout for exact preset phase profiles.

The phase atlases used for fitting contain isolated glyph cells.  This probe
uses newly captured contextual strings, so it can expose positioning residuals
that only appear when several glyph advances are accumulated.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from experiments.compare_photoshop_collision_parity import ParityCase, _bounds, capture_photoshop_masks, render_local_mask
from experiments.preset_font_boundary_audit import classify_binary_difference


TEXT = "ABCD ABCD AVAVA WWMW 123? ABCD"


def run(profile_catalog: str | Path, output: str | Path) -> dict:
    catalog_path = Path(profile_catalog)
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    cases, phase_filters = [], {}
    for index, item in enumerate(catalog.get("profiles", [])):
        job = item["job"]
        face = job["font_identity"]
        case = ParityCase(f"long_context_{index:02d}", TEXT, str(face["postscript_name"]), str(face["path"]),
                          float(job["font_size_pt"]), 72.0, anti_alias=str(job["anti_alias"]))
        cases.append(case)
        phase_filters[case.case_id] = json.loads((catalog_path.parent / item["profile_file"]).read_text(encoding="utf-8"))["phases"]
    root = Path(output).with_suffix("")
    references = root / "photoshop"
    capture_photoshop_masks(cases, references)
    rows = []
    for case in cases:
        photoshop = np.asarray(Image.open(references / f"{case.case_id}.png").convert("RGBA"))[:, :, 3] > 0
        local = render_local_mask(case, width=photoshop.shape[1], height=photoshop.shape[0],
                                  phase_filters=phase_filters[case.case_id]) > 0
        comparison = classify_binary_difference(photoshop, local)
        union = int(np.count_nonzero(photoshop | local))
        comparison.update({
            "id": case.case_id, "font_name": case.font_name, "font_size_pt": case.size_pt,
            "photoshop_bounds": _bounds(photoshop), "local_bounds": _bounds(local),
            "pixel_iou": int(np.count_nonzero(photoshop & local)) / union if union else 1.0,
        })
        rows.append(comparison)
    report = {
        "kind": "post_freeze_long_context_collision_holdout", "text": TEXT, "coverage": len(rows),
        "all_mutual_support_within_1px": bool(rows) and all(row["mutual_support_within_1px"] for row in rows),
        "minimum_pixel_iou": min((row["pixel_iou"] for row in rows), default=0.0),
        "max_reference_outside_local_1px_pixels": max((row["reference_outside_local_1px_pixels"] for row in rows), default=0),
        "max_local_outside_reference_1px_pixels": max((row["local_outside_reference_1px_pixels"] for row in rows), default=0),
        "rows": rows,
    }
    destination = Path(output); destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(run("tmp/preset_font_calibration/profile_catalog.json", "tmp/preset_font_long_collision_holdout.json"), ensure_ascii=False, indent=2))
