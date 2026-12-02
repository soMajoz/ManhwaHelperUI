"""Measure accumulated horizontal residual for the failing midas_speech profiles."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from experiments.compare_photoshop_collision_parity import ParityCase, _bounds, capture_photoshop_masks, render_local_mask
from experiments.preset_font_boundary_audit import classify_binary_difference


def run(profile_catalog: str | Path, output: str | Path) -> dict:
    catalog_path = Path(profile_catalog)
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    selected = [item for item in catalog["profiles"] if item["job"]["font_name"] == "midas_speech"]
    cases, filters = [], {}
    for item in selected:
        job, face = item["job"], item["job"]["font_identity"]
        for variant, make_text in (
            ("plain", lambda count: "ABCD" * count),
            ("spaced", lambda count: ("ABCD " * count) + "ABCD"),
            ("kerned", lambda count: ("AVAVA WWMW " * count) + "AVAVA"),
        ):
            for repetitions in (1, 2, 4, 8, 12, 16):
                case = ParityCase(f"midas_{int(job['font_size_pt'])}_{variant}_{repetitions:02d}", make_text(repetitions),
                                  str(face["postscript_name"]), str(face["path"]), float(job["font_size_pt"]), 72.0,
                                  anti_alias=str(job["anti_alias"]))
                cases.append(case)
                filters[case.case_id] = json.loads((catalog_path.parent / item["profile_file"]).read_text(encoding="utf-8"))["phases"]
    root = Path(output).with_suffix("")
    capture_photoshop_masks(cases, root / "photoshop", width=1400)
    rows = []
    for case in cases:
        ps = np.asarray(Image.open(root / "photoshop" / f"{case.case_id}.png").convert("RGBA"))[:, :, 3] > 0
        local = render_local_mask(case, width=ps.shape[1], height=ps.shape[0], phase_filters=filters[case.case_id]) > 0
        comp = classify_binary_difference(ps, local)
        ps_box, local_box = _bounds(ps), _bounds(local)
        comp.update({"id": case.case_id, "size_pt": case.size_pt, "glyph_count": len(case.text),
                     "photoshop_bounds": ps_box, "local_bounds": local_box,
                     "right_edge_delta_px": local_box[2] - ps_box[2] if ps_box and local_box else None})
        rows.append(comp)
    report = {"kind": "midas_speech_accumulated_advance_probe", "rows": rows}
    Path(output).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(run("tmp/preset_font_calibration/profile_catalog.json", "tmp/midas_speech_advance_residual.json"), ensure_ascii=False, indent=2))
