"""Localize the contextual sequence that exceeds the one-pixel collision budget."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from experiments.compare_photoshop_collision_parity import ParityCase, _bounds, capture_photoshop_masks, render_local_mask
from experiments.preset_font_boundary_audit import classify_binary_difference


TEXTS = {
    "prefix": "ABCD ABCD AVAVA WWMW",
    "plus_1": "ABCD ABCD AVAVA WWMW 1",
    "plus_2": "ABCD ABCD AVAVA WWMW 2",
    "plus_3": "ABCD ABCD AVAVA WWMW 3",
    "plus_digits": "ABCD ABCD AVAVA WWMW 123",
    "plus_question": "ABCD ABCD AVAVA WWMW ?",
    "digits_question": "ABCD ABCD AVAVA WWMW 123?",
    "full": "ABCD ABCD AVAVA WWMW 123? ABCD",
}


def run(profile_catalog: str | Path, output: str | Path) -> dict:
    catalog_path = Path(profile_catalog)
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    selected = [item for item in catalog["profiles"] if item["job"]["font_name"] == "midas_speech"]
    cases, filters = [], {}
    for item in selected:
        job, face = item["job"], item["job"]["font_identity"]
        phase = json.loads((catalog_path.parent / item["profile_file"]).read_text(encoding="utf-8"))["phases"]
        for name, text in TEXTS.items():
            case = ParityCase(f"midas_{int(job['font_size_pt'])}_{name}", text, str(face["postscript_name"]),
                              str(face["path"]), float(job["font_size_pt"]), 72.0, anti_alias=str(job["anti_alias"]))
            cases.append(case); filters[case.case_id] = phase
    root = Path(output).with_suffix("")
    capture_photoshop_masks(cases, root / "photoshop")
    rows = []
    for case in cases:
        ps = np.asarray(Image.open(root / "photoshop" / f"{case.case_id}.png").convert("RGBA"))[:, :, 3] > 0
        local = render_local_mask(case, width=ps.shape[1], height=ps.shape[0], phase_filters=filters[case.case_id]) > 0
        row = classify_binary_difference(ps, local)
        ps_box, local_box = _bounds(ps), _bounds(local)
        row.update({"id": case.case_id, "photoshop_bounds": ps_box, "local_bounds": local_box,
                    "right_edge_delta_px": local_box[2] - ps_box[2] if ps_box and local_box else None})
        rows.append(row)
    report = {"kind": "midas_speech_context_ablation", "rows": rows}
    Path(output).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(run("tmp/preset_font_calibration/profile_catalog.json", "tmp/midas_speech_context_ablation.json"), ensure_ascii=False, indent=2))
