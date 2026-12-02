"""Validate that combined effects do not perturb the exact Alt-drag frame."""
from __future__ import annotations

import json
from pathlib import Path

from experiments.local_cooltype_api import EffectSpec, LocalTextSpec
from experiments.photoshop_alt_frame_probe import AltFrameCase, run
from experiments.preset_font_multiline_effect_holdout import COEFFICIENTS, TEXT as EXPLICIT_TEXT
from experiments.preset_font_profile_catalog import engine_from_catalog
from experiments.profiled_alt_drag_frame import predict
from experiments.preset_font_wrapped_effect_holdout import TEXT as WRAPPED_TEXT, _find_four_line_width


EFFECTS = EffectSpec(
    stroke_px=3.0,
    shadow_distance_px=4.0,
    shadow_angle_deg=120.0,
    shadow_size_px=4.0,
    shadow_opacity=1.0,
    glow_size_px=5.0,
    glow_opacity=1.0,
)


def run_holdout(
    profile_catalog: str | Path, frame_catalog: str | Path, output: str | Path,
    *, max_cases: int | None = None, wrapped: bool = False,
) -> dict:
    catalog_path = Path(profile_catalog)
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    engine = engine_from_catalog(catalog_path, COEFFICIENTS)
    cases: list[AltFrameCase] = []
    by_id: dict[str, dict] = {}
    for item in catalog["profiles"]:
        job, face = item["job"], item["job"]["font_identity"]
        leading = float(job["font_size_pt"]) * 1.2
        text = WRAPPED_TEXT if wrapped else EXPLICIT_TEXT
        width = (
            float(_find_four_line_width(engine, face["postscript_name"], float(job["font_size_pt"]), str(job["anti_alias"]), leading))
            if wrapped else 760.0
        )
        suffix = "wrapped_four_lines" if wrapped else "four_lines"
        case_id = f"{job['font_name']}_{float(job['font_size_pt']):g}_{suffix}_combined"
        case = AltFrameCase(
            case_id, text, face["postscript_name"], float(job["font_size_pt"]), leading,
            width=width, height=460.0, anti_alias=str(job["anti_alias"]),
            layer_stroke_px=EFFECTS.stroke_px,
            shadow_distance_px=EFFECTS.shadow_distance_px, shadow_angle_deg=EFFECTS.shadow_angle_deg,
            shadow_size_px=EFFECTS.shadow_size_px, shadow_opacity=EFFECTS.shadow_opacity,
            glow_size_px=EFFECTS.glow_size_px, glow_opacity=EFFECTS.glow_opacity,
        )
        cases.append(case)
        by_id[case_id] = item
    output_path = Path(output)
    existing = json.loads(output_path.read_text(encoding="utf-8")) if output_path.exists() else {}
    rows_by_id = {row["id"]: row for row in existing.get("cases", [])}
    pending = [case for case in cases if case.case_id not in rows_by_id]
    if max_cases is not None:
        pending = pending[:max_cases]
    for case in pending:
        ps = run([case])[0]
        item = by_id[case.case_id]
        job, face = item["job"], item["job"]["font_identity"]
        local = predict(
            engine,
            LocalTextSpec(case.text, face["postscript_name"], float(job["font_size_pt"]), case.width, case.leading,
                          anti_alias=str(job["anti_alias"]), effects=EFFECTS),
            frame_catalog, bubble_y=0.0, bubble_height=500.0,
        )
        error = abs(float(ps["minH"]) - local.height)
        rows_by_id[case.case_id] = {
            "id": case.case_id, "text_width_px": case.width, "photoshop_min_height_px": ps["minH"], "local_height_px": local.height,
            "local_line_count": local.line_count, "absolute_error_px": error,
            "within_one_64th_px": error <= 1.0 / 64.0,
        }
        rows = [rows_by_id[case.case_id] for case in cases if case.case_id in rows_by_id]
        report = {
            "kind": "post_freeze_preset_wrapped_alt_frame_combined_effect_holdout" if wrapped else "post_freeze_preset_multiline_alt_frame_combined_effect_holdout",
            "total_cases": len(cases), "completed_cases": len(rows), "cases": rows,
            "all_local_four_lines": len(rows) == len(cases) and all(row["local_line_count"] == 4 for row in rows),
            "all_within_one_64th_px": len(rows) == len(cases) and all(row["within_one_64th_px"] for row in rows),
        }
        output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"persisted {len(rows)}/{len(cases)}", flush=True)
    rows = [rows_by_id[case.case_id] for case in cases if case.case_id in rows_by_id]
    report = {
        "kind": "post_freeze_preset_wrapped_alt_frame_combined_effect_holdout" if wrapped else "post_freeze_preset_multiline_alt_frame_combined_effect_holdout",
        "total_cases": len(cases), "completed_cases": len(rows), "cases": rows,
        "all_local_four_lines": len(rows) == len(cases) and all(row["local_line_count"] == 4 for row in rows),
        "all_within_one_64th_px": len(rows) == len(cases) and all(row["within_one_64th_px"] for row in rows),
    }
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-cases", type=int, default=2)
    parser.add_argument("--wrapped", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run_holdout(
        "tmp/preset_font_calibration/profile_catalog.json", "tmp/profiled_alt_drag_frames.json",
        "tmp/preset_font_wrapped_alt_frame_effect_holdout.json" if args.wrapped else "tmp/preset_font_multiline_alt_frame_effect_holdout.json",
        max_cases=args.max_cases, wrapped=args.wrapped,
    ), ensure_ascii=False, indent=2))
