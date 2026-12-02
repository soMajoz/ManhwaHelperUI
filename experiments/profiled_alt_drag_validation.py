"""Independent Photoshop holdout for checksum-bound local Alt-drag frames."""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from experiments.local_cooltype_api import LocalTextSpec
from experiments.photoshop_alt_frame_probe import AltFrameCase, run
from experiments.preset_font_profile_catalog import engine_from_catalog
from experiments.profiled_alt_drag_frame import predict


def four_line_holdouts(font_name: str = "2v_CCWildWordsRoman", font_size: float = 30.0,
                       leading: float | None = None) -> list[AltFrameCase]:
    common = dict(font_name=font_name, font_size=float(font_size), leading=float(leading or font_size * 1.2), anti_alias="smooth")
    return [
        AltFrameCase("four_caps", "A M ?\rA M ?\rA M ?\rA M ?", **common),
        AltFrameCase("four_descenders", "gjyp\rpqgy\rjypq\rgyjp", **common),
        AltFrameCase("wrapped_long", "A A A A A A A A A A A A A A A A A A A A", width=145.0, **common),
    ]


def validate(profile_catalog: str | Path, frame_profiles: str | Path, output: str | Path, *,
             font_name: str = "2v_CCWildWordsRoman", font_size: float = 30.0,
             leading: float | None = None) -> dict:
    engine = engine_from_catalog(profile_catalog, [0, 0, 0, 0, 0.75])
    cases = four_line_holdouts(font_name, font_size, leading)
    predicted = []
    for case in cases:
        spec = LocalTextSpec(case.text, case.font_name, case.font_size, case.width, case.leading,
                             anti_alias=case.anti_alias)
        local = predict(engine, spec, frame_profiles, 0.0, case.height)
        predicted.append((local, spec))
    actual = {row["id"]: row for row in run(cases)}
    rows = []
    for case, (local, _spec) in zip(cases, predicted):
        measured = actual[case.case_id]
        rows.append({
            "case": asdict(case), "local_line_count": local.line_count,
            "local_height_px": local.height, "photoshop_height_px": float(measured["minH"]),
            "error_px": abs(local.height - float(measured["minH"])),
            "collision_bounds": local.collision_bounds, "collision_pixels": local.collision_pixels,
        })
    report = {"kind": "post_freeze_four_line_holdout", "profiles": str(frame_profiles), "cases": rows,
              "max_error_px": max(row["error_px"] for row in rows),
              "within_1px": all(row["error_px"] <= 1.0 for row in rows)}
    output = Path(output); output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def validate_all_preset_profiles(profile_catalog: str | Path, frame_profiles: str | Path, output: str | Path, *,
                                 automatic_wrap: bool = False) -> dict:
    """Fresh four-line holdout for every current profile, optionally via wrapping."""
    catalog = json.loads(Path(profile_catalog).read_text(encoding="utf-8"))
    engine = engine_from_catalog(profile_catalog, [0, 0, 0, 0, 0.75])
    cases, predictions = [], []
    text = "A A A A A A A A A A A A A A A A A A A A" if automatic_wrap else "gjyp\rpqgy\rjypq\rgyjp"
    for index, item in enumerate(catalog.get("profiles", [])):
        job = item["job"]
        size = float(job["font_size_pt"])
        width = 420.0
        if automatic_wrap:
            # Select a local width that produces exactly four visual lines.
            for candidate_width in range(60, 421):
                candidate = LocalTextSpec(text, str(job["font_name"]), size, float(candidate_width), size * 1.2,
                                          anti_alias=str(job["anti_alias"]))
                if engine.evaluate(candidate).line_count == 4:
                    width = float(candidate_width)
                    break
            else:
                raise RuntimeError(f"cannot construct a four-line local wrapping case for {job['font_name']}")
        case = AltFrameCase(f"preset_{'wrapped' if automatic_wrap else 'four_line'}_{index:02d}", text,
                            str(job["font_name"]), size, size * 1.2, width=width, anti_alias=str(job["anti_alias"]))
        spec = LocalTextSpec(case.text, case.font_name, case.font_size, case.width, case.leading,
                             anti_alias=case.anti_alias)
        cases.append(case)
        predictions.append(predict(engine, spec, frame_profiles, 0.0, case.height))
    actual = {row["id"]: row for row in run(cases)}
    rows = []
    for case, local in zip(cases, predictions):
        measured = float(actual[case.case_id]["minH"])
        rows.append({"case": asdict(case), "local_line_count": local.line_count,
                     "local_height_px": local.height, "photoshop_height_px": measured,
                     "error_px": abs(local.height - measured)})
    report = {"kind": "post_freeze_all-preset-automatic-wrap-four-line-holdout" if automatic_wrap else "post_freeze_all-preset-four-line-descender-holdout", "profiles": str(frame_profiles),
              "coverage": len(rows), "expected_coverage": len(catalog.get("profiles", [])), "cases": rows,
              "max_error_px": max(row["error_px"] for row in rows),
              "within_1px": len(rows) == len(catalog.get("profiles", [])) and all(row["error_px"] <= 1.0 for row in rows)}
    output = Path(output); output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile-catalog", default="tmp/preset_font_calibration/profile_catalog.json")
    parser.add_argument("--frame-profiles", default="tmp/profiled_alt_drag_frames.json")
    parser.add_argument("--output", default="tmp/profiled_alt_drag_validation.json")
    parser.add_argument("--font-name", default="2v_CCWildWordsRoman")
    parser.add_argument("--font-size", type=float, default=30.0)
    parser.add_argument("--leading", type=float)
    parser.add_argument("--all-preset-profiles", action="store_true")
    parser.add_argument("--automatic-wrap", action="store_true")
    args = parser.parse_args()
    report = (validate_all_preset_profiles(args.profile_catalog, args.frame_profiles, args.output,
                                           automatic_wrap=args.automatic_wrap)
              if args.all_preset_profiles else validate(args.profile_catalog, args.frame_profiles, args.output,
                                                        font_name=args.font_name, font_size=args.font_size,
                                                        leading=args.leading))
    print(json.dumps(report, ensure_ascii=False, indent=2))
