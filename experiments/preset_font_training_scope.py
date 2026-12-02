"""Build the only permitted font list for CoolType calibration experiments.

The predictor must not be trained on convenient system-font corpora.  Its
training/calibration scope is the fonts and typography settings that are
actually saved in the current ``presets.json``.  This is an offline planning
artifact; it does not launch Photoshop or change the application pipeline.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Callable

from experiments.local_cooltype_api import FontFaceIdentity
from utils.font_registry import get_font_path


SCHEMA = "cooltype-preset-font-training-scope-v1"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _identity_payload(identity: FontFaceIdentity) -> dict[str, object]:
    return {
        "path": identity.path,
        "face_index": identity.face_index,
        "postscript_name": identity.postscript_name,
        "sha256": identity.sha256,
        "units_per_em": identity.units_per_em,
    }


def collect_scope(
    presets_path: str | Path,
    *,
    resolve_font: Callable[[str], str] = get_font_path,
    identity_from_file: Callable[[str], FontFaceIdentity] = FontFaceIdentity.from_file,
    size_range: tuple[int, int] | None = None,
) -> dict[str, object]:
    """Read current preset styles and return checksum-bound font identities.

    Missing fonts are reported rather than replaced.  A caller must calibrate
    only the ``resolved_fonts`` section and treat each missing entry as a
    configuration error; silent fallback would train the wrong face.
    """
    presets_path = Path(presets_path)
    payload = json.loads(presets_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("presets root must be an object")
    uses: dict[str, list[dict[str, object]]] = defaultdict(list)
    for preset_name, preset in payload.items():
        if not isinstance(preset, dict):
            continue
        styles = preset.get("styles", {})
        if not isinstance(styles, dict):
            continue
        for style_name, style in styles.items():
            if not isinstance(style, dict) or not isinstance(style.get("font_name"), str) or not style["font_name"].strip():
                continue
            uses[style["font_name"]].append({
                "preset": str(preset_name),
                "style": str(style_name),
                "font_size_pt": float(style.get("font_size", 0.0) or 0.0),
                "anti_alias": str(style.get("anti_alias_method", "smooth")),
                "horizontal_scale": float(style.get("horizontal_scale", 100.0) or 100.0),
                "vertical_scale": float(style.get("vertical_scale", 100.0) or 100.0),
                "faux_bold": bool(style.get("faux_bold", False)),
                "faux_italic": bool(style.get("faux_italic", False)),
                "baseline_shift": float(style.get("baseline_shift", 0.0) or 0.0),
            })
    resolved, missing, identity_mismatches = [], [], []
    for font_name in sorted(uses):
        font_path = resolve_font(font_name)
        if not font_path or not Path(font_path).is_file():
            missing.append({"font_name": font_name, "uses": uses[font_name]})
            continue
        identity = identity_from_file(font_path)
        if identity.postscript_name != font_name:
            identity_mismatches.append({
                "requested_font_name": font_name,
                "resolved_identity": _identity_payload(identity),
                "uses": uses[font_name],
                "reason": "preset_font_name_does_not_match_resolved_postscript_name",
            })
            continue
        resolved.append({"font_name": font_name, "identity": _identity_payload(identity), "uses": uses[font_name]})
    if size_range is not None and (size_range[0] < 1 or size_range[1] < size_range[0]):
        raise ValueError("size range must be positive and ordered")
    jobs = []
    for item in resolved:
        grouped_uses: dict[tuple[float, str, float, float, bool, bool, float], list[dict[str, object]]] = defaultdict(list)
        for use in item["uses"]:
            grouped_uses[(
                float(use["font_size_pt"]), str(use["anti_alias"]), float(use["horizontal_scale"]),
                float(use["vertical_scale"]), bool(use["faux_bold"]), bool(use["faux_italic"]),
                float(use["baseline_shift"]),
            )].append(use)
        anti_aliases = sorted({str(use["anti_alias"]) for use in item["uses"]})
        configurations = (
            ((float(size), anti_alias, 100.0, 100.0, False, False, 0.0,
              [use for use in item["uses"] if str(use["anti_alias"]) == anti_alias])
             for anti_alias in anti_aliases for size in range(size_range[0], size_range[1] + 1))
            if size_range is not None else
            ((size_pt, anti_alias, horizontal_scale, vertical_scale, faux_bold, faux_italic, baseline_shift, job_uses)
             for (size_pt, anti_alias, horizontal_scale, vertical_scale, faux_bold, faux_italic, baseline_shift), job_uses
             in sorted(grouped_uses.items()))
        )
        for size_pt, anti_alias, horizontal_scale, vertical_scale, faux_bold, faux_italic, baseline_shift, job_uses in configurations:
            jobs.append({
                "font_name": item["font_name"],
                "font_identity": item["identity"],
                "font_size_pt": size_pt,
                "anti_alias": anti_alias,
                "horizontal_scale": horizontal_scale,
                "vertical_scale": vertical_scale,
                "faux_bold": faux_bold,
                "faux_italic": faux_italic,
                "baseline_shift": baseline_shift,
                "uses": job_uses,
                "capture_policy": "offline_photoshop_measurement_once_then_local_checksum_bound_profile",
            })
    return {
        "schema": SCHEMA,
        "policy": "train_or_calibrate_only_fonts_referenced_by_current_presets; no_system_font_discovery; missing_font_is_not_substituted",
        "size_range_pt": list(size_range) if size_range is not None else None,
        "presets_file": str(presets_path.resolve()),
        "presets_sha256": _sha256(presets_path),
        "preset_count": len(payload),
        "resolved_fonts": resolved,
        "missing_fonts": missing,
        "identity_mismatches": identity_mismatches,
        "calibration_jobs": jobs,
        "eligible_calibration_job_count": len(jobs),
        "ready_for_calibration": not missing and not identity_mismatches and bool(resolved),
    }


def build_scope(presets_path: str | Path, output_path: str | Path, *, size_range: tuple[int, int] | None = None) -> dict[str, object]:
    result = collect_scope(presets_path, size_range=size_range)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--presets", type=Path, default=Path("presets.json"))
    parser.add_argument("--output", type=Path, default=Path("tmp/preset_font_training_scope.json"))
    parser.add_argument("--min-size", type=int)
    parser.add_argument("--max-size", type=int)
    args = parser.parse_args()
    if (args.min_size is None) != (args.max_size is None):
        parser.error("--min-size and --max-size must be supplied together")
    size_range = (args.min_size, args.max_size) if args.min_size is not None else None
    print(json.dumps(build_scope(args.presets, args.output, size_range=size_range), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
