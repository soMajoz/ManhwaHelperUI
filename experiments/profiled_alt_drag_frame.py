"""Checksum-bound local Alt-drag frame profiles.

An Alt-drag paragraph frame is not the ink bounding box: Photoshop permits
some glyph ink outside that frame.  Therefore a collision-mask AABB must not
be used as the final height.  For each exact CoolType profile this module
stores one offline Photoshop base measurement.  Runtime then performs only a
local line-layout evaluation and adds one leading interval per extra line.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

from experiments.local_cooltype_api import LocalCoolTypeEngine, LocalTextSpec, _codepoints_for
from experiments.photoshop_alt_frame_probe import AltFrameCase, run


SCHEMA = "cooltype-profiled-alt-drag-frame-v1"
CONTRACT = "exact-profile base frame + local exact-profile line count + leading per extra line"


@dataclass(frozen=True)
class ProfiledAltDragPrediction:
    y: float
    height: float
    line_count: int
    collision_bounds: tuple[int, int, int, int] | None
    collision_pixels: int
    clipped_by_original_frame: bool


def _key_from_profile(item: dict) -> tuple[str, ...]:
    key = tuple(str(value) for value in item.get("runtime_profile_key", ()))
    if len(key) != 10:
        raise LookupError("invalid exact CoolType profile key")
    return key


def _read(path: str | Path) -> dict[tuple[str, ...], float]:
    source = Path(path)
    data = json.loads(source.read_text(encoding="utf-8"))
    if data.get("schema") != SCHEMA or data.get("contract") != CONTRACT:
        raise LookupError("unsupported Alt-drag frame profile catalog")
    values: dict[tuple[str, ...], float] = {}
    for item in data.get("profiles", []):
        key = tuple(str(value) for value in item.get("runtime_profile_key", ()))
        base = float(item.get("base_height_px", 0.0))
        if len(key) != 10 or base <= 0 or key in values:
            raise LookupError("invalid Alt-drag frame profile")
        values[key] = base
    return values


def _require_primary_face_coverage(spec: LocalTextSpec, identity) -> None:
    """Reject visual fallback until its exact face/profile has been measured.

    Photoshop silently substitutes an absent visible character.  Rendering the
    `.notdef` glyph or nothing locally would make collision falsely safe.
    Whitespace is excluded because several display faces intentionally omit a
    visible U+0020 glyph while still exposing a compatible blank advance.
    """
    if spec.fallback_fonts:
        raise LookupError("Alt-drag fallback runs require separately measured mixed-face profiles")
    covered = _codepoints_for(spec.postscript_name, identity)
    missing = sorted({char for char in spec.text if not char.isspace() and ord(char) not in covered})
    if missing:
        shown = "".join(missing[:12])
        raise LookupError(f"Alt-drag text contains unmeasured fallback characters: {shown!r}")


def capture_base_profile(
    profile_catalog: str | Path,
    output: str | Path,
    *,
    font_name: str,
    font_size_pt: float,
    anti_alias: str = "smooth",
    leading: float | None = None,
    width: float = 420.0,
) -> dict:
    """Offline Photoshop calibration of one base frame; resumable by exact key."""
    profile_catalog, output = Path(profile_catalog), Path(output)
    catalog = json.loads(profile_catalog.read_text(encoding="utf-8"))
    source_hash = hashlib.sha256(profile_catalog.read_bytes()).hexdigest()
    matches = [item for item in catalog.get("profiles", []) if item.get("job", {}).get("font_name") == font_name
               and float(item.get("job", {}).get("font_size_pt", -1)) == float(font_size_pt)
               and item.get("job", {}).get("anti_alias") == anti_alias]
    if len(matches) != 1:
        raise LookupError("exact local CoolType profile is missing or ambiguous")
    profile = matches[0]
    key = _key_from_profile(profile)
    data = (json.loads(output.read_text(encoding="utf-8")) if output.exists() else {
        "schema": SCHEMA, "contract": CONTRACT, "source_profile_catalog": str(profile_catalog),
        "source_profile_catalog_sha256": source_hash, "profiles": [],
    })
    if data.get("schema") != SCHEMA or data.get("contract") != CONTRACT or data.get("source_profile_catalog_sha256") != source_hash:
        raise LookupError("Alt-drag frame catalog belongs to another profile catalog")
    if any(tuple(item.get("runtime_profile_key", ())) == key for item in data["profiles"]):
        return data
    face = profile["job"]["font_identity"]
    measured_leading = float(leading if leading is not None else font_size_pt * 1.2)
    case = AltFrameCase(
        case_id=f"base_{font_name}_{font_size_pt:g}_{anti_alias}", text="ALT FRAME BASE",
        font_name=str(face["postscript_name"]), font_size=float(font_size_pt), leading=measured_leading,
        width=float(width), anti_alias=anti_alias,
    )
    rows = run([case])
    if len(rows) != 1 or rows[0].get("id") != case.case_id or float(rows[0].get("minH", 0.0)) <= 0:
        raise RuntimeError("Photoshop did not return a base Alt-drag frame")
    data["profiles"].append({
        "runtime_profile_key": list(key), "font_name": font_name, "font_identity": face,
        "base_height_px": float(rows[0]["minH"]), "calibration_case": asdict(case),
    })
    data["profiles"].sort(key=lambda item: item["runtime_profile_key"])
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return data


def predict(
    engine: LocalCoolTypeEngine, spec: LocalTextSpec, frame_profile_catalog: str | Path,
    bubble_y: float, bubble_height: float,
) -> ProfiledAltDragPrediction:
    """Predict one Alt-drag frame with no Photoshop call and no height search."""
    identity = spec.font_identity
    if identity is None and engine.font_manifest is not None:
        identity = engine.font_manifest.get(spec.postscript_name)
    if identity is None:
        raise LookupError("exact font identity is required for an Alt-drag frame")
    _require_primary_face_coverage(spec, identity)
    result = engine.evaluate(spec)
    from experiments.local_cooltype_api import phase_profile_runtime_key
    key = phase_profile_runtime_key(identity, spec.anti_alias, spec.font_size_pt, spec.dpi,
                                    spec.horizontal_scale, spec.vertical_scale, spec.faux_bold,
                                    spec.faux_italic, spec.baseline_shift)
    base = _read(frame_profile_catalog).get(key)
    if base is None:
        raise LookupError("unknown exact Alt-drag frame profile")
    desired = math.ceil((base + spec.leading * (result.line_count - 1)) * 64.0) / 64.0
    original_y, original_height = float(bubble_y), max(1.0, float(bubble_height))
    if desired >= original_height:
        return ProfiledAltDragPrediction(original_y, original_height, result.line_count, result.logical_bounds,
                                         int((result.collision_mask > 0).sum()), desired > original_height)
    centre = original_y + original_height / 2.0
    return ProfiledAltDragPrediction(centre - desired / 2.0, desired, result.line_count, result.logical_bounds,
                                     int((result.collision_mask > 0).sum()), False)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Capture one offline exact Alt-drag frame base profile.")
    parser.add_argument("--profile-catalog", type=Path, default=Path("tmp/preset_font_calibration/profile_catalog.json"))
    parser.add_argument("--output", type=Path, default=Path("tmp/profiled_alt_drag_frames.json"))
    parser.add_argument("--font-name", required=True)
    parser.add_argument("--font-size", type=float, required=True)
    parser.add_argument("--anti-alias", default="smooth")
    parser.add_argument("--leading", type=float)
    parser.add_argument("--width", type=float, default=420.0)
    args = parser.parse_args()
    print(json.dumps(capture_base_profile(args.profile_catalog, args.output, font_name=args.font_name,
                                           font_size_pt=args.font_size, anti_alias=args.anti_alias,
                                           leading=args.leading, width=args.width), ensure_ascii=False, indent=2))
