"""Measure whether preset-font profile differences are confined to glyph edges.

This is a diagnostic acceptance report for local, offline profiles.  It never
calls Photoshop and deliberately does not change the strict exact-parity gate.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from experiments.cooltype_compat_lab import _apply_filter, render_local_glyph_phase_grid
from experiments.preset_font_calibration_gate import build_gate


def _dilate(mask: np.ndarray) -> np.ndarray:
    padded = np.pad(mask, 1)
    return np.logical_or.reduce([padded[dy:dy + mask.shape[0], dx:dx + mask.shape[1]] for dy in range(3) for dx in range(3)])


def _erode(mask: np.ndarray) -> np.ndarray:
    padded = np.pad(mask, 1)
    return np.logical_and.reduce([padded[dy:dy + mask.shape[0], dx:dx + mask.shape[1]] for dy in range(3) for dx in range(3)])


def classify_binary_difference(reference: np.ndarray, local: np.ndarray) -> dict:
    """Classify mismatching pixels as 1px-edge or interior differences."""
    if reference.shape != local.shape:
        raise ValueError("reference and local masks must have identical shapes")
    mismatch = reference != local
    # The Photoshop reference defines the accepted edge band.  Including a
    # local edge here would let an invented interior hole label itself as a
    # harmless boundary difference.
    ref_edge = _dilate(reference) != _erode(reference)
    edge_mismatch = mismatch & ref_edge
    core_mismatch = mismatch & ~ref_edge
    # A collision engine may tolerate a one-pixel boundary uncertainty.  This
    # is stronger and more useful than a mismatch percentage: each occupied
    # pixel in either mask must be represented by the other mask at Chebyshev
    # distance <= 1.  It catches an isolated interior island as well as a
    # misplaced outer edge, while accepting a one-pixel AA contour shift.
    reference_outside_local_1px = reference & ~_dilate(local)
    local_outside_reference_1px = local & ~_dilate(reference)
    pixels = int(reference.size)
    return {
        "pixels": pixels,
        "mismatch_pixels": int(mismatch.sum()),
        "edge_mismatch_pixels": int(edge_mismatch.sum()),
        "core_mismatch_pixels": int(core_mismatch.sum()),
        "core_mismatch_ratio": float(core_mismatch.sum() / pixels),
        "all_mismatch_ratio": float(mismatch.sum() / pixels),
        "reference_outside_local_1px_pixels": int(reference_outside_local_1px.sum()),
        "local_outside_reference_1px_pixels": int(local_outside_reference_1px.sum()),
        "mutual_support_within_1px": not bool(reference_outside_local_1px.any() or local_outside_reference_1px.any()),
    }


def render_profile_masks(record_path: str | Path) -> tuple[dict, np.ndarray, np.ndarray]:
    """Return the Photoshop and locally profiled binary masks for one record."""
    record_path = Path(record_path)
    record = json.loads(record_path.read_text(encoding="utf-8"))
    folder = record_path.parent
    job = record["job"]
    profile = json.loads((folder / record["profile_file"]).read_text(encoding="utf-8"))
    reference = np.asarray(Image.open(folder / record["reference_file"]).convert("RGBA"))[:, :, 3]
    local = render_local_glyph_phase_grid(job["font_identity"]["path"], float(job["font_size_pt"]), 72.0)
    transformed = np.zeros_like(local)
    tile_h = 70
    for phase, fitted in enumerate(profile["phases"]):
        y1, y2 = phase * tile_h, (phase + 1) * tile_h
        transformed[y1:y2] = _apply_filter(local[y1:y2], fitted["gamma"], fitted["gain"], fitted["offset_x_px"], fitted["offset_y_px"], fitted["morphology_px"])
        transformed[y1:y2][transformed[y1:y2] < fitted["alpha_threshold"]] = 0
    return record, reference > 0, transformed > 0


def _write_visual_comparison(reference: np.ndarray, local: np.ndarray, path: Path) -> None:
    """Write three panes: Photoshop, local profile, and RGB disagreement map."""
    reference_u8, local_u8 = reference.astype(np.uint8) * 255, local.astype(np.uint8) * 255
    difference = np.zeros((*reference.shape, 3), dtype=np.uint8)
    difference[:, :, 0] = local_u8       # red = local only
    difference[:, :, 1] = reference_u8   # green = Photoshop only; yellow = overlap
    image = Image.new("RGB", (reference.shape[1] * 3, reference.shape[0]))
    image.paste(Image.fromarray(reference_u8), (0, 0))
    image.paste(Image.fromarray(local_u8), (reference.shape[1], 0))
    image.paste(Image.fromarray(difference), (reference.shape[1] * 2, 0))
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)


def audit_profile(record_path: str | Path, visual_path: str | Path | None = None) -> dict:
    record, reference, local = render_profile_masks(record_path)
    result = classify_binary_difference(reference, local)
    if visual_path is not None:
        _write_visual_comparison(reference, local, Path(visual_path))
        result["visual_comparison"] = str(Path(visual_path))
    job = record["job"]
    result.update({"font_name": job["font_name"], "font_size_pt": job["font_size_pt"], "record": str(record_path)})
    return result


def build_boundary_audit(scope_path: str | Path, output_root: str | Path, visual_output_dir: str | Path | None = None) -> dict:
    gate = build_gate(scope_path, output_root)
    visual_root = Path(visual_output_dir) if visual_output_dir is not None else None
    results = [
        audit_profile(item["record"], visual_root / f"{item['job_key']}.png" if visual_root is not None else None)
        for item in gate["completed"] if item["valid"]
    ]
    return {
        "schema": "cooltype-preset-font-boundary-audit-v1",
        "completed_profiles": len(results),
        "pending_jobs": gate["pending_jobs"],
        "profiles": results,
        "all_profiles_boundary_only": bool(results) and all(item["core_mismatch_pixels"] == 0 for item in results),
        "all_profiles_mutual_support_within_1px": bool(results) and all(item["mutual_support_within_1px"] for item in results),
        "runtime_policy": "diagnostic_only; Photoshop_prohibited_at_runtime",
    }


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope", type=Path, default=Path("tmp/preset_font_training_scope.json"))
    parser.add_argument("--output-root", type=Path, default=Path("tmp/preset_font_calibration"))
    parser.add_argument("--output", type=Path, default=Path("tmp/preset_font_boundary_audit.json"))
    parser.add_argument("--visual-output-dir", type=Path)
    args = parser.parse_args()
    result = build_boundary_audit(args.scope, args.output_root, args.visual_output_dir)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
