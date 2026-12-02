# -*- coding: utf-8 -*-
"""Explain residual per-glyph phase mismatches in an offline atlas profile."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from experiments.cooltype_compat_lab import (
    GLYPH_GRID_TEXT,
    _apply_filter,
    collision_probe_agreement,
    render_local_glyph_phase_grid,
)
from utils.font_registry import get_font_path


def _bounds(mask: np.ndarray) -> list[int] | None:
    ys, xs = np.nonzero(mask)
    return [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())] if len(xs) else None


def diagnose(reference_path: Path, profile_path: Path, font_name: str) -> dict:
    profile = json.loads(profile_path.read_text(encoding="utf-8"))
    reference = np.asarray(Image.open(reference_path).convert("RGBA"))[:, :, 3]
    local = render_local_glyph_phase_grid(
        get_font_path(font_name), float(profile["font_size_pt"]), float(profile["dpi"])
    )
    failures: list[dict] = []
    total_matches = total_tests = 0
    for phase, phase_filter in enumerate(profile["phases"]):
        y1, y2 = phase * 70, (phase + 1) * 70
        filtered = _apply_filter(
            local[y1:y2],
            phase_filter["gamma"],
            phase_filter["gain"],
            phase_filter.get("offset_x_px", 0),
            phase_filter.get("offset_y_px", 0),
            phase_filter.get("morphology_px", 0),
        )
        candidate = filtered >= int(phase_filter["alpha_threshold"])
        for glyph_index, glyph in enumerate(GLYPH_GRID_TEXT):
            x1, x2 = glyph_index * 80, (glyph_index + 1) * 80
            ref_tile = reference[y1:y2, x1:x2] > 0
            candidate_tile = candidate[:, x1:x2]
            matches, tests = collision_probe_agreement(ref_tile, candidate_tile)
            total_matches += matches
            total_tests += tests
            if matches != tests:
                extra = candidate_tile & ~ref_tile
                missing = ref_tile & ~candidate_tile
                failures.append({
                    "phase": phase,
                    "glyph": glyph,
                    "matches": matches,
                    "tests": tests,
                    "reference_bounds": _bounds(ref_tile),
                    "candidate_bounds": _bounds(candidate_tile),
                    "extra_pixels": int(np.count_nonzero(extra)),
                    "missing_pixels": int(np.count_nonzero(missing)),
                    "extra_bounds": _bounds(extra),
                    "missing_bounds": _bounds(missing),
                })
    return {
        "font": font_name,
        "profile": profile["photoshop_profile"],
        "agreement": total_matches / total_tests if total_tests else 0.0,
        "failure_count": len(failures),
        "failures": failures,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("reference", type=Path)
    parser.add_argument("profile", type=Path)
    parser.add_argument("--font", default="ArialMT")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = diagnose(args.reference, args.profile, args.font)
    payload = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
    print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
