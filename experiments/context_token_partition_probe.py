"""Discovery probe for non-overlapping ownership partitions of context-token tiles."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

from core.typesetting.style import TypesetTextStyle
from experiments.context_token_atlas import ContextTokenPhaseAtlas, required_context_tokens
from experiments.context_token_effect_capture_lab import capture_context_token_phase_grid
from experiments.context_token_vertical_phase_probe import spec_from_payload
from experiments.local_photoshop_line_breaker import IndexedAdvancedTextShaper
from experiments.offline_glyph_atlas_capture_worker import restart_photoshop


def partition_bounds(pens: tuple[float, ...], width: int) -> tuple[int, ...]:
    """Assign every output column to exactly one token owner."""
    if not pens:
        raise ValueError("token partition needs at least one pen position")
    return (0, *(int(round((left + right) / 2.0)) for left, right in zip(pens, pens[1:])), width)


def run(spec_path: str | Path, manifest_path: str | Path, text: str, root: str | Path, *, phases: tuple[int, ...]) -> dict:
    if not text or "\r" in text or "\n" in text or len(phases) < 15 or len(set(phases)) != len(phases):
        raise ValueError("partition probe needs one line and at least 15 distinct phases")
    spec = spec_from_payload(json.loads(Path(spec_path).read_text(encoding="utf-8")))
    atlas = ContextTokenPhaseAtlas.from_manifest(spec, manifest_path)
    keys = required_context_tokens(text); style = TypesetTextStyle(font_path=spec.font_identity.path, font_size_pt=spec.font_size_pt)
    shaper = IndexedAdvancedTextShaper(spec.font_identity.path, style, dpi=spec.dpi, face_index=spec.font_identity.face_index)
    atoms, shaped, _, _ = shaper.shape_to_atoms(text)
    if shaped != text or len(atoms) != len(keys):
        raise LookupError("partition probe requires one atom per codepoint")
    advances = tuple(float(atom.advance_px) for atom in atoms); pens = []; value = float(spec.anchor_x)
    for advance in advances:
        pens.append(value); value += advance
    width = max(200, int(math.ceil(value + 30))); bounds = partition_bounds(tuple(pens), width); root = Path(root); root.mkdir(parents=True, exist_ok=True); rows = []
    for phase in phases:
        full = root / f"full_phase_{phase:04d}.png"
        for attempt in range(2):
            try:
                capture_context_token_phase_grid(full, spec.font_identity.postscript_name, spec.font_size_pt, spec.dpi, spec.anti_alias, (text,), phase_count=spec.phase_count, phase_start=phase, phase_rows=1, tile_width=width, tile_height=spec.tile_height, anchor_x=spec.anchor_x, anchor_y=spec.anchor_y + spec.vertical_phase_y, stroke_px=spec.stroke_px)
                break
            except Exception:
                if attempt:
                    raise
                restart_photoshop()
        reference = np.asarray(Image.open(full).convert("RGBA"))[:, :, 3]; output = np.zeros_like(reference)
        pen = spec.anchor_x + phase / spec.phase_count
        for index, (atom, key) in enumerate(zip(atoms, keys)):
            left_advance = 0.0 if not key.left else sum(float(item.advance_px) for item in shaper.shape_to_atoms(key.left)[0])
            origin = pen - left_advance; integral = math.floor(origin); local_phase = int(round((origin - integral) * spec.phase_count)) % spec.phase_count
            tile = atlas.alpha_tile(key, local_phase); left, right = max(0, bounds[index]), min(width, bounds[index + 1])
            sx1, sx2 = left - integral, right - integral
            if left < right and 0 <= sx1 < sx2 <= tile.shape[1]:
                output[:, left:right] = tile[:, sx1:sx2]
            pen += float(atom.advance_px)
        rows.append({"phase": phase, "mismatches": int(np.count_nonzero(reference != output)), "exact_alpha_ratio": float(np.mean(reference == output))})
    result = {"schema": "cooltype-context-token-partition-probe-v1", "case_count": len(rows), "cases": rows, "all_exact_alpha": all(row["mismatches"] == 0 for row in rows), "runtime_policy": "discovery_only; partition is not a runtime compositor without a fresh paragraph holdout"}
    (root / "report.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True); parser.add_argument("--manifest", type=Path, required=True); parser.add_argument("--text", required=True); parser.add_argument("--root", type=Path, required=True); parser.add_argument("--phases", default="0,4,8,12,16,20,24,28,32,36,37,40,44,48,56")
    args = parser.parse_args(); phases = tuple(int(item) for item in args.phases.split(",") if item)
    print(json.dumps(run(args.spec, args.manifest, args.text, args.root, phases=phases), ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
