"""Local, offline diagnostic for assigning alpha residuals to token context.

It accepts alpha reference/candidate PNGs and positions already emitted by a
local shaper.  It never invokes Photoshop and deliberately refuses incomplete
context coverage rather than assigning a residual to a plausible neighbour.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from experiments.context_token_atlas import (
    ContextTokenKey,
    ContextTokenPlacement,
    TokenCrop,
    diagnose_context_residuals,
)
from core.typesetting.shaper import AdvancedTextShaper
from core.typesetting.style import TypesetTextStyle


def _alpha(path: str | Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGBA"))[:, :, 3]


def _placements(payload: dict) -> tuple[ContextTokenPlacement, ...]:
    items = payload.get("placements")
    if not isinstance(items, list):
        raise ValueError("placement JSON must contain a placements list")
    output = []
    for item in items:
        if not isinstance(item, dict):
            raise ValueError("each context placement must be an object")
        try:
            key = ContextTokenKey(str(item["left"]), str(item["token"]), str(item["right"]))
            crop = TokenCrop(int(item["crop_left"]), int(item["crop_top"]), int(item["crop_width"]), int(item["crop_height"]))
            output.append(ContextTokenPlacement(key, float(item["anchor_x"]), float(item["anchor_y"]), crop))
        except KeyError as error:
            raise ValueError(f"context placement is missing {error.args[0]!r}") from error
    return tuple(output)


def placements_from_shaper(
    text: str,
    *,
    font_path: str,
    font_size_pt: float,
    dpi: float,
    anchor_x: float,
    anchor_y: float,
    crop: TokenCrop,
    radius: int = 1,
) -> tuple[ContextTokenPlacement, ...]:
    """Build occurrence placements from the local shaper without guessing.

    This diagnostic route intentionally accepts only one-codepoint/one-glyph
    clusters with zero placement offsets.  Ligatures, combining clusters and
    explicit offsets need a separately measured cluster contract; silently
    assigning their residuals to neighbouring codepoints would be unsound.
    """
    if not text:
        raise ValueError("context diagnostic text must be non-empty")
    style = TypesetTextStyle(font_path=font_path, font_size_pt=float(font_size_pt))
    atoms, shaped, _, _ = AdvancedTextShaper(font_path, style, dpi=float(dpi)).shape_to_atoms(text)
    if shaped != text:
        raise LookupError("context diagnostic requires already preprocessed text")
    if len(atoms) != len(text):
        raise LookupError("context diagnostic requires one shaped atom per codepoint")
    keys_by_index = [ContextTokenKey(text[max(0, index - radius):index], char, text[index + 1:index + 1 + radius]) for index, char in enumerate(text)]
    placements = []
    pen_x = float(anchor_x)
    for index, atom in enumerate(atoms):
        if atom.start_idx != index or atom.end_idx != index + 1 or len(atom.glyphs) != 1:
            raise LookupError("context diagnostic requires one-codepoint/one-glyph clusters")
        glyph = atom.glyphs[0]
        if abs(float(glyph.x_offset)) > 1e-7 or abs(float(glyph.y_offset)) > 1e-7:
            raise LookupError("context diagnostic requires zero glyph offsets")
        placements.append(ContextTokenPlacement(keys_by_index[index], pen_x, float(anchor_y), crop))
        pen_x += float(atom.advance_px)
    return tuple(placements)


def run_diagnostic(
    text: str,
    reference_path: str | Path,
    candidate_path: str | Path,
    placement_payload: dict,
    *,
    radius: int = 1,
) -> dict:
    """Return an auditable, JSON-ready exact-alpha residual report."""
    report = diagnose_context_residuals(
        text,
        _alpha(reference_path),
        _alpha(candidate_path),
        _placements(placement_payload),
        radius=radius,
    )
    return {
        "schema": "cooltype-context-residual-diagnostic-v1",
        "runtime_policy": "offline_alpha_inputs_only; unresolved_context_is_error",
        "text": text,
        "radius": radius,
        "residual_count": len(report.residuals),
        "required_context_tokens": [item.serialized for item in report.required_tokens],
        "unresolved_pixel_count": len(report.unresolved_pixels),
        "residuals": [
            {
                "x": item.x,
                "y": item.y,
                "reference_alpha": item.reference_alpha,
                "candidate_alpha": item.candidate_alpha,
                "contexts": [key.serialized for key in item.contexts],
            }
            for item in report.residuals
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text", required=True)
    parser.add_argument("--reference", required=True, type=Path, help="Photoshop reference alpha PNG")
    parser.add_argument("--candidate", required=True, type=Path, help="Local candidate alpha PNG")
    parser.add_argument("--placements", required=True, type=Path, help="JSON with fixed-anchor token crops")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--radius", type=int, default=1)
    args = parser.parse_args()

    payload = json.loads(args.placements.read_text(encoding="utf-8"))
    result = run_diagnostic(args.text, args.reference, args.candidate, payload, radius=args.radius)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
