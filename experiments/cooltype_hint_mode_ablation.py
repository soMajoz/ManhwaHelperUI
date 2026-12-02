"""Test the hinting hypothesis suggested by static CoolType font-data xrefs.

The DLL is not loaded.  We compare FreeType's normal/light/no-hint modes
against existing offline Photoshop Strong references, with all modes fixed in
advance.  This answers whether ordinary TrueType hinting is even directionally
compatible before attempting a larger custom-hinter implementation.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from core.typesetting.layout import PlacedLine
from core.typesetting.shaper import AdvancedTextShaper
from core.typesetting.style import TypesetTextStyle
from experiments.cooltype_compat_lab import GLYPH_GRID_TEXT, PHASE_COUNT, SPARSE_GLYPH_GRID_TEXT, SPARSE_PHASES, tiled_collision_probe_agreement
from experiments.offline_photoshop_collision_engine import HintedPhaseGlyphRenderer
from utils.font_registry import get_font_path


ROOT = Path("tmp/cooltype_static_xref")
STATIC_REPORT = ROOT / "report.json"
OUTPUT = ROOT / "hint_mode_ablation.json"
MODES = ("none", "light", "normal")
FONTS = (("ArialMT", "arial"), ("Georgia", "georgia"), ("Verdana", "verdana"))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def render_grid(font_path: str, mode: str, *, sparse: bool) -> np.ndarray:
    glyphs = SPARSE_GLYPH_GRID_TEXT if sparse else GLYPH_GRID_TEXT
    phases = SPARSE_PHASES if sparse else tuple(range(PHASE_COUNT))
    canvas = np.zeros((70 * len(phases), 80 * len(glyphs)), dtype=np.uint8)
    style = TypesetTextStyle(font_path=font_path, font_size_pt=30.0)
    renderer = HintedPhaseGlyphRenderer(font_path, style, dpi=72, hint_mode=mode)
    try:
        for glyph_index, text in enumerate(glyphs):
            atoms, _, _, _ = AdvancedTextShaper(font_path, style, dpi=72).shape_to_atoms(text, calc_tight_bounds=True)
            for row_index, phase in enumerate(phases):
                line = PlacedLine(row_index * 70 + 50, glyph_index * 80 + 20 + phase / PHASE_COUNT, atoms, sum(atom.advance_px for atom in atoms))
                renderer.render_line_to_buffer(line, canvas, canvas.shape[1], canvas.shape[0], 0, 0)
    finally:
        renderer.close()
    return canvas


def _score(reference: np.ndarray, candidate: np.ndarray) -> dict:
    matches, tests = tiled_collision_probe_agreement(reference > 0, candidate > 0, 80)
    intersection = int(np.count_nonzero((reference > 0) & (candidate > 0)))
    union = int(np.count_nonzero((reference > 0) | (candidate > 0)))
    return {"collision_agreement": matches / tests, "probe_mismatches": tests - matches, "binary_iou": intersection / union}


def build_ablation(output_path: Path = OUTPUT) -> dict:
    if not STATIC_REPORT.exists():
        raise RuntimeError("run cooltype_static_xref before the hint mode ablation")
    result = {
        "schema": "cooltype-hint-mode-ablation-v1",
        "method": "FreeType normal/light/no-hint; Photoshop references only; CoolType.dll is never loaded",
        "static_xref_report_sha256": _sha256(STATIC_REPORT),
        "modes": list(MODES), "fonts": {},
    }
    totals = {mode: 0 for mode in MODES}
    for font_name, slug in FONTS:
        path = get_font_path(font_name)
        result["fonts"][font_name] = {}
        for sparse in (False, True):
            reference_path = (Path("tmp/cooltype_sparse") / f"photoshop_{slug}_strong.png") if sparse else (Path("tmp/cooltype_glyph_grid") / f"photoshop_{slug}_strong.png")
            reference = np.asarray(Image.open(reference_path).convert("RGBA"))[:, :, 3]
            key = "sparse" if sparse else "full"
            scores = {mode: _score(reference, render_grid(path, mode, sparse=sparse)) for mode in MODES}
            result["fonts"][font_name][key] = scores
            for mode, metrics in scores.items():
                totals[mode] += int(metrics["probe_mismatches"])
    best_mode = min(MODES, key=lambda mode: (totals[mode], mode))
    result["total_probe_mismatches"] = totals
    result["best_mode"] = best_mode
    result["decision"] = "candidate_only" if totals[best_mode] == 0 else "rejected_nonzero_standard_hinting"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    print(json.dumps(build_ablation(), ensure_ascii=False, indent=2))
