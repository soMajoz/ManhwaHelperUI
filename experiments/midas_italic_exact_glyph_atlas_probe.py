"""Test a measured faux-italic glyph atlas without a Photoshop runtime call.

The existing phase filters correct FreeType's alpha but retain its synthetic
oblique outline.  This probe stamps the already captured Photoshop glyph tiles
at the local shaper's positions.  It is deliberately limited to trained glyphs
and is evidence about geometry only, not a universal renderer.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
from fontTools.ttLib import TTFont

from core.typesetting.layout import PlacedLine
from core.typesetting.style import TypesetTextStyle
from experiments.exact_glyph_phase_atlas import ExactGlyphPhaseAtlas, ExactGlyphPhaseAtlasCatalog, ExactGlyphPhaseAtlasSpec, build_manifest
from experiments.local_cooltype_api import LocalTextSpec, phase_profile_runtime_key
from experiments.local_photoshop_line_breaker import IndexedAdvancedTextShaper, greedy_wrap_atoms
from experiments.midas_style_aware_holdout import COEFFICIENTS, TEXT
from experiments.preset_font_multiline_effect_holdout import _best_aligned_difference
from experiments.preset_font_profile_catalog import engine_from_catalog


GLYPHS = "ABCDVQWYM456?23"
TILE_W, TILE_H, LEFT, BASELINE, PHASES = 80, 70, 20, 50, 64
CASES = {
    "original": (TEXT, "midas_italic_seen_original.png"),
    "independent": ("WQMY 456?\rWQMY 456?\rWQMY 456?\rWQMY 456?", "midas_italic_seen_previous_independent.png"),
}


def _glyph_ids(font_path: str) -> dict[int, int]:
    font = TTFont(font_path, lazy=True)
    try:
        cmap = font.getBestCmap() or {}
        return {int(font.getGlyphID(cmap[ord(char)])): index for index, char in enumerate(GLYPHS)}
    finally:
        font.close()


def _blank_glyph_ids(font_path: str) -> set[int]:
    font = TTFont(font_path, lazy=True)
    try:
        cmap = font.getBestCmap() or {}
        result = {0}
        if 0x20 in cmap:
            result.add(int(font.getGlyphID(cmap[0x20])))
        return result
    finally:
        font.close()


def _stamp(target: np.ndarray, source: np.ndarray, x: int, y: int) -> None:
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(target.shape[1], x + source.shape[1]), min(target.shape[0], y + source.shape[0])
    if x1 < x2 and y1 < y2:
        np.maximum(target[y1:y2, x1:x2], source[y1-y:y2-y, x1-x:x2-x], out=target[y1:y2, x1:x2])


def render_atlas(spec: LocalTextSpec, engine, atlas: ExactGlyphPhaseAtlas, *, initial_phase_x: float = 0.0) -> np.ndarray:
    """Lay out only fully trained glyph IDs using measured phase tiles."""
    identity = engine.font_manifest.get(spec.postscript_name)
    path = identity.path
    style = TypesetTextStyle(font_path=path, font_size_pt=spec.font_size_pt, leading_px=spec.leading,
        tracking=spec.tracking, horizontal_scale=spec.horizontal_scale, vertical_scale=spec.vertical_scale,
        faux_bold=spec.faux_bold, faux_italic=spec.faux_italic, baseline_shift_px=spec.baseline_shift,
        justification=spec.justification, hyphenation_enabled=False)
    shaper = IndexedAdvancedTextShaper(path, style, dpi=spec.dpi, face_index=identity.face_index)
    wrapped = []
    for paragraph in spec.text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        atoms, _, _, _ = shaper.shape_to_atoms(paragraph.rstrip(" \t"))
        wrapped.extend(greedy_wrap_atoms(atoms, spec.width_px))
    inset = spec.font_size_pt * engine._inset_ratio(spec.postscript_name)
    effect_pad = 8
    width = int(math.ceil(spec.width_px + effect_pad * 2))
    height = int(math.ceil(inset + spec.leading * (len(wrapped) - 1) + spec.font_size_pt + effect_pad * 2))
    result = np.zeros((height, width), dtype=np.uint8)
    glyph_ids = _glyph_ids(path)
    blank_glyph_ids = _blank_glyph_ids(path)
    for line_index, atoms in enumerate(wrapped):
        line_width = sum(atom.advance_px for atom in atoms)
        start_x = 0.0 if spec.justification == "left" else spec.width_px - line_width if spec.justification == "right" else (spec.width_px-line_width)/2
        line = PlacedLine(inset + line_index * spec.leading, start_x, atoms, line_width)
        pen_x, pen_y = effect_pad + line.start_x + initial_phase_x, effect_pad + line.baseline_y
        for atom in line.atoms:
            for glyph in atom.glyphs:
                index = glyph_ids.get(int(glyph.glyph_id))
                if index is None:
                    if int(glyph.glyph_id) not in blank_glyph_ids:
                        raise LookupError(f"untrained glyph id {glyph.glyph_id}")
                else:
                    glyph_x, glyph_y = pen_x + float(glyph.x_offset), pen_y + float(glyph.y_offset)
                    base_x, base_y = math.floor(glyph_x), math.floor(glyph_y)
                    phase = int(round((glyph_x - base_x) * PHASES)) % PHASES
                    tile = atlas.alpha_tile(int(glyph.glyph_id), phase)
                    _stamp(result, tile, int(base_x - LEFT), int(base_y - BASELINE))
                pen_x += float(glyph.x_advance)
    return result


def run(output: str | Path) -> dict:
    root = Path("tmp/midas_italic_broad_glyph_probe")
    engine = engine_from_catalog("tmp/preset_font_calibration/profile_catalog.json", COEFFICIENTS)
    identity = engine.font_manifest.get("midas_speech")
    key = phase_profile_runtime_key(identity, "smooth", 20.0, 72.0, 85.0, 100.0, False, True, 0.0)
    engine.phase_profiles[key] = json.loads((root / "calibration" / "local_profile.json").read_text(encoding="utf-8"))["phases"]
    by_id = _glyph_ids(identity.path)
    glyph_ids = tuple(glyph_id for glyph_id, _ in sorted(by_id.items(), key=lambda item: item[1]))
    broad_ids, digit_ids = glyph_ids[:-2], glyph_ids[-2:]
    common = (identity, "smooth", 20.0, 72.0, 85.0, 100.0, False, True, 0.0)
    broad_spec = ExactGlyphPhaseAtlasSpec(*common, broad_ids)
    digit_spec = ExactGlyphPhaseAtlasSpec(*common, digit_ids)
    atlas_root = Path("tmp/midas_italic_extra_digits/calibration")
    broad_manifest = root / "calibration" / "midas_broad_part_glyph_phase_atlas.json"
    digit_manifest = atlas_root / "midas_digit_part_glyph_phase_atlas.json"
    if not broad_manifest.exists():
        build_manifest(broad_spec, root / "calibration" / "photoshop_glyph_grid.png", broad_manifest)
    if not digit_manifest.exists():
        build_manifest(digit_spec, atlas_root / "photoshop_glyph_grid.png", digit_manifest)
    measured = ExactGlyphPhaseAtlasCatalog((
        ExactGlyphPhaseAtlas.from_manifest(broad_spec, broad_manifest),
        ExactGlyphPhaseAtlas.from_manifest(digit_spec, digit_manifest),
    )).require(broad_spec, glyph_ids)
    rows = []
    for case_id, (text, reference_name) in CASES.items():
        spec = LocalTextSpec(text, "midas_speech", 20.0, 760.0, 24.0, anti_alias="smooth", horizontal_scale=85.0, faux_italic=True)
        local = engine.evaluate(spec).visual_mask > 0
        atlas = render_atlas(spec, engine, measured) > 0
        reference = np.asarray(Image.open(root / "photoshop" / reference_name).convert("RGBA"))[:, :, 3] > 0
        rows.append({"id": case_id, "local": _best_aligned_difference(reference, local), "atlas": _best_aligned_difference(reference, atlas)})
    report = {"kind": "midas_italic_measured_glyph_atlas_geometry_probe", "trained_glyphs": GLYPHS,
        "cases": rows, "all_atlas_within_1px": all(row["atlas"]["mutual_support_within_1px"] for row in rows),
        "scope": "trained glyph IDs at local shaper positions only; no Photoshop runtime dependency"}
    Path(output).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(run("tmp/midas_italic_exact_glyph_atlas_probe.json"), ensure_ascii=False, indent=2))
