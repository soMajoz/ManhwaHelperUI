"""Experimental fail-closed renderer backed only by measured glyph atlas tiles."""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from fontTools.ttLib import TTFont

from core.typesetting.layout import PlacedLine
from core.typesetting.style import TypesetTextStyle
from experiments.exact_glyph_phase_atlas import ExactGlyphPhaseAtlasCatalog, ExactGlyphPhaseAtlasSpec
from experiments.local_cooltype_api import LocalTextSpec, _effects
from experiments.local_photoshop_line_breaker import IndexedAdvancedTextShaper, greedy_wrap_atoms


@dataclass(frozen=True)
class ExactGlyphAtlasResult:
    base_alpha: np.ndarray
    visual_alpha: np.ndarray
    line_count: int

    @property
    def visual_mask(self) -> np.ndarray:
        return self.visual_alpha > 0


def _blank_glyph_ids(path: str, face_index: int) -> set[int]:
    font = TTFont(path, fontNumber=face_index, lazy=True)
    try:
        cmap = font.getBestCmap() or {}; ids = {0}
        if 0x20 in cmap: ids.add(int(font.getGlyphID(cmap[0x20])))
        return ids
    finally:
        font.close()


def _stamp(target: np.ndarray, source: np.ndarray, x: int, y: int) -> None:
    x1, y1 = max(0, x), max(0, y); x2, y2 = min(target.shape[1], x + source.shape[1]), min(target.shape[0], y + source.shape[0])
    if x1 < x2 and y1 < y2:
        np.maximum(target[y1:y2, x1:x2], source[y1-y:y2-y, x1-x:x2-x], out=target[y1:y2, x1:x2])


class ExactGlyphAtlasRenderer:
    """Uses measured tiles only; an unknown profile or glyph is an error."""

    def __init__(self, engine, catalog: ExactGlyphPhaseAtlasCatalog, profile: ExactGlyphPhaseAtlasSpec) -> None:
        self.engine, self.catalog, self.profile = engine, catalog, profile

    def evaluate(self, spec: LocalTextSpec, *, initial_phase_x: float = 0.0) -> ExactGlyphAtlasResult:
        identity = self.engine.font_manifest.get(spec.postscript_name)
        candidate = ExactGlyphPhaseAtlasSpec(identity, spec.anti_alias, spec.font_size_pt, spec.dpi, spec.horizontal_scale, spec.vertical_scale, spec.faux_bold, spec.faux_italic, spec.baseline_shift, self.profile.glyph_ids, self.profile.phase_count, self.profile.tile_width, self.profile.tile_height, self.profile.tile_left, self.profile.tile_baseline)
        if candidate.compatibility_key != self.profile.compatibility_key:
            raise LookupError("no glyph atlas for this exact raster profile")
        path = identity.path
        style = TypesetTextStyle(font_path=path, font_size_pt=spec.font_size_pt, leading_px=spec.leading * spec.dpi / 72.0, tracking=spec.tracking, horizontal_scale=spec.horizontal_scale, vertical_scale=spec.vertical_scale, faux_bold=spec.faux_bold, faux_italic=spec.faux_italic, baseline_shift_px=spec.baseline_shift, justification=spec.justification, hyphenation_enabled=False)
        shaper = IndexedAdvancedTextShaper(path, style, dpi=spec.dpi, face_index=identity.face_index)
        wrapped = []
        for paragraph in spec.text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
            paragraph = paragraph.rstrip(" \t")
            if not paragraph: wrapped.append([]); continue
            atoms, _, _, _ = shaper.shape_to_atoms(paragraph); wrapped.extend(greedy_wrap_atoms(atoms, spec.width_px))
        line_count = max(1, len(wrapped)); scale = spec.dpi / 72.0
        inset = spec.font_size_pt * scale * self.engine._inset_ratio(spec.postscript_name)
        effect_pad = int(math.ceil(max(spec.effects.stroke_px, spec.effects.glow_size_px * 2, spec.effects.shadow_size_px * 2 + spec.effects.shadow_distance_px, 4.0))) + 4
        width = max(1, int(math.ceil(spec.width_px + effect_pad * 2)))
        height = max(1, int(math.ceil(inset + spec.leading * scale * (line_count - 1) + spec.font_size_pt * scale + effect_pad * 2)))
        placed = []
        for index, atoms in enumerate(wrapped):
            line_width = sum(atom.advance_px for atom in atoms)
            start_x = 0.0 if spec.justification == "left" else spec.width_px - line_width if spec.justification == "right" else (spec.width_px - line_width) / 2.0
            placed.append(PlacedLine(inset + index * spec.leading * scale, start_x, atoms, line_width))
        blanks = _blank_glyph_ids(path, identity.face_index)
        requested = tuple(sorted({int(glyph.glyph_id) for line in placed for atom in line.atoms for glyph in atom.glyphs if int(glyph.glyph_id) not in blanks}))
        atlas = self.catalog.require(self.profile, requested)
        base = np.zeros((height, width), dtype=np.uint8)
        for line in placed:
            pen_x, pen_y = effect_pad + line.start_x + initial_phase_x, effect_pad + line.baseline_y
            for atom in line.atoms:
                for glyph in atom.glyphs:
                    glyph_id = int(glyph.glyph_id)
                    if glyph_id not in blanks:
                        glyph_x, glyph_y = pen_x + float(glyph.x_offset), pen_y + float(glyph.y_offset)
                        base_x, base_y = math.floor(glyph_x), math.floor(glyph_y)
                        phase = int(round((glyph_x - base_x) * self.profile.phase_count)) % self.profile.phase_count
                        _stamp(base, atlas.alpha_tile(glyph_id, phase), int(base_x - self.profile.tile_left), int(base_y - self.profile.tile_baseline))
                    pen_x += float(glyph.x_advance)
        return ExactGlyphAtlasResult(base, np.maximum(base, _effects(base, spec.effects)), line_count)
