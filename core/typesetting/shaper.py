# core/typesetting/shaper.py
"""
AdvancedTextShaper: HarfBuzz shaping + FreeType for units_per_em.
Produces a list of "atoms" (glyph clusters) with precise advance widths.
Tracking and horizontal scale are applied manually (no PIL).
"""
from __future__ import annotations

import unicodedata
from dataclasses import dataclass, field
from typing import List, Optional, Tuple, Any

# Optional imports with clear errors if missing
try:
    import uharfbuzz as hb
except ImportError:
    hb = None

try:
    import freetype
except ImportError:
    freetype = None

from .style import TypesetTextStyle


@dataclass
class GlyphInAtom:
    """Single glyph within an atom (cluster). Positions in px."""
    glyph_id: int
    x_advance: float
    x_offset: float
    y_offset: float


@dataclass
class Atom:
    """
    One atom = one grapheme cluster (or space) with precise width.
    Used by the layout engine for line breaking; character range
    supports hyphenation (soft-hyphen insertion).
    """
    advance_px: float
    glyphs: List[GlyphInAtom] = field(default_factory=list)
    start_idx: int = 0  # Character index in preprocessed text
    end_idx: int = 0
    is_space: bool = False
    # For hyphenation: internal break points (index in preprocessed text, width_px up to that point)
    hyphen_break_points: List[Tuple[int, float]] = field(default_factory=list)
    # Visual bounds relative to baseline: (ascender (positive up), descender (negative down))
    vertical_extents: Optional[Tuple[float, float]] = None
    # For metric centering: (asc_px, desc_px) of this specific atom
    metrics: Optional[Tuple[float, float]] = None


def _get_units_per_em(font_path: str) -> int:
    """Get units_per_em from FreeType (needed to convert HarfBuzz font units to px)."""
    if freetype is None:
        raise RuntimeError("freetype-py is required: pip install freetype-py")
    face = freetype.Face(font_path)
    return face.units_per_EM


def _scale_from_pt_to_fu(font_size_pt: float, units_per_em: int, dpi: float = 96.0) -> float:
    """
    Scale factor: 1 font unit = scale pixels (at given DPI).
    """
    em_px = font_size_pt * (dpi / 72.0)
    return em_px / float(units_per_em)


def _preprocess_text(text: str, style: TypesetTextStyle) -> str:
    """Apply All Caps and Small Caps to raw text (before shaping)."""
    if style.all_caps:
        text = text.upper()
    return text


def _build_hb_features(style: TypesetTextStyle) -> dict:
    """Build HarfBuzz feature dict: liga, calt, kern from style flags."""
    features = {}
    features["liga"] = 1 if style.standard_ligatures else 0
    features["calt"] = 1 if style.contextual_alternates else 0
    features["kern"] = 1 if style.kerning else 0
    return features


class AdvancedTextShaper:
    """
    Shapes text with HarfBuzz; applies tracking and horizontal scale manually.
    """

    def __init__(self, font_path: str, style: TypesetTextStyle, dpi: float = 96.0):
        if hb is None:
            raise RuntimeError("uharfbuzz is required: pip install uharfbuzz")
        self.font_path = font_path
        self.style = style
        self.dpi = dpi
        self._units_per_em = _get_units_per_em(font_path)
        self._scale_fu_to_px = _scale_from_pt_to_fu(
            style.font_size_pt, self._units_per_em, dpi
        )
        self._small_caps_scale = 0.75
        self.cap_height_px = 0.0

    def _create_hb_font(self, font_size_pt: Optional[float] = None) -> Any:
        size = font_size_pt if font_size_pt is not None else self.style.font_size_pt
        blob = hb.Blob.from_file_path(self.font_path)
        face = hb.Face(blob)
        font = hb.Font(face)
        scale_fu_to_px = _scale_from_pt_to_fu(size, self._units_per_em, self.dpi)
        return font, scale_fu_to_px

    def _shape_run(
        self,
        text: str,
        font: Any,
        scale_fu_to_px: float,
        start_char_offset: int,
    ) -> List[Atom]:
        buf = hb.Buffer()
        buf.add_str(text)
        buf.guess_segment_properties()
        features = _build_hb_features(self.style)
        hb.shape(font, buf, features)
        infos = buf.glyph_infos
        positions = buf.glyph_positions

        em_px = self.style.font_size_pt * (self.dpi / 72.0)
        tracking_px = (self.style.tracking / 1000.0) * em_px
        h_scale = self.style.horizontal_scale / 100.0

        atoms: List[Atom] = []
        i = 0
        while i < len(infos):
            info = infos[i]
            pos = positions[i]
            cluster = info.cluster
            glyphs_in_cluster: List[Tuple[int, int, int, int]] = []
            j = i
            cluster_advance_fu = 0
            while j < len(infos) and infos[j].cluster == cluster:
                p = positions[j]
                cluster_advance_fu += p.x_advance
                glyphs_in_cluster.append((
                    infos[j].codepoint,
                    p.x_offset, p.y_offset, p.x_advance
                ))
                j += 1
            num_glyphs = len(glyphs_in_cluster)
            advance_px = (cluster_advance_fu * scale_fu_to_px * h_scale) + (num_glyphs * tracking_px)
            glyph_atoms = []
            for gid, x_off, y_off, x_adv in glyphs_in_cluster:
                x_adv_px = (x_adv * scale_fu_to_px * h_scale) + tracking_px
                glyph_atoms.append(GlyphInAtom(
                    glyph_id=gid,
                    x_advance=x_adv_px,
                    x_offset=x_off * scale_fu_to_px,
                    y_offset=y_off * scale_fu_to_px,
                ))
            next_cluster_start = infos[j].cluster if j < len(infos) else len(text)
            end_idx = start_char_offset + next_cluster_start
            is_space = cluster < len(text) and text[cluster] in " \t\n"
            atoms.append(Atom(
                advance_px=advance_px,
                glyphs=glyph_atoms,
                start_idx=start_char_offset + cluster,
                end_idx=end_idx,
                is_space=is_space,
            ))
            i = j
        return atoms

    def shape_to_atoms(self, text: str, calc_tight_bounds: bool = False) -> Tuple[List[Atom], str, float, float]:
        """
        Shapes text and returns (atoms, preprocessed_text, ascender_px, descender_px).
        Also populates self.cap_height_px.
        """
        if not isinstance(text, str):
            text = str(text)
            
        text = _preprocess_text(text, self.style)
        if not text.strip():
            return [], text, 0.0, 0.0

        font, scale_fu_to_px = self._create_hb_font()
        atoms = self._shape_run(text, font, scale_fu_to_px, 0)
        
        ascender_px = 0.0
        descender_px = 0.0
        
        if freetype:
             try:
                 face = freetype.Face(self.font_path)
                 ascender_px = face.ascender * scale_fu_to_px
                 descender_px = face.descender * scale_fu_to_px
                 
                 # CapHeight extraction - using fractional points (size*64) and target DPI
                 face.set_char_size(int(self.style.font_size_pt * 64), 0, int(self.dpi), int(self.dpi))
                 face.load_char('H')
                 self.cap_height_px = face.glyph.metrics.height >> 6
                 if self.cap_height_px == 0:
                     # Fallback to a ratio of the ascender if CapHeight is not directly readable
                     self.cap_height_px = ascender_px * 0.72
                 
                 if calc_tight_bounds:
                     glyph_metrics_cache = {}
                     tight_asc = -10000.0
                     tight_desc = 10000.0
                     has_tight = False

                     for atom in atoms:
                         atom_max_asc = -10000.0
                         atom_min_desc = 10000.0
                         atom_has_metrics = False
                         
                         for g in atom.glyphs:
                             if g.glyph_id not in glyph_metrics_cache:
                                 face.load_glyph(g.glyph_id)
                                 asc = face.glyph.metrics.horiBearingY >> 6
                                 desc = (face.glyph.metrics.horiBearingY - face.glyph.metrics.height) >> 6
                                 glyph_metrics_cache[g.glyph_id] = (asc, desc)
                             
                             asc_px, desc_px_raw = glyph_metrics_cache[g.glyph_id]
                             asc_px += g.y_offset
                             desc_px_raw += g.y_offset
                             
                             if not atom_has_metrics:
                                 atom_max_asc = asc_px
                                 atom_min_desc = desc_px_raw
                                 atom_has_metrics = True
                             else:
                                 atom_max_asc = max(atom_max_asc, asc_px)
                                 atom_min_desc = min(atom_min_desc, desc_px_raw)
                         
                         if atom_has_metrics:
                             atom.metrics = (atom_max_asc, atom_min_desc)
                             tight_asc = max(tight_asc, atom_max_asc)
                             tight_desc = min(tight_desc, atom_min_desc)
                             has_tight = True

                     if has_tight:
                         ascender_px = tight_asc
                         descender_px = tight_desc

             except Exception as e:
                 print(f"[Shaper] Error getting metrics: {e}")

        # Small caps handling
        if self.style.small_caps:
            for a in atoms:
                if a.start_idx < len(text) and text[a.start_idx].islower():
                    a.advance_px *= self._small_caps_scale
                    for g in a.glyphs:
                        g.x_advance *= self._small_caps_scale
                        g.x_offset *= self._small_caps_scale
                        g.y_offset *= self._small_caps_scale
                                 
        return atoms, text, ascender_px, descender_px

    def get_font_metrics(self) -> Tuple[float, float]:
        """Returns (ascender_px, descender_px) based on font metrics."""
        face = freetype.Face(self.font_path)
        asc = face.ascender * self._scale_fu_to_px
        desc = face.descender * self._scale_fu_to_px
        return asc, desc
