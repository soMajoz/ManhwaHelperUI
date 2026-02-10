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


def _get_units_per_em(font_path: str) -> int:
    """Get units_per_em from FreeType (needed to convert HarfBuzz font units to px)."""
    if freetype is None:
        raise RuntimeError("freetype-py is required: pip install freetype-py")
    face = freetype.Face(font_path)
    return face.units_per_EM


def _scale_from_pt_to_fu(font_size_pt: float, units_per_em: int, dpi: float = 96.0) -> float:
    """
    Scale factor: 1 font unit = scale pixels (at given DPI).
    font_size_pt at 72 dpi gives size in points; at 96 dpi:
    size_px = font_size_pt * (96/72) = font_size_pt * 4/3.
    em_px = size_px (for 1em). So 1 fu = (font_size_pt * 96/72) / units_per_em.
    """
    em_px = font_size_pt * (dpi / 72.0)
    return em_px / float(units_per_em)


def _preprocess_text(text: str, style: TypesetTextStyle) -> str:
    """Apply All Caps and Small Caps to raw text (before shaping)."""
    if style.all_caps:
        # Use Unicode full case mapping (correct for all scripts)
        text = text.upper()
    if style.small_caps:
        # Small caps: we don't change text here; we'll use a smaller scale for lowercase
        # when shaping, or substitute. So no text change for small_caps at preprocess;
        # handled in shaper by scaling advances for lowercase.
        pass
    return text


def _build_hb_features(style: TypesetTextStyle) -> dict:
    """Build HarfBuzz feature dict: liga, calt, kern from style flags."""
    features = {}
    if style.standard_ligatures:
        features["liga"] = 1
    else:
        features["liga"] = 0
    if style.contextual_alternates:
        features["calt"] = 1
    else:
        features["calt"] = 0
    if style.kerning:
        features["kern"] = 1
    else:
        features["kern"] = 0
    return features


class AdvancedTextShaper:
    """
    Shapes text with HarfBuzz; applies tracking and horizontal scale manually.
    Produces a list of Atoms (glyph clusters) with precise widths for the
    layout engine. Small caps: lowercase letters use a scaled-down advance
    (synthesized as ~70–80% of cap height / x-height).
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
        # Small caps scale: advance multiplier for lowercase (synthesized)
        self._small_caps_scale = 0.75  # ~x-height / cap height

    def _create_hb_font(self, font_size_pt: Optional[float] = None) -> Any:
        """Create HarfBuzz blob/face/font. Optionally use a different size for small-caps run."""
        size = font_size_pt if font_size_pt is not None else self.style.font_size_pt
        blob = hb.Blob.from_file_path(self.font_path)
        face = hb.Face(blob)
        font = hb.Font(face)
        # Keep HarfBuzz in font units; we convert to px manually for full control.
        scale_fu_to_px = _scale_from_pt_to_fu(size, self._units_per_em, self.dpi)
        return font, scale_fu_to_px

    def _shape_run(
        self,
        text: str,
        font: Any,
        scale_fu_to_px: float,
        start_char_offset: int,
    ) -> List[Atom]:
        """
        Shape a single run of text and return atoms (one per cluster).
        Advance = (HB x_advance * scale_fu_to_px * horizontal_scale/100) + tracking_px per glyph.
        """
        buf = hb.Buffer()
        buf.add_str(text)
        buf.guess_segment_properties()
        features = _build_hb_features(self.style)
        hb.shape(font, buf, features)
        infos = buf.glyph_infos
        positions = buf.glyph_positions

        # Tracking in px: 1/1000 em → tracking_em = style.tracking/1000, tracking_px = tracking_em * em_px
        em_px = self.style.font_size_pt * (self.dpi / 72.0)
        tracking_px = (self.style.tracking / 1000.0) * em_px
        h_scale = self.style.horizontal_scale / 100.0

        atoms: List[Atom] = []
        i = 0
        while i < len(infos):
            info = infos[i]
            pos = positions[i]
            cluster = info.cluster
            # Collect all glyphs in this cluster (cluster id is same for tied glyphs)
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
            # Convert to px: (advance_fu * scale_fu_to_px * h_scale) + (num_glyphs * tracking_px)
            # Tracking is typically applied per character; we have one cluster which may be one char.
            num_glyphs = len(glyphs_in_cluster)
            advance_fu = cluster_advance_fu
            advance_px = (advance_fu * scale_fu_to_px * h_scale) + (num_glyphs * tracking_px)
            # Build GlyphInAtom list (offsets/advances in px)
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
            is_space = False
            if cluster < len(text):
                is_space = text[cluster] in " \t\n"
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
        Preprocess text, then shape into atoms. Small caps: lowercase letters
        Returns (atoms, preprocessed_text, ascender_px, descender_px).
        """
        text = _preprocess_text(text, self.style)
        if not text.strip():
            return [], text, 0.0, 0.0

        font, scale_fu_to_px = self._create_hb_font()
        atoms = self._shape_run(text, font, scale_fu_to_px, 0)
        
        # Calculate Vertical Metrics (Ascender/Descender in px)
        # We need FreeType face for this
        ascender_px = 0.0
        descender_px = 0.0
        if freetype:
             try:
                 face = freetype.Face(self.font_path)
                 # FreeType units are font units. Scale them same way.
                 # 1 fu = scale_fu_to_px pixels.
                 ascender_px = face.ascender * scale_fu_to_px
                 descender_px = face.descender * scale_fu_to_px
                 
                 if calc_tight_bounds:
                     # Calculate tight visual bounds based on actual glyphs
                     # Initialize with "inverted" extremas
                     tight_asc = -1.0
                     tight_desc = 1.0
                     has_tight = False

                     # Also populate per-atom metrics
                     # We need to map glyphs to atoms.
                     # Ideally we iterate atoms.
                     
                     # Pre-load all glyph metrics for this text
                     glyph_metrics_cache = {}
                     
                     for atom in atoms:
                         atom_max_asc = -10000.0
                         atom_min_desc = 10000.0
                         atom_has_metrics = False
                         
                         for g in atom.glyphs:
                             gid = g.glyph_id
                             if gid not in glyph_metrics_cache:
                                 try:
                                     # Load by Glyph Index, NO_SCALE (returns font units)
                                     face.load_glyph(gid, freetype.FT_LOAD_NO_SCALE)
                                     m = face.glyph.metrics
                                     top = m.horiBearingY
                                     bottom = m.horiBearingY - m.height
                                     glyph_metrics_cache[gid] = (top, bottom)
                                 except Exception:
                                     glyph_metrics_cache[gid] = (0, 0)
                             
                             top, bottom = glyph_metrics_cache[gid]
                             
                             if not atom_has_metrics:
                                 atom_max_asc = top
                                 atom_min_desc = bottom
                                 atom_has_metrics = True
                             else:
                                 if top > atom_max_asc: atom_max_asc = top
                                 if bottom < atom_min_desc: atom_min_desc = bottom
                         
                         if atom_has_metrics:
                               # Scale to px
                               a_asc_px = atom_max_asc * scale_fu_to_px
                               a_desc_px = atom_min_desc * scale_fu_to_px
                               atom.vertical_extents = (a_asc_px, a_desc_px)
                               
                               # Update global tight bounds
                               if not has_tight:
                                   tight_asc = atom_max_asc
                                   tight_desc = atom_min_desc
                                   has_tight = True
                               else:
                                   if atom_max_asc > tight_asc: tight_asc = atom_max_asc
                                   if atom_min_desc < tight_desc: tight_desc = atom_min_desc
                     
                     if has_tight:
                         ascender_px = tight_asc * scale_fu_to_px
                         descender_px = tight_desc * scale_fu_to_px
                     
             except Exception:
                 pass
                 
        if self.style.small_caps:
            for a in atoms:
                if a.start_idx < len(text):
                    c = text[a.start_idx]
                    if c.isalpha() and c.islower():
                        a.advance_px *= self._small_caps_scale
                        for g in a.glyphs:
                            g.x_advance *= self._small_caps_scale
                            g.x_offset *= self._small_caps_scale
                            g.y_offset *= self._small_caps_scale
                            g.x_offset *= self._small_caps_scale
                            g.y_offset *= self._small_caps_scale
                            
        return atoms, text, ascender_px, descender_px
    
    def get_font_metrics(self) -> Tuple[float, float]:
        """
        Returns (ascender_px, descender_px) based on font metrics (OS/2 sTypoAscender),
        SCALED to current font size/DPI.
        This corresponds to the vertical metrics used by layout engines (and Photoshop)
        for line positioning.
        """
        asc_px = 0.0
        desc_px = 0.0
        
        # Try fontTools first (most accurate access to OS/2)
        try:
            from fontTools.ttLib import TTFont
            # ignoreDecompileErrors is the correct argument
            tt = TTFont(self.font_path, fontNumber=0, ignoreDecompileErrors=True)
            
            # Get UPM
            upm = 1000
            if 'head' in tt:
                upm = tt['head'].unitsPerEm
            
            # self.style has font_size_pt
            # AdvancedTextShaper has self.dpi
            f_size = self.style.font_size_pt
            
            px_per_em = f_size * (self.dpi / 72.0)
            scale = px_per_em / upm
            
            # Prioritize hhea.ascent because analysis shows PS uses it (~22.44) 
            # for this font, despite Windows conventions.
            if 'hhea' in tt:
                hhea = tt['hhea']
                asc_px = hhea.ascent * scale
                desc_px = hhea.descent * scale
                return (asc_px, desc_px)

            if 'OS/2' in tt:
                os2 = tt['OS/2']
                # Check fsSelection bit 7 (USE_TYPO_METRICS)
                use_typo_metrics = (os2.fsSelection & 128) != 0
                
                if use_typo_metrics:
                     asc_px = os2.sTypoAscender * scale
                     desc_px = os2.sTypoDescender * scale
                else:
                     if os2.usWinAscent > 0:
                         asc_px = os2.usWinAscent * scale
                         desc_px = -os2.usWinDescent * scale 
                     else:
                         asc_px = os2.sTypoAscender * scale
                         desc_px = os2.sTypoDescender * scale
                         
                return (asc_px, desc_px)
                
        except Exception as e:
            print(f"[Shaper] FontTools error: {e}")
            pass

        # Fallback to freetype
        if freetype:
             try:
                 face = freetype.Face(self.font_path)
                 # face.ascender is usually hhea ascent
                 # face.ascender is in font units
                 return (face.ascender * self._scale_fu_to_px, face.descender * self._scale_fu_to_px)
             except Exception:
                 return (0.0, 0.0)
        return (0.0, 0.0)
