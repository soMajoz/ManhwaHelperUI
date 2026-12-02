# -*- coding: utf-8 -*-
"""Metadata-only routing for experimental local CoolType raster experts.

The router deliberately does not use PostScript/family names.  Its decisions
are reproducible from font tables and render parameters available at runtime.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from fontTools.ttLib import TTFont


@dataclass(frozen=True)
class FontGeometry:
    serif_style: int = 0
    family_kind: int = 0
    proportion: int = 0
    contrast: int = 0
    weight_class: int = 400
    variable: bool = False
    cff: bool = False

    @property
    def is_sans(self) -> bool:
        # PANOSE Latin Text serif styles 11..15 are normal, obtuse,
        # perpendicular, flared and rounded sans-serif respectively.
        return self.family_kind == 2 and 11 <= self.serif_style <= 15

    @property
    def is_text_serif(self) -> bool:
        return self.family_kind == 2 and 2 <= self.serif_style <= 10

    @property
    def is_decorative(self) -> bool:
        return self.family_kind not in (0, 2)


@dataclass(frozen=True)
class ExpertRoute:
    expert: str
    reason: str
    calibrated: bool


@lru_cache(maxsize=256)
def read_font_geometry(font_path: str, face_index: int = 0) -> FontGeometry:
    font = TTFont(Path(font_path), fontNumber=face_index, lazy=True)
    try:
        os2 = font.get("OS/2")
        panose = getattr(os2, "panose", None)
        return FontGeometry(
            serif_style=int(getattr(panose, "bSerifStyle", 0)),
            family_kind=int(getattr(panose, "bFamilyType", 0)),
            proportion=int(getattr(panose, "bProportion", 0)),
            contrast=int(getattr(panose, "bContrast", 0)),
            weight_class=int(getattr(os2, "usWeightClass", 400)),
            variable="fvar" in font,
            cff="CFF " in font or "CFF2" in font,
        )
    finally:
        font.close()


def route_expert(geometry: FontGeometry, ppem: float, anti_alias: str = "strong") -> ExpertRoute:
    aa = anti_alias.casefold()
    if aa != "strong":
        return ExpertRoute("binary_fine_grid", f"AA profile {aa!r} is not calibrated", False)
    if geometry.is_decorative:
        return ExpertRoute("binary_fine_grid", "decorative/novelty PANOSE class", False)
    if geometry.is_sans and ppem <= 18.0:
        return ExpertRoute("small_sans", "sans PANOSE class at small ppem", True)
    if geometry.is_sans:
        return ExpertRoute("sans_display", "sans PANOSE class above small-size range", True)
    if geometry.is_text_serif:
        return ExpertRoute("binary_fine_grid", "serif expert is not independently gated", False)
    return ExpertRoute("binary_fine_grid", "missing or indeterminate font metadata", False)


def route_font(font_path: str, size_pt: float, dpi: float = 72.0, face_index: int = 0,
               anti_alias: str = "strong") -> ExpertRoute:
    ppem = float(size_pt) * float(dpi) / 72.0
    return route_expert(read_font_geometry(font_path, face_index), ppem, anti_alias)
