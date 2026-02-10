# core/typesetting: High-fidelity typesetting engine for manga bubbles
"""
Typesetting module: shape-aware text layout with HarfBuzz/FreeType.
- TypesetTextStyle: full typography parameters (no PIL).
- AdvancedTextShaper: atoms (glyph clusters) + precise widths.
- ShapeTypesetter: DP line breaking inside a Shapely polygon; Russian hyphenation.
- GlyphRenderer: FreeType render loop with faux bold/italic, scale, baseline shift.
"""

from .style import TypesetTextStyle
from .shaper import AdvancedTextShaper, Atom, GlyphInAtom
from .layout import ShapeTypesetter, PlacedLine
from .renderer import GlyphRenderer

__all__ = [
    "TypesetTextStyle",
    "AdvancedTextShaper",
    "Atom",
    "GlyphInAtom",
    "ShapeTypesetter",
    "PlacedLine",
    "GlyphRenderer",
]
