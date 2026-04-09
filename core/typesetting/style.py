# core/typesetting/style.py
"""
Data structures for the high-fidelity typesetting engine.
TextStyle holds all typography parameters; logic is implemented manually
via FreeType/HarfBuzz (no PIL wrappers).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass(frozen=False)
class TypesetTextStyle:
    """
    Typography parameters for the typesetting engine.
    All measurements and flags map to Photoshop-style controls;
    implementation uses FreeType matrices and HarfBuzz features.
    """
    # --- Font & size ---
    font_path: str = ""  # Path to .ttf/.otf for FreeType/HarfBuzz
    font_size_pt: float = 12.0  # Point size
    color_hex: str = "#000000"  # HEX color for Photoshop compatibility
    justification: str = "center" # left, center, right, justify

    # --- Line & spacing ---
    # Leading: line height. Can be px or % of em; use leading_px for absolute, or leading_percent (e.g. 120 = 120% of em)
    leading_px: Optional[float] = None  # Absolute line height in px (overrides leading_percent if set)
    leading_percent: float = 120.0  # % of em when leading_px is None (e.g. 120 = 1.2 * em)

    # --- Character spacing (GPOS / manual) ---
    kerning: bool = True  # Pairwise kerning via GPOS (HarfBuzz applies when True)
    tracking: float = 0.0  # Additive space between characters, in 1/1000 em (Photoshop units)

    # --- Scale transforms (applied to glyph geometry) ---
    horizontal_scale: float = 100.0  # % width stretch (100 = no stretch)
    vertical_scale: float = 100.0   # % height stretch

    # --- Baseline ---
    baseline_shift_px: float = 0.0  # Vertical offset in px (positive = up)

    # --- Faux style (algorithmic) ---
    faux_bold: bool = False   # Embolden via outline stroking / FT_Outline_Embolden
    faux_italic: bool = False  # Skew via shear matrix

    # --- Case ---
    all_caps: bool = False   # Transform to uppercase (correct case mapping)
    small_caps: bool = False  # Synthesize small caps (scale down uppercase to x-height if font lacks smcp)

    # --- Optical alignment ---
    hanging_punctuation: bool = False  # Allow punctuation to sit outside box boundary

    # --- OpenType features ---
    contextual_alternates: bool = False  # calt
    standard_ligatures: bool = True      # liga

    # --- Hyphenation (for layout) ---
    hyphenation_lang: str = "ru"  # pyphen language (e.g. "ru", "en_US")
    hyphenation_enabled: bool = True
    min_word_length_for_hyphenation: int = 6
    max_consecutive_hyphenated_lines: int = 3

    # --- Shape symmetry tolerance ---
    # Fraction of the widest line [0.0–1.0] within which two mirrored lines are
    # considered 'symmetric enough' and contribute zero symmetry penalty.
    # 0.15 means: if |line[i] - line[opp]| <= 15% of max_width → no penalty.
    # Example: 'но стоять / впереди и вести / солдат.' has ~13% asymmetry → passes.
    symmetry_tolerance: float = 0.15

    # --- Justification (for layout) ---
    justification: str = "center"  # "left", "center", "right", "justify"

    def effective_leading_px(self, em_px: float) -> float:
        """Resolve leading in pixels from either leading_px or leading_percent of em."""
        if self.leading_px is not None:
            return self.leading_px
        return em_px * (self.leading_percent / 100.0)
