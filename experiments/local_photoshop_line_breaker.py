# -*- coding: utf-8 -*-
"""Pure-local greedy paragraph wrapping compatible with measured Photoshop cases."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from core.typesetting.shaper import AdvancedTextShaper, Atom
from core.typesetting.style import TypesetTextStyle


@dataclass(frozen=True)
class WrappedFramePrediction:
    line_count: int
    height_px: float


class IndexedAdvancedTextShaper(AdvancedTextShaper):
    """HarfBuzz shaper that selects the requested face inside a TTC."""

    def __init__(self, font_path: str, style: TypesetTextStyle, dpi: float = 96.0, face_index: int = 0):
        import freetype

        self.font_path, self.style, self.dpi, self.face_index = font_path, style, dpi, face_index
        self._units_per_em = freetype.Face(font_path, index=face_index).units_per_EM
        self._scale_fu_to_px = style.font_size_pt * (dpi / 72.0) / float(self._units_per_em)
        self._small_caps_scale = 0.75
        self.cap_height_px = 0.0

    def _create_hb_font(self, font_size_pt=None):
        import uharfbuzz as hb

        size = font_size_pt if font_size_pt is not None else self.style.font_size_pt
        face = hb.Face(hb.Blob.from_file_path(self.font_path), self.face_index)
        return hb.Font(face), size * (self.dpi / 72.0) / float(self._units_per_em)


def greedy_line_count_from_atoms(atoms: Sequence[Atom], width_px: float) -> int:
    return len(greedy_wrap_atoms(atoms, width_px))


def greedy_wrap_atoms(atoms: Sequence[Atom], width_px: float) -> list[list[Atom]]:
    if width_px <= 0:
        raise ValueError("width_px must be positive")
    if not atoms:
        return []
    ranges = []
    start, last_space, advance, index = 0, -1, 0.0, 0
    while index < len(atoms):
        atom = atoms[index]
        if atom.is_space:
            last_space = index
        if advance + atom.advance_px <= width_px or index == start:
            advance += atom.advance_px
            index += 1
            continue
        if last_space >= start:
            end, index = last_space, last_space + 1
        else:
            end = index
        if end <= start:  # At least one cluster must fit on every line.
            end, index = start + 1, start + 1
        ranges.append((start, end))
        start, last_space, advance = index, -1, 0.0
    ranges.append((start, len(atoms)))
    return [list(atoms[a:b]) for a, b in ranges]


def local_line_count(text: str, font_path: str, style: TypesetTextStyle, width_px: float, dpi: float = 72.0, face_index: int = 0) -> int:
    shaper = IndexedAdvancedTextShaper(font_path, style, dpi=dpi, face_index=face_index)
    paragraphs = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    total = 0
    for paragraph in paragraphs:
        if not paragraph:
            total += 1
            continue
        atoms, _, _, _ = shaper.shape_to_atoms(paragraph)
        total += greedy_line_count_from_atoms(atoms, width_px)
    return total


def predict_wrapped_frame(
    text: str,
    postscript_name: str,
    font_size: float,
    leading: float,
    width_px: float,
    coefficients: list[float],
    *,
    horizontal_scale: float = 100.0,
    vertical_scale: float = 100.0,
    tracking: float = 0.0,
    faux_bold: bool = False,
    faux_italic: bool = False,
    baseline_shift: float = 0.0,
    layer_stroke_px: float = 0.0,
    dpi: float = 72.0,
) -> WrappedFramePrediction:
    from experiments.local_alt_frame_predictor import font_index, predict_min_height

    path, face_index = font_index()[postscript_name]
    style = TypesetTextStyle(
        font_path=str(path), font_size_pt=font_size,
        horizontal_scale=horizontal_scale, vertical_scale=vertical_scale,
        tracking=tracking, faux_bold=faux_bold, faux_italic=faux_italic,
        baseline_shift_px=baseline_shift,
        hyphenation_enabled=False,
    )
    count = local_line_count(text, str(path), style, width_px, dpi=dpi, face_index=face_index)
    height = predict_min_height(
        postscript_name, font_size, leading, count, coefficients,
        vertical_scale=vertical_scale, faux_bold=faux_bold, faux_italic=faux_italic,
        baseline_shift=baseline_shift,
        layer_stroke_px=layer_stroke_px,
        dpi=dpi,
    )
    return WrappedFramePrediction(count, height)
