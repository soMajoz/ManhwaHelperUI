# core/typesetting/renderer.py
"""
GlyphRenderer: Renders shaped glyphs onto a buffer using FreeType.
Applies matrix transformations (faux italic shear, H/V scale), faux bold
(FT_Outline_Embolden or stroke), and baseline shift.
"""
from __future__ import annotations

import math
from typing import List, Optional, Tuple, Any

try:
    import freetype
except ImportError:
    freetype = None

try:
    import numpy as np
except ImportError:
    np = None

from .style import TypesetTextStyle
from .shaper import Atom, GlyphInAtom
from .layout import PlacedLine


# FreeType uses 26.6 fixed-point for pixel positions; 1 unit = 1/64 pixel.
FT_FRAC = 64


def _make_shear_matrix(angle_rad: float) -> Tuple[Tuple[int, int], Tuple[int, int]]:
    """
    Faux italic: shear matrix so that x' = x + tan(angle)*y, y' = y.
    FreeType expects 16.16 fixed-point. So xx=1<<16, xy=tan(angle)<<16, yx=0, yy=1<<16.
    """
    shear = math.tan(angle_rad)
    one = 1 << 16
    xx = one
    xy = int(shear * one)
    yx = 0
    yy = one
    return ((xx, xy), (yx, yy))


def _make_scale_matrix(h_scale: float, v_scale: float) -> Tuple[Tuple[int, int], Tuple[int, int]]:
    """Horizontal and vertical scale in 16.16. Applied after load so we use set_char_size for size and scale here."""
    one = 1 << 16
    xx = int((h_scale / 100.0) * one)
    xy = 0
    yx = 0
    yy = int((v_scale / 100.0) * one)
    return ((xx, xy), (yx, yy))


class GlyphRenderer:
    """
    Renders placed lines (lists of atoms with glyphs) onto a pixel buffer.
    Uses FreeType for glyph load and rasterize; applies style transforms.
    """

    def __init__(self, font_path: str, style: TypesetTextStyle, dpi: float = 96.0):
        if freetype is None:
            raise RuntimeError("freetype-py is required: pip install freetype-py")
        self.font_path = font_path
        self.style = style
        self.dpi = dpi
        self._face: Optional[Any] = None

    def _ensure_face(self) -> Any:
        if self._face is None:
            self._face = freetype.Face(self.font_path)
            # Set character size in 26.6 fractional points (pt * 64)
            size_26_6 = int(self.style.font_size_pt * 64)
            self._face.set_char_size(size_26_6, size_26_6, self.dpi, self.dpi)
        return self._face

    def _set_transform(self, face: Any) -> None:
        """Apply combined transform: H scale, V scale, then faux italic shear."""
        # Order: scale then shear. M = Shear * Scale (apply to glyph: p' = M * p)
        h = self.style.horizontal_scale / 100.0
        v = self.style.vertical_scale / 100.0
        one = 1 << 16
        scale = ((int(h * one), 0), (0, int(v * one)))
        delta = (0, 0)
        if self.style.faux_italic:
            # Shear ~12–15° typical for italic
            shear_angle_rad = math.radians(12)
            shear = _make_shear_matrix(shear_angle_rad)
            # Combined: shear * scale. (sxx, sxy; syx, syy) * (h,0; 0,v) = (sxx*h, sxy*v; syx*h, syy*v)
            (sxx, sxy), (syx, syy) = shear
            xx = (sxx * int(h * one)) >> 16
            xy = (sxy * int(v * one)) >> 16
            yx = (syx * int(h * one)) >> 16
            yy = (syy * int(v * one)) >> 16
            scale = ((xx, xy), (yx, yy))
        face.set_transform(scale, delta)

    def _load_glyph_with_style(self, face: Any, glyph_id: int) -> None:
        """Load glyph; apply faux bold via outline embolden if requested."""
        # FT_LOAD_DEFAULT = 0, FT_LOAD_RENDER = 4 (render to bitmap)
        flags = freetype.FT_LOAD_DEFAULT | freetype.FT_LOAD_TARGET_NORMAL
        face.load_glyph(glyph_id, flags)
        if self.style.faux_bold and face.glyph.format == freetype.FT_GLYPH_FORMAT_OUTLINE:
            # FT_Outline_Embolden: strength in 26.6 format; positive = expand
            strength = int(face.units_per_EM * 0.04 * 64)  # ~4% of em
            try:
                freetype.FT_Outline_Embolden(face.glyph.outline, strength)
            except AttributeError:
                # Some freetype-py builds may not expose FT_Outline_Embolden; skip
                pass
        # Render to bitmap
        face.glyph.render(freetype.FT_RENDER_MODE_NORMAL)

    def render_line_to_buffer(
        self,
        line: PlacedLine,
        buffer: Any,
        buffer_width: int,
        buffer_height: int,
        origin_x: float,
        origin_y: float,
        color_rgba: Tuple[int, int, int, int] = (0, 0, 0, 255),
    ) -> None:
        """
        Draw one placed line onto the buffer (numpy uint8 array, shape (H, W) or (H, W, 4)).
        origin_x/origin_y = top-left of the typeset block in buffer coords.
        Baseline for the line is at (origin_y + line.baseline_y); pen x starts at (origin_x + line.start_x).
        """
        face = self._ensure_face()
        self._set_transform(face)
        baseline_y = line.baseline_y
        pen_x = origin_x + line.start_x
        pen_y = origin_y + baseline_y
        baseline_shift = self.style.baseline_shift_px

        for atom in line.atoms:
            for g in atom.glyphs:
                self._load_glyph_with_style(face, g.glyph_id)
                slot = face.glyph
                bitmap = slot.bitmap
                if bitmap.width == 0 or bitmap.rows == 0:
                    pen_x += g.x_advance
                    continue
                # Glyph origin in buffer: pen + offset, then baseline shift up (negative Y in screen)
                # FreeType: bitmap_left = pen-to-left; bitmap_top = baseline-to-top (Y up)
                x0 = int(pen_x + g.x_offset + slot.bitmap_left)
                y0 = int(pen_y - slot.bitmap_top + g.y_offset + baseline_shift)
                self._blit_glyph_bitmap(
                    bitmap, x0, y0, buffer, buffer_width, buffer_height, color_rgba
                )
                pen_x += g.x_advance

    def _blit_glyph_bitmap(
        self,
        bitmap: Any,
        x0: int,
        y0: int,
        buffer: Any,
        buf_w: int,
        buf_h: int,
        color_rgba: Tuple[int, int, int, int],
    ) -> None:
        """Copy FreeType glyph bitmap into buffer at (x0, y0); grayscale or RGBA."""
        w, h = bitmap.width, bitmap.rows
        if w <= 0 or h <= 0:
            return
        # Clip to buffer
        x1 = max(0, x0)
        y1 = max(0, y0)
        x2 = min(buf_w, x0 + w)
        y2 = min(buf_h, y0 + h)
        if x1 >= x2 or y1 >= y2:
            return
        src_x0 = x1 - x0
        src_y0 = y1 - y0
        src_w = x2 - x1
        src_h = y2 - y1
        if buffer.ndim == 2:
            for dy in range(src_h):
                for dx in range(src_w):
                    sy, sx = src_y0 + dy, src_x0 + dx
                    val = bitmap.buffer[sy * bitmap.pitch + sx]
                    by, bx = y1 + dy, x1 + dx
                    if val > 0:
                        buffer[by, bx] = min(255, buffer[by, bx] + val)
        else:
            r, g, b, a = color_rgba
            for dy in range(src_h):
                for dx in range(src_w):
                    sy, sx = src_y0 + dy, src_x0 + dx
                    val = bitmap.buffer[sy * bitmap.pitch + sx]
                    by, bx = y1 + dy, x1 + dx
                    if val > 0 and buffer.shape[2] >= 4:
                        t = val / 255.0
                        buffer[by, bx, 0] = int(r * t + buffer[by, bx, 0] * (1 - t))
                        buffer[by, bx, 1] = int(g * t + buffer[by, bx, 1] * (1 - t))
                        buffer[by, bx, 2] = int(b * t + buffer[by, bx, 2] * (1 - t))
                        buffer[by, bx, 3] = min(255, buffer[by, bx, 3] + val)

    def close(self) -> None:
        if self._face is not None:
            try:
                self._face.close()
            except Exception:
                pass
            self._face = None
