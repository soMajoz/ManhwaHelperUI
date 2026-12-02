"""Read-only GDI coverage probe for comparison with Photoshop Strong pixels.

GDI is measured as a possible local feature source, never assumed to be the
CoolType rasterizer.  The probe uses glyph indices so its shaping input is the
same one a future hybrid predictor would receive.
"""

from __future__ import annotations

import ctypes
import json
import os
from ctypes import wintypes
from pathlib import Path

import numpy as np
from fontTools.ttLib import TTFont
from PIL import Image

from experiments.cooltype_compat_lab import GLYPH_GRID_TEXT, collision_probe_agreement
from utils.font_registry import get_font_path


BI_RGB = 0
DIB_RGB_COLORS = 0
ETO_GLYPH_INDEX = 0x0010
TA_LEFT = 0
TA_BASELINE = 24
TRANSPARENT = 1
ANTIALIASED_QUALITY = 4
FR_PRIVATE = 0x10
WHITENESS = 0x00FF0062
GM_ADVANCED = 2


class BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [
        ("biSize", wintypes.DWORD), ("biWidth", wintypes.LONG), ("biHeight", wintypes.LONG),
        ("biPlanes", wintypes.WORD), ("biBitCount", wintypes.WORD), ("biCompression", wintypes.DWORD),
        ("biSizeImage", wintypes.DWORD), ("biXPelsPerMeter", wintypes.LONG), ("biYPelsPerMeter", wintypes.LONG),
        ("biClrUsed", wintypes.DWORD), ("biClrImportant", wintypes.DWORD),
    ]


class BITMAPINFO(ctypes.Structure):
    _fields_ = [("bmiHeader", BITMAPINFOHEADER), ("bmiColors", wintypes.DWORD * 3)]


class XFORM(ctypes.Structure):
    _fields_ = [
        ("eM11", ctypes.c_float), ("eM12", ctypes.c_float),
        ("eM21", ctypes.c_float), ("eM22", ctypes.c_float),
        ("eDx", ctypes.c_float), ("eDy", ctypes.c_float),
    ]


gdi32 = ctypes.WinDLL("gdi32", use_last_error=True)
user32 = ctypes.WinDLL("user32", use_last_error=True)
for fn, args, result in (
    (gdi32.CreateCompatibleDC, [wintypes.HDC], wintypes.HDC),
    (gdi32.CreateDIBSection, [wintypes.HDC, ctypes.POINTER(BITMAPINFO), wintypes.UINT, ctypes.POINTER(ctypes.c_void_p), wintypes.HANDLE, wintypes.DWORD], wintypes.HBITMAP),
    (gdi32.SelectObject, [wintypes.HDC, wintypes.HGDIOBJ], wintypes.HGDIOBJ),
    (gdi32.DeleteObject, [wintypes.HGDIOBJ], wintypes.BOOL),
    (gdi32.DeleteDC, [wintypes.HDC], wintypes.BOOL),
    (gdi32.CreateFontW, [wintypes.INT, wintypes.INT, wintypes.INT, wintypes.INT, wintypes.INT, wintypes.DWORD, wintypes.DWORD, wintypes.DWORD, wintypes.DWORD, wintypes.DWORD, wintypes.DWORD, wintypes.DWORD, wintypes.DWORD, wintypes.LPCWSTR], wintypes.HFONT),
    (gdi32.SetTextColor, [wintypes.HDC, wintypes.COLORREF], wintypes.COLORREF),
    (gdi32.SetBkMode, [wintypes.HDC, wintypes.INT], wintypes.INT),
    (gdi32.SetTextAlign, [wintypes.HDC, wintypes.UINT], wintypes.UINT),
    (gdi32.SetGraphicsMode, [wintypes.HDC, wintypes.INT], wintypes.INT),
    (gdi32.SetWorldTransform, [wintypes.HDC, ctypes.POINTER(XFORM)], wintypes.BOOL),
    (gdi32.ExtTextOutW, [wintypes.HDC, wintypes.INT, wintypes.INT, wintypes.UINT, ctypes.c_void_p, wintypes.LPCWSTR, wintypes.UINT, ctypes.c_void_p], wintypes.BOOL),
    (gdi32.PatBlt, [wintypes.HDC, wintypes.INT, wintypes.INT, wintypes.INT, wintypes.INT, wintypes.DWORD], wintypes.BOOL),
):
    fn.argtypes, fn.restype = args, result
gdi32.AddFontResourceExW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, ctypes.c_void_p]
gdi32.AddFontResourceExW.restype = wintypes.INT
gdi32.RemoveFontResourceExW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, ctypes.c_void_p]
gdi32.RemoveFontResourceExW.restype = wintypes.BOOL


def _family_name(font_path: str | Path) -> str:
    font = TTFont(font_path, lazy=True)
    try:
        return next(record.toUnicode() for record in font["name"].names if record.nameID == 1)
    finally:
        font.close()


def render_glyph(font_path: str | Path, glyph_id: int, *, width: int = 80, height: int = 70, x: int = 20, baseline: int = 50, size_px: int = 30, x_offset_px: float = 0.0) -> np.ndarray:
    """Render one glyph index with GDI grayscale AA and optional 1/64px shift."""
    if os.name != "nt" or not 0 <= glyph_id <= 0xFFFF:
        raise RuntimeError("GDI glyph probe requires a Windows BMP glyph index")
    path = str(Path(font_path).resolve())
    if not gdi32.AddFontResourceExW(path, FR_PRIVATE, None):
        raise RuntimeError("GDI could not load the requested private font")
    dc = bitmap = old_bitmap = font = old_font = None
    try:
        dc = gdi32.CreateCompatibleDC(None)
        info = BITMAPINFO(BITMAPINFOHEADER(ctypes.sizeof(BITMAPINFOHEADER), width, -height, 1, 32, BI_RGB, 0, 0, 0, 0, 0), (0, 0, 0))
        pixels = ctypes.c_void_p()
        bitmap = gdi32.CreateDIBSection(dc, ctypes.byref(info), DIB_RGB_COLORS, ctypes.byref(pixels), None, 0)
        old_bitmap = gdi32.SelectObject(dc, bitmap)
        font = gdi32.CreateFontW(-size_px, 0, 0, 0, 400, 0, 0, 0, 1, 0, 0, ANTIALIASED_QUALITY, 0, _family_name(path))
        old_font = gdi32.SelectObject(dc, font)
        gdi32.PatBlt(dc, 0, 0, width, height, WHITENESS)
        gdi32.SetTextColor(dc, 0)
        gdi32.SetBkMode(dc, TRANSPARENT)
        gdi32.SetTextAlign(dc, TA_LEFT | TA_BASELINE)
        if x_offset_px:
            if not gdi32.SetGraphicsMode(dc, GM_ADVANCED):
                raise RuntimeError("GDI could not enable advanced graphics mode")
            transform = XFORM(1.0, 0.0, 0.0, 1.0, float(x_offset_px), 0.0)
            if not gdi32.SetWorldTransform(dc, ctypes.byref(transform)):
                raise RuntimeError("GDI rejected the fractional world transform")
        value = (ctypes.c_wchar * 2)(chr(glyph_id), "\0")
        if not gdi32.ExtTextOutW(dc, x, baseline, ETO_GLYPH_INDEX, None, value, 1, None):
            raise RuntimeError("GDI ExtTextOutW failed")
        bgra = np.ctypeslib.as_array((ctypes.c_uint8 * (width * height * 4)).from_address(pixels.value)).reshape(height, width, 4)
        return 255 - bgra[:, :, 0].copy()
    finally:
        if old_font and font:
            gdi32.SelectObject(dc, old_font)
        if font:
            gdi32.DeleteObject(font)
        if old_bitmap and bitmap:
            gdi32.SelectObject(dc, old_bitmap)
        if bitmap:
            gdi32.DeleteObject(bitmap)
        if dc:
            gdi32.DeleteDC(dc)
        gdi32.RemoveFontResourceExW(path, FR_PRIVATE, None)


def render_phase_zero_grid(font_path: str | Path) -> np.ndarray:
    import freetype

    face = freetype.Face(str(font_path)); face.set_char_size(30 * 64, 30 * 64, 72, 72)
    return np.concatenate([render_glyph(font_path, face.get_char_index(ord(char))) for char in GLYPH_GRID_TEXT], axis=1)


def render_phase_grid(font_path: str | Path, *, phase_count: int = 64) -> np.ndarray:
    """Render a fixed 1/64px phase grid through GDI world transforms only."""
    if phase_count < 1:
        raise ValueError("phase grid requires a positive phase count")
    import freetype

    face = freetype.Face(str(font_path))
    canvas = np.zeros((70 * phase_count, 80 * len(GLYPH_GRID_TEXT)), dtype=np.uint8)
    for phase in range(phase_count):
        for index, char in enumerate(GLYPH_GRID_TEXT):
            tile = render_glyph(font_path, face.get_char_index(ord(char)), x_offset_px=phase / phase_count)
            canvas[phase * 70:(phase + 1) * 70, index * 80:(index + 1) * 80] = tile
    return canvas


def unique_phase_tiles(grid: np.ndarray, *, phase_count: int = 64) -> dict[str, int]:
    """Count distinct raster outcomes per glyph; fewer than phases is coarse."""
    expected = (70 * phase_count, 80 * len(GLYPH_GRID_TEXT))
    if grid.shape != expected:
        raise ValueError(f"GDI phase grid must have shape {expected}")
    counts = {}
    for index, char in enumerate(GLYPH_GRID_TEXT):
        tiles = {
            grid[phase * 70:(phase + 1) * 70, index * 80:(index + 1) * 80].tobytes()
            for phase in range(phase_count)
        }
        counts[char] = len(tiles)
    return counts


def evaluate_font(root: Path, font_name: str, slug: str) -> dict:
    reference = np.asarray(Image.open(root / f"photoshop_{slug}_strong.png").convert("RGBA"))[:, :, 3][:70]
    candidate = render_phase_zero_grid(get_font_path(font_name))
    matches, tests = collision_probe_agreement(reference > 0, candidate > 0)
    return {"collision_agreement": matches / tests, "probe_mismatches": tests - matches, "alpha_nonzero": int(np.count_nonzero(candidate))}


def evaluate_phase_grid(root: Path, font_name: str, slug: str) -> dict:
    """Reject GDI as a 1/64px source when it collapses phase states."""
    reference = np.asarray(Image.open(root / f"photoshop_{slug}_strong.png").convert("RGBA"))[:, :, 3]
    candidate = render_phase_grid(get_font_path(font_name))
    matches, tests = collision_probe_agreement(reference > 0, candidate > 0)
    unique = unique_phase_tiles(candidate)
    return {
        "phase_count": 64,
        "collision_agreement": matches / tests,
        "probe_mismatches": tests - matches,
        "unique_gdi_tiles_per_glyph": unique,
        "decision": "rejected_insufficient_phase_resolution" if any(count < 64 for count in unique.values()) else "requires_independent_holdout",
    }


def main() -> int:
    root = Path("tmp/cooltype_glyph_grid")
    report = {
        "schema": "cooltype-gdi-glyph-coverage-probe-v2",
        "phase_zero_orientation": {name: evaluate_font(root, name, slug) for name, slug in (("ArialMT", "arial"), ("Georgia", "georgia"), ("Verdana", "verdana"))},
        "arial_64_phase": evaluate_phase_grid(root, "ArialMT", "arial"),
        "runtime_action": "none; GDI is an experimental local source, not a CoolType ABI or fallback",
    }
    (root / "gdi_glyph_coverage_probe.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
