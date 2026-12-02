"""Offline glyph-grid calibration for a full checksum-bound raster style.

This intentionally lives beside, rather than edits, the frozen base capture
lab.  A phase profile is only reusable when every Photoshop raster setting
that changes glyph pixels is represented in its calibration job and runtime
key.
"""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
from PIL import Image

from core.typesetting.layout import PlacedLine
from core.typesetting.shaper import AdvancedTextShaper
from core.typesetting.style import TypesetTextStyle
from experiments.cooltype_compat_lab import (
    GLYPH_GRID_TEXT, PHASE_COUNT, CoolTypeProfile, _apply_filter, _fit_phase,
    tiled_collision_probe_agreement,
)
from experiments.offline_photoshop_collision_engine import PhaseAwareOfflineGlyphRenderer


def capture_styled_glyph_phase_grid(
    output_path: Path, font_name: str, font_size_pt: float, dpi: float, profile_name: str = "smooth",
    *, horizontal_scale: float = 100.0, vertical_scale: float = 100.0,
    faux_bold: bool = False, faux_italic: bool = False, baseline_shift: float = 0.0,
    glyphs: str = GLYPH_GRID_TEXT, phase_count: int = PHASE_COUNT, phase_start: int = 0, phase_rows: int | None = None,
) -> None:
    """Capture a resumable glyph × phase grid with the exact styled face."""
    import win32com.client  # type: ignore

    if phase_count < 1 or not glyphs or len(set(glyphs)) != len(glyphs):
        raise ValueError("phase_count must be positive")
    phase_rows = phase_count if phase_rows is None else int(phase_rows)
    if phase_rows < 1 or phase_start < 0 or phase_start + phase_rows > phase_count:
        raise ValueError("phase range must fit within phase_count")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tile_w, tile_h, left, baseline = 80, 70, 20, 50
    width, height = tile_w * len(glyphs), tile_h * phase_rows
    payload = json.dumps({
        "font": font_name, "size": float(font_size_pt), "aa": profile_name,
        "horizontal_scale": float(horizontal_scale), "vertical_scale": float(vertical_scale),
        "faux_bold": bool(faux_bold), "faux_italic": bool(faux_italic), "baseline_shift": float(baseline_shift),
        "output": str(output_path.resolve()),
    }, ensure_ascii=False, separators=(",", ":"))
    glyphs_json = json.dumps(glyphs, ensure_ascii=False)
    jsx = f"""(function(){{var r=app.preferences.rulerUnits,t=app.preferences.typeUnits,d=app.displayDialogs,doc=null;
function aa(x){{return x==='sharp'?AntiAlias.SHARP:x==='crisp'?AntiAlias.CRISP:x==='strong'?AntiAlias.STRONG:AntiAlias.SMOOTH;}}
try{{app.displayDialogs=DialogModes.NO;app.preferences.rulerUnits=Units.PIXELS;app.preferences.typeUnits=TypeUnits.POINTS;var s={payload},g={glyphs_json},resolved='';doc=app.documents.add({width},{height},{float(dpi)},'MH_STYLED_GLYPH_PHASE',NewDocumentMode.GRAYSCALE,DocumentFill.TRANSPARENT);
for(var p=0;p<{phase_rows};p++)for(var i=0;i<g.length;i++){{var l=doc.artLayers.add();l.kind=LayerKind.TEXT;var x=l.textItem;x.kind=TextType.POINTTEXT;x.position=[i*{tile_w}+{left}+({phase_start}+p)/{phase_count}.0,p*{tile_h}+{baseline}];x.contents=g.charAt(i);x.font=s.font;if(!resolved)resolved=x.font;x.size=s.size;x.horizontalScale=s.horizontal_scale;x.verticalScale=s.vertical_scale;x.fauxBold=s.faux_bold;x.fauxItalic=s.faux_italic;x.baselineShift=new UnitValue(s.baseline_shift,'px');x.antiAliasMethod=aa(s.aa);l.rasterize(RasterizeType.ENTIRELAYER);l.merge();}}
var o=new ExportOptionsSaveForWeb();o.format=SaveDocumentType.PNG;o.PNG8=false;o.transparency=true;o.interlaced=false;doc.exportDocument(new File(s.output),ExportType.SAVEFORWEB,o);return resolved===s.font?'ok':'font='+resolved;
}}finally{{try{{if(doc)doc.close(SaveOptions.DONOTSAVECHANGES);}}catch(e){{}}app.preferences.rulerUnits=r;app.preferences.typeUnits=t;app.displayDialogs=d;}}}})();"""
    result = str(win32com.client.Dispatch("Photoshop.Application").DoJavaScript(jsx) or "")
    if result != "ok":
        raise RuntimeError(f"styled Photoshop phase capture failed: {result}")


def render_styled_local_glyph_phase_grid(
    font_path: str, font_size_pt: float, dpi: float, *, horizontal_scale: float = 100.0,
    vertical_scale: float = 100.0, faux_bold: bool = False, faux_italic: bool = False,
    baseline_shift: float = 0.0, glyphs: str = GLYPH_GRID_TEXT,
) -> np.ndarray:
    tile_w, tile_h, left, baseline = 80, 70, 20, 50
    if not glyphs or len(set(glyphs)) != len(glyphs):
        raise ValueError("glyph calibration requires a non-empty unique glyph string")
    canvas = np.zeros((tile_h * PHASE_COUNT, tile_w * len(glyphs)), dtype=np.uint8)
    style = TypesetTextStyle(
        font_path=font_path, font_size_pt=font_size_pt, horizontal_scale=horizontal_scale,
        vertical_scale=vertical_scale, faux_bold=faux_bold, faux_italic=faux_italic,
        baseline_shift_px=baseline_shift,
    )
    renderer = PhaseAwareOfflineGlyphRenderer(font_path, style, dpi=int(round(dpi)))
    try:
        for index, glyph in enumerate(glyphs):
            atoms, _, _, _ = AdvancedTextShaper(font_path, style, dpi=dpi).shape_to_atoms(glyph, calc_tight_bounds=True)
            for phase in range(PHASE_COUNT):
                line = PlacedLine(phase * tile_h + baseline, index * tile_w + left + phase / PHASE_COUNT, atoms, sum(atom.advance_px for atom in atoms))
                renderer.render_line_to_buffer(line, canvas, canvas.shape[1], canvas.shape[0], 0.0, 0.0)
    finally:
        renderer.close()
    return canvas


def fit_styled_glyph_grid_profile(
    reference_path: Path, font_name: str, font_path: str, font_size_pt: float, dpi: float,
    output_path: Path, profile_name: str = "smooth", *, horizontal_scale: float = 100.0,
    vertical_scale: float = 100.0, faux_bold: bool = False, faux_italic: bool = False,
    baseline_shift: float = 0.0, glyphs: str = GLYPH_GRID_TEXT,
) -> CoolTypeProfile:
    reference = np.asarray(Image.open(reference_path).convert("RGBA"))[:, :, 3]
    local = render_styled_local_glyph_phase_grid(
        font_path, font_size_pt, dpi, horizontal_scale=horizontal_scale, vertical_scale=vertical_scale,
        faux_bold=faux_bold, faux_italic=faux_italic, baseline_shift=baseline_shift, glyphs=glyphs,
    )
    if reference.shape != local.shape:
        raise RuntimeError(f"styled glyph grid shape mismatch: Photoshop={reference.shape}, local={local.shape}")
    tile_h = 70
    filters, matches, tests, exact, pixels = [], 0, 0, 0, 0
    for phase in range(PHASE_COUNT):
        y1, y2 = phase * tile_h, (phase + 1) * tile_h
        fitted = _fit_phase(reference[y1:y2], local[y1:y2], tile_width=80)
        filters.append(fitted)
        transformed = _apply_filter(local[y1:y2], fitted.gamma, fitted.gain, fitted.offset_x_px, fitted.offset_y_px, fitted.morphology_px)
        transformed[transformed < fitted.alpha_threshold] = 0
        exact += int(np.count_nonzero(transformed == reference[y1:y2])); pixels += transformed.size
        correct, total = tiled_collision_probe_agreement(reference[y1:y2] > 0, transformed > 0, 80)
        matches += correct; tests += total
    profile = CoolTypeProfile(
        2, profile_name, font_name, font_size_pt, dpi, PHASE_COUNT, tuple(filters),
        float(np.mean([item.binary_iou for item in filters])), matches / tests if tests else 0.0,
        exact / pixels if pixels else 0.0,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(asdict(profile), ensure_ascii=False, indent=2), encoding="utf-8")
    return profile
