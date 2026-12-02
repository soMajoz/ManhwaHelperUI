# -*- coding: utf-8 -*-
"""Laboratory fitter for a fully local CoolType-compatible raster backend.

Photoshop is only an offline measurement instrument. Runtime artifacts are
plain JSON profiles and the local renderer never connects to Photoshop.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import cv2
from PIL import Image

from core.typesetting.layout import PlacedLine
from core.typesetting.shaper import AdvancedTextShaper
from core.typesetting.style import TypesetTextStyle
from experiments.offline_photoshop_collision_engine import PhaseAwareOfflineGlyphRenderer
from utils.font_registry import get_font_path


PHASE_COUNT = 64
PROFILE_NAMES = ("smooth", "sharp", "crisp", "strong")
CALIBRATION_TEXT = "Абракадабра?! MW 123"
GLYPH_GRID_TEXT = "АМИ?"
SPARSE_GLYPH_GRID_TEXT = "АМИ?ЖОШ1"
SPARSE_PHASES = tuple(range(0, 64, 4))


@dataclass(frozen=True)
class PhaseFilter:
    alpha_threshold: int
    gamma: float
    gain: float
    binary_iou: float
    exact_alpha_ratio: float
    offset_x_px: int = 0
    offset_y_px: int = 0
    morphology_px: int = 0


@dataclass(frozen=True)
class CoolTypeProfile:
    schema_version: int
    photoshop_profile: str
    font_name: str
    font_size_pt: float
    dpi: float
    phase_count: int
    phases: tuple[PhaseFilter, ...]
    mean_binary_iou: float
    collision_decision_agreement: float
    exact_alpha_ratio: float

    @property
    def integration_ready(self) -> bool:
        return self.mean_binary_iou == 1.0 and self.collision_decision_agreement == 1.0 and self.exact_alpha_ratio == 1.0


class CoolTypeParityGate:
    """Single integration gate used before the experimental backend can ship."""

    @staticmethod
    def require_ready(profiles: list[CoolTypeProfile]) -> None:
        missing = [profile.photoshop_profile for profile in profiles if not profile.integration_ready]
        if missing or set(PROFILE_NAMES) != {profile.photoshop_profile for profile in profiles}:
            raise RuntimeError("CoolType backend is not 1:1; blocked profiles: " + ", ".join(missing or ["missing profile"]))


def capture_phase_strips(output_dir: Path, font_name: str, font_size_pt: float, dpi: float) -> None:
    """Capture all 64 fractional phases for all Photoshop AA profiles."""
    import win32com.client  # type: ignore

    output_dir.mkdir(parents=True, exist_ok=True)
    width, row_height, baseline = 900, 70, 50
    height = row_height * PHASE_COUNT
    paths = {name: str((output_dir / f"{name}.png").resolve()) for name in PROFILE_NAMES}
    paths_js = json.dumps(paths, ensure_ascii=False, separators=(",", ":"))
    text_js = json.dumps(CALIBRATION_TEXT, ensure_ascii=False)
    font_js = json.dumps(font_name, ensure_ascii=False)
    jsx = f"""(function() {{
var oldRuler=app.preferences.rulerUnits,oldType=app.preferences.typeUnits,oldDialogs=app.displayDialogs;
var profiles=['smooth','sharp','crisp','strong'], paths={paths_js};
function aa(name) {{if(name==='sharp')return AntiAlias.SHARP;if(name==='crisp')return AntiAlias.CRISP;if(name==='strong')return AntiAlias.STRONG;return AntiAlias.SMOOTH;}}
try {{app.displayDialogs=DialogModes.NO;app.preferences.rulerUnits=Units.PIXELS;app.preferences.typeUnits=TypeUnits.POINTS;
 for(var p=0;p<profiles.length;p++){{var name=profiles[p],doc=null;try{{
  doc=app.documents.add(new UnitValue({width},'px'),new UnitValue({height},'px'),{dpi},'MH_COOLTYPE_'+name,NewDocumentMode.GRAYSCALE,DocumentFill.TRANSPARENT);
  for(var phase=0;phase<{PHASE_COUNT};phase++){{var layer=doc.artLayers.add();layer.kind=LayerKind.TEXT;var ti=layer.textItem;ti.kind=TextType.POINTTEXT;
   ti.position=[new UnitValue(40.0+phase/{PHASE_COUNT}.0,'px'),new UnitValue(phase*{row_height}+{baseline},'px')];ti.contents={text_js};ti.font={font_js};ti.size=new UnitValue({font_size_pt},'pt');ti.antiAliasMethod=aa(name);layer.rasterize(RasterizeType.ENTIRELAYER);
  }}
  var opt=new ExportOptionsSaveForWeb();opt.format=SaveDocumentType.PNG;opt.PNG8=false;opt.transparency=true;opt.interlaced=false;doc.exportDocument(new File(paths[name]),ExportType.SAVEFORWEB,opt);
 }}finally{{try{{if(doc)doc.close(SaveOptions.DONOTSAVECHANGES);}}catch(e){{}}}}}}
 return 'ok=4x64';
}}finally{{app.preferences.rulerUnits=oldRuler;app.preferences.typeUnits=oldType;app.displayDialogs=oldDialogs;}}
}})();"""
    result = str(win32com.client.Dispatch("Photoshop.Application").DoJavaScript(jsx) or "")
    if result != "ok=4x64":
        raise RuntimeError(f"Photoshop phase capture failed: {result}")


def capture_glyph_phase_grid(
    output_path: Path,
    font_name: str,
    font_size_pt: float,
    dpi: float,
    profile_name: str = "smooth",
    glyphs: str | None = None,
    phase_count: int = PHASE_COUNT,
    phase_start: int = 0,
    phase_rows: int | None = None,
) -> None:
    """Capture independent glyph × phase tiles for non-contextual fitting."""
    import win32com.client  # type: ignore

    output_path.parent.mkdir(parents=True, exist_ok=True)
    glyphs = GLYPH_GRID_TEXT if glyphs is None else glyphs
    if not glyphs or len(set(glyphs)) != len(glyphs):
        raise ValueError("glyph capture requires a non-empty string of unique characters")
    if phase_count < 1:
        raise ValueError("phase_count must be positive")
    phase_rows = phase_count if phase_rows is None else int(phase_rows)
    if phase_rows < 1 or phase_start < 0 or phase_start + phase_rows > phase_count:
        raise ValueError("phase range must fit within phase_count")
    tile_w, tile_h, left, baseline = 80, 70, 20, 50
    width, height = tile_w * len(glyphs), tile_h * phase_rows
    output_js = json.dumps(str(output_path.resolve()), ensure_ascii=False)
    font_js = json.dumps(font_name, ensure_ascii=False)
    glyphs_js = json.dumps(glyphs, ensure_ascii=False)
    jsx = f"""(function(){{var oldRuler=app.preferences.rulerUnits,oldType=app.preferences.typeUnits,oldDialogs=app.displayDialogs,doc=null,resolvedFont='';
function aa(name){{if(name==='sharp')return AntiAlias.SHARP;if(name==='crisp')return AntiAlias.CRISP;if(name==='strong')return AntiAlias.STRONG;return AntiAlias.SMOOTH;}}
try{{app.displayDialogs=DialogModes.NO;app.preferences.rulerUnits=Units.PIXELS;app.preferences.typeUnits=TypeUnits.POINTS;
doc=app.documents.add(new UnitValue({width},'px'),new UnitValue({height},'px'),{dpi},'MH_GLYPH_PHASE_GRID',NewDocumentMode.GRAYSCALE,DocumentFill.TRANSPARENT);var composite=doc.artLayers.add();composite.name='MH_ATLAS_COMPOSITE';
var glyphs={glyphs_js};for(var phase=0;phase<{phase_rows};phase++){{for(var g=0;g<glyphs.length;g++){{var layer=doc.artLayers.add();layer.kind=LayerKind.TEXT;var ti=layer.textItem;ti.kind=TextType.POINTTEXT;
ti.position=[new UnitValue(g*{tile_w}+{left}+({phase_start}+phase)/{phase_count}.0,'px'),new UnitValue(phase*{tile_h}+{baseline},'px')];ti.contents=glyphs.charAt(g);ti.font={font_js};if(!resolvedFont)resolvedFont=ti.font;ti.size=new UnitValue({font_size_pt},'pt');ti.antiAliasMethod=aa('{profile_name}');layer.rasterize(RasterizeType.ENTIRELAYER);layer.merge();}}}}
var opt=new ExportOptionsSaveForWeb();opt.format=SaveDocumentType.PNG;opt.PNG8=false;opt.transparency=true;opt.interlaced=false;doc.exportDocument(new File({output_js}),ExportType.SAVEFORWEB,opt);return 'ok={len(glyphs)}x{phase_rows}|font='+resolvedFont;
}}finally{{try{{if(doc)doc.close(SaveOptions.DONOTSAVECHANGES);}}catch(e){{}}app.preferences.rulerUnits=oldRuler;app.preferences.typeUnits=oldType;app.displayDialogs=oldDialogs;}}}})();"""
    result = str(win32com.client.Dispatch("Photoshop.Application").DoJavaScript(jsx) or "")
    if result != f"ok={len(glyphs)}x{phase_rows}|font={font_name}":
        raise RuntimeError(f"Photoshop glyph grid capture failed: {result}")
    try:
        alpha = np.asarray(Image.open(output_path).convert("RGBA"))[:, :, 3]
    except Exception as exc:
        raise RuntimeError("Photoshop glyph grid export is unreadable") from exc
    if alpha.shape != (height, width) or not np.any(alpha):
        raise RuntimeError(
            f"Photoshop glyph grid export is invalid: shape={alpha.shape}, expected={(height, width)}, ink={int(np.count_nonzero(alpha))}"
        )


def capture_context_token_phase_grid(
    output_path: Path,
    font_name: str,
    font_size_pt: float,
    dpi: float,
    profile_name: str,
    samples: tuple[str, ...],
    *,
    phase_count: int,
    phase_start: int = 0,
    phase_rows: int | None = None,
    tile_width: int = 160,
    tile_height: int = 70,
    anchor_x: float = 40.0,
    anchor_y: float = 50.0,
) -> None:
    """Capture full context-token samples on a fixed point-text anchor grid.

    Unlike the glyph grid, samples may repeat: ``AB`` can be a boundary token
    in two distinct contexts.  Their semantic identity stays in the caller's
    manifest; Photoshop captures only the measured sample raster.
    """
    import win32com.client  # type: ignore

    if not samples or any(not sample for sample in samples):
        raise ValueError("context token capture requires non-empty samples")
    if phase_count < 1:
        raise ValueError("context token phase count must be positive")
    phase_rows = phase_count if phase_rows is None else int(phase_rows)
    if phase_rows < 1 or phase_start < 0 or phase_start + phase_rows > phase_count:
        raise ValueError("context token phase range must fit within phase_count")
    if tile_width < 1 or tile_height < 1:
        raise ValueError("context token tiles must be positive")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    width, height = tile_width * len(samples), tile_height * phase_rows
    output_js = json.dumps(str(output_path.resolve()), ensure_ascii=False)
    font_js = json.dumps(font_name, ensure_ascii=False)
    samples_js = json.dumps(list(samples), ensure_ascii=False)
    jsx = f"""(function(){{var oldRuler=app.preferences.rulerUnits,oldType=app.preferences.typeUnits,oldDialogs=app.displayDialogs,doc=null,resolvedFont='';
function aa(name){{if(name==='sharp')return AntiAlias.SHARP;if(name==='crisp')return AntiAlias.CRISP;if(name==='strong')return AntiAlias.STRONG;return AntiAlias.SMOOTH;}}
try{{app.displayDialogs=DialogModes.NO;app.preferences.rulerUnits=Units.PIXELS;app.preferences.typeUnits=TypeUnits.POINTS;
doc=app.documents.add(new UnitValue({width},'px'),new UnitValue({height},'px'),{dpi},'MH_CONTEXT_TOKEN_GRID',NewDocumentMode.GRAYSCALE,DocumentFill.TRANSPARENT);var composite=doc.artLayers.add();composite.name='MH_CONTEXT_ATLAS_COMPOSITE';
var samples={samples_js};for(var phase=0;phase<{phase_rows};phase++){{for(var s=0;s<samples.length;s++){{var layer=doc.artLayers.add();layer.kind=LayerKind.TEXT;var ti=layer.textItem;ti.kind=TextType.POINTTEXT;
ti.position=[new UnitValue(s*{tile_width}+{anchor_x}+({phase_start}+phase)/{phase_count}.0,'px'),new UnitValue(phase*{tile_height}+{anchor_y},'px')];ti.contents=samples[s];ti.font={font_js};if(!resolvedFont)resolvedFont=ti.font;ti.size=new UnitValue({font_size_pt},'pt');ti.antiAliasMethod=aa('{profile_name}');layer.rasterize(RasterizeType.ENTIRELAYER);layer.merge();}}}}
var opt=new ExportOptionsSaveForWeb();opt.format=SaveDocumentType.PNG;opt.PNG8=false;opt.transparency=true;opt.interlaced=false;doc.exportDocument(new File({output_js}),ExportType.SAVEFORWEB,opt);return 'ok={len(samples)}x{phase_rows}|font='+resolvedFont;
}}finally{{try{{if(doc)doc.close(SaveOptions.DONOTSAVECHANGES);}}catch(e){{}}app.preferences.rulerUnits=oldRuler;app.preferences.typeUnits=oldType;app.displayDialogs=oldDialogs;}}}})();"""
    result = str(win32com.client.Dispatch("Photoshop.Application").DoJavaScript(jsx) or "")
    if result != f"ok={len(samples)}x{phase_rows}|font={font_name}":
        raise RuntimeError(f"Photoshop context token capture failed: {result}")
    try:
        alpha = np.asarray(Image.open(output_path).convert("RGBA"))[:, :, 3]
    except Exception as exc:
        raise RuntimeError("Photoshop context token export is unreadable") from exc
    if alpha.shape != (height, width):
        raise RuntimeError(
            f"Photoshop context token export is invalid: shape={alpha.shape}, expected={(height, width)}"
        )


def capture_point_text_reference(
    output_path: Path, text: str, font_name: str, font_size_pt: float, dpi: float, profile_name: str,
    *, width: int = 400, height: int = 260, anchor_x: float = 80.0, baseline_y: float = 150.0,
) -> None:
    """Capture one immutable point-text alpha reference in a disposable document."""
    import win32com.client  # type: ignore
    if not text or width < 1 or height < 1:
        raise ValueError("point-text reference requires non-empty text and canvas")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out, value, font = json.dumps(str(output_path.resolve())), json.dumps(text, ensure_ascii=False), json.dumps(font_name, ensure_ascii=False)
    jsx=f"""(function(){{var r=app.preferences.rulerUnits,t=app.preferences.typeUnits,d=app.displayDialogs,doc=null,f='';function aa(n){{return n==='strong'?AntiAlias.STRONG:n==='sharp'?AntiAlias.SHARP:n==='crisp'?AntiAlias.CRISP:AntiAlias.SMOOTH;}}try{{app.displayDialogs=DialogModes.NO;app.preferences.rulerUnits=Units.PIXELS;app.preferences.typeUnits=TypeUnits.POINTS;doc=app.documents.add(new UnitValue({width},'px'),new UnitValue({height},'px'),{dpi},'MH_POINT_TEXT_REFERENCE',NewDocumentMode.GRAYSCALE,DocumentFill.TRANSPARENT);var c=doc.artLayers.add();c.name='MH_REFERENCE_COMPOSITE';var l=doc.artLayers.add();l.kind=LayerKind.TEXT;var x=l.textItem;x.kind=TextType.POINTTEXT;x.position=[new UnitValue({anchor_x},'px'),new UnitValue({baseline_y},'px')];x.contents={value};x.font={font};f=x.font;x.size=new UnitValue({font_size_pt},'pt');x.antiAliasMethod=aa('{profile_name}');l.rasterize(RasterizeType.ENTIRELAYER);l.merge();var e=new ExportOptionsSaveForWeb();e.format=SaveDocumentType.PNG;e.PNG8=false;e.transparency=true;e.interlaced=false;doc.exportDocument(new File({out}),ExportType.SAVEFORWEB,e);return 'ok|font='+f;}}finally{{try{{if(doc)doc.close(SaveOptions.DONOTSAVECHANGES);}}catch(e){{}}app.preferences.rulerUnits=r;app.preferences.typeUnits=t;app.displayDialogs=d;}}}})();"""
    result = str(win32com.client.Dispatch("Photoshop.Application").DoJavaScript(jsx) or "")
    if result != f"ok|font={font_name}":
        raise RuntimeError(f"Photoshop point-text reference capture failed: {result}")
    try:
        alpha = np.asarray(Image.open(output_path).convert("RGBA"))[:, :, 3]
    except Exception as exc:
        raise RuntimeError("Photoshop point-text reference export is unreadable") from exc
    if alpha.shape != (height, width) or not np.any(alpha):
        raise RuntimeError("Photoshop point-text reference export has unexpected shape or no ink")


def capture_exact_document_run_phase(
    output_path: Path, text: str, font_name: str, font_size_pt: float, dpi: float, profile_name: str,
    *, width: int, height: int, anchor_x: int, baseline_y: int, phase: int, phase_count: int,
) -> None:
    """Capture one phase in its own full-size reference-equivalent document."""
    if phase_count < 1 or not 0 <= phase < phase_count:
        raise ValueError("exact document run phase must lie in its declared phase range")
    capture_point_text_reference(
        output_path, text, font_name, font_size_pt, dpi, profile_name,
        width=width, height=height, anchor_x=anchor_x + phase / phase_count, baseline_y=baseline_y,
    )


def capture_point_text_horizontal_phase_strip(
    output_path: Path, text: str, font_name: str, font_size_pt: float, dpi: float, profile_name: str,
    *, width: int, height: int, anchor_x: int, baseline_y: int, phase_count: int,
    phase_start: int = 0, strip_count: int | None = None,
) -> None:
    """Capture all horizontal phases while retaining the original document height.

    Each phase occupies an independent ``width``-pixel horizontal slot.  This
    must be empirically compared with single-document captures before a caller
    treats it as an exact source; it is not a replacement for per-phase files.
    """
    import win32com.client  # type: ignore
    strip_count = phase_count if strip_count is None else int(strip_count)
    if not text or min(width, height, phase_count, strip_count) < 1 or not 0 <= phase_start or phase_start + strip_count > phase_count or not 0 <= anchor_x < width or not 0 <= baseline_y < height:
        raise ValueError("horizontal phase strip requires non-empty valid document geometry")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out, value, font = json.dumps(str(output_path.resolve())), json.dumps(text, ensure_ascii=False), json.dumps(font_name, ensure_ascii=False)
    jsx=f"""(function(){{var r=app.preferences.rulerUnits,t=app.preferences.typeUnits,d=app.displayDialogs,doc=null,f='';function aa(n){{return n==='strong'?AntiAlias.STRONG:n==='sharp'?AntiAlias.SHARP:n==='crisp'?AntiAlias.CRISP:AntiAlias.SMOOTH;}}try{{app.displayDialogs=DialogModes.NO;app.preferences.rulerUnits=Units.PIXELS;app.preferences.typeUnits=TypeUnits.POINTS;doc=app.documents.add(new UnitValue({width*strip_count},'px'),new UnitValue({height},'px'),{dpi},'MH_HORIZONTAL_PHASE_STRIP',NewDocumentMode.GRAYSCALE,DocumentFill.TRANSPARENT);var c=doc.artLayers.add();c.name='MH_PHASE_STRIP_COMPOSITE';for(var p=0;p<{strip_count};p++){{var l=doc.artLayers.add();l.kind=LayerKind.TEXT;var x=l.textItem;x.kind=TextType.POINTTEXT;x.position=[new UnitValue(p*{width}+{anchor_x}+({phase_start}+p)/{phase_count}.0,'px'),new UnitValue({baseline_y},'px')];x.contents={value};x.font={font};f=x.font;x.size=new UnitValue({font_size_pt},'pt');x.antiAliasMethod=aa('{profile_name}');l.rasterize(RasterizeType.ENTIRELAYER);l.merge();}}var e=new ExportOptionsSaveForWeb();e.format=SaveDocumentType.PNG;e.PNG8=false;e.transparency=true;e.interlaced=false;doc.exportDocument(new File({out}),ExportType.SAVEFORWEB,e);return 'ok|font='+f;}}finally{{try{{if(doc)doc.close(SaveOptions.DONOTSAVECHANGES);}}catch(e){{}}app.preferences.rulerUnits=r;app.preferences.typeUnits=t;app.displayDialogs=d;}}}})();"""
    result = str(win32com.client.Dispatch("Photoshop.Application").DoJavaScript(jsx) or "")
    if result != f"ok|font={font_name}":
        raise RuntimeError(f"Photoshop horizontal phase strip capture failed: {result}")
    alpha = np.asarray(Image.open(output_path).convert("RGBA"))[:, :, 3]
    if alpha.shape != (height, width * strip_count) or not np.any(alpha):
        raise RuntimeError("Photoshop horizontal phase strip export is invalid")


def capture_selected_glyph_phases(
    output_path: Path, font_name: str, font_size_pt: float, dpi: float,
    *, glyphs: str, phases: tuple[int, ...], phase_denominator: int = 512,
    profile_name: str = "smooth",
) -> None:
    """Capture a compact diagnostic subset of an arbitrary horizontal phase grid."""
    import win32com.client  # type: ignore
    if not glyphs or len(set(glyphs)) != len(glyphs):
        raise ValueError("glyph capture requires unique glyphs")
    if not phases or any(not 0 <= phase < phase_denominator for phase in phases):
        raise ValueError("phases must be within the requested denominator")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tile_w, tile_h, left, baseline = 80, 70, 20, 50
    output_js=json.dumps(str(output_path.resolve()),ensure_ascii=False); glyphs_js=json.dumps(glyphs,ensure_ascii=False); phases_js=json.dumps(list(phases)); font_js=json.dumps(font_name,ensure_ascii=False)
    # Match the canonical 64-phase document geometry for low-phase diagnostics.
    # This avoids testing a different Photoshop document/raster context merely
    # because only a few rows are exported.
    canvas_h = tile_h * max(PHASE_COUNT, max(phases) + 1)
    jsx=f"""(function(){{var o=app.preferences.rulerUnits,t=app.preferences.typeUnits,d=app.displayDialogs,doc=null,resolvedFont='';function aa(n){{return n==='strong'?AntiAlias.STRONG:n==='sharp'?AntiAlias.SHARP:n==='crisp'?AntiAlias.CRISP:AntiAlias.SMOOTH;}}try{{app.displayDialogs=DialogModes.NO;app.preferences.rulerUnits=Units.PIXELS;app.preferences.typeUnits=TypeUnits.POINTS;doc=app.documents.add(new UnitValue({tile_w*len(glyphs)},'px'),new UnitValue({canvas_h},'px'),{dpi},'MH_PHASE_DIAGNOSTIC',NewDocumentMode.GRAYSCALE,DocumentFill.TRANSPARENT);var composite=doc.artLayers.add();composite.name='MH_ATLAS_COMPOSITE';var gs={glyphs_js},ps={phases_js};for(var r=0;r<ps.length;r++)for(var g=0;g<gs.length;g++){{var l=doc.artLayers.add();l.kind=LayerKind.TEXT;var x=l.textItem;x.kind=TextType.POINTTEXT;x.position=[new UnitValue(g*{tile_w}+{left}+ps[r]/{phase_denominator}.0,'px'),new UnitValue(ps[r]*{tile_h}+{baseline},'px')];x.contents=gs.charAt(g);x.font={font_js};if(!resolvedFont)resolvedFont=x.font;x.size=new UnitValue({font_size_pt},'pt');x.antiAliasMethod=aa('{profile_name}');l.rasterize(RasterizeType.ENTIRELAYER);l.merge();}}var e=new ExportOptionsSaveForWeb();e.format=SaveDocumentType.PNG;e.PNG8=false;e.transparency=true;e.interlaced=false;doc.exportDocument(new File({output_js}),ExportType.SAVEFORWEB,e);return resolvedFont==={font_js}?'ok':'font='+resolvedFont;}}finally{{try{{if(doc)doc.close(SaveOptions.DONOTSAVECHANGES);}}catch(e){{}}app.preferences.rulerUnits=o;app.preferences.typeUnits=t;app.displayDialogs=d;}}}})();"""
    if str(win32com.client.Dispatch("Photoshop.Application").DoJavaScript(jsx) or "") != "ok":
        raise RuntimeError("Photoshop selected-phase capture failed")


def capture_phase_range_chunks(
    root: Path, font_name: str, font_size_pt: float, dpi: float, profile_name: str,
    glyphs: str, *, phase_count: int = 512, phase_rows: int = PHASE_COUNT,
) -> tuple[tuple[int, Path], ...]:
    """Resumably capture canonical horizontal-phase ranges without tall documents."""
    if phase_count % phase_rows:
        raise ValueError("phase_count must divide into equal phase_rows chunks")
    root.mkdir(parents=True, exist_ok=True)
    paths = []
    for start in range(0, phase_count, phase_rows):
        path = root / f"phase_{start:04d}.png"
        valid = False
        if path.exists():
            try:
                valid = np.asarray(Image.open(path).convert("RGBA"))[:, :, 3].shape == (phase_rows * 70, len(glyphs) * 80)
            except Exception:
                valid = False
        if not valid:
            capture_glyph_phase_grid(path, font_name, font_size_pt, dpi, profile_name, glyphs=glyphs, phase_count=phase_count, phase_start=start, phase_rows=phase_rows)
        paths.append((start, path))
    return tuple(paths)


def capture_sparse_glyph_phase_grid(output_path: Path, font_name: str, font_size_pt: float = 30.0, dpi: float = 72.0, profile_name: str = "smooth") -> None:
    """Cheaper 8-glyph × 16-phase corpus expansion grid."""
    import win32com.client  # type: ignore

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tile_w, tile_h, left, baseline = 80, 70, 20, 50
    width, height = tile_w * len(SPARSE_GLYPH_GRID_TEXT), tile_h * len(SPARSE_PHASES)
    phases_js = json.dumps(list(SPARSE_PHASES)); glyphs_js = json.dumps(SPARSE_GLYPH_GRID_TEXT, ensure_ascii=False)
    jsx = f"""(function(){{var oru=app.preferences.rulerUnits,otu=app.preferences.typeUnits,od=app.displayDialogs,doc=null,resolvedFont='';
function aa(n){{if(n==='sharp')return AntiAlias.SHARP;if(n==='crisp')return AntiAlias.CRISP;if(n==='strong')return AntiAlias.STRONG;return AntiAlias.SMOOTH;}}
try{{app.displayDialogs=DialogModes.NO;app.preferences.rulerUnits=Units.PIXELS;app.preferences.typeUnits=TypeUnits.POINTS;doc=app.documents.add(new UnitValue({width},'px'),new UnitValue({height},'px'),{dpi},'MH_SPARSE_GLYPH_GRID',NewDocumentMode.GRAYSCALE,DocumentFill.TRANSPARENT);
var glyphs={glyphs_js},phases={phases_js};for(var row=0;row<phases.length;row++){{var phase=phases[row];for(var g=0;g<glyphs.length;g++){{var l=doc.artLayers.add();l.kind=LayerKind.TEXT;var ti=l.textItem;ti.kind=TextType.POINTTEXT;ti.position=[new UnitValue(g*{tile_w}+{left}+phase/64.0,'px'),new UnitValue(row*{tile_h}+{baseline},'px')];ti.contents=glyphs.charAt(g);ti.font={json.dumps(font_name, ensure_ascii=False)};if(!resolvedFont)resolvedFont=ti.font;ti.size=new UnitValue({font_size_pt},'pt');ti.antiAliasMethod=aa('{profile_name}');l.rasterize(RasterizeType.ENTIRELAYER);}}}}
var opt=new ExportOptionsSaveForWeb();opt.format=SaveDocumentType.PNG;opt.PNG8=false;opt.transparency=true;opt.interlaced=false;doc.exportDocument(new File({json.dumps(str(output_path.resolve()), ensure_ascii=False)}),ExportType.SAVEFORWEB,opt);return 'ok=8x16|font='+resolvedFont;
}}finally{{try{{if(doc)doc.close(SaveOptions.DONOTSAVECHANGES);}}catch(e){{}}app.preferences.rulerUnits=oru;app.preferences.typeUnits=otu;app.displayDialogs=od;}}}})();"""
    result = str(win32com.client.Dispatch("Photoshop.Application").DoJavaScript(jsx) or "")
    if result != f"ok=8x16|font={font_name}": raise RuntimeError(f"Photoshop sparse grid failed: {result}")


def render_local_sparse_glyph_phase_grid(font_path: str, font_size_pt: float = 30.0, dpi: float = 72.0) -> np.ndarray:
    tile_w, tile_h, left, baseline = 80, 70, 20, 50
    canvas = np.zeros((tile_h*len(SPARSE_PHASES), tile_w*len(SPARSE_GLYPH_GRID_TEXT)), dtype=np.uint8)
    style=TypesetTextStyle(font_path=font_path,font_size_pt=font_size_pt);renderer=PhaseAwareOfflineGlyphRenderer(font_path,style,dpi=int(round(dpi)))
    try:
        for glyph_index,glyph_text in enumerate(SPARSE_GLYPH_GRID_TEXT):
            atoms,_,_,_=AdvancedTextShaper(font_path,style,dpi=dpi).shape_to_atoms(glyph_text,calc_tight_bounds=True)
            for row,phase in enumerate(SPARSE_PHASES):
                line=PlacedLine(row*tile_h+baseline,glyph_index*tile_w+left+phase/64.0,atoms,sum(atom.advance_px for atom in atoms));renderer.render_line_to_buffer(line,canvas,canvas.shape[1],canvas.shape[0],0,0)
    finally: renderer.close()
    return canvas


def render_local_glyph_phase_grid(font_path: str, font_size_pt: float, dpi: float) -> np.ndarray:
    tile_w, tile_h, left, baseline = 80, 70, 20, 50
    canvas = np.zeros((tile_h * PHASE_COUNT, tile_w * len(GLYPH_GRID_TEXT)), dtype=np.uint8)
    style = TypesetTextStyle(font_path=font_path, font_size_pt=font_size_pt)
    renderer = PhaseAwareOfflineGlyphRenderer(font_path, style, dpi=int(round(dpi)))
    try:
        for glyph_index, glyph_text in enumerate(GLYPH_GRID_TEXT):
            shaper = AdvancedTextShaper(font_path, style, dpi=dpi)
            atoms, _, _, _ = shaper.shape_to_atoms(glyph_text, calc_tight_bounds=True)
            for phase in range(PHASE_COUNT):
                line = PlacedLine(phase * tile_h + baseline, glyph_index * tile_w + left + phase / PHASE_COUNT, atoms, sum(atom.advance_px for atom in atoms))
                renderer.render_line_to_buffer(line, canvas, canvas.shape[1], canvas.shape[0], 0.0, 0.0)
    finally:
        renderer.close()
    return canvas


def fit_glyph_grid_profile(reference_path: Path, font_name: str, font_path: str, font_size_pt: float, dpi: float, output_path: Path, profile_name: str = "smooth") -> CoolTypeProfile:
    reference = np.asarray(Image.open(reference_path).convert("RGBA"))[:, :, 3]
    local = render_local_glyph_phase_grid(font_path, font_size_pt, dpi)
    tile_h = 70
    filters: list[PhaseFilter] = []
    matches = tests = exact = pixels = 0
    for phase in range(PHASE_COUNT):
        y1, y2 = phase * tile_h, (phase + 1) * tile_h
        fitted = _fit_phase(reference[y1:y2], local[y1:y2], tile_width=80)
        filters.append(fitted)
        transformed = _apply_filter(local[y1:y2], fitted.gamma, fitted.gain, fitted.offset_x_px, fitted.offset_y_px, fitted.morphology_px)
        transformed[transformed < fitted.alpha_threshold] = 0
        exact += int(np.count_nonzero(transformed == reference[y1:y2])); pixels += transformed.size
        m, t = tiled_collision_probe_agreement(reference[y1:y2] > 0, transformed > 0, 80); matches += m; tests += t
    profile = CoolTypeProfile(2, profile_name, font_name, font_size_pt, dpi, PHASE_COUNT, tuple(filters), float(np.mean([item.binary_iou for item in filters])), matches/tests if tests else 0.0, exact/pixels if pixels else 0.0)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(asdict(profile), ensure_ascii=False, indent=2), encoding="utf-8")
    return profile


def fit_multi_font_glyph_grid_profile(samples: list[tuple[Path, str]], font_size_pt: float, dpi: float, output_path: Path, profile_name: str = "smooth") -> CoolTypeProfile:
    """Fit one font-agnostic phase model from multiple font families."""
    references = [np.asarray(Image.open(path).convert("RGBA"))[:, :, 3] for path, _ in samples]
    locals_ = [render_local_glyph_phase_grid(font_path, font_size_pt, dpi) for _, font_path in samples]
    tile_h = 70
    filters: list[PhaseFilter] = []
    matches = tests = exact = pixels = 0
    for phase in range(PHASE_COUNT):
        y1, y2 = phase * tile_h, (phase + 1) * tile_h
        reference = np.concatenate([mask[y1:y2] for mask in references], axis=1)
        local = np.concatenate([mask[y1:y2] for mask in locals_], axis=1)
        fitted = _fit_phase(reference, local, tile_width=80)
        filters.append(fitted)
        transformed = _apply_filter(local, fitted.gamma, fitted.gain, fitted.offset_x_px, fitted.offset_y_px, fitted.morphology_px)
        transformed[transformed < fitted.alpha_threshold] = 0
        exact += int(np.count_nonzero(transformed == reference)); pixels += transformed.size
        m, t = tiled_collision_probe_agreement(reference > 0, transformed > 0, 80); matches += m; tests += t
    profile = CoolTypeProfile(3, profile_name, "__generic__", font_size_pt, dpi, PHASE_COUNT, tuple(filters), float(np.mean([item.binary_iou for item in filters])), matches/tests if tests else 0.0, exact/pixels if pixels else 0.0)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(asdict(profile), ensure_ascii=False, indent=2), encoding="utf-8")
    return profile


def render_local_phase_strip(font_path: str, font_size_pt: float, dpi: float) -> np.ndarray:
    width, row_height, baseline = 900, 70, 50
    canvas = np.zeros((row_height * PHASE_COUNT, width), dtype=np.uint8)
    style = TypesetTextStyle(font_path=font_path, font_size_pt=font_size_pt)
    shaper = AdvancedTextShaper(font_path, style, dpi=dpi)
    atoms, _, _, _ = shaper.shape_to_atoms(CALIBRATION_TEXT, calc_tight_bounds=True)
    renderer = PhaseAwareOfflineGlyphRenderer(font_path, style, dpi=int(round(dpi)))
    try:
        for phase in range(PHASE_COUNT):
            line = PlacedLine(phase * row_height + baseline, 40.0 + phase / PHASE_COUNT, atoms, sum(atom.advance_px for atom in atoms))
            renderer.render_line_to_buffer(line, canvas, width, canvas.shape[0], 0.0, 0.0)
    finally:
        renderer.close()
    return canvas


def fit_profiles(reference_dir: Path, font_name: str, font_path: str, font_size_pt: float, dpi: float, output_dir: Path) -> list[CoolTypeProfile]:
    local = render_local_phase_strip(font_path, font_size_pt, dpi)
    row_height = 70
    profiles: list[CoolTypeProfile] = []
    output_dir.mkdir(parents=True, exist_ok=True)
    for profile_name in PROFILE_NAMES:
        reference = np.asarray(Image.open(reference_dir / f"{profile_name}.png").convert("RGBA"))[:, :, 3]
        phase_filters: list[PhaseFilter] = []
        decision_matches = decision_tests = 0
        exact_total = pixel_total = 0
        for phase in range(PHASE_COUNT):
            y1, y2 = phase * row_height, (phase + 1) * row_height
            fitted = _fit_phase(reference[y1:y2], local[y1:y2])
            phase_filters.append(fitted)
            transformed = _apply_filter(local[y1:y2], fitted.gamma, fitted.gain, fitted.offset_x_px, fitted.offset_y_px, fitted.morphology_px)
            exact_total += int(np.count_nonzero(transformed == reference[y1:y2])); pixel_total += transformed.size
            matches, tests = _boundary_agreement(reference[y1:y2] > 0, transformed >= fitted.alpha_threshold)
            decision_matches += matches; decision_tests += tests
        profile = CoolTypeProfile(1, profile_name, font_name, font_size_pt, dpi, PHASE_COUNT, tuple(phase_filters), float(np.mean([item.binary_iou for item in phase_filters])), decision_matches / decision_tests if decision_tests else 0.0, exact_total / pixel_total if pixel_total else 0.0)
        profiles.append(profile)
        (output_dir / f"{profile_name}.json").write_text(json.dumps(asdict(profile), ensure_ascii=False, indent=2), encoding="utf-8")
    summary = {"profiles": [{"name": p.photoshop_profile, "mean_binary_iou": p.mean_binary_iou, "collision_decision_agreement": p.collision_decision_agreement, "exact_alpha_ratio": p.exact_alpha_ratio, "integration_ready": p.integration_ready} for p in profiles], "all_ready": all(p.integration_ready for p in profiles)}
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return profiles


def _fit_phase(reference: np.ndarray, local: np.ndarray, tile_width: int | None = None) -> PhaseFilter:
    best_gamma, best_gain, best_mae = 1.0, 1.0, float("inf")
    for gamma in np.linspace(0.55, 2.2, 34):
        powered = np.power(local.astype(np.float32) / 255.0, gamma)
        for gain in np.linspace(0.75, 1.25, 21):
            candidate = np.clip(np.rint(powered * 255.0 * gain), 0, 255).astype(np.uint8)
            mae = float(np.mean(np.abs(candidate.astype(np.int16) - reference.astype(np.int16))))
            if mae < best_mae:
                best_gamma, best_gain, best_mae = float(gamma), float(gain), mae
    base = _apply_filter(local, best_gamma, best_gain)
    best_threshold, best_iou, best_agreement = 1, -1.0, -1.0
    best_dx = best_dy = best_morph = 0
    reference_binary = reference > 0
    for morph in (-1, 0, 1):
        shaped = _morph(base, morph)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                transformed = _shift(shaped, dx, dy)
                for threshold in (1, 4, 8, 12, 16, 20, 24, 32, 40, 48, 56, 64):
                    candidate_binary = transformed >= threshold
                    score = _iou(reference_binary, candidate_binary)
                    if tile_width:
                        matches, tests = tiled_collision_probe_agreement(reference_binary, candidate_binary, tile_width)
                    else:
                        matches, tests = collision_probe_agreement(reference_binary, candidate_binary)
                    agreement = matches / tests if tests else 1.0
                    if (agreement, score, -abs(dx)-abs(dy)-abs(morph)) > (best_agreement, best_iou, -abs(best_dx)-abs(best_dy)-abs(best_morph)):
                        best_threshold, best_iou, best_agreement = threshold, score, agreement
                        best_dx, best_dy, best_morph = dx, dy, morph
    corrected = _apply_filter(local, best_gamma, best_gain, best_dx, best_dy, best_morph)
    return PhaseFilter(best_threshold, best_gamma, best_gain, best_iou, float(np.mean(corrected == reference)), best_dx, best_dy, best_morph)


def _apply_filter(mask: np.ndarray, gamma: float, gain: float, dx: int = 0, dy: int = 0, morphology: int = 0) -> np.ndarray:
    corrected = np.clip(np.rint(np.power(mask.astype(np.float32) / 255.0, gamma) * 255.0 * gain), 0, 255).astype(np.uint8)
    return _shift(_morph(corrected, morphology), dx, dy)


def _morph(mask: np.ndarray, amount: int) -> np.ndarray:
    if amount == 0:
        return mask
    kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    return cv2.dilate(mask, kernel) if amount > 0 else cv2.erode(mask, kernel)


def _shift(mask: np.ndarray, dx: int, dy: int) -> np.ndarray:
    matrix = np.asarray([[1.0, 0.0, float(dx)], [0.0, 1.0, float(dy)]], dtype=np.float32)
    return cv2.warpAffine(mask, matrix, (mask.shape[1], mask.shape[0]), flags=cv2.INTER_NEAREST, borderValue=0)


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    union = int(np.count_nonzero(a | b))
    return int(np.count_nonzero(a & b)) / union if union else 1.0


def _boundary_agreement(reference: np.ndarray, candidate: np.ndarray) -> tuple[int, int]:
    ys, xs = np.nonzero(reference)
    if not len(xs):
        return 0, 0
    bounds = [int(xs.min()), int(ys.min()), int(xs.max() + 1), int(ys.max() + 1)]
    matches = tests = 0
    for side in range(4):
        for delta in range(-3, 4):
            rect = list(bounds); rect[side] += delta
            matches += int(_outside(reference, rect) == _outside(candidate, rect)); tests += 1
    return matches, tests


def collision_probe_agreement(reference: np.ndarray, candidate: np.ndarray) -> tuple[int, int]:
    """Shape-aware collision probes; resistant to empty-mask false success."""
    matches, tests = _boundary_agreement(reference, candidate)
    ys, xs = np.nonzero(reference)
    if not len(xs):
        return matches, tests
    yy, xx = np.indices(reference.shape)
    for angle in np.linspace(0.0, math.pi, 8, endpoint=False):
        projection = xx * math.cos(angle) + yy * math.sin(angle)
        ref_values = projection[reference]
        low, high = float(ref_values.min()), float(ref_values.max())
        for delta in (-3, -2, -1, 0, 1, 2, 3):
            allowed_low = projection >= (low + delta)
            allowed_high = projection <= (high - delta)
            for allowed in (allowed_low, allowed_high):
                ref_collision = bool(np.any(reference & ~allowed))
                candidate_collision = bool(np.any(candidate & ~allowed))
                matches += int(ref_collision == candidate_collision); tests += 1
    ref_u8 = reference.astype(np.uint8)
    for radius in (1, 2, 3):
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius*2+1, radius*2+1))
        allowed = cv2.erode(ref_u8, kernel) > 0
        matches += int(bool(np.any(reference & ~allowed)) == bool(np.any(candidate & ~allowed))); tests += 1
    # Exact Photoshop support is also a valid irregular containment boundary.
    matches += int(not bool(np.any(candidate & ~reference))); tests += 1
    return matches, tests


def tiled_collision_probe_agreement(reference: np.ndarray, candidate: np.ndarray, tile_width: int) -> tuple[int, int]:
    """Evaluate independent atlas glyphs instead of treating a row as one shape."""
    if tile_width <= 0 or reference.shape != candidate.shape:
        raise ValueError("tile_width must be positive and masks must have equal shapes")
    matches = tests = 0
    for x1 in range(0, reference.shape[1], tile_width):
        x2 = min(reference.shape[1], x1 + tile_width)
        m, t = collision_probe_agreement(reference[:, x1:x2], candidate[:, x1:x2])
        matches += m
        tests += t
    return matches, tests


def _outside(mask: np.ndarray, rect: list[int]) -> bool:
    left, top, right, bottom = rect
    inside = np.zeros_like(mask, dtype=bool)
    inside[max(0, top):min(mask.shape[0], bottom), max(0, left):min(mask.shape[1], right)] = True
    return bool(np.any(mask & ~inside))


def main() -> int:
    root = Path("tmp/cooltype_compat_lab")
    font_name = "2v_CCWildWordsRoman"
    font_path = get_font_path(font_name)
    reference_dir = root / "photoshop"
    capture_phase_strips(reference_dir, font_name, 30.0, 72.0)
    profiles = fit_profiles(reference_dir, font_name, font_path, 30.0, 72.0, root / "profiles")
    print(json.dumps({p.photoshop_profile: {"iou": p.mean_binary_iou, "collision": p.collision_decision_agreement, "exact_alpha": p.exact_alpha_ratio, "ready": p.integration_ready} for p in profiles}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
