# -*- coding: utf-8 -*-
"""Measure offline raster/collision parity against Photoshop laboratory PNGs.

Photoshop is used only by ``capture_photoshop_masks`` to produce disposable
reference images. The comparison and collision decisions are entirely local.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from core.typesetting.layout import PlacedLine
from core.typesetting.shaper import AdvancedTextShaper
from core.typesetting.style import TypesetTextStyle
from experiments.offline_photoshop_collision_engine import PhaseAwareOfflineGlyphRenderer, ProfiledPhaseAwareGlyphRenderer, SupersampledPhaseGlyphRenderer, HintedPhaseGlyphRenderer, fit_calibration
from utils.font_registry import get_font_path


@dataclass(frozen=True)
class ParityCase:
    case_id: str
    text: str
    font_name: str
    font_path: str
    size_pt: float
    dpi: float
    tracking: float = 0.0
    anti_alias: str = "smooth"
    faux_bold: bool = False
    faux_italic: bool = False
    horizontal_scale: float = 100.0
    vertical_scale: float = 100.0


def default_cases() -> list[ParityCase]:
    fonts = [("2v_CCWildWordsRoman", get_font_path("2v_CCWildWordsRoman")), ("ArialMT", get_font_path("ArialMT"))]
    texts = ["Проверка коллизии!", "Абракадабра, да?", "WWMW 123...", "Тихий ёж"]
    cases: list[ParityCase] = []
    for font_name, font_path in fonts:
        if not font_path:
            continue
        for size in (12.0, 18.0, 24.0, 30.0, 42.0):
            for index, text in enumerate(texts):
                cases.append(ParityCase(f"{font_name}_{int(size)}_{index}", text, font_name, font_path, size, 72.0))
    return cases


def typography_cases() -> list[ParityCase]:
    font_name = "2v_CCWildWordsRoman"
    font_path = get_font_path(font_name)
    base = {"font_name": font_name, "font_path": font_path, "size_pt": 30.0, "dpi": 72.0}
    text = "Кернинг AV Текст?!"
    return [
        ParityCase("typo_baseline", text, **base),
        ParityCase("typo_tracking_pos", text, tracking=80, **base),
        ParityCase("typo_tracking_neg", text, tracking=-40, **base),
        ParityCase("typo_faux_bold", text, faux_bold=True, **base),
        ParityCase("typo_faux_italic", text, faux_italic=True, **base),
        ParityCase("typo_scale_narrow", text, horizontal_scale=80, **base),
        ParityCase("typo_scale_wide", text, horizontal_scale=120, **base),
        ParityCase("typo_scale_vertical", text, vertical_scale=115, **base),
    ]


def capture_photoshop_masks(cases: list[ParityCase], output_dir: Path, width: int = 900, height: int = 260) -> None:
    """Capture reference masks in scratch documents; never opens user files."""
    import win32com.client  # type: ignore

    output_dir.mkdir(parents=True, exist_ok=True)
    specs = [{"id": c.case_id, "text": c.text, "font": c.font_name, "size": c.size_pt, "dpi": c.dpi, "tracking": c.tracking, "aa": c.anti_alias, "fauxBold": c.faux_bold, "fauxItalic": c.faux_italic, "horizontalScale": c.horizontal_scale, "verticalScale": c.vertical_scale, "path": str((output_dir / f"{c.case_id}.png").resolve())} for c in cases]
    payload = json.dumps(specs, ensure_ascii=False, separators=(",", ":"))
    jsx = f"""(function() {{
var oldRuler=app.preferences.rulerUnits, oldType=app.preferences.typeUnits, oldDialogs=app.displayDialogs;
var specs={payload};
try {{
 app.displayDialogs=DialogModes.NO; app.preferences.rulerUnits=Units.PIXELS; app.preferences.typeUnits=TypeUnits.POINTS;
 for(var i=0;i<specs.length;i++) {{
  var s=specs[i], d=null;
  try {{
   d=app.documents.add(new UnitValue({width},'px'),new UnitValue({height},'px'),s.dpi,'MH_PARITY_'+s.id,NewDocumentMode.GRAYSCALE,DocumentFill.TRANSPARENT);
   var l=d.artLayers.add(); l.kind=LayerKind.TEXT;
   var ti=l.textItem; ti.kind=TextType.POINTTEXT; ti.position=[new UnitValue(80,'px'),new UnitValue(150,'px')];
   ti.contents=s.text; ti.font=s.font; ti.size=new UnitValue(s.size,'pt'); ti.tracking=s.tracking;
   ti.fauxBold=s.fauxBold;ti.fauxItalic=s.fauxItalic;ti.horizontalScale=s.horizontalScale;ti.verticalScale=s.verticalScale;
   ti.antiAliasMethod=s.aa==='sharp'?AntiAlias.SHARP:(s.aa==='crisp'?AntiAlias.CRISP:(s.aa==='strong'?AntiAlias.STRONG:AntiAlias.SMOOTH));
   l.rasterize(RasterizeType.ENTIRELAYER);
   var opt=new ExportOptionsSaveForWeb(); opt.format=SaveDocumentType.PNG; opt.PNG8=false; opt.transparency=true; opt.interlaced=false;
   d.exportDocument(new File(s.path),ExportType.SAVEFORWEB,opt);
  }} finally {{ try {{if(d)d.close(SaveOptions.DONOTSAVECHANGES);}} catch(e) {{}} }}
 }}
 return 'ok='+specs.length;
}} finally {{app.preferences.rulerUnits=oldRuler;app.preferences.typeUnits=oldType;app.displayDialogs=oldDialogs;}}
}})();"""
    result = str(win32com.client.Dispatch("Photoshop.Application").DoJavaScript(jsx) or "")
    if result != f"ok={len(cases)}":
        raise RuntimeError(f"Photoshop capture failed: {result}")


def render_local_mask(case: ParityCase, width: int = 900, height: int = 260, phase_filters=None, supersample: int | None = None, hint_mode: str | None = None) -> np.ndarray:
    style = TypesetTextStyle(font_path=case.font_path, font_size_pt=case.size_pt, tracking=case.tracking, faux_bold=case.faux_bold, faux_italic=case.faux_italic, horizontal_scale=case.horizontal_scale, vertical_scale=case.vertical_scale)
    shaper = AdvancedTextShaper(case.font_path, style, dpi=case.dpi)
    atoms, _, _, _ = shaper.shape_to_atoms(case.text, calc_tight_bounds=True)
    line = PlacedLine(baseline_y=150.0, start_x=80.0, atoms=atoms, line_width_px=sum(atom.advance_px for atom in atoms))
    mask = np.zeros((height, width), dtype=np.uint8)
    if hint_mode:
        renderer = HintedPhaseGlyphRenderer(case.font_path, style, dpi=int(round(case.dpi)), hint_mode=hint_mode)
    elif supersample:
        renderer = SupersampledPhaseGlyphRenderer(case.font_path, style, dpi=int(round(case.dpi)), supersample=supersample)
    else:
        renderer_class = ProfiledPhaseAwareGlyphRenderer if phase_filters is not None else PhaseAwareOfflineGlyphRenderer
        renderer = renderer_class(case.font_path, style, dpi=int(round(case.dpi)), phase_filters=phase_filters) if phase_filters is not None else renderer_class(case.font_path, style, dpi=int(round(case.dpi)))
    try:
        renderer.render_line_to_buffer(line, mask, width, height, 0.0, 0.0)
    finally:
        renderer.close()
    return mask


def render_qt_mask(case: ParityCase, width: int = 900, height: int = 260) -> np.ndarray:
    """Windows Qt/DirectWrite candidate backend, kept isolated from the app."""
    from PyQt6.QtCore import QPointF
    from PyQt6.QtGui import QFont, QFontDatabase, QGuiApplication, QImage, QPainter, QColor

    app = QGuiApplication.instance() or QGuiApplication([])
    font_id = QFontDatabase.addApplicationFont(case.font_path)
    families = QFontDatabase.applicationFontFamilies(font_id)
    family = families[0] if families else case.font_name
    image = QImage(width, height, QImage.Format.Format_ARGB32)
    image.fill(0)
    image.setDotsPerMeterX(int(round(case.dpi / 0.0254)))
    image.setDotsPerMeterY(int(round(case.dpi / 0.0254)))
    painter = QPainter(image)
    painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
    font = QFont(family)
    font.setPointSizeF(case.size_pt)
    font.setHintingPreference(QFont.HintingPreference.PreferNoHinting)
    font.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, case.tracking / 1000.0 * case.size_pt * case.dpi / 72.0)
    font.setStretch(int(round(case.horizontal_scale)))
    font.setItalic(case.faux_italic)
    font.setBold(case.faux_bold)
    painter.setFont(font)
    painter.setPen(QColor(0, 0, 0, 255))
    painter.drawText(QPointF(80.0, 150.0), case.text)
    painter.end()
    ptr = image.bits(); ptr.setsize(image.sizeInBytes())
    rgba = np.frombuffer(ptr, dtype=np.uint8).reshape(height, image.bytesPerLine() // 4, 4)[:, :width]
    return rgba[:, :, 3].copy()


def analyze(cases: list[ParityCase], reference_dir: Path, output_json: Path, phase_filters=None, supersample: int | None = None, hint_mode: str | None = None, qt_backend: bool = False) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    calibration_rows: list[dict[str, Any]] = []
    raw_masks: list[tuple[ParityCase, np.ndarray, np.ndarray]] = []
    for case in cases:
        ps = np.asarray(Image.open(reference_dir / f"{case.case_id}.png").convert("RGBA"))[:, :, 3]
        local = render_qt_mask(case, width=ps.shape[1], height=ps.shape[0]) if qt_backend else render_local_mask(case, width=ps.shape[1], height=ps.shape[0], phase_filters=phase_filters, supersample=supersample, hint_mode=hint_mode)
        raw_masks.append((case, ps, local))
        ps_bounds, local_bounds = _bounds(ps), _bounds(local)
        if ps_bounds and local_bounds:
            calibration_rows.append({"local_bounds": local_bounds, "photoshop_bounds": ps_bounds})
        rows.append(_compare_case(case, ps, local, ps_bounds, local_bounds))
    profile = fit_calibration(calibration_rows)
    threshold_search = _search_thresholds(raw_masks)
    decision_total = sum(row["decision_tests"] for row in rows)
    decision_matches = sum(row["collision_decision_matches"] for row in rows)
    report = {
        "cases": len(rows),
        "mean_pixel_iou": float(np.mean([row["pixel_iou"] for row in rows])) if rows else 0.0,
        "min_pixel_iou": min((row["pixel_iou"] for row in rows), default=0.0),
        "collision_decision_agreement": decision_matches / decision_total if decision_total else 0.0,
        "decision_matches": decision_matches,
        "decision_tests": decision_total,
        "fitted_bounds_calibration": asdict(profile),
        "threshold_search": threshold_search,
        "rows": rows,
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def _search_thresholds(raw_masks: list[tuple[ParityCase, np.ndarray, np.ndarray]]) -> dict[str, Any]:
    best = {"mean_pixel_iou": -1.0}
    for ps_threshold in (1, 16, 32, 64, 96, 128, 160, 192):
        for local_threshold in (1, 16, 32, 64, 96, 128, 160, 192):
            ious: list[float] = []
            matches = tests = 0
            for _, ps, local in raw_masks:
                a, b = ps >= ps_threshold, local >= local_threshold
                union = int(np.count_nonzero(a | b))
                ious.append(int(np.count_nonzero(a & b)) / union if union else 1.0)
                bounds = _bounds(a)
                if bounds:
                    for side in range(4):
                        for delta in range(-4, 5):
                            rect = list(bounds); rect[side] += delta
                            matches += int(_outside_rect(a, rect) == _outside_rect(b, rect)); tests += 1
            candidate = {"photoshop_alpha_threshold": ps_threshold, "local_alpha_threshold": local_threshold, "mean_pixel_iou": float(np.mean(ious)), "collision_decision_agreement": matches / tests if tests else 0.0}
            if candidate["mean_pixel_iou"] > best["mean_pixel_iou"]:
                best = candidate
    return best


def _compare_case(case: ParityCase, ps: np.ndarray, local: np.ndarray, ps_bounds, local_bounds) -> dict[str, Any]:
    a, b = ps > 0, local > 0
    union = int(np.count_nonzero(a | b)); intersection = int(np.count_nonzero(a & b))
    matches = tests = 0
    if ps_bounds:
        left, top, right, bottom = ps_bounds
        for side in range(4):
            for delta in range(-4, 5):
                rect = [left, top, right, bottom]
                rect[side] += delta
                ps_collision = _outside_rect(a, rect)
                local_collision = _outside_rect(b, rect)
                matches += int(ps_collision == local_collision); tests += 1
    return {"id": case.case_id, "font": case.font_name, "size_pt": case.size_pt, "text": case.text, "photoshop_bounds": ps_bounds, "local_bounds": local_bounds, "bounds_delta": None if not ps_bounds or not local_bounds else [local_bounds[i] - ps_bounds[i] for i in range(4)], "pixel_iou": intersection / union if union else 1.0, "collision_decision_matches": matches, "decision_tests": tests}


def _outside_rect(mask: np.ndarray, rect: list[int]) -> bool:
    left, top, right, bottom = rect
    inside = np.zeros_like(mask, dtype=bool)
    inside[max(0, top):min(mask.shape[0], bottom), max(0, left):min(mask.shape[1], right)] = True
    return bool(np.any(mask & ~inside))


def _bounds(mask: np.ndarray) -> list[int] | None:
    ys, xs = np.nonzero(mask)
    return None if not len(xs) else [int(xs.min()), int(ys.min()), int(xs.max()+1), int(ys.max()+1)]


def main() -> int:
    root = Path("tmp/photoshop_collision_parity")
    cases = default_cases()
    capture_photoshop_masks(cases, root / "photoshop")
    report = analyze(cases, root / "photoshop", root / "report.json")
    print(json.dumps({key: value for key, value in report.items() if key != "rows"}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
