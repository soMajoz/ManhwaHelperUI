"""Disposable Photoshop laboratory capture for full paragraph text phase strips.

The module is intentionally isolated from older capture helpers: changing this
experiment must not invalidate their checksum-frozen evidence routes.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image


def capture_paragraph_phase_strip(
    output_path: Path, *, text: str, font_name: str, font_size_pt: float,
    dpi: float, anti_alias: str, canvas_width: int, canvas_height: int,
    x: float, y: float, text_width: float, text_height: float, leading: float,
    justification: str, stroke_px: float, phase_count: int, phase_start: int,
    strip_count: int, auto_leading: bool = False,
) -> None:
    """Capture full-height paragraph-document slots for an exact phase range."""
    if (
        not text or min(canvas_width, canvas_height, text_width, text_height, phase_count, strip_count) <= 0
        or not 0 <= phase_start or phase_start + strip_count > phase_count
        or anti_alias not in {"sharp", "crisp", "strong", "smooth", "none"} or justification not in {"left", "center", "right"}
        or stroke_px < 0 or (not auto_leading and leading <= 0)
    ):
        raise ValueError("invalid exact paragraph phase capture contract")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out = json.dumps(str(output_path.resolve()), ensure_ascii=False)
    value, font = json.dumps(text, ensure_ascii=False), json.dumps(font_name, ensure_ascii=False)
    justification_js = {"left": "Justification.LEFT", "center": "Justification.CENTER", "right": "Justification.RIGHT"}[justification]
    leading_js = "t.useAutoLeading=true;" if auto_leading else f"t.useAutoLeading=false;t.leading=new UnitValue({leading},'pt');"
    jsx = f"""(function(){{var ru=app.preferences.rulerUnits,tu=app.preferences.typeUnits,dd=app.displayDialogs,doc=null,resolved='';
function sid(x){{return stringIDToTypeID(x);}} function stroke(layer,size){{if(!size)return;var d=new ActionDescriptor(),r=new ActionReference();r.putProperty(sid('property'),sid('layerEffects'));r.putEnumerated(sid('layer'),sid('ordinal'),sid('targetEnum'));d.putReference(sid('null'),r);var all=new ActionDescriptor(),c=new ActionDescriptor(),fx=new ActionDescriptor();all.putUnitDouble(sid('scale'),sid('percentUnit'),100);c.putDouble(sid('red'),0);c.putDouble(sid('green'),0);c.putDouble(sid('blue'),0);fx.putBoolean(sid('enabled'),true);fx.putBoolean(sid('present'),true);fx.putEnumerated(sid('style'),sid('frameStyle'),sid('outsetFrame'));fx.putEnumerated(sid('paintType'),sid('frameFill'),sid('solidColor'));fx.putUnitDouble(sid('size'),sid('pixelsUnit'),size);fx.putUnitDouble(sid('opacity'),sid('percentUnit'),100);fx.putObject(sid('color'),sid('RGBColor'),c);all.putObject(sid('frameFX'),sid('frameFX'),fx);d.putObject(sid('to'),sid('layerEffects'),all);executeAction(sid('set'),d,DialogModes.NO);}}
try{{app.displayDialogs=DialogModes.NO;app.preferences.rulerUnits=Units.PIXELS;app.preferences.typeUnits=TypeUnits.POINTS;doc=app.documents.add(new UnitValue({canvas_width * strip_count},'px'),new UnitValue({canvas_height},'px'),{dpi},'MH_PARAGRAPH_PHASE_STRIP',NewDocumentMode.GRAYSCALE,DocumentFill.TRANSPARENT);for(var p=0;p<{strip_count};p++){{var l=doc.artLayers.add();l.kind=LayerKind.TEXT;var t=l.textItem;t.kind=TextType.PARAGRAPHTEXT;t.position=[new UnitValue(p*{canvas_width}+{x}+({phase_start}+p)/{phase_count}.0,'px'),new UnitValue({y},'px')];t.width=new UnitValue({text_width},'px');t.height=new UnitValue({text_height},'px');t.contents={value};t.font={font};resolved=t.font;t.size=new UnitValue({font_size_pt},'pt');t.justification={justification_js};{leading_js}t.antiAliasMethod=AntiAlias.{anti_alias.upper()};stroke(l,{stroke_px});l.rasterize(RasterizeType.ENTIRELAYER);l.merge();}}var e=new ExportOptionsSaveForWeb();e.format=SaveDocumentType.PNG;e.PNG8=false;e.transparency=true;e.interlaced=false;doc.exportDocument(new File({out}),ExportType.SAVEFORWEB,e);return 'ok|font='+resolved;}}finally{{try{{if(doc)doc.close(SaveOptions.DONOTSAVECHANGES);}}catch(e){{}}app.preferences.rulerUnits=ru;app.preferences.typeUnits=tu;app.displayDialogs=dd;}}}})();"""
    import win32com.client  # type: ignore
    result = str(win32com.client.Dispatch("Photoshop.Application").DoJavaScript(jsx) or "")
    if result != f"ok|font={font_name}":
        raise RuntimeError(f"Photoshop paragraph phase capture failed: {result}")
    alpha = np.asarray(Image.open(output_path).convert("RGBA"))[:, :, 3]
    if alpha.shape != (canvas_height, canvas_width * strip_count) or not np.any(alpha):
        raise RuntimeError("Photoshop paragraph phase capture produced invalid alpha")
