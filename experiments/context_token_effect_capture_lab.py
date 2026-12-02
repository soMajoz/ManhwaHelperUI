"""Isolated Photoshop capture for context-token tiles with exact stroke effect."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image


def capture_context_token_phase_grid(
    output_path: Path, font_name: str, font_size_pt: float, dpi: float, profile_name: str,
    samples: tuple[str, ...], *, phase_count: int, phase_start: int, phase_rows: int,
    tile_width: int, tile_height: int, anchor_x: float, anchor_y: float, stroke_px: float = 0.0,
) -> None:
    if not samples or min(phase_count, phase_rows, tile_width, tile_height) < 1 or stroke_px < 0:
        raise ValueError("invalid context token effect capture contract")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    width, height = tile_width * len(samples), tile_height * phase_rows
    output_js, font_js, samples_js = json.dumps(str(output_path.resolve()), ensure_ascii=False), json.dumps(font_name, ensure_ascii=False), json.dumps(list(samples), ensure_ascii=False)
    jsx = f"""(function(){{var r=app.preferences.rulerUnits,t=app.preferences.typeUnits,d=app.displayDialogs,doc=null,f='';function aa(n){{return n==='strong'?AntiAlias.STRONG:n==='sharp'?AntiAlias.SHARP:n==='crisp'?AntiAlias.CRISP:AntiAlias.SMOOTH;}}function sid(x){{return stringIDToTypeID(x);}}function stroke(layer,size){{if(!size)return;var q=new ActionDescriptor(),z=new ActionReference();z.putProperty(sid('property'),sid('layerEffects'));z.putEnumerated(sid('layer'),sid('ordinal'),sid('targetEnum'));q.putReference(sid('null'),z);var all=new ActionDescriptor(),c=new ActionDescriptor(),fx=new ActionDescriptor();all.putUnitDouble(sid('scale'),sid('percentUnit'),100);c.putDouble(sid('red'),0);c.putDouble(sid('green'),0);c.putDouble(sid('blue'),0);fx.putBoolean(sid('enabled'),true);fx.putBoolean(sid('present'),true);fx.putEnumerated(sid('style'),sid('frameStyle'),sid('outsetFrame'));fx.putEnumerated(sid('paintType'),sid('frameFill'),sid('solidColor'));fx.putUnitDouble(sid('size'),sid('pixelsUnit'),size);fx.putUnitDouble(sid('opacity'),sid('percentUnit'),100);fx.putObject(sid('color'),sid('RGBColor'),c);all.putObject(sid('frameFX'),sid('frameFX'),fx);q.putObject(sid('to'),sid('layerEffects'),all);executeAction(sid('set'),q,DialogModes.NO);}}
try{{app.displayDialogs=DialogModes.NO;app.preferences.rulerUnits=Units.PIXELS;app.preferences.typeUnits=TypeUnits.POINTS;doc=app.documents.add(new UnitValue({width},'px'),new UnitValue({height},'px'),{dpi},'MH_CONTEXT_TOKEN_EFFECT_GRID',NewDocumentMode.GRAYSCALE,DocumentFill.TRANSPARENT);var s={samples_js};for(var p=0;p<{phase_rows};p++)for(var i=0;i<s.length;i++){{var l=doc.artLayers.add();l.kind=LayerKind.TEXT;var x=l.textItem;x.kind=TextType.POINTTEXT;x.position=[new UnitValue(i*{tile_width}+{anchor_x}+({phase_start}+p)/{phase_count}.0,'px'),new UnitValue(p*{tile_height}+{anchor_y},'px')];x.contents=s[i];x.font={font_js};f=x.font;x.size=new UnitValue({font_size_pt},'pt');x.antiAliasMethod=aa('{profile_name}');stroke(l,{stroke_px});l.rasterize(RasterizeType.ENTIRELAYER);l.merge();}}var e=new ExportOptionsSaveForWeb();e.format=SaveDocumentType.PNG;e.PNG8=false;e.transparency=true;e.interlaced=false;doc.exportDocument(new File({output_js}),ExportType.SAVEFORWEB,e);return 'ok|font='+f;}}finally{{try{{if(doc)doc.close(SaveOptions.DONOTSAVECHANGES);}}catch(e){{}}app.preferences.rulerUnits=r;app.preferences.typeUnits=t;app.displayDialogs=d;}}}})();"""
    import win32com.client  # type: ignore
    result = str(win32com.client.Dispatch("Photoshop.Application").DoJavaScript(jsx) or "")
    if result != f"ok|font={font_name}":
        raise RuntimeError(f"Photoshop context-token effect capture failed: {result}")
    alpha = np.asarray(Image.open(output_path).convert("RGBA"))[:, :, 3]
    if alpha.shape != (height, width) or not np.any(alpha):
        raise RuntimeError("Photoshop context-token effect capture has invalid alpha")
