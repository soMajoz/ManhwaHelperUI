# -*- coding: utf-8 -*-
"""Offline Photoshop ground truth for the final paragraph Alt-drag frame."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable
from urllib.parse import unquote


@dataclass(frozen=True)
class AltFrameCase:
    case_id: str
    text: str
    font_name: str
    font_size: float
    leading: float
    width: float = 420.0
    height: float = 260.0
    dpi: float = 72.0
    horizontal_scale: float = 100.0
    vertical_scale: float = 100.0
    faux_bold: bool = False
    faux_italic: bool = False
    tracking: float = 0.0
    anti_alias: str = "crisp"
    baseline_shift: float = 0.0
    layer_stroke_px: float = 0.0
    shadow_distance_px: float = 0.0
    shadow_angle_deg: float = 120.0
    shadow_size_px: float = 0.0
    shadow_spread: float = 0.0
    shadow_opacity: float = 0.0
    glow_size_px: float = 0.0
    glow_spread: float = 0.0
    glow_opacity: float = 0.0


def build_jsx(cases: Iterable[AltFrameCase]) -> str:
    payload = json.dumps([asdict(case) for case in cases], ensure_ascii=False, separators=(",", ":"))
    return f"""(function(){{var ru=app.preferences.rulerUnits,tu=app.preferences.typeUnits,dd=app.displayDialogs,doc=null;
try{{app.displayDialogs=DialogModes.NO;app.preferences.rulerUnits=Units.PIXELS;app.preferences.typeUnits=TypeUnits.POINTS;var specs={payload},rows=[];doc=app.documents.add(new UnitValue(900,'px'),new UnitValue(500,'px'),specs[0].dpi,'MH_ALT_FRAME_PROBE',NewDocumentMode.GRAYSCALE,DocumentFill.TRANSPARENT);
function aa(n){{if(n==='smooth')return AntiAlias.SMOOTH;if(n==='sharp')return AntiAlias.SHARP;if(n==='strong')return AntiAlias.STRONG;return AntiAlias.CRISP;}}
function effects(s){{if(!(s.layer_stroke_px>0||s.shadow_opacity>0||s.glow_opacity>0))return;var sid=stringIDToTypeID,setd=new ActionDescriptor(),ref=new ActionReference();ref.putProperty(sid('property'),sid('layerEffects'));ref.putEnumerated(sid('layer'),sid('ordinal'),sid('targetEnum'));setd.putReference(sid('null'),ref);var fx=new ActionDescriptor();fx.putUnitDouble(sid('scale'),sid('percentUnit'),100);
if(s.layer_stroke_px>0){{var st=new ActionDescriptor();st.putBoolean(sid('enabled'),true);st.putBoolean(sid('present'),true);st.putEnumerated(sid('style'),sid('frameStyle'),sid('outsetFrame'));st.putEnumerated(sid('paintType'),sid('frameFill'),sid('solidColor'));st.putUnitDouble(sid('size'),sid('pixelsUnit'),s.layer_stroke_px);st.putUnitDouble(sid('opacity'),sid('percentUnit'),100);var c=new ActionDescriptor();c.putDouble(sid('red'),0);c.putDouble(sid('green'),0);c.putDouble(sid('blue'),0);st.putObject(sid('color'),sid('RGBColor'),c);fx.putObject(sid('frameFX'),sid('frameFX'),st);}}
if(s.shadow_opacity>0){{var ds=new ActionDescriptor();ds.putBoolean(sid('enabled'),true);ds.putBoolean(sid('present'),true);ds.putEnumerated(sid('mode'),sid('blendMode'),sid('multiply'));var dc=new ActionDescriptor();dc.putDouble(sid('red'),0);dc.putDouble(sid('green'),0);dc.putDouble(sid('blue'),0);ds.putObject(sid('color'),sid('RGBColor'),dc);ds.putUnitDouble(sid('opacity'),sid('percentUnit'),s.shadow_opacity*100);ds.putBoolean(sid('useGlobalAngle'),false);ds.putUnitDouble(sid('localLightingAngle'),sid('angleUnit'),s.shadow_angle_deg);ds.putUnitDouble(sid('distance'),sid('pixelsUnit'),s.shadow_distance_px);ds.putUnitDouble(sid('chokeMatte'),sid('pixelsUnit'),s.shadow_spread*s.shadow_size_px);ds.putUnitDouble(sid('blur'),sid('pixelsUnit'),s.shadow_size_px);ds.putBoolean(sid('layerConceals'),true);fx.putObject(sid('dropShadow'),sid('dropShadow'),ds);}}
if(s.glow_opacity>0){{var og=new ActionDescriptor();og.putBoolean(sid('enabled'),true);og.putBoolean(sid('present'),true);og.putEnumerated(sid('mode'),sid('blendMode'),sid('screen'));var gc=new ActionDescriptor();gc.putDouble(sid('red'),255);gc.putDouble(sid('green'),255);gc.putDouble(sid('blue'),255);og.putObject(sid('color'),sid('RGBColor'),gc);og.putUnitDouble(sid('opacity'),sid('percentUnit'),s.glow_opacity*100);og.putUnitDouble(sid('chokeMatte'),sid('pixelsUnit'),s.glow_spread*s.glow_size_px);og.putUnitDouble(sid('blur'),sid('pixelsUnit'),s.glow_size_px);fx.putObject(sid('outerGlow'),sid('outerGlow'),og);}}
setd.putObject(sid('to'),sid('layerEffects'),fx);executeAction(sid('set'),setd,DialogModes.NO);}}
function px(v){{return v.as('px');}}function make(s,h){{var l=doc.artLayers.add();l.kind=LayerKind.TEXT;var t=l.textItem;t.kind=TextType.PARAGRAPHTEXT;t.position=[new UnitValue(80,'px'),new UnitValue(80,'px')];t.width=new UnitValue(s.width,'px');t.height=new UnitValue(h,'px');t.contents=s.text;t.font=s.font_name;t.size=new UnitValue(s.font_size,'pt');t.useAutoLeading=false;t.leading=new UnitValue(s.leading,'pt');t.horizontalScale=s.horizontal_scale;t.verticalScale=s.vertical_scale;t.fauxBold=s.faux_bold;t.fauxItalic=s.faux_italic;t.tracking=s.tracking;t.baselineShift=new UnitValue(s.baseline_shift,'px');t.antiAliasMethod=aa(s.anti_alias);t.justification=Justification.CENTER;effects(s);return l;}}
function rb(l){{var d=l.duplicate();d.rasterize(RasterizeType.ENTIRELAYER);var b=d.bounds,a=[px(b[0]),px(b[1]),px(b[2]),px(b[3])];d.remove();return a;}}function same(a,b){{for(var i=0;i<4;i++)if(Math.abs(a[i]-b[i])>.25)return false;return true;}}
for(var i=0;i<specs.length;i++){{var s=specs[i],ref=make(s,s.height),refb=rb(ref);ref.remove();var lo=1,hi=s.height;for(var pass=0;pass<15;pass++){{var mid=(lo+hi)/2,l=make(s,mid),b=rb(l);l.remove();if(same(b,refb))hi=mid;else lo=mid;}}var minH=Math.ceil(hi*64)/64;var measured=make(s,minH),fb=rb(measured);measured.remove();rows.push(['id='+encodeURIComponent(s.case_id),'minH='+minH,'inkTop='+fb[1],'inkBottom='+fb[3],'bottomOvershoot='+(fb[3]-(80+minH))].join('|'));}}return rows.join('\\n');
}}finally{{try{{if(doc)doc.close(SaveOptions.DONOTSAVECHANGES);}}catch(e){{}}app.preferences.rulerUnits=ru;app.preferences.typeUnits=tu;app.displayDialogs=dd;}}}})();"""


def run(cases: list[AltFrameCase]) -> list[dict]:
    import win32com.client

    raw = str(win32com.client.Dispatch("Photoshop.Application").DoJavaScript(build_jsx(cases)) or "")
    rows = []
    for line in raw.splitlines():
        data = dict(part.split("=", 1) for part in line.split("|"))
        rows.append({key: (unquote(value) if key == "id" else float(value)) for key, value in data.items()})
    return rows


def default_cases() -> list[AltFrameCase]:
    texts = ["СТРОКА", "СТРОКА\rВТОРАЯ", "руки\rуходят вниз", "Длинная первая\rи короткая"]
    core = [
        AltFrameCase(f"{font}_{int(size)}_{index}", text, font, size, size * 1.2)
        for font in ("2v_CCWildWordsRoman", "ArialMT", "TimesNewRomanPSMT")
        for size in (18.0, 30.0, 42.0)
        for index, text in enumerate(texts)
    ]
    # For learning across font families, one single-line and one two-line case
    # are sufficient: earlier probes proved descender content does not change
    # the minimum frame, only the ink overhang beneath it.
    extended = [
        AltFrameCase(f"{font}_{int(size)}_{index}", texts[index], font, size, size * 1.2)
        for font in ("ComicSansMS", "Impact", "Verdana", "Calibri", "Georgia")
        for size in (18.0, 30.0, 42.0)
        for index in (0, 1)
    ]
    # A broad 30 pt holdout is cheaper to collect and is never used as a
    # substitute for the three-size calibration set above.
    holdout = [
        AltFrameCase(f"{font}_30_{index}", texts[index], font, 30.0, 36.0)
        for font in (
            "TrebuchetMS",
            "BookmanOldStyle",
            "CenturySchoolbook",
            "PalatinoLinotype-Roman",
            "Tahoma",
            "SegoeUI",
            "CourierNewPSMT",
            "Cambria",
        )
        for index in (0, 1)
    ]
    return core + extended + holdout


def collect_resumable(cases: list[AltFrameCase], output: Path, batch_size: int = 1) -> list[dict]:
    rows = json.loads(output.read_text(encoding="utf-8")) if output.exists() else []
    done = {row["id"] for row in rows}
    for start in range(0, len(cases), batch_size):
        batch = [case for case in cases[start : start + batch_size] if case.case_id not in done]
        if not batch:
            continue
        fresh = run(batch)
        rows.extend(fresh)
        done.update(row["id"] for row in fresh)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"persisted {len(rows)}/{len(cases)}", flush=True)
    return rows


if __name__ == "__main__":
    collect_resumable(default_cases(), Path("tmp/alt_frame_probe/report.json"))
