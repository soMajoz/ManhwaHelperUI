# -*- coding: utf-8 -*-
"""Offline Photoshop Action Manager probe for mixed textStyleRange geometry."""
from __future__ import annotations

import json
from pathlib import Path
from urllib.parse import unquote

from experiments.local_cooltype_api import LocalCoolTypeEngine, MixedTextSpec, TextRunSpec

FIRST, SECOND = "БОЛЬШОЙ ", "маленький текст"
TEXT = FIRST + SECOND


def build_jsx(width: float, height: float = 320.0) -> str:
    text = json.dumps(TEXT, ensure_ascii=False)
    split = len(FIRST)
    return f"""(function(){{var doc=null,ru=app.preferences.rulerUnits,tu=app.preferences.typeUnits,sid=stringIDToTypeID;
try{{app.preferences.rulerUnits=Units.PIXELS;app.preferences.typeUnits=TypeUnits.POINTS;doc=app.documents.add(700,500,72,'MH_MIXED_STYLE',NewDocumentMode.GRAYSCALE,DocumentFill.TRANSPARENT);
function px(v){{return v.as('px');}}function styles(l){{var ref=new ActionReference();ref.putIdentifier(sid('layer'),l.id);var ld=executeActionGet(ref),td=ld.getObjectValue(sid('textKey')),old=td.getList(sid('textStyleRange')),ranges=new ActionList();
function add(a,b,font,size,bold,italic){{var rr=new ActionDescriptor(),st=old.getObjectValue(0).getObjectValue(sid('textStyle'));st.putString(sid('fontPostScriptName'),font);st.putUnitDouble(sid('size'),sid('pixelsUnit'),size);st.putUnitDouble(sid('impliedFontSize'),sid('pixelsUnit'),size);st.putBoolean(sid('syntheticBold'),bold);st.putBoolean(sid('syntheticItalic'),italic);rr.putInteger(sid('from'),a);rr.putInteger(sid('to'),b);rr.putObject(sid('textStyle'),sid('textStyle'),st);ranges.putObject(sid('textStyleRange'),rr);}}
add(0,{split},'ArialMT',36,true,false);add({split},{len(TEXT)+1},'TimesNewRomanPSMT',20,false,true);td.putList(sid('textStyleRange'),ranges);var setd=new ActionDescriptor(),sr=new ActionReference();sr.putIdentifier(sid('layer'),l.id);setd.putReference(sid('null'),sr);setd.putObject(sid('to'),sid('textLayer'),td);executeAction(sid('set'),setd,DialogModes.NO);}}
function make(h){{var l=doc.artLayers.add();l.kind=LayerKind.TEXT;var t=l.textItem;t.kind=TextType.PARAGRAPHTEXT;t.position=[80,80];t.width=new UnitValue({width},'px');t.height=new UnitValue(h,'px');t.contents={text};t.font='ArialMT';t.size=36;t.useAutoLeading=false;t.leading=40;t.justification=Justification.CENTER;styles(l);return l;}}
function rb(l){{var d=l.duplicate();d.rasterize(RasterizeType.ENTIRELAYER);var b=d.bounds,a=[px(b[0]),px(b[1]),px(b[2]),px(b[3])];d.remove();return a;}}function same(a,b){{for(var i=0;i<4;i++)if(Math.abs(a[i]-b[i])>.25)return false;return true;}}
var ref=make({height}),target=rb(ref);ref.remove();var lo=1,hi={height};for(var p=0;p<15;p++){{var mid=(lo+hi)/2,l=make(mid),b=rb(l);l.remove();if(same(b,target))hi=mid;else lo=mid;}}var minH=Math.ceil(hi*64)/64,l=make(minH),b=rb(l);l.remove();return 'minH='+minH+'|left='+b[0]+'|top='+b[1]+'|right='+b[2]+'|bottom='+b[3];
}}finally{{if(doc)doc.close(SaveOptions.DONOTSAVECHANGES);app.preferences.rulerUnits=ru;app.preferences.typeUnits=tu;}}}})();"""


def capture(widths=(150.0, 240.0)) -> list[dict]:
    import win32com.client
    app = win32com.client.Dispatch("Photoshop.Application")
    rows=[]
    for width in widths:
        raw=str(app.DoJavaScript(build_jsx(width)))
        row={key:float(value) for key,value in (part.split("=",1) for part in raw.split("|"))}
        row["width"]=width;rows.append(row)
    return rows


def analyze(rows: list[dict], coefficients: list[float]) -> dict:
    engine=LocalCoolTypeEngine.from_reports();details=[]
    for row in rows:
        local=engine.evaluate_mixed(MixedTextSpec((TextRunSpec(FIRST,"ArialMT",36,faux_bold=True),TextRunSpec(SECOND,"TimesNewRomanPSMT",20,faux_italic=True)),row["width"],40))
        details.append({"width":row["width"],"photoshop_height":row["minH"],"local_height":local.frame_height,"height_error":abs(row["minH"]-local.frame_height),"local_lines":local.line_count})
    maximum=max(item["height_error"] for item in details)
    return {"passed":maximum<=1/16,"max_error_px":maximum,"details":details}


if __name__=="__main__":
    root=Path('tmp/alt_frame_probe');rows=capture();(root/'mixed_styles.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf8');coef=json.loads((root/'predictor.json').read_text(encoding='utf8'))['coefficients'];report=analyze(rows,coef);(root/'mixed_styles_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8');print(json.dumps(report,ensure_ascii=False,indent=2))
