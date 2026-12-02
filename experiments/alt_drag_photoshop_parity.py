"""One-case Photoshop check for the direct local Alt-drag predictor.

Photoshop is used here only as an offline measurement fixture.  The local
prediction itself is one evaluation of a checksum-bound profile and performs
no candidate-height probing.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from experiments.alt_drag_profile_collision import predict_alt_drag
from experiments.local_cooltype_api import LocalTextSpec
from experiments.preset_font_profile_catalog import engine_from_catalog
from experiments.photoshop_alt_frame_probe import AltFrameCase


CASE = AltFrameCase(
    case_id="2v_smooth_30_direct_alt_drag",
    text="A M ?",
    font_name="2v_CCWildWordsRoman",
    font_size=30.0,
    leading=36.0,
    width=420.0,
    height=260.0,
    anti_alias="smooth",
)


def _jsx(case: AltFrameCase, predicted_height: float, output: Path) -> str:
    # JSON is also a safe way to quote the two absolute Windows paths for JSX.
    payload = json.dumps({"case": case.__dict__, "predicted_height": predicted_height,
                          "output": output.as_posix()}, ensure_ascii=False, separators=(",", ":"))
    return f"""(function(){{var oldRU=app.preferences.rulerUnits,oldTU=app.preferences.typeUnits,oldDD=app.displayDialogs,doc=null;
try{{app.displayDialogs=DialogModes.NO;app.preferences.rulerUnits=Units.PIXELS;app.preferences.typeUnits=TypeUnits.POINTS;var p={payload},s=p.case;
function px(v){{return v.as('px');}} function aa(){{return AntiAlias.SMOOTH;}}
function make(h){{doc=app.documents.add(new UnitValue(900,'px'),new UnitValue(500,'px'),72,'MH_ALT_DRAG_PARITY',NewDocumentMode.GRAYSCALE,DocumentFill.TRANSPARENT);var l=doc.artLayers.add();l.kind=LayerKind.TEXT;var t=l.textItem;t.kind=TextType.PARAGRAPHTEXT;t.position=[new UnitValue(80,'px'),new UnitValue(80,'px')];t.width=new UnitValue(s.width,'px');t.height=new UnitValue(h,'px');t.contents=s.text;t.font=s.font_name;t.size=new UnitValue(s.font_size,'pt');t.useAutoLeading=false;t.leading=new UnitValue(s.leading,'pt');t.antiAliasMethod=aa();t.justification=Justification.CENTER;return l;}}
function bounds(l){{var d=l.duplicate();d.rasterize(RasterizeType.ENTIRELAYER);var b=d.bounds,a=[px(b[0]),px(b[1]),px(b[2]),px(b[3])];d.remove();return a;}}
function same(a,b){{for(var i=0;i<4;i++)if(Math.abs(a[i]-b[i])>.25)return false;return true;}}
function capture(label,h){{var l=make(h),b=bounds(l);l.remove();doc.close(SaveOptions.DONOTSAVECHANGES);doc=null;return b;}}
var ref=capture('photoshop_reference',s.height),candidate=capture('photoshop_direct_prediction',p.predicted_height);
var lo=1,hi=s.height;for(var pass=0;pass<15;pass++){{var mid=(lo+hi)/2,l=make(mid),b=bounds(l);l.remove();doc.close(SaveOptions.DONOTSAVECHANGES);doc=null;if(same(b,ref))hi=mid;else lo=mid;}}
var minH=Math.ceil(hi*64)/64,minimum=capture('photoshop_minimum',minH);
return ['reference_bounds='+ref.join(','),'predicted_bounds='+candidate.join(','),'minimum_bounds='+minimum.join(','),'predicted_height='+p.predicted_height,'minimum_height='+minH,'predicted_preserves_ink='+same(ref,candidate)].join('|');
}}finally{{try{{if(doc)doc.close(SaveOptions.DONOTSAVECHANGES);}}catch(e){{}}app.preferences.rulerUnits=oldRU;app.preferences.typeUnits=oldTU;app.displayDialogs=oldDD;}}}})();"""


def _local_preview(mask: np.ndarray, output: Path) -> None:
    nonzero = np.argwhere(mask > 0)
    if nonzero.size == 0:
        crop = np.zeros((16, 16), dtype=np.uint8)
    else:
        top, left = np.maximum(nonzero.min(axis=0) - 4, 0)
        bottom, right = np.minimum(nonzero.max(axis=0) + 5, mask.shape)
        crop = mask[top:bottom, left:right]
    image = Image.fromarray(255 - crop).convert("RGB").resize((crop.shape[1] * 4, crop.shape[0] * 4), Image.Resampling.NEAREST)
    image.save(output)


def _geometry_preview(output: Path, local_png: Path, report: dict) -> None:
    canvas = Image.new("RGB", (960, 420), "white")
    draw = ImageDraw.Draw(canvas)
    ps = report["photoshop"]
    lines = [
        "Photoshop geometry read directly from rasterized layer",
        f"Original frame: {CASE.height:g}px; ink bounds: {ps['reference_bounds']}",
        f"Local direct frame: {report['local_prediction']['height']:g}px; Photoshop ink bounds: {ps['predicted_bounds']}",
        f"Photoshop minimum: {ps['minimum_height']:g}px; ink bounds: {ps['minimum_bounds']}",
        f"Direct prediction preserves Photoshop ink: {ps['predicted_preserves_ink']}",
        f"Height error: {report['height_error_px']:+g}px",
    ]
    for index, line in enumerate(lines):
        draw.text((18, 18 + index * 28), line, fill="black")
    local = Image.open(local_png).convert("RGB")
    local.thumbnail((900, 220))
    canvas.paste(local, (18, 190))
    draw.rectangle((15, 187, 21 + local.width, 193 + local.height), outline="gray")
    canvas.save(output)


def run(output: Path) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    engine = engine_from_catalog("tmp/preset_font_calibration/profile_catalog.json", [0, 0, 0, 0, 0.75])
    spec = LocalTextSpec(CASE.text, CASE.font_name, CASE.font_size, CASE.width, CASE.leading, anti_alias=CASE.anti_alias)
    local = predict_alt_drag(engine, spec, 0.0, CASE.height, margin_px=2.0)
    evaluated = engine.evaluate(spec)
    _local_preview(evaluated.collision_mask, output / "local_collision_mask.png")

    import win32com.client
    raw = str(win32com.client.Dispatch("Photoshop.Application").DoJavaScript(_jsx(CASE, local.height, output)) or "")
    data = dict(item.split("=", 1) for item in raw.split("|") if "=" in item)
    photoshop = {
        "reference_bounds": [float(value) for value in data["reference_bounds"].split(",")],
        "predicted_bounds": [float(value) for value in data["predicted_bounds"].split(",")],
        "minimum_bounds": [float(value) for value in data["minimum_bounds"].split(",")],
        "predicted_height": float(data["predicted_height"]),
        "minimum_height": float(data["minimum_height"]),
        "predicted_preserves_ink": data["predicted_preserves_ink"] == "true",
    }
    report = {
        "case": CASE.__dict__,
        "local_prediction": {"height": local.height, "bounds": local.collision_bounds,
                             "collision_pixels": local.collision_pixels},
        "photoshop": photoshop,
        "height_error_px": local.height - photoshop["minimum_height"],
    }
    (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    _geometry_preview(output / "geometry_comparison.png", output / "local_collision_mask.png", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("tmp/alt_drag_photoshop_parity"))
    print(json.dumps(run(parser.parse_args().output), ensure_ascii=False, indent=2))
