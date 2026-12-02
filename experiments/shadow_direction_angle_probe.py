"""Verify the Photoshop drop-shadow direction rule across several angles."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from experiments.compare_photoshop_collision_parity import ParityCase, _bounds, capture_photoshop_masks, render_local_mask
from experiments.local_cooltype_api import EffectSpec
from experiments.preset_font_boundary_audit import classify_binary_difference
from experiments.local_cooltype_api import _effects


def _capture(cases: list[dict]) -> None:
    import win32com.client
    payload = json.dumps(cases, ensure_ascii=False, separators=(",", ":"))
    jsx = f"""(function(){{var ru=app.preferences.rulerUnits,tu=app.preferences.typeUnits,dd=app.displayDialogs;
try{{app.displayDialogs=DialogModes.NO;app.preferences.rulerUnits=Units.PIXELS;app.preferences.typeUnits=TypeUnits.POINTS;var ss={payload};
function sid(v){{return stringIDToTypeID(v);}}function addShadow(a){{var sd=new ActionDescriptor(),ref=new ActionReference();ref.putProperty(sid('property'),sid('layerEffects'));ref.putEnumerated(sid('layer'),sid('ordinal'),sid('targetEnum'));sd.putReference(sid('null'),ref);var all=new ActionDescriptor(),x=new ActionDescriptor(),c=new ActionDescriptor();c.putDouble(sid('red'),0);c.putDouble(sid('green'),0);c.putDouble(sid('blue'),0);x.putBoolean(sid('enabled'),true);x.putBoolean(sid('present'),true);x.putEnumerated(sid('mode'),sid('blendMode'),sid('multiply'));x.putObject(sid('color'),sid('RGBColor'),c);x.putUnitDouble(sid('opacity'),sid('percentUnit'),100);x.putBoolean(sid('useGlobalAngle'),false);x.putUnitDouble(sid('localLightingAngle'),sid('angleUnit'),a.angle);x.putUnitDouble(sid('distance'),sid('pixelsUnit'),4);x.putUnitDouble(sid('chokeMatte'),sid('pixelsUnit'),0);x.putUnitDouble(sid('blur'),sid('pixelsUnit'),4);x.putBoolean(sid('layerConceals'),true);all.putObject(sid('dropShadow'),sid('dropShadow'),x);sd.putObject(sid('to'),sid('layerEffects'),all);executeAction(sid('set'),sd,DialogModes.NO);}}
for(var i=0;i<ss.length;i++){{var s=ss[i],d=null;try{{d=app.documents.add(900,260,72,'MH_SHADOW_'+i,NewDocumentMode.GRAYSCALE,DocumentFill.TRANSPARENT);var l=d.artLayers.add();l.kind=LayerKind.TEXT;var t=l.textItem;t.kind=TextType.POINTTEXT;t.position=[80,150];t.contents=s.text;t.font=s.font;t.size=s.size;t.antiAliasMethod=AntiAlias.SMOOTH;addShadow(s);l.rasterize(RasterizeType.ENTIRELAYER);var o=new ExportOptionsSaveForWeb();o.format=SaveDocumentType.PNG;o.PNG8=false;o.transparency=true;o.interlaced=false;d.exportDocument(new File(s.path),ExportType.SAVEFORWEB,o);}}finally{{try{{if(d)d.close(SaveOptions.DONOTSAVECHANGES);}}catch(e){{}}}}}}return 'ok='+ss.length;}}finally{{app.preferences.rulerUnits=ru;app.preferences.typeUnits=tu;app.displayDialogs=dd;}}}})();"""
    result = str(win32com.client.Dispatch("Photoshop.Application").DoJavaScript(jsx) or "")
    if result != f"ok={len(cases)}":
        raise RuntimeError(result)


def run(profile_catalog: str | Path, output: str | Path) -> dict:
    catalog_path = Path(profile_catalog); catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    profile = next(item for item in catalog["profiles"] if item["job"]["font_name"] == "2v_CCWildWordsRoman")
    job, face = profile["job"], profile["job"]["font_identity"]
    phases = json.loads((catalog_path.parent / profile["profile_file"]).read_text(encoding="utf-8"))["phases"]
    root = Path(output).with_suffix(""); root.joinpath("photoshop").mkdir(parents=True, exist_ok=True)
    angles = (-270, -181, -180, -90, 0, 45, 90, 120, 180, 181, 270, 359)
    payload = [{"id": f"shadow_{angle}", "angle": angle, "font": face["postscript_name"], "size": job["font_size_pt"],
                "text": "ABCD AVAVA 123?", "path": str((root / "photoshop" / f"shadow_{angle}.png").resolve())} for angle in angles]
    _capture(payload)
    rows = []
    for item in payload:
        case = ParityCase(item["id"], item["text"], item["font"], face["path"], float(item["size"]), 72.0)
        ps = np.asarray(Image.open(root / "photoshop" / f"{case.case_id}.png").convert("RGBA"))[:, :, 3]
        base = render_local_mask(case, width=ps.shape[1], height=ps.shape[0], phase_filters=phases)
        spec = EffectSpec(shadow_distance_px=4.0, shadow_angle_deg=float(item["angle"]), shadow_size_px=4.0, shadow_opacity=1.0)
        local = np.maximum(base, _effects(base, spec)) > 0
        row = classify_binary_difference(ps > 0, local); row.update({"angle": item["angle"],
                                                                       "photoshop_bounds": _bounds(ps > 0),
                                                                       "local_bounds": _bounds(local)}); rows.append(row)
    report = {"kind": "post_freeze_shadow_direction_angle_holdout", "rows": rows,
              "all_mutual_support_within_1px": all(row["mutual_support_within_1px"] for row in rows)}
    Path(output).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(run("tmp/preset_font_calibration/profile_catalog.json", "tmp/shadow_direction_angle_holdout.json"), ensure_ascii=False, indent=2))
