"""Fresh Photoshop collision-mask holdout for local layer-effect approximations."""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
from PIL import Image

from experiments.compare_photoshop_collision_parity import ParityCase, _bounds, capture_photoshop_masks, render_local_mask
from experiments.local_cooltype_api import EffectSpec, _effects
from experiments.preset_font_boundary_audit import classify_binary_difference


# This probe verifies the effect geometry only.  ``midas_speech`` has no
# native U+0031, so using "1" would measure Photoshop's Myriad Pro fallback
# instead of the checksum-bound face under test.
TEXT = "ABCD AVAVA 223?"
EFFECTS = {
    "stroke3": EffectSpec(stroke_px=3.0),
    "shadow": EffectSpec(shadow_distance_px=4.0, shadow_angle_deg=120.0, shadow_size_px=4.0, shadow_opacity=1.0),
    "glow": EffectSpec(glow_size_px=5.0, glow_opacity=1.0),
    "combined": EffectSpec(stroke_px=3.0, shadow_distance_px=4.0, shadow_angle_deg=120.0, shadow_size_px=4.0, shadow_opacity=1.0, glow_size_px=5.0, glow_opacity=1.0),
}

# Boundary values used after the default-profile check.  They deliberately
# exercise small and large raster extents, long travel and an opposite shadow
# direction without adding fallback glyphs to the text under test.
PARAMETER_EFFECTS = {
    "stroke1": EffectSpec(stroke_px=1.0),
    "stroke7": EffectSpec(stroke_px=7.0),
    "shadow_near": EffectSpec(shadow_distance_px=1.0, shadow_angle_deg=0.0, shadow_size_px=1.0, shadow_opacity=0.5),
    "shadow_far": EffectSpec(shadow_distance_px=11.0, shadow_angle_deg=-90.0, shadow_size_px=10.0, shadow_opacity=1.0),
    "glow1": EffectSpec(glow_size_px=1.0, glow_opacity=0.5),
    "glow10": EffectSpec(glow_size_px=10.0, glow_opacity=1.0),
}

INTERMEDIATE_EFFECTS = {
    **{f"glow{size}": EffectSpec(glow_size_px=float(size), glow_opacity=1.0) for size in (2, 4, 6, 8, 9)},
    **{f"shadow{size}": EffectSpec(shadow_distance_px=4.0, shadow_angle_deg=120.0, shadow_size_px=float(size), shadow_opacity=1.0) for size in (2, 4, 6, 8, 9)},
}

MISSING_INTEGER_EFFECTS = {
    **{f"glow{size}": EffectSpec(glow_size_px=float(size), glow_opacity=1.0) for size in (3, 7)},
    **{f"shadow{size}": EffectSpec(shadow_distance_px=4.0, shadow_angle_deg=120.0, shadow_size_px=float(size), shadow_opacity=1.0) for size in (3, 5, 7)},
}

OPACITY_EFFECTS = {
    **{f"glow5_opacity_{int(opacity * 100)}": EffectSpec(glow_size_px=5.0, glow_opacity=opacity) for opacity in (0.25, 0.50, 0.75)},
    **{f"shadow4_opacity_{int(opacity * 100)}": EffectSpec(shadow_distance_px=4.0, shadow_angle_deg=120.0, shadow_size_px=4.0, shadow_opacity=opacity) for opacity in (0.25, 0.50, 0.75)},
}

OPACITY_INTERMEDIATE_EFFECTS = {
    "glow5_opacity_40": EffectSpec(glow_size_px=5.0, glow_opacity=0.40),
    "glow5_opacity_60": EffectSpec(glow_size_px=5.0, glow_opacity=0.60),
}


def _capture(cases: list[dict], root: Path) -> None:
    import win32com.client

    root.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(cases, ensure_ascii=False, separators=(",", ":"))
    jsx = f"""(function(){{var ru=app.preferences.rulerUnits,tu=app.preferences.typeUnits,dd=app.displayDialogs;try{{app.displayDialogs=DialogModes.NO;app.preferences.rulerUnits=Units.PIXELS;app.preferences.typeUnits=TypeUnits.POINTS;var ss={payload};
function sid(x){{return stringIDToTypeID(x);}}function fx(s){{var setd=new ActionDescriptor(),ref=new ActionReference();ref.putProperty(sid('property'),sid('layerEffects'));ref.putEnumerated(sid('layer'),sid('ordinal'),sid('targetEnum'));setd.putReference(sid('null'),ref);var all=new ActionDescriptor();all.putUnitDouble(sid('scale'),sid('percentUnit'),100);var c=new ActionDescriptor();c.putDouble(sid('red'),0);c.putDouble(sid('green'),0);c.putDouble(sid('blue'),0);if(s.stroke_px>0){{var x=new ActionDescriptor();x.putBoolean(sid('enabled'),true);x.putBoolean(sid('present'),true);x.putEnumerated(sid('style'),sid('frameStyle'),sid('outsetFrame'));x.putEnumerated(sid('paintType'),sid('frameFill'),sid('solidColor'));x.putUnitDouble(sid('size'),sid('pixelsUnit'),s.stroke_px);x.putUnitDouble(sid('opacity'),sid('percentUnit'),100);x.putObject(sid('color'),sid('RGBColor'),c);all.putObject(sid('frameFX'),sid('frameFX'),x);}}if(s.shadow_opacity>0){{var x=new ActionDescriptor();x.putBoolean(sid('enabled'),true);x.putBoolean(sid('present'),true);x.putEnumerated(sid('mode'),sid('blendMode'),sid('multiply'));x.putObject(sid('color'),sid('RGBColor'),c);x.putUnitDouble(sid('opacity'),sid('percentUnit'),s.shadow_opacity*100);x.putBoolean(sid('useGlobalAngle'),false);x.putUnitDouble(sid('localLightingAngle'),sid('angleUnit'),s.shadow_angle_deg);x.putUnitDouble(sid('distance'),sid('pixelsUnit'),s.shadow_distance_px);x.putUnitDouble(sid('chokeMatte'),sid('pixelsUnit'),0);x.putUnitDouble(sid('blur'),sid('pixelsUnit'),s.shadow_size_px);x.putBoolean(sid('layerConceals'),true);all.putObject(sid('dropShadow'),sid('dropShadow'),x);}}if(s.glow_opacity>0&&s.glow_size_px>0){{var x=new ActionDescriptor(),w=new ActionDescriptor();w.putDouble(sid('red'),255);w.putDouble(sid('green'),255);w.putDouble(sid('blue'),255);x.putBoolean(sid('enabled'),true);x.putBoolean(sid('present'),true);x.putEnumerated(sid('mode'),sid('blendMode'),sid('screen'));x.putObject(sid('color'),sid('RGBColor'),w);x.putUnitDouble(sid('opacity'),sid('percentUnit'),s.glow_opacity*100);x.putUnitDouble(sid('chokeMatte'),sid('pixelsUnit'),0);x.putUnitDouble(sid('blur'),sid('pixelsUnit'),s.glow_size_px);all.putObject(sid('outerGlow'),sid('outerGlow'),x);}}setd.putObject(sid('to'),sid('layerEffects'),all);executeAction(sid('set'),setd,DialogModes.NO);}}
for(var i=0;i<ss.length;i++){{var s=ss[i],d=null;try{{d=app.documents.add(s.canvas_width||900,s.canvas_height||260,72,'MH_EFFECT_'+i,NewDocumentMode.GRAYSCALE,DocumentFill.TRANSPARENT);var l=d.artLayers.add();l.kind=LayerKind.TEXT;var t=l.textItem;t.kind=s.text_width?TextType.PARAGRAPHTEXT:TextType.POINTTEXT;t.position=[s.x||80,s.y||150];if(s.text_width){{t.width=new UnitValue(s.text_width,'px');t.height=new UnitValue(s.text_height||400,'px');}}t.contents=s.text;t.font=s.font;t.size=s.size;t.horizontalScale=s.horizontal_scale||100;t.verticalScale=s.vertical_scale||100;t.fauxBold=!!s.faux_bold;t.fauxItalic=!!s.faux_italic;if(s.justification==='center'){{t.justification=Justification.CENTER;}}else if(s.justification==='right'){{t.justification=Justification.RIGHT;}}else{{t.justification=Justification.LEFT;}}if(s.baseline_shift){{t.baselineShift=new UnitValue(s.baseline_shift,'px');}}if(s.leading){{t.useAutoLeading=false;t.leading=s.leading;}}t.antiAliasMethod=AntiAlias.SMOOTH;fx(s);l.rasterize(RasterizeType.ENTIRELAYER);var o=new ExportOptionsSaveForWeb();o.format=SaveDocumentType.PNG;o.PNG8=false;o.transparency=true;o.interlaced=false;d.exportDocument(new File(s.path),ExportType.SAVEFORWEB,o);}}finally{{try{{if(d)d.close(SaveOptions.DONOTSAVECHANGES);}}catch(e){{}}}}}}return 'ok='+ss.length;}}finally{{app.preferences.rulerUnits=ru;app.preferences.typeUnits=tu;app.displayDialogs=dd;}}}})();"""
    result = str(win32com.client.Dispatch("Photoshop.Application").DoJavaScript(jsx) or "")
    if result != f"ok={len(cases)}":
        raise RuntimeError(f"Photoshop effect capture failed: {result}")


def run(profile_catalog: str | Path, output: str | Path, *, effects: dict[str, EffectSpec] = EFFECTS) -> dict:
    catalog_path = Path(profile_catalog); catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    selected = list(catalog["profiles"])
    cases, filters, effect_specs = [], {}, {}
    for item in selected:
        job, face = item["job"], item["job"]["font_identity"]
        phase = json.loads((catalog_path.parent / item["profile_file"]).read_text(encoding="utf-8"))["phases"]
        for effect_name, effect_spec in effects.items():
            # A font name can legitimately have multiple trained sizes.  Keep
            # their Photoshop captures separate instead of letting one size
            # overwrite the other on disk.
            case_id = f"{job['font_name']}_{float(job['font_size_pt']):g}pt_{effect_name}"
            cases.append({"id": case_id, "text": TEXT, "font": face["postscript_name"], "size": job["font_size_pt"], "effect": effect_name,
                          "stroke_px": effect_spec.stroke_px, "shadow_distance_px": effect_spec.shadow_distance_px,
                          "shadow_angle_deg": effect_spec.shadow_angle_deg, "shadow_size_px": effect_spec.shadow_size_px,
                          "shadow_opacity": effect_spec.shadow_opacity, "glow_size_px": effect_spec.glow_size_px,
                          "glow_opacity": effect_spec.glow_opacity})
            filters[case_id], effect_specs[case_id] = phase, effect_spec
    root = Path(output).with_suffix("");
    for item in cases: item["path"] = str((root / "photoshop" / f"{item['id']}.png").resolve())
    _capture(cases, root / "photoshop")
    rows = []
    for item in cases:
        case = ParityCase(item["id"], TEXT, item["font"], next(x["path"] for x in [p["job"]["font_identity"] for p in selected] if x["postscript_name"] == item["font"]), float(item["size"]), 72.0)
        ps = np.asarray(Image.open(root / "photoshop" / f"{case.case_id}.png").convert("RGBA"))[:, :, 3]
        base = render_local_mask(case, width=ps.shape[1], height=ps.shape[0], phase_filters=filters[case.case_id])
        effect = effect_specs[case.case_id]
        local = np.maximum(base, _effects(base, effect)) > 0
        row = classify_binary_difference(ps > 0, local); row.update({"id": case.case_id, "effect": item["effect"], "font_size_pt": item["size"],
                                                                       "photoshop_bounds": _bounds(ps > 0),
                                                                       "local_bounds": _bounds(local),
                                                                       "shadow_direction_trial": False})
        rows.append(row)
    report = {"kind": "post_freeze_preset_effect_collision_holdout", "cases": rows,
              "all_mutual_support_within_1px": all(row["mutual_support_within_1px"] for row in rows)}
    Path(output).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(run("tmp/preset_font_calibration/profile_catalog.json", "tmp/preset_font_effect_parameter_holdout.json", effects=PARAMETER_EFFECTS), ensure_ascii=False, indent=2))
