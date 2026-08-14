"""Self-supervised extraction of exact text masks from editable PSD/PSB files."""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np
from psd_tools import PSDImage

from .labels import GLOW, IGNORE, INNER_STROKE, TEXT
from .text_variants import TranslationCache, language_variant

# Photoshop PostScript names.  Malgun has excellent Korean coverage; Arial is
# deliberately retained as a common English scanlation baseline.
TEXT_VARIANTS = frozenset(
    {"original", "ru", "en", "ko", "double_en", "double_ko"}
    | {f"{effect}_{language}" for effect in ("plain", "stroke", "glow", "double") for language in ("ru", "en", "ko")}
)


@dataclass(frozen=True)
class TextLayer:
    psd: Path
    layer_id: int
    name: str
    bbox: tuple[int, int, int, int]
    text: str
    effects: tuple[str, ...]
    frame: tuple[float, float, float, float] | None = None
    bubble_class: str | None = None


def select_pages(root: Path, pages: int = 0, diverse: bool = False) -> list[Path]:
    """Choose pages, optionally round-robinning across title directories."""
    paths = sorted(p for p in root.rglob("*") if p.suffix.lower() in {".psd", ".psb"})
    if not diverse or not pages:
        return paths[:pages or None]
    by_title: dict[str, list[Path]] = defaultdict(list)
    for path in paths:
        relative = path.relative_to(root)
        # A PSD directly under the root has no title directory of its own.
        by_title[relative.parts[0] if len(relative.parts) > 1 else "__root__"].append(path)
    selected: list[Path] = []
    offsets = {title: 0 for title in by_title}
    while len(selected) < pages:
        advanced = False
        for title in sorted(by_title):
            index = offsets[title]
            if index < len(by_title[title]) and len(selected) < pages:
                selected.append(by_title[title][index]); offsets[title] += 1; advanced = True
        if not advanced:
            break
    return selected


def _layers_from_page(path: Path) -> list[TextLayer]:
    try:
        psd = PSDImage.open(path)
        bubble_records = _bubble_records(path.with_suffix(".txt"))
        def walk(items):
            for layer in items:
                # ``visible`` only describes the layer's own eye icon.  A text
                # layer inside a hidden backup/group is still effectively
                # invisible in Photoshop; selecting it produces an empty
                # background/full difference despite valid-looking bounds.
                effectively_visible = layer.is_visible() if hasattr(layer, "is_visible") else layer.visible
                if layer.kind == "type" and effectively_visible:
                    match = re.fullmatch(r"bubble_(\d+)", str(layer.name).strip(), re.I)
                    record = bubble_records.get(int(match.group(1))) if match else None
                    frame = record[0] if record else None
                    bubble_class = record[1] if record else None
                    yield TextLayer(path, int(layer.layer_id), str(layer.name), tuple(map(int, layer.bbox)), str(layer.text or "").strip(), tuple(str(x).lower() for x in (layer.effects or ())), frame, bubble_class)
                if layer.kind == "group": yield from walk(layer)
        return list(walk(psd))
    except Exception as exc:
        print(f"[skip] PSD parse failed: {type(exc).__name__}")
        return []


def complexity_score(layer: TextLayer) -> int:
    """Rank editable layers that are most unlike a normal dialogue bubble.

    This is deliberately based only on PSD metadata, before Photoshop opens a
    page.  It lets an extraction run focus on the difficult material (glow,
    gradient/colour overlays, title text, extremely narrow sound effects) in a
    scanlation title rather than mostly collecting easy black dialogue.
    """
    x0, y0, x1, y1 = layer.bbox
    width, height = max(1, x1 - x0), max(1, y1 - y0)
    ratio = width / height
    effects = set(layer.effects)
    score = 0
    if layer.frame is None:
        score += 8
    if not layer.name.lower().startswith("bubble_"):
        score += 4
    if "outerglow" in effects:
        score += 5
    if effects & {"gradientoverlay", "coloroverlay", "dropshadow"}:
        score += 3
    if "stroke" in effects:
        score += 2
    if ratio > 4.0 or ratio < 0.42:
        score += 2
    if width * height > 18_000:
        score += 1
    return score


def discover(root: Path, pages: int = 0, diverse: bool = False, interleave_layers: bool = False, complex_first: bool = False) -> Iterator[TextLayer]:
    page_paths = select_pages(root, pages, diverse)
    if complex_first:
        # One representative per page avoids a single busy page dominating the
        # difficult-case set.  A later run can still use ordinary discovery for
        # broad volume.
        candidates = [layers for path in page_paths if (layers := _layers_from_page(path))]
        chosen = [max(layers, key=lambda layer: (complexity_score(layer), layer.layer_id)) for layers in candidates]
        yield from sorted(chosen, key=lambda layer: (-complexity_score(layer), str(layer.psd), layer.layer_id))
        return
    if not interleave_layers:
        for path in page_paths:
            yield from _layers_from_page(path)
        return
    queues = [_layers_from_page(path) for path in page_paths]
    while any(queues):
        for queue in queues:
            if queue:
                yield queue.pop(0)


def _bubble_frames(path: Path) -> dict[int, tuple[float, float, float, float]]:
    """Read the exact bubble rectangles already used by the application."""
    return {bubble_id: record[0] for bubble_id, record in _bubble_records(path).items()}


def _bubble_records(path: Path) -> dict[int, tuple[tuple[float, float, float, float], str]]:
    """Read application bubble rectangles and semantic classes."""
    if not path.exists(): return {}
    result = {}
    for block in path.read_text(encoding="utf-8", errors="replace").split("-" * 80):
        values = {key: value.strip() for key, value in re.findall(r"^(id|class|x|y|w|h):\s*([^\r\n]+)", block, re.M)}
        try:
            result[int(float(values["id"]))] = (
                tuple(float(values[key]) for key in ("x", "y", "w", "h")),
                values.get("class", "speech").lower(),
            )
        except (KeyError, ValueError): pass
    return result


def render_crop_box(layer: TextLayer, pad: int = 96) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = layer.bbox
    return max(0, x0 - pad), max(0, y0 - pad), x1 + pad, y1 + pad


def jsx(layer: TextLayer, target: Path, pad: int = 96, replacement: str | None = None, font: str | None = None, augment: str | None = None, layout_frame: tuple[float, float, float, float] | None = None) -> str:
    """Render the target against its *actual* PSD background.

    A layer effect is a training target only when it changes the flattened
    page.  Rendering on an artificial matte is wrong: e.g. a white glow on a
    white speech balloon is not observable and must not become a mask label.
    """
    x0, y0, x1, y1 = render_crop_box(layer, pad)
    target.mkdir(parents=True, exist_ok=True)
    path = lambda n: json.dumps(str((target / f"{n}.png").resolve()).replace("\\", "/"), ensure_ascii=False)
    source = json.dumps(str(layer.psd.resolve()).replace("\\", "/"), ensure_ascii=False)
    replacement_js = json.dumps(replacement, ensure_ascii=False) if replacement is not None else "null"
    font_js = json.dumps(font, ensure_ascii=False) if font is not None else "null"
    augment_js = json.dumps(augment) if augment is not None else "null"
    selected_frame = layout_frame if layout_frame is not None else layer.frame
    frame_js = json.dumps(selected_frame) if selected_frame is not None else "null"
    return f'''(function() {{
var doc=null;var oldDialogs=app.displayDialogs;
try {{
app.displayDialogs=DialogModes.NO;app.preferences.rulerUnits=Units.PIXELS; doc=app.open(new File({source}));
function byId(c,id){{for(var i=0;i<c.layers.length;i++){{var l=c.layers[i];if(l.id==id)return l;if(l.typename=='LayerSet'){{var r=byId(l,id);if(r)return r;}}}}return null;}}
function hideText(c){{for(var i=0;i<c.layers.length;i++){{var l=c.layers[i];if(l.typename=='ArtLayer'&&l.kind==LayerKind.TEXT)l.visible=false;if(l.typename=='LayerSet')hideText(l);}}}}
function png(f){{doc.saveAs(new File(f),new PNGSaveOptions(),true,Extension.LOWERCASE);}}
function rgb(value){{var c=new ActionDescriptor();c.putDouble(stringIDToTypeID('red'),parseInt(value.substr(0,2),16));c.putDouble(stringIDToTypeID('green'),parseInt(value.substr(2,2),16));c.putDouble(stringIDToTypeID('blue'),parseInt(value.substr(4,2),16));return c;}}
function contrastHex(l){{try{{var c=l.textItem.color.rgb;var y=0.2126*c.red+0.7152*c.green+0.0722*c.blue;return y<140?'FFFFFF':'111111';}}catch(e){{return 'FFFFFF';}}}}
function putEffects(l,effects){{effects.putBoolean(stringIDToTypeID('masterFXSwitch'),true);var d=new ActionDescriptor();var r=new ActionReference();r.putProperty(stringIDToTypeID('property'),stringIDToTypeID('layerEffects'));r.putEnumerated(stringIDToTypeID('layer'),stringIDToTypeID('ordinal'),stringIDToTypeID('targetEnum'));d.putReference(stringIDToTypeID('null'),r);d.putObject(stringIDToTypeID('to'),stringIDToTypeID('layerEffects'),effects);doc.activeLayer=l;executeAction(stringIDToTypeID('set'),d,DialogModes.NO);}}
function fx(l,size,hex,glow,glowHex){{var color=rgb(hex);var stroke=new ActionDescriptor();stroke.putBoolean(stringIDToTypeID('enabled'),true);stroke.putUnitDouble(stringIDToTypeID('size'),stringIDToTypeID('pixelsUnit'),size);stroke.putUnitDouble(stringIDToTypeID('opacity'),stringIDToTypeID('percentUnit'),100);stroke.putObject(stringIDToTypeID('color'),stringIDToTypeID('RGBColor'),color);stroke.putEnumerated(stringIDToTypeID('style'),stringIDToTypeID('frameStyle'),stringIDToTypeID('outsetFrame'));stroke.putEnumerated(stringIDToTypeID('paintType'),stringIDToTypeID('frameFill'),stringIDToTypeID('solidColor'));var effects=new ActionDescriptor();effects.putObject(stringIDToTypeID('frameFX'),stringIDToTypeID('frameFX'),stroke);if(glow>0){{var g=new ActionDescriptor();g.putBoolean(stringIDToTypeID('enabled'),true);g.putUnitDouble(stringIDToTypeID('blur'),stringIDToTypeID('pixelsUnit'),glow);g.putUnitDouble(stringIDToTypeID('chokeMatte'),stringIDToTypeID('percentUnit'),18);g.putUnitDouble(stringIDToTypeID('opacity'),stringIDToTypeID('percentUnit'),100);g.putObject(stringIDToTypeID('color'),stringIDToTypeID('RGBColor'),rgb(glowHex));g.putEnumerated(stringIDToTypeID('mode'),stringIDToTypeID('blendMode'),stringIDToTypeID('normal'));effects.putObject(stringIDToTypeID('outerGlow'),stringIDToTypeID('outerGlow'),g);}}putEffects(l,effects);}}
function glowFx(l,blur,hex){{var g=new ActionDescriptor();g.putBoolean(stringIDToTypeID('enabled'),true);g.putUnitDouble(stringIDToTypeID('blur'),stringIDToTypeID('pixelsUnit'),blur);g.putUnitDouble(stringIDToTypeID('chokeMatte'),stringIDToTypeID('percentUnit'),18);g.putUnitDouble(stringIDToTypeID('opacity'),stringIDToTypeID('percentUnit'),100);g.putObject(stringIDToTypeID('color'),stringIDToTypeID('RGBColor'),rgb(hex));g.putEnumerated(stringIDToTypeID('mode'),stringIDToTypeID('blendMode'),stringIDToTypeID('normal'));var effects=new ActionDescriptor();effects.putObject(stringIDToTypeID('outerGlow'),stringIDToTypeID('outerGlow'),g);putEffects(l,effects);}}
function clearStyles(l){{doc.activeLayer=l;try{{executeAction(stringIDToTypeID('disableLayerStyle'),undefined,DialogModes.NO);}}catch(e){{}}}}
var t=byId(doc,{layer.layer_id});if(!t)throw Error('missing layer');if({replacement_js}!==null)t.textItem.contents={replacement_js};if({font_js}!==null)try{{t.textItem.font={font_js};}}catch(e){{/* Keep Photoshop's glyph fallback rather than aborting the batch. */}}var outer=null;
// Mirror the application's Alt-drag path: keep the detected bubble width,
// shrink its vertical paragraph frame to the current raster ink, then centre
// the ink in the original bubble.  The measurement is made after changing the
// language/font, therefore it is not reusing the Russian layer's old bounds.
function altDragCentre(l,frame){{
  var ti=l.textItem;ti.width=new UnitValue(frame[2],'px');ti.height=new UnitValue(Math.max(frame[3]*4,frame[3]+200),'px');ti.position=[new UnitValue(frame[0],'px'),new UnitValue(frame[1],'px')];
  // Measure all wrapped lines in a deliberately tall paragraph frame.  This
  // avoids accepting clipped/overset text merely because Photoshop hid it.
  // boundsNoEffects is essential: a wide glow must not make the actual glyph
  // body shrink to a few pixels.  Grow tiny source styles as well as shrinking
  // oversized ones, matching the application's largest-valid-font behaviour.
  function inkBounds(){{try{{return l.boundsNoEffects;}}catch(e){{return l.bounds;}}}}
  for(var fit=0;fit<30;fit++){{var q=inkBounds();var inkW=Math.max(1,q[2].as('px')-q[0].as('px'));var inkH=Math.max(1,q[3].as('px')-q[1].as('px'));var target=Math.min((frame[2]-8)/inkW,(frame[3]-8)/inkH);if(target>=0.97&&target<=1.06)break;var factor=Math.max(0.72,Math.min(1.34,target*0.98));var oldSize=ti.size.as('pt');ti.size=new UnitValue(Math.max(4,Math.min(300,oldSize*factor)),'pt');try{{if(ti.leading&&ti.leading.as('pt')>0)ti.leading=new UnitValue(Math.max(4,Math.min(360,ti.leading.as('pt')*factor)),'pt');}}catch(e){{}}}}
  var q=inkBounds();var tight=Math.max(1,q[3].as('px')-q[1].as('px'));ti.height=new UnitValue(tight,'px');q=inkBounds();var dx=frame[0]+frame[2]/2-(q[0].as('px')+q[2].as('px'))/2;var dy=frame[1]+frame[3]/2-(q[1].as('px')+q[3].as('px'))/2;l.translate(dx,dy);
}}
var frame={frame_js};if(frame!==null&&{replacement_js}!==null){{try{{altDragCentre(t,frame);}}catch(e){{}}}}
if({augment_js}==='plain'){{clearStyles(t);}}else if({augment_js}==='stroke'){{clearStyles(t);fx(t,6,contrastHex(t),0,'FFFFFF');}}else if({augment_js}==='glow'){{clearStyles(t);glowFx(t,24,'8C52FF');}}else if({augment_js}==='double'){{clearStyles(t);var firstStroke=contrastHex(t);outer=t.duplicate();outer.move(t,ElementPlacement.PLACEAFTER);fx(outer,12,firstStroke==='FFFFFF'?'202040':'F4C542',28,'8C52FF');fx(t,3,firstStroke,0,'FFFFFF');}}
hideText(doc);doc.crop([new UnitValue({x0},'px'),new UnitValue({y0},'px'),new UnitValue({x1},'px'),new UnitValue({y1},'px')]);
png({path('background')});t.visible=true;if(outer!==null)outer.visible=true;png({path('full')});if(outer!==null)outer.visible=false;doc.activeLayer=t;try{{executeAction(stringIDToTypeID('disableLayerStyle'),undefined,DialogModes.NO);}}catch(e){{}}
png({path('body')});return 'ok';
}} finally {{
// Each job owns exactly one just-opened source document.  Closing it here,
// rather than only on the happy path, prevents a bad PSD/font/render from
// accumulating multi-gigabyte PSB documents in Photoshop's session.
if(doc!==null){{try{{doc.close(SaveOptions.DONOTSAVECHANGES);}}catch(closeError){{}}}}
try{{app.displayDialogs=oldDialogs;}}catch(dialogError){{}}
}}
}})();'''


def support(render: np.ndarray, background: np.ndarray, threshold: int = 10) -> np.ndarray:
    """Pixels that are visibly changed in the flattened, real page context."""
    return (np.max(np.abs(render.astype(np.int16) - background.astype(np.int16)), axis=2) > threshold).astype(np.uint8)


def has_visible_stroke_contrast(full_bgr: np.ndarray | None, body: np.ndarray, ring: np.ndarray, minimum_delta: float = 10.0) -> bool:
    """Check the physical constraint that the first stroke differs from ink.

    A same-colour fringe is anti-aliasing, glow or another style residue, not
    the solid outline whose purpose is to separate the glyph from its scene.
    """
    if full_bgr is None:
        return True
    body_bool, ring_bool = body.astype(bool), ring.astype(bool)
    if not body_bool.any() or not ring_bool.any():
        return False
    kernel = np.ones((3, 3), np.uint8)
    core = cv2.erode(body_bool.astype(np.uint8), kernel, iterations=1).astype(bool)
    if np.count_nonzero(core) < 8:
        core = body_bool
    near_ring = ring_bool & cv2.dilate(body_bool.astype(np.uint8), kernel, iterations=2).astype(bool)
    if np.count_nonzero(near_ring) < 4:
        return False
    lab = cv2.cvtColor(full_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    body_colour = np.median(lab[core], axis=0)
    stroke_colour = np.median(lab[near_ring], axis=0)
    return float(np.linalg.norm(body_colour - stroke_colour)) >= minimum_delta


def labels(visible: np.ndarray, body: np.ndarray, effects: tuple[str, ...], augment: str | None = None, full_bgr: np.ndarray | None = None) -> np.ndarray:
    result = np.zeros(visible.shape, np.uint8); body = body.astype(bool); ring = visible.astype(bool) & ~body; result[body] = TEXT
    if not ring.any(): return result
    glow = any("outerglow" in fx for fx in effects)
    stroke = any("stroke" in fx for fx in effects)
    if augment == "plain":
        return result
    if augment == "stroke":
        result[ring] = INNER_STROKE
        return result
    if augment == "glow":
        result[ring] = GLOW
        return result
    if augment == "double":
        dist = cv2.distanceTransform((~body).astype(np.uint8), cv2.DIST_L2, 3)
        result[ring & (dist <= 4)] = INNER_STROKE
        result[ring & (dist > 4) & (dist <= 14)] = 3
        result[ring & (dist > 14)] = GLOW
        return result
    visible_stroke = stroke and has_visible_stroke_contrast(full_bgr, body, ring)
    if glow and visible_stroke:
        dist = cv2.distanceTransform((~body).astype(np.uint8), cv2.DIST_L2, 3)
        threshold = max(2, float(np.percentile(dist[ring], 58)))
        result[ring & (dist > threshold)] = GLOW; ring &= dist <= threshold
    elif glow:
        result[ring] = GLOW
        return result
    if stroke and not visible_stroke:
        result[ring] = IGNORE
    else:
        result[ring] = INNER_STROKE if stroke else GLOW
    return result


def export(layers: list[TextLayer], output: Path, maximum: int = 0, variants: tuple[str, ...] = ("original",), skip: int = 0, sam_safe_area: bool = False) -> list[dict]:
    from utils.ps_bridge import PhotoshopClient
    ps = PhotoshopClient()
    if not ps._verify_connection(): raise RuntimeError("Photoshop must be running")
    records=[]; translator = TranslationCache(output / "translations.json")
    safe_area_builder = None
    safe_area_cache = {}
    jobs = [(layer, variant) for layer in layers for variant in variants]
    for i, (layer, variant) in enumerate(jobs[skip: (skip + maximum) if maximum else None], start=skip):
        if variant not in TEXT_VARIANTS: raise ValueError(f"Unknown variant: {variant}")
        replacement, font, augment = language_variant(layer.text, variant, translator)
        folder=output/f"sample_{i:06d}"; render=folder/'render'
        # Interrupted Photoshop calls can leave an empty sample directory.
        # A complete metadata record is the commit marker; never overwrite it,
        # but safely retry every incomplete index on a later short session.
        if (folder / "meta.json").exists():
            continue
        try:
            safe_key = (str(layer.psd.resolve()), layer.layer_id)
            cached_safe_area = safe_area_cache.get(safe_key) if sam_safe_area and replacement is not None else None
            initial_frame = cached_safe_area.frame if cached_safe_area is not None else None
            ps.app.DoJavaScript(jsx(layer,render,replacement=replacement,font=font,augment=augment,layout_frame=initial_frame))
            image=lambda n: cv2.imread(str(render/f'{n}.png'),cv2.IMREAD_COLOR)
            background,full,plain=(image(n) for n in ('background','full','body'))
            if any(x is None for x in (background,full,plain)): raise RuntimeError('missing raster')
            safe_area = None
            if sam_safe_area and replacement is not None and layer.frame is not None:
                safe_area = cached_safe_area
                if safe_area is None:
                    if safe_area_builder is None:
                        from .bubble_safe_area import SamSafeAreaBuilder
                        safe_area_builder = SamSafeAreaBuilder()
                    crop_x, crop_y, _, _ = render_crop_box(layer)
                    bubble_match = re.fullmatch(r"bubble_(\d+)", layer.name.strip(), re.I)
                    safe_area = safe_area_builder.build(
                        background, layer.frame, (crop_x, crop_y), layer.bubble_class or "speech",
                        int(bubble_match.group(1)) if bubble_match else layer.layer_id,
                    )
                    if safe_area is None:
                        raise RuntimeError('SAM safe area unavailable')
                    safe_area_cache[safe_key] = safe_area
                    ps.app.DoJavaScript(jsx(layer,render,replacement=replacement,font=font,augment=augment,layout_frame=safe_area.frame))
                    background,full,plain=(image(n) for n in ('background','full','body'))
                    if any(x is None for x in (background,full,plain)): raise RuntimeError('missing SAM rerender')
            visible,body=support(full,background),support(plain,background); mask=labels(visible,body,layer.effects,augment,full)
            outside_body_pixels = 0
            if safe_area is not None:
                from .bubble_safe_area import polygon_mask
                allowed = polygon_mask(body.shape, safe_area.polygon).astype(bool)
                outside_body_pixels = int(np.count_nonzero(body.astype(bool) & ~allowed))
                if outside_body_pixels:
                    raise RuntimeError(f'text exceeds SAM safe polygon by {outside_body_pixels} pixels')
            (folder/'masks').mkdir(parents=True,exist_ok=True);cv2.imwrite(str(folder/'input.png'),full);cv2.imwrite(str(folder/'masks'/'label.png'),mask);cv2.imwrite(str(folder/'masks'/'body.png'),body*255);cv2.imwrite(str(folder/'masks'/'visible.png'),visible*255)
            safe_meta = None if safe_area is None else {"frame": safe_area.frame, "polygon": safe_area.polygon, "source": safe_area.source, "confidence": safe_area.confidence, "outside_body_pixels": outside_body_pixels}
            data={**asdict(layer),'psd':str(layer.psd),'sample':str(folder),'shape':list(mask.shape),'variant':variant,'replacement':replacement,'font':font,'augment':augment,'safe_area':safe_meta};(folder/'meta.json').write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8');records.append(data);print(f'[{i+1}] layer={layer.layer_id} variant={variant}')
        except Exception as exc: print(f'[skip] layer={layer.layer_id} variant={variant} error={type(exc).__name__}')
    output.mkdir(parents=True,exist_ok=True)
    # A restart may resume after a Photoshop crash.  Preserve every completed
    # sample rather than replacing the manifest with only this invocation.
    complete = []
    for folder in sorted(output.glob("sample_*")):
        meta = folder / "meta.json"
        if meta.exists(): complete.append(json.loads(meta.read_text(encoding="utf-8")))
    (output/'manifest.json').write_text(json.dumps(complete,ensure_ascii=False,indent=2),encoding='utf-8');return complete


def quit_empty_photoshop_session() -> None:
    """Release Photoshop's allocator only when the batch owns the whole app."""
    from utils.ps_bridge import PhotoshopClient

    ps = PhotoshopClient()
    if not ps._verify_connection():
        return
    count = ps.get_document_count()
    if count:
        names = ", ".join(str(document.name) for document in ps.app.documents)
        raise RuntimeError(f"Refusing to quit Photoshop with {count} open document(s): {names}")
    ps.app.Quit()


def layers_from_manifest(path: Path, indices: set[int] | None = None) -> list[TextLayer]:
    """Rehydrate selected editable layers from an earlier exact-mask run.

    The earlier run may have ranked layers using pixels from the rasterised
    background (for example, texture/edge density).  Keeping this selection
    in the manifest makes a hard-case augmentation reproducible while still
    reopening the original PSD for every new exact label.
    """
    rows = json.loads(path.read_text(encoding="utf-8"))
    result = []
    for row in rows:
        match = re.search(r"sample_(\d+)$", str(row.get("sample", "")))
        index = int(match.group(1)) if match else None
        if indices is not None and index not in indices:
            continue
        frame = row.get("frame")
        result.append(TextLayer(
            psd=Path(row["psd"]), layer_id=int(row["layer_id"]), name=str(row["name"]),
            bbox=tuple(map(int, row["bbox"])), text=str(row.get("text", "")),
            effects=tuple(map(str, row.get("effects", ()))),
            frame=tuple(map(float, frame)) if frame is not None else None,
            bubble_class=str(row.get("bubble_class")) if row.get("bubble_class") else None,
        ))
    return result


def pages_from_manifest(path: Path) -> set[Path]:
    """Resolve source pages already represented by an exact dataset."""
    rows = json.loads(path.read_text(encoding="utf-8"))
    return {Path(str(row["psd"])).resolve() for row in rows if row.get("psd")}


def write_layer_manifest(layers: list[TextLayer], path: Path) -> None:
    """Cache expensive PSD discovery so restartable render batches are cheap."""
    rows = [{**asdict(layer), "psd": str(layer.psd), "sample": ""} for layer in layers]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--psd-root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--limit-pages', type=int, default=0)
    p.add_argument('--diverse-pages', action='store_true', help='Round-robin source pages across titles.')
    p.add_argument('--interleave-layers', action='store_true', help='Round-robin text layers between selected pages.')
    p.add_argument('--complex-first', action='store_true', help='Use one high-complexity editable text layer per page, ranked by effects and geometry.')
    p.add_argument('--source-manifest', type=Path, help='Reuse editable layers from an earlier exact-mask manifest.')
    p.add_argument('--skip-layers', type=int, default=0, help='Skip source layers before expanding them into language/style jobs.')
    p.add_argument('--max-layers', type=int, default=0, help='Limit source layers; useful for short Photoshop restart batches.')
    p.add_argument('--exclude-manifest', type=Path, help='Skip every PSD/PSB page already represented by this manifest.')
    p.add_argument('--save-layer-manifest', type=Path, help='Cache the selected editable layers for restartable batches.')
    p.add_argument('--discovery-only', action='store_true', help='Stop after writing --save-layer-manifest.')
    p.add_argument('--manifest-sample-indices', default='', help='Comma-separated sample indexes from --source-manifest; empty uses all.')
    p.add_argument('--max-samples', type=int, default=0)
    p.add_argument('--skip-samples', type=int, default=0)
    p.add_argument('--variants', default='original,ru,en,ko')
    p.add_argument('--sam-safe-area', action='store_true', help='Use the application SAM2 mask and reject replacement text outside its safe polygon.')
    p.add_argument('--quit-photoshop-after-batch', action='store_true', help='Quit only if the batch left Photoshop with zero open documents.')
    a = p.parse_args()
    indices = {int(x) for x in a.manifest_sample_indices.split(',') if x.strip()} if a.manifest_sample_indices else None
    layers = layers_from_manifest(a.source_manifest, indices) if a.source_manifest else list(discover(a.psd_root, a.limit_pages, a.diverse_pages, a.interleave_layers, a.complex_first))
    if a.exclude_manifest:
        excluded_pages = pages_from_manifest(a.exclude_manifest)
        layers = [layer for layer in layers if layer.psd.resolve() not in excluded_pages]
    layers = layers[a.skip_layers: (a.skip_layers + a.max_layers) if a.max_layers else None]
    print('layers', len(layers))
    if a.save_layer_manifest:
        write_layer_manifest(layers, a.save_layer_manifest)
    if a.discovery_only:
        if not a.save_layer_manifest:
            raise ValueError('--discovery-only requires --save-layer-manifest')
        return
    export(layers, a.output, a.max_samples, tuple(x.strip() for x in a.variants.split(',') if x.strip()), a.skip_samples, a.sam_safe_area)
    if a.quit_photoshop_after_batch: quit_empty_photoshop_session()
if __name__=='__main__': main()
