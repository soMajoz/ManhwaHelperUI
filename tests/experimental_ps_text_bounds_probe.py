# -*- coding: utf-8 -*-
"""
Standalone Photoshop text-bounds probe.

This is intentionally outside the main app pipeline. It generates a JSX probe
for two measurement strategies:

1. scratch_raster: one scratch document per page, rasterize duplicate per bubble.
2. dom_bounds: read textLayer.bounds without rasterizing.

Usage examples:
    python -m tests.experimental_ps_text_bounds_probe payload.json --write-jsx tmp/probe.jsx
    python -m tests.experimental_ps_text_bounds_probe payload.json --run-photoshop --out tmp/probe_results.txt

Payload shape:
    {
      "pages": [
        {
          "key": "page_001",
          "bubbles": [
            {"id": 1, "x": 10, "y": 20, "w": 300, "h": 120, "text": "..."}
          ]
        }
      ]
    }

Or a flat payload:
    {"bubbles": [{"id": 1, "page_key": "page_001", ...}]}
"""

from __future__ import annotations

import argparse
import json
import math
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional


@dataclass(frozen=True)
class ProbeBubble:
    id: int
    page_key: str
    x: float
    y: float
    w: float
    h: float
    text: str
    font_name: str = "ArialMT"
    font_size: float = 24.0
    leading: Optional[float] = None
    justification: str = "center"
    color_hex: str = "#000000"


def group_bubbles_by_page(bubbles: Iterable[ProbeBubble]) -> "OrderedDict[str, list[ProbeBubble]]":
    grouped: "OrderedDict[str, list[ProbeBubble]]" = OrderedDict()
    for bubble in bubbles:
        grouped.setdefault(bubble.page_key, []).append(bubble)
    return grouped


def compute_scratch_size(bubbles: Iterable[ProbeBubble], padding: int = 64) -> tuple[int, int]:
    bubble_list = list(bubbles)
    if not bubble_list:
        return padding, padding
    max_w = max(float(bubble.w) for bubble in bubble_list)
    max_h = max(float(bubble.h) for bubble in bubble_list)
    return int(math.ceil(max_w) + padding), int(math.ceil(max_h) + padding)


def build_page_probe_jsx(page_key: str, bubbles: Iterable[ProbeBubble], padding: int = 64) -> str:
    bubble_list = list(bubbles)
    scratch_w, scratch_h = compute_scratch_size(bubble_list, padding=padding)
    frame_x = padding / 2.0
    frame_y = padding / 2.0
    specs = [
        _bubble_to_js_spec(bubble, frame_x=frame_x, frame_y=frame_y)
        for bubble in bubble_list
    ]
    specs_js = ",\n".join(specs)
    scratch_name = _jsx_string(f"mh_bounds_probe_{page_key}")

    return f"""
(function() {{
    var originalRuler = app.preferences.rulerUnits;
    var originalType = app.preferences.typeUnits;
    var scratch = null;
    try {{
        app.displayDialogs = DialogModes.NO;
        app.preferences.rulerUnits = Units.PIXELS;
        app.preferences.typeUnits = TypeUnits.POINTS;

        scratch = app.documents.add(
            new UnitValue({scratch_w}, "px"),
            new UnitValue({scratch_h}, "px"),
            72,
            {scratch_name},
            NewDocumentMode.RGB,
            DocumentFill.WHITE
        );

        var specs = [
{specs_js}
        ];
        var rows = [];

        function px(unitValue) {{
            return unitValue.as("px");
        }}

        function boundsObject(bounds) {{
            return {{
                left: px(bounds[0]),
                top: px(bounds[1]),
                right: px(bounds[2]),
                bottom: px(bounds[3])
            }};
        }}

        function measureDomBounds(layer) {{
            return boundsObject(layer.bounds);
        }}

        function measureRasterBounds(layer) {{
            var dup = null;
            try {{
                dup = layer.duplicate();
                dup.rasterize(RasterizeType.ENTIRELAYER);
                return boundsObject(dup.bounds);
            }} finally {{
                try {{
                    if (dup) dup.remove();
                }} catch (e) {{}}
            }}
        }}

        function rowToText(spec, domBounds, rasterBounds) {{
            var frameTop = spec.frameY;
            var frameBottom = spec.frameY + spec.h;
            return [
                "page=" + spec.pageKey,
                "id=" + spec.id,
                "w=" + spec.w,
                "h=" + spec.h,
                "dom_top_gap=" + (domBounds.top - frameTop),
                "dom_bottom_gap=" + (frameBottom - domBounds.bottom),
                "raster_top_gap=" + (rasterBounds.top - frameTop),
                "raster_bottom_gap=" + (frameBottom - rasterBounds.bottom),
                "dom_top=" + domBounds.top,
                "dom_bottom=" + domBounds.bottom,
                "raster_top=" + rasterBounds.top,
                "raster_bottom=" + rasterBounds.bottom
            ].join("|");
        }}

        function makeTextLayer(spec) {{
            var layer = scratch.artLayers.add();
            layer.kind = LayerKind.TEXT;
            layer.name = "probe_bubble_" + spec.id;
            var ti = layer.textItem;
            ti.kind = TextType.PARAGRAPHTEXT;
            ti.position = [new UnitValue(spec.frameX, "px"), new UnitValue(spec.frameY, "px")];
            ti.width = new UnitValue(spec.w, "px");
            ti.height = new UnitValue(spec.h, "px");
            ti.size = new UnitValue(spec.fontSize, "pt");
            ti.font = spec.fontName;
            ti.contents = spec.text;
            ti.justification = spec.justification;
            if (spec.leading !== null && spec.leading > 0) {{
                ti.autoLeading = false;
                ti.leading = new UnitValue(spec.leading, "pt");
            }} else {{
                ti.autoLeading = true;
            }}
            var c = new SolidColor();
            c.rgb.red = spec.color[0];
            c.rgb.green = spec.color[1];
            c.rgb.blue = spec.color[2];
            ti.color = c;
            return layer;
        }}

        for (var i = 0; i < specs.length; i++) {{
            var spec = specs[i];
            var textLayer = makeTextLayer(spec);
            var domBounds = measureDomBounds(textLayer);
            var rasterBounds = measureRasterBounds(textLayer);
            rows.push(rowToText(spec, domBounds, rasterBounds));
            textLayer.remove();
        }}

        return rows.join("\\n");
    }} finally {{
        try {{
            if (scratch) scratch.close(SaveOptions.DONOTSAVECHANGES);
        }} catch (e) {{}}
        app.preferences.rulerUnits = originalRuler;
        app.preferences.typeUnits = originalType;
    }}
}})();
""".strip()


def load_probe_bubbles(payload_path: str | Path) -> list[ProbeBubble]:
    payload = json.loads(Path(payload_path).read_text(encoding="utf-8"))
    bubbles: list[ProbeBubble] = []

    if "pages" in payload:
        for page in payload["pages"]:
            page_key = str(page.get("key") or page.get("page_key") or page.get("psd_path") or "page")
            for raw in page.get("bubbles", []):
                bubbles.append(_bubble_from_mapping(raw, page_key=page_key))
        return bubbles

    for raw in payload.get("bubbles", []):
        bubbles.append(_bubble_from_mapping(raw, page_key=str(raw.get("page_key", "page"))))
    return bubbles


def build_probe_jsx_by_page(bubbles: Iterable[ProbeBubble], padding: int = 64) -> "OrderedDict[str, str]":
    grouped = group_bubbles_by_page(bubbles)
    return OrderedDict(
        (page_key, build_page_probe_jsx(page_key, page_bubbles, padding=padding))
        for page_key, page_bubbles in grouped.items()
    )


def run_jsx_in_photoshop(jsx: str) -> str:
    try:
        import win32com.client  # type: ignore
    except ImportError as exc:
        raise RuntimeError("pywin32 is required to run Photoshop probes") from exc

    app = win32com.client.Dispatch("Photoshop.Application")
    return str(app.DoJavaScript(jsx) or "")


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Probe Photoshop text bounds in scratch documents.")
    parser.add_argument("payload", help="JSON payload with pages/bubbles to measure")
    parser.add_argument("--padding", type=int, default=64, help="Scratch document padding in pixels")
    parser.add_argument("--write-jsx", help="Write generated JSX bundle to this file")
    parser.add_argument("--run-photoshop", action="store_true", help="Execute probes through Photoshop COM")
    parser.add_argument("--out", help="Write Photoshop measurement rows to this file")
    args = parser.parse_args(argv)

    bubbles = load_probe_bubbles(args.payload)
    scripts = build_probe_jsx_by_page(bubbles, padding=args.padding)
    bundle = "\n\n".join(
        f"// ===== {page_key} =====\n{jsx}"
        for page_key, jsx in scripts.items()
    )

    if args.write_jsx:
        Path(args.write_jsx).write_text(bundle, encoding="utf-8")

    if args.run_photoshop:
        rows: list[str] = []
        for page_key, jsx in scripts.items():
            result = run_jsx_in_photoshop(jsx)
            if result:
                rows.append(result)
            else:
                rows.append(f"page={page_key}|no_result=1")
        output = "\n".join(rows)
        if args.out:
            Path(args.out).write_text(output, encoding="utf-8")
        else:
            print(output)
    elif not args.write_jsx:
        print(bundle)

    return 0


def _bubble_from_mapping(raw: dict, page_key: str) -> ProbeBubble:
    return ProbeBubble(
        id=int(raw.get("id", 0)),
        page_key=page_key,
        x=float(raw.get("x", 0.0)),
        y=float(raw.get("y", 0.0)),
        w=float(raw.get("w", raw.get("width", 100.0))),
        h=float(raw.get("h", raw.get("height", 100.0))),
        text=str(raw.get("text", raw.get("text_content", ""))),
        font_name=str(raw.get("font_name", raw.get("font", "ArialMT"))),
        font_size=float(raw.get("font_size", raw.get("computed_font_size", 24.0)) or 24.0),
        leading=_optional_float(raw.get("leading", raw.get("computed_leading"))),
        justification=str(raw.get("justification", "center")),
        color_hex=str(raw.get("color_hex", raw.get("text_color", "#000000"))),
    )


def _bubble_to_js_spec(bubble: ProbeBubble, frame_x: float, frame_y: float) -> str:
    rgb = _hex_to_rgb(bubble.color_hex)
    leading = "null" if bubble.leading is None else f"{float(bubble.leading):.4f}"
    return (
        "            {"
        f'"id":{int(bubble.id)},'
        f'"pageKey":{_jsx_string(bubble.page_key)},'
        f'"frameX":{frame_x:.4f},'
        f'"frameY":{frame_y:.4f},'
        f'"w":{float(bubble.w):.4f},'
        f'"h":{float(bubble.h):.4f},'
        f'"text":{_jsx_string(bubble.text)},'
        f'"fontName":{_jsx_string(bubble.font_name)},'
        f'"fontSize":{float(bubble.font_size):.4f},'
        f'"leading":{leading},'
        f'"justification":{_justification_js(bubble.justification)},'
        f'"color":[{rgb[0]},{rgb[1]},{rgb[2]}]'
        "}"
    )


def _jsx_string(value: str) -> str:
    normalized = str(value).replace("\r\n", "\n").replace("\r", "\n").replace("\n", "\r")
    escaped = (
        normalized
        .replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\r", "\\r")
        .replace("\t", "\\t")
    )
    return f'"{escaped}"'


def _justification_js(value: str) -> str:
    normalized = str(value or "center").lower()
    mapping = {
        "left": "Justification.LEFT",
        "center": "Justification.CENTER",
        "right": "Justification.RIGHT",
        "justify": "Justification.CENTERJUSTIFIED",
    }
    return mapping.get(normalized, "Justification.CENTER")


def _hex_to_rgb(value: str) -> tuple[int, int, int]:
    text = str(value or "#000000").strip().lstrip("#")
    if len(text) == 3:
        text = "".join(ch * 2 for ch in text)
    if len(text) != 6:
        return 0, 0, 0
    try:
        return int(text[0:2], 16), int(text[2:4], 16), int(text[4:6], 16)
    except ValueError:
        return 0, 0, 0


def _optional_float(value) -> Optional[float]:
    if value is None or value == "":
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


if __name__ == "__main__":
    raise SystemExit(main())
