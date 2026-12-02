# -*- coding: utf-8 -*-
"""
JSX Script Generator для Photoshop
Отдельная ответственность: генерация JSX скриптов
Принцип: Single Responsibility + Builder Pattern
"""

import math
import os
from typing import Optional, Dict, Any, List, TYPE_CHECKING

from utils.types_struct import BubbleData
from utils.text_presets import TextStyle, StrokeSettings, GlowSettings, GradientSettings
from utils.color_converter import ColorConverter
from .dpi_converter import DPIConverter
from .jsx_strategies import (
    IJSXBlockStrategy,
    StrokeBlockStrategy,
    GlowBlockStrategy,
    GradientBlockStrategy,
    TypographyBlockStrategy
)

if TYPE_CHECKING:
    from .jsx_strategies.stroke_strategy import StrokeBlockStrategy as StrokeStrategy


class JSXScriptGenerator:
    """
    Генератор JSX скриптов для Photoshop (REFACTORED).
    Использует Strategy Pattern для модульной генерации блоков.
    """
    
    def __init__(
        self, 
        dpi_converter: DPIConverter = None,
        strategies: List[IJSXBlockStrategy] = None
    ):
        """
        Args:
            dpi_converter: Конвертер DPI (опционально)
            strategies: Кастомные стратегии (опционально)
        """
        self._dpi_converter = dpi_converter or DPIConverter()
        
        # Инициализируем стратегии (Strategy Pattern)
        self._strategies = strategies or [
            StrokeBlockStrategy(),
            GlowBlockStrategy(),
            GradientBlockStrategy(),
            TypographyBlockStrategy(),
        ]
    
    def generate_text_layer_script(
        self,
        bubble: BubbleData,
        style: Optional[TextStyle] = None,
        document_dpi: float = 72.0
    ) -> str:
        """
        Генерирует полный JSX скрипт для создания текстового слоя.
        Конвертация координат и размера шрифта выполняется в JSX по doc.resolution.
        """
        # Валидация координат (FLOAT для точности + Clamping)
        def _safe_float_clamp(v, default=0.0, lo=0.0, hi=300000.0):
            try:
                val = float(v)
                if not math.isfinite(val):
                    return default
                return max(lo, min(hi, val))
            except (TypeError, ValueError):
                return default

        orig_x = _safe_float_clamp(getattr(bubble, 'x', 0.0), 0.0, 0.0, 300000.0)
        orig_y = _safe_float_clamp(getattr(bubble, 'y', 0.0), 0.0, 0.0, 300000.0)
        orig_w = _safe_float_clamp(getattr(bubble, 'w', 100.0), 100.0, 10.0, 10000.0)
        orig_h = _safe_float_clamp(getattr(bubble, 'h', 100.0), 100.0, 10.0, 10000.0)
        x = orig_x
        y = orig_y
        w = orig_w
        h = orig_h
        
        # Priority: Auto-Centered Coords > Manual/Detected (Preserve Float)
        auto_coords = getattr(bubble, 'auto_centered_coords', None)
        print(f"[JSX_GEN] Bubble {bubble.id} auto_coords: {auto_coords}")
        fixed_baseline_px = None
        
        # Priority: Computed Font > Style (Preserve Float)
        computed_sz = getattr(bubble, 'computed_font_size', None)
        font_sz = _safe_float_clamp(computed_sz, 30.0, 1.0, 500.0) if computed_sz else 30.0
        if not computed_sz and style:
            font_sz = _safe_float_clamp(getattr(style, 'font_size', 30.0), 30.0, 1.0, 500.0)
        
        # Минимальный conv только для стратегий (legacy compatibility)
        ratio = 72.0 / document_dpi
        conv = {'ratio': ratio}
        should_force_leading = bool(
            style and getattr(style, "leading", "auto") not in (None, "auto")
        )
        auto_mode = str(auto_coords.get("mode", "")) if isinstance(auto_coords, dict) else ""
        use_final_frame_coords = auto_mode in ("fast_alt_frame", "mask_center", "detection_center")
        use_photoshop_auto_center = bool(auto_coords and not should_force_leading and not use_final_frame_coords)
        if auto_coords:
            if 'x' in auto_coords:
                x = _safe_float_clamp(auto_coords['x'], x)
            if 'w' in auto_coords:
                w = _safe_float_clamp(auto_coords['w'], w)
            if not use_photoshop_auto_center or use_final_frame_coords:
                if 'y' in auto_coords:
                    y = _safe_float_clamp(auto_coords['y'], y)
                if 'h' in auto_coords:
                    h = _safe_float_clamp(auto_coords['h'], h)
                fixed_baseline_px = auto_coords.get('fixed_baseline_px')

        # Собираем блоки скрипта
        base_blocks = [
            self._generate_header(),
            self._generate_variables_in_jsx(
                bubble, x, y, w, h, font_sz, include_computed_leading=should_force_leading
            ),
            self._generate_text_layer_base(bubble, style, conv, use_pt_vars=True),
        ]
        computed_leading = getattr(bubble, "computed_leading", None)
        if should_force_leading and computed_leading is not None and computed_leading > 0:
            base_blocks.append(self._generate_computed_leading_block(computed_leading))
        # Apply Fixed First Baseline immediately after layer creation
        if fixed_baseline_px is not None:
            base_blocks.append(self._generate_fixed_baseline_block(fixed_baseline_px))
        blocks = base_blocks

        # === EFFECTS APPLICATION (MERGED) ===
        # We accumulate all effects into a single layerEffects descriptor
        
        # 1. Initialize layerEffects container
        effects_header = """
        // === APPLY EFFECTS ===
        doc.activeLayer = textLayer;
        var layerEffects = new ActionDescriptor();
        layerEffects.putUnitDouble(stringIDToTypeID("scale"), stringIDToTypeID("percentUnit"), 100.0);
        var effectsEnabled = false;
        """.strip()
        
        blocks.append(effects_header)

        # 2. Typography (Properties) - Applied directly to textItem, not layerEffects
        if style:
            for strategy in self._strategies:
                if isinstance(strategy, TypographyBlockStrategy) and strategy.is_applicable(style):
                    jsx_block = strategy.generate(style, None)
                    if jsx_block:
                        blocks.append(jsx_block)
                    break
        if use_photoshop_auto_center:
            raw_text = str(getattr(bubble, "text_content", "") or "")
            line_count = max(1, len(raw_text.replace("\r\n", "\n").replace("\r", "\n").split("\n")))
            blocks.append(self._generate_auto_leading_centering_block(orig_y, orig_h, line_count, font_sz))
        
        # 3. Layer Effects (Stroke, Glow, Gradient) - Appended to layerEffects
        
        # STROKE / DOUBLE STROKE
        # A preset remains the primary stroke override. The detected second
        # ring is still exported around it when its colour is actually distinct.
        style_stroke = getattr(style, 'stroke', None)
        style_stroke_active = bool(style_stroke and getattr(style_stroke, 'enabled', False))
        primary_active = style_stroke_active or bool(getattr(bubble, 'stroke_enabled', False))
        double_active = bool(
            getattr(bubble, 'double_stroke_enabled', False)
            and float(getattr(bubble, 'double_stroke_width', 0.0) or 0.0) > 0.0
        )

        primary_color = (
            getattr(style_stroke, 'color_hex', None)
            if style_stroke_active
            else getattr(bubble, 'stroke_color', None)
        )
        double_color = getattr(bubble, 'double_stroke_color', None)
        adjacent_colors_differ = self._normalized_hex(primary_color) != self._normalized_hex(double_color)

        stroke_block = ""
        if primary_active and double_active and adjacent_colors_differ:
            stroke_block = self._generate_double_stroke_effect(
                bubble, style_stroke if style_stroke_active else None
            )
        elif primary_active:
            stroke_block = (
                self._generate_stroke_from_style(style_stroke)
                if style_stroke_active
                else self._generate_stroke_effect(bubble)
            )
        elif double_active:
            # A lone outer ring is semantically just one visible stroke.
            stroke_block = self._generate_promoted_double_stroke_effect(bubble)

        if stroke_block:
            blocks.append(stroke_block)
            blocks.append("effectsEnabled = true;")
             
        # GLOW
        style_glow = getattr(style, 'glow', None)
        style_glow_active = style_glow and getattr(style_glow, 'enabled', False)
        if style_glow_active:
             blk = self._generate_glow_from_style(style_glow)
             if blk: 
                 blocks.append(blk)
                 blocks.append("effectsEnabled = true;")
        elif bubble.glow_enabled:
             blk = self._generate_glow_effect(bubble)
             if blk: 
                 blocks.append(blk)
                 blocks.append("effectsEnabled = true;")
             
        # GRADIENT
        style_grad = getattr(style, 'gradient', None)
        style_grad_active = style_grad and getattr(style_grad, 'enabled', False)
        if style_grad_active:
             blk = self._generate_gradient_from_style(style_grad)
             if blk: 
                 blocks.append(blk)
                 blocks.append("effectsEnabled = true;")
        elif bubble.gradient_enabled:
             blk = self._generate_gradient_effect(bubble)
             if blk: 
                 blocks.append(blk)
                 blocks.append("effectsEnabled = true;")
        
        # 4. Final Execution of Effects
        effects_footer = """
        if (effectsEnabled) {
            var effectsMainDesc = new ActionDescriptor();
            var effectsRef = new ActionReference();
            effectsRef.putProperty(stringIDToTypeID("property"), stringIDToTypeID("layerEffects"));
            effectsRef.putEnumerated(stringIDToTypeID("layer"), stringIDToTypeID("ordinal"), stringIDToTypeID("targetEnum"));
            effectsMainDesc.putReference(stringIDToTypeID("null"), effectsRef);
            effectsMainDesc.putObject(stringIDToTypeID("to"), stringIDToTypeID("layerEffects"), layerEffects);
            executeAction(stringIDToTypeID("set"), effectsMainDesc, DialogModes.NO);
        }
        """.strip()
        blocks.append(effects_footer)
        
        blocks.append(self._generate_footer())
        
        # Фильтруем пустые блоки и соединяем
        script = "\n\n".join([b for b in blocks if b])
        return script
    
    def _generate_header(self) -> str:
        """Генерирует заголовок JSX: doc + resolution и коэффициенты."""
        return """
// Auto-generated JSX script for Photoshop
// Generated by Manhwa Helper (Refactored Architecture)
(function() {
    var originalRuler = app.preferences.rulerUnits;
    var originalType = app.preferences.typeUnits;
    var originalBaseUnit = UnitValue.baseUnit;

    try {
        app.preferences.rulerUnits = Units.PIXELS;
        app.preferences.typeUnits = TypeUnits.POINTS;

        var doc = app.activeDocument;
        var res = doc.resolution;
        
        var coordRatio = 72 / res;
        var ratio = coordRatio; 

        """.strip()

    def _generate_variables_in_jsx(
        self,
        bubble: BubbleData,
        x: float,
        y: float,
        w: float,
        h: float,
        font_px: float,
        include_computed_leading: bool = False,
    ) -> str:
        """Переменные: координаты и размер шрифта в ПИКСЕЛЯХ (FLOAT)."""
        leading = getattr(bubble, "computed_leading", None) if include_computed_leading else None
        leading_val = f"{leading:.4f}" if leading is not None else "null"
        
        print(f"[JSX] Bubble {bubble.id} coords (px): x={x:.2f}, y={y:.2f}, w={w:.2f}, h={h:.2f}, font_px={font_px:.2f}, leading={leading_val}")
        return f"""
        // Inputs in pixels (preserved as float for precision)
        var x = {x:.4f};
        var y = {y:.4f};
        var w = {w:.4f};
        var h = {h:.4f};
        var font_px = {font_px:.4f};
        var leading_val = {leading_val};
        """.strip()

    def _generate_fixed_baseline_block(self, fixed_baseline_px: float) -> str:
        """Applies Fixed First Baseline via ActionManager on the active text layer.
        
        fixed_baseline_px is authored in canvas pixels. Photoshop's fixed
        baseline field is a point value, so JSX converts it with coordRatio.
        """
        return f"""
        // === Fixed First Baseline ===
        doc.activeLayer = textLayer;
        (function() {{
            try {{
                var fixedBlPt = {fixed_baseline_px:.4f} * coordRatio;
                var idSet = stringIDToTypeID("set");
                var ref = new ActionReference();
                ref.putEnumerated(
                    charIDToTypeID("TxLr"),
                    charIDToTypeID("Ordn"),
                    charIDToTypeID("Trgt")
                );
                var dsc = new ActionDescriptor();
                dsc.putReference(charIDToTypeID("null"), ref);
                var tld = new ActionDescriptor();
                tld.putEnumerated(
                    stringIDToTypeID("firstBaselineKind"),
                    stringIDToTypeID("firstBaselineKind"),
                    stringIDToTypeID("firstBaselineFixed")
                );
                tld.putUnitDouble(
                    stringIDToTypeID("firstBaselineMinimum"),
                    charIDToTypeID("#Pnt"),
                    fixedBlPt
                );
                dsc.putObject(charIDToTypeID("T   "), charIDToTypeID("TxLr"), tld);
                executeAction(idSet, dsc, DialogModes.NO);
            }} catch(e) {{
                $.writeln("[FixedBaseline] AM error: " + e.message + " (val=" + {fixed_baseline_px:.4f} + ")");
            }}
        }})();
        """.strip()

    def _generate_computed_leading_block(self, computed_leading_pt: float) -> str:
        """Forces explicit leading via ActionManager.

        Photoshop often ignores DOM assignments like `textItem.leading` on
        paragraph text and silently keeps autoLeading enabled. The AM path is
        the reliable way to lock the exported layer to our Python-computed line
        spacing so centering math stays in sync with the actual PS layout.
        """
        return f"""
        // === Computed Leading Override ===
        doc.activeLayer = textLayer;
        (function() {{
            try {{
                var idSet = stringIDToTypeID("set");
                var desc = new ActionDescriptor();
                var ref = new ActionReference();
                ref.putProperty(stringIDToTypeID("property"), stringIDToTypeID("textStyle"));
                ref.putEnumerated(
                    stringIDToTypeID("textLayer"),
                    stringIDToTypeID("ordinal"),
                    stringIDToTypeID("targetEnum")
                );
                desc.putReference(stringIDToTypeID("null"), ref);

                var styleDesc = new ActionDescriptor();
                styleDesc.putBoolean(stringIDToTypeID("autoLeading"), false);
                styleDesc.putUnitDouble(
                    stringIDToTypeID("leading"),
                    stringIDToTypeID("pointsUnit"),
                    {computed_leading_pt:.4f}
                );
                desc.putObject(stringIDToTypeID("to"), stringIDToTypeID("textStyle"), styleDesc);
                executeAction(idSet, desc, DialogModes.NO);
            }} catch(e) {{
                try {{
                    textItem.autoLeading = false;
                    textItem.leading = new UnitValue({computed_leading_pt:.4f}, 'pt');
                }} catch(e2) {{}}
            }}
        }})();
        """.strip()

    def _generate_auto_leading_centering_block(
        self,
        bubble_y_pt: float,
        bubble_h_pt: float,
        line_count: int,
        font_px: float,
    ) -> str:
        """Center real Photoshop ink bounds for auto-leading paragraph text.

        For presets that keep Photoshop's built-in Auto Leading, Python cannot
        reliably predict the final vertical ink position. Instead we let
        Photoshop create the layer, read the actual boundingBox, and move the
        paragraph frame so that the rendered text volume is centered inside the
        original bubble rectangle.
        """
        return f"""
        // === Auto Leading Centering ===
        doc.activeLayer = textLayer;
        (function() {{
            function _measureRasterBoundsPx(layer, maximumRadiusPx) {{
                var dup = null;
                try {{
                    dup = layer.duplicate();
                    dup.rasterize(RasterizeType.ENTIRELAYER);
                    if (maximumRadiusPx && maximumRadiusPx > 0) {{
                        dup.applyMaximum(maximumRadiusPx);
                    }}
                    var b = dup.bounds;
                    return {{
                        top: b[1].as('px'),
                        bottom: b[3].as('px')
                    }};
                }} finally {{
                    try {{
                        if (dup) dup.remove();
                    }} catch (e) {{}}
                }}
            }}
            var mhFrameTopPx = y;
            var mhFrameHeightPx = h;
            function _applyFrame(topPx, heightPx) {{
                mhFrameTopPx = topPx;
                mhFrameHeightPx = heightPx;
                textItem.position = [
                    new UnitValue(x, 'px'),
                    new UnitValue(topPx, 'px')
                ];
                textItem.height = new UnitValue(heightPx * coordRatio, 'pt');
            }}
            try {{
                var bubbleTopPx = {bubble_y_pt:.4f};
                var bubbleHeightPx = {bubble_h_pt:.4f};
                var lineCount = {int(line_count)};
                var fontPx = {font_px:.4f};
                var bubbleMidPx = bubbleTopPx + (bubbleHeightPx / 2.0);
                var desiredPadPx = 2.0;
                var opticalRadiusPx = 1;

                // Pass 1: center the actually rendered raster inside the bubble
                // while still using the original paragraph frame.
                var raster1 = _measureRasterBoundsPx(textLayer, 0);
                var raster1HeightPx = Math.max(1.0, raster1.bottom - raster1.top);
                var raster1MidPx = (raster1.top + raster1.bottom) / 2.0;
                var currentFrameTopPx = mhFrameTopPx;
                var centeredFrameTopPx = currentFrameTopPx + (bubbleMidPx - raster1MidPx);
                _applyFrame(centeredFrameTopPx, bubbleHeightPx);

                // Pass 2+: iteratively reduce the *actual* visible top/bottom
                // gaps to the target pad. This is closer to manual Alt-drag
                // behaviour than inferring height from bounding metrics.
                var prevRasterHeightPx = raster1HeightPx;
                for (var pass = 0; pass < 5; pass++) {{
                    var raster = _measureRasterBoundsPx(textLayer, 0);
                    var rasterHeightPx = Math.max(1.0, raster.bottom - raster.top);
                    var frameTopPx = mhFrameTopPx;
                    var frameHeightPx = mhFrameHeightPx;
                    var frameBottomPx = frameTopPx + frameHeightPx;
                    var topGapPx = raster.top - frameTopPx;
                    var bottomGapPx = frameBottomPx - raster.bottom;

                    var shrinkTopPx = Math.max(0.0, topGapPx - desiredPadPx);
                    var shrinkBottomPx = Math.max(0.0, bottomGapPx - desiredPadPx);
                    if (shrinkTopPx < 0.25 && shrinkBottomPx < 0.25) {{
                        break;
                    }}

                    var newTopPx = frameTopPx + shrinkTopPx;
                    var newHeightPx = frameHeightPx - shrinkTopPx - shrinkBottomPx;
                    if (lineCount <= 1) {{
                        newHeightPx = Math.max(newHeightPx, fontPx * 0.72);
                    }}
                    _applyFrame(newTopPx, newHeightPx);

                    var rasterAfter = _measureRasterBoundsPx(textLayer, 0);
                    var rasterAfterHeightPx = Math.max(1.0, rasterAfter.bottom - rasterAfter.top);
                    if (rasterAfterHeightPx + 1.0 < prevRasterHeightPx) {{
                        // We clipped or reflowed the text. Back off a little and stop.
                        _applyFrame(newTopPx - 1.0, Math.min(bubbleHeightPx, newHeightPx + (prevRasterHeightPx - rasterAfterHeightPx) + 3.0));
                        break;
                    }}
                    prevRasterHeightPx = rasterAfterHeightPx;
                }}

                // Final pass: cap the *bottom* visible gap directly. Photoshop's
                // paragraph text often reports a slightly negative/overshooting
                // top gap, so enforcing a symmetric (top+bottom) minimum height
                // leaves visible air at the bottom on multi-line bubbles.
                var finalRaster = _measureRasterBoundsPx(textLayer, 0);
                var finalFrameTopPx = mhFrameTopPx;
                var finalFrameHeightPx = mhFrameHeightPx;
                var finalBottomGapPx = (finalFrameTopPx + finalFrameHeightPx) - finalRaster.bottom;
                if (finalBottomGapPx > desiredPadPx + 0.25) {{
                    var safeRasterHeightPx = Math.max(1.0, finalRaster.bottom - finalRaster.top);
                    var cappedHeightPx = finalFrameHeightPx - (finalBottomGapPx - desiredPadPx);
                    if (lineCount <= 1) {{
                        cappedHeightPx = Math.max(cappedHeightPx, fontPx * 0.72);
                    }}
                    _applyFrame(finalFrameTopPx, cappedHeightPx);

                    var capRaster = _measureRasterBoundsPx(textLayer);
                    var capRasterHeightPx = Math.max(1.0, capRaster.bottom - capRaster.top);
                    if (capRasterHeightPx + 0.5 < safeRasterHeightPx) {{
                        _applyFrame(finalFrameTopPx, finalFrameHeightPx);
                    }}
                }}

                // Optical bottom pass: Photoshop lets the paragraph frame intrude
                // slightly into very thin descender tails. Measuring the full
                // raster bottom keeps visible air under lines like "...пострадала."
                // so we shrink one extra step against a lightly contracted
                // ("optical") raster bound.
                var opticalRaster = _measureRasterBoundsPx(textLayer, opticalRadiusPx);
                var opticalFrameTopPx = mhFrameTopPx;
                var opticalFrameHeightPx = mhFrameHeightPx;
                var opticalBottomGapPx = (opticalFrameTopPx + opticalFrameHeightPx) - opticalRaster.bottom;
                if (opticalBottomGapPx > desiredPadPx + 0.25) {{
                    var rawRasterBeforeOptical = _measureRasterBoundsPx(textLayer, 0);
                    var safeRawHeightPx = Math.max(1.0, rawRasterBeforeOptical.bottom - rawRasterBeforeOptical.top);
                    var opticalHeightPx = opticalFrameHeightPx - (opticalBottomGapPx - desiredPadPx);
                    if (lineCount <= 1) {{
                        opticalHeightPx = Math.max(opticalHeightPx, fontPx * 0.72);
                    }}
                    _applyFrame(opticalFrameTopPx, opticalHeightPx);

                    var rawRasterAfterOptical = _measureRasterBoundsPx(textLayer, 0);
                    var rawAfterHeightPx = Math.max(1.0, rawRasterAfterOptical.bottom - rawRasterAfterOptical.top);
                    if (rawAfterHeightPx + 0.5 < safeRawHeightPx) {{
                        _applyFrame(opticalFrameTopPx, opticalFrameHeightPx);
                    }}
                }}
            }} catch(e) {{
                $.writeln("[AutoLeadingCenter] error: " + e.message);
            }}
        }})();
        """.strip()


    def _generate_variables(self, bubble: BubbleData, conv: Dict) -> str:
        """Legacy helper"""
        return "" # Not used anymore
    
    def _generate_text_layer_base(self, bubble: BubbleData, style: Optional[TextStyle], conv: Dict, use_pt_vars: bool = False) -> str:
        """Генерирует базовый текстовый слой."""
        pos_x, pos_y, width, height, font_var = ("x", "y", "w", "h", "font_px")
        
        # Computed leading support
        computed_leading = getattr(bubble, 'computed_leading', None)
        leading_val = f"{computed_leading:.4f}" if computed_leading else "null"


        raw = str(bubble.text_content or "...").strip()
        if raw.startswith("*"):
            raw = raw[1:].lstrip()
        normalized_text = (raw or "...").replace('\r\n', '\n').replace('\r', '\n')
        text_escaped = (normalized_text
            .replace('\\', '\\\\')
            .replace('"', '\\"')
            .replace('\n', '\\r')
            .replace('\t', '\\t'))
        for c in ('\x00', '\x01', '\x02', '\x03', '\x04', '\x05', '\x06', '\x07',
                  '\x0b', '\x0c', '\x0e', '\x0f', '\x10', '\x11', '\x12', '\x13',
                  '\x14', '\x15', '\x16', '\x17', '\x18', '\x19', '\x1a', '\x1b',
                  '\x1c', '\x1d', '\x1e', '\x1f'):
            text_escaped = text_escaped.replace(c, '')

        layer_name = " ".join(normalized_text.split())[:240] or "empty text"
        layer_name_escaped = layer_name.replace('\\', '\\\\').replace('"', '\\"')

        # Font handling
        font_name = getattr(style, "font_name", None)
        if not font_name and hasattr(style, "font_path"):
            # Extract filename without extension as font name fallback
            font_name = os.path.splitext(os.path.basename(style.font_path))[0]
        
        font_name = (font_name or "ArialMT").replace('\\', '\\\\').replace('"', "'")
        if style:
            text_color_hex = bubble.text_color if (bubble.text_color and bubble.text_color != "#000000") else style.color_hex
            justification = style.justification
        else:
            font_name = (bubble.font_family or "ArialMT").replace('\\', '\\\\').replace('"', "'")
            text_color_hex = bubble.text_color or "#000000"
            justification = "center"

        rgb = ColorConverter.hex_to_rgb(text_color_hex)
        
        justification_map = {
            "left": "Justification.LEFT",
            "center": "Justification.CENTER",
            "right": "Justification.RIGHT",
            "justify": "Justification.CENTERJUSTIFIED"
        }
        jsx_just = justification_map.get(justification, "Justification.CENTER")

        return f"""
        // Create or get "Extension_export" group
        var exportGroup;
        try {{
            exportGroup = doc.layerSets.getByName("Extension_export");
        }} catch(e) {{
            exportGroup = doc.layerSets.add();
            exportGroup.name = "Extension_export";
        }}

        // Create text layer in the group
        var textLayer = exportGroup.artLayers.add();
        textLayer.kind = LayerKind.TEXT;
        textLayer.name = "{layer_name_escaped}";

        var textItem = textLayer.textItem;

        // ВАЖНО: Для PARAGRAPHTEXT сначала устанавливаем kind, потом координаты
        textItem.kind = TextType.PARAGRAPHTEXT;
        
        // CRITICAL PPI CONTRACT - DO NOT CHANGE WITHOUT A 350 PPI PHOTOSHOP SMOKE TEST.
        // x/y are Photoshop pixel coordinates. Paragraph frame w/h are authored
        // in pixels, but Photoshop's paragraph engine stores BoxBounds in points;
        // raw px at 350 PPI silently expands the frame by doc.resolution / 72.
        // Convert only paragraph frame size. Font size and leading are already
        // typography points from text_form_service/style presets; converting
        // them again makes high-PPI exports visibly tiny.
        textItem.position = [new UnitValue({pos_x}, 'px'), new UnitValue({pos_y}, 'px')];
        textItem.width = new UnitValue({width} * coordRatio, 'pt');
        textItem.height = new UnitValue({height} * coordRatio, 'pt');

        textItem.size = new UnitValue({font_var}, 'pt');
        textItem.font = "{font_name}";
        
        // Text content
        textItem.contents = "{text_escaped}";
        
        // Justification
        textItem.justification = {jsx_just};
        
        // Leading Synchronization (Unified)
        var compLeading = {leading_val};
        if (compLeading !== null && compLeading > 0) {{
            textItem.autoLeading = false;
            textItem.leading = new UnitValue(compLeading, 'pt');
        }} else if (textItem.kind == TextType.PARAGRAPHTEXT) {{
            textItem.autoLeading = true;
        }}
        
            var textColor = new SolidColor();
        textColor.rgb.red = {rgb[0]};
        textColor.rgb.green = {rgb[1]};
        textColor.rgb.blue = {rgb[2]};
        textItem.color = textColor;
        """.strip()
    
    def _generate_typography(self, style: TextStyle, ratio: float) -> str:
        """Генерирует типографские настройки"""
        # Note: TypographyBlockStrategy is used preferably. This method is here for compatibility.
        if not style:
            return ""
        
        blocks = []
        if style.faux_bold or style.faux_italic:
            blocks.append(f"""
        textItem.fauxBold = {str(style.faux_bold).lower()};
        textItem.fauxItalic = {str(style.faux_italic).lower()};
            """.strip())
        
        if style.tracking != 0:
            blocks.append(f"textItem.tracking = {style.tracking};")
        
        if style.horizontal_scale != 100 or style.vertical_scale != 100:
            blocks.append(f"""
        textItem.horizontalScale = {style.horizontal_scale};
        textItem.verticalScale = {style.vertical_scale};
            """.strip())
        
        if style.leading and style.leading != "auto":
            # ratio not calculated in Python now, this is legacy method usually not called in new logic
            blocks.append(f"""
        textItem.autoLeading = false;
        textItem.leading = new UnitValue({float(style.leading)} * ratio, 'pt');
            """.strip())
        
        return "\n".join(blocks)
    
    def _generate_stroke_effect(self, bubble: BubbleData) -> str:
        """Генерирует эффект обводки (DETECTED)"""
        rgb = ColorConverter.hex_to_rgb(bubble.stroke_color)
        stroke_width = self._bounded_px(getattr(bubble, "stroke_width", 0.0), 128.0)
        
        return f"""
        // Stroke effect (Detected)
        var strokeWidthPx = {stroke_width};
        
        var strokeDesc = new ActionDescriptor();
        strokeDesc.putBoolean(stringIDToTypeID("enabled"), true);
        strokeDesc.putUnitDouble(stringIDToTypeID("size"), stringIDToTypeID("pixelsUnit"), strokeWidthPx);
        strokeDesc.putUnitDouble(stringIDToTypeID("opacity"), stringIDToTypeID("percentUnit"), {float(bubble.stroke_opacity)});
        
        var colorDesc = new ActionDescriptor();
        colorDesc.putDouble(stringIDToTypeID("red"), {rgb[0]});
        colorDesc.putDouble(stringIDToTypeID("green"), {rgb[1]});
        colorDesc.putDouble(stringIDToTypeID("blue"), {rgb[2]});
        strokeDesc.putObject(stringIDToTypeID("color"), stringIDToTypeID("RGBColor"), colorDesc);
        strokeDesc.putEnumerated(stringIDToTypeID("style"), stringIDToTypeID("frameStyle"), stringIDToTypeID("outsetFrame"));
        strokeDesc.putEnumerated(stringIDToTypeID("paintType"), stringIDToTypeID("frameFill"), stringIDToTypeID("solidColor"));
        
        layerEffects.putObject(stringIDToTypeID("frameFX"), stringIDToTypeID("frameFX"), strokeDesc);
        """.strip()

    @staticmethod
    def _normalized_hex(color: Any) -> str:
        """Normalize a colour solely for adjacent-effect equality checks."""
        value = str(color or "").strip().lstrip("#").upper()
        if len(value) == 3:
            value = "".join(ch * 2 for ch in value)
        return value

    @staticmethod
    def _bounded_px(value: Any, maximum: float) -> float:
        try:
            parsed = float(value or 0.0)
        except (TypeError, ValueError):
            parsed = 0.0
        if not math.isfinite(parsed):
            parsed = 0.0
        return max(0.0, min(float(maximum), parsed))

    def _generate_double_stroke_effect(
        self,
        bubble: BubbleData,
        primary_style: Optional[StrokeSettings] = None,
    ) -> str:
        """Export two Photoshop strokes with a cumulative outer width."""
        if primary_style is not None:
            inner_color = getattr(primary_style, "color_hex", None) or "FFFFFF"
            inner_width = getattr(primary_style, "size", 0.0)
            inner_opacity = float(getattr(primary_style, "opacity", 100.0) or 100.0)
        else:
            inner_color = getattr(bubble, "stroke_color", None) or "FFFFFF"
            inner_width = getattr(bubble, "stroke_width", 0.0)
            inner_opacity = float(getattr(bubble, "stroke_opacity", 100.0) or 100.0)

        outer_color = getattr(bubble, "double_stroke_color", None) or "000000"
        inner_width = self._bounded_px(inner_width, 128.0)
        outer_visible_width = self._bounded_px(
            getattr(bubble, "double_stroke_width", 0.0), 128.0,
        )
        outer_opacity = float(getattr(bubble, "double_stroke_opacity", 100.0) or 100.0)
        outer_total_width = min(256.0, inner_width + outer_visible_width)
        inner_rgb = ColorConverter.hex_to_rgb(inner_color)
        outer_rgb = ColorConverter.hex_to_rgb(outer_color)

        return f"""
        // Double stroke effect (Detected; outer first, inner second)
        var innerStrokeWidthPx = {inner_width};
        var outerStrokeWidthPx = {outer_total_width};
        var frameFXList = new ActionList();

        var outerStrokeDesc = new ActionDescriptor();
        outerStrokeDesc.putBoolean(stringIDToTypeID("enabled"), true);
        outerStrokeDesc.putUnitDouble(stringIDToTypeID("size"), stringIDToTypeID("pixelsUnit"), outerStrokeWidthPx);
        outerStrokeDesc.putUnitDouble(stringIDToTypeID("opacity"), stringIDToTypeID("percentUnit"), {outer_opacity});
        outerStrokeDesc.putEnumerated(stringIDToTypeID("style"), stringIDToTypeID("frameStyle"), stringIDToTypeID("outsetFrame"));
        outerStrokeDesc.putEnumerated(stringIDToTypeID("paintType"), stringIDToTypeID("frameFill"), stringIDToTypeID("solidColor"));
        var outerStrokeColor = new ActionDescriptor();
        outerStrokeColor.putDouble(stringIDToTypeID("red"), {outer_rgb[0]});
        outerStrokeColor.putDouble(stringIDToTypeID("green"), {outer_rgb[1]});
        outerStrokeColor.putDouble(stringIDToTypeID("blue"), {outer_rgb[2]});
        outerStrokeDesc.putObject(stringIDToTypeID("color"), stringIDToTypeID("RGBColor"), outerStrokeColor);
        frameFXList.putObject(stringIDToTypeID("frameFX"), outerStrokeDesc);

        var innerStrokeDesc = new ActionDescriptor();
        innerStrokeDesc.putBoolean(stringIDToTypeID("enabled"), true);
        innerStrokeDesc.putUnitDouble(stringIDToTypeID("size"), stringIDToTypeID("pixelsUnit"), innerStrokeWidthPx);
        innerStrokeDesc.putUnitDouble(stringIDToTypeID("opacity"), stringIDToTypeID("percentUnit"), {inner_opacity});
        innerStrokeDesc.putEnumerated(stringIDToTypeID("style"), stringIDToTypeID("frameStyle"), stringIDToTypeID("outsetFrame"));
        innerStrokeDesc.putEnumerated(stringIDToTypeID("paintType"), stringIDToTypeID("frameFill"), stringIDToTypeID("solidColor"));
        var innerStrokeColor = new ActionDescriptor();
        innerStrokeColor.putDouble(stringIDToTypeID("red"), {inner_rgb[0]});
        innerStrokeColor.putDouble(stringIDToTypeID("green"), {inner_rgb[1]});
        innerStrokeColor.putDouble(stringIDToTypeID("blue"), {inner_rgb[2]});
        innerStrokeDesc.putObject(stringIDToTypeID("color"), stringIDToTypeID("RGBColor"), innerStrokeColor);
        frameFXList.putObject(stringIDToTypeID("frameFX"), innerStrokeDesc);

        layerEffects.putList(stringIDToTypeID("frameFXMulti"), frameFXList);
        """.strip()

    def _generate_promoted_double_stroke_effect(self, bubble: BubbleData) -> str:
        """Export a detected lone second ring as one ordinary stroke."""
        rgb = ColorConverter.hex_to_rgb(getattr(bubble, "double_stroke_color", None) or "000000")
        width = self._bounded_px(getattr(bubble, "double_stroke_width", 0.0), 128.0)
        opacity = float(getattr(bubble, "double_stroke_opacity", 100.0) or 100.0)
        return f"""
        // Lone detected outer ring promoted to a single stroke
        var strokeDesc = new ActionDescriptor();
        strokeDesc.putBoolean(stringIDToTypeID("enabled"), true);
        strokeDesc.putUnitDouble(stringIDToTypeID("size"), stringIDToTypeID("pixelsUnit"), {width});
        strokeDesc.putUnitDouble(stringIDToTypeID("opacity"), stringIDToTypeID("percentUnit"), {opacity});
        strokeDesc.putEnumerated(stringIDToTypeID("style"), stringIDToTypeID("frameStyle"), stringIDToTypeID("outsetFrame"));
        strokeDesc.putEnumerated(stringIDToTypeID("paintType"), stringIDToTypeID("frameFill"), stringIDToTypeID("solidColor"));
        var strokeColorDesc = new ActionDescriptor();
        strokeColorDesc.putDouble(stringIDToTypeID("red"), {rgb[0]});
        strokeColorDesc.putDouble(stringIDToTypeID("green"), {rgb[1]});
        strokeColorDesc.putDouble(stringIDToTypeID("blue"), {rgb[2]});
        strokeDesc.putObject(stringIDToTypeID("color"), stringIDToTypeID("RGBColor"), strokeColorDesc);
        layerEffects.putObject(stringIDToTypeID("frameFX"), stringIDToTypeID("frameFX"), strokeDesc);
        """.strip()
    
    def _generate_glow_effect(self, bubble: BubbleData) -> str:
        """Генерирует эффект свечения (DETECTED)"""
        rgb = ColorConverter.hex_to_rgb(bubble.glow_color)
        glow_size = self._bounded_px(getattr(bubble, "glow_size", 0.0), 250.0)
        
        return f"""
        // Glow effect (Detected)
        var glowSizePx = {glow_size};
        
        var glowDesc = new ActionDescriptor();
        glowDesc.putBoolean(stringIDToTypeID("enabled"), true);
        glowDesc.putUnitDouble(stringIDToTypeID("blur"), stringIDToTypeID("pixelsUnit"), glowSizePx);
        glowDesc.putUnitDouble(stringIDToTypeID("opacity"), stringIDToTypeID("percentUnit"), {float(bubble.glow_opacity)});
        glowDesc.putUnitDouble(stringIDToTypeID("chokeMatte"), stringIDToTypeID("percentUnit"), {float(bubble.glow_spread)});
        glowDesc.putEnumerated(stringIDToTypeID("mode"), stringIDToTypeID("blendMode"), stringIDToTypeID("normal"));
        
        var glowColor = new ActionDescriptor();
        glowColor.putDouble(stringIDToTypeID("red"), {rgb[0]});
        glowColor.putDouble(stringIDToTypeID("green"), {rgb[1]});
        glowColor.putDouble(stringIDToTypeID("blue"), {rgb[2]});
        glowDesc.putObject(stringIDToTypeID("color"), stringIDToTypeID("RGBColor"), glowColor);
        
        layerEffects.putObject(stringIDToTypeID("outerGlow"), stringIDToTypeID("outerGlow"), glowDesc);
        """.strip()
    
    def _generate_gradient_effect(self, bubble: BubbleData) -> str:
        """Генерирует градиент overlay (DETECTED)"""
        rgb1 = ColorConverter.hex_to_rgb(bubble.gradient_color1)
        rgb2 = ColorConverter.hex_to_rgb(bubble.gradient_color2)
        angle = float(bubble.gradient_angle) # Raw angle, correct for PS usually
        
        return f"""
        // Gradient overlay effect (Detected)
        
        var gradDesc = new ActionDescriptor();
        gradDesc.putBoolean(stringIDToTypeID("enabled"), true);
        gradDesc.putUnitDouble(stringIDToTypeID("opacity"), stringIDToTypeID("percentUnit"), {float(bubble.gradient_opacity)});
        gradDesc.putUnitDouble(stringIDToTypeID("angle"), stringIDToTypeID("angleUnit"), {angle:.2f});
        gradDesc.putUnitDouble(stringIDToTypeID("scale"), stringIDToTypeID("percentUnit"), 100.000000);
        gradDesc.putEnumerated(stringIDToTypeID("mode"), stringIDToTypeID("blendMode"), stringIDToTypeID("normal"));
        
        var gDef = new ActionDescriptor();
        gDef.putString(stringIDToTypeID("name"), "AI_Detector_Gradient");
        gDef.putEnumerated(stringIDToTypeID("gradientForm"), stringIDToTypeID("gradientForm"), stringIDToTypeID("customStops"));
        gDef.putDouble(stringIDToTypeID("interfaceIconFrameDimmed"), 4096.0);
        
        var clrs = new ActionList();
        var c1 = new ActionDescriptor();
        var col1 = new ActionDescriptor();
        col1.putDouble(stringIDToTypeID("red"), {rgb1[0]});
        col1.putDouble(stringIDToTypeID("green"), {rgb1[1]});
        col1.putDouble(stringIDToTypeID("blue"), {rgb1[2]});
        c1.putObject(stringIDToTypeID("color"), stringIDToTypeID("RGBColor"), col1);
        c1.putEnumerated(stringIDToTypeID("type"), stringIDToTypeID("colorStopType"), stringIDToTypeID("userStop"));
        c1.putInteger(stringIDToTypeID("location"), 0);
        c1.putInteger(stringIDToTypeID("midpoint"), 50);
        clrs.putObject(stringIDToTypeID("colorStop"), c1);
        
        var c2 = new ActionDescriptor();
        var col2 = new ActionDescriptor();
        col2.putDouble(stringIDToTypeID("red"), {rgb2[0]});
        col2.putDouble(stringIDToTypeID("green"), {rgb2[1]});
        col2.putDouble(stringIDToTypeID("blue"), {rgb2[2]});
        c2.putObject(stringIDToTypeID("color"), stringIDToTypeID("RGBColor"), col2);
        c2.putEnumerated(stringIDToTypeID("type"), stringIDToTypeID("colorStopType"), stringIDToTypeID("userStop"));
        c2.putInteger(stringIDToTypeID("location"), 4096);
        c2.putInteger(stringIDToTypeID("midpoint"), 50);
        clrs.putObject(stringIDToTypeID("colorStop"), c2);
        gDef.putList(stringIDToTypeID("colors"), clrs);
        
        var trn = new ActionList();
        var t1 = new ActionDescriptor();
        t1.putUnitDouble(stringIDToTypeID("opacity"), stringIDToTypeID("percentUnit"), 100.0);
        t1.putInteger(stringIDToTypeID("location"), 0);
        t1.putInteger(stringIDToTypeID("midpoint"), 50);
        trn.putObject(stringIDToTypeID("transparencyStop"), t1);
        var t2 = new ActionDescriptor();
        t2.putUnitDouble(stringIDToTypeID("opacity"), stringIDToTypeID("percentUnit"), 100.0);
        t2.putInteger(stringIDToTypeID("location"), 4096);
        t2.putInteger(stringIDToTypeID("midpoint"), 50);
        trn.putObject(stringIDToTypeID("transparencyStop"), t2);
        gDef.putList(stringIDToTypeID("transparency"), trn);
        
        gradDesc.putObject(stringIDToTypeID("gradient"), stringIDToTypeID("gradientClassEvent"), gDef);
        
        layerEffects.putObject(stringIDToTypeID("gradientFill"), stringIDToTypeID("gradientFill"), gradDesc);
        """.strip()
    
    def _generate_stroke_from_style(self, stroke: StrokeSettings) -> str:
        """Генерирует stroke эффект из пресета (USER Override)."""
        rgb = ColorConverter.hex_to_rgb(stroke.color_hex or "FFFFFF")
        size_raw = self._bounded_px(stroke.size or 3, 128.0)
        opacity = int(stroke.opacity or 100)
        enabled = getattr(stroke, 'enabled', False)
        
        return f"""
        // === STROKE EFFECT (Preset, enabled={str(enabled).lower()}) ===
        var strokeWidthPx = {size_raw};
        
        var frameFXDesc = new ActionDescriptor();
        frameFXDesc.putBoolean(stringIDToTypeID("enabled"), {str(enabled).lower()});
        frameFXDesc.putUnitDouble(stringIDToTypeID("size"), stringIDToTypeID("pixelsUnit"), strokeWidthPx);
        frameFXDesc.putUnitDouble(stringIDToTypeID("opacity"), stringIDToTypeID("percentUnit"), {float(opacity)});
        frameFXDesc.putEnumerated(stringIDToTypeID("style"), stringIDToTypeID("frameStyle"), stringIDToTypeID("outsetFrame"));
        frameFXDesc.putEnumerated(stringIDToTypeID("paintType"), stringIDToTypeID("frameFill"), stringIDToTypeID("solidColor"));
        
        var strokeColorDesc = new ActionDescriptor();
        strokeColorDesc.putDouble(stringIDToTypeID("red"), {rgb[0]});
        strokeColorDesc.putDouble(stringIDToTypeID("green"), {rgb[1]});
        strokeColorDesc.putDouble(stringIDToTypeID("blue"), {rgb[2]});
        frameFXDesc.putObject(stringIDToTypeID("color"), stringIDToTypeID("RGBColor"), strokeColorDesc);
        layerEffects.putObject(stringIDToTypeID("frameFX"), stringIDToTypeID("frameFX"), frameFXDesc);
        """.strip()

    def _generate_glow_from_style(self, glow: GlowSettings) -> str:
        """Генерирует glow эффект из пресета (USER Override)."""
        rgb = ColorConverter.hex_to_rgb(glow.color_hex or "000000")
        size_raw = self._bounded_px(getattr(glow, 'size', 10) or 10, 250.0)
        enabled = getattr(glow, 'enabled', False)
        
        return f"""
        // === GLOW EFFECT (Preset, enabled={str(enabled).lower()}) ===
        var outerGlowDesc = new ActionDescriptor();
        outerGlowDesc.putBoolean(stringIDToTypeID("enabled"), {str(enabled).lower()});
        outerGlowDesc.putEnumerated(stringIDToTypeID("mode"), stringIDToTypeID("blendMode"), stringIDToTypeID("normal"));
        outerGlowDesc.putUnitDouble(stringIDToTypeID("opacity"), stringIDToTypeID("percentUnit"), {float(getattr(glow, 'opacity', 100)):.2f});
        
        var glowSizePx = {size_raw:.2f};
        outerGlowDesc.putUnitDouble(stringIDToTypeID("blur"), stringIDToTypeID("pixelsUnit"), glowSizePx);
        outerGlowDesc.putUnitDouble(stringIDToTypeID("chokeMatte"), stringIDToTypeID("percentUnit"), {float(getattr(glow, 'spread', 0))});
        var glowColor = new ActionDescriptor();
        glowColor.putDouble(stringIDToTypeID("red"), {rgb[0]});
        glowColor.putDouble(stringIDToTypeID("green"), {rgb[1]});
        glowColor.putDouble(stringIDToTypeID("blue"), {rgb[2]});
        outerGlowDesc.putObject(stringIDToTypeID("color"), stringIDToTypeID("RGBColor"), glowColor);
        layerEffects.putObject(stringIDToTypeID("outerGlow"), stringIDToTypeID("outerGlow"), outerGlowDesc);
        """.strip()

    def _generate_gradient_from_style(self, gradient: GradientSettings) -> str:
        """Генерирует gradient эффект из пресета (USER Override)."""
        c1 = getattr(gradient, 'color_hex_1', '000000') or '000000'
        c2 = getattr(gradient, 'color_hex_2', 'FFFFFF') or 'FFFFFF'
        rgb1 = ColorConverter.hex_to_rgb(c1)
        rgb2 = ColorConverter.hex_to_rgb(c2)
        enabled = getattr(gradient, 'enabled', False)
        ang = 90.0 - float(getattr(gradient, 'angle', 90) or 90) # Preset angle might use the 90-logic check
        gr_opac = float(getattr(gradient, 'opacity', 100) or 100)
        gr_scale = float(getattr(gradient, 'scale', 100) or 100)
        gr_align = bool(getattr(gradient, 'align', True))
        blend_key = (getattr(gradient, 'blend_mode', None) or "normal").lower()
        # Ensure safe blend mode string ID
        blend_mode_js = blend_key if blend_key in ("normal", "multiply", "screen", "overlay", "softlight", "hardlight") else "normal"
        grad_key = (getattr(gradient, 'type', None) or "linear").lower()
        grad_type_js = grad_key if grad_key in ("linear", "radial", "angle", "reflected", "diamond") else "linear"
        r1, g1, b1 = rgb1
        r2, g2, b2 = rgb2
        return f"""
        // === GRADIENT EFFECT (Preset, enabled={str(enabled).lower()}) ===
        var gradientFillDesc = new ActionDescriptor();
        gradientFillDesc.putBoolean(stringIDToTypeID("enabled"), {str(enabled).lower()});
        gradientFillDesc.putEnumerated(stringIDToTypeID("mode"), stringIDToTypeID("blendMode"), stringIDToTypeID("{blend_mode_js}"));
        gradientFillDesc.putUnitDouble(stringIDToTypeID("opacity"), stringIDToTypeID("percentUnit"), {gr_opac:.2f});
        gradientFillDesc.putUnitDouble(stringIDToTypeID("angle"), stringIDToTypeID("angleUnit"), {ang:.2f});
        gradientFillDesc.putUnitDouble(stringIDToTypeID("scale"), stringIDToTypeID("percentUnit"), {gr_scale:.2f});
        gradientFillDesc.putBoolean(stringIDToTypeID("align"), {str(gr_align).lower()});
        gradientFillDesc.putEnumerated(stringIDToTypeID("type"), stringIDToTypeID("gradientType"), stringIDToTypeID("{grad_type_js}"));
        var gDef = new ActionDescriptor();
        gDef.putString(stringIDToTypeID("name"), "AI_Custom");
        gDef.putEnumerated(stringIDToTypeID("gradientForm"), stringIDToTypeID("gradientForm"), stringIDToTypeID("customStops"));
        gDef.putDouble(stringIDToTypeID("interfaceIconFrameDimmed"), 4096.0);
        var clrs = new ActionList();
        var c1 = new ActionDescriptor();
        var col1 = new ActionDescriptor();
        col1.putDouble(stringIDToTypeID("red"), {r1});
        col1.putDouble(stringIDToTypeID("green"), {g1});
        col1.putDouble(stringIDToTypeID("blue"), {b1});
        c1.putObject(stringIDToTypeID("color"), stringIDToTypeID("RGBColor"), col1);
        c1.putEnumerated(stringIDToTypeID("type"), stringIDToTypeID("colorStopType"), stringIDToTypeID("userStop"));
        c1.putInteger(stringIDToTypeID("location"), 0);
        c1.putInteger(stringIDToTypeID("midpoint"), 50);
        clrs.putObject(stringIDToTypeID("colorStop"), c1);
        var c2 = new ActionDescriptor();
        var col2 = new ActionDescriptor();
        col2.putDouble(stringIDToTypeID("red"), {r2});
        col2.putDouble(stringIDToTypeID("green"), {g2});
        col2.putDouble(stringIDToTypeID("blue"), {b2});
        c2.putObject(stringIDToTypeID("color"), stringIDToTypeID("RGBColor"), col2);
        c2.putEnumerated(stringIDToTypeID("type"), stringIDToTypeID("colorStopType"), stringIDToTypeID("userStop"));
        c2.putInteger(stringIDToTypeID("location"), 4096);
        c2.putInteger(stringIDToTypeID("midpoint"), 50);
        clrs.putObject(stringIDToTypeID("colorStop"), c2);
        gDef.putList(stringIDToTypeID("colors"), clrs);
        var trn = new ActionList();
        var t1 = new ActionDescriptor();
        t1.putUnitDouble(stringIDToTypeID("opacity"), stringIDToTypeID("percentUnit"), 100.0);
        t1.putInteger(stringIDToTypeID("location"), 0);
        t1.putInteger(stringIDToTypeID("midpoint"), 50);
        trn.putObject(stringIDToTypeID("transparencyStop"), t1);
        var t2 = new ActionDescriptor();
        t2.putUnitDouble(stringIDToTypeID("opacity"), stringIDToTypeID("percentUnit"), 100.0);
        t2.putInteger(stringIDToTypeID("location"), 4096);
        t2.putInteger(stringIDToTypeID("midpoint"), 50);
        trn.putObject(stringIDToTypeID("transparencyStop"), t2);
        gDef.putList(stringIDToTypeID("transparency"), trn);
        gradientFillDesc.putObject(stringIDToTypeID("gradient"), stringIDToTypeID("gradientClassEvent"), gDef);
        layerEffects.putObject(stringIDToTypeID("gradientFill"), stringIDToTypeID("gradientFill"), gradientFillDesc);
        gradMainDesc.putObject(stringIDToTypeID("to"), stringIDToTypeID("layerEffects"), layerEffects);
        executeAction(stringIDToTypeID("set"), gradMainDesc, DialogModes.NO);
        """.strip()

    def _generate_footer(self) -> str:
        """Генерирует футер JSX скрипта"""
        return """
    } catch(e) {
        alert("Error creating text layer: " + e.message);
    } finally {
        app.preferences.rulerUnits = originalRuler;
        app.preferences.typeUnits = originalType;
        UnitValue.baseUnit = originalBaseUnit;
    }
})();
        """.strip()
