# -*- coding: utf-8 -*-
"""
JSX Script Generator для Photoshop
Отдельная ответственность: генерация JSX скриптов
Принцип: Single Responsibility + Builder Pattern
"""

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
        Конвертация координат и размера шрифта выполняется в JSX по doc.resolution,
        чтобы не зависеть от значения get_document_resolution() в Python (избегаем неверного DPI).
        
        Args:
            bubble: Данные bubble с текстом и стилями
            style: Опциональный стиль (для пресетов)
            document_dpi: Не используется для расчёта (конвертация в JSX)
            
        Returns:
            Готовый JSX скрипт
        """
        # Валидация координат (защита от краша при NaN/None/отрицательных)
        def _safe_int(v, default=0, lo=0, hi=300000):
            try:
                n = int(float(v))
                return max(lo, min(hi, n)) if hi else max(lo, n)
            except (TypeError, ValueError):
                return default
        x = _safe_int(getattr(bubble, 'x', 0), 0, 0, 300000)
        y = _safe_int(getattr(bubble, 'y', 0), 0, 0, 300000)
        w = _safe_int(getattr(bubble, 'w', 100), 100, 20, 10000)
        h = _safe_int(getattr(bubble, 'h', 100), 100, 20, 10000)
        h = _safe_int(getattr(bubble, 'h', 100), 100, 20, 10000)
        
        # Priority: Auto-Centered Coords > Manual/Detected
        auto_coords = getattr(bubble, 'auto_centered_coords', None)
        if auto_coords:
            if 'y' in auto_coords:
                y = _safe_int(auto_coords['y'], y)
                print(f"[JSXGenerator] Using AUTO-CENTERED Y: {y}")
            if 'h' in auto_coords:
                h = _safe_int(auto_coords['h'], h)
                print(f"[JSXGenerator] Using AUTO-CENTERED H: {h}")
            if 'x' in auto_coords:
                 x = _safe_int(auto_coords['x'], x)
            if 'w' in auto_coords:
                 w = _safe_int(auto_coords['w'], w)
        
        # Priority: Computed Font > Style > Default
        computed_sz = getattr(bubble, 'computed_font_size', None)
        if computed_sz and float(computed_sz) > 0:
            font_sz = float(computed_sz)
            print(f"[JSXGenerator] Using computed font size: {font_sz}")
        else:
            font_sz = float(getattr(style, 'font_size', 30.0)) if style else 30.0
        font_sz = max(1, min(500, font_sz))
        # Минимальный conv только для стратегий (ratio в JSX будет coordRatio)
        conv = {'ratio': 72.0 / 350.0}  # fallback только для вставки числа в стратегии, не для координат

        # Собираем блоки скрипта: конвертация в JSX по doc.resolution
        blocks = [
            self._generate_header(),
            self._generate_variables_in_jsx(bubble, x, y, w, h, font_sz),
            self._generate_text_layer_base(bubble, style, conv, use_pt_vars=True),
        ]

        # Применяем стратегии: при наличии style (merged preset) всегда отправляем все эффекты с enabled true/false
        if style:
            # Типографика
            for strategy in self._strategies:
                if isinstance(strategy, TypographyBlockStrategy) and strategy.is_applicable(style):
                    jsx_block = strategy.generate(style, None)
                    if jsx_block:
                        blocks.append(jsx_block)
                    break
            # Stroke / Glow / Gradient — всегда из style (default задаёт все параметры, в т.ч. off)
            if hasattr(style, 'stroke') and style.stroke is not None:
                blk = self._generate_stroke_from_style(style.stroke, conv['ratio'])
                if blk:
                    blocks.append(blk)
            if hasattr(style, 'glow') and style.glow is not None:
                blk = self._generate_glow_from_style(style.glow, conv['ratio'])
                if blk:
                    blocks.append(blk)
            if hasattr(style, 'gradient') and style.gradient is not None:
                blk = self._generate_gradient_from_style(style.gradient)
                if blk:
                    blocks.append(blk)
        else:
            # Без пресета — только включённые эффекты из bubble
            for strategy in self._strategies:
                if isinstance(strategy, TypographyBlockStrategy):
                    continue
                if isinstance(strategy, StrokeBlockStrategy):
                    if bubble.stroke_enabled:
                        jsx_block = strategy.generate(bubble, conv['ratio'])
                        if jsx_block:
                            blocks.append(jsx_block)
                else:
                    if strategy.is_applicable(bubble):
                        jsx_block = strategy.generate(bubble, conv['ratio'])
                        if jsx_block:
                            blocks.append(jsx_block)
        
        blocks.append(self._generate_footer())
        
        # Фильтруем пустые блоки и соединяем
        script = "\n\n".join([b for b in blocks if b])
        return script
    
    def _generate_header(self) -> str:
        """Генерирует заголовок JSX: doc + resolution и коэффициенты (конвертация в JSX — корректный PPI)."""
        return """
// Auto-generated JSX script for Photoshop
// Generated by Manhwa Helper (Refactored Architecture)
(function() {
    try {
        var doc = app.activeDocument;
        // Разрешение и коэффициенты считаем в JSX, чтобы размер шрифта не зависел от Python
        var res = doc.resolution;
        var coordRatio = 72 / res;
        var fontRatio = res / 72;
        var ratio = coordRatio;
        """.strip()

    def _generate_variables_in_jsx(self, bubble: BubbleData, x: int, y: int, w: int, h: int, font_size_72: float) -> str:
        """Переменные: пиксели и размер шрифта для 72 PPI; конвертация в pt в JSX."""
        print(f"[JSX] Bubble {bubble.id} coords (px): x={x}, y={y}, w={w}, h={h}, font_size_72={font_size_72:.2f}")
        return f"""
        // Input: pixels and font size for 72 PPI; convert to points in JSX
        var x = {x};
        var y = {y};
        var w = {w};
        var h = {h};
        var font_size_72 = {font_size_72:.2f};
        var x_pt = x * coordRatio;
        var y_pt = y * coordRatio;
        var w_pt = w * coordRatio;
        var h_pt = h * coordRatio;
        var fontSize_pt = font_size_72 * fontRatio;
        """.strip()

    def _generate_variables(self, bubble: BubbleData, conv: Dict) -> str:
        """Генерирует переменные (legacy: уже в points)."""
        print(f"[JSX] Bubble {bubble.id} coords: orig=({bubble.x}, {bubble.y}, {bubble.w}, {bubble.h}), conv=({conv['x']:.2f}, {conv['y']:.2f}, {conv['w']:.2f}, {conv['h']:.2f})")
        return f"""
        // Coordinates (converted from pixels to points)
        var x = {conv['x']:.2f};
        var y = {conv['y']:.2f};
        var w = {conv['w']:.2f};
        var h = {conv['h']:.2f};
        var fontSize = {conv['font_size']:.2f};
        var ratio = {conv['ratio']:.6f};
        """.strip()
    
    def _generate_text_layer_base(self, bubble: BubbleData, style: Optional[TextStyle], conv: Dict, use_pt_vars: bool = False) -> str:
        """Генерирует базовый текстовый слой. use_pt_vars=True — использовать x_pt, y_pt, w_pt, h_pt, fontSize_pt из JSX."""
        from utils.text_utils import TextUtils

        pos_x, pos_y, width, height, font_var = ("x_pt", "y_pt", "w_pt", "h_pt", "fontSize_pt") if use_pt_vars else ("x", "y", "w", "h", "fontSize")

        # Экспорт в Photoshop без ведущей * (если идёт * и после неё текст — убираем *)
        raw = str(bubble.text_content or "...").strip()
        if raw.startswith("*"):
            raw = raw[1:].lstrip()
        # Sanitize текст (для CJK используется placeholder "new_text")
        safe_text = TextUtils.sanitize_safe_text(raw or "...")
        text_escaped = (safe_text
            .replace('\\', '\\\\')
            .replace('"', '\\"')
            .replace('\r', '\\r')
            .replace('\n', '\\n')
            .replace('\t', '\\t'))
        for c in ('\x00', '\x01', '\x02', '\x03', '\x04', '\x05', '\x06', '\x07',
                  '\x0b', '\x0c', '\x0e', '\x0f', '\x10', '\x11', '\x12', '\x13',
                  '\x14', '\x15', '\x16', '\x17', '\x18', '\x19', '\x1a', '\x1b',
                  '\x1c', '\x1d', '\x1e', '\x1f'):
            text_escaped = text_escaped.replace(c, '')

        # Получаем параметры из стиля (если есть) или из bubble
        if style:
            font_name = (style.font_name or "ArialMT").replace('\\', '\\\\').replace('"', "'")
            text_color_hex = bubble.text_color if (bubble.text_color and bubble.text_color != "#000000") else style.color_hex
            justification = style.justification
        else:
            font_name = (bubble.font_family or "ArialMT").replace('\\', '\\\\').replace('"', "'")
            text_color_hex = bubble.text_color or "#000000"
            justification = "center"

        rgb = ColorConverter.hex_to_rgb(text_color_hex)

        # Justification map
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
        textLayer.name = "bubble_{bubble.id}";

        var textItem = textLayer.textItem;

        // ВАЖНО: Для PARAGRAPHTEXT сначала устанавливаем kind, потом координаты
        textItem.kind = TextType.PARAGRAPHTEXT;
        textItem.position = [new UnitValue({pos_x}, 'pt'), new UnitValue({pos_y}, 'pt')];
        textItem.width = new UnitValue({width}, 'pt');
        textItem.height = new UnitValue({height}, 'pt');

        // Font and size (до установки текста для корректного рендера)
        // Use 'px' unit to match internal layout pixels regardless of document PPI
        textItem.size = new UnitValue({font_var}, 'px');
        textItem.font = "{font_name}";
        
        // Text content
        textItem.contents = "{text_escaped}";
        
        // Justification
        textItem.justification = {jsx_just};
        
        // Color
        var textColor = new SolidColor();
        textColor.rgb.red = {rgb[0]};
        textColor.rgb.green = {rgb[1]};
        textColor.rgb.blue = {rgb[2]};
        textItem.color = textColor;
        """.strip()
    
    def _generate_typography(self, style: TextStyle, ratio: float) -> str:
        """Генерирует типографские настройки"""
        if not style:
            return ""
        
        blocks = []
        
        # Faux Bold/Italic
        if style.faux_bold or style.faux_italic:
            blocks.append(f"""
        textItem.fauxBold = {str(style.faux_bold).lower()};
        textItem.fauxItalic = {str(style.faux_italic).lower()};
            """.strip())
        
        # Tracking (letter spacing)
        if style.tracking != 0:
            blocks.append(f"textItem.tracking = {style.tracking};")
        
        # Scaling
        if style.horizontal_scale != 100 or style.vertical_scale != 100:
            blocks.append(f"""
        textItem.horizontalScale = {style.horizontal_scale};
        textItem.verticalScale = {style.vertical_scale};
            """.strip())
        
        # Leading
        if style.leading and style.leading != "auto":
            leading_pt = float(style.leading) * ratio
            blocks.append(f"""
        textItem.autoLeading = false;
        textItem.leading = new UnitValue({leading_pt:.2f}, 'pt');
            """.strip())
        
        # Justification
        justification_map = {
            "left": "Justification.LEFT",
            "center": "Justification.CENTER",
            "right": "Justification.RIGHT"
        }
        just = justification_map.get(style.justification, "Justification.CENTER")
        blocks.append(f"textItem.justification = {just};")
        
        return "\n".join(blocks)
    
    def _generate_stroke_effect(self, bubble: BubbleData, ratio: float) -> str:
        """Генерирует эффект обводки"""
        rgb = ColorConverter.hex_to_rgb(bubble.stroke_color)
        stroke_width_pt = bubble.stroke_width * ratio
        
        return f"""
        // Stroke effect
        var strokeColor = new SolidColor();
        strokeColor.rgb.red = {rgb[0]};
        strokeColor.rgb.green = {rgb[1]};
        strokeColor.rgb.blue = {rgb[2]};
        
        // Apply stroke via ActionDescriptor
        var desc = new ActionDescriptor();
        var strokeDesc = new ActionDescriptor();
        strokeDesc.putBoolean(stringIDToTypeID("enabled"), true);
        strokeDesc.putUnitDouble(stringIDToTypeID("size"), stringIDToTypeID("pixelsUnit"), {stroke_width_pt:.2f});
        strokeDesc.putInteger(stringIDToTypeID("opacity"), {int(bubble.stroke_opacity)});
        
        var colorDesc = new ActionDescriptor();
        colorDesc.putDouble(stringIDToTypeID("red"), {rgb[0]});
        colorDesc.putDouble(stringIDToTypeID("green"), {rgb[1]});
        colorDesc.putDouble(stringIDToTypeID("blue"), {rgb[2]});
        strokeDesc.putObject(stringIDToTypeID("color"), stringIDToTypeID("RGBColor"), colorDesc);
        
        desc.putObject(stringIDToTypeID("frameFX"), stringIDToTypeID("frameFX"), strokeDesc);
        executeAction(stringIDToTypeID("set"), desc, DialogModes.NO);
        """.strip()
    
    def _generate_glow_effect(self, bubble: BubbleData, ratio: float) -> str:
        """Генерирует эффект свечения"""
        rgb = ColorConverter.hex_to_rgb(bubble.glow_color)
        glow_size_pt = bubble.glow_size * ratio
        
        return f"""
        // Glow effect
        var glowDesc = new ActionDescriptor();
        glowDesc.putBoolean(stringIDToTypeID("enabled"), true);
        glowDesc.putUnitDouble(stringIDToTypeID("blur"), stringIDToTypeID("pixelsUnit"), {glow_size_pt:.2f});
        glowDesc.putInteger(stringIDToTypeID("opacity"), {int(bubble.glow_opacity)});
        glowDesc.putInteger(stringIDToTypeID("chokeMatte"), {int(bubble.glow_spread)});
        
        var glowColor = new ActionDescriptor();
        glowColor.putDouble(stringIDToTypeID("red"), {rgb[0]});
        glowColor.putDouble(stringIDToTypeID("green"), {rgb[1]});
        glowColor.putDouble(stringIDToTypeID("blue"), {rgb[2]});
        glowDesc.putObject(stringIDToTypeID("color"), stringIDToTypeID("RGBColor"), glowColor);
        
        var effectsDesc = new ActionDescriptor();
        effectsDesc.putObject(stringIDToTypeID("outerGlow"), stringIDToTypeID("outerGlow"), glowDesc);
        executeAction(stringIDToTypeID("set"), effectsDesc, DialogModes.NO);
        """.strip()
    
    def _generate_gradient_effect(self, bubble: BubbleData) -> str:
        """Генерирует градиент overlay"""
        rgb1 = ColorConverter.hex_to_rgb(bubble.gradient_color1)
        rgb2 = ColorConverter.hex_to_rgb(bubble.gradient_color2)
        
        return f"""
        // Gradient overlay effect
        var gradDesc = new ActionDescriptor();
        gradDesc.putBoolean(stringIDToTypeID("enabled"), true);
        gradDesc.putInteger(stringIDToTypeID("opacity"), {int(bubble.gradient_opacity)});
        gradDesc.putUnitDouble(stringIDToTypeID("angle"), stringIDToTypeID("angleUnit"), {bubble.gradient_angle:.2f});
        
        // Gradient colors
        var color1 = new ActionDescriptor();
        color1.putDouble(stringIDToTypeID("red"), {rgb1[0]});
        color1.putDouble(stringIDToTypeID("green"), {rgb1[1]});
        color1.putDouble(stringIDToTypeID("blue"), {rgb1[2]});
        
        var color2 = new ActionDescriptor();
        color2.putDouble(stringIDToTypeID("red"), {rgb2[0]});
        color2.putDouble(stringIDToTypeID("green"), {rgb2[1]});
        color2.putDouble(stringIDToTypeID("blue"), {rgb2[2]});
        
        // Apply gradient
        var gradEffects = new ActionDescriptor();
        gradEffects.putObject(stringIDToTypeID("gradientFill"), stringIDToTypeID("gradientFill"), gradDesc);
        executeAction(stringIDToTypeID("set"), gradEffects, DialogModes.NO);
        """.strip()
    
    def _generate_stroke_from_style(self, stroke: StrokeSettings, dpi_ratio: float) -> str:
        """Генерирует stroke эффект из пресета (всегда отправляем в PS, enabled true/false)."""
        rgb = ColorConverter.hex_to_rgb(stroke.color_hex or "FFFFFF")
        stroke_width_pt = (stroke.size or 3) * dpi_ratio
        opacity = int(stroke.opacity or 100)
        enabled = getattr(stroke, 'enabled', False)
        return f"""
        // === STROKE EFFECT (from preset, enabled={str(enabled).lower()}) ===
        doc.activeLayer = textLayer;
        var strokeMainDesc = new ActionDescriptor();
        var strokeRef = new ActionReference();
        strokeRef.putProperty(stringIDToTypeID("property"), stringIDToTypeID("layerEffects"));
        strokeRef.putEnumerated(stringIDToTypeID("layer"), stringIDToTypeID("ordinal"), stringIDToTypeID("targetEnum"));
        strokeMainDesc.putReference(stringIDToTypeID("null"), strokeRef);
        var layerEffects = new ActionDescriptor();
        layerEffects.putUnitDouble(stringIDToTypeID("scale"), stringIDToTypeID("percentUnit"), 100.0);
        var frameFXDesc = new ActionDescriptor();
        frameFXDesc.putBoolean(stringIDToTypeID("enabled"), {str(enabled).lower()});
        frameFXDesc.putUnitDouble(stringIDToTypeID("size"), stringIDToTypeID("pixelsUnit"), {stroke_width_pt:.2f});
        frameFXDesc.putInteger(stringIDToTypeID("opacity"), {opacity});
        frameFXDesc.putEnumerated(stringIDToTypeID("style"), stringIDToTypeID("frameStyle"), stringIDToTypeID("outsetFrame"));
        var strokeColorDesc = new ActionDescriptor();
        strokeColorDesc.putDouble(stringIDToTypeID("red"), {rgb[0]});
        strokeColorDesc.putDouble(stringIDToTypeID("green"), {rgb[1]});
        strokeColorDesc.putDouble(stringIDToTypeID("blue"), {rgb[2]});
        frameFXDesc.putObject(stringIDToTypeID("color"), stringIDToTypeID("RGBColor"), strokeColorDesc);
        layerEffects.putObject(stringIDToTypeID("frameFX"), stringIDToTypeID("frameFX"), frameFXDesc);
        strokeMainDesc.putObject(stringIDToTypeID("to"), stringIDToTypeID("layerEffects"), layerEffects);
        executeAction(stringIDToTypeID("set"), strokeMainDesc, DialogModes.NO);
        """.strip()

    def _generate_glow_from_style(self, glow: GlowSettings, dpi_ratio: float) -> str:
        """Генерирует glow эффект из пресета (всегда отправляем в PS, enabled true/false)."""
        rgb = ColorConverter.hex_to_rgb(glow.color_hex or "000000")
        glow_size_px = float(getattr(glow, 'size', 10) or 10)
        enabled = getattr(glow, 'enabled', False)
        return f"""
        // === GLOW EFFECT (from preset, enabled={str(enabled).lower()}) ===
        doc.activeLayer = textLayer;
        var glowMainDesc = new ActionDescriptor();
        var glowRef = new ActionReference();
        glowRef.putProperty(stringIDToTypeID("property"), stringIDToTypeID("layerEffects"));
        glowRef.putEnumerated(stringIDToTypeID("layer"), stringIDToTypeID("ordinal"), stringIDToTypeID("targetEnum"));
        glowMainDesc.putReference(stringIDToTypeID("null"), glowRef);
        var layerEffects = new ActionDescriptor();
        layerEffects.putUnitDouble(stringIDToTypeID("scale"), stringIDToTypeID("percentUnit"), 100.0);
        var outerGlowDesc = new ActionDescriptor();
        outerGlowDesc.putBoolean(stringIDToTypeID("enabled"), {str(enabled).lower()});
        outerGlowDesc.putEnumerated(stringIDToTypeID("mode"), stringIDToTypeID("blendMode"), stringIDToTypeID("normal"));
        outerGlowDesc.putUnitDouble(stringIDToTypeID("opacity"), stringIDToTypeID("percentUnit"), {float(getattr(glow, 'opacity', 100)):.2f});
        var glow_size_pt = {glow_size_px:.2f} * ratio;
        outerGlowDesc.putUnitDouble(stringIDToTypeID("blur"), stringIDToTypeID("pointsUnit"), glow_size_pt);
        outerGlowDesc.putInteger(stringIDToTypeID("chokeMatte"), {int(getattr(glow, 'spread', 0))});
        var glowColor = new ActionDescriptor();
        glowColor.putDouble(stringIDToTypeID("red"), {rgb[0]});
        glowColor.putDouble(stringIDToTypeID("green"), {rgb[1]});
        glowColor.putDouble(stringIDToTypeID("blue"), {rgb[2]});
        outerGlowDesc.putObject(stringIDToTypeID("color"), stringIDToTypeID("RGBColor"), glowColor);
        layerEffects.putObject(stringIDToTypeID("outerGlow"), stringIDToTypeID("outerGlow"), outerGlowDesc);
        glowMainDesc.putObject(stringIDToTypeID("to"), stringIDToTypeID("layerEffects"), layerEffects);
        executeAction(stringIDToTypeID("set"), glowMainDesc, DialogModes.NO);
        """.strip()

    def _generate_gradient_from_style(self, gradient: GradientSettings) -> str:
        """Генерирует gradient эффект из пресета (всегда отправляем в PS, enabled true/false)."""
        c1 = getattr(gradient, 'color_hex_1', '000000') or '000000'
        c2 = getattr(gradient, 'color_hex_2', 'FFFFFF') or 'FFFFFF'
        rgb1 = ColorConverter.hex_to_rgb(c1)
        rgb2 = ColorConverter.hex_to_rgb(c2)
        enabled = getattr(gradient, 'enabled', False)
        ang = 90.0 - float(getattr(gradient, 'angle', 90) or 90)
        gr_opac = float(getattr(gradient, 'opacity', 100) or 100)
        gr_scale = float(getattr(gradient, 'scale', 100) or 100)
        gr_align = bool(getattr(gradient, 'align', True))
        blend_key = (getattr(gradient, 'blend_mode', None) or "normal").lower()
        blend_mode_js = blend_key if blend_key in ("normal", "multiply", "screen", "overlay", "softlight", "hardlight") else "normal"
        grad_key = (getattr(gradient, 'type', None) or "linear").lower()
        grad_type_js = grad_key if grad_key in ("linear", "radial", "angle", "reflected", "diamond") else "linear"
        r1, g1, b1 = rgb1
        r2, g2, b2 = rgb2
        return f"""
        // === GRADIENT EFFECT (from preset, enabled={str(enabled).lower()}) ===
        doc.activeLayer = textLayer;
        var gradMainDesc = new ActionDescriptor();
        var gradRef = new ActionReference();
        gradRef.putProperty(stringIDToTypeID("property"), stringIDToTypeID("layerEffects"));
        gradRef.putEnumerated(stringIDToTypeID("layer"), stringIDToTypeID("ordinal"), stringIDToTypeID("targetEnum"));
        gradMainDesc.putReference(stringIDToTypeID("null"), gradRef);
        var layerEffects = new ActionDescriptor();
        layerEffects.putUnitDouble(stringIDToTypeID("scale"), stringIDToTypeID("percentUnit"), 100.0);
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
    }
})();
        """.strip()
