# -*- coding: utf-8 -*-
"""
Gradient Block Strategy
Генерирует JSX код для градиента
Принцип: Single Responsibility - только gradient генерация
"""

from utils.types_struct import BubbleData
from utils.color_converter import ColorConverter


class GradientBlockStrategy:
    """Стратегия для генерации JSX блока градиента"""
    
    # Маппинг blend modes
    BLEND_MODES = {
        "normal": "BlendMode.NORMAL",
        "multiply": "BlendMode.MULTIPLY",
        "screen": "BlendMode.SCREEN",
        "overlay": "BlendMode.OVERLAY",
        "softlight": "BlendMode.SOFTLIGHT",
        "hardlight": "BlendMode.HARDLIGHT",
    }
    
    # Маппинг типов градиента
    GRADIENT_TYPES = {
        "linear": "GradientType.LINEAR",
        "radial": "GradientType.RADIAL",
        "angle": "GradientType.ANGLE",
        "reflected": "GradientType.REFLECTED",
        "diamond": "GradientType.DIAMOND",
    }
    
    def is_applicable(self, data: BubbleData) -> bool:
        """Проверка что gradient включен"""
        return isinstance(data, BubbleData) and data.gradient_enabled
    
    def generate(self, data: BubbleData, dpi_ratio: float = 1.0) -> str:
        """
        Генерирует JSX код для gradient эффекта
        
        Args:
            data: BubbleData с параметрами gradient
            dpi_ratio: Не используется для градиента
            
        Returns:
            JSX код для gradient
        """
        if not self.is_applicable(data):
            return ""
        
        try:
            color1 = data.gradient_color2 if data.gradient_reverse else data.gradient_color1
            color2 = data.gradient_color1 if data.gradient_reverse else data.gradient_color2
            color1 = color1 or "#000000"
            color2 = color2 or "#FFFFFF"
            rgb1 = ColorConverter.hex_to_rgb(color1)
            rgb2 = ColorConverter.hex_to_rgb(color2)
        except (ValueError, TypeError):
            return ""
        
        blend_key = (getattr(data, 'gradient_blend_mode', None) or "normal").lower()
        blend_mode_js = blend_key if blend_key in ("normal", "multiply", "screen", "overlay", "softlight", "hardlight") else "normal"
        grad_key = (getattr(data, 'gradient_type', None) or "linear").lower()
        grad_type_js = grad_key if grad_key in ("linear", "radial", "angle", "reflected", "diamond") else "linear"
        
        r1, g1, b1 = rgb1
        r2, g2, b2 = rgb2
        ang = float(getattr(data, 'gradient_angle', 90) or 90)
        ps_angle = 90.0 - ang
        gr_opac = float(getattr(data, 'gradient_opacity', 100) or 100)
        gr_scale = float(getattr(data, 'gradient_scale', 100) or 100)
        gr_align = bool(getattr(data, 'gradient_align', True))
        
        return f"""
        // === GRADIENT EFFECT ===
        doc.activeLayer = textLayer;
        
        var gradMainDesc = new ActionDescriptor();
        var gradRef = new ActionReference();
        gradRef.putProperty(stringIDToTypeID("property"), stringIDToTypeID("layerEffects"));
        gradRef.putEnumerated(stringIDToTypeID("layer"), stringIDToTypeID("ordinal"), stringIDToTypeID("targetEnum"));
        gradMainDesc.putReference(stringIDToTypeID("null"), gradRef);
        
        var layerEffects = new ActionDescriptor();
        layerEffects.putUnitDouble(stringIDToTypeID("scale"), stringIDToTypeID("percentUnit"), 100.0);
        
        var gradientFillDesc = new ActionDescriptor();
        gradientFillDesc.putBoolean(stringIDToTypeID("enabled"), true);
        gradientFillDesc.putEnumerated(stringIDToTypeID("mode"), stringIDToTypeID("blendMode"), stringIDToTypeID("{blend_mode_js}"));
        gradientFillDesc.putUnitDouble(stringIDToTypeID("opacity"), stringIDToTypeID("percentUnit"), {gr_opac:.2f});
        gradientFillDesc.putUnitDouble(stringIDToTypeID("angle"), stringIDToTypeID("angleUnit"), {ps_angle:.2f});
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
