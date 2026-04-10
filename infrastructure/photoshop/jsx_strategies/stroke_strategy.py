# -*- coding: utf-8 -*-
"""
Stroke Block Strategy
Генерирует JSX код для эффекта обводки
Принцип: Single Responsibility - только stroke генерация
"""

from utils.types_struct import BubbleData
from utils.color_converter import ColorConverter


class StrokeBlockStrategy:
    """Стратегия для генерации JSX блока обводки"""
    
    def is_applicable(self, data: BubbleData) -> bool:
        """Проверка что stroke включен"""
        return isinstance(data, BubbleData) and data.stroke_enabled
    
    def generate(self, data: BubbleData, dpi_ratio: float = 1.0) -> str:
        """
        Генерирует JSX код для stroke эффекта
        
        Args:
            data: BubbleData с параметрами stroke
            dpi_ratio: Коэффициент DPI
            
        Returns:
            JSX код для stroke
        """
        if not self.is_applicable(data):
            return ""
        
        rgb = ColorConverter.hex_to_rgb(data.stroke_color)
        # Размер stroke в пикселях (будет конвертирован в points через ratio в JSX)
        stroke_width_px = data.stroke_width
        
        return f"""
        // === STROKE EFFECT ===
        var frameFXDesc = new ActionDescriptor();
        frameFXDesc.putBoolean(stringIDToTypeID("enabled"), true);
        // Используем pixelsUnit напрямую без ratio для абсолютного размера в пикселях
        frameFXDesc.putUnitDouble(stringIDToTypeID("size"), stringIDToTypeID("pixelsUnit"), {stroke_width_px:.2f});
        frameFXDesc.putInteger(stringIDToTypeID("opacity"), {int(data.stroke_opacity)});
        frameFXDesc.putEnumerated(stringIDToTypeID("style"), stringIDToTypeID("frameStyle"), stringIDToTypeID("outsetFrame"));
        
        var strokeColorDesc = new ActionDescriptor();
        strokeColorDesc.putDouble(stringIDToTypeID("red"), {rgb[0]});
        strokeColorDesc.putDouble(stringIDToTypeID("green"), {rgb[1]});
        strokeColorDesc.putDouble(stringIDToTypeID("blue"), {rgb[2]});
        frameFXDesc.putObject(stringIDToTypeID("color"), stringIDToTypeID("RGBColor"), strokeColorDesc);
        
        layerEffects.putObject(stringIDToTypeID("frameFX"), stringIDToTypeID("frameFX"), frameFXDesc);
        """.strip()
