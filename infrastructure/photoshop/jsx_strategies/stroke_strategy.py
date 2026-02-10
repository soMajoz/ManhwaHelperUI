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
        // Select the created layer
        doc.activeLayer = textLayer;
        
        var strokeMainDesc = new ActionDescriptor();
        var strokeRef = new ActionReference();
        strokeRef.putProperty(stringIDToTypeID("property"), stringIDToTypeID("layerEffects"));
        strokeRef.putEnumerated(stringIDToTypeID("layer"), stringIDToTypeID("ordinal"), stringIDToTypeID("targetEnum"));
        strokeMainDesc.putReference(stringIDToTypeID("null"), strokeRef);
        
        var layerEffects = new ActionDescriptor();
        layerEffects.putUnitDouble(stringIDToTypeID("scale"), stringIDToTypeID("percentUnit"), 100.0);
        
        var frameFXDesc = new ActionDescriptor();
        frameFXDesc.putBoolean(stringIDToTypeID("enabled"), true);
        // Конвертируем размер из пикселей в points через ratio (как в старой версии)
        var stroke_width_pt = {stroke_width_px:.2f} * ratio;
        frameFXDesc.putUnitDouble(stringIDToTypeID("size"), stringIDToTypeID("pointsUnit"), stroke_width_pt);
        frameFXDesc.putInteger(stringIDToTypeID("opacity"), {int(data.stroke_opacity)});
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
