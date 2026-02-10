# -*- coding: utf-8 -*-
"""
Glow Block Strategy
Генерирует JSX код для эффекта свечения
Принцип: Single Responsibility - только glow генерация
"""

from utils.types_struct import BubbleData
from utils.color_converter import ColorConverter


class GlowBlockStrategy:
    """Стратегия для генерации JSX блока свечения"""
    
    def is_applicable(self, data: BubbleData) -> bool:
        """Проверка что glow включен"""
        return isinstance(data, BubbleData) and data.glow_enabled
    
    def generate(self, data: BubbleData, dpi_ratio: float = 1.0) -> str:
        """
        Генерирует JSX код для glow эффекта
        
        Args:
            data: BubbleData с параметрами glow
            dpi_ratio: Коэффициент DPI
            
        Returns:
            JSX код для glow
        """
        if not self.is_applicable(data):
            return ""
        
        rgb = ColorConverter.hex_to_rgb(data.glow_color)
        # Размер glow в пикселях (будет конвертирован в points через ratio в JSX)
        glow_size_px = data.glow_size
        
        return f"""
        // === GLOW EFFECT ===
        // Select the created layer
        doc.activeLayer = textLayer;
        
        var glowMainDesc = new ActionDescriptor();
        var glowRef = new ActionReference();
        glowRef.putProperty(stringIDToTypeID("property"), stringIDToTypeID("layerEffects"));
        glowRef.putEnumerated(stringIDToTypeID("layer"), stringIDToTypeID("ordinal"), stringIDToTypeID("targetEnum"));
        glowMainDesc.putReference(stringIDToTypeID("null"), glowRef);
        
        var layerEffects = new ActionDescriptor();
        layerEffects.putUnitDouble(stringIDToTypeID("scale"), stringIDToTypeID("percentUnit"), 100.0);
        
        var outerGlowDesc = new ActionDescriptor();
        outerGlowDesc.putBoolean(stringIDToTypeID("enabled"), true);
        outerGlowDesc.putEnumerated(stringIDToTypeID("mode"), stringIDToTypeID("blendMode"), stringIDToTypeID("normal"));
        outerGlowDesc.putUnitDouble(stringIDToTypeID("opacity"), stringIDToTypeID("percentUnit"), {data.glow_opacity:.2f});
        // Конвертируем размер из пикселей в points через ratio (как в старой версии)
        var glow_size_pt = {glow_size_px:.2f} * ratio;
        outerGlowDesc.putUnitDouble(stringIDToTypeID("blur"), stringIDToTypeID("pointsUnit"), glow_size_pt);
        outerGlowDesc.putInteger(stringIDToTypeID("chokeMatte"), {int(data.glow_spread)});
        
        var glowColor = new ActionDescriptor();
        glowColor.putDouble(stringIDToTypeID("red"), {rgb[0]});
        glowColor.putDouble(stringIDToTypeID("green"), {rgb[1]});
        glowColor.putDouble(stringIDToTypeID("blue"), {rgb[2]});
        outerGlowDesc.putObject(stringIDToTypeID("color"), stringIDToTypeID("RGBColor"), glowColor);
        
        layerEffects.putObject(stringIDToTypeID("outerGlow"), stringIDToTypeID("outerGlow"), outerGlowDesc);
        glowMainDesc.putObject(stringIDToTypeID("to"), stringIDToTypeID("layerEffects"), layerEffects);
        
        executeAction(stringIDToTypeID("set"), glowMainDesc, DialogModes.NO);
        """.strip()
