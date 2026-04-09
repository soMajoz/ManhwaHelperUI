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
        var outerGlowDesc = new ActionDescriptor();
        outerGlowDesc.putBoolean(stringIDToTypeID("enabled"), true);
        outerGlowDesc.putEnumerated(stringIDToTypeID("mode"), stringIDToTypeID("blendMode"), stringIDToTypeID("normal"));
        outerGlowDesc.putUnitDouble(stringIDToTypeID("opacity"), stringIDToTypeID("percentUnit"), {data.glow_opacity:.2f});
        // Используем pixelsUnit напрямую без ratio для абсолютного размера в пикселях
        outerGlowDesc.putUnitDouble(stringIDToTypeID("blur"), stringIDToTypeID("pixelsUnit"), {glow_size_px:.2f});
        outerGlowDesc.putInteger(stringIDToTypeID("chokeMatte"), {int(data.glow_spread)});
        
        var glowColor = new ActionDescriptor();
        glowColor.putDouble(stringIDToTypeID("red"), {rgb[0]});
        glowColor.putDouble(stringIDToTypeID("green"), {rgb[1]});
        glowColor.putDouble(stringIDToTypeID("blue"), {rgb[2]});
        outerGlowDesc.putObject(stringIDToTypeID("color"), stringIDToTypeID("RGBColor"), glowColor);
        
        layerEffects.putObject(stringIDToTypeID("outerGlow"), stringIDToTypeID("outerGlow"), outerGlowDesc);
        """.strip()
