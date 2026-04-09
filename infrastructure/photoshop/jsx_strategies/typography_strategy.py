# -*- coding: utf-8 -*-
"""
Typography Block Strategy
Генерирует JSX код для типографских настроек
Принцип: Single Responsibility - только typography генерация
"""

from utils.text_presets import TextStyle


class TypographyBlockStrategy:
    """Стратегия для генерации JSX блока типографики"""
    
    # Маппинг justification
    JUSTIFICATION_MAP = {
        "left": "Justification.LEFT",
        "center": "Justification.CENTER",
        "right": "Justification.RIGHT",
        "justify": "Justification.JUSTIFYFULL",
    }

    # Маппинг anti-alias метода из пресета -> Photoshop AntiAlias.*
    ANTI_ALIAS_MAP = {
        "none": "AntiAlias.NONE",
        "sharp": "AntiAlias.SHARP",
        "crisp": "AntiAlias.CRISP",
        "strong": "AntiAlias.STRONG",
        "smooth": "AntiAlias.SMOOTH",
    }
    
    def is_applicable(self, data: TextStyle) -> bool:
        """Проверка что есть типографские настройки"""
        return isinstance(data, TextStyle)
    
    def generate(self, data: TextStyle, dpi_ratio: float = 1.0) -> str:
        """
        Генерирует JSX код для типографских настроек
        
        Args:
            data: TextStyle с параметрами типографики
            dpi_ratio: Коэффициент DPI
            
        Returns:
            JSX код для typography
        """
        if not self.is_applicable(data):
            return ""
        
        blocks = []
        
        # Faux Bold/Italic
        if data.faux_bold or data.faux_italic:
            blocks.append(f"""
        textItem.fauxBold = {str(data.faux_bold).lower()};
        textItem.fauxItalic = {str(data.faux_italic).lower()};
            """.strip())
        
        # Tracking (letter spacing)
        if data.tracking != 0:
            blocks.append(f"textItem.tracking = {data.tracking};")
        
        # Horizontal/Vertical Scale
        if data.horizontal_scale != 100 or data.vertical_scale != 100:
            blocks.append(f"""
        textItem.horizontalScale = {data.horizontal_scale};
        textItem.verticalScale = {data.vertical_scale};
            """.strip())
        
        # Leading (line spacing); если dpi_ratio is None — в JSX используется переменная fontRatio
        if data.leading and data.leading != "auto":
            leading_val = float(data.leading)
            # Fallback for Leading: Use ActionManager (V6-B verified) because DOM is flaky
            # ВАЖНО: Используем StringID "textLayer" вместо "layer" - проверено (V6-B)
            # Leading value passed here is already in points (if dpi_ratio used) or needs calc
            
            leading_pt = leading_val * dpi_ratio if dpi_ratio is not None else None
            final_leading_val = leading_pt if dpi_ratio is not None else f"{leading_val} * ratio"
            
            # Если значение - строка (expression), нужно вставить её в JSX
            # Если число - форматируем
            val_str = f"{final_leading_val:.2f}" if isinstance(final_leading_val, (int, float)) else final_leading_val
            
            blocks.append(f"""
        try {{
            var idSet = stringIDToTypeID("set");
            var desc = new ActionDescriptor();
            var ref = new ActionReference();
            ref.putProperty(stringIDToTypeID("property"), stringIDToTypeID("textStyle"));
            ref.putEnumerated(stringIDToTypeID("textLayer"), stringIDToTypeID("ordinal"), stringIDToTypeID("targetEnum"));
            desc.putReference(stringIDToTypeID("null"), ref);
            
            var styleDesc = new ActionDescriptor();
            styleDesc.putBoolean(stringIDToTypeID("autoLeading"), false);
            styleDesc.putUnitDouble(stringIDToTypeID("leading"), stringIDToTypeID("pointsUnit"), {val_str});
            
            desc.putObject(stringIDToTypeID("to"), stringIDToTypeID("textStyle"), styleDesc);
            executeAction(idSet, desc, DialogModes.NO);
        }} catch(e) {{
            // Fallback to DOM if AM fails
            try {{ textItem.autoLeading = false; textItem.leading = new UnitValue({val_str}, 'pt'); }} catch(e2) {{}}
        }} 
            """.strip())
        
        # Justification
        just = self.JUSTIFICATION_MAP.get(data.justification, "Justification.CENTER")
        blocks.append(f"textItem.justification = {just};")

        # Anti-alias method (сглаживание)
        # В presets.json хранится поле anti_alias_method (например, "smooth")
        # По умолчанию в TextStyle стоит "sharp"
        if hasattr(data, "anti_alias_method") and data.anti_alias_method:
            aa_key = str(data.anti_alias_method).lower()
            aa_value = self.ANTI_ALIAS_MAP.get(aa_key, "AntiAlias.SHARP")
            blocks.append(f"textItem.antiAliasMethod = {aa_value};")
        
        # Hyphenation and Hanging Punctuation
        if data.hyphenation:
            blocks.append("textItem.hyphenation = true;")
        
        if data.hanging_punctuation:
            blocks.append("textItem.hangingPunctuation = true;")
        
        return "\n".join(blocks) if blocks else ""
