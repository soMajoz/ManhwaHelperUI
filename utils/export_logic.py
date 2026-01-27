import ps_integration.api as ps


def apply_layer_style(doc, layer, style_data):
    """
    Применяет стили (Stroke, Gradient, Outer Glow) через ActionDescriptor.
    Это низкоуровневый код для Photoshop API.
    """
    app = ps.Application()

    # Делаем слой активным
    doc.activeLayer = layer

    # Descriptor для эффектов
    desc_effects = ps.ActionDescriptor()

    # 1. STROKE (Обводка)
    if style_data.get('stroke', {}).get('enabled'):
        desc_stroke = ps.ActionDescriptor()
        desc_stroke.putBoolean(app.stringIDToTypeID("enabled"), True)
        desc_stroke.putUnitDouble(app.stringIDToTypeID("size"), app.stringIDToTypeID("pixelsUnit"),
                                  style_data['stroke']['size'])

        # Color
        hex_color = style_data['stroke']['color'].lstrip('#')
        rgb = tuple(int(hex_color[i:i + 2], 16) for i in (0, 2, 4))

        desc_col = ps.ActionDescriptor()
        desc_col.putDouble(app.stringIDToTypeID("red"), rgb[0])
        desc_col.putDouble(app.stringIDToTypeID("green"), rgb[1])
        desc_col.putDouble(app.stringIDToTypeID("blue"), rgb[2])

        desc_stroke.putObject(app.stringIDToTypeID("color"), app.stringIDToTypeID("RGBColor"), desc_col)
        desc_effects.putObject(app.stringIDToTypeID("frameFX"), app.stringIDToTypeID("frameFX"), desc_stroke)

    # 2. OUTER GLOW (Внешнее свечение)
    if style_data.get('glow', {}).get('enabled'):
        desc_glow = ps.ActionDescriptor()
        desc_glow.putBoolean(app.stringIDToTypeID("enabled"), True)
        # Настройки свечения (упрощенно)
        desc_glow.putUnitDouble(app.stringIDToTypeID("size"), app.stringIDToTypeID("pixelsUnit"), 10)

        # Color Glow
        hex_glow = style_data['glow']['color'].lstrip('#')
        rgb_glow = tuple(int(hex_glow[i:i + 2], 16) for i in (0, 2, 4))

        desc_g_col = ps.ActionDescriptor()
        desc_g_col.putDouble(app.stringIDToTypeID("red"), rgb_glow[0])
        desc_g_col.putDouble(app.stringIDToTypeID("green"), rgb_glow[1])
        desc_g_col.putDouble(app.stringIDToTypeID("blue"), rgb_glow[2])

        desc_glow.putObject(app.stringIDToTypeID("color"), app.stringIDToTypeID("RGBColor"), desc_g_col)
        desc_effects.putObject(app.stringIDToTypeID("outerGlow"), app.stringIDToTypeID("outerGlow"), desc_glow)

    # Применяем дескриптор к слою
    try:
        desc_layer = ps.ActionDescriptor()
        desc_layer.putObject(app.stringIDToTypeID("layerEffects"), app.stringIDToTypeID("layerEffects"), desc_effects)
        app.executeAction(app.stringIDToTypeID("set"), desc_layer, ps.DialogModes.DisplayNoDialogs)
    except Exception as e:
        print(f"Error applying styles: {e}")


def export_bubbles_to_ps(bubbles):
    app = ps.Application()
    doc = app.activeDocument

    for b in bubbles:
        # Создаем текстовый слой
        new_layer = doc.artLayers.add()
        new_layer.kind = ps.LayerKind.TextLayer
        new_layer.textItem.contents = b.final_text if hasattr(b, 'final_text') else b.text_content
        new_layer.textItem.position = [b.x, b.y]
        new_layer.textItem.size = 30  # Default size, можно брать из пресетов

        # Применяем цвет текста
        if hasattr(b, 'style_data'):
            hex_main = b.style_data['text_hex'].lstrip('#')
            rgb = tuple(int(hex_main[i:i + 2], 16) for i in (0, 2, 4))
            text_color = ps.SolidColor()
            text_color.rgb.red = rgb[0]
            text_color.rgb.green = rgb[1]
            text_color.rgb.blue = rgb[2]
            new_layer.textItem.color = text_color

            # Применяем эффекты (Обводка, Свечение)
            apply_layer_style(doc, new_layer, b.style_data)
