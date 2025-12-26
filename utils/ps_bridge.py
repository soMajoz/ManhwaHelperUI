import photoshop.api as ps
import os
from .types_struct import BubbleData


class PhotoshopClient:
    def __init__(self):
        try:
            self.app = ps.Application()
            _ = self.app.name  # Проверка коннекта
            print(f"Connected to: {self.app.name}")
        except Exception as e:
            print(f"Ошибка подключения к Photoshop: {e}")
            self.app = None

    def prepare_environment(self):
        if not self.app: return
        try:
            self.app.preferences.rulerUnits = ps.Units.Pixels
            self.app.preferences.typeUnits = ps.TypeUnits.Pixels
        except:
            pass

    def create_export_group(self, name="new"):
        """Создает группу (папку) и возвращает её ИМЯ (строку)"""
        if not self.app or len(self.app.documents) == 0: return None

        # Создаем новую группу всегда, чтобы разделить экспорты
        doc = self.app.activeDocument
        layer_set = doc.layerSets.add()
        layer_set.name = name
        return layer_set.name

    def create_text_layer(self, bubble, preset, group_name):
        """
        Генерирует и выполняет JSX скрипт для создания текстового слоя
        со всеми настройками стиля.
        """
        if not self.app or len(self.app.documents) == 0: return

        # --- ПОДГОТОВКА ДАННЫХ ДЛЯ JS ---
        hex_color = preset.color_hex.lstrip('#')

        # Маппинг Justification
        j_map = {
            "left": "Justification.LEFT",
            "center": "Justification.CENTER",
            "right": "Justification.RIGHT",
            "justify": "Justification.CENTERJUSTIFIED"
        }
        js_just = j_map.get(preset.justification, "Justification.CENTER")

        # Маппинг AntiAlias
        aa_map = {
            "none": "AntiAlias.NONE",
            "sharp": "AntiAlias.SHARP",
            "crisp": "AntiAlias.CRISP",
            "strong": "AntiAlias.STRONG",
            "smooth": "AntiAlias.SMOOTH"
        }
        js_aa = aa_map.get(preset.anti_alias_method, "AntiAlias.SHARP")

        # Интерлиньяж
        if preset.leading == "auto":
            js_auto_lead = "true"
            js_lead_val = "0"
        else:
            js_auto_lead = "false"
            js_lead_val = str(preset.leading)

        # Геометрия
        pad_x = getattr(preset, 'padding_x', 0)
        pad_y = getattr(preset, 'padding_y', 0)
        h_scale = getattr(preset, 'horizontal_scale', 100)
        v_scale = getattr(preset, 'vertical_scale', 100)

        final_x = bubble.x + pad_x
        final_y = bubble.y + pad_y
        final_w = bubble.w - (pad_x * 2)
        final_h = bubble.h - (pad_y * 2)

        if final_w < 10: final_w = 10
        if final_h < 10: final_h = 10

        # --- ОБВОДКА (STROKE) ---
        # Проверяем наличие stroke в пресете (на случай старых конфигов)
        stroke = getattr(preset, 'stroke', None)
        has_stroke = 'true' if (stroke and stroke.enabled) else 'false'

        if stroke:
            stroke_color = stroke.color_hex.lstrip('#')
            # Маппинг позиции обводки
            s_pos_map = {"outside": "outsetFrame", "inside": "insetFrame", "center": "centeredFrame"}
            js_stroke_pos = s_pos_map.get(stroke.position, "outsetFrame")
            js_stroke_size = stroke.size
            js_stroke_op = stroke.opacity
        else:
            # Заглушки, чтобы не упало при формировании строки
            stroke_color = "000000"
            js_stroke_pos = "outsetFrame"
            js_stroke_size = 0
            js_stroke_op = 100

        # --- JSX СКРИПТ ---
        jsx_script = f"""
        (function() {{
            var doc = app.activeDocument;

            // --- ФУНКЦИЯ ДОБАВЛЕНИЯ ОБВОДКИ (ActionManager) ---
            function addStroke(layerName, size, colorHex, opacity, positionIDStr) {{
                var idset = charIDToTypeID("setd");
                var desc = new ActionDescriptor();
                var idnull = charIDToTypeID("null");
                    var ref = new ActionReference();
                    var idPrpr = charIDToTypeID("Prpr");
                    var idLefx = charIDToTypeID("Lefx");
                    ref.putProperty(idPrpr, idLefx);
                    var idLyr = charIDToTypeID("Lyr ");
                    ref.putName(idLyr, layerName);
                desc.putReference(idnull, ref);
                var idT = charIDToTypeID("T   ");
                    var desc2 = new ActionDescriptor();
                    var idFrFX = charIDToTypeID("FrFX");
                        var desc3 = new ActionDescriptor();
                        var idenab = charIDToTypeID("enab");
                        desc3.putBoolean(idenab, true);
                        var idStyle = charIDToTypeID("Styl");
                        var idFStl = charIDToTypeID("FStl");
                        var idPos = stringIDToTypeID(positionIDStr); 
                        desc3.putEnumerated(idStyle, idFStl, idPos);

                        var idPntT = charIDToTypeID("PntT");
                        var idFrFl = charIDToTypeID("FrFl");
                        var idSClr = charIDToTypeID("SClr");
                        desc3.putEnumerated(idPntT, idFrFl, idSClr);

                        var idOpct = charIDToTypeID("Opct");
                        desc3.putUnitDouble(idOpct, charIDToTypeID("#Prc"), opacity);

                        var idSz = charIDToTypeID("Sz  ");
                        desc3.putUnitDouble(idSz, charIDToTypeID("#Pxl"), size);

                        var idClr = charIDToTypeID("Clr ");
                            var descColor = new ActionDescriptor();
                            var idRd = charIDToTypeID("Rd  ");
                            descColor.putDouble(idRd, parseInt(colorHex.substring(0,2), 16));
                            var idGrn = charIDToTypeID("Grn ");
                            descColor.putDouble(idGrn, parseInt(colorHex.substring(2,4), 16));
                            var idBl = charIDToTypeID("Bl  ");
                            descColor.putDouble(idBl, parseInt(colorHex.substring(4,6), 16));
                        desc3.putObject(idClr, charIDToTypeID("RGBC"), descColor);
                    desc2.putObject(idFrFX, idFrFX, desc3);
                desc.putObject(idT, idLefx, desc2);
                executeAction(idset, desc, DialogModes.NO);
            }}

            function createBubble() {{
                var targetGroup = null;
                try {{ targetGroup = doc.layerSets.getByName("{group_name}"); }} 
                catch(e) {{ targetGroup = doc.layerSets.add(); targetGroup.name = "{group_name}"; }}

                var layer = targetGroup.artLayers.add();
                var layerName = "Box {bubble.id}";
                layer.name = layerName;
                layer.kind = LayerKind.TEXT;

                var ti = layer.textItem;
                ti.kind = TextType.PARAGRAPHTEXT;
                ti.position = [{final_x}, {final_y}];
                ti.width = {final_w};
                ti.height = {final_h};
                ti.contents = "new";

                // Базовые стили
                try {{ ti.font = "{preset.font_name}"; }} catch(e) {{}}
                ti.size = {preset.font_size};
                var col = new SolidColor();
                col.rgb.hexValue = "{hex_color}";
                ti.color = col;

                try {{ ti.horizontalScale = {h_scale}; ti.verticalScale = {v_scale}; }} catch(e) {{}}
                try {{ ti.tracking = {preset.tracking}; }} catch(e) {{}}

                if ({js_auto_lead}) {{ ti.useAutoLeading = true; }} 
                else {{ ti.useAutoLeading = false; ti.leading = {js_lead_val}; }}

                ti.antiAliasMethod = {js_aa};
                ti.justification = {js_just};

                // --- НОВЫЕ ТИПОГРАФСКИЕ НАСТРОЙКИ ---
                try {{
                    ti.fauxBold = {'true' if preset.faux_bold else 'false'};
                    ti.fauxItalic = {'true' if preset.faux_italic else 'false'};

                    if ({'true' if preset.all_caps else 'false'}) ti.capitalization = TextCase.ALLCAPS;
                    else if ({'true' if preset.small_caps else 'false'}) ti.capitalization = TextCase.SMALLCAPS;
                    else ti.capitalization = TextCase.NORMAL;

                    // Подчеркивание и зачеркивание
                    if ({'true' if preset.underline else 'false'}) ti.underline = UnderlineType.UNDERLINELINE;
                    if ({'true' if preset.strikethrough else 'false'}) ti.strikethrough = StrikethroughType.STRIKETHROUGHON;

                    // OpenType
                    ti.ligatures = {'true' if preset.ligatures else 'false'};
                    ti.discretionaryLigatures = {'true' if preset.discretionary_ligatures else 'false'};
                    ti.contextualLigatures = {'true' if preset.contextual_alternates else 'false'};
                    // ti.alternateLigatures = {'true' if preset.alternate_ligatures else 'false'}; // Мб не поддерживаться
                    ti.oldStyle = {'true' if preset.old_style else 'false'};
                    // ti.fractions = {'true' if preset.fractions else 'false'}; // Требует OTF
                    // ti.ordinals = {'true' if preset.ordinals else 'false'};

                    // Суб/Суперскрипт (BaselineShift)
                    if ({'true' if preset.subscript else 'false'}) {{
                         // Простой способ через baseline shift, т.к. enum может отличаться
                         ti.baselineShift = - (ti.size * 0.3);
                         ti.size = ti.size * 0.7; 
                    }}
                    if ({'true' if preset.superscript else 'false'}) {{
                         ti.baselineShift = (ti.size * 0.4);
                         ti.size = ti.size * 0.7;
                    }}

                }} catch(e) {{}}

                try {{ ti.hangingPunctuation = {'true' if preset.hanging_punctuation else 'false'}; }} catch(e) {{}}
                try {{ ti.hyphenation = {'true' if preset.hyphenation else 'false'}; }} catch(e) {{}}

                // --- ПРИМЕНЕНИЕ ОБВОДКИ ---
                if ({has_stroke}) {{
                    addStroke(layerName, {js_stroke_size}, "{stroke_color}", {js_stroke_op}, "{js_stroke_pos}");
                }}
            }}

            doc.suspendHistory("Create Box {bubble.id}", "createBubble()");
        }})();
        """

        try:
            self.app.doJavaScript(jsx_script)
        except Exception as e:
            print(f"JS Error: {e}")

    # --- Старые методы ---
    def save_temp_view(self, temp_path):
        if not self.app or len(self.app.documents) == 0: return None
        doc = self.app.activeDocument
        abs_path = os.path.abspath(temp_path).replace("\\", "/")

        js = f"""
        var doc = app.activeDocument;
        var file = new File("{abs_path}");
        var opts = new PNGSaveOptions();
        opts.compression = 0; opts.interlaced = false;
        doc.saveAs(file, opts, true, Extension.LOWERCASE);
        """
        try:
            self.app.doJavaScript(js)
        except:
            pass
        return abs_path
