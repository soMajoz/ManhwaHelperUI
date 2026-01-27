import os
import json
from typing import Optional, Tuple
import win32com.client as win32
import pythoncom

try:
    # Импортируем photoshop_python_api
    import photoshop.api as ps
except ImportError:
    print("[WARNING] photoshop-python-api not installed. Using win32com fallback.")
    ps = None


class PhotoshopClient:
    """
    Клиент для взаимодействия с Photoshop.
    Поддерживает применение сложных стилей (обводка, свечение, градиент).
    """

    def __init__(self):
        """Инициализация подключения к Photoshop"""
        try:
            if ps:
                self.app = ps.Application()
                print(f"[PS] Connected via photoshop-python-api: {self.app.name}")
            else:
                # Fallback на win32com
                self.app = win32.GetObject(None, "Photoshop.Application")
                print(f"[PS] Connected via win32com")

            self._verify_connection()
        except Exception as e:
            print(f"[ERROR] Failed to connect to Photoshop: {e}")
            self.app = None

    def _verify_connection(self):
        """Проверяет доступность Photoshop"""
        try:
            if self.app:
                _ = self.app.name
                print("[PS] Connection verified")
                return True
        except:
            print("[ERROR] Photoshop connection lost")
            self.app = None
            return False

    def prepare_environment(self):
        """Настройка окружения Photoshop"""
        if not self.app:
            return

        try:
            if hasattr(self.app, 'preferences'):
                # Устанавливаем пиксели как единицу измерения
                self.app.preferences.rulerUnits = ps.Units.Pixels if ps else 1
                self.app.preferences.typeUnits = ps.TypeUnits.Pixels if ps else 1
                print("[PS] Environment prepared")
        except Exception as e:
            print(f"[WARNING] Could not set PS preferences: {e}")

    def create_export_group(self, name: str = "AI_Export") -> Optional[str]:
        """
        Создает новую группу (папку) в Photoshop для экспорта.

        Args:
            name: Название группы

        Returns:
            Имя созданной группы или None
        """
        if not self.app or not hasattr(self.app, 'documents') or len(self.app.documents) == 0:
            print("[ERROR] No active Photoshop document")
            return None

        try:
            doc = self.app.activeDocument
            layer_set = doc.layerSets.add()
            layer_set.name = name
            print(f"[PS] Created group: {name}")
            return layer_set.name
        except Exception as e:
            print(f"[ERROR] Failed to create group: {e}")
            return None

    def create_text_layer(self, bubble_data, style, group_name: str):
        """
        Создает текстовый слой в Photoshop с применением всех стилей.

        Args:
            bubble_data: BubbleData объект с координатами и текстом
            style: TextStyle объект с настройками
            group_name: Имя группы для добавления слоя
        """
        if not self.app or not hasattr(self.app, 'documents') or len(self.app.documents) == 0:
            print("[ERROR] No active document")
            return

        print(f"[PS] Creating text layer for bubble #{bubble_data.id}...")

        try:
            doc = self.app.activeDocument

            # === ПОДГОТОВКА ДАННЫХ ===
            hex_color = style.color_hex.lstrip('#')
            text_content = bubble_data.text_content or f"Bubble {bubble_data.id}"

            # Координаты
            final_x = bubble_data.x + style.padding_x
            final_y = bubble_data.y + style.padding_y
            final_w = bubble_data.w - (style.padding_x * 2)
            final_h = bubble_data.h - (style.padding_y * 2)

            if final_w < 10: final_w = 10
            if final_h < 10: final_h = 10

            # === JSX СКРИПТ ===
            jsx_script = self._build_jsx_script(
                text_content, hex_color, final_x, final_y, final_w, final_h,
                style, bubble_data, group_name
            )

            # === ВЫПОЛНЕНИЕ СКРИПТА ===
            try:
                self.app.doJavaScript(jsx_script)
                print(f"[PS] ✓ Layer created: '{text_content[:30]}...'")
            except Exception as e:
                print(f"[ERROR] JSX execution failed: {e}")
                # Пытаемся создать слой хотя бы без эффектов
                self._create_simple_layer(doc, text_content, hex_color, final_x, final_y, group_name)

        except Exception as e:
            print(f"[ERROR] Failed to create text layer: {e}")

    def _build_jsx_script(self, text, color_hex: str, x: int, y: int, w: int, h: int,
                          style, bubble_data, group_name: str) -> str:
        """
        Строит JSX скрипт для создания текстового слоя со всеми стилями.

        Returns:
            JSX код как строка
        """

        # === ПОДГОТОВКА ПЕРЕМЕННЫХ (ИСПРАВЛЕНИЕ F-STRING BACKSLASH) ===
        # Экранируем кавычки для JS строки
        safe_text = text.replace('"', '\\"').replace('\n', '\\r')

        # === МАППИНГ JUSTIFICATION ===
        j_map = {
            "left": "Justification.LEFT",
            "center": "Justification.CENTER",
            "right": "Justification.RIGHT",
            "justify": "Justification.CENTERJUSTIFIED"
        }
        js_just = j_map.get(style.justification, "Justification.CENTER")

        # === МАППИНГ ANTIALIASING ===
        aa_map = {
            "none": "AntiAlias.NONE",
            "sharp": "AntiAlias.SHARP",
            "crisp": "AntiAlias.CRISP",
            "strong": "AntiAlias.STRONG",
            "smooth": "AntiAlias.SMOOTH"
        }
        js_aa = aa_map.get(style.anti_alias_method, "AntiAlias.SMOOTH")

        # === ИНТЕРЛИНЬЯЖ ===
        if style.leading == "auto":
            js_auto_lead = "true"
            js_lead_val = "0"
        else:
            js_auto_lead = "false"
            js_lead_val = str(style.leading)

        # === ОБВОДКА ===
        has_stroke = 'true' if (style.stroke and style.stroke.enabled) else 'false'

        if style.stroke and style.stroke.enabled:
            stroke_color = style.stroke.color_hex.lstrip('#')
            s_pos_map = {"outside": "outsetFrame", "inside": "insetFrame", "center": "centeredFrame"}
            js_stroke_pos = s_pos_map.get(style.stroke.position, "outsetFrame")
            js_stroke_size = style.stroke.size
            js_stroke_op = style.stroke.opacity
        else:
            stroke_color = "000000"
            js_stroke_pos = "outsetFrame"
            js_stroke_size = 0
            js_stroke_op = 100

        # === ОБНАРУЖЕННЫЕ СТИЛИ (ПЕРЕОПРЕДЕЛЕНИЕ) ===
        text_color_override = bubble_data.text_color if bubble_data.text_color else color_hex
        stroke_override = bubble_data.stroke_color if bubble_data.stroke_enabled else stroke_color
        stroke_width_override = bubble_data.stroke_width if bubble_data.stroke_enabled else js_stroke_size

        # Подготовка булевых флагов для JS
        faux_bold_str = 'true' if style.faux_bold else 'false'
        faux_italic_str = 'true' if style.faux_italic else 'false'
        all_caps_str = 'true' if style.all_caps else 'false'
        small_caps_str = 'true' if style.small_caps else 'false'
        underline_str = 'true' if style.underline else 'false'
        strikethrough_str = 'true' if style.strikethrough else 'false'
        ligatures_str = 'true' if style.ligatures else 'false'
        old_style_str = 'true' if style.old_style else 'false'

        print(f"[PS] Style override: text={text_color_override}, stroke={stroke_override}({stroke_width_override}px)")

        jsx_script = f"""
(function() {{
    var doc = app.activeDocument;

    // === ВСПОМОГАТЕЛЬНАЯ ФУНКЦИЯ: Добавление обводки ===
    function addStroke(layerName, size, colorHex, opacity, positionIDStr) {{
        try {{
            // Используем ActionManager для добавления эффекта Stroke
            var idset = charIDToTypeID( "setd" );
            var desc = new ActionDescriptor();
            var idnull = charIDToTypeID( "null" );
            var ref = new ActionReference();
            var idPrpr = charIDToTypeID( "Prpr" );
            var idLefx = charIDToTypeID( "Lefx" );
            ref.putProperty( idPrpr, idLefx );
            var idLyr = charIDToTypeID( "Lyr " );
            ref.putName( idLyr, layerName );
            desc.putReference( idnull, ref );
            var idT = charIDToTypeID( "T   " );
            var desc2 = new ActionDescriptor();
            var idFrFX = charIDToTypeID( "FrFX" );
            var desc3 = new ActionDescriptor();
            var idenab = charIDToTypeID( "enab" );
            desc3.putBoolean( idenab, size > 0 );

            if (size > 0) {{
                var idStyle = charIDToTypeID( "Styl" );
                var idFStl = charIDToTypeID( "FStl" );
                var idPos = stringIDToTypeID(positionIDStr);
                desc3.putEnumerated( idStyle, idFStl, idPos );

                var idSize = charIDToTypeID( "Size" );
                desc3.putUnitDouble( idSize, charIDToTypeID( "#Pxl" ), size );

                // Цвет обводки
                var idClr = charIDToTypeID( "Clr " );
                var descClr = new ActionDescriptor();
                var idRd = charIDToTypeID( "Rd  " );
                var idGrn = charIDToTypeID( "Grn " );
                var idBl = charIDToTypeID( "Bl  " );

                var rgb = parseInt(colorHex, 16);
                var r = (rgb >> 16) & 255;
                var g = (rgb >> 8) & 255;
                var b = rgb & 255;

                descClr.putDouble( idRd, r );
                descClr.putDouble( idGrn, g );
                descClr.putDouble( idBl, b );

                var idRGBC = charIDToTypeID( "RGBC" );
                desc3.putObject( idClr, idRGBC, descClr );

                // Opacity
                var idOpct = charIDToTypeID( "Opct" );
                desc3.putUnitDouble( idOpct, charIDToTypeID( "#Prc" ), opacity );
            }}

            var idFrFX = charIDToTypeID( "FrFX" );
            desc2.putObject( idFrFX, idFrFX, desc3 );
            desc.putObject( idT, idLfx, desc2 );
            executeAction( idset, desc, DialogModes.NO );
        }} catch(e) {{
            // Игнорируем ошибки эффектов
        }}
    }}

    // === СОЗДАНИЕ СЛОЯ ===
    var textRef = doc.artLayers.add();
    textRef.kind = LayerKind.TEXT;
    textRef.name = "Bubble_{bubble_data.id}";

    var textObject = textRef.textItem;
    textObject.contents = "{safe_text}";
    textObject.position = [{x}, {y}];
    textObject.width = {w};
    textObject.height = {h};

    // === СТИЛИ ТЕКСТА ===
    textObject.font = "{style.font_name}";
    textObject.size = {style.font_size};
    textObject.justification = {js_just};
    textObject.antiAliasMethod = {js_aa};

    // Цвет
    var textColor = new SolidColor();
    textColor.rgb.hexValue = "{text_color_override}";
    textObject.color = textColor;

    // Масштабирование
    textObject.horizontalScale = {style.horizontal_scale};
    textObject.verticalScale = {style.vertical_scale};

    // Трекинг
    textObject.tracking = {style.tracking};

    // Интерлиньяж
    textObject.autoLeading = {js_auto_lead};
    if (!{js_auto_lead}) {{
        textObject.leading = {js_lead_val};
    }}

    // Флаги
    textObject.fauxBold = {faux_bold_str};
    textObject.fauxItalic = {faux_italic_str};
    textObject.allCaps = {all_caps_str};
    textObject.smallCaps = {small_caps_str};
    textObject.underline = {underline_str};
    textObject.strikethrough = {strikethrough_str};

    // OpenType
    textObject.ligatures = {ligatures_str};
    textObject.oldStyle = {old_style_str};

    // === ДОБАВЛЕНИЕ ОБВОДКИ ===
    if ({has_stroke} && {stroke_width_override} > 0) {{
        addStroke(textRef.name, {stroke_width_override}, "{stroke_override}", {js_stroke_op}, "{js_stroke_pos}");
    }}

    // === ПЕРЕМЕЩЕНИЕ В ГРУППУ ===
    if (doc.layerSets.length > 0) {{
        var groupLayer = doc.layerSets[doc.layerSets.length - 1];
        textRef.move(groupLayer, ElementPlacement.INSIDE);
    }}
}})();
        """

        return jsx_script

    def _create_simple_layer(self, doc, text: str, color_hex: str, x: int, y: int, group_name: str):
        """Создает простой текстовый слой без сложных эффектов (fallback)"""
        # Экранируем кавычки для JS
        safe_text = text.replace('"', '\\"').replace('\n', '\\r')
        safe_name = text[:20].replace('"', '')

        try:
            jsx_simple = f"""
            var doc = app.activeDocument;
            var textRef = doc.artLayers.add();
            textRef.kind = LayerKind.TEXT;
            textRef.name = "{safe_name}";

            var textObject = textRef.textItem;
            textObject.contents = "{safe_text}";
            textObject.position = [{x}, {y}];

            var textColor = new SolidColor();
            textColor.rgb.hexValue = "{color_hex}";
            textObject.color = textColor;
            """

            self.app.doJavaScript(jsx_simple)
            print(f"[PS] ✓ Simple layer created (fallback)")
        except Exception as e:
            print(f"[ERROR] Simple layer creation failed: {e}")

    def save_temp_view(self, temp_path: str) -> str:
        """
        Сохраняет текущий вид как PNG.
        Максимально примитивный метод для обхода ошибок путей в PS 2025.
        """
        if not self.app or len(self.app.documents) == 0:
            return None

        # 1. Принудительно меняем слэши на прямые (Linux-style),
        # так как JS в Photoshop ненавидит обратные слэши Windows
        clean_path = temp_path.replace("\\", "/")

        # 2. Формируем JS скрипт
        # ВАЖНО: Мы не передаем путь как аргумент функции, а вшиваем его прямо в строку.
        # Это исключает ошибки передачи аргументов через COM.
        jsx = f"""
        (function() {{
            try {{
                var doc = app.activeDocument;
                var file = new File("{clean_path}");

                var opts = new PNGSaveOptions();
                opts.compression = 0;
                opts.interlaced = false;

                doc.saveAs(file, opts, true, Extension.LOWERCASE);
                return "OK";
            }} catch(e) {{
                return "Error: " + e;
            }}
        }})();
        """

        try:
            # Выполняем скрипт
            result = self.app.doJavaScript(jsx)
            print(f"[PS] Save result: {result}")

            # Проверяем, создался ли файл физически
            if os.path.exists(temp_path):
                return temp_path
            else:
                print(f"[ERROR] File not found after save: {temp_path}")
                return None

        except Exception as e:
            print(f"[ERROR] Critical PS communication error: {e}")
            return None

