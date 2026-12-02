import os
import math
import tempfile
import win32com.client as win32
from typing import Optional, Tuple
import uuid

try:
    import photoshop.api as ps
except ImportError:
    ps = None


def _escape_js_string(value: object, *, preserve_lines: bool = True) -> str:
    """Escape a Python value for an ExtendScript double-quoted string."""
    text = str(value or "")
    text = text.replace("\\", "\\\\").replace('"', '\\"')
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")
    return text.replace("\n", "\\r" if preserve_lines else " ")


def _layer_name_from_text(text: object) -> str:
    """Use visible bubble text as a stable, single-line Photoshop layer name."""
    normalized = " ".join(str(text or "").split())
    return (normalized or "empty text")[:240]


def _bounded_effect_px(value: object, maximum: float) -> float:
    """Keep untrusted style values within a Photoshop-safe pixel range."""
    try:
        parsed = float(value or 0.0)
    except (TypeError, ValueError):
        parsed = 0.0
    if not math.isfinite(parsed):
        parsed = 0.0
    return max(0.0, min(float(maximum), parsed))


class PhotoshopClient:
    """
    Клиент для Photoshop.
    Версия: FINAL PRODUCTION (Fixed Units: Force Pixels)
    """

    def __init__(self):
        self.app = None
        try:
            self.app = win32.GetObject(None, "Photoshop.Application")
            print(f"[PS] Connected via win32com: {self.app.Version}")
        except Exception as e:
            print(f"[ERROR] Failed to connect to Photoshop: {e}")

    def _verify_connection(self):
        try:
            return bool(self.app.Name) if self.app else False
        except:
            return False

    def prepare_environment(self):
        if not self.app: return
        try:
            # Пытаемся выставить пиксели глобально, но надежнее использовать UnitValue в JSX
            self.app.preferences.rulerUnits = 1  # Pixels
            self.app.preferences.typeUnits = 1  # Pixels
        except:
            pass

    def _hex_to_rgb(self, hex_str: str) -> Tuple[int, int, int]:
        try:
            if not hex_str: return (0, 0, 0)
            hex_str = hex_str.lstrip('#')
            if len(hex_str) != 6: return (0, 0, 0)
            return tuple(int(hex_str[i:i + 2], 16) for i in (0, 2, 4))
        except:
            return (0, 0, 0)

    def _run_jsx(self, jsx_code: str):
        try:
            fd, path = tempfile.mkstemp(suffix=".jsx", text=True)
            with os.fdopen(fd, 'w', encoding='utf-8') as f:
                f.write(jsx_code)
            self.app.DoJavaScriptFile(path, [], 1)
            try:
                os.remove(path)
            except:
                pass
        except Exception as e:
            print(f"[ERROR] JSX Execution Failed: {e}")

    # =========================================================================
    # ВСПОМОГАТЕЛЬНЫЕ МЕТОДЫ
    # =========================================================================

    def get_document_count(self) -> int:
        return len(self.app.documents) if self.app else 0

    def activate_document_by_index(self, index_1_based: int) -> bool:
        if not self.app: return False
        try:
            # Получаем документы в том порядке, в котором их отдает Photoshop
            # (обычно это порядок открытия или вкладок).
            # НЕ СОРТИРУЕМ по имени, чтобы совпадало с вкладками.
            docs = [d for d in self.app.documents]
            
            if 1 <= index_1_based <= len(docs):
                self.app.activeDocument = docs[index_1_based - 1]
                return True
        except:
            pass
        return False

    def save_temp_view(self, temp_path: str) -> str:
        """
        Сохраняет текущий вид документа во временный файл PNG.
        Использует максимальное сжатие (9), чтобы файл не весил 200Мб.
        """
        if not self.app or len(self.app.documents) == 0: return None

        clean_path = os.path.abspath(temp_path).replace("\\", "/")

        jsx = f"""
        (function() {{
            try {{
                var doc = app.activeDocument;
                var f = new File("{clean_path}");

                var o = new PNGSaveOptions();
                // 0 = Без сжатия (Огромный файл), 9 = Макс. сжатие
                o.compression = 9; 
                o.interlaced = false;

                doc.saveAs(f, o, true, Extension.LOWERCASE);
                return "OK";
            }} catch(e) {{ return "Error: " + e; }}
        }})();
        """
        self._run_jsx(jsx)

        if os.path.exists(temp_path):
            return temp_path
        
        return None

    def create_export_group(self, name: str = "AI_Export") -> Optional[str]:
        if not self.app or len(self.app.documents) == 0: return None
        jsx = f"""
        (function() {{
            var doc = app.activeDocument;
            try {{ var g = doc.layerSets.getByName("{name}"); }} 
            catch(e) {{ var g = doc.layerSets.add(); g.name = "{name}"; }}
        }})();
        """
        self._run_jsx(jsx)
        return name

    # =========================================================================
    # СОЗДАНИЕ СЛОЯ И СТИЛЕЙ
    # =========================================================================

    def create_text_layer(self, bubble_data, style, group_name: str):
        if not self.app or len(self.app.documents) == 0: return

        try:
            # Проверка что style передан
            if style is None:
                print("[PS DEBUG] WARNING: style is None, using defaults", flush=True)
                style = {}  # Используем пустой словарь для дефолтных значений
            
            def s_get(attr, default=None):
                if isinstance(style, dict):
                    val = style.get(attr, default)
                else:
                    # Для dataclass объектов используем getattr
                    val = getattr(style, attr, default)
                    # Отладка для anti_alias_method
                    if attr == "anti_alias_method":
                        print(f"[PS DEBUG] s_get('{attr}') = '{val}' (default: '{default}'), style type: {type(style).__name__}", flush=True)
                return val

            x, y = bubble_data.x, bubble_data.y
            w, h = max(20, bubble_data.w), max(20, bubble_data.h)

            # --- AUTO-CENTERING OVERRIDE ---
            # If "Center Text" tool was used, we have precise Y and H calculated to fit text tight
            forced_baseline_shift = None
            if hasattr(bubble_data, 'auto_centered_coords') and bubble_data.auto_centered_coords:
                acc = bubble_data.auto_centered_coords
                if 'y' in acc and 'h' in acc:
                    # Log override
                    print(f"[PS] Layer #{bubble_data.id}: Using Auto-Centered coords. "
                          f"Y: {y}->{acc['y']}, H: {h}->{acc['h']}", flush=True)
                    y = acc['y']
                    h = max(20, acc['h'])
                if 'bs' in acc:
                    forced_baseline_shift = acc['bs']
                    print(f"[PS] Layer #{bubble_data.id}: Using Auto-Centered Baseline Shift: {forced_baseline_shift}", flush=True)

            if bubble_data.text_color and bubble_data.text_color != "#000000":
                final_text_color = bubble_data.text_color
            else:
                # Получаем color_hex из пресета (может быть с # или без, _hex_to_rgb обработает оба варианта)
                color_from_preset = s_get('color_hex', '000000')
                # Если из JSON пришло без #, добавляем для единообразия
                if color_from_preset and not color_from_preset.startswith('#'):
                    final_text_color = '#' + color_from_preset
                else:
                    final_text_color = color_from_preset or '#000000'
            tc_r, tc_g, tc_b = self._hex_to_rgb(final_text_color)

            # STROKE
            st_obj = s_get("stroke")
            preset_st = st_obj.enabled if hasattr(st_obj, 'enabled') else st_obj.get('enabled', False) if isinstance(
                st_obj, dict) else False
            has_stroke = False
            sc_r, sc_g, sc_b = (255, 255, 255)
            s_size = 0.0
            s_opacity = 100.0
            if bubble_data.stroke_enabled:
                has_stroke = True
                sc_r, sc_g, sc_b = self._hex_to_rgb(bubble_data.stroke_color)
                s_size = _bounded_effect_px(bubble_data.stroke_width, 128.0)
                s_opacity = float(getattr(bubble_data, 'stroke_opacity', 100.0))
            elif preset_st:
                has_stroke = True
                c = st_obj.color_hex if hasattr(st_obj, 'color_hex') else st_obj.get('color_hex', 'FFFFFF')
                if isinstance(c, str) and c.startswith('#'):
                    c = c.lstrip('#')
                sc_r, sc_g, sc_b = self._hex_to_rgb(c)
                s_size = float(st_obj.size if hasattr(st_obj, 'size') else st_obj.get('size', 2))
                s_opacity = float(st_obj.opacity if hasattr(st_obj, 'opacity') else st_obj.get('opacity', 100.0))

            # SECOND / OUTER STROKE. Its stored width is only the visible
            # outer-ring width; JSX converts it to a cumulative layer-effect
            # size when the first stroke is also present.
            has_double_stroke = bool(getattr(bubble_data, 'double_stroke_enabled', False))
            ds_r, ds_g, ds_b = (0, 0, 0)
            ds_size = 0.0
            ds_opacity = 100.0
            if has_double_stroke:
                double_color = getattr(bubble_data, 'double_stroke_color', '#000000')
                # Adjacent outlines with the same rendered color collapse into
                # one physical contour and must never be exported as two.
                if has_stroke and str(double_color).lstrip('#').lower() == str(bubble_data.stroke_color).lstrip('#').lower():
                    has_double_stroke = False
                else:
                    ds_r, ds_g, ds_b = self._hex_to_rgb(double_color)
                    ds_size = _bounded_effect_px(
                        getattr(bubble_data, 'double_stroke_width', 0.0), 128.0,
                    )
                    ds_opacity = float(getattr(bubble_data, 'double_stroke_opacity', 100.0))
                    has_double_stroke = ds_size > 0.0

            # GLOW
            has_glow = False
            gl_r, gl_g, gl_b = (255, 255, 255)
            gl_size = 0.0
            gl_spread = 0.0
            gl_opacity = 75.0
            if bubble_data.glow_enabled:
                has_glow = True
                gl_r, gl_g, gl_b = self._hex_to_rgb(bubble_data.glow_color)
                gl_size = _bounded_effect_px(
                    bubble_data.glow_size if bubble_data.glow_size else 15, 250.0,
                )
                gl_spread = float(getattr(bubble_data, 'glow_spread', 0))
                gl_opacity = float(getattr(bubble_data, 'glow_opacity', 75.0))

            # GRADIENT
            has_grad = False
            gr1_r, gr1_g, gr1_b = (0, 0, 0)
            gr2_r, gr2_g, gr2_b = (255, 255, 255)
            gr_angle = 90.0
            gr_blend_mode = "normal"
            gr_opacity = 100.0
            gr_reverse = False
            gr_align = True
            gr_scale = 100.0
            gr_type = "linear"  # linear, radial, angle, reflected, diamond

            if bubble_data.gradient_enabled:
                has_grad = True
                gr1_r, gr1_g, gr1_b = self._hex_to_rgb(bubble_data.gradient_color1)
                gr2_r, gr2_g, gr2_b = self._hex_to_rgb(bubble_data.gradient_color2)
                # Correct angle passing (raw angle)
                gr_angle = float(getattr(bubble_data, 'gradient_angle', 90.0))
                gr_blend_mode = getattr(bubble_data, 'gradient_blend_mode', 'normal')
                gr_opacity = float(getattr(bubble_data, 'gradient_opacity', 100.0))
                gr_reverse = getattr(bubble_data, 'gradient_reverse', False)
                gr_align = getattr(bubble_data, 'gradient_align', True)
                gr_scale = float(getattr(bubble_data, 'gradient_scale', 100.0))
                gr_type = getattr(bubble_data, 'gradient_type', 'linear')

            # Экспорт в Photoshop без ведущей * (если идёт * и после неё текст — убираем *)
            raw = (bubble_data.text_content or "empty text").strip()
            if raw.startswith("*"):
                raw = raw[1:].lstrip()
            text_content = raw or "empty text"

            # --- Typography Settings ---
            # Отладка: проверяем значение anti_alias_method из пресета
            anti_alias_value = s_get("anti_alias_method", "sharp")
            if anti_alias_value != "sharp":
                print(f"[PS] Using anti_alias_method from preset: '{anti_alias_value}'", flush=True)
            else:
                print(f"[PS] Using default anti_alias_method: 'sharp' (preset value: {repr(anti_alias_value)})", flush=True)

            # Коррекция leading: в пресетах используется строка "auto",
            # которая в старой логике означала "не задавать явное значение".
            raw_leading = s_get("leading", None)
            
            # Priority: 
            # 1. Computed Leading (from text_form_service) - ensures WYSIWYG
            # 2. Explicit Preset Leading (if not "auto")
            # 3. None (Auto)
            
            leading_val = None
            if hasattr(bubble_data, 'computed_leading') and bubble_data.computed_leading is not None:
                leading_val = float(bubble_data.computed_leading)
                print(f"[PS] Using computed leading: {leading_val:.2f}pt", flush=True)
            elif isinstance(raw_leading, str) and raw_leading.lower() == "auto":
                leading_val = None
            else:
                leading_val = raw_leading
            
            # Baseline shift: override if forced, else use style
            computed_bs = forced_baseline_shift if forced_baseline_shift is not None else s_get("baseline_shift", None)

            typo_params = {
                'anti_alias': anti_alias_value,
                'hyphenation': s_get("hyphenation", None),
                'hanging_punctuation': s_get("hanging_punctuation", None),
                'faux_bold': s_get("faux_bold", None),
                'faux_italic': s_get("faux_italic", None),
                'kerning': s_get("kerning", None),  # 'optical', 'metrics', или число
                'tracking': s_get("tracking", None),  # число
                'leading': leading_val,  # None = auto, число = явно заданный интерлиньяж
                'horizontal_scale': s_get("horizontal_scale", None),  # процент, None = 100
                'vertical_scale': s_get("vertical_scale", None),  # процент, None = 100
                'baseline_shift': computed_bs,  # смещение в пунктах
            }
            # Определяем размер шрифта: приоритет computed_font_size -> font_size из пресета
            computed_size = getattr(bubble_data, 'computed_font_size', None)
            preset_size = s_get("font_size", 12)
            final_size = computed_size if computed_size else preset_size
            
            if computed_size:
                print(f"[PS] Bubble #{bubble_data.id}: Using computed font size {computed_size}pt (preset was {preset_size}pt)", flush=True)
            else:
                print(f"[PS] Bubble #{bubble_data.id}: Using preset font size {preset_size}pt (no computed size)", flush=True)

            jsx = self._build_jsx_stringid(
                text=text_content,
                font=s_get("font_name", "ArialMT"),
                size=final_size,
                just=s_get("justification", "center"),
                tc=(tc_r, tc_g, tc_b),
                rect=(x, y, w, h),
                group=group_name,
                stroke=(has_stroke, s_size, sc_r, sc_g, sc_b, s_opacity) if has_stroke else None,
                double_stroke=(has_double_stroke, ds_size, ds_r, ds_g, ds_b, ds_opacity) if has_double_stroke else None,
                glow=(has_glow, gl_size, gl_spread, gl_r, gl_g, gl_b, gl_opacity) if has_glow else None,
                grad=(has_grad, gr_angle, gr_blend_mode, gr_opacity, gr_reverse, gr_align, gr_scale, gr_type,
                      gr1_r, gr1_g, gr1_b, gr2_r, gr2_g, gr2_b) if has_grad else None,
                typo=typo_params
            )

            self._run_jsx(jsx)
            print(f"[PS] Layer #{bubble_data.id} sent.")

        except Exception as e:
            print(f"[ERROR] Create layer failed: {e}")

    def _build_jsx_stringid(self, text, font, size, just, tc, rect, group,
                            stroke=None, double_stroke=None, glow=None, grad=None, typo=None) -> str:

        safe_text = _escape_js_string(text, preserve_lines=True)
        safe_layer_name = _escape_js_string(_layer_name_from_text(text), preserve_lines=False)
        safe_font = _escape_js_string(font, preserve_lines=False)
        safe_group = _escape_js_string(group, preserve_lines=False)
        j_map = {"left": "Justification.LEFT", "center": "Justification.CENTER",
                 "right": "Justification.RIGHT", "justify": "Justification.CENTERJUSTIFIED"}
        js_just = j_map.get(just, "Justification.CENTER")
        
        # Typography parameters
        if typo is None:
            typo = {}
        
        # Anti-Alias Map
        aa_method = typo.get('anti_alias', 'sharp')
        print(f"[PS DEBUG] _build_jsx_stringid: aa_method from typo_params = '{aa_method}'", flush=True)
        aa_map = {
            "none": "AntiAlias.NONE",
            "sharp": "AntiAlias.SHARP",
            "crisp": "AntiAlias.CRISP",
            "strong": "AntiAlias.STRONG",
            "smooth": "AntiAlias.SMOOTH"
        }
        js_aa = aa_map.get(aa_method.lower(), "AntiAlias.SHARP")
        if aa_method.lower() not in aa_map:
            print(f"[PS DEBUG] WARNING: aa_method '{aa_method}' not found in map, using default 'AntiAlias.SHARP'", flush=True)
        else:
            print(f"[PS DEBUG] Mapped '{aa_method}' -> {js_aa}", flush=True)

        tc_r, tc_g, tc_b = tc
        x, y, w, h = rect

        def f(val): return "{:.6f}".format(float(val))
        
        # Распаковка эффектов (только если заданы)
        has_stroke = stroke is not None
        has_double_stroke = double_stroke is not None
        has_glow = glow is not None
        has_grad = grad is not None
        
        if has_stroke:
            _, s_sz, s_r, s_g, s_b, s_opac = stroke
            s_sz = _bounded_effect_px(s_sz, 128.0)
        if has_double_stroke:
            _, ds_sz, ds_r, ds_g, ds_b, ds_opac = double_stroke
            ds_sz = _bounded_effect_px(ds_sz, 128.0)
        if has_glow:
            _, gl_sz, gl_spr, gl_r, gl_g, gl_b, gl_opac = glow
            gl_sz = _bounded_effect_px(gl_sz, 250.0)
        if has_grad:
            _, gr_ang, gr_blend, gr_opac, gr_rev, gr_align_val, gr_scl, gr_tp, g1_r, g1_g, g1_b, g2_r, g2_g, g2_b = grad

        # === БЛОЧНАЯ СТРУКТУРА JSX ===
        # Генерируем JSX код блоками - добавляем только то, что задано
        
        # Подготовка переменных для DPI коррекции и сохранение окружения
        jsx_vars = [
            "var originalRuler = app.preferences.rulerUnits;",
            "var originalType = app.preferences.typeUnits;",
            "var originalBaseUnit = UnitValue.baseUnit;",
            "app.preferences.rulerUnits = Units.PIXELS;",
            "app.preferences.typeUnits = TypeUnits.POINTS;",
            "try {",
            "    var doc = app.activeDocument;",
            "    var res = doc.resolution;",
            "    var ratio = 72.0 / res;",
            "",
            "    // Геометрия в абсолютных пикселях",
            f"    var x_px = {x};",
            f"    var y_px = {y};",
            f"    var w_px = {w};",
            f"    var h_px = {h};",
            "",
            "    // Типографика конвертируется в пункты",
            f"    var size_pt = {size} * ratio;",
        ]
        
        # Добавляем переменные для эффектов только если они нужны
        if has_stroke:
            jsx_vars.append(f"    var stroke_px = {f(s_sz)};")
        if has_double_stroke:
            jsx_vars.append(f"    var double_stroke_px = {f(ds_sz)};")
            if has_stroke:
                jsx_vars.append(
                    "    var outer_stroke_px = Math.min(256.0, stroke_px + double_stroke_px);"
                )
        if has_glow:
            jsx_vars.append(f"    var blur_px = {f(gl_sz)};")
        if typo.get('baseline_shift') is not None:
            jsx_vars.append(f"    var baseline_pt = {f(typo['baseline_shift'])} * ratio;")
        if typo.get('leading') is not None:
            jsx_vars.append(f"    var leading_pt = {f(typo['leading'])} * ratio;")
        
        jsx_vars_code = "\n            ".join(jsx_vars)
        
        # Создание слоя и базовые настройки
        jsx_base = f"""
            var targetGroup;
            try {{ targetGroup = doc.layerSets.getByName("{safe_group}"); }}
            catch(e) {{ targetGroup = doc.layerSets.add(); targetGroup.name = "{safe_group}"; }}

            var layer = targetGroup.artLayers.add();
            layer.kind = LayerKind.TEXT;
            layer.name = "{safe_layer_name}";
            var createdLayerId = layer.id;
            var ti = layer.textItem;
            ti.kind = TextType.PARAGRAPHTEXT;

            // Позиция и размеры (используем Points и ratio для абсолютной стабильности на любом DPI)
            ti.position = [new UnitValue(x_px * ratio, "pt"), new UnitValue(y_px * ratio, "pt")];
            ti.width = new UnitValue(w_px * ratio, "pt"); 
            ti.height = new UnitValue(h_px * ratio, "pt");

            // Текст и шрифт
            ti.contents = "{safe_text}";
            try {{ ti.font = "{safe_font}"; }} catch(e) {{ alert("Font Error: " + e); }}

            // Размер и выравнивание
            ti.size = new UnitValue(size_pt, "pt");
            ti.justification = {js_just};
            
            // Цвет
            var sc = new SolidColor(); 
            sc.rgb.red = {tc_r}; 
            sc.rgb.green = {tc_g}; 
            sc.rgb.blue = {tc_b};
            ti.color = sc;
            
            // Сглаживание
            try {{ ti.antiAliasMethod = {js_aa}; }} catch(e) {{}}
        """
        
        # БЛОК: Типографика (добавляем только заданные параметры)
        jsx_typo = []
        
        # Leading (интерлиньяж)
        leading_val = typo.get('leading')
        if leading_val is not None:
            # Fallback for Leading: Use ActionManager (V6-B verified) because DOM is flaky
            if leading_val is not None:
                # ВАЖНО: Используем StringID "textLayer" вместо "layer" - проверено (V6-B)
                jsx_typo.append("""
                try {
                    var idSet = stringIDToTypeID("set");
                    var desc = new ActionDescriptor();
                    var ref = new ActionReference();
                    ref.putProperty(stringIDToTypeID("property"), stringIDToTypeID("textStyle"));
                    ref.putEnumerated(stringIDToTypeID("textLayer"), stringIDToTypeID("ordinal"), stringIDToTypeID("targetEnum"));
                    desc.putReference(stringIDToTypeID("null"), ref);
                    
                    var styleDesc = new ActionDescriptor();
                    styleDesc.putBoolean(stringIDToTypeID("autoLeading"), false);
                    styleDesc.putUnitDouble(stringIDToTypeID("leading"), stringIDToTypeID("pointsUnit"), leading_pt);
                    
                    desc.putObject(stringIDToTypeID("to"), stringIDToTypeID("textStyle"), styleDesc);
                    executeAction(idSet, desc, DialogModes.NO);
                } catch(e) {
                    // Fallback to DOM if AM fails (unlikely given verification)
                    try { ti.autoLeading = false; ti.leading = new UnitValue(leading_pt, 'pt'); } catch(e2) {}
                }
                """)
        
        # Hyphenation (переносы)
        if typo.get('hyphenation') is not None:
            val = "true" if typo['hyphenation'] else "false"
            jsx_typo.append(f"try {{ ti.hyphenation = {val}; }} catch(e) {{}}")
        
        # Hanging Punctuation (висячая пунктуация)
        if typo.get('hanging_punctuation') is not None:
            val = "true" if typo['hanging_punctuation'] else "false"
            jsx_typo.append(f"try {{ ti.hangingPunctuation = {val}; }} catch(e) {{}}")
        
        # Faux Bold (псевдополужирный)
        if typo.get('faux_bold') is not None:
            val = "true" if typo['faux_bold'] else "false"
            jsx_typo.append(f"try {{ ti.fauxBold = {val}; }} catch(e) {{}}")
        
        # Faux Italic (псевдокурсивный)
        if typo.get('faux_italic') is not None:
            val = "true" if typo['faux_italic'] else "false"
            jsx_typo.append(f"try {{ ti.fauxItalic = {val}; }} catch(e) {{}}")
        
        # Tracking (трекинг между всеми символами)
        if typo.get('tracking') is not None:
            jsx_typo.append(f"try {{ ti.tracking = {typo['tracking']}; }} catch(e) {{}}")
        
        # Horizontal Scale (масштаб по горизонтали)
        if typo.get('horizontal_scale') is not None:
            jsx_typo.append(f"try {{ ti.horizontalScale = {typo['horizontal_scale']}; }} catch(e) {{}}")
        
        # Vertical Scale (масштаб по вертикали)
        if typo.get('vertical_scale') is not None:
            jsx_typo.append(f"try {{ ti.verticalScale = {typo['vertical_scale']}; }} catch(e) {{}}")
        
        # Baseline Shift (смещение базовой линии)
        if typo.get('baseline_shift') is not None:
            jsx_typo.append(f"try {{ ti.baselineShift = new UnitValue(baseline_pt, 'pt'); }} catch(e) {{}}")
        
        # Kerning - обрабатывается отдельно через ActionDescriptor, если нужно
        # ti.kerning не поддерживается, нужен более сложный подход
        
        jsx_typo_code = "\n            ".join(jsx_typo) if jsx_typo else "// No additional typography settings"

        # БЛОК: Селект слоя для применения эффектов
        jsx_select = f"""
            var dSel = new ActionDescriptor();
            var rSel = new ActionReference();
            rSel.putIdentifier(stringIDToTypeID("layer"), createdLayerId);
            dSel.putReference(stringIDToTypeID("null"), rSel);
            dSel.putBoolean(stringIDToTypeID("makeVisible"), false);
            executeAction(stringIDToTypeID("select"), dSel, DialogModes.NO);
        """
        
        # БЛОК: Эффекты (только если хоть один эффект задан)
        jsx_effects = ""
        if has_stroke or has_double_stroke or has_glow or has_grad:
            effects_parts = []
            
            # Stroke (обводка)
            if has_stroke and has_double_stroke:
                effects_parts.append(f"""
                    // === DOUBLE STROKE (outer first, inner above it) ===
                    var strokeList = new ActionList();

                    var outerStroke = new ActionDescriptor();
                    outerStroke.putBoolean(stringIDToTypeID("enabled"), true);
                    outerStroke.putEnumerated(stringIDToTypeID("style"), stringIDToTypeID("frameStyle"), stringIDToTypeID("outsetFrame"));
                    outerStroke.putEnumerated(stringIDToTypeID("paintType"), stringIDToTypeID("frameFill"), stringIDToTypeID("solidColor"));
                    outerStroke.putEnumerated(stringIDToTypeID("mode"), stringIDToTypeID("blendMode"), stringIDToTypeID("normal"));
                    outerStroke.putUnitDouble(stringIDToTypeID("opacity"), stringIDToTypeID("percentUnit"), {ds_opac});
                    outerStroke.putUnitDouble(stringIDToTypeID("size"), stringIDToTypeID("pixelsUnit"), outer_stroke_px);
                    var outerStrokeColor = new ActionDescriptor();
                    outerStrokeColor.putDouble(stringIDToTypeID("red"), {ds_r});
                    outerStrokeColor.putDouble(stringIDToTypeID("green"), {ds_g});
                    outerStrokeColor.putDouble(stringIDToTypeID("blue"), {ds_b});
                    outerStroke.putObject(stringIDToTypeID("color"), stringIDToTypeID("RGBColor"), outerStrokeColor);
                    strokeList.putObject(stringIDToTypeID("frameFX"), outerStroke);

                    var innerStroke = new ActionDescriptor();
                    innerStroke.putBoolean(stringIDToTypeID("enabled"), true);
                    innerStroke.putEnumerated(stringIDToTypeID("style"), stringIDToTypeID("frameStyle"), stringIDToTypeID("outsetFrame"));
                    innerStroke.putEnumerated(stringIDToTypeID("paintType"), stringIDToTypeID("frameFill"), stringIDToTypeID("solidColor"));
                    innerStroke.putEnumerated(stringIDToTypeID("mode"), stringIDToTypeID("blendMode"), stringIDToTypeID("normal"));
                    innerStroke.putUnitDouble(stringIDToTypeID("opacity"), stringIDToTypeID("percentUnit"), {s_opac});
                    innerStroke.putUnitDouble(stringIDToTypeID("size"), stringIDToTypeID("pixelsUnit"), stroke_px);
                    var innerStrokeColor = new ActionDescriptor();
                    innerStrokeColor.putDouble(stringIDToTypeID("red"), {s_r});
                    innerStrokeColor.putDouble(stringIDToTypeID("green"), {s_g});
                    innerStrokeColor.putDouble(stringIDToTypeID("blue"), {s_b});
                    innerStroke.putObject(stringIDToTypeID("color"), stringIDToTypeID("RGBColor"), innerStrokeColor);
                    strokeList.putObject(stringIDToTypeID("frameFX"), innerStroke);
                    fx.putList(stringIDToTypeID("frameFXMulti"), strokeList);
                """)
            elif has_stroke:
                effects_parts.append(f"""
                    // === STROKE (Обводка) ===
                    var s = new ActionDescriptor();
                    s.putBoolean(stringIDToTypeID("enabled"), true);
                    s.putEnumerated(stringIDToTypeID("style"), stringIDToTypeID("frameStyle"), stringIDToTypeID("outsetFrame"));
                    s.putEnumerated(stringIDToTypeID("paintType"), stringIDToTypeID("frameFill"), stringIDToTypeID("solidColor"));
                    s.putEnumerated(stringIDToTypeID("mode"), stringIDToTypeID("blendMode"), stringIDToTypeID("normal"));
                    s.putUnitDouble(stringIDToTypeID("opacity"), stringIDToTypeID("percentUnit"), {s_opac});
                    s.putUnitDouble(stringIDToTypeID("size"), stringIDToTypeID("pixelsUnit"), stroke_px);
                    var sc = new ActionDescriptor();
                    sc.putDouble(stringIDToTypeID("red"), {s_r});
                    sc.putDouble(stringIDToTypeID("green"), {s_g});
                    sc.putDouble(stringIDToTypeID("blue"), {s_b});
                    s.putObject(stringIDToTypeID("color"), stringIDToTypeID("RGBColor"), sc);
                    fx.putObject(stringIDToTypeID("frameFX"), stringIDToTypeID("frameFX"), s);
                """)
            elif has_double_stroke:
                effects_parts.append(f"""
                    // A second stroke without a first is exported as one stroke.
                    var s2 = new ActionDescriptor();
                    s2.putBoolean(stringIDToTypeID("enabled"), true);
                    s2.putEnumerated(stringIDToTypeID("style"), stringIDToTypeID("frameStyle"), stringIDToTypeID("outsetFrame"));
                    s2.putEnumerated(stringIDToTypeID("paintType"), stringIDToTypeID("frameFill"), stringIDToTypeID("solidColor"));
                    s2.putEnumerated(stringIDToTypeID("mode"), stringIDToTypeID("blendMode"), stringIDToTypeID("normal"));
                    s2.putUnitDouble(stringIDToTypeID("opacity"), stringIDToTypeID("percentUnit"), {ds_opac});
                    s2.putUnitDouble(stringIDToTypeID("size"), stringIDToTypeID("pixelsUnit"), double_stroke_px);
                    var sc2 = new ActionDescriptor();
                    sc2.putDouble(stringIDToTypeID("red"), {ds_r});
                    sc2.putDouble(stringIDToTypeID("green"), {ds_g});
                    sc2.putDouble(stringIDToTypeID("blue"), {ds_b});
                    s2.putObject(stringIDToTypeID("color"), stringIDToTypeID("RGBColor"), sc2);
                    fx.putObject(stringIDToTypeID("frameFX"), stringIDToTypeID("frameFX"), s2);
                """)
            
            # Glow (свечение)
            if has_glow:
                effects_parts.append(f"""
                    // === OUTER GLOW (Свечение) ===
                    var g = new ActionDescriptor();
                    g.putBoolean(stringIDToTypeID("enabled"), true);
                    g.putEnumerated(stringIDToTypeID("mode"), stringIDToTypeID("blendMode"), stringIDToTypeID("normal"));
                    g.putUnitDouble(stringIDToTypeID("opacity"), stringIDToTypeID("percentUnit"), {gl_opac});
                    var gc = new ActionDescriptor();
                    gc.putDouble(stringIDToTypeID("red"), {gl_r});
                    gc.putDouble(stringIDToTypeID("green"), {gl_g});
                    gc.putDouble(stringIDToTypeID("blue"), {gl_b});
                    g.putObject(stringIDToTypeID("color"), stringIDToTypeID("RGBColor"), gc);
                    g.putEnumerated(stringIDToTypeID("glowTechnique"), stringIDToTypeID("matteTechnique"), stringIDToTypeID("softerMatte"));
                    g.putUnitDouble(stringIDToTypeID("chokeMatte"), stringIDToTypeID("percentUnit"), {f(gl_spr)});
                    g.putUnitDouble(stringIDToTypeID("blur"), stringIDToTypeID("pixelsUnit"), blur_px);
                    fx.putObject(stringIDToTypeID("outerGlow"), stringIDToTypeID("outerGlow"), g);
                """)
            
            # Gradient (градиент)
            if has_grad:
                # Blend mode mapping
                blend_modes = {
                    "normal": "normal", "multiply": "multiply", "screen": "screen",
                    "overlay": "overlay", "softlight": "softLight", "hardlight": "hardLight",
                    "colordodge": "colorDodge", "colorburn": "colorBurn",
                    "darken": "darken", "lighten": "lighten", "difference": "difference",
                    "exclusion": "exclusion", "hue": "hue", "saturation": "saturation",
                    "color": "color", "luminosity": "luminosity"
                }
                blend_mode_js = blend_modes.get(gr_blend.lower(), "normal")
                
                # Gradient type mapping
                grad_types = {
                    "linear": "linear",
                    "radial": "radial",
                    "angle": "angle",
                    "reflected": "reflected",
                    "diamond": "diamond"
                }
                grad_type_js = grad_types.get(gr_tp.lower(), "linear")
                
                # Reverse gradient (swap colors)
                if gr_rev:
                    g1_r, g2_r = g2_r, g1_r
                    g1_g, g2_g = g2_g, g1_g
                    g1_b, g2_b = g2_b, g1_b
                
                align_js = "true" if gr_align_val else "false"
                
                effects_parts.append(f"""
                    // === GRADIENT OVERLAY (Градиент) ===
                    var gr = new ActionDescriptor();
                    gr.putBoolean(stringIDToTypeID("enabled"), true);
                    gr.putEnumerated(stringIDToTypeID("mode"), stringIDToTypeID("blendMode"), stringIDToTypeID("{blend_mode_js}"));
                    gr.putUnitDouble(stringIDToTypeID("opacity"), stringIDToTypeID("percentUnit"), {f(gr_opac)});
                    gr.putUnitDouble(stringIDToTypeID("angle"), stringIDToTypeID("angleUnit"), {f(gr_ang)});
                    gr.putUnitDouble(stringIDToTypeID("scale"), stringIDToTypeID("percentUnit"), {f(gr_scl)});
                    gr.putBoolean(stringIDToTypeID("align"), {align_js});
                    gr.putEnumerated(stringIDToTypeID("type"), stringIDToTypeID("gradientType"), stringIDToTypeID("{grad_type_js}"));
                    
                    var gDef = new ActionDescriptor();
                    gDef.putString(stringIDToTypeID("name"), "AI_Custom");
                    gDef.putEnumerated(stringIDToTypeID("gradientForm"), stringIDToTypeID("gradientForm"), stringIDToTypeID("customStops"));
                    gDef.putDouble(stringIDToTypeID("interfaceIconFrameDimmed"), 4096.0);
                    
                    var clrs = new ActionList();
                    var c1 = new ActionDescriptor();
                    var col1 = new ActionDescriptor();
                    col1.putDouble(stringIDToTypeID("red"), {g1_r});
                    col1.putDouble(stringIDToTypeID("green"), {g1_g});
                    col1.putDouble(stringIDToTypeID("blue"), {g1_b});
                    c1.putObject(stringIDToTypeID("color"), stringIDToTypeID("RGBColor"), col1);
                    c1.putEnumerated(stringIDToTypeID("type"), stringIDToTypeID("colorStopType"), stringIDToTypeID("userStop"));
                    c1.putInteger(stringIDToTypeID("location"), 0);
                    c1.putInteger(stringIDToTypeID("midpoint"), 50);
                    clrs.putObject(stringIDToTypeID("colorStop"), c1);
                    
                    var c2 = new ActionDescriptor();
                    var col2 = new ActionDescriptor();
                    col2.putDouble(stringIDToTypeID("red"), {g2_r});
                    col2.putDouble(stringIDToTypeID("green"), {g2_g});
                    col2.putDouble(stringIDToTypeID("blue"), {g2_b});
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
                    
                    gr.putObject(stringIDToTypeID("gradient"), stringIDToTypeID("gradientClassEvent"), gDef);
                    fx.putObject(stringIDToTypeID("gradientFill"), stringIDToTypeID("gradientFill"), gr);
                """)
            
            effects_code = "\n                ".join(effects_parts)
            jsx_effects = f"""
            // === ПРИМЕНЕНИЕ ЭФФЕКТОВ ===
            function applyStyles() {{
                try {{
                    var d = new ActionDescriptor();
                    var r = new ActionReference();
                    r.putProperty(stringIDToTypeID("property"), stringIDToTypeID("layerEffects"));
                    r.putEnumerated(stringIDToTypeID("layer"), stringIDToTypeID("ordinal"), stringIDToTypeID("targetEnum"));
                    d.putReference(stringIDToTypeID("null"), r);
                    
                    var fx = new ActionDescriptor();
                    fx.putUnitDouble(stringIDToTypeID("scale"), stringIDToTypeID("percentUnit"), 100.0);
                    {effects_code}
                    d.putObject(stringIDToTypeID("to"), stringIDToTypeID("layerEffects"), fx);
                    executeAction(stringIDToTypeID("set"), d, DialogModes.NO);
                }} catch(e) {{ alert("EFFECTS ERROR: " + e); }}
            }}
            applyStyles();
            """
        
        # === ФИНАЛЬНАЯ СБОРКА JSX ===
        jsx = f"""
        (function() {{
            {jsx_vars_code}
            {jsx_base}
            {jsx_typo_code}
            {jsx_select}
            {jsx_effects}
            }} finally {{
                app.preferences.rulerUnits = originalRuler;
                app.preferences.typeUnits = originalType;
                UnitValue.baseUnit = originalBaseUnit;
            }}
        }})();
        """
        return jsx
