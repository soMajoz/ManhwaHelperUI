# -*- coding: utf-8 -*-
"""
Export PSD Folder Service — экспорт баблов в PSD-файлы через Photoshop COM/JSX.

Логика идентична обычному «Export to PS»:
  - Используется тот же JSXScriptGenerator (center text, computed_font_size,
    detected styles — stroke/glow/gradient, preset styles — всё учитывается)
  - Единственное отличие: для каждого PSD-файла перед созданием слоёв
    Photoshop сначала открывает файл, а после сохраняет in-place и закрывает.
  - Координаты баблов конвертируются из глобального пространства объединённого
    скана в локальное пространство конкретного PSD-документа.
"""

import copy
import math
import os
import traceback
from collections import OrderedDict
from typing import List, Dict, Optional, Tuple, Any

from utils.types_struct import BubbleData
from utils.color_converter import ColorConverter
from application.services.psd_folder_service import PSDFolderService, PSDPageInfo


class ExportPSDFolderService:
    """
    Экспорт баблов в PSD-файлы (PSD Folder Mode).

    Полностью делегирует генерацию JSX существующему JSXScriptGenerator —
    поведение идентично кнопке «Export to PS».
    """

    GROUP_CLEANUP_JSX = """
(function() {
    try {
        var doc = app.activeDocument;
        try {
            var old = doc.layerSets.getByName("Extension_export");
            old.remove();
        } catch(e) {}
        return "ok";
    } catch(e) { return "error: " + e.message; }
})();
""".strip()

    SAVE_CLOSE_JSX = """
(function() {
    try {
        var doc = app.activeDocument;
        doc.save();
        doc.close(SaveOptions.DONOTSAVECHANGES);
        return "ok";
    } catch(e) { return "error: " + e.message; }
})();
""".strip()

    def __init__(self, psd_folder_service: PSDFolderService, write_debug_txt: bool = True):
        self._folder_service = psd_folder_service
        self._write_debug_txt = bool(write_debug_txt)

    def set_write_debug_txt(self, enabled: bool) -> None:
        self._write_debug_txt = bool(enabled)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def export_all(
        self,
        bubbles: List[BubbleData],
        output_dir: Optional[str] = None,   # не используется (in-place)
        progress_callback=None,
        preset_name: Optional[str] = None,
    ) -> Dict[str, int]:
        """
        Экспортировать все баблы в соответствующие PSD-файлы (in-place).

        Returns:
            Словарь {psd_path: bubble_count}.
        """
        def _progress(msg: str):
            if progress_callback:
                progress_callback(msg)
            print(f"[ExportPSDFolderService] {msg}")

        if not self._folder_service.pages:
            raise RuntimeError("PSD folder not loaded.")

        # Группировать в порядке сортировки (по индексу страницы)
        groups = self._group_bubbles_sorted(bubbles, _progress)
        if not groups:
            _progress("No bubbles matched any PSD page.")
            return {}

        # Подключиться к Photoshop (те же COM+JSX, что и обычный экспорт)
        conn, screenshot_svc, jsx_gen = self._init_ps_stack(_progress)
        if conn is None:
            raise RuntimeError(
                "Cannot connect to Photoshop. "
                "Make sure Photoshop is running for PSD Folder export."
            )

        # Загрузить пресет стилей
        preset = self._load_preset(preset_name, _progress)

        result: Dict[str, int] = {}
        total_files = len(groups)

        for file_idx, (psd_path, (page, page_bubbles)) in enumerate(groups.items()):
            fname = os.path.basename(psd_path)
            _progress(f"[{file_idx + 1}/{total_files}] {fname} — {len(page_bubbles)} bubbles")

            try:
                # 1. Открыть PSD в Photoshop
                jsx_path = psd_path.replace("\\", "/")
                conn.execute_jsx(f"""
(function() {{
    app.displayDialogs = DialogModes.NO;
    app.open(new File("{jsx_path}"));
    return "ok";
}})();
""")

                # 2. Удалить старую группу Extension_export
                conn.execute_jsx(self.GROUP_CLEANUP_JSX)

                # 3. Получить DPI открытого документа
                document_dpi = screenshot_svc.get_document_resolution()

                # 4. Подготовить все баблы страницы, затем одним scratch-документом
                # посчитать Alt-equivalent shrink до создания слоев в тяжелом PSD.
                count = 0
                debug_bubbles: List[BubbleData] = []
                prepared_items: List[Tuple[BubbleData, Any]] = []
                for bubble in page_bubbles:
                    try:
                        local_bubble = self._to_local_bubble(bubble, page)
                        if not getattr(local_bubble, "original_text", None):
                            local_bubble.original_text = local_bubble.text_content
                        local_bubble._debug_pre_form_text = local_bubble.text_content
                        style = self._get_bubble_style(local_bubble, preset)
                        
                        # [NEW] Формуем текст заново для PSD-размеров, чтобы получить переносы строк
                        self._typeset_bubble(local_bubble, style, document_dpi)
                        debug_bubbles.append(local_bubble)
                        prepared_items.append((local_bubble, style))
                    except Exception as e:
                        _progress(f"  ✗ bubble ID={bubble.id}: {e}")

                if prepared_items:
                    shrink_stats = self._apply_fast_scratch_alt_shrink(
                        conn,
                        [item[0] for item in prepared_items],
                        [item[1] for item in prepared_items],
                        document_dpi,
                        _progress,
                    )
                    if shrink_stats.get("processed", 0):
                        _progress(
                            "  scratch centering: "
                            f"{shrink_stats.get('applied', 0)}/{shrink_stats.get('processed', 0)} applied, "
                            f"{shrink_stats.get('fallback', 0)} fallback"
                        )

                # 5. Добавить текстовые слои для каждого бабла
                for local_bubble, style in prepared_items:
                    try:
                        script = jsx_gen.generate_text_layer_script(
                            local_bubble, style, document_dpi=document_dpi
                        )
                        conn.execute_jsx(script)
                        count += 1
                    except Exception as e:
                        _progress(f"  ✗ bubble ID={local_bubble.id}: {e}")

                # 6. Сохранить координаты в .txt файл, если debug-выписка включена в настройках
                if self._write_debug_txt:
                    txt_path = os.path.splitext(psd_path)[0] + ".txt"
                    try:
                        with open(txt_path, "w", encoding="utf-8") as f:
                            for idx, lb in enumerate(debug_bubbles, start=1):
                                # Координаты в локальном пространстве PSD (после масштабирования)
                                f.write(self._format_debug_entry(lb))
                                if idx < len(debug_bubbles):
                                    f.write("\n" + ("-" * 80) + "\n\n")
                    except Exception as e:
                        _progress(f"  ⚠ Could not write txt coordinates: {e}")

                # 5. Сохранить in-place и закрыть
                conn.execute_jsx(self.SAVE_CLOSE_JSX)

                result[psd_path] = count
                _progress(f"  ✓ {count}/{len(page_bubbles)} bubbles → {psd_path}")

            except Exception as e:
                _progress(f"  ✗ Error processing {fname}: {e}")
                traceback.print_exc()
                # Попробовать закрыть без сохранения, чтобы не заблокировать PS
                try:
                    conn.execute_jsx("""
(function(){try{app.activeDocument.close(SaveOptions.DONOTSAVECHANGES);}catch(e){}})()\
""")
                except Exception:
                    pass
                result[psd_path] = 0

        total = sum(result.values())
        _progress(f"Export complete: {total} bubbles across {total_files} files.")
        return result

    # ------------------------------------------------------------------
    # Coordinate conversion
    # ------------------------------------------------------------------

    @staticmethod
    def _to_local_bubble(bubble: BubbleData, page: PSDPageInfo) -> BubbleData:
        """
        Вернуть копию бабла с координатами в локальном пространстве PSD.

        Все поля, которые содержат координаты, пересчитываются:
          - x, y, w, h
          - auto_centered_coords (center text)
          - computed_font_size (размер шрифта в пикселях canvas → пиксели PSD)
        """
        b = copy.copy(bubble)

        # Основные координаты: ТОЛЬКО перенос в пространство страницы (y_offset), 
        # БЕЗ масштабирования (масштабирование сделает JSX через UnitValue('pt')).
        b.x = bubble.x
        b.y = bubble.y - page.y_start
        b.w = max(10.0, bubble.w)
        b.h = max(10.0, bubble.h)

        # Auto-centered coords (PASS AS 72-DPI POINTS)
        acc = getattr(bubble, "auto_centered_coords", None)
        if acc:
            new_acc = dict(acc)
            # Перенос центра в пространство страницы (y)
            if "y" in new_acc:
                new_acc["y"] = new_acc["y"] - page.y_start
            
            # Все остальные (x, w, h, fixed_baseline, leading) в 'точках'.
            # Они будут смасштабированы в JSX через ratio = 72/doc.res
            b.auto_centered_coords = new_acc
        
        # computed_leading и computed_font_size остаются в 'точках' (72 DPI)
        
        return b

    # ------------------------------------------------------------------
    # Grouping
    # ------------------------------------------------------------------

    def _group_bubbles_sorted(
        self,
        bubbles: List[BubbleData],
        progress,
    ) -> "OrderedDict[str, Tuple[PSDPageInfo, List[BubbleData]]]":
        """Сгруппировать баблы по страницам в порядке загрузки."""
        ordered: OrderedDict = OrderedDict()
        for page in self._folder_service.pages:
            ordered[page.psd_path] = (page, [])

        unmatched = 0
        for bubble in bubbles:
            page = self._folder_service.get_page_for_y(bubble.y)
            if page is None:
                unmatched += 1
                print(
                    f"[ExportPSDFolderService] WARNING: bubble ID={bubble.id} "
                    f"y={bubble.y} не попал ни на одну страницу"
                )
                continue
            ordered[page.psd_path][1].append(bubble)

        if unmatched:
            progress(f"WARNING: {unmatched} bubbles could not be mapped to any PSD page")

        return OrderedDict(
            (path, val) for path, val in ordered.items() if val[1]
        )

    # ------------------------------------------------------------------
    # Style helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _get_bubble_style(bubble: BubbleData, preset):
        """Получить стиль для бабла из пресета (идентично ExportService)."""
        if not preset or not hasattr(preset, "get_style_merged"):
            return None
        try:
            return preset.get_style_merged(getattr(bubble, "class_name", "speech"))
        except Exception:
            return None

    @staticmethod
    def _compute_fast_alt_frame_y_h(
        y: float,
        h: float,
        ink_h: float,
        margin_px: float = 2.0,
    ) -> Tuple[float, float]:
        """Return Alt-drag-equivalent y/h, preserving center and never expanding."""
        try:
            y_f = float(y)
            h_f = max(1.0, float(h))
            ink_h_f = max(1.0, float(ink_h))
            margin_f = max(0.0, float(margin_px))
        except (TypeError, ValueError):
            return float(y or 0.0), float(h or 1.0)

        target_h = math.ceil(ink_h_f + margin_f)
        if target_h >= h_f:
            return y_f, h_f

        center_y = y_f + h_f / 2.0
        return center_y - target_h / 2.0, float(target_h)

    def _apply_fast_scratch_alt_shrink(
        self,
        conn,
        local_bubbles: List[BubbleData],
        styles: List[Any],
        document_dpi: float,
        progress,
    ) -> Dict[str, int]:
        """Measure text in one lightweight scratch document and set final frame coords.

        The method intentionally never touches baseline. It stores final y/h in
        auto_centered_coords; JSXScriptGenerator then applies those frame values
        directly without running the heavy Photoshop auto-centering block.
        """
        from application.services.text_form_service import centering_strategy_for_class

        candidates: List[Tuple[BubbleData, Any, str]] = []
        for bubble, style in zip(local_bubbles, styles):
            strategy = centering_strategy_for_class(
                getattr(bubble, "class_name", "speech"),
                getattr(bubble, "text_content", ""),
            )
            if strategy == "detection_center" and getattr(bubble, "text_content", None):
                candidates.append((bubble, style, strategy))
            elif strategy == "fast_alt" and self._can_fast_alt_shrink(bubble, style):
                candidates.append((bubble, style, strategy))

        stats = {"processed": len(candidates), "applied": 0, "fallback": 0}
        if not candidates:
            return stats

        jsx = self._build_fast_scratch_alt_shrink_jsx(candidates, document_dpi)
        try:
            raw_result = str(conn.execute_jsx(jsx) or "")
        except Exception as exc:
            stats["fallback"] = len(candidates)
            if progress:
                progress(f"  scratch centering skipped: {exc}")
            return stats

        by_id: Dict[int, Tuple[BubbleData, str]] = {int(b.id): (b, strategy) for b, _, strategy in candidates}
        seen = 0
        for line in raw_result.splitlines():
            data = self._parse_jsx_row(line)
            row_type = data.get("type") if data else None
            if row_type not in ("fast_alt", "detection_center"):
                continue
            seen += 1
            try:
                bubble_id = int(data.get("id", "0"))
                bubble_entry = by_id.get(bubble_id)
                bubble = bubble_entry[0] if bubble_entry else None
                valid = data.get("valid") == "1"
                new_y = float(data.get("newY", "0") or 0)
                new_h = float(data.get("newH", "0") or 0)
            except (TypeError, ValueError):
                stats["fallback"] += 1
                continue

            if row_type == "detection_center":
                if bubble is not None and valid and new_h > 0:
                    center_rel = 0.0
                    try:
                        center_rel = float(data.get("centerRel", "0") or 0)
                    except (TypeError, ValueError):
                        center_rel = 0.0
                    bubble.auto_centered_coords = {
                        "mode": "detection_center",
                        "y": new_y,
                        "h": new_h,
                        "center_rel_px": center_rel,
                    }
                    stats["applied"] += 1
                else:
                    stats["fallback"] += 1
                continue

            try:
                shrink = float(data.get("shrink", "0") or 0)
            except (TypeError, ValueError):
                shrink = 0.0
            if bubble is not None and valid and shrink > 0.25 and new_h > 0:
                bubble.auto_centered_coords = {
                    "mode": "fast_alt_frame",
                    "y": new_y,
                    "h": new_h,
                    "shrink_px": shrink,
                }
                stats["applied"] += 1
            else:
                stats["fallback"] += 1

        missing = max(0, len(candidates) - seen)
        stats["fallback"] += missing
        return stats

    @staticmethod
    def _can_fast_alt_shrink(bubble: BubbleData, style: Any) -> bool:
        from application.services.text_form_service import centering_strategy_for_class

        if centering_strategy_for_class(
            getattr(bubble, "class_name", "speech"),
            getattr(bubble, "text_content", ""),
        ) != "fast_alt":
            return False
        if not getattr(bubble, "text_content", None):
            return False
        if getattr(bubble, "auto_centered_coords", None):
            return False
        if getattr(bubble, "stroke_enabled", False) or getattr(bubble, "glow_enabled", False):
            return False
        if style is not None:
            stroke = getattr(style, "stroke", None)
            glow = getattr(style, "glow", None)
            if bool(getattr(stroke, "enabled", False)) or bool(getattr(glow, "enabled", False)):
                return False
        return True

    def _build_fast_scratch_alt_shrink_jsx(
        self,
        items: List[Tuple[BubbleData, Any, str]],
        document_dpi: float,
    ) -> str:
        specs = []
        max_w = 1.0
        max_h = 1.0
        max_right = 1.0
        for bubble, style, strategy in items:
            bubble_x = float(getattr(bubble, "x", 0.0) or 0.0)
            bubble_w = float(getattr(bubble, "w", 1.0) or 1.0)
            max_w = max(max_w, bubble_w)
            max_h = max(max_h, float(getattr(bubble, "h", 1.0) or 1.0))
            max_right = max(max_right, bubble_x + bubble_w)
            specs.append(self._fast_alt_spec_js(bubble, style, strategy))

        scratch_w = int(math.ceil(max(max_w + 96, max_right + 96)))
        scratch_h = int(math.ceil(max_h + 96))
        specs_js = ",\n".join(specs)
        return f"""
(function() {{
    var originalRuler = app.preferences.rulerUnits;
    var originalType = app.preferences.typeUnits;
    var originalDoc = null;
    try {{ if (app.documents.length > 0) originalDoc = app.activeDocument; }} catch(e0) {{}}
    var scratch = null;
    try {{
        app.displayDialogs = DialogModes.NO;
        app.preferences.rulerUnits = Units.PIXELS;
        app.preferences.typeUnits = TypeUnits.POINTS;

        scratch = app.documents.add(
            new UnitValue({scratch_w}, "px"),
            new UnitValue({scratch_h}, "px"),
            {float(document_dpi):.4f},
            "MH_fast_alt_shrink_scratch",
            NewDocumentMode.RGB,
            DocumentFill.TRANSPARENT
        );

        var specs = [
{specs_js}
        ];
        var rows = [];
        var scratchY = 48.0;
        var margin = 2.0;

        function px(v) {{ return v.as("px"); }}
        function boundsObj(bounds) {{
            return {{ top: px(bounds[1]), bottom: px(bounds[3]) }};
        }}
        function measureRasterBounds(layer) {{
            var dup = null;
            try {{
                dup = layer.duplicate();
                dup.rasterize(RasterizeType.ENTIRELAYER);
                return boundsObj(dup.bounds);
            }} finally {{
                try {{ if (dup) dup.remove(); }} catch(e) {{}}
            }}
        }}
        function makeTextLayer(spec, y, h) {{
            app.activeDocument = scratch;
            var layer = scratch.artLayers.add();
            layer.kind = LayerKind.TEXT;
            layer.name = "measure_" + spec.id;
            var ti = layer.textItem;
            ti.kind = TextType.PARAGRAPHTEXT;
            ti.position = [new UnitValue(spec.x, "px"), new UnitValue(y, "px")];
            ti.width = new UnitValue(spec.w, "px");
            ti.height = new UnitValue(h, "px");
            ti.size = new UnitValue(spec.fontSize * (72.0 / scratch.resolution), "pt");
            try {{ ti.font = spec.fontName; }} catch(e) {{}}
            ti.contents = spec.text;
            ti.justification = spec.justification;
            if (spec.leading !== null && spec.leading > 0) {{
                ti.autoLeading = false;
                ti.leading = new UnitValue(spec.leading * (72.0 / scratch.resolution), "pt");
            }} else {{
                ti.autoLeading = true;
            }}
            if (spec.tracking !== 0) ti.tracking = spec.tracking;
            ti.horizontalScale = spec.horizontalScale;
            ti.verticalScale = spec.verticalScale;
            ti.fauxBold = spec.fauxBold;
            ti.fauxItalic = spec.fauxItalic;
            var c = new SolidColor();
            c.rgb.red = spec.color[0];
            c.rgb.green = spec.color[1];
            c.rgb.blue = spec.color[2];
            ti.color = c;
            return layer;
        }}
        for (var i = 0; i < specs.length; i++) {{
            var spec = specs[i];
            var layer = makeTextLayer(spec, scratchY, spec.h);
            var b = measureRasterBounds(layer);
            try {{ layer.remove(); }} catch(e) {{}}
            if (spec.strategy == "detection_center") {{
                var centerRel = ((b.top + b.bottom) / 2.0) - scratchY;
                var localTop = scratchY + (spec.h / 2.0) - centerRel;
                var centeredLayer = makeTextLayer(spec, localTop, spec.h);
                var centeredBounds = measureRasterBounds(centeredLayer);
                try {{ centeredLayer.remove(); }} catch(e) {{}}
                centerRel = ((centeredBounds.top + centeredBounds.bottom) / 2.0) - localTop;
                var centeredY = spec.y + (spec.h / 2.0) - centerRel;
                rows.push([
                    "type=detection_center",
                    "id=" + spec.id,
                    "newY=" + centeredY,
                    "newH=" + spec.h,
                    "centerRel=" + centerRel,
                    "valid=" + (spec.h > 0 ? "1" : "0")
                ].join("|"));
                continue;
            }}
            var inkH = Math.max(1.0, b.bottom - b.top);
            var newH = Math.min(spec.h, Math.ceil(inkH + margin));
            var newY = spec.y + (spec.h - newH) / 2.0;
            var shrink = spec.h - newH;
            var valid = (newH > 0 && shrink >= 0);
            rows.push([
                "type=fast_alt",
                "id=" + spec.id,
                "newY=" + newY,
                "newH=" + newH,
                "inkH=" + inkH,
                "shrink=" + shrink,
                "valid=" + (valid ? "1" : "0")
            ].join("|"));
        }}
        return rows.join("\\n");
    }} catch(e) {{
        return "type=fast_alt_error|message=" + e.message + "|line=" + e.line;
    }} finally {{
        try {{ if (scratch) scratch.close(SaveOptions.DONOTSAVECHANGES); }} catch(e) {{}}
        try {{ if (originalDoc) app.activeDocument = originalDoc; }} catch(e2) {{}}
        app.preferences.rulerUnits = originalRuler;
        app.preferences.typeUnits = originalType;
    }}
}})();
""".strip()

    def _fast_alt_spec_js(self, bubble: BubbleData, style: Any, strategy: str = "fast_alt") -> str:
        from utils.text_utils import TextUtils

        raw_text = str(getattr(bubble, "text_content", "") or "")
        if raw_text.startswith("*"):
            raw_text = raw_text[1:].lstrip()
        safe_text = TextUtils.sanitize_safe_text(raw_text or "...")
        font_name = getattr(style, "font_name", None) if style is not None else None
        if not font_name:
            font_name = getattr(bubble, "font_family", None) or "ArialMT"
        font_size = (
            getattr(bubble, "computed_font_size", None)
            or getattr(style, "font_size", None)
            or 30.0
        )
        leading = getattr(bubble, "computed_leading", None)
        if leading is None and style is not None:
            style_leading = getattr(style, "leading", "auto")
            if style_leading not in (None, "auto"):
                try:
                    leading = float(style_leading)
                except (TypeError, ValueError):
                    leading = None
        color_hex = getattr(bubble, "text_color", None)
        if (not color_hex or color_hex == "#000000") and style is not None:
            color_hex = getattr(style, "color_hex", None)
        rgb = ColorConverter.hex_to_rgb(color_hex or "#000000")
        justification = getattr(style, "justification", "center") if style is not None else "center"
        return (
            "            {"
            f'"id":{int(getattr(bubble, "id", 0))},'
            f'"strategy":{self._jsx_string(str(strategy or "fast_alt"))},'
            f'"x":{float(getattr(bubble, "x", 0.0)):.4f},'
            f'"y":{float(getattr(bubble, "y", 0.0)):.4f},'
            f'"w":{float(getattr(bubble, "w", 1.0)):.4f},'
            f'"h":{float(getattr(bubble, "h", 1.0)):.4f},'
            f'"text":{self._jsx_string(safe_text)},'
            f'"fontName":{self._jsx_string(str(font_name))},'
            f'"fontSize":{float(font_size):.4f},'
            f'"leading":{"null" if leading is None else f"{float(leading):.4f}"},'
            f'"justification":{self._justification_js(justification)},'
            f'"tracking":{int(getattr(style, "tracking", 0) if style is not None else 0)},'
            f'"horizontalScale":{int(getattr(style, "horizontal_scale", 100) if style is not None else 100)},'
            f'"verticalScale":{int(getattr(style, "vertical_scale", 100) if style is not None else 100)},'
            f'"fauxBold":{str(bool(getattr(style, "faux_bold", False) if style is not None else False)).lower()},'
            f'"fauxItalic":{str(bool(getattr(style, "faux_italic", False) if style is not None else False)).lower()},'
            f'"color":[{rgb[0]},{rgb[1]},{rgb[2]}]'
            "}"
        )

    @staticmethod
    def _jsx_string(value: str) -> str:
        normalized = str(value).replace("\r\n", "\n").replace("\r", "\n").replace("\n", "\r")
        escaped = (
            normalized
            .replace("\\", "\\\\")
            .replace('"', '\\"')
            .replace("\r", "\\r")
            .replace("\t", "\\t")
        )
        return f'"{escaped}"'

    @staticmethod
    def _justification_js(value: str) -> str:
        normalized = str(value or "center").lower()
        mapping = {
            "left": "Justification.LEFT",
            "center": "Justification.CENTER",
            "right": "Justification.RIGHT",
            "justify": "Justification.CENTERJUSTIFIED",
        }
        return mapping.get(normalized, "Justification.CENTER")

    @staticmethod
    def _parse_jsx_row(row: str) -> Dict[str, str]:
        parsed: Dict[str, str] = {}
        for part in str(row or "").split("|"):
            if "=" not in part:
                continue
            key, value = part.split("=", 1)
            parsed[key] = value
        return parsed

    def _typeset_bubble(self, bubble: BubbleData, style: Any, dpi: float):
        """
        Выполнить пере-формовку текста для бабла перед экспортом.
        Обеспечивает наличие переносов строк (\n) в text_content.
        """
        if not bubble.text_content:
            return

        try:
            from core.typesetting.bubble_shapes import (
                build_polygon,
                get_shape_for_class,
                polygon_to_shapely,
            )
            from application.services.text_form_service import (
                _estimate_font_size,
                _fit_text_to_bubble,
                _resolve_font_path,
                _text_style_to_typeset,
            )
            from core.typesetting.shaper import AdvancedTextShaper

            # 1. Получаем путь к шрифту
            font_name = getattr(style, "font_name", "Wild Words") or "Wild Words"
            font_path = _resolve_font_path(font_name)
            if not font_path or not os.path.exists(font_path):
                # Fallback к Roboto или любому системному
                font_path = "C:\\Windows\\Fonts\\arial.ttf" 

            # 2. Строим полигон (координаты уже локальные в b.x, b.y, b.w, b.h)
            class_name = getattr(bubble, "class_name", "") or "speech"
            shape_primary, _ = get_shape_for_class(class_name)
            detected_shape = getattr(bubble, "detected_shape", None)
            shape_used = detected_shape or shape_primary
            pts = build_polygon(bubble.x, bubble.y, bubble.w, bubble.h, shape_used)
            poly = polygon_to_shapely(pts)

            # 3. Выполняем подбор раскладки (layout)
            # Используем Tier-систему через _fit_text_to_bubble
            estimated_max = _estimate_font_size(poly, bubble.text_content, dpi, class_name)
            preset_size = float(getattr(style, "font_size_pt", getattr(style, "font_size", 12)) or 12)
            prior_size = float(getattr(bubble, "computed_font_size", 0.0) or 0.0)
            max_size = max(estimated_max, preset_size, prior_size)
            max_size = max(6.1, min(max_size, 350.0))
            
            # Для экспорта мы хотим максимально точно попасть в размер, указанный в пресете, 
            # но с учетом того, что он может не влезть. _fit_text_to_bubble сделает это.
            size, lines, success, placed, formatted = _fit_text_to_bubble(
                text=bubble.text_content,
                poly=poly,
                style=style,
                font_path=font_path,
                dpi=dpi,
                max_font_size=max_size,
                shape_class=class_name
            )

            if success and formatted:
                bubble.text_content = formatted
                bubble.computed_font_size = size
                
                # Применяем уточненную центровку (Tight Metric)
                metric_center = None
                try:
                    from application.services.text_form_service import _apply_metric_centering_to_bubble as metric_center
                except ImportError:
                    metric_center = None
                if metric_center is not None:
                
                # Создаем временный шейпер для получения точных метрик (Tight Bounds)
                    typeset_style = _text_style_to_typeset(style, font_path, size)
                    shaper = AdvancedTextShaper(font_path, typeset_style, dpi=dpi)
                    metric_center(bubble, placed, size, dpi, shaper)
        except Exception as e:
            print(f"[Export] Typeset failed for bubble {bubble.id}: {e}")

    @staticmethod
    def _normalize_debug_text(value: Optional[str]) -> str:
        if value is None:
            return ""
        return str(value).replace("\r\n", "\n").replace("\r", "\n")

    @classmethod
    def _format_debug_entry(cls, bubble: BubbleData) -> str:
        original_text = cls._normalize_debug_text(
            getattr(bubble, "_debug_pre_form_text", None) or getattr(bubble, "text_content", "")
        )
        stored_original_text = cls._normalize_debug_text(
            getattr(bubble, "original_text", None) or ""
        )
        formed_text = cls._normalize_debug_text(getattr(bubble, "text_content", ""))

        return (
            f"id: {bubble.id}\n"
            f"class: {getattr(bubble, 'class_name', '')}\n"
            f"x: {bubble.x:.1f}\n"
            f"y: {bubble.y:.1f}\n"
            f"w: {bubble.w:.1f}\n"
            f"h: {bubble.h:.1f}\n"
            f"original_text:\n{original_text}\n"
            f"stored_original_text:\n{stored_original_text}\n"
            f"formed_text:\n{formed_text}\n"
        )

    @staticmethod
    def _load_preset(preset_name: Optional[str], progress):
        if not preset_name:
            return None
        try:
            from utils.text_presets import PresetManager
            pm = PresetManager()  # load_presets() вызывается в __init__
            p = pm.get_preset(preset_name)
            if p:
                progress(f"Using preset: {preset_name}")
            else:
                progress(f"WARNING: preset '{preset_name}' not found")
            return p
        except Exception as e:
            progress(f"WARNING: could not load preset: {e}")
            return None

    # ------------------------------------------------------------------
    # Photoshop connection
    # ------------------------------------------------------------------

    @staticmethod
    def _init_ps_stack(progress):
        """
        Инициализировать COM-стек (те же объекты, что использует PhotoshopClientAdapter).
        Возвращает (connection_manager, screenshot_service, jsx_generator)
        или (None, None, None) при ошибке.
        """
        try:
            from infrastructure.photoshop.connection_manager import PhotoshopConnectionManager
            from infrastructure.photoshop.screenshot_service import ScreenshotService
            from infrastructure.photoshop.jsx_generator import JSXScriptGenerator
            from infrastructure.photoshop.dpi_converter import DPIConverter

            conn = PhotoshopConnectionManager()
            if not conn.connect():
                progress("ERROR: Could not connect to Photoshop.")
                return None, None, None
            conn.prepare_environment()

            screenshot_svc = ScreenshotService(conn)
            jsx_gen = JSXScriptGenerator(DPIConverter())
            return conn, screenshot_svc, jsx_gen
        except Exception as e:
            progress(f"ERROR: Photoshop init failed: {e}")
            return None, None, None
