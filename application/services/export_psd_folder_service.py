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
import os
import traceback
from collections import OrderedDict
from typing import List, Dict, Optional, Tuple, Any

from utils.types_struct import BubbleData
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

                # 4. Добавить текстовые слои для каждого бабла
                count = 0
                debug_bubbles: List[BubbleData] = []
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
                        
                        script = jsx_gen.generate_text_layer_script(
                            local_bubble, style, document_dpi=document_dpi
                        )
                        conn.execute_jsx(script)
                        count += 1
                    except Exception as e:
                        _progress(f"  ✗ bubble ID={bubble.id}: {e}")

                # 4. Сохранить координаты в .txt файл, если debug-выписка включена в настройках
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
                _apply_metric_centering_to_bubble,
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
                from application.services.text_form_service import _apply_metric_centering_to_bubble
                from core.typesetting.shaper import AdvancedTextShaper
                
                # Создаем временный шейпер для получения точных метрик (Tight Bounds)
                typeset_style = _text_style_to_typeset(style, font_path, size)
                shaper = AdvancedTextShaper(font_path, typeset_style, dpi=dpi)
                _apply_metric_centering_to_bubble(bubble, placed, size, dpi, shaper)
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
