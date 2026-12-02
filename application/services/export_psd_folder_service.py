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
import time
import traceback
from collections import Counter, OrderedDict
from pathlib import Path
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
        self._exact_text_collision_service = None
        self._exact_text_collision_root = None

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
            try:
                from utils.debug_log import debug_log
                debug_log("ExportPSDFolderService", msg)
            except Exception:
                pass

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
                selector_document_size = self._font_selector_document_size(page)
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
                        self._typeset_bubble(
                            local_bubble,
                            style,
                            document_dpi,
                            document_size=selector_document_size,
                        )
                        debug_bubbles.append(local_bubble)
                        prepared_items.append((local_bubble, style))
                    except Exception as e:
                        _progress(f"  ✗ bubble ID={bubble.id}: {e}")

                if prepared_items:
                    shrink_stats = self._apply_local_exact_alt_shrink(
                        [item[0] for item in prepared_items],
                        [item[1] for item in prepared_items],
                        document_dpi,
                        page,
                        _progress,
                    )
                    if shrink_stats.get("processed", 0):
                        _progress(
                            "  exact local centering: "
                            f"{shrink_stats.get('applied', 0)}/{shrink_stats.get('processed', 0)} applied, "
                            f"{shrink_stats.get('fallback', 0)} queued/fallback"
                        )

                # 5. Добавить текстовые слои для каждого бабла
                for local_bubble, style in prepared_items:
                    try:
                        script = jsx_gen.generate_text_layer_script(
                            local_bubble, style, document_dpi=document_dpi
                        )
                        layer_mode = self._layer_centering_log_mode(local_bubble, style)
                        self._debug_log_only(
                            f"layer start: id={local_bubble.id} class={getattr(local_bubble, 'class_name', '')} "
                            f"mode={layer_mode}"
                        )
                        started_at = time.perf_counter()
                        conn.execute_jsx(script)
                        elapsed = time.perf_counter() - started_at
                        self._debug_log_only(
                            f"layer done: id={local_bubble.id} class={getattr(local_bubble, 'class_name', '')} "
                            f"mode={layer_mode} elapsed={elapsed:.2f}s"
                        )
                        if elapsed >= 5.0:
                            _progress(
                                f"  slow layer ID={local_bubble.id}: {elapsed:.1f}s ({layer_mode})"
                            )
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

    def _font_selector_document_size(self, page: PSDPageInfo) -> Tuple[float, float]:
        """Return chapter-sized canvas for large-document font selection.

        Folder export opens PSDs page-by-page, but the Form Text selector should
        switch for the full stitched chapter size. Using each page size would
        keep long chapters on the small-document selector.
        """
        tile_manager = getattr(self._folder_service, "tile_manager", None)
        try:
            width = float(getattr(tile_manager, "width", 0) or 0)
            height = float(getattr(tile_manager, "height", 0) or 0)
            if width > 0 and height > 0:
                return width, height
        except Exception:
            pass

        try:
            pages = list(getattr(self._folder_service, "pages", []) or [])
            if pages:
                width = max(float(getattr(item, "original_width", 0) or 0) for item in pages)
                y_end = max(float(getattr(item, "y_end", 0) or 0) for item in pages)
                if width > 0 and y_end > 0:
                    return width, y_end
                height = sum(float(getattr(item, "original_height", 0) or 0) for item in pages)
                if width > 0 and height > 0:
                    return width, height
        except Exception:
            pass

        return float(getattr(page, "original_width", 0) or 0), float(getattr(page, "original_height", 0) or 0)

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

    def _exact_collision_service(self):
        """Create one folder-scoped, Photoshop-free collision runtime."""
        from application.services.exact_text_collision_service import ExactTextCollisionService, collision_storage_root

        folder = Path(getattr(self._folder_service, "folder_path", None) or ".").resolve()
        root = collision_storage_root(folder)
        if self._exact_text_collision_service is None or self._exact_text_collision_root != root:
            self._exact_text_collision_service = ExactTextCollisionService(
                root / "catalog.json", root / "requests",
            )
            self._exact_text_collision_root = root
        return self._exact_text_collision_service

    @staticmethod
    def _build_exact_collision_spec(bubble: BubbleData, style: Any, dpi: float, page: PSDPageInfo):
        """Describe the exact paragraph Photoshop will export, or reject safely."""
        from application.services.text_form_service import _resolve_font_path
        from experiments.exact_paragraph_run_atlas import ExactParagraphRunSpec
        from experiments.local_cooltype_api import FontFaceIdentity

        text = str(getattr(bubble, "text_content", "") or "").replace("\r\n", "\n").replace("\r", "\n").replace("\n", "\r")
        font_name = getattr(style, "font_name", None) or getattr(bubble, "font_family", None) or "ArialMT"
        font_path = _resolve_font_path(font_name)
        if not text or not font_path or not os.path.isfile(font_path):
            raise LookupError("text or font is unavailable for exact collision")
        anti_alias = str(getattr(style, "anti_alias_method", "sharp") or "sharp").lower()
        justification = str(getattr(style, "justification", "center") or "center").lower()
        if justification == "justify":
            raise LookupError("justified text has no exact collision profile contract")
        if (
            float(getattr(style, "tracking", 0) or 0) != 0
            or float(getattr(style, "horizontal_scale", 100) or 100) != 100
            or float(getattr(style, "vertical_scale", 100) or 100) != 100
            or bool(getattr(style, "faux_bold", False))
            or bool(getattr(style, "faux_italic", False))
        ):
            raise LookupError("styled typography has no exact collision profile contract")
        leading = getattr(bubble, "computed_leading", None)
        if leading is None:
            preset_leading = getattr(style, "leading", None)
            leading = preset_leading if isinstance(preset_leading, (int, float)) else None
        auto_leading = leading is None
        if not auto_leading and float(leading) <= 0:
            raise LookupError("invalid explicit leading for exact collision")
        size = getattr(bubble, "computed_font_size", None) or getattr(style, "font_size", None)
        if size is None or float(size) <= 0:
            raise LookupError("text size is unavailable for exact collision")
        stroke = getattr(style, "stroke", None)
        stroke_px = float(getattr(stroke, "size", 0.0) or 0.0) if bool(getattr(stroke, "enabled", False)) else 0.0
        return ExactParagraphRunSpec(
            FontFaceIdentity.from_file(font_path), anti_alias, float(size), float(dpi), text,
            int(page.original_width), int(page.original_height),
            float(bubble.x), float(bubble.y), float(bubble.w), float(bubble.h),
            float(leading or 0.0), justification, stroke_px=stroke_px, auto_leading=auto_leading,
        )

    def _apply_local_exact_alt_shrink(
        self,
        local_bubbles: List[BubbleData],
        styles: List[Any],
        document_dpi: float,
        page: PSDPageInfo,
        progress,
    ) -> Dict[str, int]:
        """Use promoted local masks; never invoke Photoshop for Alt-drag measurement."""
        from application.services.text_form_service import centering_strategy_for_class

        stats = {"processed": 0, "applied": 0, "fallback": 0, "queued": 0}
        collision = self._exact_collision_service()
        for bubble, style in zip(local_bubbles, styles):
            strategy = centering_strategy_for_class(
                getattr(bubble, "class_name", "speech"), getattr(bubble, "text_content", "")
            )
            if strategy not in ("fast_alt", "detection_center"):
                continue
            stats["processed"] += 1
            try:
                spec = self._build_exact_collision_spec(bubble, style, document_dpi, page)
                result = (
                    collision.route_and_center_detection(spec, y=float(bubble.y), h=float(bubble.h))
                    if strategy == "detection_center"
                    else collision.route_and_shrink(spec, y=float(bubble.y), h=float(bubble.h))
                )
            except Exception as exc:
                stats["fallback"] += 1
                self._debug_log_only(f"exact collision unavailable: id={bubble.id} reason={exc}")
                continue
            if result.get("applied"):
                bubble.auto_centered_coords = {
                    "mode": "detection_center" if strategy == "detection_center" else "fast_alt_frame",
                    "y": float(result["y"]),
                    "h": float(result["h"]),
                    "shrink_px": float(bubble.h) - float(result["h"]),
                    "collision_source": "exact_local_mask",
                }
                if strategy == "detection_center":
                    bubble.auto_centered_coords["center_rel_px"] = float(result["center_rel_px"])
                stats["applied"] += 1
            else:
                if result.get("action") == "queue_offline_exact_paragraph_run_calibration":
                    stats["queued"] += 1
                stats["fallback"] += 1
        if progress and stats["queued"]:
            progress(f"  exact collision: queued {stats['queued']} unknown text profiles")
        return stats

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
        skip_counts: Counter[str] = Counter()
        for bubble, style in zip(local_bubbles, styles):
            strategy = centering_strategy_for_class(
                getattr(bubble, "class_name", "speech"),
                getattr(bubble, "text_content", ""),
            )
            if strategy == "detection_center" and getattr(bubble, "text_content", None):
                candidates.append((bubble, style, strategy))
            elif strategy == "fast_alt":
                reason = self._fast_alt_shrink_skip_reason(bubble, style)
                if reason is None:
                    candidates.append((bubble, style, strategy))
                else:
                    skip_counts[reason] += 1
            else:
                skip_counts[f"strategy:{strategy}"] += 1

        stats = {"processed": len(candidates), "applied": 0, "fallback": 0}
        if progress and skip_counts:
            summary = ", ".join(f"{key}={value}" for key, value in sorted(skip_counts.items()))
            progress(
                f"  scratch candidates: {len(candidates)}/{len(local_bubbles)}; skipped {summary}"
            )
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
        return ExportPSDFolderService._fast_alt_shrink_skip_reason(bubble, style) is None

    @staticmethod
    def _fast_alt_shrink_skip_reason(bubble: BubbleData, style: Any) -> Optional[str]:
        from application.services.text_form_service import centering_strategy_for_class

        strategy = centering_strategy_for_class(
            getattr(bubble, "class_name", "speech"),
            getattr(bubble, "text_content", ""),
        )
        if strategy != "fast_alt":
            return f"strategy:{strategy}"
        if not getattr(bubble, "text_content", None):
            return "empty_text"
        auto_coords = getattr(bubble, "auto_centered_coords", None)
        if isinstance(auto_coords, dict):
            mode = str(auto_coords.get("mode", ""))
            if mode in ("fast_alt_frame", "mask_center", "detection_center"):
                return "final_coords"
        return None

    @staticmethod
    def _layer_centering_log_mode(bubble: BubbleData, style: Any) -> str:
        auto_coords = getattr(bubble, "auto_centered_coords", None)
        auto_mode = str(auto_coords.get("mode", "")) if isinstance(auto_coords, dict) else ""
        if auto_mode:
            return auto_mode
        should_force_leading = bool(
            style and getattr(style, "leading", "auto") not in (None, "auto")
        )
        if auto_coords and not should_force_leading:
            return "legacy_auto_main_doc"
        if auto_coords and should_force_leading:
            return "legacy_xy_forced_leading"
        return "plain_frame"

    @staticmethod
    def _debug_log_only(msg: str) -> None:
        try:
            from utils.debug_log import debug_log
            debug_log("ExportPSDFolderService", msg)
        except Exception:
            pass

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
            var coordRatio = 72.0 / scratch.resolution;
            ti.position = [new UnitValue(spec.x, "px"), new UnitValue(y, "px")];
            ti.width = new UnitValue(spec.w * coordRatio, "pt");
            ti.height = new UnitValue(h * coordRatio, "pt");
            ti.size = new UnitValue(spec.fontSize, "pt");
            try {{ ti.font = spec.fontName; }} catch(e) {{}}
            ti.contents = spec.text;
            ti.justification = spec.justification;
            if (spec.leading !== null && spec.leading > 0) {{
                ti.autoLeading = false;
                ti.leading = new UnitValue(spec.leading, "pt");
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
            var refinedH = newH;
            var scratchFrameY = scratchY + (spec.h - newH) / 2.0;
            for (var refinePass = 0; refinePass < 4; refinePass++) {{
                var refineLayer = null;
                try {{
                    refineLayer = makeTextLayer(spec, scratchFrameY, newH);
                    var refinedBounds = measureRasterBounds(refineLayer);
                    var bottomGap = (scratchFrameY + newH) - refinedBounds.bottom;
                    var extraShrink = Math.max(0.0, bottomGap - margin);
                    if (extraShrink < 0.25) {{
                        break;
                    }}
                    var oldH = newH;
                    var oldScratchFrameY = scratchFrameY;
                    var oldRasterH = Math.max(1.0, refinedBounds.bottom - refinedBounds.top);
                    scratchFrameY += extraShrink / 2.0;
                    newH -= extraShrink;
                    if (newH < Math.max(1.0, oldRasterH * 0.75)) {{
                        newH = oldH;
                        scratchFrameY = oldScratchFrameY;
                        break;
                    }}
                    var verifyLayer = makeTextLayer(spec, scratchFrameY, newH);
                    var verifyBounds = measureRasterBounds(verifyLayer);
                    try {{ verifyLayer.remove(); }} catch(e) {{}}
                    var verifyRasterH = Math.max(1.0, verifyBounds.bottom - verifyBounds.top);
                    if (verifyRasterH + 0.5 < oldRasterH) {{
                        newH = oldH;
                        scratchFrameY = oldScratchFrameY;
                        break;
                    }}
                    refinedH = newH;
                }} finally {{
                    try {{ if (refineLayer) refineLayer.remove(); }} catch(e) {{}}
                }}
            }}
            newY = spec.y + (spec.h - newH) / 2.0;
            var shrink = spec.h - newH;
            var valid = (newH > 0 && shrink >= 0);
            rows.push([
                "type=fast_alt",
                "id=" + spec.id,
                "newY=" + newY,
                "newH=" + newH,
                "refinedH=" + newH,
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

    def _typeset_bubble(
        self,
        bubble: BubbleData,
        style: Any,
        dpi: float,
        document_size: Optional[Tuple[float, float]] = None,
    ):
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
                shape_class=class_name,
                document_size=document_size,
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
