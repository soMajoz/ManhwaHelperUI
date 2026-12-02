# -*- coding: utf-8 -*-
"""
MainWindow (REFACTORED) - Тонкий UI слой с DI
Применены принципы: SOLID, DRY, Clean Architecture, MVVM

Ответственность: ТОЛЬКО UI координация
- Создание layout
- Подключение signals/slots
- Делегирование логики в ViewModel
"""

from pathlib import Path

from PyQt6.QtWidgets import QMainWindow, QWidget, QHBoxLayout, QVBoxLayout, QInputDialog, QFileDialog, QLabel
from PyQt6.QtCore import QSettings, QEvent, Qt, QPoint, QUrl
from PyQt6 import sip

# UI Components (SRP)
from UI.components import ToolbarWidget, TopControlsWidget
from UI.components.redakt_panel_widget import RedaktPanelWidget, TAB_STRIP_WIDTH, PANEL_CONTENT_WIDTH
from UI.components.redakt_connector_overlay import RedaktConnectorOverlay
from UI.components.document_tab_bar import DocumentTabBar
from UI.workers import (
    BubbleMaskWorker,
    CollisionCalibrationWorker,
    FormTextWorker,
    StyleDetectionWorker,
)
from UI.canvas import EditorCanvas
from UI.canvas.enums import AppMode
from UI.viewmodels import MainViewModel

# Application Services (через DI)
from core.di_container import get_container
from application.services import DetectionService, OCRService, ExportService, BubbleMaskService
from application.services.text_form_service import calculate_auto_centering

# Legacy components (постепенная миграция)
from utils.text_presets import PresetManager
from utils.yolo_style_detector import YOLOStyleDetectorConfig
from utils.sound_feedback import play_action_sound
from UI.dialogs import (
    StyleCalibrationDialog,
    SettingsDialog,
    AppSettings,
    RedaktFiltersDialog,
    show_notification,
    LEVEL_INFO,
    LEVEL_WARNING,
    LEVEL_ERROR,
    LEVEL_CRITICAL,
)
from UI.theme import apply_photoshop_dark_theme, ScanPulseAnimation, apply_dark_title_bar


class MainWindowRefactored(QMainWindow):
    """
    Рефакторированный MainWindow (SOLID + MVVM).
    
    Принципы:
    - Single Responsibility: только UI координация
    - Dependency Inversion: зависимости через DI Container
    - MVVM: ViewModel для бизнес-логики
    """
    
    def __init__(self, di_container=None):
        """
        Args:
            di_container: DI Container (опционально, по умолчанию global)
        """
        super().__init__()
        
        # DI Container
        self.container = di_container or get_container()
        
        # Инициализация кеша шрифтов (PostScript names) при старте
        try:
            from utils.font_registry import init_font_registry
            font_count = init_font_registry()
            print(f"[MainWindow] ✓ Font registry initialized: {font_count} fonts")
        except Exception as e:
            print(f"[MainWindow] ⚠ Font registry init failed: {e}")
        
        # Settings
        self.settings = QSettings("ManhwaHelper", "UI")

        # Style detection (YOLO-seg calibration без перезапуска)
        self._style_detector_config = YOLOStyleDetectorConfig()
        self.yolo_style_detector = None
        
        # Application settings
        self._app_settings = AppSettings.load()
        
        # ViewModel (бизнес-логика)
        self._init_viewmodel()
        
        # Legacy managers (постепенная миграция)
        self.preset_manager = PresetManager()
        
        # UI Setup
        self._setup_window()
        self._setup_ui()
        self._form_text_worker = None
        self._bubble_mask_worker = None
        self._pending_session_viewport_state = None
        self._connect_signals()
        # Paste Redakt доступен только при загруженном редакте; vector — только если установлен sentence-transformers
        self._update_paste_redakt_vector_button()
        # Первичная синхронизация страницы и статуса Photoshop
        # self._sync_ps_page_from_bridge() # Removed in favor of polling
        
        print("[MainWindow] ✓ Initialized (Refactored with DI)")
        
        # Restore backend state
        self._restore_backend_state()

    def _restore_backend_state(self):
        """
        Восстановить состояние бэкенда из настроек (OCR язык и пр.).
        UI уже восстановил визуальное состояние (в TopControls), но бэкенд
        по умолчанию инициализируется с дефолтными значениями (Korean).
        """
        try:
            # 1. OCR Language
            saved_lang_name = self.settings.value("ocr_language", "Korean (Манхва)")
            
            # Logic: saved value can be Display Name ("English") or Code ("en")
            # 1. Try treating as Display Name
            if saved_lang_name in self.ocr_langs:
                lang_code = self.ocr_langs[saved_lang_name]
            # 2. Try treating as Code (check values)
            elif saved_lang_name in self.ocr_langs.values():
                lang_code = saved_lang_name
            else:
                lang_code = "korean"
            
            # Если сохраненный язык отличается от дефолтного (korean),
            # нужно явно обновить бэкенд.
            if lang_code != "korean":
                print(f"[MainWindow] Restoring OCR language: {saved_lang_name} -> {lang_code}")
                self.viewmodel.set_ocr_language(lang_code)
                
        except Exception as e:
            print(f"[MainWindow] Failed to restore backend state: {e}")

    def _init_viewmodel(self):
        """
        Инициализировать ViewModel с зависимостями из DI
        """
        try:
            # Получить сервисы из DI Container
            from core.interfaces import IBubbleRepository
            
            detection_service = self.container.resolve(DetectionService)
            ocr_service = self.container.resolve(OCRService)
            export_service = self.container.resolve(ExportService)
            self._bubble_mask_service = self.container.resolve(BubbleMaskService)
            repository = self.container.resolve(IBubbleRepository)
            
            # Создать ViewModel
            self.viewmodel = MainViewModel(
                detection_service=detection_service,
                ocr_service=ocr_service,
                export_service=export_service,
                repository=repository,
                settings=self.settings
            )
            
            # Apply initial settings to services
            filter_logos = getattr(self._app_settings, "filter_logos", False)
            if hasattr(detection_service, "set_filter_logos"):
                detection_service.set_filter_logos(filter_logos)
            self.viewmodel.set_export_psd_debug_txt_enabled(
                getattr(self._app_settings, "export_psd_debug_txt", True)
            )
            
            print("[MainWindow] ✓ ViewModel initialized with DI services")
        except Exception as e:
            print(f"[MainWindow] ✗ ViewModel init failed: {e}")
            # Re-raise since we can't create a fallback without required dependencies
            raise
    
    def _setup_window(self):
        """Настройка главного окна"""
        self.setWindowTitle("Manhwa Helper AI v0.4 (Refactored)")
        self.resize(1400, 900)

        # Drag-and-drop папок (PSD Folder Mode)
        self.setAcceptDrops(True)

        # Photoshop Dark Mode theme (QSS + tooltips)
        apply_photoshop_dark_theme(self)

        # Постоянный виджет статуса: кол-во детекций + размер изображения (справа снизу)
        self._info_label = QLabel("")
        self._info_label.setStyleSheet(
            "color: #909090; font-size: 12px; padding: 0 10px;"
        )
        self._info_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.statusBar().addPermanentWidget(self._info_label)
        self.statusBar().setStyleSheet(
            "QStatusBar { background: #252525; color: #C0C0C0; border-top: 1px solid #1A1A1A; }"
            "QStatusBar::item { border: none; }"
        )

    def closeEvent(self, event):
        try:
            self.viewmodel.save_current_session(autosave=True)
        except Exception as error:
            print(f"[MainWindow] Session autosave on close failed: {error}")
        super().closeEvent(event)
    
    def _setup_ui(self):
        """
        Создать UI layout (ТОЛЬКО композиция, БЕЗ логики)
        """
        # Без строки меню; настройки открываются кнопкой ⚙ в левой панели инструментов
        self.setMenuBar(None)
        
        # Central Widget
        central = QWidget()
        self.setCentralWidget(central)
        
        # Main Layout (Horizontal)
        main_layout = QHBoxLayout(central)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        # === 1. LEFT TOOLBAR ===
        self.toolbar = ToolbarWidget(self)
        main_layout.addWidget(self.toolbar)
        
        # === 2. CENTER AREA ===
        center_widget = QWidget()
        center_layout = QVBoxLayout(center_widget)
        center_layout.setContentsMargins(0, 0, 0, 0)
        center_layout.setSpacing(0)
        self.center_widget = center_widget
        self.center_layout = center_layout
        
        # 2.1 Top Controls
        # Language mapping: display name -> PaddleOCR code (ch = китайский упрощённый)
        self.ocr_langs = {
            "Korean (Манхва)": "korean",
            "Japanese (Манга)": "japan",
            "Chinese (Маньхуа)": "ch",
            "English": "en",
            "Russian (Ру)": "ru"
        }
        self.top_controls = TopControlsWidget(
            preset_manager=self.preset_manager,
            ocr_langs=self.ocr_langs,
            settings=self.settings,
            parent=self
        )
        center_layout.addWidget(self.top_controls)
        
        # 2.0 Document Tabs
        self.tab_bar = DocumentTabBar(self)
        self.tab_bar.document_activated.connect(self._on_tab_activated)
        center_layout.addWidget(self.tab_bar)
        # Pulse animation for Scan PS while process is running
        self._scan_pulse = ScanPulseAnimation(self.top_controls.btn_scan, self)
        
        # 2.2 Canvas
        self.canvas = EditorCanvas(self)
        # Подключить синхронизацию с repository
        self.canvas.on_bubble_deleted_callback = self._on_bubble_deleted
        self.canvas.on_bubble_created_callback = lambda b: self.viewmodel.add_bubble(b)
        self.canvas.on_bubble_edit_text_requested = self._on_bubble_edit_text_requested
        self.canvas.on_bubble_ocr_requested = self._on_bubble_ocr_requested
        center_layout.addWidget(self.canvas)
        
        # Контейнер: только центр (панель редакта — выдвижная шторка поверх правого края)
        self.center_container = QWidget()
        self.center_container.installEventFilter(self)
        # Отслеживаем ресайз viewport (скроллбары) для корректного позиционирования панельки
        self.canvas.viewport().installEventFilter(self)
        container_layout = QHBoxLayout(self.center_container)
        container_layout.setContentsMargins(0, 0, 0, 0)
        container_layout.setSpacing(0)
        container_layout.addWidget(center_widget)
        self.center_container_layout = container_layout
        # Панель редакта: не в layout, выдвигается из правого края (Photoshop-like)
        self.redakt_panel = RedaktPanelWidget(self.center_container)
        self.redakt_panel.setVisible(False)
        self.redakt_panel.panel_width_changed.connect(self._on_redakt_panel_width_changed)
        self.redakt_overlay = RedaktConnectorOverlay(
            self.center_container, self.redakt_panel, self.canvas
        )
        self.redakt_overlay.setStyleSheet("background: transparent;")
        self.redakt_overlay.setVisible(False)
        self.redakt_panel.scroll.verticalScrollBar().valueChanged.connect(self.redakt_overlay.repaint)
        main_layout.addWidget(self.center_container)
        

    
    def _connect_signals(self):
        """
        Подключить signals от UI к ViewModel (БЕЗ логики)
        """
        # === TOOLBAR SIGNALS ===
        self.toolbar.tool_changed.connect(self._on_tool_changed)
        self.toolbar.undo_requested.connect(self._on_undo)
        self.toolbar.redo_requested.connect(self._on_redo)
        self.toolbar.settings_requested.connect(self._open_settings)
        self.toolbar.redakt_filters_requested.connect(self._open_redakt_filters)
        
        # === TOP CONTROLS SIGNALS ===
        self.top_controls.scan_requested.connect(self._on_scan_requested)
        self.top_controls.clean_requested.connect(self._on_clean_requested)
        self.top_controls.load_redakt_requested.connect(self._on_load_redakt)
        self.top_controls.paste_redakt_vector_requested.connect(self._on_paste_redakt_vector)
        self.top_controls.clear_redakt_requested.connect(self._on_clear_redakt)
        self.redakt_overlay.link_removed.connect(self._on_redakt_link_removed)
        self.redakt_panel.line_clicked.connect(self._on_redakt_line_clicked)
        self.redakt_panel.line_link_remove_requested.connect(
            lambda redakt_index, bubble_id: self._on_redakt_link_removed(bubble_id, redakt_index)
        )
        self.redakt_panel.lines_link_remove_requested.connect(self._on_redakt_links_removed)
        self.redakt_panel.line_add_above_requested.connect(self._on_redakt_add_above)
        self.redakt_panel.line_add_below_requested.connect(self._on_redakt_add_below)
        self.redakt_panel.line_edit_requested.connect(self._on_redakt_line_edit)
        self.redakt_panel.line_delete_requested.connect(self._on_redakt_line_delete)
        self.redakt_panel.lines_delete_requested.connect(self._on_redakt_lines_deleted)
        self.redakt_panel.line_unmark_passed_requested.connect(self._on_redakt_line_unmark_passed)
        self.redakt_panel.lines_unmark_passed_requested.connect(self._on_redakt_lines_unmarked)
        self.redakt_panel.line_mark_passed_requested.connect(self._on_redakt_line_mark_passed)
        self.redakt_panel.erase_drag_started.connect(self._on_redakt_erase_drag_started)
        self.redakt_panel.erase_drag_ended.connect(self._on_redakt_erase_drag_ended)
        self.redakt_panel.merge_selected_requested.connect(self._on_redakt_merge_selected)
        self.redakt_panel.backspace_requested.connect(self._on_redakt_backspace)
        self.top_controls.export_requested.connect(self._on_export_requested)
        self.top_controls.form_text_requested.connect(self._on_form_text_requested)
        self.top_controls.center_text_requested.connect(self._on_center_text_requested)
        self.top_controls.language_changed.connect(self._on_language_changed)
        self.top_controls.preset_changed.connect(self._on_preset_changed)
        self.toolbar.open_preset_editor_requested.connect(self._on_open_preset_editor)
        self.top_controls.detect_styles_requested.connect(self._on_detect_styles_requested)
        self.top_controls.build_mask_requested.connect(self._on_build_mask_requested)

        # === PSD FOLDER MODE SIGNALS ===
        self.top_controls.load_psd_folder_requested.connect(self._on_load_psd_folder)
        self.top_controls.app_mode_toggle_requested.connect(self._on_app_mode_toggle)

        # === VIEWMODEL SIGNALS ===
        self.viewmodel.scan_started.connect(self._on_scan_started)
        self.viewmodel.scan_finished.connect(self._on_scan_finished)
        self.viewmodel.bubbles_changed.connect(self._on_bubbles_changed)
        self.viewmodel.scan_error.connect(self._on_scan_error)
        self.viewmodel.status_message.connect(self._show_status)
        self.viewmodel.error_occurred.connect(self._on_error_occurred)
        self.viewmodel.redakt_loaded.connect(self._on_redakt_loaded)
        self.viewmodel.redakt_match_done.connect(self._on_redakt_match_done)
        self.viewmodel.export_finished.connect(self._on_export_finished)
        self.viewmodel.scan_finished.connect(self._on_scan_finished_for_redakt)
        self.viewmodel.redakt_lines_changed.connect(self._refresh_redakt_panel)
        self.viewmodel.language_changed.connect(self._on_language_change_complete)
        self.viewmodel.documents_changed.connect(self._on_documents_changed)
        self.viewmodel.active_document_changed.connect(self._on_active_document_changed)
        self.viewmodel.active_document_preview_ready.connect(self.canvas.load_preview_from_path)
        # PSD Folder Mode ViewModel signals
        self.viewmodel.psd_folder_load_started.connect(self._on_psd_folder_load_started)
        self.viewmodel.psd_folder_load_finished.connect(self._on_psd_folder_load_finished)
        self.viewmodel.psd_folder_load_error.connect(self._on_psd_folder_load_error)
        self.viewmodel.psd_folder_export_finished.connect(self._on_psd_folder_export_finished)

        self._apply_redakt_erase_modifier()

        # FIX (0xC0000005): регистрируем callback для удаления невалидных баблов с canvas
        # из главного потока по завершении OCR (вместо вызова из worker-потока).
        self.viewmodel._canvas_remove_callback = self.canvas.remove_bubble_by_id
        self.viewmodel._viewport_state_provider = self._get_canvas_viewport_state

    
    # ========================================
    # SLOT HANDLERS (делегируют в ViewModel)
    # ========================================
    
    def _on_tool_changed(self, tool_mode):
        """Смена инструмента"""
        self.canvas.set_tool(tool_mode)

    def _get_canvas_viewport_state(self) -> dict:
        center = self.canvas.mapToScene(self.canvas.viewport().rect().center())
        selected_id = (
            self.canvas.selected_bubble.bubble_data.id
            if getattr(self.canvas, "selected_bubble", None) is not None
            and hasattr(self.canvas.selected_bubble, "bubble_data")
            else None
        )
        return {
            "scale": float(self.canvas.transform().m11()),
            "center": [float(center.x()), float(center.y())],
            "selected_bubble_id": selected_id,
        }

    def _apply_canvas_viewport_state(self, state: dict, restore_selection: bool = False) -> None:
        if not state:
            return
        try:
            scale = float(state.get("scale") or 0.0)
            if scale > 0:
                self.canvas.resetTransform()
                self.canvas.scale(scale, scale)
                for bubble in getattr(self.canvas, "current_bubbles", []):
                    if not sip.isdeleted(bubble):
                        bubble.update_label_scale(scale)

            center = state.get("center")
            if isinstance(center, (list, tuple)) and len(center) >= 2:
                self.canvas.centerOn(float(center[0]), float(center[1]))

            if restore_selection:
                selected_id = state.get("selected_bubble_id")
                if selected_id is not None:
                    self.canvas.clear_current_selection()
                    for bubble in getattr(self.canvas, "current_bubbles", []):
                        if (
                            not sip.isdeleted(bubble)
                            and hasattr(bubble, "bubble_data")
                            and bubble.bubble_data.id == selected_id
                        ):
                            bubble.setSelected(True)
                            self.canvas.selected_bubble = bubble
                            break

            self.canvas.update_visible_tiles()
            self.canvas.viewport().update()
        except Exception as error:
            print(f"[MainWindow] Failed to restore viewport state: {error}")
    
    def _on_undo(self):
        """Undo действие"""
        if hasattr(self.canvas, 'undo_action'):
            self.canvas.undo_action.trigger()
    
    def _on_redo(self):
        """Redo действие"""
        if hasattr(self.canvas, 'redo_action'):
            self.canvas.redo_action.trigger()
    
    def _on_scan_requested(self):
        """Запрос сканирования."""
        print("[MainWindow] Scan requested")
        self.viewmodel.start_scan()

    # ========================================
    # PSD FOLDER MODE HANDLERS
    # ========================================

    def _on_app_mode_toggle(self, mode: AppMode):
        """Переключение режима приложения (PS ↔ PSD Folder)."""
        was_folder_mode = self.viewmodel.app_mode == AppMode.PSD_FOLDER
        self.viewmodel.set_app_mode(mode)
        self.top_controls.set_app_mode(mode)

        in_folder_mode = (mode == AppMode.PSD_FOLDER)
        if was_folder_mode and not in_folder_mode:
            self.viewmodel.close_current_session(autosave=True)
            self.canvas.clear_canvas()
            self._pending_session_viewport_state = None

        # Вкладки документов Photoshop не нужны в режиме папки
        self.tab_bar.setVisible(not in_folder_mode)

        if in_folder_mode:
            self._show_status("PSD Folder Mode activated. Load a PSD folder to begin.", 5000)
        else:
            self._show_status("PS Connected Mode activated.", 3000)

    def _on_load_psd_folder(self):
        """Диалог выбора папки с PSD-файлами."""
        folder = QFileDialog.getExistingDirectory(
            self,
            "Select PSD Chapter Folder",
            "",
            QFileDialog.Option.ShowDirsOnly,
        )
        if folder:
            self._load_psd_folder_path(folder)

    def _load_psd_folder_path(self, folder_path: str):
        """Загрузить папку с PSD-файлами (из диалога или drag-and-drop)."""
        print(f"[MainWindow] Loading PSD folder: {folder_path}")
        self.viewmodel.load_psd_folder(folder_path)

    # --- PSD Folder ViewModel callbacks ---

    def _on_psd_folder_load_started(self):
        """Начало загрузки папки PSD."""
        self.top_controls.set_load_psd_folder_enabled(False)
        self.top_controls.set_scan_folder_enabled(False)
        self.top_controls.set_build_mask_enabled(False)
        self._show_status("Loading PSD folder...", 0)

    def _on_psd_folder_load_finished(self, combined_png_path: str):
        """Папка PSD загружена — показать объединённый скан в канвасе."""
        self.top_controls.set_load_psd_folder_enabled(True)
        self.top_controls.set_scan_folder_enabled(True)
        service = self.viewmodel._psd_folder_service
        tile_manifest = getattr(service, "tile_manifest_path", None) if service else None
        if tile_manifest:
            self.canvas.load_tiled_image(tile_manifest, image_path=combined_png_path)
        else:
            self.canvas.load_image(combined_png_path)
        self._pending_session_viewport_state = self.viewmodel.get_restored_viewport_state()
        self._apply_canvas_viewport_state(self._pending_session_viewport_state, restore_selection=False)
        pages_count = (
            len(service.pages)
            if service
            else 0
        )
        self._show_status(
            f"PSD folder loaded: {pages_count} pages. Press Scan to detect bubbles.", 8000
        )
        self._update_info_label()
        play_action_sound("scan_done")

    def _on_psd_folder_load_error(self, error_msg: str):
        """Ошибка загрузки папки PSD."""
        self.top_controls.set_load_psd_folder_enabled(True)
        self.top_controls.set_scan_folder_enabled(True)
        show_notification(self, "PSD Load Error", error_msg, LEVEL_ERROR)

    def _on_psd_folder_export_finished(self, count: int):
        """Экспорт в PSD-файлы завершён."""
        self.canvas.resume_tiles()
        show_notification(
            self,
            "PSD Export Complete",
            f"Exported {count} bubbles.\nOriginal PSD files updated in-place.",
            LEVEL_INFO,
        )
        play_action_sound("export_done")

    # ========================================
    # DRAG-AND-DROP (папки для PSD Folder Mode)
    # ========================================

    def dragEnterEvent(self, event):
        """Принять drag если это папка."""
        if event.mimeData().hasUrls():
            urls = event.mimeData().urls()
            if urls and self._is_folder_url(urls[0]):
                event.acceptProposedAction()
                return
        event.ignore()

    def dragMoveEvent(self, event):
        if event.mimeData().hasUrls():
            urls = event.mimeData().urls()
            if urls and self._is_folder_url(urls[0]):
                event.acceptProposedAction()
                return
        event.ignore()

    def dropEvent(self, event):
        """Drop папки — переключить в PSD Folder Mode и загрузить."""
        if event.mimeData().hasUrls():
            urls = event.mimeData().urls()
            for url in urls:
                if self._is_folder_url(url):
                    folder_path = url.toLocalFile()
                    # Автоматически переключиться в PSD Folder Mode
                    if self.viewmodel.app_mode != AppMode.PSD_FOLDER:
                        self._on_app_mode_toggle(AppMode.PSD_FOLDER)
                    self._load_psd_folder_path(folder_path)
                    event.acceptProposedAction()
                    return
        event.ignore()

    @staticmethod
    def _is_folder_url(url: QUrl) -> bool:
        """Проверить что URL указывает на папку (не файл)."""
        import os
        local = url.toLocalFile()
        return bool(local) and os.path.isdir(local)
    
    def _open_style_calibration(self):
        """Открыть диалог калибровки стилей."""
        dlg = StyleCalibrationDialog(self._style_detector_config, parent=self)
        dlg.exec()
        dlg.deleteLater()

    def _open_settings(self):
        """Открыть диалог настроек приложения."""
        collision_root = None
        folder_service = getattr(self.viewmodel, "_psd_folder_service", None)
        folder_path = getattr(folder_service, "folder_path", None) if folder_service else None
        if folder_path:
            from application.services.exact_text_collision_service import collision_storage_root
            collision_root = collision_storage_root(folder_path)
        dlg = SettingsDialog(self._app_settings, parent=self, collision_root=collision_root)
        dlg.settings_changed.connect(self._on_settings_changed)
        dlg.open_style_calibration_requested.connect(self._open_style_calibration_from_settings)
        dlg.open_redakt_filters_requested.connect(self._open_redakt_filters)
        dlg.run_collision_calibration_requested.connect(
            lambda: self._start_collision_calibration(collision_root, dlg)
        )
        dlg.exec()
        dlg.deleteLater()

    def _start_collision_calibration(self, collision_root, dialog: SettingsDialog) -> None:
        """Run explicitly requested offline Photoshop calibration for this folder."""
        if not collision_root:
            dialog.refresh_collision_queue_status("Open a PSD Folder project first.")
            return
        active = getattr(self, "_collision_calibration_worker", None)
        if active is not None and active.isRunning():
            dialog.set_collision_calibration_running(True, "Collision profile training is already running.")
            return
        worker = CollisionCalibrationWorker(collision_root)
        self._collision_calibration_worker = worker
        dialog.set_collision_calibration_running(True, "Starting offline Photoshop calibration...")
        worker.progress.connect(lambda message: self._on_collision_calibration_progress(dialog, message))
        worker.completed.connect(lambda result: self._on_collision_calibration_completed(dialog, result))
        worker.error.connect(lambda error: self._on_collision_calibration_error(dialog, error))
        worker.finished.connect(lambda: setattr(self, "_collision_calibration_worker", None))
        worker.finished.connect(worker.deleteLater)
        worker.start()

    @staticmethod
    def _settings_dialog_is_alive(dialog: SettingsDialog) -> bool:
        return dialog is not None and not sip.isdeleted(dialog)

    def _on_collision_calibration_progress(self, dialog: SettingsDialog, message: str) -> None:
        if self._settings_dialog_is_alive(dialog):
            dialog.set_collision_calibration_running(True, message)

    def _on_collision_calibration_completed(self, dialog: SettingsDialog, result: dict) -> None:
        if self._settings_dialog_is_alive(dialog):
            dialog.set_collision_calibration_running(False)
            dialog.refresh_collision_queue_status(
                "Training complete: "
                f"{result.get('promoted', 0)} promoted, "
                f"{result.get('already_promoted', 0)} already ready."
            )
        self._show_status("Collision profile training complete", 4000)

    def _on_collision_calibration_error(self, dialog: SettingsDialog, error: str) -> None:
        if self._settings_dialog_is_alive(dialog):
            dialog.set_collision_calibration_running(False)
            dialog.refresh_collision_queue_status(f"Training failed: {error}")
        self._show_status("Collision profile training failed", 4000)

    def _open_style_calibration_from_settings(self):
        """Открыть Style Calibration из диалога настроек (вкладка Разработчик)."""
        self._open_style_calibration()

    def _open_redakt_filters(self):
        """Открыть диалог фильтров редакта (профили, строки точного совпадения)."""
        dlg = RedaktFiltersDialog(parent=self)
        dlg.filters_changed.connect(self._refresh_redakt_panel)
        dlg.exec()
        dlg.deleteLater()

    def _on_settings_changed(self, settings: AppSettings):
        """Обработать изменение настроек."""
        self._app_settings = settings
        self._apply_redakt_erase_modifier()
        self.viewmodel.set_export_psd_debug_txt_enabled(
            getattr(settings, "export_psd_debug_txt", True)
        )
        
        # Apply filter_logos setting to detector service
        try:
            detection_service = self.container.resolve(DetectionService)
            if hasattr(detection_service, "set_filter_logos"):
                detection_service.set_filter_logos(getattr(settings, "filter_logos", False))
                # If we wanted to re-scan immediately, we could do it here, but usually better to wait for user action
        except Exception as e:
            print(f"[MainWindow] Failed to update detection settings: {e}")
        self._show_status("Settings updated", 2500)
        play_action_sound("settings_done")

    def _apply_redakt_erase_modifier(self):
        """Применить комбинацию клавиш для удаления строк редакта (любая комбинация + ПКМ)."""
        seq_str = getattr(self._app_settings, "redakt_erase_modifier", "Shift") or "Shift"
        if hasattr(self, "redakt_panel") and self.redakt_panel:
            self.redakt_panel.set_erase_modifier(seq_str)

    def _on_detect_styles_requested(self):
        """Запрос семантического анализа стилей — запуск в фоне."""
        if not self.canvas.current_bubbles:
            show_notification(self, "Info", "No bubbles to analyze", LEVEL_INFO)
            return

        img_path = self.canvas.current_image_path
        if not img_path or not __import__('os').path.exists(img_path):
            show_notification(self, "Error", "No image loaded", LEVEL_WARNING)
            return

        self.top_controls.set_styles_enabled(False)
        self.canvas.suspend_tiles("Style Detection")
        self.statusBar().showMessage("Analyzing text and effect styles...", 3000)

        self._style_worker = StyleDetectionWorker(
            img_path,
            [b.bubble_data for b in self.canvas.current_bubbles if not sip.isdeleted(b)],
            self._style_detector_config,
        )
        self._style_worker.progress.connect(self._on_style_progress)
        self._style_worker.finished.connect(self._on_style_finished)
        self._style_worker.error.connect(self._on_style_error)
        self._style_worker.start()

    def _on_style_progress(self, current: int, total: int):
        self.statusBar().showMessage(f"Style Detection: {current}/{total}...", 1000)

    def _on_style_finished(self, analyzed_count: int):
        self.canvas.resume_tiles()
        self.top_controls.set_styles_enabled(True)
        backend = getattr(self._style_worker, "detector_backend", "unknown")
        warning = getattr(self._style_worker, "detector_warning", "")
        if warning:
            self.statusBar().showMessage(
                f"Style Detection: {analyzed_count} bubbles done ({backend}; {warning})",
                8000,
            )
        else:
            self.statusBar().showMessage(
                f"Style Detection: {analyzed_count} bubbles done ({backend})",
                5000,
            )
        self.canvas.update()
        play_action_sound("styles_done")

    def _on_style_error(self, msg: str):
        self.canvas.resume_tiles()
        self.top_controls.set_styles_enabled(True)
        self._show_status(f"Style Detection failed: {msg}", 5000)
        show_notification(self, "Error", f"Style Detection failed: {msg}", LEVEL_WARNING)

    def _on_build_mask_requested(self):
        """Build masks for selected bubbles or all bubbles on the page."""
        all_items = [item for item in (self.canvas.current_bubbles or []) if not sip.isdeleted(item)]
        if not all_items:
            show_notification(self, "Info", "No bubbles to build masks for", LEVEL_INFO)
            return

        if self._bubble_mask_worker is not None and self._bubble_mask_worker.isRunning():
            self._show_status("Build Mask is already running", 2500)
            return

        selected_items = [item for item in all_items if item.isSelected()]
        target_items = selected_items or all_items

        image_path = self.canvas.current_image_path
        if not image_path or not __import__("os").path.exists(image_path):
            show_notification(self, "Error", "No image loaded", LEVEL_WARNING)
            return

        self.top_controls.set_build_mask_enabled(False)
        self.canvas.suspend_tiles("Build Mask")
        self._show_status(
            f"Building masks for {len(target_items)} bubble(s)...",
            0,
        )
        self._bubble_mask_worker = BubbleMaskWorker(
            service=self._bubble_mask_service,
            image_path=image_path,
            bubbles=[item.bubble_data for item in target_items],
            settings=self._app_settings,
            tile_manager=getattr(self.canvas, "tile_manager", None),
        )
        worker = self._bubble_mask_worker
        worker.progress.connect(self._on_build_mask_progress)
        worker.mask_build_finished.connect(
            lambda updated, failed, results, items=target_items: self._on_build_mask_finished(
                updated,
                failed,
                items,
                results,
            )
        )
        worker.error.connect(self._on_build_mask_error)
        worker.finished.connect(self._on_build_mask_thread_finished)
        self.viewmodel.suspend_photoshop_polling("Build Mask")
        worker.start()

    def _on_build_mask_progress(self, current: int, total: int, message: str):
        suffix = f" ({current}/{total})" if total else ""
        self._show_status(f"{message}{suffix}", 0)

    def _on_build_mask_finished(self, updated_count: int, failed_count: int, items, results):
        self.viewmodel.resume_photoshop_polling("Build Mask")
        self.canvas.resume_tiles()
        self.top_controls.set_build_mask_enabled(True)
        results_by_id = {
            result.get("id"): result
            for result in (results or [])
            if isinstance(result, dict)
        }
        for item in items or []:
            try:
                if item is None or sip.isdeleted(item) or item.scene() is not self.canvas.scene:
                    continue
                data = getattr(item, "bubble_data", None)
                result = results_by_id.get(getattr(data, "id", None))
                if data is not None and result is not None:
                    self._bubble_mask_service.apply_result_to_bubble(data, result)
                item.update()
            except Exception:
                pass
        self.canvas.viewport().update()
        self._show_status(
            f"Build Mask complete: updated {updated_count}, failed {failed_count}",
            5000,
        )
        play_action_sound("scan_done")

    def _on_build_mask_error(self, msg: str):
        self.viewmodel.resume_photoshop_polling("Build Mask")
        self.canvas.resume_tiles()
        self.top_controls.set_build_mask_enabled(True)
        self._show_status(f"Build Mask failed: {msg}", 5000)
        show_notification(self, "Error", f"Build Mask failed: {msg}", LEVEL_WARNING)

    def _on_build_mask_thread_finished(self):
        self._bubble_mask_worker = None

    def _on_clean_requested(self):
        """Запрос очистки багов"""
        print("[MainWindow] Clean bugs requested")
        
        if not self.viewmodel.bubbles:
            show_notification(self, "Info", "No bubbles to clean", LEVEL_INFO)
            return
        self._show_status("Cleaning empty bubbles and conflicts...", 0)
        
        # Clean empty bubbles через ViewModel
        result = self.viewmodel.clean_empty_bubbles()
        
        # Обновить canvas
        if getattr(self.canvas, "current_image_path", None) == self.viewmodel._current_image_path and self.canvas.image_item is not None:
            self.canvas.set_bubbles(self.viewmodel.bubbles)
        else:
            self.canvas.set_bubbles(self.viewmodel.bubbles, self.viewmodel._current_image_path)
        self._update_info_label()
        self._show_status(
            f"Clean complete: removed {result.get('removed', 0)}, kept {result.get('kept', 0)}",
            4000,
        )
        play_action_sound("clean_done")
    
    def _on_load_redakt(self):
        """Загрузка редакта (асинхронно)"""
        print("[MainWindow] Load redakt requested")
        from PyQt6.QtWidgets import QFileDialog
        
        try:
            fname, _ = QFileDialog.getOpenFileName(
                self, 'Load Redakt (Chapter)', "", "Word/Text (*.docx *.txt)")
            
            if not fname:
                return
            
            print(f"[MainWindow] Loading redakt from: {fname}")
            self._show_status("Loading redakt...", 0)
            
            # Запустить загрузку (результат придёт через signal redakt_loaded)
            result = self.viewmodel.load_redakt_file(fname)
            
            # Если не асинхронно (ошибка инициализации), ничего не делать
            # (ошибка уже показана через error_occurred signal)
                
        except Exception as e:
            print(f"[MainWindow] ✗ Critical error loading redakt: {e}")
            show_notification(
                self,
                "Error",
                f"Critical error while loading redakt:\n{str(e)}\n\nPlease check if python-docx is installed for .docx files.",
                LEVEL_CRITICAL,
            )
    
    def _on_redakt_loaded(self, success: bool, message: str, count: int):
        """Обработка завершения загрузки редакта"""
        print(f"[MainWindow] _on_redakt_loaded called: success={success}, count={count}")
        
        try:
            if success:
                # Обновить кнопку через готовый метод
                self.top_controls.update_redakt_button_text(count)
                self._update_paste_redakt_vector_button()
                # Показать панель редакта (выдвижная шторка из правого края)
                self.redakt_panel.setVisible(True)
                self._position_redakt_panel(TAB_STRIP_WIDTH + PANEL_CONTENT_WIDTH)
                self._update_redakt_overlay_geometry()
                self.redakt_panel.raise_()
                self._refresh_redakt_panel()
                print(f"[MainWindow] ✓ Button updated")
                
                # Показываем статус (QMessageBox вызывал краш)
                self._show_status(f"Redakt loaded: {count} lines")
                play_action_sound("redakt_loaded")
                print(f"[MainWindow] ✓ Redakt loaded: {count} lines")
            else:
                self._hide_redakt_panel()
                print(f"[MainWindow] ✗ Redakt load failed: {message}")
                self._show_status(f"Failed to load redakt: {message}")
        except Exception as e:
            print(f"[MainWindow] Error in _on_redakt_loaded: {e}")
            import traceback
            traceback.print_exc()
    
    def _on_clear_redakt(self):
        """Очистка редакта"""
        print("[MainWindow] Clear redakt requested")
        self.viewmodel.clear_redakt()
        self._hide_redakt_panel()
        self.top_controls.reset_redakt_button()
        self._update_paste_redakt_vector_button()
        self._show_status("Redakt cleared", 2500)
        play_action_sound("redakt_cleared")

    def _update_canvas_viewport_for_redakt_panel(self, width: int):
        if not hasattr(self, "canvas") or self.canvas is None:
            return
        try:
            reserved_width = max(0, int(width))
            if hasattr(self, "center_container_layout") and self.center_container_layout is not None:
                self.center_container_layout.setContentsMargins(0, 0, reserved_width, 0)
                self.center_container_layout.invalidate()
                self.center_container_layout.activate()
            # Важно: viewportMargins не двигает scrollbar QGraphicsView, поэтому держим его нулевым.
            self.canvas.setViewportMargins(0, 0, 0, 0)
            self.canvas.updateGeometry()
        except Exception:
            pass
    
    def _position_redakt_panel(self, width=None):
        """Позиционировать панель редакта по правому краю (выдвижная шторка)."""
        c = self.center_container
        w = width if width is not None else self.redakt_panel.width()
        self._update_canvas_viewport_for_redakt_panel(w if self.redakt_panel.isVisible() else 0)
        
        # Вычисляем Y и Height относительно viewport канваса, 
        # чтобы не перекрывать TopControls и нижний скроллбар.
        if hasattr(self, 'canvas'):
            viewport = self.canvas.viewport()
            # Мапим верхний левый угол viewport в координаты center_container
            # mapToGlobal -> mapFromGlobal надежнее всего для вложенных виджетов
            top_left_global = viewport.mapToGlobal(QPoint(0, 0))
            top_left_local = c.mapFromGlobal(top_left_global)
            
            y = top_left_local.y()
            h = viewport.height()
        else:
            y = 0
            h = c.height()

        self.redakt_panel.setGeometry(c.width() - w, y, w, h)
        self.redakt_panel.raise_()

    def _update_redakt_overlay_geometry(self):
        """Держать overlay только над канвасом, чтобы не перекрывать верхние контролы."""
        if not hasattr(self, "redakt_overlay") or not hasattr(self, "canvas"):
            return
        try:
            viewport = self.canvas.viewport()
            top_left = self.center_container.mapFromGlobal(
                viewport.mapToGlobal(QPoint(0, 0))
            )
            self.redakt_overlay.setGeometry(
                top_left.x(),
                top_left.y(),
                viewport.width(),
                viewport.height(),
            )
            if self.redakt_panel.isVisible() and self.viewmodel.has_redakt():
                self.redakt_overlay.setVisible(True)
                self.redakt_overlay.raise_()
            else:
                self.redakt_overlay.setVisible(False)
        except Exception:
            pass

    def _on_redakt_panel_width_changed(self, new_width: int):
        """Ширина панели изменилась после сворачивания/разворачивания — перепозиционировать."""
        self._position_redakt_panel(new_width)
        if hasattr(self, "redakt_overlay"):
            self.redakt_overlay.repaint()

    def _hide_redakt_panel(self):
        """Скрыть панель редакта"""
        self.redakt_panel.setVisible(False)
        self._update_canvas_viewport_for_redakt_panel(0)
        if hasattr(self, 'redakt_overlay'):
            self.redakt_overlay.setVisible(False)
            self.redakt_overlay.repaint()

    def _refresh_redakt_panel(self):
        """Обновить список строк в панели редакта и оверлей линий"""
        self._update_paste_redakt_vector_button()
        if not self.viewmodel.has_redakt():
            self.redakt_overlay.setVisible(False)
            return
        self.redakt_panel.set_redakt_lines(self.viewmodel.get_redakt_lines())
        self._update_redakt_overlay_geometry()
        self.redakt_overlay.setVisible(self.redakt_panel.isVisible())
        self.redakt_overlay.repaint()

    def _on_scan_finished_for_redakt(self, bubbles: list):
        """После скана — пометить использованные строки редакта как «пройденные» и обновить панель."""
        self.viewmodel.mark_redakt_used_as_passed()
        self._refresh_redakt_panel()

    def _update_paste_redakt_vector_button(self):
        """Обновить состояние кнопки Paste Redakt по наличию редакта."""
        from utils.validation_engine import is_vector_available
        has_redakt = self.viewmodel.has_redakt()
        vector_ok = is_vector_available()
        self.top_controls.btn_paste_redakt_vector.setEnabled(has_redakt)
        if not has_redakt:
            self.top_controls.btn_paste_redakt_vector.setToolTip(
                "Load redakt first"
            )
        elif not vector_ok:
            self.top_controls.btn_paste_redakt_vector.setToolTip(
                "Vector model is unavailable right now. Click to retry and see the exact error."
            )
        else:
            self.top_controls.btn_paste_redakt_vector.setToolTip(
                "Match redakt to bubbles using multilingual vector similarity"
            )

    def _on_redakt_match_done(self, success: bool = True):
        """Paste Redakt завершён — включить кнопку и обновить панель."""
        self._update_paste_redakt_vector_button()
        self._refresh_redakt_panel()
        if success:
            self._show_status("Paste Redakt completed", 3500)
            play_action_sound("paste_redakt_done")

    def _on_paste_redakt_vector(self):
        """Вставка редакта (vector)"""
        # Sync canvas changes to repo before paste (fix for class reset)
        self._sync_canvas_to_repo()
        
        self.top_controls.btn_paste_redakt_vector.setEnabled(False)
        self._show_status("Paste Redakt: vector matching in progress...", 0)
        self.viewmodel.paste_redakt_vector()

    def _on_bubble_deleted(self, bubble_id: int):
        """Бабл удалён на канвасе — снять связь с редакт-строками и обновить панель."""
        self.viewmodel.remove_bubble(bubble_id)
        self._refresh_redakt_panel()

    def _on_bubble_edit_text_requested(self, bubble_id: int, current_text: str):
        """ПКМ по баблу: изменить текст / распознавание."""
        text, ok = QInputDialog.getText(
            self, "Изменить текст", "Текст бабла:",
            text=current_text
        )
        if ok:
            self.viewmodel.set_bubble_text(bubble_id, text)
            self._refresh_redakt_panel()

    def _on_bubble_ocr_requested(self, bubble_id: int):
        """ПКМ по баблу: распознать этот бабл (OCR). Если ничего не распознано — не задавать текст."""
        import cv2
        bubble = self.viewmodel.get_bubble_by_id(bubble_id)
        if not bubble:
            return
        img_path = getattr(self.canvas, "current_image_path", None)
        if not img_path or not __import__("os").path.exists(img_path):
            show_notification(self, "Ошибка", "Нет изображения для распознавания.", LEVEL_WARNING)
            return
        tile_manager = getattr(self.canvas, "tile_manager", None)
        full_img = None if tile_manager is not None else cv2.imread(img_path)
        if full_img is None and tile_manager is None:
            show_notification(self, "Ошибка", "Не удалось загрузить изображение.", LEVEL_WARNING)
            return
        x, y, w, h = int(bubble.x), int(bubble.y), int(bubble.w), int(bubble.h)
        if tile_manager is not None:
            crop_rgb = tile_manager.read_crop((x, y, w, h))
            if crop_rgb.size == 0:
                return
            crop = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2BGR)
            self._show_status("Распознавание...")
            result = self.viewmodel.run_ocr_on_bubble(bubble, crop)
            self._show_status("Распознавание завершено." if result else "Текст не распознан.")
            if result:
                self._refresh_redakt_panel()
            return
        x1, y1 = max(0, x), max(0, y)
        x2 = min(full_img.shape[1], x + w)
        y2 = min(full_img.shape[0], y + h)
        if x2 <= x1 or y2 <= y1:
            return
        crop = full_img[y1:y2, x1:x2]
        self._show_status("Распознавание...")
        result = self.viewmodel.run_ocr_on_bubble(bubble, crop)
        self._show_status("Распознавание завершено." if result else "Текст не распознан.")
        if result:
            self._refresh_redakt_panel()

    def _on_redakt_link_removed(self, bubble_id: int, redakt_index: int):
        """ЛКМ по линии связи — удалить связь редакт–бабл"""
        self.viewmodel.remove_redakt_link(bubble_id, redakt_index)
        self._refresh_redakt_panel()
        self._show_status("Redakt link removed", 2500)
        play_action_sound("redakt_link_removed")

    def _on_redakt_links_removed(self, indices):
        removed = self.viewmodel.remove_redakt_links(list(indices or []))
        self._refresh_redakt_panel()
        if removed:
            self._show_status(f"Redakt links removed: {removed}", 2500)
            play_action_sound("redakt_link_removed")

    def _on_redakt_add_above(self, index: int):
        self.viewmodel.add_redakt_line_above(index)
        self._refresh_redakt_panel()
        self._show_status("Added empty line above", 2000)
        play_action_sound("redakt_line_added")

    def _on_redakt_add_below(self, index: int):
        self.viewmodel.add_redakt_line_below(index)
        self._refresh_redakt_panel()
        self._show_status("Added empty line below", 2000)
        play_action_sound("redakt_line_added")

    def _on_redakt_line_edit(self, index: int, current_text: str):
        text, ok = QInputDialog.getText(
            self, "Редактировать строку редакта", "Текст строки:",
            text=current_text
        )
        if ok:
            self.viewmodel.edit_redakt_line(index, text)
            self._refresh_redakt_panel()
            self._show_status("Redakt line updated", 2000)
            play_action_sound("redakt_line_edited")

    def _on_redakt_line_delete(self, index: int):
        self.viewmodel.delete_redakt_line(index)
        if not getattr(self, "_redakt_erase_drag", False):
            self._refresh_redakt_panel()
        self._show_status("Redakt line deleted", 2000)
        play_action_sound("redakt_line_deleted")

    def _on_redakt_lines_deleted(self, indices):
        deleted = self.viewmodel.delete_redakt_lines(list(indices or []))
        if not getattr(self, "_redakt_erase_drag", False):
            self._refresh_redakt_panel()
        if deleted:
            self._show_status(f"Redakt lines deleted: {deleted}", 2500)
            play_action_sound("redakt_line_deleted")

    def _on_redakt_line_mark_passed(self, index: int):
        """Пометить строку редакта красным (бинд + ЛКМ, одна или при проводке)."""
        self.viewmodel.mark_redakt_line_passed(index)
        if not getattr(self, "_redakt_erase_drag", False):
            self._refresh_redakt_panel()
            self._show_status("Line marked as passed", 2000)
            play_action_sound("redakt_line_updated")

    def _on_redakt_line_unmark_passed(self, index: int):
        """Снять красную пометку со строки редакта (контекстное меню)."""
        self.viewmodel.set_redakt_line_passed(index, False)
        self._refresh_redakt_panel()
        self._show_status("Line mark removed", 2000)
        play_action_sound("redakt_line_updated")

    def _on_redakt_lines_unmarked(self, indices):
        updated = self.viewmodel.set_redakt_lines_passed(list(indices or []), False)
        self._refresh_redakt_panel()
        if updated:
            self._show_status(f"Line marks removed: {updated}", 2500)
            play_action_sound("redakt_line_updated")

    def _on_redakt_erase_drag_started(self):
        self._redakt_erase_drag = True

    def _on_redakt_erase_drag_ended(self):
        self._redakt_erase_drag = False
        self._refresh_redakt_panel()
        self._show_status("Selected lines marked as passed", 2500)
        play_action_sound("redakt_line_updated")

    def _on_redakt_merge_selected(self, indices):
        merged = self.viewmodel.merge_redakt_lines(list(indices or []))
        if not merged:
            return
        self._refresh_redakt_panel()
        self._show_status("Selected lines merged", 2500)
        play_action_sound("redakt_merge_done")

    def _on_redakt_backspace(self, indices):
        links_removed, lines_deleted = self.viewmodel.handle_redakt_backspace(list(indices or []))
        self._refresh_redakt_panel()
        if links_removed or lines_deleted:
            parts = []
            if links_removed:
                parts.append(f"links removed: {links_removed}")
            if lines_deleted:
                parts.append(f"lines deleted: {lines_deleted}")
            self._show_status("Backspace: " + ", ".join(parts), 3000)
            play_action_sound("redakt_backspace_done")

    def _on_redakt_line_clicked(self, redakt_index: int):
        """Клик по строке редакта — связать с выбранным баблом (если выбран)"""
        sel = getattr(self.canvas, "selected_bubble", None)
        if sel is None:
            return
        data = getattr(sel, "bubble_data", None)
        if data is None:
            return
        bid = getattr(data, "id", None)
        if bid is None:
            return
        # Убедиться, что новосозданный бабл попал в репо перед связыванием
        if self.viewmodel.get_bubble_by_id(bid) is None:
            try:
                self.viewmodel.add_bubble(data)
            except Exception as e:
                print(f"[MainWindow] Could not add bubble {bid} to repo before link: {e}")
        # Подробный лог для отладки падений при ручном связывании редакта
        try:
            from utils.debug_log import debug_log as file_debug_log
        except Exception:
            file_debug_log = None
        if file_debug_log is not None:
            try:
                file_debug_log(
                    "MainWindow._on_redakt_line_clicked",
                    f"redakt_index={redakt_index} bubble_id={bid} "
                    f"class={getattr(data, 'class_name', '?')} "
                    f"rect=({getattr(data, 'x', '?')},{getattr(data, 'y', '?')},"
                    f"{getattr(data, 'w', '?')},{getattr(data, 'h', '?')}) "
                    f"text_len={len(str(getattr(data, 'text_content', '') or ''))}"
                )
            except Exception:
                pass
        self.viewmodel.link_redakt_to_bubble(redakt_index, bid)
        self.canvas.clear_current_selection()
        self._refresh_redakt_panel()
        self._show_status("Detection linked to redakt line", 2500)

    def showEvent(self, event):
        """При показе: тёмная полоса заголовка (Windows) в стиле приложения."""
        super().showEvent(event)
        self._update_redakt_overlay_geometry()
        apply_dark_title_bar(self)

    def eventFilter(self, obj, event):
        """При ресайзе контейнера или viewport: оверлей на весь экран/область, панель редакта — по правому краю."""
        if event.type() == QEvent.Type.Resize:
            if obj == self.center_container:
                self._update_redakt_overlay_geometry()
                if self.redakt_panel.isVisible():
                    self._position_redakt_panel()
                self.redakt_overlay.repaint()
            
            elif hasattr(self, 'canvas') and obj == self.canvas.viewport():
                # Если меняется размер viewport (скроллбары появились/исчезли) - обновляем позицию панельки
                self._update_redakt_overlay_geometry()
                if self.redakt_panel.isVisible():
                    self._position_redakt_panel()
                
        return super().eventFilter(obj, event)
    
    def _sync_canvas_to_repo(self) -> list[int]:
        """
        Synchronize current canvas state to repository.
        Returns list of synced bubble IDs.
        """
        updates = []
        bubble_ids = []
        try:
            for item in (getattr(self.canvas, "current_bubbles", None) or []):
                if hasattr(item, "bubble_data") and item.bubble_data:
                    bd = item.bubble_data
                    try:
                        r = item.sceneBoundingRect()
                        d = bd.to_dict()
                        d["x"] = int(r.x())
                        d["y"] = int(r.y())
                        d["w"] = int(r.width())
                        d["h"] = int(r.height())
                        updates.append(d)
                        bubble_ids.append(bd.id)
                    except Exception as e:
                        print(f"[Sync] Skip bubble {bd.id}: {e}")
            
            if updates:
                self.viewmodel.sync_from_collected_data(updates)
                print(f"[MainWindow] Synced {len(updates)} bubbles from canvas")
                try:
                    from utils.debug_log import debug_log
                    preview_ids = bubble_ids[:10]
                    debug_log(
                        "MainWindow._sync_canvas_to_repo",
                        f"synced_count={len(updates)} ids_sample={preview_ids}"
                    )
                except Exception:
                    pass
                
        except Exception as e:
            print(f"[MainWindow] Sync error: {e}")
            
        return bubble_ids

    def _on_export_requested(self):
        """Запрос экспорта в Photoshop"""
        print("[MainWindow] Export requested")
        
        # Sync and get IDs
        bubble_ids = self._sync_canvas_to_repo()
        self.canvas.suspend_tiles("Export")
        
        # Запуск процесса экспорта
        # Pass IDs explicitly to ensure we export exactly what we see
        self.viewmodel.start_export(bubble_ids=bubble_ids)

    def _on_form_text_requested(self):
        """Формовка текста под баблы: форма по классу, шейпинг + layout. Подробный дебаг в .cursor/debug.log"""
        bubbles = getattr(self.canvas, "current_bubbles", None) or []
        if not bubbles:
            show_notification(self, "Info", "No bubbles to form text for", LEVEL_INFO)
            return
        if self._form_text_worker is not None and self._form_text_worker.isRunning():
            self._show_status("Form Text is already running", 2500)
            return
        preset_name = self.top_controls.combo_presets.currentText() or "Default"
        try:
            self.canvas.suspend_tiles("Form Text")
            # Prepare bubbles (reset to original/redakt text) to avoid layering
            self.viewmodel.prepare_bubbles_for_forming(list(bubbles))

            # Form Text uses the same local exact-mask contract as export.
            # The profile storage is scoped to the PSD folder when present, so
            # it cannot accidentally reuse calibration from a different source.
            document_size = None
            tile_manager = getattr(self.canvas, "tile_manager", None)
            if tile_manager is not None:
                document_size = (int(tile_manager.width), int(tile_manager.height))
            elif getattr(self.canvas, "image_item", None) is not None:
                rect = self.canvas.image_item.boundingRect()
                document_size = (int(rect.width()), int(rect.height()))

            folder_service = getattr(self.viewmodel, "_psd_folder_service", None)
            folder_path = getattr(folder_service, "folder_path", None) if folder_service else None
            from application.services.exact_text_collision_service import collision_storage_root
            if folder_path:
                collision_root = collision_storage_root(folder_path)
            else:
                image_path = getattr(self.canvas, "current_image_path", None)
                collision_root = collision_storage_root(Path(image_path).resolve().parent) if image_path else None

            self._form_text_worker = FormTextWorker(
                [item.bubble_data for item in bubbles if hasattr(item, "bubble_data")],
                self.preset_manager,
                preset_name,
                dpi=72.0,
                document_size=document_size,
                collision_root=collision_root,
            )
            self.top_controls.btn_form_text.setEnabled(False)
            self._show_status("Form Text: shaping and layout...", 0)
            self._form_text_worker.progress.connect(lambda message: self._show_status(message, 0))
            self._form_text_worker.finished.connect(self._on_form_text_finished)
            self._form_text_worker.error.connect(self._on_form_text_error)
            self._form_text_worker.start()
        except Exception as e:
            self.top_controls.btn_form_text.setEnabled(True)
            self._form_text_worker = None
            self._show_status("Form Text failed", 3000)
            show_notification(self, "Form Text Error", str(e), LEVEL_WARNING)

    def _on_form_text_finished(self, processed: int, bubbles: object, debug_lines: object):
        total = len(bubbles or [])
        self.canvas.resume_tiles()
        self.top_controls.btn_form_text.setEnabled(True)
        self._form_text_worker = None
        self.viewmodel.apply_formed_bubbles(list(bubbles or []))
        self.canvas.update()
        self._show_status(
            f"Form Text: {processed}/{total} bubbles processed. Debug: .cursor/debug.log",
            8000,
        )
        show_notification(
            self,
            "Form Text",
            f"Processed {processed} of {total} bubbles. Detailed log: .cursor/debug.log",
            LEVEL_INFO,
        )
        play_action_sound("form_text_done")

    def _on_form_text_error(self, error_msg: str):
        self.canvas.resume_tiles()
        self.top_controls.btn_form_text.setEnabled(True)
        self._form_text_worker = None
        self._show_status("Form Text failed", 3000)
        show_notification(self, "Form Text Error", error_msg, LEVEL_WARNING)
        play_action_sound("form_text_failed")

    def _on_center_text_requested(self):
        """Auto-center bubbles based on collision."""
        bubbles = getattr(self.canvas, "current_bubbles", None) or []
        if not bubbles:
            show_notification(self, "Info", "No bubbles to center", LEVEL_INFO)
            return
            
        preset = self.top_controls.combo_presets.currentText() or "Default"
        self._show_status("Calculating centering...")
        try:
            count = calculate_auto_centering(list(bubbles), self.preset_manager, preset, 72.0)
            self._show_status(f"Centered {count} bubbles.", 3000)
            show_notification(self, "Center Text", f"Calculated centering for {count} bubbles. Ready for export.", LEVEL_INFO)
            play_action_sound("center_text_done")
            # Should update canvas? The logic changes internal BubbleData, but not visual rect on canvas (because we only override export coords)
            # However, user might expect visual feedback.
            # But currently `auto_centered_coords` is only used in JSX export as per requirement "Priority data for export".
            # The canvas uses `x,y,w,h`. We are NOT updating those, we are storing OVERRIDES.
            # So visual update might not be needed unless we want to visualize the tight bounds.
        except Exception as e:
            self._show_status("Center Text failed")
            show_notification(self, "Error", f"Center Text failed: {e}", LEVEL_WARNING)
    
    def _on_language_changed(self, language: str):
        """Смена языка OCR (инициирует асинхронную смену)"""
        from PyQt6.QtCore import QCoreApplication
        
        # Map display name to language code
        lang_code = self.ocr_langs.get(language, language)
        print(f"[MainWindow] OCR language changed: {language} -> {lang_code}")
        
        # Показать loading indicator
        self._show_status("Changing OCR language (this may take a few seconds)...")
        
        # Принудительно обработать события UI перед запуском worker
        QCoreApplication.processEvents()
        
        # Запустить смену языка (асинхронно)
        self.viewmodel.set_ocr_language(lang_code)
        
        # Снова обработать события UI
        QCoreApplication.processEvents()
    
    def _on_language_change_complete(self, lang_code: str):
        """Смена языка завершена"""
        self._show_status(f"Language changed to {lang_code}")
        play_action_sound("language_changed")
        print(f"[MainWindow] ✓ Language change complete: {lang_code}")
    
    def _on_preset_changed(self, preset: str):
        """Смена пресета стилей"""
        print(f"[MainWindow] Preset changed: {preset}")
        # Save preset to settings (applied during export)
        self.settings.setValue("preset_style", preset)
        self._show_status(f"Preset: {preset}")

    def _on_open_preset_editor(self):
        """Открыть редактор пресетов (все параметры для экспорта в Photoshop)."""
        from UI.dialogs import PresetEditorDialog
        dlg = PresetEditorDialog(self.preset_manager, self)
        dlg.presets_saved.connect(self.top_controls.refresh_preset_list)
        dlg.exec()
    
    
    def _on_tab_activated(self, doc_id: int):
        """Tab clicked - activate document in Photoshop."""
        print(f"[MainWindow] Tab clicked: doc_id={doc_id}")
        self.viewmodel.activate_document(doc_id)
        
    def _on_documents_changed(self, documents: list):
        """Update tabs when document list changes."""
        active_id = self.viewmodel.active_document_id
        self.tab_bar.update_documents(documents, active_id)
        
    def _on_active_document_changed(self, doc_id_str: str):
        """Update active tab when active document changes."""
        try:
            doc_id = int(doc_id_str) if doc_id_str else None
            self.tab_bar.update_documents(self.viewmodel.ps_documents, doc_id)
            
            # Update status bar with file name

                
        except ValueError:
             pass
    
    # ========================================
    # VIEWMODEL CALLBACKS
    # ========================================
    
    def _on_scan_started(self):
        """ViewModel уведомил о начале сканирования"""
        if hasattr(self.canvas, "clear_deleted_bubble_tombstones"):
            self.canvas.clear_deleted_bubble_tombstones()
        self.top_controls.set_scan_enabled(False)
        self.top_controls.set_scan_folder_enabled(False)
        self._scan_pulse.start()
        self._show_status("Scanning...")

    def _on_scan_finished(self, bubbles):
        """ViewModel уведомил о завершении сканирования"""
        self._scan_pulse.stop()
        self.top_controls.set_scan_enabled(True)
        self.top_controls.set_scan_folder_enabled(True)
        self.top_controls.set_build_mask_enabled(True)
        self._show_status(f"Scan complete: {len(bubbles)} bubbles found")

        # Обновить canvas с изображением и bubbles
        image_path = self.viewmodel._current_image_path
        if self.viewmodel.app_mode == AppMode.PSD_FOLDER:
            # В PSD Folder Mode не перезагружаем изображение — оно уже загружено.
            # Используем хирургическое обновление (sync_bubbles) через set_bubbles.
            self.canvas.set_bubbles(bubbles)
        else:
            self.canvas.set_bubbles(bubbles, image_path)
            self._update_ps_status()

        self._update_info_label()
        play_action_sound("scan_done")

    def _on_export_finished(self, count: int):
        """Экспорт в PS завершён — звуковая обратная связь"""
        self.canvas.resume_tiles()
        self._show_status(f"Export complete: {count} bubbles", 5000)
        play_action_sound("export_done")

    def _on_bubbles_changed(self, bubbles):
        """ViewModel уведомил об изменении bubbles (OCR удалил недействительные и т.п.)"""
        if bubbles is None:
            return

        # Логируем вход в обработчик изменения баблов, чтобы отследить возможные падения
        file_debug_log = None
        try:
            from utils.debug_log import debug_log as file_debug_log
        except Exception:
            pass
        if file_debug_log is not None:
            try:
                file_debug_log(
                    "MainWindow._on_bubbles_changed",
                    f"entry count={len(bubbles)} mode={self.viewmodel.app_mode.name}"
                )
            except Exception:
                pass

        if self.viewmodel.app_mode == AppMode.PSD_FOLDER:
            # В PSD Folder режиме объединённый PNG огромный — перезагружать его при каждом
            # изменении баблов (например, привязка строки редакта) нельзя: scene.clear()
            # занимает секунды, сбрасывает selected_bubble и сбивает пользователя.
            prev_selected_id = (
                self.canvas.selected_bubble.bubble_data.id
                if getattr(self.canvas, 'selected_bubble', None) and hasattr(self.canvas.selected_bubble, 'bubble_data')
                else None
            )
            # ВАЖНО (Fix 0xC0000005): Используем хирургическое обновление вместо clear_bubbles_only.
            self.canvas.set_bubbles(bubbles)
            if self._pending_session_viewport_state:
                self._apply_canvas_viewport_state(self._pending_session_viewport_state, restore_selection=True)
                self._pending_session_viewport_state = None

            # Восстановить выделение после перерисовки
            if prev_selected_id is not None:
                for item in self.canvas.current_bubbles:
                    if hasattr(item, 'bubble_data') and item.bubble_data.id == prev_selected_id:
                        self.canvas.selected_bubble = item
                        # Если инструмент Edit, вернуть режим редактирования с ручками, иначе просто выделение
                        if getattr(self.canvas, 'current_tool', None) == 2: # ToolMode.EDIT = 2
                            item.set_editing(True)
                        item.setSelected(True)
                        break
        else:
            image_path = self.viewmodel._current_image_path
            if image_path:
                if getattr(self.canvas, "current_image_path", None) == image_path and self.canvas.image_item is not None:
                    self.canvas.set_bubbles(bubbles)
                else:
                    self.canvas.set_bubbles(bubbles, image_path)

        if file_debug_log is not None:
            try:
                file_debug_log(
                    "MainWindow._on_bubbles_changed",
                    f"exit count={len(bubbles)} mode={self.viewmodel.app_mode.name}"
                )
            except Exception:
                pass
        self._update_info_label()
    
    def _on_scan_error(self, error_msg: str):
        """ViewModel уведомил об ошибке сканирования"""
        self._scan_pulse.stop()
        self.top_controls.set_scan_enabled(True)
        self.top_controls.set_build_mask_enabled(True)
        self._show_status(f"Scan error: {error_msg}")
    
    def _on_error_occurred(self, error_msg: str):
        """ViewModel уведомил об общей ошибке"""
        self.canvas.resume_tiles()
        self._show_status(error_msg, 5000)
        show_notification(self, "Error", error_msg, LEVEL_WARNING)
    
    def _update_ps_status(self):
        """Обновить информационную метку после сканирования в PS-режиме."""
        self._update_info_label()

    def _update_info_label(self):
        """
        Обновить постоянный виджет статуса (справа снизу):
          <кол-во детекций> detections  |  <W>×<H> px
        Вызывается после загрузки изображения, скана и изменения баблов.
        """
        try:
            # Кол-во баблов из репозитория
            bubble_count = self.viewmodel.bubble_count

            # Размер текущего изображения
            img_path = getattr(self.viewmodel, "_current_image_path", None)
            size_str = ""
            if img_path:
                # Размер уже известен канвасу без повторного открытия файла
                scene_rect = self.canvas.scene.sceneRect()
                if scene_rect.width() > 0 and scene_rect.height() > 0:
                    w = int(scene_rect.width())
                    h = int(scene_rect.height())
                    size_str = f"{w:,} × {h:,} px".replace(",", " ")

            # Собрать строку
            parts = []
            if bubble_count > 0 or img_path:
                parts.append(
                    f"{bubble_count} {'detection' if bubble_count == 1 else 'detections'}"
                )
            if size_str:
                parts.append(size_str)

            self._info_label.setText("  |  ".join(parts) if parts else "")
        except Exception as e:
            print(f"[MainWindow] _update_info_label error: {e}")

    
    def _show_status(self, message: str, timeout: int = 3000):
        """Показать сообщение в статус баре"""
        self.statusBar().showMessage(message, timeout)
