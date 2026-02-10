# -*- coding: utf-8 -*-
"""
MainWindow (REFACTORED) - Тонкий UI слой с DI
Применены принципы: SOLID, DRY, Clean Architecture, MVVM

Ответственность: ТОЛЬКО UI координация
- Создание layout
- Подключение signals/slots
- Делегирование логики в ViewModel
"""

from PyQt6.QtWidgets import QMainWindow, QWidget, QHBoxLayout, QVBoxLayout, QInputDialog
from PyQt6.QtCore import QSettings, QEvent, Qt

# UI Components (SRP)
from UI.components import ToolbarWidget, TopControlsWidget, StatusBarWidget
from UI.components.redakt_panel_widget import RedaktPanelWidget, TAB_STRIP_WIDTH, PANEL_CONTENT_WIDTH
from UI.components.redakt_connector_overlay import RedaktConnectorOverlay
from UI.workers import StyleDetectionWorker
from UI.canvas import EditorCanvas
from UI.viewmodels import MainViewModel

# Application Services (через DI)
from core.di_container import get_container
from application.services import DetectionService, OCRService, ExportService
from application.services.text_form_service import run_form_for_bubbles, calculate_auto_centering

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
        self._connect_signals()
        # Paste Redakt (AI и vector) доступны только при загруженном редакте; vector — только если установлен sentence-transformers
        self.top_controls.btn_paste_redakt.setEnabled(self.viewmodel.has_redakt())
        self._update_paste_redakt_vector_button()
        # Первичная синхронизация страницы и статуса Photoshop
        self._sync_ps_page_from_bridge()
        
        print("[MainWindow] ✓ Initialized (Refactored with DI)")
    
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
            repository = self.container.resolve(IBubbleRepository)
            
            # Создать ViewModel
            self.viewmodel = MainViewModel(
                detection_service=detection_service,
                ocr_service=ocr_service,
                export_service=export_service,
                repository=repository,
                settings=self.settings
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
        
        # Photoshop Dark Mode theme (QSS + tooltips)
        apply_photoshop_dark_theme(self)
    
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
        container_layout = QHBoxLayout(self.center_container)
        container_layout.setContentsMargins(0, 0, 0, 0)
        container_layout.setSpacing(0)
        container_layout.addWidget(center_widget)
        # Панель редакта: не в layout, выдвигается из правого края (Photoshop-like)
        self.redakt_panel = RedaktPanelWidget(self.center_container)
        self.redakt_panel.setVisible(False)
        self.redakt_panel.panel_width_changed.connect(self._on_redakt_panel_width_changed)
        self.redakt_overlay = RedaktConnectorOverlay(
            self.center_container, self.redakt_panel, self.canvas
        )
        self.redakt_overlay.setStyleSheet("background: transparent;")
        self.redakt_panel.scroll.verticalScrollBar().valueChanged.connect(self.redakt_overlay.update)
        main_layout.addWidget(self.center_container)
        
        # === 3. STATUS BAR ===
        self.status_bar_widget = StatusBarWidget(self)
        self.statusBar().addPermanentWidget(self.status_bar_widget)
    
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
        self.top_controls.paste_redakt_requested.connect(self._on_paste_redakt)
        self.top_controls.paste_redakt_vector_requested.connect(self._on_paste_redakt_vector)
        self.top_controls.clear_redakt_requested.connect(self._on_clear_redakt)
        self.redakt_overlay.link_removed.connect(self._on_redakt_link_removed)
        self.redakt_panel.line_clicked.connect(self._on_redakt_line_clicked)
        self.redakt_panel.line_link_remove_requested.connect(
            lambda redakt_index, bubble_id: self._on_redakt_link_removed(bubble_id, redakt_index)
        )
        self.redakt_panel.line_add_above_requested.connect(self._on_redakt_add_above)
        self.redakt_panel.line_add_below_requested.connect(self._on_redakt_add_below)
        self.redakt_panel.line_edit_requested.connect(self._on_redakt_line_edit)
        self.redakt_panel.line_delete_requested.connect(self._on_redakt_line_delete)
        self.redakt_panel.line_unmark_passed_requested.connect(self._on_redakt_line_unmark_passed)
        self.redakt_panel.line_mark_passed_requested.connect(self._on_redakt_line_mark_passed)
        self.redakt_panel.erase_drag_started.connect(self._on_redakt_erase_drag_started)
        self.redakt_panel.erase_drag_ended.connect(self._on_redakt_erase_drag_ended)
        self.top_controls.export_requested.connect(self._on_export_requested)
        self.top_controls.form_text_requested.connect(self._on_form_text_requested)
        self.top_controls.center_text_requested.connect(self._on_center_text_requested)
        self.top_controls.language_changed.connect(self._on_language_changed)
        self.top_controls.preset_changed.connect(self._on_preset_changed)
        self.toolbar.open_preset_editor_requested.connect(self._on_open_preset_editor)
        self.top_controls.page_prev_requested.connect(self._on_page_prev)
        self.top_controls.page_next_requested.connect(self._on_page_next)
        self.top_controls.detect_styles_requested.connect(self._on_detect_styles_requested)
        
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

        self._apply_redakt_erase_modifier()
    
    # ========================================
    # SLOT HANDLERS (делегируют в ViewModel)
    # ========================================
    
    def _on_tool_changed(self, tool_mode):
        """Смена инструмента"""
        self.canvas.set_tool(tool_mode)
    
    def _on_undo(self):
        """Undo действие"""
        if hasattr(self.canvas, 'undo_action'):
            self.canvas.undo_action.trigger()
    
    def _on_redo(self):
        """Redo действие"""
        if hasattr(self.canvas, 'redo_action'):
            self.canvas.redo_action.trigger()
    
    def _on_scan_requested(self):
        """Запрос сканирования. Синхронизируем текущую страницу и документ с Photoshop (если пользователь сам перелистнул)."""
        print("[MainWindow] Scan requested")
        self._sync_ps_page_from_bridge()  # Синхронизация: на какой странице мы и название документа
        self.viewmodel.start_scan()
    
    def _open_style_calibration(self):
        """Открыть диалог калибровки стилей."""
        dlg = StyleCalibrationDialog(self._style_detector_config, parent=self)
        dlg.exec()
        dlg.deleteLater()

    def _open_settings(self):
        """Открыть диалог настроек приложения."""
        dlg = SettingsDialog(self._app_settings, parent=self)
        dlg.settings_changed.connect(self._on_settings_changed)
        dlg.open_style_calibration_requested.connect(self._open_style_calibration_from_settings)
        dlg.open_redakt_filters_requested.connect(self._open_redakt_filters)
        dlg.exec()
        dlg.deleteLater()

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

    def _apply_redakt_erase_modifier(self):
        """Применить комбинацию клавиш для удаления строк редакта (любая комбинация + ПКМ)."""
        seq_str = getattr(self._app_settings, "redakt_erase_modifier", "Shift") or "Shift"
        if hasattr(self, "redakt_panel") and self.redakt_panel:
            self.redakt_panel.set_erase_modifier(seq_str)

    def _on_detect_styles_requested(self):
        """Запрос анализа стилей (YOLO-seg) — запуск в фоне."""
        if not self.canvas.current_bubbles:
            show_notification(self, "Info", "No bubbles to analyze", LEVEL_INFO)
            return

        img_path = self.canvas.current_image_path
        if not img_path or not __import__('os').path.exists(img_path):
            show_notification(self, "Error", "No image loaded", LEVEL_WARNING)
            return

        self.top_controls.set_styles_enabled(False)
        self.statusBar().showMessage("Analyzing styles (YOLO-seg)...", 3000)

        self._style_worker = StyleDetectionWorker(
            img_path,
            list(self.canvas.current_bubbles),
            self._style_detector_config,
        )
        self._style_worker.progress.connect(self._on_style_progress)
        self._style_worker.finished.connect(self._on_style_finished)
        self._style_worker.error.connect(self._on_style_error)
        self._style_worker.start()

    def _on_style_progress(self, current: int, total: int):
        self.statusBar().showMessage(f"Style Detection: {current}/{total}...", 1000)

    def _on_style_finished(self, analyzed_count: int):
        self.top_controls.set_styles_enabled(True)
        self.statusBar().showMessage(f"Style Detection: {analyzed_count} bubbles done", 5000)
        self.canvas.update()
        play_action_sound("styles_done")

    def _on_style_error(self, msg: str):
        self.top_controls.set_styles_enabled(True)
        show_notification(self, "Error", f"Style Detection failed: {msg}", LEVEL_WARNING)

    def _on_clean_requested(self):
        """Запрос очистки багов"""
        print("[MainWindow] Clean bugs requested")
        
        if not self.viewmodel.bubbles:
            show_notification(self, "Info", "No bubbles to clean", LEVEL_INFO)
            return
        
        # Clean empty bubbles через ViewModel
        result = self.viewmodel.clean_empty_bubbles()
        
        # Обновить canvas
        self.canvas.set_bubbles(self.viewmodel.bubbles, self.viewmodel._current_image_path)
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
                # Paste Redakt (AI и vector) при загруженном редакте
                self.top_controls.btn_paste_redakt.setEnabled(True)
                self._update_paste_redakt_vector_button()
                # Показать панель редакта (выдвижная шторка из правого края)
                self._position_redakt_panel(TAB_STRIP_WIDTH + PANEL_CONTENT_WIDTH)
                self.redakt_panel.setVisible(True)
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
    
    def _on_paste_redakt(self):
        """Вставка редакта (AI)"""
        print("[MainWindow] Paste redakt requested")
        self.top_controls.btn_paste_redakt.setEnabled(False)
        self.top_controls.btn_paste_redakt_vector.setEnabled(False)
        print("[MainWindow] Paste redakt: calling viewmodel.paste_redakt_smart()")
        self.viewmodel.paste_redakt_smart()
        print("[MainWindow] Paste redakt: viewmodel call returned (worker runs in background)")
    
    def _on_clear_redakt(self):
        """Очистка редакта"""
        print("[MainWindow] Clear redakt requested")
        self.viewmodel.clear_redakt()
        self._hide_redakt_panel()
        # Reset button text and disable Paste Redakt (AI и vector)
        self.top_controls.reset_redakt_button()
        self.top_controls.btn_paste_redakt.setEnabled(False)
        self.top_controls.btn_paste_redakt_vector.setEnabled(False)
    
    def _position_redakt_panel(self, width=None):
        """Позиционировать панель редакта по правому краю (выдвижная шторка)."""
        c = self.center_container
        w = width if width is not None else self.redakt_panel.width()
        self.redakt_panel.setGeometry(c.width() - w, 0, w, c.height())
        self.redakt_panel.raise_()

    def _on_redakt_panel_width_changed(self, new_width: int):
        """Ширина панели изменилась после сворачивания/разворачивания — перепозиционировать."""
        self._position_redakt_panel(new_width)
        if hasattr(self, "redakt_overlay"):
            self.redakt_overlay.update()

    def _hide_redakt_panel(self):
        """Скрыть панель редакта"""
        self.redakt_panel.setVisible(False)
        if hasattr(self, 'redakt_overlay'):
            self.redakt_overlay.update()

    def _refresh_redakt_panel(self):
        """Обновить список строк в панели редакта и оверлей линий"""
        if not self.viewmodel.has_redakt():
            return
        self.redakt_panel.set_redakt_lines(self.viewmodel.get_redakt_lines())
        self.redakt_overlay.update()

    def _on_scan_finished_for_redakt(self, bubbles: list):
        """После скана — пометить использованные строки редакта как «пройденные» и обновить панель."""
        self.viewmodel.mark_redakt_used_as_passed()
        self._refresh_redakt_panel()

    def _update_paste_redakt_vector_button(self):
        """Включить кнопку Paste Redakt (vector) только при загруженном редакте и установленном sentence-transformers."""
        from utils.validation_engine import is_vector_available
        has_redakt = self.viewmodel.has_redakt()
        vector_ok = is_vector_available()
        self.top_controls.btn_paste_redakt_vector.setEnabled(has_redakt and vector_ok)
        if not vector_ok:
            self.top_controls.btn_paste_redakt_vector.setToolTip(
                "Vector matching requires: pip install sentence-transformers"
            )
        else:
            self.top_controls.btn_paste_redakt_vector.setToolTip(
                "Match redakt to bubbles using multilingual vector similarity"
            )

    def _on_redakt_match_done(self):
        """Paste Redakt (AI или vector) завершён — включить кнопки и обновить панель"""
        self.top_controls.btn_paste_redakt.setEnabled(self.viewmodel.has_redakt())
        self._update_paste_redakt_vector_button()
        self._refresh_redakt_panel()
        play_action_sound("paste_redakt_done")

    def _on_paste_redakt_vector(self):
        """Вставка редакта (vector)"""
        self.top_controls.btn_paste_redakt.setEnabled(False)
        self.top_controls.btn_paste_redakt_vector.setEnabled(False)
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
        full_img = cv2.imread(img_path)
        if full_img is None:
            show_notification(self, "Ошибка", "Не удалось загрузить изображение.", LEVEL_WARNING)
            return
        x, y, w, h = int(bubble.x), int(bubble.y), int(bubble.w), int(bubble.h)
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

    def _on_redakt_add_above(self, index: int):
        self.viewmodel.add_redakt_line_above(index)
        self._refresh_redakt_panel()

    def _on_redakt_add_below(self, index: int):
        self.viewmodel.add_redakt_line_below(index)
        self._refresh_redakt_panel()

    def _on_redakt_line_edit(self, index: int, current_text: str):
        text, ok = QInputDialog.getText(
            self, "Редактировать строку редакта", "Текст строки:",
            text=current_text
        )
        if ok:
            self.viewmodel.edit_redakt_line(index, text)
            self._refresh_redakt_panel()

    def _on_redakt_line_delete(self, index: int):
        self.viewmodel.delete_redakt_line(index)
        if not getattr(self, "_redakt_erase_drag", False):
            self._refresh_redakt_panel()

    def _on_redakt_line_mark_passed(self, index: int):
        """Пометить строку редакта красным (бинд + ЛКМ, одна или при проводке)."""
        self.viewmodel.mark_redakt_line_passed(index)
        if not getattr(self, "_redakt_erase_drag", False):
            self._refresh_redakt_panel()

    def _on_redakt_line_unmark_passed(self, index: int):
        """Снять красную пометку со строки редакта (контекстное меню)."""
        self.viewmodel.set_redakt_line_passed(index, False)
        self._refresh_redakt_panel()

    def _on_redakt_erase_drag_started(self):
        self._redakt_erase_drag = True

    def _on_redakt_erase_drag_ended(self):
        self._redakt_erase_drag = False
        self._refresh_redakt_panel()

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
        self.viewmodel.link_redakt_to_bubble(redakt_index, bid)
        self._refresh_redakt_panel()

    def showEvent(self, event):
        """При показе: тёмная полоса заголовка (Windows) в стиле приложения."""
        super().showEvent(event)
        apply_dark_title_bar(self)

    def eventFilter(self, obj, event):
        """При ресайзе контейнера: оверлей на весь экран, панель редакта — по правому краю."""
        if obj == self.center_container and event.type() == QEvent.Type.Resize:
            c = self.center_container
            self.redakt_overlay.setGeometry(0, 0, c.width(), c.height())
            self.redakt_overlay.raise_()
            if self.redakt_panel.isVisible():
                self._position_redakt_panel()
            self.redakt_overlay.update()
        return super().eventFilter(obj, event)
    
    def _on_export_requested(self):
        """Запрос экспорта в Photoshop"""
        print("[MainWindow] Export requested")
        
        # Собираем данные с canvas БЕЗ передачи Qt-объектов в viewmodel (обход краша 0xC0000409)
        try:
            updates = []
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
                    except Exception as e:
                        print(f"[Export] Skip bubble {bd.id}: {e}")
            if updates:
                self.viewmodel.sync_from_collected_data(updates)
                print(f"[MainWindow] Synced {len(updates)} bubbles from canvas")
        except Exception as e:
            print(f"[MainWindow] Sync failed, using repo: {e}")
        
        self.viewmodel.start_export()

    def _on_form_text_requested(self):
        """Формовка текста под баблы: форма по классу, шейпинг + layout. Подробный дебаг в .cursor/debug.log"""
        bubbles = getattr(self.canvas, "current_bubbles", None) or []
        if not bubbles:
            show_notification(self, "Info", "No bubbles to form text for", LEVEL_INFO)
            return
        preset_name = self.top_controls.combo_presets.currentText() or "Default"
        self._show_status("Form Text: shaping and layout...")
        try:
            processed, debug_lines = run_form_for_bubbles(
                list(bubbles),
                self.preset_manager,
                preset_name,
                dpi=72.0,
            )
            self._show_status(f"Form Text: {processed}/{len(bubbles)} bubbles processed. Debug: .cursor/debug.log", 8000)
            show_notification(
                self,
                "Form Text",
                f"Processed {processed} of {len(bubbles)} bubbles. Detailed log: .cursor/debug.log",
                LEVEL_INFO,
            )
        except Exception as e:
            self._show_status("Form Text failed", 3000)
            show_notification(self, "Form Text Error", str(e), LEVEL_WARNING)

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
    
    def _on_page_prev(self):
        """Предыдущая страница"""
        print("[MainWindow] Previous page")
        self.viewmodel.navigate_prev_page()
        # Update page label
        self.top_controls.lbl_ps_page.setText(f"Page {self.viewmodel.current_page}")
        # Очистить canvas при переключении страницы
        self.canvas.clear_canvas()
        # Обновить статус Photoshop файла
        self._update_ps_status()
    
    def _on_page_next(self):
        """Следующая страница"""
        print("[MainWindow] Next page")
        self.viewmodel.navigate_next_page()
        # Update page label
        self.top_controls.lbl_ps_page.setText(f"Page {self.viewmodel.current_page}")
        # Очистить canvas при переключении страницы
        self.canvas.clear_canvas()
        # Обновить статус Photoshop файла
        self._update_ps_status()
    
    # ========================================
    # VIEWMODEL CALLBACKS
    # ========================================
    
    def _on_scan_started(self):
        """ViewModel уведомил о начале сканирования"""
        self.top_controls.set_scan_enabled(False)
        self._scan_pulse.start()
        self._show_status("Scanning...")
    
    def _on_scan_finished(self, bubbles):
        """ViewModel уведомил о завершении сканирования"""
        self._scan_pulse.stop()
        self.top_controls.set_scan_enabled(True)
        self._show_status(f"Scan complete: {len(bubbles)} bubbles found")
        
        # Обновить canvas с изображением и bubbles
        image_path = self.viewmodel._current_image_path
        self.canvas.set_bubbles(bubbles, image_path)
        
        # Обновить статус Photoshop файла
        self._update_ps_status()
        play_action_sound("scan_done")

    def _on_export_finished(self, count: int):
        """Экспорт в PS завершён — звуковая обратная связь"""
        play_action_sound("export_done")

    def _on_bubbles_changed(self, bubbles):
        """ViewModel уведомил об изменении bubbles (OCR удалил недействительные и т.п.)"""
        image_path = self.viewmodel._current_image_path
        if image_path and bubbles is not None:
            self.canvas.set_bubbles(bubbles, image_path)
    
    def _on_scan_error(self, error_msg: str):
        """ViewModel уведомил об ошибке сканирования"""
        self._scan_pulse.stop()
        self.top_controls.set_scan_enabled(True)
        self._show_status(f"Scan error: {error_msg}")
    
    def _on_error_occurred(self, error_msg: str):
        """ViewModel уведомил об общей ошибке"""
        show_notification(self, "Error", error_msg, LEVEL_WARNING)
    
    def _update_ps_status(self):
        """Обновить отображение статуса Photoshop"""
        try:
            # Получить Photoshop bridge из DI контейнера
            from core.interfaces import IPhotoshopBridge
            ps_bridge = self.container.resolve(IPhotoshopBridge)
            # StatusBarWidget сам разрулит состояния (подключен / нет файла / ошибка)
            self.status_bar_widget.update_from_ps(ps_bridge)
        except Exception as e:
            # В случае ошибки показываем состояние ошибки
            print(f"[MainWindow] Failed to update PS status: {e}")
            self.status_bar_widget.set_error()

    def _sync_ps_page_from_bridge(self):
        """
        Синхронизирует Label Page N и статусбар с фактическим активным документом Photoshop.
        Вызывается один раз при старте и может вызываться повторно по требованию.
        """
        try:
            from core.interfaces import IPhotoshopBridge
            ps_bridge = self.container.resolve(IPhotoshopBridge)
            if ps_bridge and hasattr(ps_bridge, "get_document_count"):
                doc_count = ps_bridge.get_document_count()
                if doc_count > 0 and hasattr(ps_bridge, "get_active_document_index"):
                    idx = ps_bridge.get_active_document_index() or 1
                    # Обновляем ViewModel и UI
                    self.viewmodel.current_page = idx
                    if hasattr(self.top_controls, "lbl_ps_page"):
                        self.top_controls.lbl_ps_page.setText(f"Page {idx}")
            # Всегда обновляем статусбар
            self._update_ps_status()
        except Exception as e:
            print(f"[MainWindow] Failed to sync PS page from bridge: {e}")
    
    def _show_status(self, message: str, timeout: int = 3000):
        """Показать сообщение в статус баре"""
        self.statusBar().showMessage(message, timeout)
