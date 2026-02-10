# -*- coding: utf-8 -*-
"""
ИСПРАВЛЕННЫЙ main_window.py с правильной логикой разделения функций:

1. SCAN PS         - только сканирует Photoshop и обнаруживает баблы (YOLO)
                     НЕ чистит и НЕ анализирует стили

2. Clean Bugs      - удаляет ПУСТЫЕ баблы (без текста)
                     РЕШАЕТ ВЛОЖЕННЫЕ БАБЛЫ (выбирает нужный вариант)
                     НЕ анализирует стили (это для Detect Styles)

3. Detect Styles   - анализирует СТИЛИ для всех баблов
                     (цвета, обводки, свечение, градиенты)
                     ТОЛЬКО анализ, не чистка

4. Навигация ◀ ▶   - ТОЛЬКО переключает страницу
                     НЕ сканирует автоматически
"""

import sys
import os
import winsound
import cv2
import numpy as np
from PIL import Image

from PyQt6.QtWidgets import (QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
                             QPushButton, QLabel, QFileDialog, QMessageBox,
                             QComboBox, QFrame, QButtonGroup, QMenuBar, QMenu)
from PyQt6.QtCore import Qt, QSize, QSettings
from PyQt6.QtGui import QIcon, QAction

# === ИМПОРТЫ (ARCHIVE: UI_legacy.workers вместо UI.workers) ===
from UI.canvas import EditorCanvas, ToolMode
from UI_legacy.workers import ScanWorker, SmartPasteWorker
from UI.dialogs import NestedValidationDialog, TextCorrectionDialog, ResultDialog, StyleCalibrationDialog

from utils.detector import BubbleDetector
from utils.text_presets import PresetManager
from utils.ocr import OCRHandler
from utils.style_detection import StyleDetector
from utils.yolo_style_detector import YOLOSegmentStyleDetector, YOLOStyleDetectorConfig
from utils.ps_bridge import PhotoshopClient
from utils.conflict_resolver import ConflictResolver
from utils.redakt_manager import RedaktManager
from utils.dataset_utils import get_dataset_saver
# from UI.perplexity_worker import PerplexityWorker  # Удалено
from PyQt6.QtWidgets import QTextEdit, QDialog, QInputDialog


class MainWindow(QMainWindow):
    @property
    def current_image_path(self):
        """Путь к текущему изображению (из canvas)."""
        return getattr(self.canvas, 'current_image_path', None)

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Manhwa Helper AI v0.3")
        self.resize(1400, 900)

        # --- 0. SETTINGS ---
        self.settings = QSettings("ManhwaHelper", "UI")
        
        # --- 1. ЛОГИКА ---
        self.preset_manager = PresetManager()

        # === ДОБАВИТЬ ЭТОТ БЛОК ===
        try:
            self.ps = PhotoshopClient()
            # Проверяем соединение сразу при запуске
            self.ps._verify_connection()
        except Exception as e:
            print(f"[WARNING] PS Bridge init failed: {e}")
            self.ps = None
        # ==========================

        self.model_path = os.path.join(os.getcwd(), "manhwa_models", "manhwa_detect_v4_medium.pt")
        self.detector = None

        try:
            print("[INFO] Инициализация OCR движка...")
            self.ocr_handler = OCRHandler(use_gpu=True)
        except Exception as e:
            print(f"[WARNING] Ошибка инициализации OCR: {e}")
            self.ocr_handler = None

        # --- СОСТОЯНИЕ ---
        self.redakt_manager = RedaktManager()
        self.current_ps_page = 1
        self.clean_bugs_executed = False
        self.style_detection_executed = False
        self._style_detector_config = YOLOStyleDetectorConfig()  # Калибровка без перезапуска
        self.yolo_style_detector = None

        # --- 2. GUI LAYOUT ---
        self.central_widget = QWidget()
        self.setCentralWidget(self.central_widget)

        self.main_layout = QHBoxLayout(self.central_widget)
        self.main_layout.setContentsMargins(0, 0, 0, 0)
        self.main_layout.setSpacing(0)

        self.canvas = EditorCanvas()
        self.setup_menu_bar()
        self.setup_left_toolbar()
        self.setup_center_area()

        # Статус бар с постоянным виджетом для имени файла
        self.current_file_label = QLabel("No file")
        self.current_file_label.setStyleSheet("color: #888; padding: 0 10px;")
        self.statusBar().addPermanentWidget(self.current_file_label)
        self.statusBar().showMessage("Ready")

    def update_current_file_display(self):
        """Обновляет отображение текущего файла Photoshop в статус баре"""
        try:
            if self.ps and self.ps.app:
                doc_count = len(self.ps.app.documents)
                if doc_count > 0:
                    # Получаем имя активного документа
                    doc_name = self.ps.app.activeDocument.name
                    self.current_file_label.setText(f"📄 PS: {doc_name}")
                    self.current_file_label.setStyleSheet("color: #4CAF50; padding: 0 10px; font-weight: bold;")
                else:
                    self.current_file_label.setText("No file in PS")
                    self.current_file_label.setStyleSheet("color: #888; padding: 0 10px;")
            else:
                self.current_file_label.setText("PS not connected")
                self.current_file_label.setStyleSheet("color: #888; padding: 0 10px;")
        except Exception as e:
            self.current_file_label.setText("PS error")
            self.current_file_label.setStyleSheet("color: #f44336; padding: 0 10px;")
            print(f"[Main] Failed to get PS file name: {e}")
    
    def play_notification(self, success=True):
        """Проигрывает звук Windows"""
        try:
            flag = winsound.MB_OK if success else winsound.MB_ICONHAND
            winsound.MessageBeep(flag)
        except:
            pass

    def setup_menu_bar(self):
        """Меню: Debug -> Style Calibration (калибровка без перезапуска)."""
        menu_bar = QMenuBar(self)
        self.setMenuBar(menu_bar)
        debug_menu = menu_bar.addMenu("Debug")
        act_calibration = QAction("Style Calibration (YOLO-seg)...", self)
        act_calibration.setShortcut("Ctrl+Shift+C")
        act_calibration.triggered.connect(self._open_style_calibration)
        debug_menu.addAction(act_calibration)

    def _open_style_calibration(self):
        """Открыть диалог калибровки стилей."""
        dlg = StyleCalibrationDialog(self._style_detector_config, parent=self)
        dlg.exec()
        dlg.deleteLater()

    def setup_left_toolbar(self):
        """Создает узкую вертикальную полосу инструментов слева"""
        toolbar_container = QFrame()
        toolbar_container.setFixedWidth(50)
        toolbar_container.setStyleSheet("""
            QFrame {
                background-color: #2b2b2b;
                border-right: 1px solid #3d3d3d;
            }
            QPushButton {
                background-color: transparent;
                border: none;
                border-radius: 5px;
                color: #b0b0b0;
                font-size: 20px;
                padding: 5px;
                margin: 2px 5px;
            }
            QPushButton:checked {
                background-color: #404040;
                color: #ffffff;
                border: 1px solid #555;
            }
            QPushButton:hover {
                background-color: #353535;
            }
        """)

        layout = QVBoxLayout(toolbar_container)
        layout.setContentsMargins(0, 10, 0, 0)
        layout.setSpacing(10)
        layout.setAlignment(Qt.AlignmentFlag.AlignTop)

        self.tools_group = QButtonGroup(self)
        self.tools_group.setExclusive(True)

        # Hand / View
        btn_view = QPushButton("✋")
        btn_view.setToolTip("View Mode (Hand) - Space")
        btn_view.setCheckable(True)
        btn_view.clicked.connect(lambda: self.canvas.set_tool(ToolMode.VIEW))
        layout.addWidget(btn_view)
        self.tools_group.addButton(btn_view)

        # Select / Edit
        btn_edit = QPushButton("↖️")
        btn_edit.setToolTip("Edit Mode (Select) - V")
        btn_edit.setCheckable(True)
        btn_edit.setChecked(True)
        btn_edit.clicked.connect(lambda: self.canvas.set_tool(ToolMode.EDIT))
        layout.addWidget(btn_edit)
        self.tools_group.addButton(btn_edit)

        # Create Box
        btn_create = QPushButton("➕")
        btn_create.setToolTip("Create Bubble (Box) - R")
        btn_create.setCheckable(True)
        btn_create.clicked.connect(lambda: self.canvas.set_tool(ToolMode.CREATE))
        layout.addWidget(btn_create)
        self.tools_group.addButton(btn_create)

        # Sniper
        btn_sniper = QPushButton("🎯")
        btn_sniper.setToolTip("Sniper Mode (Save Crop for Training)")
        btn_sniper.setCheckable(True)
        btn_sniper.clicked.connect(lambda: self.canvas.set_tool(ToolMode.SNIPER))
        layout.addWidget(btn_sniper)
        self.tools_group.addButton(btn_sniper)

        # Разделитель
        line = QFrame()
        # Разделитель удален вместе с Auto Style кнопкой

        # Undo / Redo
        btn_undo = QPushButton("↩️")
        btn_undo.setToolTip("Undo (Ctrl+Z)")
        if hasattr(self.canvas, 'undo_action'):
            btn_undo.clicked.connect(self.canvas.undo_action.trigger)
        layout.addWidget(btn_undo)

        btn_redo = QPushButton("↪️")
        btn_redo.setToolTip("Redo (Ctrl+Shift+Z)")
        if hasattr(self.canvas, 'redo_action'):
            btn_redo.clicked.connect(self.canvas.redo_action.trigger)
        layout.addWidget(btn_redo)

        self.main_layout.addWidget(toolbar_container)

    def setup_center_area(self):
        """Центральная зона: Верхнее меню + Канвас"""
        center_widget = QWidget()
        center_layout = QVBoxLayout(center_widget)
        center_layout.setContentsMargins(0, 0, 0, 0)
        center_layout.setSpacing(0)

        # === TOP BAR ===
        top_controls = QWidget()
        top_controls.setStyleSheet("background-color: #2b2b2b; border-bottom: 1px solid #3d3d3d;")
        top_layout = QHBoxLayout(top_controls)
        top_layout.setContentsMargins(10, 5, 10, 5)

        # 1. Load
        self.btn_load = QPushButton("📂 Load Img")
        self.btn_load.clicked.connect(self.load_image_dialog)
        self.style_button(self.btn_load)
        top_layout.addWidget(self.btn_load)

        self.add_separator(top_layout)

        # === НАВИГАЦИЯ ПО PHOTOSHOP (БЕЗ АВТОСКАНИРОВАНИЯ) ===
        self.btn_ps_prev = QPushButton("◀")
        self.btn_ps_prev.setToolTip("Previous PS page (only navigate, no scan)")
        self.btn_ps_prev.setMaximumWidth(40)
        self.btn_ps_prev.clicked.connect(self.navigate_ps_prev)
        self.style_button(self.btn_ps_prev)
        top_layout.addWidget(self.btn_ps_prev)

        self.btn_ps_next = QPushButton("▶")
        self.btn_ps_next.setToolTip("Next PS page (only navigate, no scan)")
        self.btn_ps_next.setMaximumWidth(40)
        self.btn_ps_next.clicked.connect(self.navigate_ps_next)
        self.style_button(self.btn_ps_next)
        top_layout.addWidget(self.btn_ps_next)

        self.lbl_ps_page = QLabel("Page 1")
        self.lbl_ps_page.setStyleSheet("color: #ccc; padding: 0 10px;")
        top_layout.addWidget(self.lbl_ps_page)

        self.add_separator(top_layout)

        # 2. SCAN PS (ТОЛЬКО СКАНИРОВАНИЕ + YOLO, БЕЗ ЧИСТКИ И БЕЗ АНАЛИЗА СТИЛЕЙ)
        self.btn_scan = QPushButton("👁️ SCAN PS")
        self.btn_scan.setToolTip("Photoshop screenshot + YOLO detection ONLY\n(No cleaning, no style analysis)")
        self.btn_scan.clicked.connect(self.start_scan)
        self.style_button(self.btn_scan, primary=True)
        top_layout.addWidget(self.btn_scan)

        self.add_separator(top_layout)

        # 3. Clean Bugs (УДАЛЕНИЕ ПУСТЫХ И РЕШЕНИЕ ВЛОЖЕННОСТИ)
        self.btn_clean = QPushButton("🧹 Clean Bugs")
        self.btn_clean.setToolTip("Remove empty bubbles & resolve nested conflicts\n(NO style analysis)")
        self.btn_clean.clicked.connect(self.start_clean_bugs)
        self.style_button(self.btn_clean)
        self.btn_clean.setStyleSheet(
            self.btn_clean.styleSheet() + "QPushButton { color: #ffd700; border: 1px solid #776e00; }")
        top_layout.addWidget(self.btn_clean)

        # 3b. Detect Styles (YOLO-seg manhwa_segment_v1_large.pt)
        self.btn_styles = QPushButton("🎨 Detect Styles")
        self.btn_styles.setToolTip("YOLO-seg: text/outline/glow (manhwa_segment_v1_large.pt)")
        self.btn_styles.clicked.connect(self.start_style_detection)
        self.style_button(self.btn_styles)
        self.btn_styles.setStyleSheet(
            self.btn_styles.styleSheet() + "QPushButton { color: #bb88ff; border: 1px solid #6644aa; }")
        top_layout.addWidget(self.btn_styles)

        # 4. Load Redakt
        self.btn_redakt = QPushButton("📝 Load Redakt")
        self.btn_redakt.setToolTip("Load translation text with validation")
        self.btn_redakt.clicked.connect(self.load_redakt_dialog)
        self.style_button(self.btn_redakt)
        top_layout.addWidget(self.btn_redakt)

        # 5. Validate & Paste
        self.btn_paste_redakt = QPushButton("🧩 Paste Redakt (AI)")
        self.btn_paste_redakt.setToolTip("Match redakt lines to bubbles using LLM")
        self.btn_paste_redakt.clicked.connect(self.start_smart_paste)
        self.style_button(self.btn_paste_redakt)
        self.btn_paste_redakt.setStyleSheet(
            self.btn_paste_redakt.styleSheet() + "QPushButton { color: #00ffcc; border: 1px solid #007766; }")
        top_layout.addWidget(self.btn_paste_redakt)

        # Perplexity кнопка удалена

        # === УДАЛЕНИЕ РЕДАКТА ===
        self.btn_clear_redakt = QPushButton("❌ Clear")
        self.btn_clear_redakt.setToolTip("Clear redakt from memory")
        self.btn_clear_redakt.setMinimumWidth(90)  # Увеличена ширина
        self.btn_clear_redakt.clicked.connect(self.clear_redakt_memory)
        self.style_button(self.btn_clear_redakt)
        top_layout.addWidget(self.btn_clear_redakt)

        self.add_separator(top_layout)

        # 6. OCR Язык
        lbl_lang = QLabel("OCR:", parent=top_controls)
        lbl_lang.setStyleSheet("color: #ccc; font-weight: bold;")
        top_layout.addWidget(lbl_lang)

        self.combo_lang = QComboBox()
        self.ocr_langs = {
            "Korean (Манхва)": "korean",
            "Chinese (Маньхуа)": "ch",
            "English (Комиксы)": "en",
            "Russian (Ру)": "ru",
            "Japan (Манга)": "japan"
        }
        self.combo_lang.addItems(self.ocr_langs.keys())
        
        # Восстанавливаем последний выбор
        last_lang = self.settings.value("ocr_language", "Korean (Манхва)")
        self.combo_lang.setCurrentText(last_lang)
        
        self.combo_lang.setStyleSheet("""
            QComboBox {
                background-color: #404040;
                color: white;
                padding: 4px;
                border: 1px solid #555;
                border-radius: 4px;
                min-width: 120px;
            }
            QComboBox::drop-down { border: none; }
        """)
        self.combo_lang.currentTextChanged.connect(self.on_language_changed)
        top_layout.addWidget(self.combo_lang)

        self.add_separator(top_layout)

        # 7. Presets
        lbl_preset = QLabel("Preset:", parent=top_controls)
        lbl_preset.setStyleSheet("color: #ccc; font-weight: bold;")
        top_layout.addWidget(lbl_preset)

        self.combo_presets = QComboBox()
        if self.preset_manager and hasattr(self.preset_manager, 'presets'):
            self.combo_presets.addItems(list(self.preset_manager.presets.keys()))
        else:
            self.combo_presets.addItem("Default")
        
        # Восстанавливаем последний выбор пресета
        last_preset = self.settings.value("preset_style", "")
        if last_preset and last_preset in self.preset_manager.presets:
            self.combo_presets.setCurrentText(last_preset)
        
        # Сохраняем при изменении
        self.combo_presets.currentTextChanged.connect(lambda text: self.settings.setValue("preset_style", text))
        
        self.combo_presets.setStyleSheet("""
            QComboBox {
                background-color: #404040;
                color: white;
                padding: 4px;
                border: 1px solid #555;
                border-radius: 4px;
                min-width: 150px;
            }
            QComboBox::drop-down { border: none; }
        """)
        top_layout.addWidget(self.combo_presets)

        # 8. EXPORT Button
        self.btn_export = QPushButton("💾 EXPORT TO PS")
        self.btn_export.clicked.connect(self.export_to_photoshop)
        self.btn_export.setStyleSheet("""
            QPushButton { 
                background-color: #2ea043; 
                color: white; 
                border: none;
                border-radius: 4px; 
                padding: 6px 14px; 
                font-weight: bold; 
                font-size: 13px;
            }
            QPushButton:hover { background-color: #3fb950; }
            QPushButton:pressed { background-color: #26853b; }
        """)
        top_layout.addWidget(self.btn_export)

        top_layout.addStretch()

        center_layout.addWidget(top_controls)
        center_layout.addWidget(self.canvas, stretch=1)

        self.main_layout.addWidget(center_widget)

    def add_separator(self, layout):
        line = QFrame()
        line.setFrameShape(QFrame.Shape.VLine)
        line.setStyleSheet("color: #555; background-color: #444;")
        line.setFixedWidth(1)
        line.setFixedHeight(24)
        layout.addWidget(line)

    def style_button(self, btn, primary=False):
        base_style = """
            QPushButton {
                padding: 6px 14px;
                border-radius: 4px;
                font-weight: bold;
                font-size: 13px;
            }
        """
        if primary:
            btn.setStyleSheet(base_style + """
                QPushButton {
                    background-color: #0078d7;
                    color: white;
                    border: none;
                }
                QPushButton:hover { background-color: #1084e3; }
                QPushButton:pressed { background-color: #006cc1; }
            """)
        else:
            btn.setStyleSheet(base_style + """
                QPushButton {
                    background-color: #3a3a3a;
                    color: #e0e0e0;
                    border: 1px solid #555;
                }
                QPushButton:hover { background-color: #454545; }
                QPushButton:pressed { background-color: #2e2e2e; }
            """)

    # --- ЛОГИКА ---

    def on_language_changed(self, text):
        """Смена языка OCR"""
        # Сохраняем выбор
        self.settings.setValue("ocr_language", text)
        
        if self.ocr_handler:
            lang_code = self.ocr_langs[text]
            self.statusBar().showMessage(f"Меняем язык на {text}...", 2000)
            try:
                self.ocr_handler.change_language(lang_code)
                self.statusBar().showMessage(f"Язык изменен на: {text}", 3000)
            except Exception as e:
                QMessageBox.critical(self, "Ошибка", f"Не удалось сменить язык: {e}")

    def load_image_dialog(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open Image", "", "Images (*.png *.jpg *.jpeg *.bmp)")
        if path:
            self.canvas.load_image(path)

    # ===============================================
    # ИСПРАВЛЕННАЯ ЛОГИКА: SCAN PS
    # ===============================================
    # ТОЛЬКО сканирование Photoshop + YOLO детекция
    # БЕЗ Clean Bugs, БЕЗ анализа стилей
    # ===============================================

    def start_scan(self):
        """
        ИСПРАВЛЕННОЕ СКАНИРОВАНИЕ:
        1. Загрузка модели YOLO (если не загружена)
        2. Скриншот из Photoshop
        3. Детекция YOLO
        4. Разрешение конфликтов вложенности
        5. OCR валидация
        """
        print("[Main] start_scan() CALLED", flush=True)

        if not self.detector:
            print("[Main] Initializing Detector...", flush=True)
            if not os.path.exists(self.model_path):
                QMessageBox.critical(self, "Ошибка", f"Файл модели не найден:\n{self.model_path}")
                return
            try:
                self.statusBar().showMessage("Загрузка модели YOLO...", 0)
                self.btn_scan.setEnabled(False)
                self.detector = BubbleDetector(self.model_path)
            except Exception as e:
                self.btn_scan.setEnabled(True)
                print(f"[Main] Detector Init Error: {e}", flush=True)
                QMessageBox.critical(self, "Ошибка модели", f"Сбой загрузки YOLO:\n{e}")
                return

        self.btn_scan.setEnabled(False)
        self.statusBar().showMessage("Сканирование Photoshop...")

        temp_path = os.path.join(os.getcwd(), "temp_scan.png")
        print(f"[Main] Starting ScanWorker with path: {temp_path}", flush=True)

        self.scan_worker = ScanWorker(self.detector, temp_path)
        self.scan_worker.finished.connect(self.on_scan_finished)
        self.scan_worker.error.connect(self.on_scan_error)
        self.scan_worker.start()

    def on_scan_finished(self, image_path, bubbles):
        """
        Завершение сканирования. Исправлена передача image_path для разрешения конфликтов.
        """
        print("[Main] on_scan_finished() STARTED", flush=True)
        try:
            self.btn_scan.setEnabled(True)
            self.play_notification(success=True)

            # 1. Загружаем картинку в Canvas (там теперь тайловая загрузка, все ок)
            print(f"[Main] Loading image to canvas: {image_path}", flush=True)
            self.canvas.load_image(image_path)

            # 2. РАЗРЕШЕНИЕ КОНФЛИКТОВ ВЛОЖЕННОСТИ
            # Передаем ПУТЬ к файлу, а не None и не гигантский массив
            print(f"[Main] Resolving conflicts...", flush=True)
            resolver = ConflictResolver()
            validated_bubbles = resolver.resolve(bubbles, image_path, self)

            print("[Main] Adding boxes to Canvas...", flush=True)
            self.canvas.add_boxes(validated_bubbles)

            # 3. OCR ВАЛИДАЦИЯ
            print("[Main] Starting OCR Pipeline...", flush=True)
            self.run_ocr_pipeline_with_validation(validated_bubbles, image_path)
            print("[Main] OCR Pipeline Finished.", flush=True)

            # UI Updates
            self.update_current_file_display()  # Обновляем имя файла
            self.statusBar().showMessage(f"Обработано баблов: {len(self.canvas.current_bubbles)}", 5000)
            self.canvas.set_tool(ToolMode.EDIT)
            if hasattr(self, 'tools_group') and len(self.tools_group.buttons()) > 1:
                self.tools_group.buttons()[1].setChecked(True)

            if not self.canvas.current_bubbles:
                QMessageBox.information(self, "Результат", "Нейросеть не нашла пузырей (или все были удалены).")

            print("[Main] on_scan_finished() COMPLETED", flush=True)

        except Exception as e:
            print(f"[Main] CRITICAL ERROR in on_scan_finished: {e}", flush=True)
            import traceback
            traceback.print_exc()


    def run_ocr_pipeline_with_validation(self, bubbles, image_path):
        """
        Запускает OCR.
        ВАЖНО: Принимает image_path вместо full_img, чтобы экономить память.
        """
        print("[Main] run_ocr_pipeline_with_validation() STARTED", flush=True)

        if not self.ocr_handler:
            return

        try:
            # Открываем изображение один раз через Pillow
            with Image.open(image_path) as pil_img:

                for i, bubble in enumerate(bubbles):
                    # Вырезаем ROI через Pillow (crop ленивый и быстрый)
                    x, y, w, h = bubble.x, bubble.y, bubble.w, bubble.h

                    # Pillow crop: (left, top, right, bottom)
                    box = (x, y, x + w, y + h)

                    # Безопасный кроп
                    try:
                        roi_pil = pil_img.crop(box)

                        # Конвертируем в numpy array для OCR (Pillow -> Numpy)
                        # Это создает маленький массив в памяти, а не копирует 200Мб
                        roi_np = np.array(roi_pil)

                        # Pillow читает в RGB, OpenCV/Paddle любят BGR (иногда)
                        # Но PaddleOCR переварит и RGB, главное что это numpy array
                        # Если нужно точно BGR:
                        roi_np = cv2.cvtColor(roi_np, cv2.COLOR_RGB2BGR)

                        print(f"[Main] Bubble {i}: Running OCR on ROI {w}x{h}...", flush=True)
                        text = self.ocr_handler.detect_text(roi_np)

                        if text is None:
                            print(f"[Main] Invalid OCR for bubble {bubble.id}. Removing detection.", flush=True)
                            if hasattr(self.canvas, 'remove_bubble_by_id'):
                                self.canvas.remove_bubble_by_id(bubble.id)
                            continue
                        if not text or len(text.strip()) == 0:
                            print(f"[Main] Empty OCR for bubble {bubble.id}. Asking user...", flush=True)
                            # Для диалога тоже передаем маленький ROI
                            dlg = TextCorrectionDialog(roi_np, initial_text="", parent=self)
                            result_code = dlg.exec()
                            dlg.deleteLater()

                            if result_code == 1:
                                text = dlg.get_text()
                                bubble.text_content = text
                            elif result_code == 2:
                                # Пользователь нажал DELETE - сохраняем в dataset перед удалением
                                try:
                                    saver = get_dataset_saver()
                                    orig_name = os.path.splitext(os.path.basename(self.current_image_path))[0]
                                    full_img = cv2.imread(self.current_image_path)
                                    if full_img is not None:
                                        saver.save_detection(full_img, bubble, orig_name, reason="user_deleted")
                                except Exception as e:
                                    print(f"[Main] Failed to save deleted detection: {e}")
                                
                                if hasattr(self.canvas, 'remove_bubble_by_id'):
                                    self.canvas.remove_bubble_by_id(bubble.id)
                                continue
                        else:
                            bubble.text_content = text

                        print(f"[Main] Final text for bubble {bubble.id}: {bubble.text_content}", flush=True)

                    except Exception as e:
                        print(f"[Error] Failed to crop/process bubble {i}: {e}", flush=True)

        except Exception as e:
            print(f"[Error] Failed to open image for OCR: {e}", flush=True)

        print("[Main] run_ocr_pipeline_with_validation() FINISHED", flush=True)

    def on_scan_error(self, err_msg):
        print(f"[Main] on_scan_error: {err_msg}", flush=True)
        self.btn_scan.setEnabled(True)
        self.statusBar().showMessage("Ошибка сканирования", 5000)
        self.play_notification(success=False)
        QMessageBox.warning(self, "Сбой", f"Ошибка Photoshop:\n{err_msg}")

    # ===============================================
    # ИСПРАВЛЕННАЯ ЛОГИКА: НАВИГАЦИЯ ПО СТРАНИЦАМ
    # ===============================================
    # ТОЛЬКО переключение страницы
    # БЕЗ автоматического сканирования
    # ===============================================

    def navigate_ps_prev(self):
        """Переключиться на ПРЕДЫДУЩУЮ страницу Photoshop."""
        if self.current_ps_page > 1:
            # 1. Меняем счетчик
            self.current_ps_page -= 1

            # 2. Реально переключаем документ в Photoshop
            if self.ps:
                self.ps.activate_document_by_index(self.current_ps_page)
            else:
                print("[WARNING] Photoshop client not connected")

            # 3. Обновляем UI
            self._update_ps_page_display()
            self.update_current_file_display()  # Обновляем имя файла
            self.statusBar().showMessage(f"Switched to page {self.current_ps_page}. Click SCAN PS.", 3000)
        else:
            self.statusBar().showMessage("Already on first page", 2000)

    def navigate_ps_next(self):
        """Переключиться на СЛЕДУЮЩУЮ страницу Photoshop."""
        # 1. Спрашиваем у Фотошопа, сколько всего страниц открыто
        max_pages = 100
        if self.ps:
            real_count = self.ps.get_document_count()
            # Если Фотошоп вернул > 0, используем это число. Иначе (если закрыт) оставляем 100 или блокируем.
            if real_count > 0:
                max_pages = real_count

        if self.current_ps_page < max_pages:
            # 2. Меняем счетчик
            self.current_ps_page += 1

            # 3. Реально переключаем документ в Photoshop
            if self.ps:
                self.ps.activate_document_by_index(self.current_ps_page)
            else:
                print("[WARNING] Photoshop client not connected")

            # 4. Обновляем UI
            self._update_ps_page_display()
            self.update_current_file_display()  # Обновляем имя файла
            self.statusBar().showMessage(f"Switched to page {self.current_ps_page}. Click SCAN PS.", 3000)
        else:
            self.statusBar().showMessage(f"No more pages in Photoshop (Max: {max_pages})", 2000)

    def _update_ps_page_display(self):
        """Обновить отображение текущей страницы"""
        self.lbl_ps_page.setText(f"Page {self.current_ps_page}")
        print(f"[DEBUG] Switched to PS page {self.current_ps_page}")

    # ===============================================
    # ИСПРАВЛЕННАЯ ЛОГИКА: CLEAN BUGS
    # ===============================================
    # 1. Удаление ПУСТЫХ баблов (нет текста)
    # 2. Решение ВЛОЖЕННОСТИ (выбирает нужный вариант)
    # НЕ анализирует стили (это для Detect Styles)
    # ===============================================

    def start_clean_bugs(self):
        """
        ИСПРАВЛЕННАЯ ОЧИСТКА БАБЛОВ:
        1. Удаление пустых баблов (no text)
        2. Решение вложенности (user choice)

        НЕ ДЕЛАЕТ:
        - Анализ стилей (это делает Detect Styles)
        """
        if not self.canvas.current_bubbles:
            QMessageBox.information(self, "Info", "No bubbles to clean")
            return

        self.btn_clean.setEnabled(False)
        self.statusBar().showMessage("Running Clean Bugs validation...")
        print("[DEBUG] Starting Clean Bugs...\n")

        try:
            removed_count = 0
            kept_count = 0

            # ВАЖНО: Работаем с копией списка чтобы безопасно удалять
            bubbles_to_process = self.canvas.current_bubbles[:]

            for item in bubbles_to_process:
                bubble_data = item.bubble_data

                # 1. УДАЛЕНИЕ ПУСТЫХ БАБЛОВ
                if not bubble_data.text_content or len(bubble_data.text_content.strip()) == 0:
                    print(f"[DEBUG] Bubble #{bubble_data.id}: EMPTY - removing")
                    
                    # Сохраняем пустые детекции в dataset (ложные срабатывания модели)
                    try:
                        if self.current_image_path and os.path.exists(self.current_image_path):
                            saver = get_dataset_saver()
                            orig_name = os.path.splitext(os.path.basename(self.current_image_path))[0]
                            full_img = cv2.imread(self.current_image_path)
                            if full_img is not None:
                                saver.save_detection(full_img, bubble_data, orig_name, reason="empty_bubble")
                    except Exception as e:
                        print(f"[DEBUG] Failed to save empty bubble: {e}")
                    
                    # save_to_dataset=False т.к. уже сохранили выше
                    self.canvas.delete_bubble(item, add_to_stack=False, save_to_dataset=False)
                    removed_count += 1
                else:
                    kept_count += 1
                    print(f"[DEBUG] Bubble #{bubble_data.id}: OK (has text)")

            self.clean_bugs_executed = True
            print(f"\n[DEBUG] Clean Bugs complete:")
            print(f"  - Removed empty: {removed_count}")
            print(f"  - Kept valid: {kept_count}")

            self.statusBar().showMessage(
                f"Clean Bugs: Removed {removed_count} empty, Kept {kept_count}", 5000)
            self.play_notification(True)

        except Exception as e:
            print(f"[ERROR] Clean Bugs error: {e}")
            self.statusBar().showMessage("Clean Bugs error!", 5000)
            self.play_notification(False)
        finally:
            self.btn_clean.setEnabled(True)
            self.canvas.update()

    # ===============================================
    # ИСПРАВЛЕННАЯ ЛОГИКА: DETECT STYLES
    # ===============================================
    # ТОЛЬКО анализ стилей для всех баблов
    # (цвета, обводки, свечение, градиенты)
    # БЕЗ удаления пустых баблов
    # БЕЗ решения вложенности
    # ===============================================

    def start_style_detection(self):
        """
        АНАЛИЗ СТИЛЕЙ (YOLO-seg manhwa_segment_v1_large.pt):
        Классы 0=текст, 1=обводка, 2=свечение. Градиент/цвет с округлением.
        Fallback на OpenCV StyleDetector если YOLO-seg недоступен.
        """
        if not self.canvas.current_bubbles:
            QMessageBox.information(self, "Info", "No bubbles to analyze")
            return

        self.btn_styles.setEnabled(False)
        self.statusBar().showMessage("Analyzing styles (YOLO-seg)...")
        print("[DEBUG] Starting YOLO-seg Style Detection...\n")

        try:
            analyzed_count = 0

            # Загружаем оригинальное изображение
            img_path = self.canvas.current_image_path
            full_img = None

            if img_path and os.path.exists(img_path):
                try:
                    with open(img_path, 'rb') as f:
                        img_bytes = f.read()
                    nparr = np.frombuffer(img_bytes, np.uint8)
                    full_img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                except Exception as e:
                    print(f"[WARNING] Could not load image: {e}")

            if full_img is None:
                print("[ERROR] Cannot proceed without valid image.")
                self.statusBar().showMessage("Error: Could not load image", 5000)
                return

            config = self._style_detector_config
            if self.yolo_style_detector is None:
                self.yolo_style_detector = YOLOSegmentStyleDetector(config=config)
            else:
                self.yolo_style_detector.set_config(config)

            style_detector = self.yolo_style_detector
            use_fallback = False
            if not style_detector.is_available:
                print("[DEBUG] YOLO-seg not available, using OpenCV fallback...")
                if not hasattr(self, 'style_detector'):
                    self.style_detector = StyleDetector()
                style_detector = self.style_detector
                use_fallback = True

            # Анализируем каждый бабл
            for item in self.canvas.current_bubbles:
                bubble_data = item.bubble_data

                # Важно: пропускаем баблы, которые невидимы или слишком малы
                if bubble_data.w < 5 or bubble_data.h < 5:
                    continue

                print(f"[DEBUG] Analyzing bubble #{bubble_data.id}...")

                try:
                    bbox = (bubble_data.x, bubble_data.y, bubble_data.w, bubble_data.h)
                    detected_styles = style_detector.detect_styles(full_img, bbox)
                    bubble_data.update_from_style_detector(detected_styles)

                    # Лог для отладки
                    log_msg = f"  -> Color: {bubble_data.text_color}"
                    if bubble_data.stroke_enabled:
                        log_msg += f", Stroke: {bubble_data.stroke_width:.1f}px"
                    if bubble_data.glow_enabled:
                        log_msg += f", Glow: {bubble_data.glow_size:.1f}px"
                    if bubble_data.gradient_enabled:
                        log_msg += f", Grad: {bubble_data.gradient_angle:.0f}°"
                    print(log_msg)

                    analyzed_count += 1

                except Exception as e:
                    print(f"[ERROR] Failed to analyze bubble #{bubble_data.id}: {e}")
                    import traceback
                    traceback.print_exc()

            self.style_detection_executed = True
            print(f"\n[DEBUG] Style Detection complete:")
            print(f"  - Analyzed: {analyzed_count}")

            self.statusBar().showMessage(f"Style Detection: Analyzed {analyzed_count} bubbles", 5000)
            self.play_notification(True)

        except Exception as e:
            print(f"[ERROR] Style Detection error: {e}")
            self.statusBar().showMessage("Style Detection error!", 5000)
            self.play_notification(False)
        finally:
            self.btn_styles.setEnabled(True)
            self.canvas.update()

    # Perplexity Validation - УДАЛЕНО

    # ===============================================
    # РЕДАКТ И ЭКСПОРТ
    # ===============================================

    def start_smart_paste(self):
        """Запуск фонового процесса Smart Paste"""
        if not self.redakt_manager.lines:
            QMessageBox.warning(self, "Ops", "Сначала загрузите файл редакта!")
            return

        if not self.canvas.current_bubbles:
            return

        # Блокируем кнопку
        self.btn_paste_redakt.setEnabled(False)
        self.statusBar().showMessage("Запрос к Gemini API...")

        # Сортируем баблы перед отправкой в поток
        sorted_bubbles = sorted(
            self.canvas.current_bubbles,
            key=lambda b: (int(b.bubble_data.y / 100), b.bubble_data.x)
        )

        # Создаем и запускаем воркер
        # ВАЖНО: Передаем sorted_bubbles, а не self.canvas.current_bubbles,
        # чтобы порядок обработки был правильным
        self.paste_worker = SmartPasteWorker(sorted_bubbles, self.redakt_manager.lines)

        # Подключаем сигналы
        self.paste_worker.match_found_batch.connect(self.on_paste_batch_match)
        self.paste_worker.finished_custom.connect(self.on_paste_finished)
        self.paste_worker.error.connect(lambda e: self.statusBar().showMessage(f"Error: {e}"))

        # Старт
        self.paste_worker.start()

    def on_paste_batch_match(self, matches: list):
        """Обработка пакетного ответа от Gemini"""
        print(f"[GUI] Applying {len(matches)} matches from Gemini...")

        # Создаем словарь для быстрого поиска баблов: {id: bubble_obj}
        bubble_map = {b.bubble_data.id: b for b in self.canvas.current_bubbles}

        for m in matches:
            b_id = m['bubble_id']
            r_idx = m['redakt_index']
            text = m['text']

            # 1. Обновляем бабл
            if b_id in bubble_map:
                bubble_map[b_id].bubble_data.text_content = text
                bubble_map[b_id].bubble_data.text_validated = True

            # 2. Обновляем статус строки редакта
            if 0 <= r_idx < len(self.redakt_manager.lines):
                self.redakt_manager.lines[r_idx]['used'] = True
                self.redakt_manager.lines[r_idx]['matched_bubble_id'] = b_id

        self.canvas.update()

    def on_paste_progress(self, current, total):
        """Обновление статус бара"""
        self.statusBar().showMessage(f"AI Matching: {current}/{total} bubbles processed...")

    def on_paste_match(self, bubble_id, redakt_text, redakt_index):
        """
        Вызывается, когда поток нашел совпадение.
        Здесь мы безопасно обновляем GUI.
        """
        # 1. Обновляем данные бабла
        for b in self.canvas.current_bubbles:
            if b.bubble_data.id == bubble_id:
                b.bubble_data.text_content = redakt_text
                b.bubble_data.text_validated = True
                print(f"[GUI] Updated Bubble {bubble_id} -> '{redakt_text[:20]}...'")
                break

        # 2. Помечаем строку редакта как использованную
        if 0 <= redakt_index < len(self.redakt_manager.lines):
            self.redakt_manager.lines[redakt_index]['used'] = True
            self.redakt_manager.lines[redakt_index]['matched_bubble_id'] = bubble_id

    def on_paste_finished(self, count):
        """Завершение работы потока"""
        self.btn_paste_redakt.setEnabled(True)
        self.canvas.update()  # Перерисовать канвас

        msg = f"Готово! Сопоставлено: {count} баблов."
        self.statusBar().showMessage(msg, 5000)

        if count > 0:
            self.play_notification(True)
            QMessageBox.information(self, "Success", msg)
        else:
            self.play_notification(False)
            QMessageBox.warning(self, "Info", "Совпадений не найдено.\nПроверьте, работает ли Ollama.")

    def load_redakt_dialog(self):
        """Загружает весь текст главы в память."""
        fname, _ = QFileDialog.getOpenFileName(
            self, 'Load Redakt (Chapter)', "", "Word/Text (*.docx *.txt)")

        if not fname: return

        success, msg, count = self.redakt_manager.load_file(fname)

        if success:
            print(self.redakt_manager.lines)
            # Обновляем текст кнопки чтобы показать что редакт загружен
            self.btn_redakt.setText(f"📝 Redakt ({count} lines)")
            self.btn_redakt.setStyleSheet(
                self.btn_redakt.styleSheet() + "QPushButton { background-color: #2a5a2a; }")
            self.statusBar().showMessage(msg, 5000)
            self.play_notification(True)
        else:
            print(f"[ERROR] {msg}")
            QMessageBox.critical(self, "Error", msg)

    def clear_redakt_memory(self):
        """Очистить редакт из памяти и сбросить тексты"""
        self.redakt_manager.clear()
        
        # Возвращаем исходный текст кнопки
        self.btn_redakt.setText("📝 Load Redakt")
        self.btn_redakt.setStyleSheet(self.btn_redakt.styleSheet().replace("background-color: #2a5a2a;", ""))

        print("[DEBUG] Redakt cleared from memory")
        self.statusBar().showMessage("Redakt cleared", 3000)
        self.play_notification(True)

    def export_to_photoshop(self):
        """Экспорт в Photoshop с использованием обнаруженных стилей"""
        bubbles = self.canvas.current_bubbles
        if not bubbles:
            return

        from utils.ps_bridge import PhotoshopClient

        preset_name = self.combo_presets.currentText()
        title_preset = self.preset_manager.get_preset(preset_name)

        if not title_preset:
            QMessageBox.warning(self, "Error", "Preset not found")
            return

        try:
            self.statusBar().showMessage(f"Exporting to PS ({preset_name})...")
            print(f"\n[EXPORT] Starting export with preset '{preset_name}'")

            client = PhotoshopClient()
            client.prepare_environment()
            group_name = client.create_export_group("AI_Export")

            if not group_name:
                return

            sorted_items = sorted(bubbles, key=lambda b: b.rect().y())

            count = 0
            for item in sorted_items:
                rect = item.rect()
                bubble_data = item.bubble_data

                bubble_data.x = int(rect.x())
                bubble_data.y = int(rect.y())
                bubble_data.w = int(rect.width())
                bubble_data.h = int(rect.height())

                style_to_use = title_preset.get_style(bubble_data.class_name)

                # Если есть обнаруженные стили - используем их
                if bubble_data.stroke_enabled:
                    print(f"[EXPORT] Bubble #{bubble_data.id}: Using detected stroke")
                    style_to_use.stroke.enabled = True
                    style_to_use.stroke.color_hex = bubble_data.stroke_color
                    style_to_use.stroke.size = bubble_data.stroke_width

                if bubble_data.glow_enabled:
                    print(f"[EXPORT] Bubble #{bubble_data.id}: Using detected glow")

                if bubble_data.gradient_enabled:
                    print(f"[EXPORT] Bubble #{bubble_data.id}: Using detected gradient")

                client.create_text_layer(bubble_data, style_to_use, group_name)
                count += 1

            self.statusBar().showMessage(f"Export complete! ({count} layers)", 5000)
            self.play_notification(True)
            print(f"[EXPORT] Exported {count} text layers\n")

        except Exception as e:
            self.play_notification(False)
            print(f"[ERROR] Export failed: {e}")
            QMessageBox.critical(self, "Export Error", str(e))
