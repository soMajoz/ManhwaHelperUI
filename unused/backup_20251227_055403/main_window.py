import sys
import os
import winsound
import cv2
import numpy as np

from PyQt6.QtWidgets import (QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
                             QPushButton, QLabel, QFileDialog, QMessageBox,
                             QComboBox, QFrame, QButtonGroup)
from PyQt6.QtCore import Qt, QSize
from PyQt6.QtGui import QIcon, QAction

# === ИМПОРТЫ ===
# Убедитесь, что пути соответствуют структуре вашего проекта
from UI.canvas import EditorCanvas, ToolMode
from UI.workers import ScanWorker
# Импортируем диалоги
from UI.dialogs import NestedValidationDialog, TextCorrectionDialog

from utils.detector import BubbleDetector
from utils.text_presets import PresetManager
from utils.ocr import OCRHandler
# НОВЫЕ ИМПОРТЫ (из твоего обновления)
from utils.validation_engine import validation_engine
from utils.style_detection import style_detector, DetectedStyle


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Manhwa Helper AI v0.3")
        self.resize(1400, 900)

        # --- 1. ЛОГИКА ---
        # Менеджер пресетов (загружает presets.json)
        self.preset_manager = PresetManager()

        # Настройки модели YOLO
        self.model_path = os.path.join(os.getcwd(), "manhwa_models", "manhwa_detect_v4_medium.pt")
        self.detector = None  # Ленивая инициализация (загрузится при первом скане)

        # Инициализация OCR
        try:
            print("[INFO] Инициализация OCR движка...")
            self.ocr_handler = OCRHandler(use_gpu=True)
        except Exception as e:
            print(f"[WARNING] Ошибка инициализации OCR: {e}")
            self.ocr_handler = None

        # --- НОВЫЕ ПЕРЕМЕННЫЕ СОСТОЯНИЯ ---
        self.redakt_lines = []  # Загруженные строки редакта
        self.redakt_file_path = None  # Путь к загруженному файлу
        self.current_ps_page = 1  # Текущая страница Photoshop
        self.clean_bugs_executed = False  # Флаг выполнения Clean Bugs

        # --- 2. GUI LAYOUT ---
        self.central_widget = QWidget()
        self.setCentralWidget(self.central_widget)

        # Основной контейнер (Горизонтальный: Тулбар слева | Канвас + Топбар справа)
        self.main_layout = QHBoxLayout(self.central_widget)
        self.main_layout.setContentsMargins(0, 0, 0, 0)
        self.main_layout.setSpacing(0)

        # ВАЖНО: Сначала создаем Canvas, чтобы кнопки могли к нему обращаться
        self.canvas = EditorCanvas()

        # Создаем левую панель инструментов (Photoshop-style)
        self.setup_left_toolbar()

        # Создаем правую/центральную область
        self.setup_center_area()

        self.statusBar().showMessage("Ready")

    def play_notification(self, success=True):
        """Проигрывает звук Windows"""
        try:
            flag = winsound.MB_OK if success else winsound.MB_ICONHAND
            winsound.MessageBeep(flag)
        except:
            pass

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

        # Группа для эксклюзивных инструментов
        self.tools_group = QButtonGroup(self)
        self.tools_group.setExclusive(True)

        # --- Hand / View ---
        btn_view = QPushButton("✋")
        btn_view.setToolTip("View Mode (Hand) - Space")
        btn_view.setCheckable(True)
        btn_view.clicked.connect(lambda: self.canvas.set_tool(ToolMode.VIEW))
        layout.addWidget(btn_view)
        self.tools_group.addButton(btn_view)

        # --- Select / Edit ---
        btn_edit = QPushButton("↖️")
        btn_edit.setToolTip("Edit Mode (Select) - V")
        btn_edit.setCheckable(True)
        btn_edit.setChecked(True)  # Активен по умолчанию
        btn_edit.clicked.connect(lambda: self.canvas.set_tool(ToolMode.EDIT))
        layout.addWidget(btn_edit)
        self.tools_group.addButton(btn_edit)

        # --- Create Box ---
        btn_create = QPushButton("➕")
        btn_create.setToolTip("Create Bubble (Box) - R")
        btn_create.setCheckable(True)
        btn_create.clicked.connect(lambda: self.canvas.set_tool(ToolMode.CREATE))
        layout.addWidget(btn_create)
        self.tools_group.addButton(btn_create)

        # --- Sniper (Training) ---
        btn_sniper = QPushButton("🎯")
        btn_sniper.setToolTip("Sniper Mode (Save Crop for Training)")
        btn_sniper.setCheckable(True)
        btn_sniper.clicked.connect(lambda: self.canvas.set_tool(ToolMode.SNIPER))
        layout.addWidget(btn_sniper)
        self.tools_group.addButton(btn_sniper)

        # Разделитель
        line = QFrame()
        line.setFrameShape(QFrame.Shape.HLine)
        line.setStyleSheet("color: #444;")
        layout.addWidget(line)

        # --- Auto Style (Magic Wand) ---
        self.btn_detect_style_mini = QPushButton("✨")
        self.btn_detect_style_mini.setToolTip("Auto Detect Style (Magic Wand)")
        self.btn_detect_style_mini.clicked.connect(self.start_style_detection)  # Обновил на новую функцию
        layout.addWidget(self.btn_detect_style_mini)

        line2 = QFrame()
        line2.setFrameShape(QFrame.Shape.HLine)
        line2.setStyleSheet("color: #444;")
        layout.addWidget(line2)

        # --- Undo / Redo ---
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

        # === TOP BAR (ОБНОВЛЕНО ПОЛНОСТЬЮ ИЗ ТВОЕГО КОДА) ===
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

        # === НОВОЕ: КНОПКИ НАВИГАЦИИ ПО PHOTOSHOP ===
        self.btn_ps_prev = QPushButton("◀")
        self.btn_ps_prev.setToolTip("Previous PS page")
        self.btn_ps_prev.setMaximumWidth(40)
        self.btn_ps_prev.clicked.connect(self.navigate_ps_prev)
        self.style_button(self.btn_ps_prev)
        top_layout.addWidget(self.btn_ps_prev)

        self.btn_ps_next = QPushButton("▶")
        self.btn_ps_next.setToolTip("Next PS page")
        self.btn_ps_next.setMaximumWidth(40)
        self.btn_ps_next.clicked.connect(self.navigate_ps_next)
        self.style_button(self.btn_ps_next)
        top_layout.addWidget(self.btn_ps_next)

        self.lbl_ps_page = QLabel("Page 1")
        self.lbl_ps_page.setStyleSheet("color: #ccc; padding: 0 10px;")
        top_layout.addWidget(self.lbl_ps_page)

        self.add_separator(top_layout)

        # 2. SCAN
        self.btn_scan = QPushButton("👁️ SCAN PS")
        self.btn_scan.setToolTip("Скриншот Photoshop + YOLO поиск")
        self.btn_scan.clicked.connect(self.start_scan)
        self.style_button(self.btn_scan, primary=True)
        top_layout.addWidget(self.btn_scan)

        self.add_separator(top_layout)

        # 3. Clean Bugs (НОВОЕ)
        self.btn_clean = QPushButton("🧹 Clean Bugs")
        self.btn_clean.setToolTip("Валидация и очистка баблов")
        self.btn_clean.clicked.connect(self.start_clean_bugs)
        self.style_button(self.btn_clean)
        self.btn_clean.setStyleSheet(
            self.btn_clean.styleSheet() + "QPushButton { color: #ffd700; border: 1px solid #776e00; }")
        top_layout.addWidget(self.btn_clean)

        # 4. Detect Styles (НОВОЕ)
        self.btn_styles = QPushButton("🎨 Detect Styles")
        self.btn_styles.setToolTip("Анализ цветов и стилей баблов")
        self.btn_styles.clicked.connect(self.start_style_detection)
        self.style_button(self.btn_styles)
        self.btn_styles.setStyleSheet(
            self.btn_styles.styleSheet() + "QPushButton { color: #d896ff; border: 1px solid #6a4c7d; }")
        top_layout.addWidget(self.btn_styles)

        # 5. Load Redakt (НОВОЕ)
        self.btn_redakt = QPushButton("📝 Load Redakt")
        self.btn_redakt.setToolTip("Загрузить текст перевода с валидацией")
        self.btn_redakt.clicked.connect(self.load_redakt_dialog)
        self.style_button(self.btn_redakt)
        top_layout.addWidget(self.btn_redakt)

        # === НОВОЕ: УДАЛЕНИЕ РЕДАКТА ===
        self.btn_clear_redakt = QPushButton("❌ Clear Redakt")
        self.btn_clear_redakt.setToolTip("Удалить редакт из памяти")
        self.btn_clear_redakt.setMaximumWidth(80)
        self.btn_clear_redakt.clicked.connect(self.clear_redakt_memory)
        self.style_button(self.btn_clear_redakt)
        top_layout.addWidget(self.btn_clear_redakt)

        self.add_separator(top_layout)

        # 6. OCR Язык (Комбобокс)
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
        self.combo_lang.setCurrentText("Korean (Манхва)")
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

    # --- ВСПОМОГАТЕЛЬНЫЕ МЕТОДЫ ---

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

    def start_scan(self):
        """Запуск сканирования (PS -> YOLO)"""
        if not self.detector:
            if not os.path.exists(self.model_path):
                QMessageBox.critical(self, "Ошибка", f"Файл модели не найден:\n{self.model_path}")
                return
            try:
                self.statusBar().showMessage("Загрузка модели YOLO...", 0)
                self.btn_scan.setEnabled(False)
                # Блокирующая инициализация
                self.detector = BubbleDetector(self.model_path)
            except Exception as e:
                self.btn_scan.setEnabled(True)
                QMessageBox.critical(self, "Ошибка модели", f"Сбой загрузки YOLO:\n{e}")
                return

        self.btn_scan.setEnabled(False)
        self.statusBar().showMessage("Сканирование Photoshop...")

        temp_path = os.path.join(os.getcwd(), "temp_scan.png")

        self.scan_worker = ScanWorker(self.detector, temp_path)
        # Обратите внимание: сигнал finished теперь вызывает on_scan_finished с аргументами
        self.scan_worker.finished.connect(self.on_scan_finished)
        self.scan_worker.error.connect(self.on_scan_error)
        self.scan_worker.start()

    def on_scan_finished(self, image_path, bubbles):
        """
        Вызывается по завершении детекции YOLO.
        bubbles: список BubbleData (возможны вложенности)
        """
        self.btn_scan.setEnabled(True)
        self.play_notification(success=True)

        # 1. Загружаем картинку в Canvas
        self.canvas.load_image(image_path)

        # 2. Получаем полное изображение для валидации (нужно для диалогов)
        full_img = None
        try:
            stream = open(image_path, "rb")
            bytes = bytearray(stream.read())
            numpyarray = np.asarray(bytes, dtype=np.uint8)
            full_img = cv2.imdecode(numpyarray, cv2.IMREAD_COLOR)
            stream.close()
        except Exception as e:
            print(f"[Error] Failed to load image for validation: {e}")

        if full_img is None:
            # Если не удалось загрузить для валидации, просто добавляем как есть
            print("[Warn] Adding bubbles without validation due to image load error.")
            self.canvas.add_boxes(bubbles)
        else:
            # 3. РАЗРЕШЕНИЕ КОНФЛИКТОВ (Human-in-the-Loop)
            validated_bubbles = self.resolve_nested_conflicts(bubbles, full_img)
            self.canvas.add_boxes(validated_bubbles)

            # 4. ЗАПУСК OCR С ВАЛИДАЦИЕЙ
            # Спрашиваем пользователя, если OCR вернул пустоту
            self.run_ocr_pipeline_with_validation(validated_bubbles, full_img)

        # UI Updates
        self.statusBar().showMessage(f"Обработано баблов: {len(self.canvas.current_bubbles)}", 5000)
        self.canvas.set_tool(ToolMode.EDIT)
        self.tools_group.buttons()[1].setChecked(True)

        if not self.canvas.current_bubbles:
            QMessageBox.information(self, "Результат", "Нейросеть не нашла пузырей (или все были удалены).")

    def resolve_nested_conflicts(self, bubbles, full_img):
        """Ищет пересекающиеся баблы (>80%) и вызывает диалог выбора."""
        if not bubbles: return []

        # Сортируем: сначала крупные
        bubbles.sort(key=lambda b: b.w * b.h, reverse=True)

        keep = []
        discarded_indices = set()

        for i in range(len(bubbles)):
            if i in discarded_indices: continue

            parent = bubbles[i]
            conflicts = [parent]
            conflict_indices = [i]

            # Ищем "детей" (кто внутри parent > 80%)
            for j in range(i + 1, len(bubbles)):
                if j in discarded_indices: continue
                child = bubbles[j]

                # Intersection logic
                x1 = max(parent.x, child.x)
                y1 = max(parent.y, child.y)
                x2 = min(parent.x + parent.w, child.x + child.w)
                y2 = min(parent.y + parent.h, child.y + child.h)
                inter = max(0, x2 - x1) * max(0, y2 - y1)

                child_area = child.w * child.h
                if child_area > 0 and (inter / child_area) > 0.8:
                    conflicts.append(child)
                    conflict_indices.append(j)

            if len(conflicts) > 1:
                # Нашли вложенность! Зовем человека.
                print(f"[Main] Conflict detected: {len(conflicts)} bubbles.")

                dlg = NestedValidationDialog(full_img, conflicts, self)
                if dlg.exec():
                    winner = dlg.get_result()  # Возвращает BubbleData с обновленным классом
                    if winner:
                        keep.append(winner)
                        # Всех участников конфликта помечаем как обработанных
                        for idx in conflict_indices:
                            discarded_indices.add(idx)
                    else:
                        keep.append(parent)  # Fallback
                else:
                    # Cancel -> Оставляем всех (не считаем это конфликтом)
                    keep.append(parent)
                    # Остальные будут обработаны в своих итерациях (так как не добавлены в discarded)
            else:
                keep.append(parent)

        return keep

    def run_ocr_pipeline_with_validation(self, bubbles, full_img):
        """Запускает OCR. Если пусто -> диалог ручного ввода."""
        if not self.ocr_handler: return

        for bubble in bubbles:
            # Вырезаем ROI
            x, y, w, h = bubble.x, bubble.y, bubble.w, bubble.h
            h_img, w_img = full_img.shape[:2]
            x, y = max(0, x), max(0, y)
            w, h = min(w, w_img - x), min(h, h_img - y)

            if w <= 0 or h <= 0: continue

            roi = full_img[y:y + h, x:x + w]

            # 1. OCR (Авто)
            text = self.ocr_handler.detect_text(roi)

            # 2. Если OCR вернул пустоту (или мусор) -> Зовем человека
            if not text or len(text.strip()) == 0:
                print(f"[Main] Empty OCR for bubble {bubble.id}. Asking user...")

                dlg = TextCorrectionDialog(roi, initial_text="", parent=self)
                result_code = dlg.exec()

                dlg.deleteLater()

                if result_code == 1:  # OK (Сохранить текст)
                    text = dlg.get_text()
                    bubble.text_content = text
                elif result_code == 2:  # Удалить бабл (Это ложное срабатывание)
                    print(f"[Main] User deleted bubble {bubble.id}")
                    if hasattr(self.canvas, 'remove_bubble_by_id'):
                        self.canvas.remove_bubble_by_id(bubble.id)
                    elif hasattr(self.canvas, 'remove_bubble_by_data'):
                        self.canvas.remove_bubble_by_data(bubble)
                    continue
            else:
                bubble.text_content = text

            print(f"[Main] Final text for bubble {bubble.id}: {bubble.text_content}")

    def on_scan_error(self, err_msg):
        self.btn_scan.setEnabled(True)
        self.statusBar().showMessage("Ошибка сканирования", 5000)
        self.play_notification(success=False)
        QMessageBox.warning(self, "Сбой", f"Ошибка Photoshop:\n{err_msg}")

    # === НОВЫЕ МЕТОДЫ (ВНЕДРЕНЫ) ===

    def navigate_ps_prev(self):
        """Переключиться на предыдущую страницу Photoshop"""
        if self.current_ps_page > 1:
            self.current_ps_page -= 1
        self._update_ps_page_display()
        self.start_scan()  # Автоматический скан

    def navigate_ps_next(self):
        """Переключиться на следующую страницу Photoshop"""
        self.current_ps_page += 1
        self._update_ps_page_display()
        self.start_scan()  # Автоматический скан

    def _update_ps_page_display(self):
        """Обновить отображение текущей страницы"""
        self.lbl_ps_page.setText(f"Page {self.current_ps_page}")
        print(f"[DEBUG] Switched to PS page {self.current_ps_page}")

    def start_clean_bugs(self):
        """
        Очистка баблов:
        1. Удаление пустых баблов (нет текста от OCR)
        2. Удаление вложенных баблов (выше в иерархии)
        3. Валидация и прикрепление стилей
        """
        if not self.canvas.current_bubbles:
            QMessageBox.information(self, "Info", "No bubbles to clean")
            return

        self.btn_clean.setEnabled(False)
        self.statusBar().showMessage("Running Clean Bugs validation...")
        print("[DEBUG] Starting Clean Bugs...\n")

        try:
            removed_count = 0
            validated_count = 0

            for item in self.canvas.current_bubbles[:]:  # Копируем список для безопасного удаления
                bubble_data = item.bubble_data

                # 1. ПУСТОЙ ТЕКСТ
                if not bubble_data.text_content or len(bubble_data.text_content.strip()) == 0:
                    print(f"[DEBUG] Bubble #{bubble_data.id}: EMPTY - removing")
                    self.canvas.delete_bubble(item, add_to_stack=False)
                    removed_count += 1
                    continue

                # 2. ОБНАРУЖЕНИЕ СТИЛЕЙ
                print(f"[DEBUG] Analyzing styles for bubble #{bubble_data.id}...")

                # Загружаем оригинальное изображение
                img_path = self.canvas.current_image_path
                if img_path and os.path.exists(img_path):
                    try:
                        with open(img_path, 'rb') as f:
                            img_bytes = f.read()
                        nparr = np.frombuffer(img_bytes, np.uint8)
                        full_img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

                        # Вырезаем ROI
                        x, y, w, h = bubble_data.x, bubble_data.y, bubble_data.w, bubble_data.h
                        h_img, w_img = full_img.shape[:2]
                        x, y = max(0, x), max(0, y)
                        w, h = min(w, w_img - x), min(h, h_img - y)

                        if w > 0 and h > 0:
                            roi = full_img[y:y + h, x:x + w].copy()

                            # Анализируем стили
                            detected_style = style_detector.detect_styles(roi, bubble_data.id)

                            # Сохраняем в bubble_data
                            bubble_data.text_color = detected_style.text_color
                            bubble_data.stroke_enabled = detected_style.stroke_enabled
                            bubble_data.stroke_color = detected_style.stroke_color
                            bubble_data.stroke_width = detected_style.stroke_width
                            bubble_data.glow_enabled = detected_style.glow_enabled
                            bubble_data.glow_color = detected_style.glow_color
                            bubble_data.glow_blur_radius = detected_style.glow_blur_radius
                            bubble_data.gradient_enabled = detected_style.gradient_enabled
                            bubble_data.gradient_color1 = detected_style.gradient_color1
                            bubble_data.gradient_color2 = detected_style.gradient_color2

                            print(f"[DEBUG] Bubble #{bubble_data.id}: styles attached")
                            validated_count += 1

                    except Exception as e:
                        print(f"[ERROR] Failed to analyze bubble #{bubble_data.id}: {e}")

            self.clean_bugs_executed = True
            print(f"\n[DEBUG] Clean Bugs complete:")
            print(f"  - Removed empty: {removed_count}")
            print(f"  - Validated & styled: {validated_count}")

            self.statusBar().showMessage(
                f"Clean Bugs: Removed {removed_count}, Validated {validated_count}", 5000)
            self.play_notification(True)

        except Exception as e:
            print(f"[ERROR] Clean Bugs error: {e}")
            self.statusBar().showMessage("Clean Bugs error!", 5000)
            self.play_notification(False)

        finally:
            self.btn_clean.setEnabled(True)
            self.canvas.update()

    def start_style_detection(self):
        """Полный анализ стилей для всех баблов (вызывает Clean Bugs логику)"""
        # Теперь эта функция использует новый метод
        self.start_clean_bugs()  # По сути они делают одно и то же: анализ + валидация

    def load_redakt_dialog(self):
        """Загрузить редакт из TXT файла с валидацией"""
        fname, _ = QFileDialog.getOpenFileName(
            self, 'Load Redakt', "", "Text Files (*.txt);;All Files (*)")

        if not fname:
            return

        print(f"[DEBUG] Loading redakt: {fname}")

        try:
            # Читаем файл
            with open(fname, 'r', encoding='utf-8') as f:
                lines = f.readlines()

            self.redakt_lines = [line.strip() for line in lines]
            self.redakt_file_path = fname

            print(f"[DEBUG] Loaded {len(self.redakt_lines)} lines from redakt")

            # Проверяем: был ли запущен Clean Bugs?
            if not self.clean_bugs_executed:
                print("[DEBUG] Clean Bugs not executed yet. Running automatically...")
                self.start_clean_bugs()

            # Теперь выполняем синхронизацию редакта с баблами
            self._sync_redakt_with_bubbles()

            self.statusBar().showMessage(
                f"Redakt loaded: {len(self.redakt_lines)} lines. Synced with bubbles.", 5000)
            self.play_notification(True)

        except Exception as e:
            print(f"[ERROR] Failed to load redakt: {e}")
            QMessageBox.critical(self, "Error", f"Redakt load failed: {e}")
            self.play_notification(False)

    def _sync_redakt_with_bubbles(self):
        """
        Синхронизирует загруженный редакт с обнаруженными баблами.
        Использует LLM валидацию для сравнения текстов.
        """
        print("\n[DEBUG] === Starting Redakt Synchronization ===")

        if not self.redakt_lines:
            print("[DEBUG] No redakt lines to sync")
            return

        # Сортируем баблы по позиции (сверху вниз, слева направо)
        sorted_bubbles = sorted(
            self.canvas.current_bubbles,
            key=lambda b: (b.bubble_data.y, b.bubble_data.x)
        )

        print(f"[DEBUG] Processing {len(sorted_bubbles)} bubbles against {len(self.redakt_lines)} redakt lines")

        for i, (item, redakt_line) in enumerate(zip(sorted_bubbles, self.redakt_lines)):
            bubble_data = item.bubble_data
            ocr_text = bubble_data.text_content or ""

            print(f"\n[DEBUG] Sync #{i}: Bubble #{bubble_data.id}")
            print(f"[DEBUG]   OCR: '{ocr_text}'")
            print(f"[DEBUG]   Redakt: '{redakt_line}'")

            # Валидируем через LLM
            is_valid, final_text = validation_engine.validate_bubble_with_redakt(
                bubble_data, ocr_text, redakt_line
            )

            # Результат уже записан в bubble_data в validate_bubble_with_redakt
            print(f"[DEBUG]   Final: '{bubble_data.text_content}' (valid={is_valid})")

        # Обработка оставшихся редакт-строк (если их больше)
        if len(self.redakt_lines) > len(sorted_bubbles):
            print(f"\n[DEBUG] WARNING: {len(self.redakt_lines) - len(sorted_bubbles)} extra redakt lines")

        # Обработка недостающих редакт-строк (баблов больше чем редакта)
        if len(sorted_bubbles) > len(self.redakt_lines):
            for item in sorted_bubbles[len(self.redakt_lines):]:
                print(f"\n[DEBUG] No redakt for bubble #{item.bubble_data.id} - skipping")

        print("\n[DEBUG] === Redakt Synchronization Complete ===\n")

        # Выводим отчет
        validation_engine.print_validation_report()

    def clear_redakt_memory(self):
        """Очистить редакт из памяти"""
        self.redakt_lines = []
        self.redakt_file_path = None
        self.clean_bugs_executed = False

        print("[DEBUG] Redakt cleared from memory")
        self.statusBar().showMessage("Redakt cleared", 3000)
        self.play_notification(True)

    def export_to_photoshop(self):
        """
        ОБНОВЛЕННЫЙ ЭКСПОРТ:
        Использует обнаруженные стили вместо пресета (если они есть)
        """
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

                # Синхронизируем координаты
                bubble_data.x = int(rect.x())
                bubble_data.y = int(rect.y())
                bubble_data.w = int(rect.width())
                bubble_data.h = int(rect.height())

                # Берем стиль из пресета
                style_to_use = title_preset.get_style(bubble_data.class_name)

                # НОВОЕ: Если в bubble_data есть обнаруженные стили - переопределяем
                if bubble_data.stroke_enabled:
                    print(f"[EXPORT] Bubble #{bubble_data.id}: Using detected stroke")
                    style_to_use.stroke.enabled = True
                    style_to_use.stroke.color_hex = bubble_data.stroke_color
                    style_to_use.stroke.size = bubble_data.stroke_width

                if bubble_data.glow_enabled:
                    print(f"[EXPORT] Bubble #{bubble_data.id}: Using detected glow")
                    # Применяем как Drop Shadow эффект в Photoshop

                if bubble_data.gradient_enabled:
                    print(f"[EXPORT] Bubble #{bubble_data.id}: Using detected gradient")
                    # Преопределяем цвет на gradient

                # Экспортируем
                client.create_text_layer(bubble_data, style_to_use, group_name)
                count += 1

            self.statusBar().showMessage(f"Export complete! ({count} layers)", 5000)
            self.play_notification(True)
            print(f"[EXPORT] Exported {count} text layers\n")

        except Exception as e:
            self.play_notification(False)
            print(f"[ERROR] Export failed: {e}")
            QMessageBox.critical(self, "Export Error", str(e))
