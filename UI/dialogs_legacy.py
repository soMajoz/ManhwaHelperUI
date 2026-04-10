from PyQt6.QtWidgets import (QDialog, QVBoxLayout, QHBoxLayout, QLabel,
                             QPushButton, QWidget, QScrollArea, QLineEdit, QGridLayout, QTextEdit,
                             QListWidget, QListWidgetItem, QAbstractItemView)
from PyQt6.QtCore import Qt, pyqtSignal, QSize
from PyQt6.QtGui import QPixmap, QImage, QFont
import cv2
import numpy as np


class ClickableImageLabel(QLabel):
    clicked = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.selected = False
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setStyleSheet("border: 2px solid gray; border-radius: 5px;")

    def mousePressEvent(self, event):
        self.clicked.emit()

    def set_selected(self, selected):
        self.selected = selected
        color = "#0078d7" if selected else "gray"
        self.setStyleSheet(f"border: 3px solid {color}; border-radius: 5px;")


from UI.canvas.consts import CLASS_NAMES


class ClassSelectionDialog(QDialog):
    """Диалог быстрого выбора класса при создании нового бабла"""
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Select Bubble Type")
        self.resize(400, 300)
        self.setStyleSheet("background-color: #2b2b2b; color: white;")
        
        self.selected_class_id = 0  # По умолчанию Speech
        self.classes = CLASS_NAMES
        
        self.init_ui()
    
    def init_ui(self):
        layout = QVBoxLayout(self)
        
        title = QLabel("Выберите тип пузыря:")
        title.setFont(QFont("Arial", 12, QFont.Weight.Bold))
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(title)

        self.class_list = QListWidget()
        self.class_list.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.class_list.setStyleSheet("""
            QListWidget {
                background-color: #323232;
                color: white;
                border: 1px solid #555;
                border-radius: 6px;
                padding: 4px;
            }
            QListWidget::item {
                padding: 10px 12px;
                border-radius: 4px;
            }
            QListWidget::item:hover {
                background-color: #404040;
            }
            QListWidget::item:selected {
                background-color: #0078d7;
                color: white;
            }
        """)

        default_row = 0
        for row, (cid, cname) in enumerate(self.classes.items()):
            item = QListWidgetItem(cname)
            item.setData(Qt.ItemDataRole.UserRole, cid)
            self.class_list.addItem(item)
            if cid == self.selected_class_id:
                default_row = row

        self.class_list.setCurrentRow(default_row)
        self.class_list.itemDoubleClicked.connect(lambda item: self.select_class(item.data(Qt.ItemDataRole.UserRole)))
        layout.addWidget(self.class_list)

        buttons = QHBoxLayout()
        btn_ok = QPushButton("Выбрать")
        btn_ok.clicked.connect(self._select_current_class)
        btn_ok.setStyleSheet("background-color: #0078d7; padding: 8px;")
        buttons.addWidget(btn_ok)

        btn_cancel = QPushButton("Отмена")
        btn_cancel.clicked.connect(self.reject)
        btn_cancel.setStyleSheet("background-color: #555; padding: 8px;")
        buttons.addWidget(btn_cancel)
        layout.addLayout(buttons)

    def _select_current_class(self):
        item = self.class_list.currentItem()
        if item is None:
            return
        self.select_class(item.data(Qt.ItemDataRole.UserRole))
    
    def select_class(self, class_id):
        """Выбор класса и закрытие диалога"""
        self.selected_class_id = class_id
        self.accept()
    
    def get_selected_class_id(self):
        """Возвращает выбранный ID класса"""
        return self.selected_class_id


class NestedValidationDialog(QDialog):
    def __init__(self, parent_img, bubbles, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Conflict Resolution")
        self.resize(900, 700)
        self.setStyleSheet("background-color: #2b2b2b; color: white;")

        # ВАЖНО: Делаем копию родительской картинки, чтобы отвязаться от внешних ссылок
        # и гарантировать memory alignment
        self.parent_img = np.ascontiguousarray(parent_img.copy())

        self.bubbles = bubbles
        self.selected_bubble_idx = -1
        self.selected_class_id = -1
        self.keep_both = False  # Флаг для "Оба верны, оставить"

        # Хранилище для картинок, чтобы Python не удалил их
        self._keep_alive_images = []

        self.classes = CLASS_NAMES
        self.init_ui()

    def init_ui(self):
        layout = QVBoxLayout(self)
        title = QLabel("Обнаружено вложение! Выберите правильный вариант:")
        title.setFont(QFont("Arial", 12, QFont.Weight.Bold))
        layout.addWidget(title)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        container = QWidget()
        self.grid = QGridLayout(container)
        self.image_widgets = []

        h_img, w_img = self.parent_img.shape[:2]

        for i, b in enumerate(self.bubbles):
            x, y, w, h = b.x, b.y, b.w, b.h
            x, y = max(0, x), max(0, y)
            w, h = min(w, w_img - x), min(h, h_img - y)

            if w <= 0 or h <= 0: continue

            # 1. Вырезаем и КОПИРУЕМ (чтобы данные были свои)
            crop = self.parent_img[y:y + h, x:x + w].copy()
            crop = np.ascontiguousarray(crop)

            height, width, channel = crop.shape
            bytes_per_line = 3 * width

            # 2. Создаем QImage и СОХРАНЯЕМ ССЫЛКУ на него
            # QImage(data, ...) не копирует данные, а ссылается на них!
            # Поэтому crop (numpy array) не должен удаляться.
            # Но лучше сделать .copy() самого QImage.
            q_img_ref = QImage(crop.data, width, height, bytes_per_line, QImage.Format.Format_RGB888).rgbSwapped()

            # 3. Делаем глубокую копию QImage, чтобы он владел своими пикселями
            q_img_safe = q_img_ref.copy()

            # Сохраняем, чтобы сборщик мусора не съел (на всякий случай)
            self._keep_alive_images.append(q_img_safe)

            pixmap = QPixmap.fromImage(q_img_safe)
            pixmap = pixmap.scaled(QSize(200, 200), Qt.AspectRatioMode.KeepAspectRatio)

            vbox = QVBoxLayout()
            lbl_img = ClickableImageLabel()
            lbl_img.setPixmap(pixmap)
            lbl_img.clicked.connect(lambda idx=i: self.select_image(idx))

            lbl_info = QLabel(f"{b.class_name}\n({b.confidence:.2f})")
            lbl_info.setAlignment(Qt.AlignmentFlag.AlignCenter)

            vbox.addWidget(lbl_img)
            vbox.addWidget(lbl_info)
            self.grid.addLayout(vbox, 0, i)
            self.image_widgets.append(lbl_img)

        # ... (дальше кнопки и прочее - без изменений) ...
        scroll.setWidget(container)
        layout.addWidget(scroll)

        lbl_cls = QLabel("Назначить тип:")
        layout.addWidget(lbl_cls)
        
        # Используем Grid Layout для кнопок, чтобы они влезали
        cls_container = QWidget()
        cls_grid = QGridLayout(cls_container)
        cls_grid.setSpacing(5)
        
        self.class_btns = []
        row, col = 0, 0
        max_cols = 5 # 5 кнопок в ряд
        
        for cid, cname in self.classes.items():
            btn = QPushButton(f"{cname} ({cid})")
            # Сохраняем ID класса прямо в кнопку, чтобы потом точно найти ее
            btn._class_id = cid
            btn.setCheckable(True)
            btn.clicked.connect(lambda checked, cid=cid: self.select_class(cid))
            btn.setStyleSheet("""
                QPushButton { background-color: #404040; color: white; border: 1px solid #555; padding: 5px; }
                QPushButton:checked { background-color: #0078d7; border: 1px solid #0099ff; }
            """)
            cls_grid.addWidget(btn, row, col)
            self.class_btns.append(btn)
            
            col += 1
            if col >= max_cols:
                col = 0
                row += 1
                
        layout.addWidget(cls_container)

        btn_layout = QHBoxLayout()
        btn_cancel = QPushButton("Отмена (Оставить как есть)")
        btn_cancel.clicked.connect(self.reject)
        
        # НОВАЯ КНОПКА: Оба верны, оставить
        btn_keep_both = QPushButton("✓ Оба верны, оставить оба")
        btn_keep_both.setStyleSheet("""
            QPushButton { 
                background-color: #28a745; 
                color: white; 
                border: 1px solid #1e7e34; 
                padding: 8px; 
                font-weight: bold;
            }
            QPushButton:hover { background-color: #218838; }
        """)
        btn_keep_both.clicked.connect(self.accept_keep_both)
        
        btn_confirm = QPushButton("Подтвердить выбор")
        btn_confirm.clicked.connect(self.validate_and_accept)
        
        btn_layout.addWidget(btn_cancel)
        btn_layout.addWidget(btn_keep_both)
        btn_layout.addWidget(btn_confirm)
        layout.addLayout(btn_layout)

    def select_image(self, idx):
        self.selected_bubble_idx = idx
        for i, w in enumerate(self.image_widgets):
            w.set_selected(i == idx)
        cls_id = self.bubbles[idx].class_id
        self.select_class(cls_id)

    def select_class(self, class_id):
        self.selected_class_id = class_id
        for btn in self.class_btns:
            # Сравниваем ID напрямую, а не текст (чтобы избежать "Speech" in "Speech Background")
            is_match = (getattr(btn, '_class_id', -999) == class_id)
            btn.setChecked(is_match)

    def accept_keep_both(self):
        """Пользователь хочет оставить оба наложения"""
        self.keep_both = True
        self.accept()
    
    def validate_and_accept(self):
        if self.selected_bubble_idx == -1: return
        self.accept()

    def get_result(self):
        """
        Возвращает результат диалога:
        - None если отменено
        - [] если выбрано "Оба верны" (оставить все)
        - BubbleData если выбрана одна детекция
        """
        if self.keep_both:
            return []  # Пустой список означает "оставить все без изменений"
        
        if self.selected_bubble_idx == -1: 
            return None
        
        b = self.bubbles[self.selected_bubble_idx]
        b.class_id = self.selected_class_id
        b.class_name = self.classes.get(self.selected_class_id, "Unknown")
        return b


class TextCorrectionDialog(QDialog):
    def __init__(self, crop_img, initial_text="", parent=None):
        super().__init__(parent)
        self.setWindowTitle("OCR Validation")
        self.resize(500, 400)
        self.setStyleSheet("background-color: #2b2b2b; color: white;")

        layout = QVBoxLayout(self)

        # --- SAFE IMAGE CONVERSION ---
        try:
            # 1. Убеждаемся, что данные непрерывны и копируем их
            crop_img = np.ascontiguousarray(crop_img.copy())

            h, w, c = crop_img.shape
            bytes_per_line = 3 * w

            # 2. Используем .copy() для QImage, чтобы он владел данными
            # Формат BGR888 (стандарт OpenCV) -> RGB888
            q_img = QImage(crop_img.data, w, h, bytes_per_line, QImage.Format.Format_RGB888).rgbSwapped()

            # 3. Создаем Pixmap из копии
            pixmap = QPixmap.fromImage(q_img.copy())

            # Масштабируем
            pixmap = pixmap.scaled(400, 300, Qt.AspectRatioMode.KeepAspectRatio)

            lbl_img = QLabel()
            lbl_img.setPixmap(pixmap)
            lbl_img.setAlignment(Qt.AlignmentFlag.AlignCenter)
            layout.addWidget(lbl_img)

        except Exception as e:
            print(f"[Dialog] Image load failed: {e}")
            layout.addWidget(QLabel("Image load failed"))

        # Text Input
        layout.addWidget(QLabel("Текст:"))
        self.edit_text = QLineEdit(initial_text)
        self.edit_text.setStyleSheet("padding: 5px; font-size: 14px; color: black; background: #eee;")
        layout.addWidget(self.edit_text)

        # Buttons
        btn_layout = QHBoxLayout()
        btn_del = QPushButton("Удалить бабл")
        btn_del.clicked.connect(lambda: self.done(2))  # Code 2 = Delete
        btn_del.setStyleSheet("background-color: #d9534f; color: white;")

        btn_ok = QPushButton("Сохранить")
        btn_ok.clicked.connect(self.accept)  # Code 1 = OK
        btn_ok.setStyleSheet("background-color: #0078d7; color: white;")

        btn_layout.addWidget(btn_del)
        btn_layout.addWidget(btn_ok)
        layout.addLayout(btn_layout)

    def get_text(self):
        return self.edit_text.text()

class ResultDialog(QDialog):
    def __init__(self, title, text, parent=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(600, 500)
        layout = QVBoxLayout(self)
        self.text_edit = QTextEdit()
        self.text_edit.setPlainText(text)
        self.text_edit.setReadOnly(True)
        layout.addWidget(self.text_edit)
        btn = QPushButton("Close")
        btn.clicked.connect(self.accept)
        layout.addWidget(btn)
