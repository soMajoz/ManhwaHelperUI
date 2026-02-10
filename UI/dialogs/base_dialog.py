# -*- coding: utf-8 -*-
"""
Base Dialog - Базовый класс для всех диалогов
Принцип: DRY - Don't Repeat Yourself
Устраняет дублирование стилей и общей логики
"""

from PyQt6.QtWidgets import QDialog, QPushButton, QLabel
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QFont


class BaseStyleMixin:
    """
    Mixin для общих стилей диалогов.
    Применяет единый dark theme стиль.
    """
    
    # Общие константы стилей
    DARK_BG = "#2b2b2b"
    DARK_WIDGET_BG = "#404040"
    BORDER_COLOR = "#555"
    HOVER_BORDER = "#0078d7"
    SUCCESS_COLOR = "#4CAF50"
    WARNING_COLOR = "#FFA500"
    DANGER_COLOR = "#f44336"
    
    DIALOG_STYLESHEET = """
        QDialog {
            background-color: #2b2b2b;
            color: white;
        }
    """
    
    BUTTON_STYLESHEET = """
        QPushButton {
            background-color: #404040;
            color: white;
            border: 2px solid #555;
            padding: 8px;
            font-size: 12px;
            border-radius: 5px;
            min-height: 30px;
        }
        QPushButton:hover {
            background-color: #505050;
            border: 2px solid #0078d7;
        }
        QPushButton:pressed {
            background-color: #303030;
        }
    """
    
    SUCCESS_BUTTON_STYLESHEET = """
        QPushButton {
            background-color: #4CAF50;
            color: white;
            border: 2px solid #45a049;
            padding: 10px;
            font-size: 13px;
            font-weight: bold;
            border-radius: 5px;
        }
        QPushButton:hover {
            background-color: #45a049;
            border: 2px solid #0078d7;
        }
    """
    
    CANCEL_BUTTON_STYLESHEET = """
        QPushButton {
            background-color: #555;
            color: white;
            border: 2px solid #444;
            padding: 8px;
            border-radius: 5px;
        }
        QPushButton:hover {
            background-color: #666;
        }
    """
    
    @staticmethod
    def create_title_label(text: str) -> QLabel:
        """
        Создать стандартный title label
        
        Args:
            text: Текст заголовка
            
        Returns:
            Настроенный QLabel
        """
        label = QLabel(text)
        label.setFont(QFont("Arial", 14, QFont.Weight.Bold))
        label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        label.setStyleSheet("color: white; padding: 10px;")
        return label
    
    @staticmethod
    def create_button(text: str, style_type: str = "normal") -> QPushButton:
        """
        Создать стандартную кнопку с предустановленным стилем
        
        Args:
            text: Текст кнопки
            style_type: Тип стиля ('normal', 'success', 'cancel', 'danger')
            
        Returns:
            Настроенная QPushButton
        """
        btn = QPushButton(text)
        
        if style_type == "success":
            btn.setStyleSheet(BaseStyleMixin.SUCCESS_BUTTON_STYLESHEET)
        elif style_type == "cancel":
            btn.setStyleSheet(BaseStyleMixin.CANCEL_BUTTON_STYLESHEET)
        elif style_type == "danger":
            btn.setStyleSheet(BaseStyleMixin.BUTTON_STYLESHEET.replace("#404040", "#d32f2f"))
        else:
            btn.setStyleSheet(BaseStyleMixin.BUTTON_STYLESHEET)
        
        return btn


class BaseDialog(QDialog, BaseStyleMixin):
    """
    Базовый класс для всех диалогов приложения.
    Предоставляет:
    - Единый стиль
    - Общие утилиты
    - Стандартное поведение
    """
    
    def __init__(self, title: str = "Dialog", parent=None):
        """
        Args:
            title: Заголовок диалога
            parent: Родительский виджет
        """
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setStyleSheet(self.DIALOG_STYLESHEET)
        self.setMinimumWidth(400)
    
    def set_dark_theme(self) -> None:
        """Применить темную тему (вызывается автоматически)"""
        self.setStyleSheet(self.DIALOG_STYLESHEET)
    
    def add_ok_cancel_buttons(self, layout, ok_text: str = "OK", cancel_text: str = "Отмена"):
        """
        Добавить стандартные кнопки OK и Cancel
        
        Args:
            layout: Layout для добавления кнопок
            ok_text: Текст кнопки OK
            cancel_text: Текст кнопки Cancel
            
        Returns:
            Tuple (ok_button, cancel_button)
        """
        from PyQt6.QtWidgets import QHBoxLayout, QWidget
        
        btn_container = QWidget()
        btn_layout = QHBoxLayout(btn_container)
        
        btn_ok = self.create_button(ok_text, "success")
        btn_ok.clicked.connect(self.accept)
        btn_layout.addWidget(btn_ok)
        
        btn_cancel = self.create_button(cancel_text, "cancel")
        btn_cancel.clicked.connect(self.reject)
        btn_layout.addWidget(btn_cancel)
        
        layout.addWidget(btn_container)
        
        return btn_ok, btn_cancel
    
    def show_centered(self, parent=None) -> int:
        """
        Показать диалог в центре родительского окна
        
        Args:
            parent: Родительское окно (опционально)
            
        Returns:
            Результат exec()
        """
        if parent:
            # Центрируем относительно родителя
            parent_geo = parent.geometry()
            x = parent_geo.x() + (parent_geo.width() - self.width()) // 2
            y = parent_geo.y() + (parent_geo.height() - self.height()) // 2
            self.move(x, y)
        
        return self.exec()
