# -*- coding: utf-8 -*-
"""
Photoshop-like notification dialog: dark theme, readable text, styled OK button.
Replaces system QMessageBox for info/warning/error.
"""

from PyQt6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QFrame, QWidget
)
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QFont
from UI.theme import apply_dark_title_bar

# Типы уведомлений
LEVEL_INFO = "info"
LEVEL_WARNING = "warning"
LEVEL_ERROR = "error"
LEVEL_CRITICAL = "critical"


# Стили в духе Photoshop: тёмный фон, контрастный текст, акцентные кнопки
_DIALOG_CSS = """
    QDialog {
        background-color: #2b2b2b;
        color: #e8e8e8;
    }
    QFrame#notification_frame {
        background-color: #323232;
        border: 1px solid #404040;
        border-radius: 6px;
    }
    QLabel#title_label {
        color: #ffffff;
        font-size: 13px;
        font-weight: bold;
    }
    QLabel#message_label {
        color: #d0d0d0;
        font-size: 12px;
    }
    QPushButton#ok_button {
        background-color: #404040;
        color: #ffffff;
        border: 1px solid #555555;
        border-radius: 4px;
        padding: 8px 20px;
        font-size: 12px;
        min-width: 80px;
    }
    QPushButton#ok_button:hover {
        background-color: #505050;
        border-color: #0078d4;
    }
    QPushButton#ok_button:pressed {
        background-color: #363636;
    }
"""
_BUTTON_ACCENT_CSS = """
    QPushButton#ok_button {
        background-color: #0078d4;
        border-color: #106ebe;
    }
    QPushButton#ok_button:hover {
        background-color: #1084d8;
        border-color: #0078d4;
    }
"""
_BUTTON_WARNING_CSS = """
    QPushButton#ok_button {
        background-color: #c45a11;
        border-color: #a0480e;
    }
    QPushButton#ok_button:hover {
        background-color: #d46a1a;
        border-color: #c45a11;
    }
"""
_BUTTON_ERROR_CSS = """
    QPushButton#ok_button {
        background-color: #c42b1c;
        border-color: #a02418;
    }
    QPushButton#ok_button:hover {
        background-color: #d43828;
        border-color: #c42b1c;
    }
"""

# Иконки (Unicode) и заголовки по умолчанию
_LEVEL_CONFIG = {
    LEVEL_INFO: ("ℹ", "Info", _DIALOG_CSS),
    LEVEL_WARNING: ("⚠", "Warning", _DIALOG_CSS + _BUTTON_WARNING_CSS),
    LEVEL_ERROR: ("✕", "Error", _DIALOG_CSS + _BUTTON_ERROR_CSS),
    LEVEL_CRITICAL: ("✕", "Error", _DIALOG_CSS + _BUTTON_ERROR_CSS),
}


class NotificationDialog(QDialog):
    """
    Модальное уведомление в стиле Photoshop: тёмный фон, читаемый текст, одна кнопка OK.
    """

    def __init__(self, title: str, message: str, level: str = LEVEL_WARNING, parent=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setModal(True)
        self.setMinimumWidth(380)
        self.setMaximumWidth(520)

        icon_char, default_title, style = _LEVEL_CONFIG.get(
            level, _LEVEL_CONFIG[LEVEL_WARNING]
        )
        if not title:
            title = default_title

        self.setStyleSheet(style)

        layout = QVBoxLayout(self)
        layout.setSpacing(0)
        layout.setContentsMargins(0, 0, 0, 0)

        frame = QFrame()
        frame.setObjectName("notification_frame")
        frame_layout = QVBoxLayout(frame)
        frame_layout.setContentsMargins(20, 16, 20, 16)
        frame_layout.setSpacing(12)

        # Верхняя строка: иконка + заголовок
        header = QWidget()
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(0, 0, 0, 0)
        header_layout.setSpacing(12)

        icon_label = QLabel(icon_char)
        icon_label.setStyleSheet(
            "color: #909090; font-size: 22px; font-weight: bold;"
        )
        icon_label.setFixedWidth(28)
        header_layout.addWidget(icon_label)

        title_label = QLabel(title)
        title_label.setObjectName("title_label")
        title_label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        header_layout.addWidget(title_label, 1)
        frame_layout.addWidget(header)

        # Сообщение (с отступом под иконку)
        msg_wrap = QWidget()
        msg_layout = QHBoxLayout(msg_wrap)
        msg_layout.setContentsMargins(0, 0, 0, 0)
        msg_layout.setSpacing(12)
        msg_layout.addSpacing(28)
        message_label = QLabel(message)
        message_label.setObjectName("message_label")
        message_label.setWordWrap(True)
        message_label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        message_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        msg_layout.addWidget(message_label, 1)
        frame_layout.addWidget(msg_wrap)

        # Кнопка OK справа
        btn_row = QWidget()
        btn_layout = QHBoxLayout(btn_row)
        btn_layout.setContentsMargins(0, 8, 0, 0)
        btn_layout.setSpacing(8)
        btn_layout.addStretch()
        ok_btn = QPushButton("OK")
        ok_btn.setObjectName("ok_button")
        ok_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        ok_btn.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        ok_btn.clicked.connect(self.accept)
        btn_layout.addWidget(ok_btn)
        frame_layout.addWidget(btn_row)

        layout.addWidget(frame)

        # Фокус на кнопке по умолчанию
        ok_btn.setDefault(True)
        ok_btn.setAutoDefault(True)

    def showEvent(self, event):
        super().showEvent(event)
        apply_dark_title_bar(self)
        parent = self.parent()
        if parent and hasattr(parent, "geometry"):
            geo = parent.geometry()
            x = geo.x() + max(0, (geo.width() - self.width()) // 2)
            y = geo.y() + max(0, (geo.height() - self.height()) // 2)
            self.move(x, y)


def show_notification(parent, title: str, message: str, level: str = LEVEL_WARNING) -> None:
    """
    Показать модальное уведомление в стиле Photoshop и дождаться закрытия.

    Args:
        parent: Родительское окно (для центрирования).
        title: Заголовок диалога.
        message: Текст сообщения.
        level: Один из LEVEL_INFO, LEVEL_WARNING, LEVEL_ERROR, LEVEL_CRITICAL.
    """
    dlg = NotificationDialog(title=title, message=message, level=level, parent=parent)
    dlg.exec()
