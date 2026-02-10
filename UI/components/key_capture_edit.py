# -*- coding: utf-8 -*-
"""
Виджет задания комбинации клавиш: только по нажатию «Задать», с поддержкой только модификаторов (Shift, Ctrl+Alt и т.д.).
"""

from PyQt6.QtWidgets import QWidget, QHBoxLayout, QLineEdit, QPushButton, QApplication
from PyQt6.QtCore import Qt, QEvent
from PyQt6.QtGui import QKeySequence, QKeyEvent


def _key_event_to_sequence_string(event: QKeyEvent) -> str:
    """По ключевому событию собрать строку комбинации (в т.ч. только модификаторы)."""
    parts = []
    if event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
        parts.append("Shift")
    if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
        parts.append("Ctrl")
    if event.modifiers() & Qt.KeyboardModifier.AltModifier:
        parts.append("Alt")
    if event.modifiers() & Qt.KeyboardModifier.MetaModifier:
        parts.append("Meta")
    key = event.key()
    modifier_keys = (
        Qt.Key.Key_Shift, Qt.Key.Key_Control, Qt.Key.Key_Alt,
        Qt.Key.Key_Meta, Qt.Key.Key_AltGr,
    )
    if key and key != Qt.Key.Key_unknown and key not in modifier_keys:
        key_str = QKeySequence(key).toString()
        if key_str:
            parts.append(key_str)
    if not parts:
        return "Shift"
    return "+".join(parts)


class KeyCaptureEdit(QWidget):
    """
    Поле + кнопка «Задать». Комбинация записывается только после нажатия «Задать» и следующего нажатия клавиш.
    Поддерживаются комбинации только из модификаторов (Shift, Ctrl+Alt и т.д.).
    """

    def __init__(self, parent=None, dialog_for_filter=None):
        super().__init__(parent)
        self._capturing = False
        self._current_sequence = "Shift"

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        self._edit = QLineEdit()
        self._edit.setReadOnly(True)
        self._edit.setPlaceholderText("Нажмите «Задать», затем комбинацию")
        self._edit.setMinimumWidth(140)
        layout.addWidget(self._edit, 1)

        self._btn_set = QPushButton("Задать")
        self._btn_set.setFixedWidth(70)
        self._btn_set.clicked.connect(self._start_capture)
        layout.addWidget(self._btn_set)

    def _start_capture(self):
        if self._capturing:
            return
        self._capturing = True
        self._edit.setPlaceholderText("Нажмите комбинацию клавиш...")
        self._edit.clear()
        app = QApplication.instance()
        if app:
            app.installEventFilter(self)

    def eventFilter(self, obj, event):
        if not self._capturing:
            return super().eventFilter(obj, event)
        if event.type() == QEvent.Type.KeyPress:
            seq = _key_event_to_sequence_string(event)
            self._current_sequence = seq
            self._edit.setText(seq)
            self._edit.setPlaceholderText("")
            self._capturing = False
            app = QApplication.instance()
            if app:
                app.removeEventFilter(self)
            event.accept()
            return True
        return super().eventFilter(obj, event)

    def keySequenceString(self) -> str:
        return self._current_sequence or "Shift"

    def setKeySequenceString(self, s: str):
        self._current_sequence = (s or "Shift").strip() or "Shift"
        self._edit.setText(self._current_sequence)
        self._edit.setPlaceholderText("")
