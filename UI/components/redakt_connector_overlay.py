# -*- coding: utf-8 -*-
"""
Оверлей для рисования полупрозрачных зелёных линий от строк редакта к баблам.
События мыши проходят сквозь оверлей (WA_TransparentForMouseEvents), чтобы не блокировать клики.
Удаление связи: ПКМ по строке в панели редакта → «Удалить связь». Ручное связывание: выбрать бабл, затем клик по строке.
"""

from PyQt6.QtWidgets import QWidget
from PyQt6.QtCore import Qt, QPoint, QRect, pyqtSignal
from PyQt6.QtGui import QPainter, QColor, QPen


class RedaktConnectorOverlay(QWidget):
    """Рисует линии от панели редакта к баблам. Не перехватывает мышь — клики проходят к виджетам под ним."""
    link_removed = pyqtSignal(int, int)  # bubble_id, redakt_index (для контекстного меню в панели)

    def __init__(self, parent=None, redakt_panel=None, canvas=None):
        super().__init__(parent)
        self._redakt_panel = redakt_panel
        self._canvas = canvas
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, False)
        self.setStyleSheet("background: transparent;")

    def set_panel_and_canvas(self, redakt_panel, canvas):
        self._redakt_panel = redakt_panel
        self._canvas = canvas

    def paintEvent(self, event):
        super().paintEvent(event)
        if not self._redakt_panel or not self._canvas:
            return
        try:
            triples = self._redakt_panel.get_matched_line_global_rects()
        except Exception:
            return
        if not triples:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        # Рисовать только поверх канваса — не поверх верхних кнопок (Clear, Export, OCR)
        try:
            top_left = self.mapFromGlobal(self._canvas.mapToGlobal(self._canvas.rect().topLeft()))
            canvas_rect = QRect(top_left, self._canvas.size())
            painter.setClipRect(canvas_rect)
        except Exception:
            pass
        # Светлый бирюзовый — лучше видно на тёмном фоне, не сливаются
        pen = QPen(QColor(90, 210, 220, 230))
        pen.setWidth(2)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        for bubble_id, redakt_index, line_rect in triples:
            bubble_rect = self._canvas.get_bubble_global_rect(bubble_id)
            if bubble_rect is None:
                continue
            start = self.mapFromGlobal(QPoint(line_rect.left(), line_rect.center().y()))
            end = self.mapFromGlobal(QPoint(bubble_rect.right(), bubble_rect.center().y()))
            painter.drawLine(start, end)
        painter.end()
