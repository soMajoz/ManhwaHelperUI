# -*- coding: utf-8 -*-
"""
Оверлей для рисования полупрозрачных зелёных линий от строк редакта к баблам.
События мыши проходят сквозь оверлей (WA_TransparentForMouseEvents), чтобы не блокировать клики.
Удаление связи: ПКМ по строке в панели редакта → «Удалить связь». Ручное связывание: выбрать бабл, затем клик по строке.
"""

from PyQt6.QtWidgets import QWidget
from PyQt6.QtCore import Qt, QPoint, QRect, pyqtSignal
from PyQt6.QtGui import QPainter, QColor, QPen
from PyQt6 import sip


class RedaktConnectorOverlay(QWidget):
    """Рисует линии от панели редакта к баблам. Не перехватывает мышь — клики проходят к виджетам под ним."""
    link_removed = pyqtSignal(int, int)  # bubble_id, redakt_index (для контекстного меню в панели)

    def __init__(self, parent=None, redakt_panel=None, canvas=None):
        super().__init__(parent)
        self._redakt_panel = redakt_panel
        self._canvas = canvas
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setAutoFillBackground(False)
        self.setStyleSheet("background: transparent;")

    def set_panel_and_canvas(self, redakt_panel, canvas):
        self._redakt_panel = redakt_panel
        self._canvas = canvas

    def paintEvent(self, event):
        painter = QPainter(self)
        try:
            if not self._redakt_panel or not self._canvas:
                return

            try:
                triples = self._redakt_panel.get_matched_line_global_rects()
            except Exception:
                return

            if not triples:
                return

            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

            # Рисовать только поверх канваса — не поверх верхних кнопок (Clear, Export, OCR)
            try:
                top_left = self.mapFromGlobal(self._canvas.mapToGlobal(self._canvas.rect().topLeft()))
                canvas_rect = QRect(top_left, self._canvas.size())
                painter.setClipRect(canvas_rect)
            except Exception:
                pass

            pen = QPen(QColor(90, 210, 220, 230))
            pen.setWidth(2)
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)

            # FIX (0xC0000005): Обернуть геометрию в try-except и проверять sip.isdeleted.
            if sip.isdeleted(self._redakt_panel) or sip.isdeleted(self._canvas):
                return

            for bubble_id, redakt_index, line_rect in triples:
                bubble_rect = self._canvas.get_bubble_global_rect(bubble_id)
                if bubble_rect is None:
                    continue
                start = self.mapFromGlobal(QPoint(line_rect.left(), line_rect.center().y()))
                end = self.mapFromGlobal(QPoint(bubble_rect.right(), bubble_rect.center().y()))
                painter.drawLine(start, end)
        except (RuntimeError, AttributeError):
            pass
        finally:
            painter.end()
