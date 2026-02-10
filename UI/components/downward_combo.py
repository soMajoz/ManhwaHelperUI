# -*- coding: utf-8 -*-
"""
DownwardComboBox — QComboBox с выпадающим списком, всегда открывающимся вниз.
Используется для OCR, Preset и прочих комбобоксов, чтобы меню не открывалось вверх.
Ширина попапа задаётся до показа, чтобы при первом открытии надписи не обрезались.
"""

from PyQt6.QtWidgets import QComboBox, QApplication
from PyQt6.QtCore import QTimer, QPoint
from PyQt6.QtCore import Qt


class DownwardComboBox(QComboBox):
    """QComboBox, у которого выпадающий список всегда открывается вниз."""

    def showPopup(self):
        self._ensure_popup_width()
        # Показать все пункты без вертикального скролла, если их немного
        self.setMaxVisibleItems(max(self.count(), self.maxVisibleItems()))
        super().showPopup()
        QTimer.singleShot(0, self._reposition_popup_down)

    def _content_width(self):
        """Ширина по содержимому (текст + отступы), не шире чем нужно."""
        fm = self.fontMetrics()
        max_w = 0
        for i in range(self.count()):
            text = self.itemText(i) or ""
            w = fm.horizontalAdvance(text)
            if w > max_w:
                max_w = w
        padding = 32
        return max_w + padding

    def _ensure_popup_width(self):
        """Ширина списка не меньше комбобокса и не меньше содержимого."""
        view = self.view()
        if not view:
            return
        w = max(self.width(), self._content_width())
        view.setMinimumWidth(w)

    def _reposition_popup_down(self):
        view = self.view()
        popup = None
        if view and view.parent():
            popup = view.parent()
        if not popup or not popup.isVisible():
            popup = QApplication.activePopupWidget()
        if popup and popup.isVisible():
            content_w = self._content_width()
            combo_w = self.width()
            w = max(combo_w, content_w)
            bottom_left = self.mapToGlobal(QPoint(0, self.height()))
            # Небольшая компенсация выравнивания текста (список чуть левее из-за padding)
            popup_x = bottom_left.x() - 2
            popup.move(popup_x, bottom_left.y())
            popup.setStyleSheet(
                "background-color: #323232; border: 1px solid #1A1A1A; border-radius: 8px;"
            )
            view.setMinimumWidth(w)
            popup.setMinimumWidth(w)
            popup.setFixedWidth(w)
            # Скролл только когда пунктов больше, чем влезает; высота попапа по содержимому
            view.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
            n = self.count()
            if n > 0:
                # Стиль пунктов: min-height 24px + padding 6px сверху/снизу = ~36px на строку
                row_h = view.sizeHintForRow(0) if view.sizeHintForRow(0) > 0 else 36
                frame_padding = 24
                content_h = n * row_h + frame_padding
                max_h = min(content_h, 400)
                popup.setFixedHeight(max_h)
                view.setMinimumHeight(n * row_h)
