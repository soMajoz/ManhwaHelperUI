# -*- coding: utf-8 -*-
"""
Redakt Panel — интерактивная панель справа при загруженном редакте.
Строки редакта: синие (соотнесённые), красные (пройденные), тёмные (ещё не участвуют).
Сворачиваемая шторка в стиле Photoshop: плавная анимация, таб-стрип с кнопкой.
"""

from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QScrollArea, QFrame, QLabel,
    QPushButton, QSizePolicy, QMenu, QApplication
)
from PyQt6.QtCore import Qt, QPropertyAnimation, QEasingCurve, QParallelAnimationGroup, QRect, pyqtSignal, QEvent
from PyQt6.QtGui import QFont, QAction
from typing import Union


def _key_sequence_to_modifier_mask(seq_str: str) -> Qt.KeyboardModifier:
    """Преобразовать строку комбинации клавиш (напр. 'Shift', 'Ctrl+Alt') в маску модификаторов для проверки ЛКМ."""
    if not (seq_str or seq_str.strip()):
        return Qt.KeyboardModifier.ShiftModifier
    mask = Qt.KeyboardModifier.NoModifier
    mapping = {
        "shift": Qt.KeyboardModifier.ShiftModifier,
        "ctrl": Qt.KeyboardModifier.ControlModifier,
        "control": Qt.KeyboardModifier.ControlModifier,
        "alt": Qt.KeyboardModifier.AltModifier,
        "meta": Qt.KeyboardModifier.MetaModifier,
        "win": Qt.KeyboardModifier.MetaModifier,
    }
    for part in seq_str.split("+"):
        key = part.strip().lower()
        if key in mapping:
            mask = mask | mapping[key]
    return mask if mask != Qt.KeyboardModifier.NoModifier else Qt.KeyboardModifier.ShiftModifier


# Состояния строки: matched, passed, unused
STATE_MATCHED = "matched"
STATE_PASSED = "passed"
STATE_UNUSED = "unused"

PANEL_CONTENT_WIDTH = 280
TAB_STRIP_WIDTH = 32
ANIM_DURATION_MS = 280


class RedaktLineRow(QFrame):
    """Одна строка редакта: без разделителей, аккуратная типографика (Photoshop-like). Клик — ручное связывание с выбранным баблом."""
    clicked = pyqtSignal(int)  # redakt_index
    link_remove_requested = pyqtSignal(int, int)  # redakt_index, bubble_id
    add_above_requested = pyqtSignal(int)  # redakt_index
    add_below_requested = pyqtSignal(int)  # redakt_index
    edit_requested = pyqtSignal(int, str)  # redakt_index, current_text
    delete_requested = pyqtSignal(int)  # redakt_index
    unmark_passed_requested = pyqtSignal(int)  # redakt_index — снять красную пометку

    def __init__(self, index: int, text: str, state: str, bubble_id=None, parent=None, panel=None):
        super().__init__(parent)
        self.index = index
        self.state = state
        self.bubble_id = bubble_id
        self._panel = panel  # RedaktPanelWidget для режима «модификатор + ЛКМ провести — удалять»
        self._raw_text = text or ""
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setMinimumHeight(0)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFrameShape(QFrame.Shape.NoFrame)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(14, 10, 14, 10)
        layout.setSpacing(0)
        display_text = self._raw_text.strip() or "(пусто)"
        self.label = QLabel(display_text)
        self.label.setWordWrap(True)
        self.label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        font = QFont("Segoe UI", 11)
        font.setStyleHint(QFont.StyleHint.SansSerif)
        self.label.setFont(font)
        self.label.setMinimumHeight(22)
        layout.addWidget(self.label)
        self._apply_state_style()

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            if self._panel and (event.modifiers() & self._panel._erase_modifier) == self._panel._erase_modifier:
                self._panel._start_erase_drag(self.index)
                event.accept()
                return
            self.clicked.emit(self.index)
        super().mousePressEvent(event)

    def contextMenuEvent(self, event):
        menu = QMenu(self)
        add_above = QAction("Добавить пустую строку сверху", self)
        add_above.triggered.connect(lambda: self.add_above_requested.emit(self.index))
        menu.addAction(add_above)
        add_below = QAction("Добавить пустую строку внизу", self)
        add_below.triggered.connect(lambda: self.add_below_requested.emit(self.index))
        menu.addAction(add_below)
        menu.addSeparator()
        edit_act = QAction("Редактировать строку", self)
        edit_act.triggered.connect(lambda: self.edit_requested.emit(self.index, self._raw_text))
        menu.addAction(edit_act)
        delete_act = QAction("Удалить строку", self)
        delete_act.triggered.connect(lambda: self.delete_requested.emit(self.index))
        menu.addAction(delete_act)
        if self.state == STATE_PASSED:
            menu.addSeparator()
            unmark_act = QAction("Снять пометку (красную)", self)
            unmark_act.triggered.connect(lambda: self.unmark_passed_requested.emit(self.index))
            menu.addAction(unmark_act)
        if self.state == STATE_MATCHED and self.bubble_id is not None:
            menu.addSeparator()
            remove_act = QAction("Удалить связь", self)
            remove_act.triggered.connect(lambda: self.link_remove_requested.emit(self.index, self.bubble_id))
            menu.addAction(remove_act)
        menu.exec(event.globalPos())

    def _apply_state_style(self):
        # Единый фон: подсветка при наведении на всю строку (без выреза), QLabel без своего фона. Линия слева — синий #0078D4 для соотнесённых (как у баблов).
        base = (
            "RedaktLineRow { border: none; border-left: 3px solid %s; background-color: #2B2B2B; min-height: 1em; } "
            "RedaktLineRow QLabel { color: %s; background: transparent; }"
        )
        # Одна и та же подсветка на всю строку — без «блока» вокруг текста
        hover = "RedaktLineRow:hover { background-color: #323232; }"
        if self.state == STATE_MATCHED:
            self.setStyleSheet((base % ("#0078D4", "#E8E8E8")) + hover)
        elif self.state == STATE_PASSED:
            self.setStyleSheet((base % ("#B43C3C", "#C0C0C0")) + hover)
        else:
            self.setStyleSheet((base % ("#404040", "#9A9A9A")) + hover)

    def set_state(self, state: str, bubble_id=None):
        self.state = state
        self.bubble_id = bubble_id
        self._apply_state_style()


class RedaktPanelWidget(QWidget):
    """Панель редакта справа: список строк + сворачиваемая шторка (Photoshop-like)."""
    panel_width_changed = pyqtSignal(int)
    line_clicked = pyqtSignal(int)  # redakt_index — клик по строке (для ручного связывания с выбранным баблом)
    line_link_remove_requested = pyqtSignal(int, int)  # redakt_index, bubble_id — пункт «Удалить связь» в контекстном меню
    line_add_above_requested = pyqtSignal(int)   # redakt_index — добавить пустую строку сверху
    line_add_below_requested = pyqtSignal(int)   # redakt_index — добавить пустую строку внизу
    line_edit_requested = pyqtSignal(int, str)   # redakt_index, current_text — редактировать строку
    line_delete_requested = pyqtSignal(int)      # redakt_index — удалить строку (контекстное меню)
    line_unmark_passed_requested = pyqtSignal(int)  # redakt_index — снять красную пометку
    line_mark_passed_requested = pyqtSignal(int)    # redakt_index — пометить строку красным (бинд + ЛКМ)
    erase_drag_started = pyqtSignal()             # начат режим «бинд + ЛКМ — помечать строки красным»
    erase_drag_ended = pyqtSignal()               # режим завершён — можно обновить панель

    def __init__(self, parent=None):
        super().__init__(parent)
        self._redakt_lines = []
        self._line_widgets = []
        self._collapsed = False
        self.setObjectName("redakt_panel")
        self.setMinimumWidth(TAB_STRIP_WIDTH)
        self.setMaximumWidth(TAB_STRIP_WIDTH + PANEL_CONTENT_WIDTH)
        self.setStyleSheet("""
            QWidget#redakt_panel {
                background-color: #323232;
                border-left: 1px solid #1A1A1A;
            }
        """)
        main_layout = QHBoxLayout(self)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        # Таб-стрип: узкая полоска с кнопкой сворачивания (Photoshop-like)
        self.tab_strip = QWidget()
        self.tab_strip.setObjectName("redakt_tab_strip")
        self.tab_strip.setFixedWidth(TAB_STRIP_WIDTH)
        self.tab_strip.setStyleSheet("""
            QWidget#redakt_tab_strip {
                background-color: #2B2B2B;
                border: 1px solid #1A1A1A;
                border-right: 1px solid #404040;
                border-top-left-radius: 6px;
                border-bottom-left-radius: 6px;
            }
        """)
        tab_layout = QVBoxLayout(self.tab_strip)
        tab_layout.setContentsMargins(4, 0, 4, 0)
        tab_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.btn_toggle = QPushButton("\u25B6")
        self.btn_toggle.setObjectName("redakt_toggle_btn")
        self.btn_toggle.setFixedSize(24, 48)
        self.btn_toggle.setFont(QFont("Segoe UI Symbol", 12, QFont.Weight.Bold))
        self.btn_toggle.setStyleSheet("""
            QPushButton#redakt_toggle_btn {
                background-color: transparent;
                color: #B0B0B0;
                border: none;
                border-radius: 4px;
            }
            QPushButton#redakt_toggle_btn:hover {
                background-color: #404040;
                color: #FFFFFF;
            }
            QPushButton#redakt_toggle_btn:pressed {
                background-color: #0078D4;
                color: #FFFFFF;
            }
        """)
        self.btn_toggle.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_toggle.setToolTip("Свернуть панель")
        self.btn_toggle.clicked.connect(self._toggle_collapsed)
        tab_layout.addWidget(self.btn_toggle)
        main_layout.addWidget(self.tab_strip, 0)

        # Контент: скролл со списком строк
        self.content_widget = QWidget()
        self.content_widget.setObjectName("redakt_panel_content")
        self.content_widget.setMinimumWidth(0)
        self.content_widget.setMaximumWidth(PANEL_CONTENT_WIDTH)
        self.content_widget.setStyleSheet("""
            QWidget#redakt_panel_content {
                background-color: #323232;
                border: 1px solid #1A1A1A;
                border-left: none;
                border-top-right-radius: 0;
                border-bottom-right-radius: 0;
            }
        """)
        content_layout = QVBoxLayout(self.content_widget)
        content_layout.setContentsMargins(0, 10, 0, 10)
        content_layout.setSpacing(0)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setAlignment(Qt.AlignmentFlag.AlignTop)  # контент прижат к верху — скролл не уходит выше первой строки
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll.setStyleSheet("QScrollArea { background: transparent; border: none; }")
        self.list_container = QWidget()
        self.list_container.setStyleSheet("background-color: #2B2B2B;")  # единый фон, без просветов между строками
        self.list_layout = QVBoxLayout(self.list_container)
        self.list_layout.setContentsMargins(0, 0, 0, 4)  # без верхнего отступа
        self.list_layout.setSpacing(0)  # без зазоров — нет белых линий
        self.list_layout.setAlignment(Qt.AlignmentFlag.AlignTop)  # строки с верха, без лишнего пространства сверху
        self.scroll.setWidget(self.list_container)
        content_layout.addWidget(self.scroll)
        main_layout.addWidget(self.content_widget, 1)

        # Одна плавная анимация по maximumWidth; minimumWidth синхронно через группу
        self._anim_max = QPropertyAnimation(self.content_widget, b"maximumWidth")
        self._anim_max.setDuration(ANIM_DURATION_MS)
        self._anim_max.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._anim_min = QPropertyAnimation(self.content_widget, b"minimumWidth")
        self._anim_min.setDuration(ANIM_DURATION_MS)
        self._anim_min.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._group = QParallelAnimationGroup(self)
        self._group.addAnimation(self._anim_max)
        self._group.addAnimation(self._anim_min)
        self._group.finished.connect(self._on_anim_finished)
        # Во время анимации постоянно сообщаем ширину — окно перепозиционирует панель без дёргания
        self._anim_max.valueChanged.connect(self._on_anim_value_changed)

        self._erase_drag = False
        self._erase_drag_deleted = set()
        self._erase_modifier = Qt.KeyboardModifier.ShiftModifier

    def set_erase_modifier(self, modifier: Union[Qt.KeyboardModifier, str]):
        """Задать модификатор/комбинацию для режима удаления строк (строка напр. 'Shift' или 'Ctrl+Alt')."""
        if isinstance(modifier, str):
            self._erase_modifier = _key_sequence_to_modifier_mask(modifier)
        else:
            self._erase_modifier = modifier

    def _start_erase_drag(self, first_index: int):
        """Включить режим «бинд + ЛКМ — помечать строки красным». first_index — строка, по которой кликнули (пометить сразу)."""
        self._erase_drag = True
        self._erase_drag_deleted = {first_index}
        self.line_mark_passed_requested.emit(first_index)
        QApplication.instance().installEventFilter(self)
        self.erase_drag_started.emit()

    def eventFilter(self, obj, event):
        if getattr(self, "_erase_drag", False):
            if event.type() == QEvent.Type.MouseMove:
                pos = event.globalPosition().toPoint()
                w = QApplication.widgetAt(pos)
                while w and w != self:
                    if isinstance(w, RedaktLineRow):
                        idx = w.index
                        if idx not in self._erase_drag_deleted:
                            self._erase_drag_deleted.add(idx)
                            self.line_mark_passed_requested.emit(idx)
                        break
                    w = w.parentWidget() if hasattr(w, "parentWidget") and w.parentWidget() else None
            elif event.type() == QEvent.Type.MouseButtonRelease and event.button() == Qt.MouseButton.LeftButton:
                self._erase_drag = False
                QApplication.instance().removeEventFilter(self)
                self.erase_drag_ended.emit()
        return super().eventFilter(obj, event)

    def _on_anim_value_changed(self, value):
        try:
            w = TAB_STRIP_WIDTH + int(value)
            self.panel_width_changed.emit(w)
        except (TypeError, ValueError):
            pass

    def _on_anim_finished(self):
        w = TAB_STRIP_WIDTH + (0 if self._collapsed else PANEL_CONTENT_WIDTH)
        self.panel_width_changed.emit(w)

    def _toggle_collapsed(self):
        self._collapsed = not self._collapsed
        if self._collapsed:
            self._anim_max.setStartValue(PANEL_CONTENT_WIDTH)
            self._anim_max.setEndValue(0)
            self._anim_min.setStartValue(PANEL_CONTENT_WIDTH)
            self._anim_min.setEndValue(0)
            self.btn_toggle.setText("\u25C0")
            self.btn_toggle.setToolTip("Развернуть панель")
        else:
            self._anim_max.setStartValue(0)
            self._anim_max.setEndValue(PANEL_CONTENT_WIDTH)
            self._anim_min.setStartValue(0)
            self._anim_min.setEndValue(PANEL_CONTENT_WIDTH)
            self.btn_toggle.setText("\u25B6")
            self.btn_toggle.setToolTip("Свернуть панель")
        self._group.stop()
        self._group.start()

    def set_redakt_lines(self, lines: list):
        """
        lines: список dict с ключами text, used, matched_bubble_id, passed.
        """
        self._redakt_lines = lines
        for w in self._line_widgets:
            w.deleteLater()
        self._line_widgets.clear()

        for i, item in enumerate(lines):
            text = (item.get("text") or "").strip()
            used = item.get("used", False)
            passed = item.get("passed", False)
            bubble_id = item.get("matched_bubble_id")
            if passed:
                state = STATE_PASSED
            elif used and bubble_id is not None:
                state = STATE_MATCHED
            else:
                state = STATE_UNUSED
            row = RedaktLineRow(i, text, state, bubble_id, self.list_container, panel=self)
            row.setToolTip("Click to link this line to the selected bubble (select a bubble on canvas first)")
            row.clicked.connect(self.line_clicked.emit)
            row.link_remove_requested.connect(self.line_link_remove_requested.emit)
            row.add_above_requested.connect(self.line_add_above_requested.emit)
            row.add_below_requested.connect(self.line_add_below_requested.emit)
            row.edit_requested.connect(self.line_edit_requested.emit)
            row.delete_requested.connect(self.line_delete_requested.emit)
            row.unmark_passed_requested.connect(self.line_unmark_passed_requested.emit)
            self._line_widgets.append(row)
            self.list_layout.addWidget(row)
        # Без addStretch — высота контейнера = сумма высот строк, скролл не уходит выше первой строки

    def get_matched_line_global_rects(self) -> list:
        """Возвращает список (bubble_id, redakt_index, QRect в глобальных координатах) для соотнесённых строк."""
        result = []
        for w in self._line_widgets:
            if w.bubble_id is None or w.state != STATE_MATCHED:
                continue
            if not w.isVisible():
                continue
            try:
                top_left = w.mapToGlobal(w.rect().topLeft())
                result.append((w.bubble_id, w.index, QRect(top_left.x(), top_left.y(), w.width(), w.height())))
            except Exception:
                pass
        return result

    def set_collapsed(self, collapsed: bool):
        if self._collapsed == collapsed:
            return
        self._toggle_collapsed()
