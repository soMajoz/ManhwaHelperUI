# -*- coding: utf-8 -*-
"""
Redakt Panel - интерактивная правая шторка со строками редакта.
Поддерживает:
- ручное связывание строки с выбранной детекцией,
- multiselect в стиле Windows (Ctrl/Shift),
- merge выделенных строк,
- Backspace: удалить связь или строку.
"""

from typing import Union

from PyQt6 import sip
from PyQt6.QtCore import (
    QEasingCurve,
    QEvent,
    QParallelAnimationGroup,
    QPropertyAnimation,
    QRect,
    Qt,
    pyqtSignal,
)
from PyQt6.QtGui import QAction, QCursor, QFont
from PyQt6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMenu,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)


def _key_sequence_to_modifier_mask(seq_str: str) -> Qt.KeyboardModifier:
    if not (seq_str or "").strip():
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


STATE_MATCHED = "matched"
STATE_PASSED = "passed"
STATE_UNUSED = "unused"

PANEL_CONTENT_WIDTH = 280
TAB_STRIP_WIDTH = 32
ANIM_DURATION_MS = 280


class RedaktLineRow(QFrame):
    def __init__(self, index: int, text: str, state: str, bubble_id=None, parent=None, panel=None):
        super().__init__(parent)
        self.index = index
        self.state = state
        self.bubble_id = bubble_id
        self._panel = panel
        self._raw_text = text or ""
        self._selected = False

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
        if self._panel:
            self._panel.setFocus(Qt.FocusReason.MouseFocusReason)

        if event.button() == Qt.MouseButton.LeftButton and self._panel:
            if (event.modifiers() & self._panel._erase_modifier) == self._panel._erase_modifier:
                self._panel._start_erase_drag(self.index)
                event.accept()
                return
            self._panel.handle_row_click(self.index, event.modifiers())
            event.accept()
            return

        super().mousePressEvent(event)

    def contextMenuEvent(self, event):
        if self._panel:
            self._panel.setFocus(Qt.FocusReason.MouseFocusReason)
            self._panel.show_row_context_menu(self.index, event.globalPos())
            event.accept()
            return
        super().contextMenuEvent(event)

    def set_state(self, state: str, bubble_id=None):
        self.state = state
        self.bubble_id = bubble_id
        self._apply_state_style()

    def set_selected(self, selected: bool):
        self._selected = bool(selected)
        self._apply_state_style()

    def _apply_state_style(self):
        if self.state == STATE_MATCHED:
            border_color = "#0078D4"
            text_color = "#E8E8E8"
        elif self.state == STATE_PASSED:
            border_color = "#B43C3C"
            text_color = "#C0C0C0"
        else:
            border_color = "#404040"
            text_color = "#9A9A9A"

        if self._selected:
            background = "#1F4E79"
            hover = "#275E92"
        else:
            background = "#2B2B2B"
            hover = "#323232"

        self.setStyleSheet(
            "RedaktLineRow {"
            f" border: none; border-left: 3px solid {border_color};"
            f" background-color: {background}; min-height: 1em;"
            "} "
            "RedaktLineRow QLabel {"
            f" color: {text_color}; background: transparent;"
            "} "
            f"RedaktLineRow:hover {{ background-color: {hover}; }}"
        )


class RedaktPanelWidget(QWidget):
    panel_width_changed = pyqtSignal(int)
    line_clicked = pyqtSignal(int)
    line_link_remove_requested = pyqtSignal(int, int)
    lines_link_remove_requested = pyqtSignal(object)
    line_add_above_requested = pyqtSignal(int)
    line_add_below_requested = pyqtSignal(int)
    line_edit_requested = pyqtSignal(int, str)
    line_delete_requested = pyqtSignal(int)
    lines_delete_requested = pyqtSignal(object)
    line_unmark_passed_requested = pyqtSignal(int)
    lines_unmark_passed_requested = pyqtSignal(object)
    line_mark_passed_requested = pyqtSignal(int)
    erase_drag_started = pyqtSignal()
    erase_drag_ended = pyqtSignal()
    merge_selected_requested = pyqtSignal(object)
    backspace_requested = pyqtSignal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._redakt_lines = []
        self._line_widgets = []
        self._collapsed = False
        self._erase_drag = False
        self._erase_drag_deleted = set()
        self._erase_modifier = Qt.KeyboardModifier.ShiftModifier
        self._selected_indices = []
        self._selection_anchor = None

        self.setObjectName("redakt_panel")
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMinimumWidth(TAB_STRIP_WIDTH)
        self.setMaximumWidth(TAB_STRIP_WIDTH + PANEL_CONTENT_WIDTH)
        self.setStyleSheet(
            """
            QWidget#redakt_panel {
                background-color: #323232;
                border-left: 1px solid #1A1A1A;
            }
            """
        )

        main_layout = QHBoxLayout(self)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        self.tab_strip = QWidget()
        self.tab_strip.setObjectName("redakt_tab_strip")
        self.tab_strip.setFixedWidth(TAB_STRIP_WIDTH)
        self.tab_strip.setStyleSheet(
            """
            QWidget#redakt_tab_strip {
                background-color: #2B2B2B;
                border: 1px solid #1A1A1A;
                border-right: 1px solid #404040;
                border-radius: 0px;
            }
            """
        )
        tab_layout = QVBoxLayout(self.tab_strip)
        tab_layout.setContentsMargins(4, 0, 4, 0)
        tab_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.btn_toggle = QPushButton(">")
        self.btn_toggle.setObjectName("redakt_toggle_btn")
        self.btn_toggle.setFixedSize(24, 48)
        self.btn_toggle.setStyleSheet(
            """
            QPushButton#redakt_toggle_btn {
                background-color: transparent;
                color: #FFFFFF;
                border: none;
                border-radius: 4px;
                padding: 0px;
                font-weight: bold;
                font-size: 14px;
                outline: none;
            }
            QPushButton#redakt_toggle_btn:focus {
                outline: none;
                border: none;
            }
            QPushButton#redakt_toggle_btn:hover {
                background-color: #404040;
                color: #FFFFFF;
            }
            QPushButton#redakt_toggle_btn:pressed {
                background-color: #0078D4;
                color: #FFFFFF;
            }
            """
        )
        self.btn_toggle.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_toggle.setToolTip("Свернуть панель")
        self.btn_toggle.clicked.connect(self._toggle_collapsed)
        tab_layout.addWidget(self.btn_toggle)
        main_layout.addWidget(self.tab_strip, 0)

        self.content_widget = QWidget()
        self.content_widget.setObjectName("redakt_panel_content")
        self.content_widget.setMinimumWidth(0)
        self.content_widget.setMaximumWidth(PANEL_CONTENT_WIDTH)
        self.content_widget.setStyleSheet(
            """
            QWidget#redakt_panel_content {
                background-color: #323232;
                border: 1px solid #1A1A1A;
                border-left: none;
                border-top-right-radius: 0;
                border-bottom-right-radius: 0;
            }
            """
        )
        content_layout = QVBoxLayout(self.content_widget)
        content_layout.setContentsMargins(0, 0, 0, 0)
        content_layout.setSpacing(0)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll.setStyleSheet("QScrollArea { background: transparent; border: none; }")

        self.list_container = QWidget()
        self.list_container.setStyleSheet("background-color: #2B2B2B;")
        self.list_layout = QVBoxLayout(self.list_container)
        self.list_layout.setContentsMargins(0, 0, 0, 0)
        self.list_layout.setSpacing(0)
        self.list_layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.scroll.setWidget(self.list_container)
        content_layout.addWidget(self.scroll)
        main_layout.addWidget(self.content_widget, 1)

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
        self._anim_max.valueChanged.connect(self._on_anim_value_changed)

    def set_erase_modifier(self, modifier: Union[Qt.KeyboardModifier, str]):
        if isinstance(modifier, str):
            self._erase_modifier = _key_sequence_to_modifier_mask(modifier)
        else:
            self._erase_modifier = modifier

    def get_selected_indices(self) -> list[int]:
        max_index = len(self._redakt_lines) - 1
        return [index for index in sorted(set(self._selected_indices)) if 0 <= index <= max_index]

    def handle_row_click(self, index: int, modifiers: Qt.KeyboardModifier):
        ctrl = bool(modifiers & Qt.KeyboardModifier.ControlModifier)
        shift = bool(modifiers & Qt.KeyboardModifier.ShiftModifier)

        if shift:
            anchor = self._selection_anchor if self._selection_anchor is not None else index
            left, right = sorted((anchor, index))
            self._set_selected_indices(list(range(left, right + 1)), anchor=anchor)
            return

        if ctrl:
            selected = set(self.get_selected_indices())
            if index in selected:
                selected.remove(index)
            else:
                selected.add(index)
            self._set_selected_indices(sorted(selected), anchor=index)
            return

        self._set_selected_indices([index], anchor=index)
        self.line_clicked.emit(index)

    def show_row_context_menu(self, index: int, global_pos):
        if index not in self.get_selected_indices():
            self._set_selected_indices([index], anchor=index)

        row = next((widget for widget in self._line_widgets if widget.index == index), None)
        if row is None:
            return

        selected_indices = self.get_selected_indices()
        multi_selected = len(selected_indices) > 1
        selected_rows = [widget for widget in self._line_widgets if widget.index in selected_indices]
        selected_matched = [widget for widget in selected_rows if widget.state == STATE_MATCHED and widget.bubble_id is not None]
        selected_passed = [widget for widget in selected_rows if widget.state == STATE_PASSED]

        menu = QMenu(self)

        add_above = QAction("Добавить пустую строку сверху", self)
        add_above.triggered.connect(lambda: self.line_add_above_requested.emit(index))
        menu.addAction(add_above)

        add_below = QAction("Добавить пустую строку снизу", self)
        add_below.triggered.connect(lambda: self.line_add_below_requested.emit(index))
        menu.addAction(add_below)

        menu.addSeparator()

        edit_act = QAction("Редактировать строку", self)
        edit_act.triggered.connect(lambda: self.line_edit_requested.emit(index, row._raw_text))
        edit_act.setEnabled(not multi_selected)
        menu.addAction(edit_act)

        delete_act = QAction("Удалить строку", self)
        delete_act.triggered.connect(lambda: self.line_delete_requested.emit(index))
        if multi_selected:
            try:
                delete_act.triggered.disconnect()
            except TypeError:
                pass
            delete_act.setText("Удалить выделенные строки")
            delete_act.triggered.connect(lambda: self.lines_delete_requested.emit(self.get_selected_indices()))
        menu.addAction(delete_act)

        if multi_selected:
            merge_act = QAction("Объединить выделенные строки в одну", self)
            merge_act.triggered.connect(lambda: self.merge_selected_requested.emit(self.get_selected_indices()))
            menu.addAction(merge_act)

        if selected_passed:
            menu.addSeparator()
            unmark_act = QAction("Снять пометку (красную)", self)
            unmark_act.triggered.connect(lambda: self.line_unmark_passed_requested.emit(index))
            if multi_selected:
                try:
                    unmark_act.triggered.disconnect()
                except TypeError:
                    pass
                unmark_act.setText("Снять пометку с выделенных строк")
                unmark_act.triggered.connect(lambda: self.lines_unmark_passed_requested.emit(self.get_selected_indices()))
            menu.addAction(unmark_act)

        if selected_matched:
            menu.addSeparator()
            remove_act = QAction("Удалить связь", self)
            remove_act.triggered.connect(lambda: self.line_link_remove_requested.emit(index, row.bubble_id))
            if multi_selected:
                try:
                    remove_act.triggered.disconnect()
                except TypeError:
                    pass
                remove_act.setText("Удалить связи у выделенных строк")
                remove_act.triggered.connect(lambda: self.lines_link_remove_requested.emit(self.get_selected_indices()))
            menu.addAction(remove_act)

        menu.exec(global_pos)

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Backspace:
            selected = self.get_selected_indices()
            if selected:
                self.backspace_requested.emit(selected)
                event.accept()
                return
        super().keyPressEvent(event)

    def _set_selected_indices(self, indices: list[int], anchor=None):
        normalized = [index for index in sorted(set(indices)) if 0 <= index < len(self._redakt_lines)]
        self._selected_indices = normalized
        if anchor is not None and 0 <= anchor < len(self._redakt_lines):
            self._selection_anchor = anchor
        elif not normalized:
            self._selection_anchor = None
        elif self._selection_anchor not in normalized:
            self._selection_anchor = normalized[-1]
        self._apply_selection_to_rows()

    def _apply_selection_to_rows(self):
        selected = set(self.get_selected_indices())
        for widget in self._line_widgets:
            if sip.isdeleted(widget):
                continue
            widget.set_selected(widget.index in selected)

    def _start_erase_drag(self, first_index: int):
        self._erase_drag = True
        self._erase_drag_deleted = {first_index}
        self.line_mark_passed_requested.emit(first_index)
        pos = QCursor.pos()
        local_pos = self.list_container.mapFromGlobal(pos)
        self._last_local_y = local_pos.y()
        QApplication.instance().installEventFilter(self)
        self.erase_drag_started.emit()

    def eventFilter(self, obj, event):
        if getattr(self, "_erase_drag", False):
            if event.type() == QEvent.Type.MouseMove:
                pos = event.globalPosition().toPoint()
                local_pos = self.list_container.mapFromGlobal(pos)
                current_y = local_pos.y()
                min_y = min(self._last_local_y, current_y)
                max_y = max(self._last_local_y, current_y)
                self._last_local_y = current_y

                for widget in self._line_widgets:
                    if sip.isdeleted(widget) or not widget.isVisible():
                        continue
                    geo = widget.geometry()
                    if geo.bottom() >= min_y and geo.top() <= max_y:
                        idx = widget.index
                        if idx not in self._erase_drag_deleted:
                            self._erase_drag_deleted.add(idx)
                            self.line_mark_passed_requested.emit(idx)

            elif event.type() == QEvent.Type.MouseButtonRelease and event.button() == Qt.MouseButton.LeftButton:
                self._erase_drag = False
                QApplication.instance().removeEventFilter(self)
                self.erase_drag_ended.emit()
        return super().eventFilter(obj, event)

    def _on_anim_value_changed(self, value):
        try:
            width = TAB_STRIP_WIDTH + int(value)
            self.panel_width_changed.emit(width)
        except (TypeError, ValueError):
            pass

    def _on_anim_finished(self):
        width = TAB_STRIP_WIDTH + (0 if self._collapsed else PANEL_CONTENT_WIDTH)
        self.panel_width_changed.emit(width)

    def _toggle_collapsed(self):
        self._collapsed = not self._collapsed
        if self._collapsed:
            self._anim_max.setStartValue(PANEL_CONTENT_WIDTH)
            self._anim_max.setEndValue(0)
            self._anim_min.setStartValue(PANEL_CONTENT_WIDTH)
            self._anim_min.setEndValue(0)
            self.btn_toggle.setText("<")
            self.btn_toggle.setToolTip("Развернуть панель")
        else:
            self._anim_max.setStartValue(0)
            self._anim_max.setEndValue(PANEL_CONTENT_WIDTH)
            self._anim_min.setStartValue(0)
            self._anim_min.setEndValue(PANEL_CONTENT_WIDTH)
            self.btn_toggle.setText(">")
            self.btn_toggle.setToolTip("Свернуть панель")
        self._group.stop()
        self._group.start()

    def set_redakt_lines(self, lines: list):
        self._redakt_lines = list(lines or [])
        old_selection = self.get_selected_indices()
        old_anchor = self._selection_anchor

        for widget in self._line_widgets:
            widget.deleteLater()
        self._line_widgets.clear()

        for index, item in enumerate(self._redakt_lines):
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

            row = RedaktLineRow(index, text, state, bubble_id, self.list_container, panel=self)
            row.setToolTip(
                "ЛКМ: связать с выбранной детекцией\n"
                "Ctrl+клик: добавить/убрать из выделения\n"
                "Shift+клик: выделить диапазон\n"
                "Backspace: удалить связь или строку"
            )
            self._line_widgets.append(row)
            self.list_layout.addWidget(row)

        max_index = len(self._redakt_lines) - 1
        restored_selection = [index for index in old_selection if 0 <= index <= max_index]
        restored_anchor = old_anchor if old_anchor is not None and 0 <= old_anchor <= max_index else None
        self._selected_indices = restored_selection
        self._selection_anchor = restored_anchor
        self._apply_selection_to_rows()

    def get_matched_line_global_rects(self) -> list:
        result = []
        for widget in self._line_widgets:
            if sip.isdeleted(widget):
                continue
            if widget.bubble_id is None or widget.state != STATE_MATCHED:
                continue
            if not widget.isVisible():
                continue
            try:
                top_left = widget.mapToGlobal(widget.rect().topLeft())
                result.append((widget.bubble_id, widget.index, QRect(top_left.x(), top_left.y(), widget.width(), widget.height())))
            except (RuntimeError, AttributeError):
                pass
        return result

    def set_collapsed(self, collapsed: bool):
        if self._collapsed == collapsed:
            return
        self._toggle_collapsed()
