# -*- coding: utf-8 -*-
"""
Toolbar Widget - левая панель инструментов.
Без emoji: используем векторные и системные иконки.
"""

from PyQt6.QtCore import QPointF, QSize, Qt, pyqtSignal
from PyQt6.QtGui import (
    QColor,
    QIcon,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QPolygonF,
)
from PyQt6.QtWidgets import QButtonGroup, QFrame, QPushButton, QStyle, QVBoxLayout

from UI.canvas.enums import ToolMode


class ToolbarWidget(QFrame):
    tool_changed = pyqtSignal(object)
    undo_requested = pyqtSignal()
    redo_requested = pyqtSignal()
    settings_requested = pyqtSignal()
    redakt_filters_requested = pyqtSignal()
    open_preset_editor_requested = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedWidth(60)
        self.setObjectName("toolbar")
        self.setStyleSheet(
            """
            QFrame#toolbar {
                background-color: #323232;
                border-right: 1px solid #1A1A1A;
            }
            QPushButton {
                background-color: transparent;
                border: none;
                border-radius: 4px;
                color: #E0E0E0;
                padding: 8px;
                margin: 3px 6px;
                min-height: 40px;
                outline: none;
            }
            QPushButton:focus {
                outline: none;
                border: none;
            }
            QPushButton:checked {
                background-color: #0078D4;
                color: #FFFFFF;
                border: 1px solid #1A1A1A;
            }
            QPushButton:hover {
                background-color: #525252;
                color: #FFFFFF;
            }
            QPushButton:pressed {
                background-color: #262626;
            }
            """
        )
        self._setup_ui()

    def _setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 10, 0, 0)
        layout.setSpacing(10)
        layout.setAlignment(Qt.AlignmentFlag.AlignTop)

        self.tools_group = QButtonGroup(self)
        self.tools_group.setExclusive(True)

        self.btn_view = self._make_tool_button(
            self._create_icon("view"),
            "View Mode (Hand) - Space",
            checkable=True,
        )
        self.btn_view.clicked.connect(lambda: self._on_tool_clicked(ToolMode.VIEW))
        layout.addWidget(self.btn_view)
        self.tools_group.addButton(self.btn_view)

        self.btn_edit = self._make_tool_button(
            self._create_icon("edit"),
            "Edit Mode (Select) - V",
            checkable=True,
        )
        self.btn_edit.setChecked(True)
        self.btn_edit.clicked.connect(lambda: self._on_tool_clicked(ToolMode.EDIT))
        layout.addWidget(self.btn_edit)
        self.tools_group.addButton(self.btn_edit)

        self.btn_create = self._make_tool_button(
            self._create_icon("create"),
            "Create Bubble - R",
            checkable=True,
        )
        self.btn_create.clicked.connect(lambda: self._on_tool_clicked(ToolMode.CREATE))
        layout.addWidget(self.btn_create)
        self.tools_group.addButton(self.btn_create)

        self.btn_sniper = self._make_tool_button(
            self._create_icon("sniper"),
            "Sniper Mode (Save Crop for Training)",
            checkable=True,
        )
        self.btn_sniper.clicked.connect(lambda: self._on_tool_clicked(ToolMode.SNIPER))
        layout.addWidget(self.btn_sniper)
        self.tools_group.addButton(self.btn_sniper)

        self.btn_undo = self._make_tool_button(
            self.style().standardIcon(QStyle.StandardPixmap.SP_ArrowBack),
            "Undo (Ctrl+Z)",
        )
        self.btn_undo.clicked.connect(lambda: self.undo_requested.emit())
        layout.addWidget(self.btn_undo)

        self.btn_redo = self._make_tool_button(
            self.style().standardIcon(QStyle.StandardPixmap.SP_ArrowForward),
            "Redo (Ctrl+Shift+Z)",
        )
        self.btn_redo.clicked.connect(lambda: self.redo_requested.emit())
        layout.addWidget(self.btn_redo)

        layout.addStretch()

        self.btn_redakt_filters = self._make_tool_button(
            self._create_icon("filter"),
            "Фильтры редакта",
        )
        self.btn_redakt_filters.clicked.connect(lambda: self.redakt_filters_requested.emit())
        layout.addWidget(self.btn_redakt_filters)

        self.btn_presets = self._make_tool_button(
            self._create_icon("preset"),
            "Редактор пресетов",
        )
        self.btn_presets.clicked.connect(lambda: self.open_preset_editor_requested.emit())
        layout.addWidget(self.btn_presets)

        self.btn_settings = self._make_tool_button(
            self.style().standardIcon(QStyle.StandardPixmap.SP_FileDialogDetailedView),
            "Настройки",
        )
        self.btn_settings.setObjectName("toolbar_settings_btn")
        self.btn_settings.clicked.connect(self._on_settings_clicked)
        layout.addWidget(self.btn_settings)

    def _make_tool_button(self, icon: QIcon, tooltip: str, checkable: bool = False) -> QPushButton:
        button = QPushButton("")
        button.setCheckable(checkable)
        button.setIcon(icon)
        button.setIconSize(QSize(22, 22))
        button.setToolTip(tooltip)
        return button

    def _create_icon(self, kind: str) -> QIcon:
        pixmap = QPixmap(24, 24)
        pixmap.fill(Qt.GlobalColor.transparent)

        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        pen = QPen(QColor("#E6E6E6"), 1.8)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        painter.setPen(pen)

        if kind == "view":
            painter.drawLine(12, 4, 12, 20)
            painter.drawLine(4, 12, 20, 12)
            painter.drawLine(12, 4, 9, 7)
            painter.drawLine(12, 4, 15, 7)
            painter.drawLine(12, 20, 9, 17)
            painter.drawLine(12, 20, 15, 17)
            painter.drawLine(4, 12, 7, 9)
            painter.drawLine(4, 12, 7, 15)
            painter.drawLine(20, 12, 17, 9)
            painter.drawLine(20, 12, 17, 15)
        elif kind == "edit":
            path = QPainterPath()
            path.moveTo(6, 4)
            path.lineTo(17, 12)
            path.lineTo(11, 13)
            path.lineTo(10, 20)
            path.lineTo(8, 19)
            path.lineTo(9, 12)
            path.closeSubpath()
            painter.fillPath(path, QColor("#E6E6E6"))
        elif kind == "create":
            painter.drawRect(5, 5, 14, 14)
            painter.drawLine(12, 8, 12, 16)
            painter.drawLine(8, 12, 16, 12)
        elif kind == "sniper":
            painter.drawEllipse(6, 6, 12, 12)
            painter.drawLine(12, 3, 12, 9)
            painter.drawLine(12, 15, 12, 21)
            painter.drawLine(3, 12, 9, 12)
            painter.drawLine(15, 12, 21, 12)
        elif kind == "filter":
            polygon = QPolygonF(
                [
                    QPointF(4, 5),
                    QPointF(20, 5),
                    QPointF(14, 12),
                    QPointF(14, 18),
                    QPointF(10, 20),
                    QPointF(10, 12),
                ]
            )
            painter.drawPolygon(polygon)
        elif kind == "preset":
            painter.drawLine(5, 7, 19, 7)
            painter.drawLine(5, 12, 19, 12)
            painter.drawLine(5, 17, 19, 17)
            painter.drawEllipse(8, 5, 4, 4)
            painter.drawEllipse(13, 10, 4, 4)
            painter.drawEllipse(10, 15, 4, 4)

        painter.end()
        return QIcon(pixmap)

    def _on_tool_clicked(self, tool_mode: ToolMode):
        self.tool_changed.emit(tool_mode)

    def _on_settings_clicked(self):
        self.settings_requested.emit()

    def set_active_tool(self, tool_mode: ToolMode):
        button_map = {
            ToolMode.VIEW: self.btn_view,
            ToolMode.EDIT: self.btn_edit,
            ToolMode.CREATE: self.btn_create,
            ToolMode.SNIPER: self.btn_sniper,
        }
        button = button_map.get(tool_mode)
        if button:
            button.setChecked(True)
