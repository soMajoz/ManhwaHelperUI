# -*- coding: utf-8 -*-
"""
Toolbar Widget - Левая панель инструментов
Извлечено из MainWindow для соблюдения SRP
Принцип: Single Responsibility - только toolbar UI
"""

from PyQt6.QtWidgets import QFrame, QVBoxLayout, QPushButton, QButtonGroup
from PyQt6.QtCore import Qt, pyqtSignal
from UI.canvas.enums import ToolMode


class ToolbarWidget(QFrame):
    """
    Виджет левой панели инструментов (REFACTORED).
    Содержит только UI логику toolbar.
    """
    
    # Signals для коммуникации с родителем
    tool_changed = pyqtSignal(object)  # ToolMode
    undo_requested = pyqtSignal()
    redo_requested = pyqtSignal()
    settings_requested = pyqtSignal()
    redakt_filters_requested = pyqtSignal()
    open_preset_editor_requested = pyqtSignal()
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedWidth(60)
        self.setObjectName("toolbar")
        self.setStyleSheet("""
            QFrame#toolbar {
                background-color: #323232;
                border-right: 1px solid #1A1A1A;
            }
            QPushButton {
                background-color: transparent;
                border: none;
                border-radius: 4px;
                color: #E0E0E0;
                font-size: 22px;
                padding: 8px;
                margin: 3px 6px;
                min-height: 40px;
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
        """)
        
        self._setup_ui()
    
    def _setup_ui(self):
        """Создать UI элементы"""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 10, 0, 0)
        layout.setSpacing(10)
        layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        
        # Button Group для эксклюзивного выбора
        self.tools_group = QButtonGroup(self)
        self.tools_group.setExclusive(True)
        
        # === ИНСТРУМЕНТЫ ===
        
        # 1. Hand / View
        self.btn_view = QPushButton("✋")
        self.btn_view.setToolTip("View Mode (Hand) - Space")
        self.btn_view.setCheckable(True)
        self.btn_view.clicked.connect(lambda: self._on_tool_clicked(ToolMode.VIEW))
        layout.addWidget(self.btn_view)
        self.tools_group.addButton(self.btn_view)
        
        # 2. Select / Edit (по умолчанию)
        self.btn_edit = QPushButton("↖️")
        self.btn_edit.setToolTip("Edit Mode (Select) - V")
        self.btn_edit.setCheckable(True)
        self.btn_edit.setChecked(True)
        self.btn_edit.clicked.connect(lambda: self._on_tool_clicked(ToolMode.EDIT))
        layout.addWidget(self.btn_edit)
        self.tools_group.addButton(self.btn_edit)
        
        # 3. Create Box
        self.btn_create = QPushButton("➕")
        self.btn_create.setToolTip("Create Bubble (Box) - R")
        self.btn_create.setCheckable(True)
        self.btn_create.clicked.connect(lambda: self._on_tool_clicked(ToolMode.CREATE))
        layout.addWidget(self.btn_create)
        self.tools_group.addButton(self.btn_create)
        
        # 4. Sniper Mode
        self.btn_sniper = QPushButton("🎯")
        self.btn_sniper.setToolTip("Sniper Mode (Save Crop for Training)")
        self.btn_sniper.setCheckable(True)
        self.btn_sniper.clicked.connect(lambda: self._on_tool_clicked(ToolMode.SNIPER))
        layout.addWidget(self.btn_sniper)
        self.tools_group.addButton(self.btn_sniper)
        
        # === UNDO / REDO ===
        
        self.btn_undo = QPushButton("↩️")
        self.btn_undo.setToolTip("Undo (Ctrl+Z)")
        self.btn_undo.clicked.connect(lambda: self.undo_requested.emit())
        layout.addWidget(self.btn_undo)
        
        self.btn_redo = QPushButton("↪️")
        self.btn_redo.setToolTip("Redo (Ctrl+Shift+Z)")
        self.btn_redo.clicked.connect(lambda: self.redo_requested.emit())
        layout.addWidget(self.btn_redo)
        
        layout.addStretch()
        
        # === ФИЛЬТРЫ РЕДАКТА / ПРЕСЕТЫ / НАСТРОЙКИ (внизу) ===
        self.btn_redakt_filters = QPushButton("📋")
        self.btn_redakt_filters.setToolTip("Фильтры редакта (пометка красным при загрузке)")
        self.btn_redakt_filters.clicked.connect(lambda: self.redakt_filters_requested.emit())
        layout.addWidget(self.btn_redakt_filters)
        
        self.btn_presets = QPushButton("📝")
        self.btn_presets.setToolTip("Редактор пресетов (параметры для Photoshop)")
        self.btn_presets.clicked.connect(lambda: self.open_preset_editor_requested.emit())
        layout.addWidget(self.btn_presets)
        
        self.btn_settings = QPushButton("⚙️")
        self.btn_settings.setObjectName("toolbar_settings_btn")
        self.btn_settings.setToolTip("Настройки")
        self.btn_settings.clicked.connect(self._on_settings_clicked)
        layout.addWidget(self.btn_settings)
    
    def _on_tool_clicked(self, tool_mode: ToolMode):
        """
        Обработка клика на инструмент
        
        Args:
            tool_mode: Режим инструмента
        """
        self.tool_changed.emit(tool_mode)

    def _on_settings_clicked(self):
        """Открыть настройки по кнопке в тулбаре."""
        self.settings_requested.emit()
    
    def set_active_tool(self, tool_mode: ToolMode):
        """
        Установить активный инструмент программно
        
        Args:
            tool_mode: Режим для активации
        """
        button_map = {
            ToolMode.VIEW: self.btn_view,
            ToolMode.EDIT: self.btn_edit,
            ToolMode.CREATE: self.btn_create,
            ToolMode.SNIPER: self.btn_sniper,
        }
        
        button = button_map.get(tool_mode)
        if button:
            button.setChecked(True)
