# -*- coding: utf-8 -*-
"""
Top Controls Widget - Верхняя панель управления
Извлечено из MainWindow для соблюдения SRP
Принцип: Single Responsibility - только top controls UI
"""

from PyQt6.QtWidgets import (QWidget, QHBoxLayout, QPushButton, QLabel,
                             QFrame, QStyleFactory, QStyle)
from UI.components.downward_combo import DownwardComboBox
from PyQt6.QtCore import Qt, pyqtSignal, QSettings
from PyQt6.QtGui import QFont
from UI.canvas.enums import AppMode


class TopControlsWidget(QWidget):
    """
    Виджет верхней панели управления (REFACTORED).
    Содержит кнопки сканирования, очистки, экспорта и настройки.
    """
    
    # Signals для коммуникации с MainWindow
    scan_requested = pyqtSignal()
    clean_requested = pyqtSignal()
    detect_styles_requested = pyqtSignal()
    build_mask_requested = pyqtSignal()
    load_redakt_requested = pyqtSignal()
    paste_redakt_vector_requested = pyqtSignal()
    clear_redakt_requested = pyqtSignal()
    export_requested = pyqtSignal()
    form_text_requested = pyqtSignal()
    center_text_requested = pyqtSignal()
    language_changed = pyqtSignal(str)
    preset_changed = pyqtSignal(str)
    open_preset_editor_requested = pyqtSignal()
    load_psd_folder_requested = pyqtSignal()        # PSD Folder Mode: загрузить папку
    app_mode_toggle_requested = pyqtSignal(object)  # AppMode — переключить режим приложения
    
    def __init__(self, preset_manager, ocr_langs: dict, settings: QSettings, parent=None):
        """
        Args:
            preset_manager: Менеджер пресетов стилей
            ocr_langs: Словарь доступных языков OCR
            settings: QSettings для сохранения состояния
            parent: Родительский виджет
        """
        super().__init__(parent)
        self.preset_manager = preset_manager
        self.ocr_langs = ocr_langs
        self.settings = settings
        self.setObjectName("top_controls")
        self._setup_ui()
    
    def _setup_ui(self):
        """Создать UI элементы"""
        layout = QHBoxLayout(self)
        layout.setContentsMargins(10, 5, 10, 5)
        layout.setSpacing(10)

        # === MODE TOGGLE (самая первая кнопка) ===
        self._add_mode_toggle(layout)
        self._add_separator(layout)

        # === MAIN ACTIONS ===
        self._add_main_action_buttons(layout)
        self._add_separator(layout)
        
        # === REDAKT ACTIONS ===
        self._add_redakt_buttons(layout)
        self._add_separator(layout)
        
        # === EXPORT ===
        self._add_export_button(layout)
        self._add_separator(layout)
        
        # === SETTINGS ===
        self._add_ocr_language_selector(layout)
        self._add_separator(layout)
        self._add_preset_selector(layout)
        
        layout.addStretch()

    # _add_navigation_buttons removed

    def _add_mode_toggle(self, layout):
        """Кнопка переключения режима приложения: PS ↔ PSD Folder."""
        self.btn_mode_toggle = QPushButton("PSD Folder Mode")
        self.btn_mode_toggle.setObjectName("mode_toggle_button")
        self.btn_mode_toggle.setCheckable(True)
        self.btn_mode_toggle.setToolTip(
            "Switch between Photoshop mode and PSD Folder mode\n"
            "PSD Folder: load a chapter folder of PSD files without Photoshop"
        )
        self.btn_mode_toggle.clicked.connect(self._on_mode_toggle_clicked)
        self._style_button(self.btn_mode_toggle)
        self._set_standard_icon(self.btn_mode_toggle, QStyle.StandardPixmap.SP_DirOpenIcon)
        self.btn_mode_toggle.setStyleSheet(
            self.btn_mode_toggle.styleSheet()
            + "QPushButton { color: #FFB347; border: 1px solid #1A1A1A; }"
            + "QPushButton:checked { background-color: #3A2A0A; color: #FFD580; "
              "border: 1px solid #FFB347; }"
        )
        layout.addWidget(self.btn_mode_toggle)

    def _on_mode_toggle_clicked(self, checked: bool):
        """Emit режим переключения и обновить UI."""
        mode = AppMode.PSD_FOLDER if checked else AppMode.PS_CONNECTED
        self.app_mode_toggle_requested.emit(mode)
        self._apply_mode_ui(mode)

    def _apply_mode_ui(self, mode: AppMode):
        """Показать/скрыть кнопки в зависимости от режима."""
        in_folder_mode = (mode == AppMode.PSD_FOLDER)

        # Кнопки только для PS-режима
        self.btn_scan.setVisible(not in_folder_mode)

        # Кнопки только для PSD Folder режима
        self.btn_load_psd_folder.setVisible(in_folder_mode)
        self.btn_scan_folder.setVisible(in_folder_mode)

        # Переименовать Export в зависимости от режима
        if in_folder_mode:
            self.btn_export.setText("Export to PSD")
            self.btn_export.setToolTip("Export all bubbles back to PSD files")
        else:
            self.btn_export.setText("Export to PS")
            self.btn_export.setToolTip("Export all bubbles to Photoshop")

    def _add_main_action_buttons(self, layout):
        """Добавить основные кнопки действий"""
        # Scan PS (только в PS-режиме)
        self.btn_scan = QPushButton("Scan PS")
        self.btn_scan.setObjectName("scan_button")
        self.btn_scan.setToolTip("Photoshop screenshot + YOLO detection")
        self.btn_scan.clicked.connect(lambda: self.scan_requested.emit())
        self._style_button(self.btn_scan)
        self._set_standard_icon(self.btn_scan, QStyle.StandardPixmap.SP_ComputerIcon)
        layout.addWidget(self.btn_scan)

        # Load PSD Folder (только в PSD Folder режиме, скрыта по умолчанию)
        self.btn_load_psd_folder = QPushButton("Load PSD Folder")
        self.btn_load_psd_folder.setObjectName("load_psd_folder_button")
        self.btn_load_psd_folder.setToolTip(
            "Select a folder with PSD chapter files to load\n"
            "(or drag & drop a folder onto the window)"
        )
        self.btn_load_psd_folder.clicked.connect(lambda: self.load_psd_folder_requested.emit())
        self._style_button(self.btn_load_psd_folder)
        self._set_standard_icon(self.btn_load_psd_folder, QStyle.StandardPixmap.SP_DirOpenIcon)
        self.btn_load_psd_folder.setStyleSheet(
            self.btn_load_psd_folder.styleSheet()
            + "QPushButton { color: #80FF80; border: 1px solid #1A1A1A; }"
        )
        self.btn_load_psd_folder.setVisible(False)
        layout.addWidget(self.btn_load_psd_folder)

        # Scan (только в PSD Folder режиме — запуск детекции на загруженном изображении)
        self.btn_scan_folder = QPushButton("Scan")
        self.btn_scan_folder.setObjectName("scan_folder_button")
        self.btn_scan_folder.setToolTip("YOLO detection on loaded combined PSD scan")
        self.btn_scan_folder.clicked.connect(lambda: self.scan_requested.emit())
        self._style_button(self.btn_scan_folder)
        self._set_standard_icon(self.btn_scan_folder, QStyle.StandardPixmap.SP_FileDialogContentsView)
        self.btn_scan_folder.setStyleSheet(
            self.btn_scan_folder.styleSheet()
            + "QPushButton { color: #80CCFF; border: 1px solid #1A1A1A; }"
        )
        self.btn_scan_folder.setVisible(False)
        layout.addWidget(self.btn_scan_folder)

        # Detect Styles (YOLO-seg)
        self.btn_styles = QPushButton("Detect Styles")
        self.btn_styles.setToolTip("YOLO-seg: text/outline/glow (manhwa_segment_v1_large.pt)")
        self.btn_styles.clicked.connect(lambda: self.detect_styles_requested.emit())
        self._style_button(self.btn_styles)
        self._set_standard_icon(self.btn_styles, QStyle.StandardPixmap.SP_FileDialogDetailedView)
        self.btn_styles.setStyleSheet(
            self.btn_styles.styleSheet() + "QPushButton { color: #BB88FF; border: 1px solid #1A1A1A; }")
        layout.addWidget(self.btn_styles)

        self.btn_build_mask = QPushButton("Build Mask")
        self.btn_build_mask.setToolTip("Build bubble masks for selected bubbles or all current bubbles")
        self.btn_build_mask.clicked.connect(lambda: self.build_mask_requested.emit())
        self._style_button(self.btn_build_mask)
        self._set_standard_icon(self.btn_build_mask, QStyle.StandardPixmap.SP_FileDialogInfoView)
        self.btn_build_mask.setStyleSheet(
            self.btn_build_mask.styleSheet() + "QPushButton { color: #6DE0B5; border: 1px solid #1A1A1A; }")
        layout.addWidget(self.btn_build_mask)

        # Формовка текста под баблы (форма по классу, шейпинг + layout)
        self.btn_form_text = QPushButton("Form Text")
        self.btn_form_text.setToolTip("Shape text to bubbles by class (rectangle/oval). Debug: .cursor/debug.log")
        self.btn_form_text.clicked.connect(lambda: self.form_text_requested.emit())
        self._style_button(self.btn_form_text)
        self._set_standard_icon(self.btn_form_text, QStyle.StandardPixmap.SP_DialogApplyButton)
        self.btn_form_text.setStyleSheet(
            self.btn_form_text.styleSheet() + "QPushButton { color: #88CCFF; border: 1px solid #1A1A1A; }")
        layout.addWidget(self.btn_form_text)

        # Center Text (Auto-Center Collision)
        self.btn_center_text = QPushButton("Center Text")
        self.btn_center_text.setToolTip("Auto-center text based on collision (simulates Alt-drag)")
        self.btn_center_text.clicked.connect(lambda: self.center_text_requested.emit())
        self._style_button(self.btn_center_text)
        self._set_standard_icon(self.btn_center_text, QStyle.StandardPixmap.SP_DialogResetButton)
        self.btn_center_text.setStyleSheet(
            self.btn_center_text.styleSheet() + "QPushButton { color: #FF88CC; border: 1px solid #1A1A1A; }")
        layout.addWidget(self.btn_center_text)
    
    def _add_redakt_buttons(self, layout):
        """Добавить кнопки работы с редактом"""
        # Load Redakt
        self.btn_redakt = QPushButton("Load Redakt")
        self.btn_redakt.setToolTip("Load translation text")
        self.btn_redakt.clicked.connect(lambda: self.load_redakt_requested.emit())
        self._style_button(self.btn_redakt)
        self._set_standard_icon(self.btn_redakt, QStyle.StandardPixmap.SP_FileIcon)
        layout.addWidget(self.btn_redakt)

        self.btn_paste_redakt_vector = QPushButton("Paste Redakt")
        self.btn_paste_redakt_vector.setToolTip("Match redakt to bubbles using multilingual vector similarity")
        self.btn_paste_redakt_vector.clicked.connect(lambda: self.paste_redakt_vector_requested.emit())
        self._style_button(self.btn_paste_redakt_vector)
        self._set_standard_icon(self.btn_paste_redakt_vector, QStyle.StandardPixmap.SP_ArrowForward)
        layout.addWidget(self.btn_paste_redakt_vector)
        # Clear Redakt
        self.btn_clear_redakt = QPushButton("Clear")
        self.btn_clear_redakt.setToolTip("Clear redakt from memory")
        self.btn_clear_redakt.setMinimumWidth(90)
        self.btn_clear_redakt.clicked.connect(lambda: self.clear_redakt_requested.emit())
        self._style_button(self.btn_clear_redakt)
        self._set_standard_icon(self.btn_clear_redakt, QStyle.StandardPixmap.SP_DialogDiscardButton)
        layout.addWidget(self.btn_clear_redakt)
    
    def _add_export_button(self, layout):
        """Добавить кнопку экспорта"""
        self.btn_export = QPushButton("Export to PS")
        self.btn_export.setObjectName("export_button")
        self.btn_export.setToolTip("Export all bubbles to Photoshop")
        self.btn_export.clicked.connect(lambda: self.export_requested.emit())
        self._style_button(self.btn_export)
        self._set_standard_icon(self.btn_export, QStyle.StandardPixmap.SP_DialogSaveButton)
        layout.addWidget(self.btn_export)
    
    def _add_ocr_language_selector(self, layout):
        """Добавить селектор языка OCR"""
        lbl_lang = QLabel("OCR:")
        lbl_lang.setStyleSheet("color: #E0E0E0; font-weight: bold;")
        layout.addWidget(lbl_lang)

        self.combo_lang = DownwardComboBox()
        self.combo_lang.addItems(self.ocr_langs.keys())
        
        # Восстанавливаем последний выбор
        last_lang = self.settings.value("ocr_language", "Korean (Манхва)")

        # Logic: If last_lang is a code (e.g. 'en'), find the display name ('English')
        # This handles migration or inconsistent saving
        if last_lang in self.ocr_langs.values():
            for name, code in self.ocr_langs.items():
                if code == last_lang:
                    last_lang = name
                    break

        self.combo_lang.setCurrentText(last_lang)
        
        # Fusion полностью учитывает QSS — убирает нативную стрелку (белый квадрат на Windows)
        if "Fusion" in QStyleFactory.keys():
            self.combo_lang.setStyle(QStyleFactory.create("Fusion"))
        self.combo_lang.setStyleSheet("""
            QComboBox {
                background-color: #323232;
                color: #FFFFFF;
                border: 1px solid #1A1A1A;
                border-radius: 4px;
                min-width: 120px;
                padding: 4px 8px;
                padding-right: 8px;
            }
            QComboBox::drop-down {
                subcontrol-origin: padding;
                subcontrol-position: center right;
                width: 0px;
                min-width: 0px;
                border: none;
                background-color: #323232;
            }
            QComboBox::down-arrow {
                image: none;
                width: 0px;
                height: 0px;
                min-width: 0px;
                min-height: 0px;
                background-color: #323232;
                border: none;
            }
            QComboBox QAbstractItemView {
                background-color: #323232;
                color: #E0E0E0;
                border: 1px solid #1A1A1A;
                border-radius: 8px;
                outline: none;
                padding: 4px;
                selection-background-color: #0078D4;
                selection-color: #FFFFFF;
            }
            QComboBox QAbstractItemView::item {
                border: none;
                padding: 6px 12px;
                min-height: 24px;
            }
            QComboBox QAbstractItemView::item:hover {
                background-color: #404040;
            }
            QComboBox QAbstractItemView::item:selected {
                background-color: #0078D4;
                color: #FFFFFF;
                border: none;
            }
        """)
        self._style_combo_dropdown(self.combo_lang)
        self.combo_lang.currentTextChanged.connect(self._on_language_changed)
        layout.addWidget(self.combo_lang)
    
    def _add_preset_selector(self, layout):
        """Добавить селектор пресетов"""
        lbl_preset = QLabel("Preset:")
        lbl_preset.setStyleSheet("color: #E0E0E0; font-weight: bold;")
        layout.addWidget(lbl_preset)
        
        self.combo_presets = DownwardComboBox()
        if self.preset_manager and hasattr(self.preset_manager, 'presets'):
            self.combo_presets.addItems(list(self.preset_manager.presets.keys()))
        else:
            self.combo_presets.addItem("Default")
        
        # Восстанавливаем последний выбор
        last_preset = self.settings.value("preset_style", "")
        if last_preset and last_preset in self.preset_manager.presets:
            self.combo_presets.setCurrentText(last_preset)
        
        self.combo_presets.currentTextChanged.connect(self._on_preset_changed)
        
        if "Fusion" in QStyleFactory.keys():
            self.combo_presets.setStyle(QStyleFactory.create("Fusion"))
        self.combo_presets.setStyleSheet("""
            QComboBox {
                background-color: #323232;
                color: #FFFFFF;
                border: 1px solid #1A1A1A;
                border-radius: 4px;
                min-width: 150px;
                padding: 4px 8px;
                padding-right: 8px;
            }
            QComboBox::drop-down {
                subcontrol-origin: padding;
                subcontrol-position: center right;
                width: 0px;
                min-width: 0px;
                border: none;
                background-color: #323232;
            }
            QComboBox::down-arrow {
                image: none;
                width: 0px;
                height: 0px;
                min-width: 0px;
                min-height: 0px;
                background-color: #323232;
                border: none;
            }
            QComboBox QAbstractItemView {
                background-color: #323232;
                color: #E0E0E0;
                border: 1px solid #1A1A1A;
                border-radius: 8px;
                outline: none;
                padding: 4px;
                selection-background-color: #0078D4;
                selection-color: #FFFFFF;
            }
            QComboBox QAbstractItemView::item {
                border: none;
                padding: 6px 12px;
                min-height: 24px;
            }
            QComboBox QAbstractItemView::item:hover {
                background-color: #404040;
            }
            QComboBox QAbstractItemView::item:selected {
                background-color: #0078D4;
                color: #FFFFFF;
                border: none;
            }
        """)
        self._style_combo_dropdown(self.combo_presets)
        layout.addWidget(self.combo_presets)
    
    def refresh_preset_list(self):
        """Обновить список пресетов в комбобоксе (после сохранения в редакторе)."""
        if not self.preset_manager or not hasattr(self, 'combo_presets'):
            return
        current = self.combo_presets.currentText()
        self.combo_presets.clear()
        if hasattr(self.preset_manager, 'presets') and self.preset_manager.presets:
            self.combo_presets.addItems(list(self.preset_manager.presets.keys()))
        else:
            self.combo_presets.addItem("Default")
        if current and self.combo_presets.findText(current) >= 0:
            self.combo_presets.setCurrentText(current)
    
    def _style_combo_dropdown(self, combo: DownwardComboBox):
        """Тёмный фон выпадающего списка (без прозрачности — иначе на Windows белый)."""
        view = combo.view()
        if view is not None:
            view.setFrameShape(QFrame.Shape.NoFrame)
            view.setStyleSheet("""
                background-color: #323232;
                color: #E0E0E0;
                border: none;
                outline: none;
                selection-background-color: #0078D4;
                selection-color: #FFFFFF;
                QAbstractItemView::item:hover {
                    background-color: #404040;
                }
            """)

    def _add_separator(self, layout):
        """Добавить вертикальный разделитель"""
        separator = QFrame()
        separator.setFrameShape(QFrame.Shape.VLine)
        separator.setStyleSheet("background-color: #1A1A1A; max-width: 1px;")
        layout.addWidget(separator)
    
    def _style_button(self, button: QPushButton):
        """Apply Photoshop Dark button style (theme may override via app stylesheet)."""
        button.setStyleSheet("""
            QPushButton {
                background-color: #454545;
                color: #FFFFFF;
                border: 1px solid #1A1A1A;
                border-radius: 4px;
                padding: 6px 12px;
                font-size: 13px;
                min-height: 28px;
                outline: none;
            }
            QPushButton:focus {
                outline: none;
                border: 1px solid #1A1A1A;
            }
            QPushButton:hover {
                background-color: #525252;
            }
            QPushButton:pressed {
                background-color: #262626;
            }
            QPushButton:disabled {
                background-color: #2A2A2A;
                color: #666666;
            }
        """)

    def _set_standard_icon(self, button: QPushButton, pixmap):
        try:
            button.setIcon(self.style().standardIcon(pixmap))
        except Exception:
            pass
    
    
    def _on_language_changed(self, text: str):
        """Обработка смены языка"""
        self.settings.setValue("ocr_language", text)
        self.language_changed.emit(text)
    
    def _on_preset_changed(self, text: str):
        """Обработка смены пресета"""
        self.settings.setValue("preset_style", text)
        self.preset_changed.emit(text)
    
    # === PUBLIC METHODS ===
    
    
    def set_scan_enabled(self, enabled: bool):
        """Включить/выключить кнопку Scan"""
        self.btn_scan.setEnabled(enabled)

    def set_styles_enabled(self, enabled: bool):
        """Включить/выключить кнопку Detect Styles"""
        self.btn_styles.setEnabled(enabled)

    def set_build_mask_enabled(self, enabled: bool):
        """Enable/disable Build Mask button."""
        self.btn_build_mask.setEnabled(enabled)
    
    def update_redakt_button_text(self, lines_count: int):
        """Обновить текст кнопки Load Redakt"""
        self.btn_redakt.setText(f"Redakt ({lines_count} lines)")
        self.btn_redakt.setStyleSheet(
            self.btn_redakt.styleSheet() + "QPushButton { background-color: #2A5A2A; border: 1px solid #1A1A1A; }")
    
    def reset_redakt_button(self):
        """Сбросить текст кнопки Load Redakt"""
        self.btn_redakt.setText("Load Redakt")
        self.btn_redakt.setStyleSheet(
            self.btn_redakt.styleSheet().replace("background-color: #2A5A2A; border: 1px solid #1A1A1A;", ""))

    def set_app_mode(self, mode: AppMode):
        """
        Переключить UI в нужный режим приложения.
        Вызывается из MainWindow при смене режима.
        """
        in_folder_mode = (mode == AppMode.PSD_FOLDER)
        self.btn_mode_toggle.setChecked(in_folder_mode)
        self._apply_mode_ui(mode)

    def set_scan_folder_enabled(self, enabled: bool):
        """Включить/выключить кнопку Scan (PSD Folder режим)."""
        self.btn_scan_folder.setEnabled(enabled)

    def set_load_psd_folder_enabled(self, enabled: bool):
        """Включить/выключить кнопку Load PSD Folder."""
        self.btn_load_psd_folder.setEnabled(enabled)
