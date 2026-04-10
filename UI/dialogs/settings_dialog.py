# -*- coding: utf-8 -*-
"""
Settings Dialog - Диалог настроек приложения
Двухколоночный интерфейс с категориями слева и настройками справа.
"""

import json
import os
from PyQt6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QListWidget, QListWidgetItem,
    QStackedWidget, QWidget, QLabel, QCheckBox, QGroupBox, QFormLayout,
    QPushButton, QDialogButtonBox
)
from PyQt6.QtCore import Qt, pyqtSignal
from dataclasses import dataclass, field, asdict
from UI.theme import apply_dark_title_bar
from UI.components.key_capture_edit import KeyCaptureEdit
from typing import Optional


@dataclass
class AppSettings:
    """Настройки приложения."""
    # Категория: Текст
    thought_color_priority: bool = False  # Приоритет цвета мыслей из конфига над детекцией стилей
    filter_logos: bool = False  # Фильтровать классы logo/logo_end из детекции
    # Категория: Разработчик
    redakt_erase_modifier: str = "Shift"  # Комбинация для «бинд + ЛКМ — помечать строки красным» (любая, напр. Shift, Ctrl+Alt)
    export_psd_debug_txt: bool = True  # Создавать .txt debug-файлы рядом с PSD при PSD Folder export

    @classmethod
    def load(cls, path: Optional[str] = None) -> "AppSettings":
        """Загрузить настройки из файла."""
        if path is None:
            path = cls._default_path()
        try:
            if os.path.exists(path):
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                return cls(**{k: v for k, v in data.items() if hasattr(cls, k)})
        except Exception as e:
            print(f"[AppSettings] Failed to load: {e}")
        return cls()

    def save(self, path: Optional[str] = None) -> None:
        """Сохранить настройки в файл."""
        if path is None:
            path = self._default_path()
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w", encoding="utf-8") as f:
                json.dump(asdict(self), f, indent=2, ensure_ascii=False)
        except Exception as e:
            print(f"[AppSettings] Failed to save: {e}")

    @staticmethod
    def _default_path() -> str:
        """Путь к файлу настроек по умолчанию."""
        return os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
            "config",
            "app_settings.json"
        )


class SettingsDialog(QDialog):
    """
    Диалог настроек приложения.
    Двухколоночный интерфейс: категории слева, настройки справа.
    """

    settings_changed = pyqtSignal(object)  # AppSettings
    open_style_calibration_requested = pyqtSignal()  # Кнопка «Открыть Style Calibration» во вкладке Разработчик
    open_redakt_filters_requested = pyqtSignal()  # Кнопка «Фильтры редакта» во вкладке Разработчик

    def __init__(self, settings: Optional[AppSettings] = None, parent=None):
        super().__init__(parent)
        self.settings = settings or AppSettings.load()
        self.setWindowTitle("Настройки")
        self.setMinimumSize(600, 400)
        self._setup_ui()
        self._load_values()
        self._apply_photoshop_dark_theme()

    def showEvent(self, event):
        super().showEvent(event)
        apply_dark_title_bar(self)

    def _apply_photoshop_dark_theme(self):
        """Применить тёмную тему в стиле Photoshop ко всему диалогу (фон, панели, группы, контролы)."""
        settings_dark_qss = """
        QDialog {
            background-color: #1E1E1E;
        }
        QWidget#settings_right_panel {
            background-color: #2B2B2B;
        }
        QStackedWidget {
            background-color: #2B2B2B;
        }
        QListWidget {
            background-color: #2B2B2B;
            border: none;
            border-right: 1px solid #1A1A1A;
            color: #E0E0E0;
            font-size: 13px;
        }
        QListWidget::item {
            padding: 12px 16px;
            outline: none;
        }
        QListWidget::item:selected {
            background-color: #0078D4;
            color: #ffffff;
            outline: none;
        }
        QListWidget::item:selected:focus {
            outline: none;
        }
        QListWidget::item:hover:!selected {
            background-color: #323232;
        }
        QListWidget::item:focus {
            outline: none;
        }
        QGroupBox {
            background-color: #323232;
            color: #E0E0E0;
            font-weight: bold;
            border: 1px solid #1A1A1A;
            border-radius: 4px;
            margin-top: 12px;
            padding: 12px 10px 10px 10px;
        }
        QGroupBox::title {
            subcontrol-origin: margin;
            subcontrol-position: top left;
            left: 10px;
            padding: 0 6px;
            background-color: #323232;
        }
        QCheckBox {
            background-color: transparent;
            color: #E0E0E0;
            spacing: 8px;
            layout-direction: RTL;
        }
        QCheckBox::indicator {
            width: 18px;
            height: 18px;
            border-radius: 3px;
            border: 1px solid #1A1A1A;
            background-color: #323232;
        }
        QCheckBox::indicator:checked {
            background-color: #0078D4;
            border-color: #0078D4;
        }
        QCheckBox::indicator:hover {
            border-color: #525252;
        }
        QComboBox {
            background-color: #323232;
            color: #FFFFFF;
            border: 1px solid #1A1A1A;
            border-radius: 4px;
            padding: 4px 8px;
            min-height: 28px;
            font-size: 13px;
        }
        QComboBox:hover {
            background-color: #3A3A3A;
        }
        QLineEdit {
            background-color: #323232;
            color: #FFFFFF;
            border: 1px solid #1A1A1A;
            border-radius: 4px;
            padding: 4px 8px;
            min-height: 28px;
            font-size: 13px;
            selection-background-color: #0078D4;
        }
        QLineEdit:focus {
            border-color: #0078D4;
        }
        QComboBox::drop-down {
            border: none;
            background: transparent;
            width: 0;
            min-width: 0px;
        }
        QComboBox::down-arrow {
            image: none;
            width: 0;
            height: 0;
        }
        QComboBox QAbstractItemView {
            background-color: #323232;
            color: #FFFFFF;
            selection-background-color: #0078D4;
        }
        QLabel {
            color: #E0E0E0;
        }
        QPushButton {
            background-color: #454545;
            color: #FFFFFF;
            border: 1px solid #1A1A1A;
            border-radius: 4px;
            padding: 6px 12px;
            min-height: 28px;
        }
        QPushButton:hover {
            background-color: #525252;
        }
        QPushButton:pressed {
            background-color: #262626;
        }
        QDialogButtonBox QPushButton {
            min-width: 80px;
        }
        """
        self.setStyleSheet(settings_dark_qss)

    def _setup_ui(self):
        """Создать UI."""
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        # Левая панель: категории (без пунктирной рамки фокуса; в PyQt6 атрибут — WA_MacShowFocusRect)
        self.category_list = QListWidget()
        self.category_list.setFixedWidth(160)
        try:
            attr = getattr(Qt.WidgetAttribute, "WA_ShowFocusRect", None) or getattr(Qt.WidgetAttribute, "WA_MacShowFocusRect", None)
            if attr is not None:
                self.category_list.setAttribute(attr, False)
        except Exception:
            pass
        self.category_list.currentRowChanged.connect(self._on_category_changed)
        layout.addWidget(self.category_list)

        # Правая панель: настройки
        right_panel = QWidget()
        right_panel.setObjectName("settings_right_panel")
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(20, 20, 20, 20)
        right_layout.setSpacing(16)

        # Стек страниц настроек
        self.pages = QStackedWidget()
        right_layout.addWidget(self.pages, 1)

        # Кнопки
        button_box = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        button_box.accepted.connect(self._on_accept)
        button_box.rejected.connect(self.reject)
        right_layout.addWidget(button_box)

        layout.addWidget(right_panel, 1)

        # === Создаём категории и страницы ===
        self._create_text_page()
        self._create_developer_page()

    def _create_text_page(self):
        """Создать страницу настроек категории 'Текст'."""
        item = QListWidgetItem("Текст")
        self.category_list.addItem(item)

        page = QWidget()
        page_layout = QVBoxLayout(page)
        page_layout.setAlignment(Qt.AlignmentFlag.AlignTop)

        # Группа: Цвета
        group = QGroupBox("Цвета")
        group_layout = QFormLayout(group)

        self.chk_thought_priority = QCheckBox()
        self.chk_thought_priority.setLayoutDirection(Qt.LayoutDirection.RightToLeft)
        self.chk_thought_priority.setToolTip(
            "Если включено, цвет мыслей (thought) из конфига будет применяться\n"
            "к экспорту в Photoshop вместо цвета, определённого детекцией стилей."
        )
        group_layout.addRow(
            "Приоритет цвета мыслей из конфига:",
            self.chk_thought_priority
        )

        self.chk_filter_logos = QCheckBox()
        self.chk_filter_logos.setLayoutDirection(Qt.LayoutDirection.RightToLeft)
        self.chk_filter_logos.setToolTip(
            "Если включено, баблы с классами 'logo' и 'logo_end' будут игнорироваться."
        )
        group_layout.addRow(
            "Скрывать логотипы (logo, logo_end):",
            self.chk_filter_logos
        )

        page_layout.addWidget(group)
        page_layout.addStretch()

        self.pages.addWidget(page)

    def _create_developer_page(self):
        """Страница «Разработчик»: меню Debug, бинды, Style Calibration."""
        item = QListWidgetItem("Разработчик")
        self.category_list.addItem(item)

        page = QWidget()
        page_layout = QVBoxLayout(page)
        page_layout.setAlignment(Qt.AlignmentFlag.AlignTop)

        # Группа: Бинды (редакт)
        group_binds = QGroupBox("Сочетания клавиш")
        group_binds_layout = QFormLayout(group_binds)
        self.key_sequence_redakt_erase = KeyCaptureEdit(self)
        self.key_sequence_redakt_erase.setToolTip(
            "Нажмите «Задать», затем нужную комбинацию (в т.ч. только Shift/Ctrl/Alt). "
            "Зажмите её и кликните ЛКМ по строке или проведите — строки будут помечаться красным (как «пройденные»)."
        )
        group_binds_layout.addRow(
            "Пометка строк редакта красным (бинд + ЛКМ):",
            self.key_sequence_redakt_erase
        )
        page_layout.addWidget(group_binds)

        group_export = QGroupBox("PSD Export")
        group_export_layout = QFormLayout(group_export)
        self.chk_export_psd_debug_txt = QCheckBox()
        self.chk_export_psd_debug_txt.setLayoutDirection(Qt.LayoutDirection.RightToLeft)
        self.chk_export_psd_debug_txt.setToolTip(
            "Если включено, при Export to PSD рядом с каждым PSD будет сохраняться debug TXT "
            "с координатами и рассчитанными параметрами текста."
        )
        group_export_layout.addRow(
            "Создавать отладочные TXT при Export PSD:",
            self.chk_export_psd_debug_txt,
        )
        page_layout.addWidget(group_export)

        # Кнопка открыть Style Calibration
        self.btn_open_style_calibration = QPushButton("Открыть Style Calibration (Debug)")
        self.btn_open_style_calibration.setToolTip("Калибровка детектора стилей YOLO-seg без перезапуска приложения.")
        self.btn_open_style_calibration.clicked.connect(self.open_style_calibration_requested.emit)
        page_layout.addWidget(self.btn_open_style_calibration)

        # Кнопка открыть Фильтры редакта
        self.btn_open_redakt_filters = QPushButton("Фильтры редакта...")
        self.btn_open_redakt_filters.setToolTip("Профили фильтров: при загрузке редакта строки с точным совпадением (to lower) помечаются красным.")
        self.btn_open_redakt_filters.clicked.connect(self.open_redakt_filters_requested.emit)
        page_layout.addWidget(self.btn_open_redakt_filters)

        page_layout.addStretch()
        self.pages.addWidget(page)

    def _load_values(self):
        """Загрузить значения из settings в UI."""
        self.chk_thought_priority.setChecked(self.settings.thought_color_priority)
        self.chk_filter_logos.setChecked(getattr(self.settings, "filter_logos", False))
        seq_str = getattr(self.settings, "redakt_erase_modifier", "Shift") or "Shift"
        self.key_sequence_redakt_erase.setKeySequenceString(seq_str)
        self.chk_export_psd_debug_txt.setChecked(getattr(self.settings, "export_psd_debug_txt", True))

        # Выбрать первую категорию
        if self.category_list.count() > 0:
            self.category_list.setCurrentRow(0)

    def _on_category_changed(self, row: int):
        """Переключить страницу при выборе категории."""
        self.pages.setCurrentIndex(row)

    def _on_accept(self):
        """Сохранить настройки и закрыть."""
        self.settings.thought_color_priority = self.chk_thought_priority.isChecked()
        self.settings.filter_logos = self.chk_filter_logos.isChecked()
        self.settings.redakt_erase_modifier = self.key_sequence_redakt_erase.keySequenceString()
        self.settings.export_psd_debug_txt = self.chk_export_psd_debug_txt.isChecked()
        self.settings.save()
        self.settings_changed.emit(self.settings)
        self.accept()

    def get_settings(self) -> AppSettings:
        """Получить текущие настройки."""
        return self.settings
