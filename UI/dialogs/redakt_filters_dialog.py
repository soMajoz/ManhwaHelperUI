# -*- coding: utf-8 -*-
"""
Диалог настройки пользовательских фильтров редакта.
Фильтры по точному совпадению (to lower); при загрузке совпадения помечаются красным.
Photoshop-like тёмная тема.
"""

from PyQt6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QListWidget, QListWidgetItem,
    QLabel, QPushButton, QGroupBox, QDialogButtonBox, QMessageBox,
    QInputDialog, QSplitter, QWidget, QFrame
)
from PyQt6.QtCore import Qt, pyqtSignal
from UI.theme import apply_dark_title_bar

from config.redakt_filters_config import load, save


_PHOTOSHOP_DARK_QSS = """
QDialog { background-color: #1E1E1E; }
QWidget { background-color: #2B2B2B; color: #E0E0E0; }
QLabel { color: #E0E0E0; }
QListWidget {
    background-color: #323232;
    color: #E0E0E0;
    border: 1px solid #1A1A1A;
    border-radius: 4px;
    padding: 4px;
    font-size: 13px;
}
QListWidget::item { padding: 6px 8px; }
QListWidget::item:selected { background-color: #0078D4; color: #FFFFFF; }
QListWidget::item:hover:!selected { background-color: #3A3A3A; }
QGroupBox {
    color: #E0E0E0;
    font-weight: bold;
    border: 1px solid #1A1A1A;
    border-radius: 4px;
    margin-top: 10px;
    padding: 10px 8px 8px 8px;
}
QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 6px; background-color: #2B2B2B; }
QPushButton {
    background-color: #454545;
    color: #FFFFFF;
    border: 1px solid #1A1A1A;
    border-radius: 4px;
    padding: 6px 12px;
    min-height: 28px;
}
QPushButton:hover { background-color: #525252; }
QPushButton:pressed { background-color: #262626; }
QPushButton:disabled { color: #808080; }
QDialogButtonBox QPushButton { min-width: 80px; }
"""


class RedaktFiltersDialog(QDialog):
    """Управление профилями фильтров редакта: точное совпадение (to lower), пометка красным при загрузке."""

    filters_changed = pyqtSignal()  # после сохранения, чтобы можно было перезагрузить редакт

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Фильтры редакта")
        self.setMinimumSize(520, 420)
        self._data = load()
        self._last_profile_index = -1
        self._setup_ui()
        self._apply_theme()
        self._load_into_ui()
        self._last_profile_index = self.profile_list.currentRow()

    def _apply_theme(self):
        self.setStyleSheet(_PHOTOSHOP_DARK_QSS)
        apply_dark_title_bar(self)

    def showEvent(self, event):
        super().showEvent(event)
        apply_dark_title_bar(self)

    def _setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setSpacing(12)
        layout.setContentsMargins(16, 16, 16, 16)

        # Слева — профили, справа — строки фильтра выбранного профиля (активен при загрузке — выбранный)
        splitter = QSplitter(Qt.Orientation.Horizontal)

        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.addWidget(QLabel("Профили:"))
        self.profile_list = QListWidget()
        self.profile_list.setMinimumWidth(160)
        self.profile_list.currentRowChanged.connect(self._on_profile_selected)
        left_layout.addWidget(self.profile_list)
        btn_add_profile = QPushButton("Добавить профиль")
        btn_add_profile.clicked.connect(self._add_profile)
        btn_remove_profile = QPushButton("Удалить профиль")
        btn_remove_profile.clicked.connect(self._remove_profile)
        left_layout.addWidget(btn_add_profile)
        left_layout.addWidget(btn_remove_profile)
        splitter.addWidget(left)

        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.addWidget(QLabel("Строки фильтра (точное совпадение, to lower):"))
        self.filters_list = QListWidget()
        self.filters_list.setMinimumHeight(180)
        right_layout.addWidget(self.filters_list)
        btn_row = QHBoxLayout()
        btn_row.addStretch()
        self.btn_add_filter = QPushButton("Добавить строку")
        self.btn_add_filter.clicked.connect(self._add_filter)
        self.btn_remove_filter = QPushButton("Удалить строку")
        self.btn_remove_filter.clicked.connect(self._remove_filter)
        btn_row.addWidget(self.btn_add_filter)
        btn_row.addWidget(self.btn_remove_filter)
        right_layout.addLayout(btn_row)
        splitter.addWidget(right)

        splitter.setSizes([180, 320])
        layout.addWidget(splitter)

        # Подсказка
        hint = QLabel("При загрузке редакта строки, совпадающие с одной из строк выше (без учёта регистра), помечаются красным. Строки не удаляются.")
        hint.setWordWrap(True)
        hint.setStyleSheet("color: #909090; font-size: 12px;")
        layout.addWidget(hint)

        # Кнопки
        button_box = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        button_box.accepted.connect(self._on_accept)
        button_box.rejected.connect(self.reject)
        layout.addWidget(button_box)

    def _load_into_ui(self):
        self.profile_list.clear()
        profiles = self._data.get("profiles") or []
        for p in profiles:
            name = p.get("name") or "Без имени"
            self.profile_list.addItem(name)
        active = self._data.get("active_profile") or ""
        idx = next((i for i, p in enumerate(profiles) if p.get("name") == active), 0)
        self.profile_list.setCurrentRow(max(0, idx))
        self._sync_filters_list()

    def _sync_filters_list(self):
        self.filters_list.clear()
        row = self.profile_list.currentRow()
        profiles = self._data.get("profiles") or []
        if 0 <= row < len(profiles):
            for s in profiles[row].get("filters") or []:
                self.filters_list.addItem(str(s))

    def _on_profile_selected(self, row: int):
        # Сохранить фильтры предыдущего профиля перед переключением
        if self._last_profile_index >= 0:
            profiles = self._data.get("profiles") or []
            if 0 <= self._last_profile_index < len(profiles):
                filters = [self.filters_list.item(i).text().strip() for i in range(self.filters_list.count()) if self.filters_list.item(i).text().strip()]
                profiles[self._last_profile_index]["filters"] = filters
        self._last_profile_index = row
        self._sync_filters_list()

    def _current_profile_index(self) -> int:
        return self.profile_list.currentRow()

    def _save_current_filters(self):
        row = self._current_profile_index()
        profiles = self._data.get("profiles") or []
        if 0 <= row < len(profiles):
            filters = []
            for i in range(self.filters_list.count()):
                text = self.filters_list.item(i).text().strip()
                if text:
                    filters.append(text)
            profiles[row]["filters"] = filters

    def _add_profile(self):
        name, ok = QInputDialog.getText(self, "Новый профиль", "Имя профиля:")
        if not ok or not name.strip():
            return
        name = name.strip()
        profiles = self._data.get("profiles") or []
        if any(p.get("name") == name for p in profiles):
            QMessageBox.warning(self, "Фильтры редакта", "Профиль с таким именем уже есть.")
            return
        profiles.append({"name": name, "filters": []})
        self._data["profiles"] = profiles
        self.profile_list.addItem(name)
        self.profile_list.setCurrentRow(len(profiles) - 1)
        self._sync_filters_list()

    def _remove_profile(self):
        row = self._current_profile_index()
        profiles = self._data.get("profiles") or []
        if row < 0 or row >= len(profiles):
            return
        if len(profiles) <= 1:
            QMessageBox.warning(self, "Фильтры редакта", "Должен остаться хотя бы один профиль.")
            return
        name = profiles[row].get("name", "")
        if QMessageBox.question(
            self, "Удалить профиль",
            f"Удалить профиль «{name}»?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No
        ) != QMessageBox.StandardButton.Yes:
            return
        profiles.pop(row)
        if self._data.get("active_profile") == name:
            self._data["active_profile"] = (profiles[0].get("name") or "") if profiles else ""
        self._data["profiles"] = profiles
        self._load_into_ui()

    def _add_filter(self):
        text, ok = QInputDialog.getText(self, "Добавить строку", "Текст для точного совпадения (to lower):")
        if not ok:
            return
        text = text.strip()
        if not text:
            return
        self._save_current_filters()
        self.filters_list.addItem(text)
        row = self._current_profile_index()
        profiles = self._data.get("profiles") or []
        if 0 <= row < len(profiles):
            profiles[row].setdefault("filters", []).append(text)

    def _remove_filter(self):
        row = self.filters_list.currentRow()
        if row < 0:
            return
        self.filters_list.takeItem(row)
        self._save_current_filters()

    def _on_accept(self):
        self._save_current_filters()
        active_row = self.profile_list.currentRow()
        profiles = self._data.get("profiles") or []
        if 0 <= active_row < len(profiles):
            self._data["active_profile"] = profiles[active_row].get("name") or ""
        try:
            save(self._data)
            self.filters_changed.emit()
            self.accept()
        except Exception as e:
            QMessageBox.critical(self, "Ошибка", f"Не удалось сохранить конфиг: {e}")
