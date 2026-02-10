# -*- coding: utf-8 -*-
"""
Preset Editor Dialog — редактирование конфига пресетов для экспорта в Photoshop.
Позволяет задать все параметры: шрифт, типографика, обводка, свечение, градиент.
В каждом пресете обязателен стиль "default" с полным набором параметров (в т.ч. эффекты с enabled=false).
"""

from __future__ import annotations

import json
import time
from typing import Optional, Dict, Any
from PyQt6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QListWidget, QListWidgetItem,
    QLabel, QLineEdit, QSpinBox, QDoubleSpinBox, QCheckBox, QComboBox,
    QGroupBox, QFormLayout, QPushButton, QScrollArea, QWidget, QMessageBox,
    QDialogButtonBox, QSplitter, QFrame, QCompleter,
)
from PyQt6.QtCore import Qt, pyqtSignal, QStringListModel
from PyQt6.QtGui import QColor, QRegularExpressionValidator, QFontDatabase

from utils.text_presets import (
    PresetManager, TitlePreset, TextStyle,
    StrokeSettings, GlowSettings, GradientSettings,
    full_default_text_style, merge_style
)
from UI.theme import apply_dark_title_bar

# #region agent log
def _debug_log(location: str, message: str, data: dict, hypothesis_id: str = ""):
    try:
        with open(r"c:\Users\1\PycharmProjects\ManhwaHelperUI\.cursor\debug.log", "a", encoding="utf-8") as f:
            f.write(json.dumps({"timestamp": int(time.time() * 1000), "location": location, "message": message, "data": data, "sessionId": "debug-session", "hypothesisId": hypothesis_id}, ensure_ascii=False) + "\n")
    except Exception:
        pass
# #endregion


def _hex_to_qcolor(hex_str: str) -> QColor:
    h = (hex_str or "").strip().lstrip("#")
    if len(h) != 6:
        return QColor(0, 0, 0)
    try:
        return QColor(int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))
    except ValueError:
        return QColor(0, 0, 0)


def _qcolor_to_hex(c: QColor) -> str:
    return f"{c.red():02X}{c.green():02X}{c.blue():02X}"


def _font_list_for_completer(extra_names: Optional[list] = None) -> list[str]:
    """Список шрифтов для автодополнения: системные семьи + из пресетов."""
    raw = QFontDatabase.families()
    names = sorted(set(str(f) for f in raw))
    if extra_names:
        names = sorted(set(names) | set(extra_names))
    return names if names else ["Arial", "Arial MT", "Times New Roman"]


class PresetEditorDialog(QDialog):
    """Диалог редактирования пресетов: список пресетов, стили, форма со всеми параметрами."""

    presets_saved = pyqtSignal()

    def __init__(self, preset_manager: PresetManager, parent=None):
        super().__init__(parent)
        self._manager = preset_manager
        self.setWindowTitle("Редактор пресетов (экспорт в Photoshop)")
        self.setMinimumSize(900, 600)
        self.resize(1000, 700)
        self._current_preset: Optional[TitlePreset] = None
        self._current_preset_key: Optional[str] = None  # ключ в manager.presets — источник истины при переключении
        self._current_style_name: Optional[str] = None
        self._style_widgets: Dict[str, Any] = {}
        self._building = False
        self._last_preset_change_time: float = 0.0
        self._setup_ui()
        self._apply_theme()
        self._refresh_preset_list()
        self._select_first()

    def _apply_theme(self):
        qss = """
        QDialog { background-color: #1E1E1E; }
        QWidget { background-color: #2B2B2B; color: #E0E0E0; }
        QListWidget { background-color: #2B2B2B; color: #E0E0E0; border: 1px solid #1A1A1A; border-radius: 4px; padding: 4px; }
        QListWidget::item:selected { background-color: #0078D4; color: #fff; }
        QListWidget::item:hover:!selected { background-color: #323232; }
        QGroupBox { font-weight: bold; border: 1px solid #404040; border-radius: 4px; margin-top: 10px; padding: 10px; }
        QGroupBox::title { subcontrol-origin: margin; left: 8px; padding: 0 4px; }
        QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox { background-color: #323232; color: #fff; border: 1px solid #404040; border-radius: 4px; padding: 4px 8px; min-height: 24px; }
        QCheckBox { spacing: 8px; }
        QPushButton { background-color: #454545; color: #fff; border: 1px solid #404040; border-radius: 4px; padding: 6px 12px; }
        QPushButton:hover { background-color: #505050; border-color: #0078D4; }
        QPushButton:disabled { color: #666; }
        QLabel { color: #E0E0E0; }
        QScrollArea { border: none; background: transparent; }
        QCompleter QAbstractItemView {
            background-color: #2B2B2B; color: #E0E0E0;
            border: 1px solid #404040; border-radius: 4px;
            padding: 4px; outline: none;
            selection-background-color: #0078D4; selection-color: #fff;
            min-width: 220px; font-size: inherit;
        }
        QCompleter QAbstractItemView::item { min-height: 22px; padding: 2px 6px; }
        QCompleter QAbstractItemView::item:hover:!selected { background-color: #323232; }
        """
        self.setStyleSheet(qss)

    def _setup_ui(self):
        layout = QVBoxLayout(self)
        splitter = QSplitter(Qt.Orientation.Horizontal)

        # === Левая панель: пресеты + стили ===
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.addWidget(QLabel("Пресеты:"))
        self._preset_list = QListWidget()
        self._preset_list.itemClicked.connect(self._on_preset_item_clicked)
        self._preset_list.currentRowChanged.connect(self._on_preset_row_changed)
        left_layout.addWidget(self._preset_list)
        btn_row = QHBoxLayout()
        btn_add_preset = QPushButton("+ Пресет")
        btn_add_preset.clicked.connect(self._add_preset)
        btn_del_preset = QPushButton("− Удалить")
        btn_del_preset.clicked.connect(self._delete_preset)
        btn_dup_preset = QPushButton("Копировать")
        btn_dup_preset.clicked.connect(self._duplicate_preset)
        btn_row.addWidget(btn_add_preset)
        btn_row.addWidget(btn_del_preset)
        btn_row.addWidget(btn_dup_preset)
        left_layout.addLayout(btn_row)
        left_layout.addWidget(QLabel("Стили пресета:"))
        self._style_list = QListWidget()
        self._style_list.currentRowChanged.connect(self._on_style_row_changed)
        left_layout.addWidget(self._style_list)
        style_btn_row = QHBoxLayout()
        btn_add_style = QPushButton("+ Стиль")
        btn_add_style.clicked.connect(self._add_style)
        btn_del_style = QPushButton("− Удалить")
        btn_del_style.clicked.connect(self._delete_style)
        style_btn_row.addWidget(btn_add_style)
        style_btn_row.addWidget(btn_del_style)
        left_layout.addLayout(style_btn_row)
        splitter.addWidget(left)

        # === Правая панель: имя пресета + форма стиля ===
        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.addWidget(QLabel("Имя пресета:"))
        self._preset_name_edit = QLineEdit()
        self._preset_name_edit.setPlaceholderText("Название пресета")
        self._preset_name_edit.textChanged.connect(self._on_preset_name_changed)
        right_layout.addWidget(self._preset_name_edit)
        right_layout.addWidget(QLabel("Параметры стиля (для экспорта в Photoshop):"))
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        form_widget = QWidget()
        self._form_layout = QVBoxLayout(form_widget)
        self._build_style_form(form_widget)
        scroll.setWidget(form_widget)
        right_layout.addWidget(scroll)
        splitter.addWidget(right)
        splitter.setSizes([280, 700])
        layout.addWidget(splitter)

        # Кнопки
        bbox = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        bbox.accepted.connect(self._save_and_accept)
        bbox.rejected.connect(self.reject)
        layout.addWidget(bbox)

    def _build_style_form(self, parent: QWidget):
        """Форма: Шрифт, Типографика, Обводка, Свечение, Градиент."""
        # --- Шрифт ---
        g_font = QGroupBox("Шрифт и цвет текста")
        f_font = QFormLayout()
        extra_fonts = []
        for p in self._manager.presets.values():
            for s in p.styles.values():
                fn = getattr(s, "font_name", None)
                if fn and isinstance(fn, str) and fn.strip():
                    extra_fonts.append(fn.strip())
        font_names = _font_list_for_completer(extra_fonts)
        font_edit = QLineEdit()
        font_edit.setPlaceholderText("Введите название — список совпадений появится ниже")
        font_edit.setMinimumWidth(220)
        completer = QCompleter(QStringListModel(font_names))
        completer.setCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
        completer.setFilterMode(Qt.MatchFlag.MatchContains)
        completer.setCompletionMode(QCompleter.CompletionMode.PopupCompletion)
        completer.setMaxVisibleItems(14)
        font_edit.setCompleter(completer)
        # Стиль popup задаём напрямую (popup — отдельное окно, не наследует QSS диалога)
        popup = completer.popup()
        popup.setStyleSheet("""
            QListView {
                background-color: #2B2B2B; color: #E0E0E0;
                border: 1px solid #404040; border-radius: 4px;
                padding: 4px; outline: none;
            }
            QListView::item { min-height: 22px; padding: 2px 8px; }
            QListView::item:selected { background-color: #0078D4; color: #fff; }
            QListView::item:hover:!selected { background-color: #323232; }
        """)
        self._font_completer = completer
        self._font_list_full = font_names  # полный список для ручной фильтрации (встроенная фильтрация QCompleter не срабатывает)
        self._style_widgets["font_name"] = font_edit
        # #region agent log
        _debug_log("preset_editor_dialog:_build_style_form", "font_completer_set", {"font_list_len": len(font_names), "first_three": font_names[:3] if len(font_names) >= 3 else font_names}, "H1")
        _debug_log("preset_editor_dialog:_build_style_form", "font_completer_set", {"completion_mode": str(completer.completionMode())}, "H5")
        # #endregion
        font_edit.textChanged.connect(self._on_font_name_text_changed)
        f_font.addRow("Шрифт (PostScript):", font_edit)
        self._style_widgets["font_size"] = QDoubleSpinBox()
        self._style_widgets["font_size"].setRange(1, 500)
        self._style_widgets["font_size"].setSuffix(" pt")
        f_font.addRow("Размер:", self._style_widgets["font_size"])
        self._style_widgets["color_hex"] = QLineEdit()
        self._style_widgets["color_hex"].setPlaceholderText("000000")
        self._style_widgets["color_hex"].setMaxLength(6)
        f_font.addRow("Цвет текста (HEX):", self._style_widgets["color_hex"])
        g_font.setLayout(f_font)
        self._form_layout.addWidget(g_font)

        # --- Типографика ---
        g_typo = QGroupBox("Типографика")
        f_typo = QFormLayout()
        self._style_widgets["leading"] = QLineEdit()
        self._style_widgets["leading"].setPlaceholderText("auto или число")
        f_typo.addRow("Интерлиньяж (leading):", self._style_widgets["leading"])
        self._style_widgets["tracking"] = QSpinBox()
        self._style_widgets["tracking"].setRange(-500, 500)
        f_typo.addRow("Трекинг:", self._style_widgets["tracking"])
        self._style_widgets["horizontal_scale"] = QSpinBox()
        self._style_widgets["horizontal_scale"].setRange(50, 200)
        self._style_widgets["horizontal_scale"].setSuffix("%")
        f_typo.addRow("Гориз. масштаб:", self._style_widgets["horizontal_scale"])
        self._style_widgets["vertical_scale"] = QSpinBox()
        self._style_widgets["vertical_scale"].setRange(50, 200)
        self._style_widgets["vertical_scale"].setSuffix("%")
        f_typo.addRow("Верт. масштаб:", self._style_widgets["vertical_scale"])
        self._style_widgets["justification"] = QComboBox()
        self._style_widgets["justification"].addItems(["left", "center", "right", "justify"])
        f_typo.addRow("Выравнивание:", self._style_widgets["justification"])
        self._style_widgets["anti_alias_method"] = QComboBox()
        self._style_widgets["anti_alias_method"].addItems(["none", "sharp", "crisp", "strong", "smooth"])
        f_typo.addRow("Сглаживание:", self._style_widgets["anti_alias_method"])
        self._style_widgets["padding_x"] = QSpinBox()
        self._style_widgets["padding_x"].setRange(0, 500)
        f_typo.addRow("Отступ X (px):", self._style_widgets["padding_x"])
        self._style_widgets["padding_y"] = QSpinBox()
        self._style_widgets["padding_y"].setRange(0, 500)
        f_typo.addRow("Отступ Y (px):", self._style_widgets["padding_y"])
        self._style_widgets["faux_bold"] = QCheckBox()
        f_typo.addRow("Псевдо-жирный:", self._style_widgets["faux_bold"])
        self._style_widgets["faux_italic"] = QCheckBox()
        f_typo.addRow("Псевдо-курсив:", self._style_widgets["faux_italic"])
        self._style_widgets["all_caps"] = QCheckBox()
        f_typo.addRow("Все прописные:", self._style_widgets["all_caps"])
        self._style_widgets["small_caps"] = QCheckBox()
        f_typo.addRow("Капители:", self._style_widgets["small_caps"])
        self._style_widgets["hyphenation"] = QCheckBox()
        f_typo.addRow("Переносы:", self._style_widgets["hyphenation"])
        self._style_widgets["hanging_punctuation"] = QCheckBox()
        f_typo.addRow("Висячая пунктуация:", self._style_widgets["hanging_punctuation"])
        g_typo.setLayout(f_typo)
        self._form_layout.addWidget(g_typo)

        # --- Обводка (Stroke) ---
        g_stroke = QGroupBox("Обводка (Stroke)")
        f_stroke = QFormLayout()
        self._style_widgets["stroke_enabled"] = QCheckBox()
        f_stroke.addRow("Включить:", self._style_widgets["stroke_enabled"])
        self._style_widgets["stroke_size"] = QSpinBox()
        self._style_widgets["stroke_size"].setRange(0, 100)
        f_stroke.addRow("Размер (px):", self._style_widgets["stroke_size"])
        self._style_widgets["stroke_color_hex"] = QLineEdit()
        self._style_widgets["stroke_color_hex"].setMaxLength(6)
        self._style_widgets["stroke_color_hex"].setPlaceholderText("FFFFFF")
        f_stroke.addRow("Цвет (HEX):", self._style_widgets["stroke_color_hex"])
        self._style_widgets["stroke_position"] = QComboBox()
        self._style_widgets["stroke_position"].addItems(["outside", "inside", "center"])
        f_stroke.addRow("Позиция:", self._style_widgets["stroke_position"])
        self._style_widgets["stroke_opacity"] = QSpinBox()
        self._style_widgets["stroke_opacity"].setRange(0, 100)
        f_stroke.addRow("Непрозрачность:", self._style_widgets["stroke_opacity"])
        g_stroke.setLayout(f_stroke)
        self._form_layout.addWidget(g_stroke)

        # --- Свечение (Glow) ---
        g_glow = QGroupBox("Внешнее свечение (Glow)")
        f_glow = QFormLayout()
        self._style_widgets["glow_enabled"] = QCheckBox()
        f_glow.addRow("Включить:", self._style_widgets["glow_enabled"])
        self._style_widgets["glow_color_hex"] = QLineEdit()
        self._style_widgets["glow_color_hex"].setMaxLength(6)
        self._style_widgets["glow_color_hex"].setPlaceholderText("000000")
        f_glow.addRow("Цвет (HEX):", self._style_widgets["glow_color_hex"])
        self._style_widgets["glow_size"] = QDoubleSpinBox()
        self._style_widgets["glow_size"].setRange(0, 200)
        self._style_widgets["glow_size"].setDecimals(1)
        f_glow.addRow("Размер (blur px):", self._style_widgets["glow_size"])
        self._style_widgets["glow_spread"] = QDoubleSpinBox()
        self._style_widgets["glow_spread"].setRange(0, 100)
        f_glow.addRow("Размах (%):", self._style_widgets["glow_spread"])
        self._style_widgets["glow_opacity"] = QDoubleSpinBox()
        self._style_widgets["glow_opacity"].setRange(0, 100)
        f_glow.addRow("Прозрачность:", self._style_widgets["glow_opacity"])
        g_glow.setLayout(f_glow)
        self._form_layout.addWidget(g_glow)

        # --- Градиент ---
        g_grad = QGroupBox("Градиент (Gradient)")
        f_grad = QFormLayout()
        self._style_widgets["gradient_enabled"] = QCheckBox()
        f_grad.addRow("Включить:", self._style_widgets["gradient_enabled"])
        self._style_widgets["gradient_color_hex_1"] = QLineEdit()
        self._style_widgets["gradient_color_hex_1"].setMaxLength(6)
        self._style_widgets["gradient_color_hex_1"].setPlaceholderText("000000")
        f_grad.addRow("Цвет 1 (HEX):", self._style_widgets["gradient_color_hex_1"])
        self._style_widgets["gradient_color_hex_2"] = QLineEdit()
        self._style_widgets["gradient_color_hex_2"].setMaxLength(6)
        self._style_widgets["gradient_color_hex_2"].setPlaceholderText("FFFFFF")
        f_grad.addRow("Цвет 2 (HEX):", self._style_widgets["gradient_color_hex_2"])
        self._style_widgets["gradient_angle"] = QDoubleSpinBox()
        self._style_widgets["gradient_angle"].setRange(0, 360)
        f_grad.addRow("Угол (°):", self._style_widgets["gradient_angle"])
        self._style_widgets["gradient_opacity"] = QDoubleSpinBox()
        self._style_widgets["gradient_opacity"].setRange(0, 100)
        f_grad.addRow("Прозрачность:", self._style_widgets["gradient_opacity"])
        self._style_widgets["gradient_blend_mode"] = QComboBox()
        self._style_widgets["gradient_blend_mode"].addItems(["normal", "multiply", "screen", "overlay", "softlight", "hardlight"])
        f_grad.addRow("Режим наложения:", self._style_widgets["gradient_blend_mode"])
        self._style_widgets["gradient_type"] = QComboBox()
        self._style_widgets["gradient_type"].addItems(["linear", "radial", "angle", "reflected", "diamond"])
        f_grad.addRow("Тип:", self._style_widgets["gradient_type"])
        self._style_widgets["gradient_scale"] = QDoubleSpinBox()
        self._style_widgets["gradient_scale"].setRange(1, 200)
        f_grad.addRow("Масштаб (%):", self._style_widgets["gradient_scale"])
        self._style_widgets["gradient_align"] = QCheckBox()
        self._style_widgets["gradient_align"].setChecked(True)
        f_grad.addRow("Выравнивать по слою:", self._style_widgets["gradient_align"])
        self._style_widgets["gradient_reverse"] = QCheckBox()
        f_grad.addRow("Инвертировать цвета:", self._style_widgets["gradient_reverse"])
        g_grad.setLayout(f_grad)
        self._form_layout.addWidget(g_grad)
        self._form_layout.addStretch()

    def _refresh_preset_list(self):
        # #region agent log
        _debug_log("preset_editor_dialog:_refresh_preset_list", "entry", {"building_set": True}, "H4")
        # #endregion
        self._building = True
        self._preset_list.clear()
        names_order = []
        for name in self._manager.presets:
            self._preset_list.addItem(name)
            names_order.append(name)
        self._building = False
        # #region agent log
        _debug_log("preset_editor_dialog:_refresh_preset_list", "exit", {"names_order": names_order, "count": len(names_order)}, "H4")
        # #endregion

    def _get_current_preset(self) -> Optional[TitlePreset]:
        """Текущий пресет по ключу — чтобы не зависеть от порядка/сигналов."""
        if not self._current_preset_key:
            return None
        return self._manager.presets.get(self._current_preset_key)

    def _select_first(self):
        # #region agent log
        _debug_log("preset_editor_dialog:_select_first", "entry", {"count": self._preset_list.count()}, "H2")
        # #endregion
        if self._preset_list.count():
            self._preset_list.setCurrentRow(0)
            item = self._preset_list.item(0)
            if item:
                self._on_preset_item_clicked(item)
        else:
            self._current_preset = None
            self._current_preset_key = None
            self._preset_name_edit.clear()
            self._style_list.clear()

    def _on_preset_row_changed(self, row: int):
        """Только синхронизация выделения: при ложном row=0 восстанавливаем строку с _current_preset_key. Пресет меняем только по itemClicked."""
        if self._building or row < 0 or not self._current_preset_key:
            return
        items = self._preset_list.findItems(self._current_preset_key, Qt.MatchFlag.MatchExactly)
        if not items:
            return
        expected_row = self._preset_list.row(items[0])
        if row != expected_row:
            # #region agent log
            _debug_log("preset_editor_dialog:_on_preset_row_changed", "sync_restore", {"row": row, "expected_row": expected_row, "current_key": self._current_preset_key}, "H1")
            # #endregion
            self._preset_list.blockSignals(True)
            self._preset_list.setCurrentRow(expected_row)
            self._preset_list.blockSignals(False)

    def _on_preset_item_clicked(self, item: QListWidgetItem):
        """Смена пресета только по явному клику по элементу списка пресетов."""
        if self._building or not item:
            return
        name = item.text()
        # #region agent log
        _debug_log("preset_editor_dialog:_on_preset_item_clicked", "before_load", {"name": name}, "H4")
        # #endregion
        self._flush_current_style_to_model()
        preset = self._manager.presets.get(name)
        if not preset:
            return
        self._current_preset_key = name
        self._current_preset = preset
        self._last_preset_change_time = time.time()
        self._preset_list.blockSignals(True)
        self._preset_name_edit.blockSignals(True)
        self._preset_name_edit.setText(name)
        self._preset_name_edit.blockSignals(False)
        preset_for_styles = self._get_current_preset()
        # #region agent log
        _debug_log("preset_editor_dialog:_on_preset_item_clicked", "before_style_list_clear", {"current_preset_key": self._current_preset_key}, "H5")
        # #endregion
        self._style_list.blockSignals(True)
        self._style_list.clear()
        if preset_for_styles:
            for style_name in sorted(preset_for_styles.styles.keys()):
                self._style_list.addItem(style_name)
        self._style_list.blockSignals(False)
        if self._style_list.count():
            self._style_list.setCurrentRow(0)
        else:
            self._current_style_name = None
            self._fill_style_form(None)
        self._preset_list.blockSignals(False)
        # #region agent log
        _debug_log("preset_editor_dialog:_on_preset_item_clicked", "done", {"loaded_preset_key": self._current_preset_key}, "H1")
        # #endregion

    def _on_font_name_text_changed(self, text: str):
        """Фильтрация в Python и подмена модели — встроенная фильтрация QCompleter с QStringListModel не даёт совпадений (completionCount всегда 0)."""
        full = getattr(self, "_font_list_full", None)
        c = getattr(self, "_font_completer", None)
        if not c or full is None:
            return
        text_lower = (text or "").strip().lower()
        if text_lower:
            filtered = [f for f in full if text_lower in f.lower()]
        else:
            filtered = full[:20]
        c.setModel(QStringListModel(filtered))
        c.setCompletionPrefix("")
        # #region agent log
        _debug_log("preset_editor_dialog:_on_font_name_text_changed", "entry", {"text_len": len(text), "filtered_count": len(filtered), "completionCount": c.completionCount()}, "H2")
        # #endregion
        # Не показывать список, если одно совпадение и оно совпадает с введённым текстом 1 в 1
        show_popup = bool(filtered)
        if len(filtered) == 1 and text_lower and filtered[0].strip().lower() == text_lower:
            show_popup = False
        if show_popup:
            c.complete()

    def _on_preset_name_changed(self, text: str):
        if not text.strip() or not self._current_preset_key:
            return
        old_name = self._current_preset_key
        if old_name in self._manager.presets and old_name != text.strip():
            self._manager.presets[text.strip()] = self._manager.presets.pop(old_name)
            self._current_preset_key = text.strip()
            preset = self._get_current_preset()
            if preset:
                preset.name = text.strip()
            self._current_preset = preset
            self._refresh_preset_list()
            idx = self._preset_list.findItems(text.strip(), Qt.MatchFlag.MatchExactly)
            if idx:
                self._preset_list.setCurrentItem(idx[0])

    def _on_style_row_changed(self, row: int):
        preset = self._get_current_preset()
        if self._building or row < 0 or not preset:
            return
        style_names = sorted(preset.styles.keys())
        if row >= len(style_names):
            return
        style_name = style_names[row]
        self._flush_current_style_to_model()
        self._current_style_name = style_name
        self._fill_style_form(preset.styles[style_name])

    def _fill_style_form(self, style: Optional[TextStyle]):
        self._building = True
        if not style:
            full = full_default_text_style()
            style = full
        # Шрифт (блокируем сигналы, чтобы при переключении класса не открывался выпадающий список)
        font_val = getattr(style, "font_name", "ArialMT") or "ArialMT"
        w_font = self._style_widgets.get("font_name")
        if w_font is not None:
            w_font.blockSignals(True)
        self._set_text("font_name", font_val)
        if w_font is not None:
            w_font.blockSignals(False)
        # #region agent log
        _debug_log("preset_editor_dialog:_fill_style_form", "set_font_name", {"value": font_val[:40] if font_val else "", "_building": self._building}, "H4")
        # #endregion
        self._set_value("font_size", getattr(style, "font_size", 30.0))
        self._set_text("color_hex", (getattr(style, "color_hex", "000000") or "000000").lstrip("#"))
        # Типографика
        lead = getattr(style, "leading", "auto")
        self._set_text("leading", "auto" if lead == "auto" else str(lead))
        self._set_value("tracking", getattr(style, "tracking", 0))
        self._set_value("horizontal_scale", getattr(style, "horizontal_scale", 100))
        self._set_value("vertical_scale", getattr(style, "vertical_scale", 100))
        self._set_combo("justification", getattr(style, "justification", "center"))
        self._set_combo("anti_alias_method", getattr(style, "anti_alias_method", "sharp"))
        self._set_value("padding_x", getattr(style, "padding_x", 0))
        self._set_value("padding_y", getattr(style, "padding_y", 0))
        self._set_check("faux_bold", getattr(style, "faux_bold", False))
        self._set_check("faux_italic", getattr(style, "faux_italic", False))
        self._set_check("all_caps", getattr(style, "all_caps", False))
        self._set_check("small_caps", getattr(style, "small_caps", False))
        self._set_check("hyphenation", getattr(style, "hyphenation", False))
        self._set_check("hanging_punctuation", getattr(style, "hanging_punctuation", False))
        # Stroke
        s = getattr(style, "stroke", None) or StrokeSettings()
        self._set_check("stroke_enabled", getattr(s, "enabled", False))
        self._set_value("stroke_size", getattr(s, "size", 3))
        self._set_text("stroke_color_hex", (getattr(s, "color_hex", "FFFFFF") or "FFFFFF").lstrip("#"))
        self._set_combo("stroke_position", getattr(s, "position", "outside"))
        self._set_value("stroke_opacity", getattr(s, "opacity", 100))
        # Glow
        g = getattr(style, "glow", None) or GlowSettings()
        self._set_check("glow_enabled", getattr(g, "enabled", False))
        self._set_text("glow_color_hex", (getattr(g, "color_hex", "000000") or "000000").lstrip("#"))
        self._set_value("glow_size", getattr(g, "size", 10.0))
        self._set_value("glow_spread", getattr(g, "spread", 0.0))
        self._set_value("glow_opacity", getattr(g, "opacity", 100.0))
        # Gradient
        gr = getattr(style, "gradient", None) or GradientSettings()
        self._set_check("gradient_enabled", getattr(gr, "enabled", False))
        self._set_text("gradient_color_hex_1", (getattr(gr, "color_hex_1", "000000") or "000000").lstrip("#"))
        self._set_text("gradient_color_hex_2", (getattr(gr, "color_hex_2", "FFFFFF") or "FFFFFF").lstrip("#"))
        self._set_value("gradient_angle", getattr(gr, "angle", 90.0))
        self._set_value("gradient_opacity", getattr(gr, "opacity", 100.0))
        self._set_combo("gradient_blend_mode", getattr(gr, "blend_mode", "normal"))
        self._set_combo("gradient_type", getattr(gr, "type", "linear"))
        self._set_value("gradient_scale", getattr(gr, "scale", 100.0))
        self._set_check("gradient_align", getattr(gr, "align", True))
        self._set_check("gradient_reverse", getattr(gr, "reverse", False))
        self._building = False

    def _set_text(self, key: str, val: str):
        w = self._style_widgets.get(key)
        if not w:
            return
        s = str(val) if val is not None else ""
        if hasattr(w, "setCurrentText"):
            w.setCurrentText(s)
        elif hasattr(w, "setText"):
            w.setText(s)

    def _set_value(self, key: str, val):
        w = self._style_widgets.get(key)
        if w and hasattr(w, "setValue"):
            v = val if val is not None else 0
            if isinstance(w, QSpinBox):
                w.setValue(int(v))
            else:
                w.setValue(float(v))

    def _set_check(self, key: str, val: bool):
        w = self._style_widgets.get(key)
        if w and hasattr(w, "setChecked"):
            w.setChecked(bool(val))

    def _set_combo(self, key: str, val: str):
        w = self._style_widgets.get(key)
        if w and hasattr(w, "setCurrentText"):
            w.setCurrentText(str(val) if val else "")

    def _flush_current_style_to_model(self):
        """Записать текущие значения формы в модель (preset.styles[name])."""
        preset = self._get_current_preset()
        if not preset or not self._current_style_name:
            return
        style = preset.styles.get(self._current_style_name)
        if not style:
            return
        # Read from form (QComboBox — currentText(), остальные — text())
        def get_text(k):
            if k not in self._style_widgets:
                return ""
            w = self._style_widgets[k]
            return (w.currentText() if hasattr(w, "currentText") else w.text()).strip()
        def get_val(k): return self._style_widgets[k].value() if k in self._style_widgets else 0
        def get_check(k): return self._style_widgets[k].isChecked() if k in self._style_widgets else False
        def get_combo(k): return self._style_widgets[k].currentText() if k in self._style_widgets else ""

        style.font_name = get_text("font_name") or "ArialMT"
        style.font_size = get_val("font_size") if get_val("font_size") > 0 else 30.0
        style.color_hex = get_text("color_hex") or "000000"
        lead = get_text("leading")
        style.leading = int(lead) if lead.isdigit() else (float(lead) if lead.replace(".", "").isdigit() else "auto")
        style.tracking = get_val("tracking")
        style.horizontal_scale = get_val("horizontal_scale")
        style.vertical_scale = get_val("vertical_scale")
        style.justification = get_combo("justification") or "center"
        style.anti_alias_method = get_combo("anti_alias_method") or "sharp"
        style.padding_x = get_val("padding_x")
        style.padding_y = get_val("padding_y")
        style.faux_bold = get_check("faux_bold")
        style.faux_italic = get_check("faux_italic")
        style.all_caps = get_check("all_caps")
        style.small_caps = get_check("small_caps")
        style.hyphenation = get_check("hyphenation")
        style.hanging_punctuation = get_check("hanging_punctuation")
        style.stroke.enabled = get_check("stroke_enabled")
        style.stroke.size = get_val("stroke_size")
        style.stroke.color_hex = get_text("stroke_color_hex") or "FFFFFF"
        style.stroke.position = get_combo("stroke_position") or "outside"
        style.stroke.opacity = get_val("stroke_opacity")
        style.glow.enabled = get_check("glow_enabled")
        style.glow.color_hex = get_text("glow_color_hex") or "000000"
        style.glow.size = get_val("glow_size")
        style.glow.spread = get_val("glow_spread")
        style.glow.opacity = get_val("glow_opacity")
        style.gradient.enabled = get_check("gradient_enabled")
        style.gradient.color_hex_1 = get_text("gradient_color_hex_1") or "000000"
        style.gradient.color_hex_2 = get_text("gradient_color_hex_2") or "FFFFFF"
        style.gradient.angle = get_val("gradient_angle")
        style.gradient.opacity = get_val("gradient_opacity")
        style.gradient.blend_mode = get_combo("gradient_blend_mode") or "normal"
        style.gradient.type = get_combo("gradient_type") or "linear"
        style.gradient.scale = get_val("gradient_scale")
        style.gradient.align = get_check("gradient_align")
        style.gradient.reverse = get_check("gradient_reverse")

    def _add_preset(self):
        name, ok = _ask_string(self, "Новый пресет", "Имя пресета:", "Новый пресет")
        if not ok or not name.strip():
            return
        name = name.strip()
        if name in self._manager.presets:
            QMessageBox.warning(self, "Ошибка", "Пресет с таким именем уже есть.")
            return
        full = full_default_text_style()
        self._manager.presets[name] = TitlePreset(name=name, styles={"default": full})
        self._refresh_preset_list()
        row = self._preset_list.count() - 1
        self._preset_list.setCurrentRow(row)
        item = self._preset_list.item(row)
        if item:
            self._on_preset_item_clicked(item)

    def _delete_preset(self):
        name = self._preset_list.currentItem().text() if self._preset_list.currentItem() else None
        if not name:
            return
        if QMessageBox.question(self, "Удалить пресет", f"Удалить пресет «{name}»?", QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No) != QMessageBox.StandardButton.Yes:
            return
        self._flush_current_style_to_model()
        self._manager.presets.pop(name, None)
        self._refresh_preset_list()
        self._select_first()

    def _duplicate_preset(self):
        name = self._preset_list.currentItem().text() if self._preset_list.currentItem() else None
        if not name:
            return
        preset = self._manager.get_preset(name)
        if not preset:
            return
        new_name = f"{name} (копия)"
        if new_name in self._manager.presets:
            i = 1
            while f"{name} (копия {i})" in self._manager.presets:
                i += 1
            new_name = f"{name} (копия {i})"
        import copy
        new_preset = TitlePreset(name=new_name, styles={k: copy.deepcopy(v) for k, v in preset.styles.items()})
        self._manager.presets[new_name] = new_preset
        self._refresh_preset_list()
        idx = self._preset_list.findItems(new_name, Qt.MatchFlag.MatchExactly)
        if idx:
            self._preset_list.setCurrentItem(idx[0])
            self._on_preset_item_clicked(idx[0])

    def _add_style(self):
        preset = self._get_current_preset()
        if not preset:
            return
        style_name, ok = _ask_string(self, "Новый стиль", "Ключ стиля (например speech, screams, thought):", "speech")
        if not ok or not style_name.strip():
            return
        style_name = style_name.strip().lower().replace(" ", "_")
        if style_name in preset.styles:
            QMessageBox.warning(self, "Ошибка", "Стиль с таким именем уже есть.")
            return
        base = preset.styles.get("default") or full_default_text_style()
        preset.styles[style_name] = merge_style(base, None)
        self._style_list.addItem(style_name)
        self._style_list.setCurrentRow(self._style_list.count() - 1)

    def _delete_style(self):
        preset = self._get_current_preset()
        if not preset or not self._current_style_name:
            return
        if self._current_style_name == "default":
            QMessageBox.warning(self, "Ошибка", "Стиль «default» нельзя удалить — в нём заданы все параметры пресета.")
            return
        if QMessageBox.question(self, "Удалить стиль", f"Удалить стиль «{self._current_style_name}»?", QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No) != QMessageBox.StandardButton.Yes:
            return
        preset.styles.pop(self._current_style_name, None)
        row = self._style_list.currentRow()
        self._style_list.takeItem(row)
        if self._style_list.count():
            self._style_list.setCurrentRow(min(row, self._style_list.count() - 1))
        self._current_style_name = None

    def _save_and_accept(self):
        self._flush_current_style_to_model()
        # Убедиться, что у каждого пресета есть default с полным набором
        for p in self._manager.presets.values():
            if "default" not in p.styles:
                p.styles["default"] = full_default_text_style()
            else:
                p.styles["default"] = merge_style(full_default_text_style(), p.styles["default"])
        try:
            self._manager.save_presets()
        except Exception as e:
            QMessageBox.critical(self, "Ошибка", f"Не удалось сохранить пресеты: {e}")
            return
        self.presets_saved.emit()
        self.accept()

    def showEvent(self, event):
        super().showEvent(event)
        apply_dark_title_bar(self)


def _ask_string(parent: QWidget, title: str, label: str, default: str = ""):
    from PyQt6.QtWidgets import QInputDialog
    value, ok = QInputDialog.getText(parent, title, label, text=default)
    return (value.strip(), ok)
