# -*- coding: utf-8 -*-
"""
Application settings dialog.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from dataclasses import asdict, dataclass
from typing import Optional

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QColor, QPainter, QPen
from PyQt6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSlider,
    QSpinBox,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from UI.components.key_capture_edit import KeyCaptureEdit
from UI.theme import apply_dark_title_bar


@dataclass
class AppSettings:
    """Application settings."""

    thought_color_priority: bool = False
    filter_logos: bool = False
    mask_text_inset_percent: int = 10
    mask_use_class_defaults: bool = True
    mask_speech_inset_percent: int = 10
    mask_thought_inset_percent: int = 18
    mask_screams_inset_percent: int = 14
    mask_radio_inset_percent: int = 12
    mask_square_inset_percent: int = 8
    redakt_erase_modifier: str = "Shift"
    export_psd_debug_txt: bool = True

    @classmethod
    def load(cls, path: Optional[str] = None) -> "AppSettings":
        if path is None:
            path = cls._default_path()
        try:
            if os.path.exists(path):
                with open(path, "r", encoding="utf-8") as file:
                    data = json.load(file)
                valid_keys = set(cls.__annotations__.keys())
                filtered = {key: value for key, value in data.items() if key in valid_keys}
                return cls(**filtered)
        except Exception as error:
            print(f"[AppSettings] Failed to load: {error}")
        return cls()

    def save(self, path: Optional[str] = None) -> None:
        if path is None:
            path = self._default_path()
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w", encoding="utf-8") as file:
                json.dump(asdict(self), file, indent=2, ensure_ascii=False)
        except Exception as error:
            print(f"[AppSettings] Failed to save: {error}")

    @staticmethod
    def _default_path() -> str:
        return os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
            "config",
            "app_settings.json",
        )


class BubbleMaskPreviewWidget(QWidget):
    """Small preview for text-safe inset."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._inset_percent = 10
        self.setMinimumSize(180, 180)

    def set_inset_percent(self, value: int) -> None:
        self._inset_percent = max(0, min(100, int(value)))
        self.update()

    def paintEvent(self, event):  # noqa: N802
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.fillRect(self.rect(), QColor("#2B2B2B"))

        frame_rect = self.rect().adjusted(16, 16, -16, -16)
        painter.setPen(QPen(QColor("#D8D8D8"), 2))
        painter.drawRect(frame_rect)

        bubble_rect = frame_rect.adjusted(22, 26, -22, -48)
        painter.setPen(QPen(QColor("#E0E0E0"), 3))
        painter.drawRoundedRect(bubble_rect, 24, 24)

        inset_ratio = self._inset_percent / 100.0
        inset_x = bubble_rect.width() * inset_ratio * 0.35
        inset_y = bubble_rect.height() * inset_ratio * 0.35
        safe_rect = bubble_rect.adjusted(
            int(inset_x),
            int(inset_y),
            -int(inset_x),
            -int(inset_y),
        )
        painter.setPen(QPen(QColor("#FF5A5A"), 3))
        painter.drawRoundedRect(safe_rect, 20, 20)

        painter.setPen(QPen(QColor("#AFAFAF"), 1))
        slider_y = frame_rect.bottom() - 18
        slider_left = frame_rect.left() + 12
        slider_right = frame_rect.right() - 12
        painter.drawLine(slider_left, slider_y, slider_right, slider_y)
        painter.drawText(slider_left - 6, slider_y + 18, "0")
        painter.drawText(slider_right - 16, slider_y + 18, "100")


class SettingsDialog(QDialog):
    settings_changed = pyqtSignal(object)
    open_style_calibration_requested = pyqtSignal()
    open_redakt_filters_requested = pyqtSignal()
    run_collision_calibration_requested = pyqtSignal()

    def __init__(
        self,
        settings: Optional[AppSettings] = None,
        parent=None,
        *,
        collision_root: str | Path | None = None,
    ):
        super().__init__(parent)
        self.settings = settings or AppSettings.load()
        self._collision_root = Path(collision_root) if collision_root else None
        self.setWindowTitle("Settings")
        self.setMinimumSize(680, 460)
        self._setup_ui()
        self._load_values()
        self._apply_dark_theme()

    def showEvent(self, event):  # noqa: N802
        super().showEvent(event)
        apply_dark_title_bar(self)

    def _apply_dark_theme(self) -> None:
        self.setStyleSheet(
            """
            QDialog { background-color: #1E1E1E; }
            QWidget#settings_right_panel, QStackedWidget { background-color: #2B2B2B; }
            QListWidget {
                background-color: #2B2B2B;
                border: none;
                border-right: 1px solid #1A1A1A;
                color: #E0E0E0;
                font-size: 13px;
            }
            QListWidget::item { padding: 12px 16px; }
            QListWidget::item:selected { background-color: #0078D4; color: #FFFFFF; }
            QListWidget::item:hover:!selected { background-color: #323232; }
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
            QLabel, QCheckBox { color: #E0E0E0; }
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
            QSpinBox, QLineEdit {
                background-color: #323232;
                color: #FFFFFF;
                border: 1px solid #1A1A1A;
                border-radius: 4px;
                padding: 4px 8px;
                min-height: 28px;
            }
            QSlider::groove:horizontal {
                border: 1px solid #1A1A1A;
                height: 6px;
                background: #3A3A3A;
                border-radius: 3px;
            }
            QSlider::handle:horizontal {
                background: #0078D4;
                border: 1px solid #1A1A1A;
                width: 14px;
                margin: -6px 0;
                border-radius: 7px;
            }
            """
        )

    def _setup_ui(self) -> None:
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self.category_list = QListWidget()
        self.category_list.setFixedWidth(180)
        self.category_list.currentRowChanged.connect(self._on_category_changed)
        layout.addWidget(self.category_list)

        right_panel = QWidget()
        right_panel.setObjectName("settings_right_panel")
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(20, 20, 20, 20)
        right_layout.setSpacing(16)

        self.pages = QStackedWidget()
        right_layout.addWidget(self.pages, 1)

        button_box = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        button_box.accepted.connect(self._on_accept)
        button_box.rejected.connect(self.reject)
        right_layout.addWidget(button_box)

        layout.addWidget(right_panel, 1)

        self._create_text_page()
        self._create_bubble_mask_page()
        self._create_developer_page()

    def _create_text_page(self) -> None:
        self.category_list.addItem(QListWidgetItem("Text"))
        page = QWidget()
        page_layout = QVBoxLayout(page)
        page_layout.setAlignment(Qt.AlignmentFlag.AlignTop)

        group = QGroupBox("Colors")
        group_layout = QFormLayout(group)

        self.chk_thought_priority = QCheckBox()
        self.chk_filter_logos = QCheckBox()
        group_layout.addRow("Prefer config color for thoughts:", self.chk_thought_priority)
        group_layout.addRow("Hide logo classes:", self.chk_filter_logos)

        page_layout.addWidget(group)

        collision_group = QGroupBox("Alt-drag collision profiles")
        collision_layout = QVBoxLayout(collision_group)
        self.collision_queue_status = QLabel()
        self.btn_run_collision_calibration = QPushButton("Train queued profiles")
        self.btn_run_collision_calibration.clicked.connect(self.run_collision_calibration_requested.emit)
        collision_layout.addWidget(self.collision_queue_status)
        collision_layout.addWidget(self.btn_run_collision_calibration)
        page_layout.addWidget(collision_group)
        self.refresh_collision_queue_status()

        page_layout.addStretch()
        self.pages.addWidget(page)

    def refresh_collision_queue_status(self, message: Optional[str] = None) -> None:
        """Show the queue state without starting Photoshop implicitly."""
        if self._collision_root is None:
            self.collision_queue_status.setText("Open a PSD Folder project to train collision profiles.")
            self.btn_run_collision_calibration.setEnabled(False)
            return
        requests = tuple((self._collision_root / "requests").glob("*.json"))
        pending = len(requests)
        ready = 0
        try:
            from experiments.offline_exact_paragraph_run_calibration_queue import promotion_status

            ready = sum(
                bool(promotion_status(self._collision_root / "runs" / request.stem / "promotion.json").get("eligible"))
                for request in requests
            )
            pending -= ready
        except Exception:
            # The button remains usable if an old or partially written run
            # cannot yet be inspected.
            pass
        self.collision_queue_status.setText(
            message or f"Queued exact profiles: {pending}; ready: {ready}"
        )
        self.btn_run_collision_calibration.setEnabled(True)

    def set_collision_calibration_running(self, running: bool, message: Optional[str] = None) -> None:
        self.btn_run_collision_calibration.setEnabled(not running and self._collision_root is not None)
        self.btn_run_collision_calibration.setText(
            "Training collision profiles..." if running else "Train queued profiles"
        )
        if message:
            self.collision_queue_status.setText(message)

    def _create_bubble_mask_page(self) -> None:
        self.category_list.addItem(QListWidgetItem("Bubble Mask"))
        page = QWidget()
        page_layout = QVBoxLayout(page)
        page_layout.setAlignment(Qt.AlignmentFlag.AlignTop)

        preview_group = QGroupBox("Text Safe Area")
        preview_layout = QVBoxLayout(preview_group)
        preview_layout.setSpacing(10)

        self.mask_preview = BubbleMaskPreviewWidget(self)
        preview_layout.addWidget(self.mask_preview, alignment=Qt.AlignmentFlag.AlignCenter)

        slider_layout = QGridLayout()
        self.mask_inset_slider = QSlider(Qt.Orientation.Horizontal)
        self.mask_inset_slider.setRange(0, 100)
        self.mask_inset_spin = QSpinBox()
        self.mask_inset_spin.setRange(0, 100)
        self.mask_inset_slider.valueChanged.connect(self.mask_inset_spin.setValue)
        self.mask_inset_spin.valueChanged.connect(self.mask_inset_slider.setValue)
        self.mask_inset_slider.valueChanged.connect(self.mask_preview.set_inset_percent)
        slider_layout.addWidget(QLabel("Global text inset (%):"), 0, 0)
        slider_layout.addWidget(self.mask_inset_slider, 0, 1)
        slider_layout.addWidget(self.mask_inset_spin, 0, 2)
        preview_layout.addLayout(slider_layout)

        self.chk_mask_use_class_defaults = QCheckBox("Use class defaults")
        preview_layout.addWidget(self.chk_mask_use_class_defaults)

        page_layout.addWidget(preview_group)

        defaults_group = QGroupBox("Class Defaults")
        defaults_layout = QFormLayout(defaults_group)
        self.spin_mask_speech = QSpinBox()
        self.spin_mask_thought = QSpinBox()
        self.spin_mask_screams = QSpinBox()
        self.spin_mask_radio = QSpinBox()
        self.spin_mask_square = QSpinBox()
        for spin in (
            self.spin_mask_speech,
            self.spin_mask_thought,
            self.spin_mask_screams,
            self.spin_mask_radio,
            self.spin_mask_square,
        ):
            spin.setRange(0, 100)
            spin.setSuffix("%")
        defaults_layout.addRow("Speech:", self.spin_mask_speech)
        defaults_layout.addRow("Thought:", self.spin_mask_thought)
        defaults_layout.addRow("Screams:", self.spin_mask_screams)
        defaults_layout.addRow("Radio:", self.spin_mask_radio)
        defaults_layout.addRow("Square:", self.spin_mask_square)
        page_layout.addWidget(defaults_group)
        page_layout.addStretch()

        self.pages.addWidget(page)

    def _create_developer_page(self) -> None:
        self.category_list.addItem(QListWidgetItem("Developer"))
        page = QWidget()
        page_layout = QVBoxLayout(page)
        page_layout.setAlignment(Qt.AlignmentFlag.AlignTop)

        binds_group = QGroupBox("Keybinds")
        binds_layout = QFormLayout(binds_group)
        self.key_sequence_redakt_erase = KeyCaptureEdit(self)
        binds_layout.addRow("Mark redakt lines as passed:", self.key_sequence_redakt_erase)
        page_layout.addWidget(binds_group)

        export_group = QGroupBox("PSD Export")
        export_layout = QFormLayout(export_group)
        self.chk_export_psd_debug_txt = QCheckBox()
        export_layout.addRow("Create debug TXT near PSD:", self.chk_export_psd_debug_txt)
        page_layout.addWidget(export_group)

        self.btn_open_style_calibration = QPushButton("Open Style Calibration (Debug)")
        self.btn_open_style_calibration.clicked.connect(self.open_style_calibration_requested.emit)
        page_layout.addWidget(self.btn_open_style_calibration)

        self.btn_open_redakt_filters = QPushButton("Redakt Filters...")
        self.btn_open_redakt_filters.clicked.connect(self.open_redakt_filters_requested.emit)
        page_layout.addWidget(self.btn_open_redakt_filters)

        page_layout.addStretch()
        self.pages.addWidget(page)

    def _load_values(self) -> None:
        self.chk_thought_priority.setChecked(self.settings.thought_color_priority)
        self.chk_filter_logos.setChecked(self.settings.filter_logos)
        self.mask_inset_slider.setValue(int(self.settings.mask_text_inset_percent))
        self.chk_mask_use_class_defaults.setChecked(bool(self.settings.mask_use_class_defaults))
        self.spin_mask_speech.setValue(int(self.settings.mask_speech_inset_percent))
        self.spin_mask_thought.setValue(int(self.settings.mask_thought_inset_percent))
        self.spin_mask_screams.setValue(int(self.settings.mask_screams_inset_percent))
        self.spin_mask_radio.setValue(int(self.settings.mask_radio_inset_percent))
        self.spin_mask_square.setValue(int(self.settings.mask_square_inset_percent))
        self.key_sequence_redakt_erase.setKeySequenceString(self.settings.redakt_erase_modifier or "Shift")
        self.chk_export_psd_debug_txt.setChecked(bool(self.settings.export_psd_debug_txt))
        self.mask_preview.set_inset_percent(int(self.settings.mask_text_inset_percent))

        if self.category_list.count() > 0:
            self.category_list.setCurrentRow(0)

    def _on_category_changed(self, row: int) -> None:
        self.pages.setCurrentIndex(row)

    def _on_accept(self) -> None:
        self.settings.thought_color_priority = self.chk_thought_priority.isChecked()
        self.settings.filter_logos = self.chk_filter_logos.isChecked()
        self.settings.mask_text_inset_percent = self.mask_inset_spin.value()
        self.settings.mask_use_class_defaults = self.chk_mask_use_class_defaults.isChecked()
        self.settings.mask_speech_inset_percent = self.spin_mask_speech.value()
        self.settings.mask_thought_inset_percent = self.spin_mask_thought.value()
        self.settings.mask_screams_inset_percent = self.spin_mask_screams.value()
        self.settings.mask_radio_inset_percent = self.spin_mask_radio.value()
        self.settings.mask_square_inset_percent = self.spin_mask_square.value()
        self.settings.redakt_erase_modifier = self.key_sequence_redakt_erase.keySequenceString()
        self.settings.export_psd_debug_txt = self.chk_export_psd_debug_txt.isChecked()
        self.settings.save()
        self.settings_changed.emit(self.settings)
        self.accept()

    def get_settings(self) -> AppSettings:
        return self.settings
