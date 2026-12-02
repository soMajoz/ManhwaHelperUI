# -*- coding: utf-8 -*-
"""
Style Calibration Dialog - калибровка детектора стилей и отладочные инструменты (Photoshop-like тёмная тема).
"""

from dataclasses import replace

from PyQt6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QFormLayout, QGroupBox,
    QDoubleSpinBox, QSpinBox, QPushButton, QLabel, QTextEdit,
    QTabWidget, QWidget, QPlainTextEdit, QFileDialog
)
from PyQt6.QtCore import Qt
from utils.yolo_style_detector import YOLOStyleDetectorConfig
from UI.theme import apply_dark_title_bar


def _photoshop_dark_stylesheet():
    """Стили диалога в духе Photoshop (тёмная тема)."""
    return """
    QDialog { background-color: #1E1E1E; }
    QTabWidget::pane {
        border: 1px solid #1A1A1A;
        background-color: #2B2B2B;
        border-radius: 4px;
        top: -1px;
    }
    QTabBar::tab {
        background-color: #323232;
        color: #E0E0E0;
        padding: 8px 16px;
        margin-right: 2px;
        border: 1px solid #1A1A1A;
        border-bottom: none;
        border-top-left-radius: 4px;
        border-top-right-radius: 4px;
    }
    QTabBar::tab:selected { background-color: #0078D4; color: #FFFFFF; }
    QTabBar::tab:hover:!selected { background-color: #404040; }
    QGroupBox {
        color: #E0E0E0;
        font-weight: bold;
        border: 1px solid #1A1A1A;
        border-radius: 4px;
        margin-top: 10px;
    }
    QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 6px; }
    QLabel { color: #E0E0E0; }
    QDoubleSpinBox, QSpinBox, QLineEdit, QPlainTextEdit, QTextEdit {
        background-color: #323232;
        color: #FFFFFF;
        border: 1px solid #1A1A1A;
        border-radius: 4px;
        padding: 4px 8px;
        min-height: 24px;
    }
    QPushButton {
        background-color: #454545;
        color: #FFFFFF;
        border: 1px solid #1A1A1A;
        border-radius: 4px;
        padding: 6px 12px;
    }
    QPushButton:hover { background-color: #525252; }
    QPushButton:pressed { background-color: #262626; }
    """


class StyleCalibrationDialog(QDialog):
    """Диалог калибровки YOLO-seg Style Detector и отладочных инструментов."""

    def __init__(self, config: YOLOStyleDetectorConfig, parent=None):
        super().__init__(parent)
        self.config = config
        self.main_window = parent
        self.setWindowTitle("Style Calibration (Debug)")
        self.setMinimumSize(520, 480)
        self.setStyleSheet(_photoshop_dark_stylesheet())

        layout = QVBoxLayout(self)

        tabs = QTabWidget()
        tabs.addTab(self._create_style_tab(), "Style Calibration")
        tabs.addTab(self._create_logs_tab(), "Логи / Отладка")
        layout.addWidget(tabs)

        btn_layout = QHBoxLayout()
        btn_layout.addStretch()
        self.btn_apply = QPushButton("Apply")
        self.btn_apply.clicked.connect(self._apply_and_close)
        self.btn_cancel = QPushButton("Cancel")
        self.btn_cancel.clicked.connect(self.reject)
        btn_layout.addWidget(self.btn_apply)
        btn_layout.addWidget(self.btn_cancel)
        layout.addLayout(btn_layout)

    def showEvent(self, event):
        super().showEvent(event)
        apply_dark_title_bar(self)

    def _create_style_tab(self) -> QWidget:
        """Вкладка калибровки стилей."""
        page = QWidget()
        layout = QVBoxLayout(page)

        params_group = QGroupBox("Параметры калибровки")
        form = QFormLayout()
        self.spin_gradient_threshold = QDoubleSpinBox()
        self.spin_gradient_threshold.setRange(5.0, 100.0)
        self.spin_gradient_threshold.setValue(self.config.gradient_threshold)
        self.spin_gradient_threshold.setSingleStep(5.0)
        self.spin_gradient_threshold.setToolTip("Минимальная разница цветов для определения градиента")
        form.addRow("Gradient threshold:", self.spin_gradient_threshold)

        self.spin_near_black = QSpinBox()
        self.spin_near_black.setRange(0, 100)
        self.spin_near_black.setValue(self.config.near_black_threshold)
        form.addRow("Near black threshold:", self.spin_near_black)

        self.spin_near_white = QSpinBox()
        self.spin_near_white.setRange(150, 255)
        self.spin_near_white.setValue(self.config.near_white_threshold)
        form.addRow("Near white threshold:", self.spin_near_white)

        self.spin_segment_conf = QDoubleSpinBox()
        self.spin_segment_conf.setRange(0.01, 0.99)
        self.spin_segment_conf.setValue(self.config.segment_conf)
        self.spin_segment_conf.setSingleStep(0.02)
        self.spin_segment_conf.setDecimals(2)
        form.addRow("Segment confidence:", self.spin_segment_conf)

        self.spin_min_text = QSpinBox()
        self.spin_min_text.setRange(5, 200)
        self.spin_min_text.setValue(self.config.min_text_pixels)
        form.addRow("Min text pixels:", self.spin_min_text)

        self.spin_min_stroke = QSpinBox()
        self.spin_min_stroke.setRange(5, 100)
        self.spin_min_stroke.setValue(self.config.min_stroke_pixels)
        form.addRow("Min stroke pixels:", self.spin_min_stroke)

        self.spin_min_glow = QSpinBox()
        self.spin_min_glow.setRange(5, 100)
        self.spin_min_glow.setValue(self.config.min_glow_pixels)
        form.addRow("Min glow pixels:", self.spin_min_glow)

        params_group.setLayout(form)
        layout.addWidget(params_group)

        preview_group = QGroupBox("Preview (первый бабл)")
        preview_layout = QVBoxLayout()
        self.btn_preview = QPushButton("▶ Preview")
        self.btn_preview.setToolTip("Запустить детекцию на первом бабле и показать результат")
        self.btn_preview.clicked.connect(self._on_preview)
        preview_layout.addWidget(self.btn_preview)
        self.text_result = QTextEdit()
        self.text_result.setReadOnly(True)
        self.text_result.setMaximumHeight(120)
        self.text_result.setPlaceholderText("Нажмите Preview для отображения результата...")
        preview_layout.addWidget(self.text_result)
        preview_group.setLayout(preview_layout)
        layout.addWidget(preview_group)

        layout.addStretch()
        return page

    def _create_logs_tab(self) -> QWidget:
        """Вкладка логов и отладочной информации."""
        page = QWidget()
        layout = QVBoxLayout(page)
        group = QGroupBox("Отладочные файлы и логи")
        group_layout = QVBoxLayout(group)
        self.log_text = QPlainTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setPlaceholderText("Здесь можно просматривать последние логи...")
        self.log_text.setMinimumHeight(120)
        group_layout.addWidget(self.log_text)
        btn_refresh_log = QPushButton("Обновить логи (debug_perplexity, debug_redakt_vector)")
        btn_refresh_log.clicked.connect(self._refresh_debug_logs)
        group_layout.addWidget(btn_refresh_log)
        layout.addWidget(group)
        return page

    def _get_config_from_ui(self) -> YOLOStyleDetectorConfig:
        return replace(
            self.config,
            gradient_threshold=self.spin_gradient_threshold.value(),
            near_black_threshold=self.spin_near_black.value(),
            near_white_threshold=self.spin_near_white.value(),
            segment_conf=self.spin_segment_conf.value(),
            min_text_pixels=self.spin_min_text.value(),
            min_stroke_pixels=self.spin_min_stroke.value(),
            min_glow_pixels=self.spin_min_glow.value(),
        )

    def _sync_ui_from_config(self, cfg: YOLOStyleDetectorConfig):
        self.spin_gradient_threshold.setValue(cfg.gradient_threshold)
        self.spin_near_black.setValue(cfg.near_black_threshold)
        self.spin_near_white.setValue(cfg.near_white_threshold)
        self.spin_segment_conf.setValue(cfg.segment_conf)
        self.spin_min_text.setValue(cfg.min_text_pixels)
        self.spin_min_stroke.setValue(cfg.min_stroke_pixels)
        self.spin_min_glow.setValue(cfg.min_glow_pixels)

    def _on_preview(self):
        """Запуск preview на первом бабле."""
        cfg = self._get_config_from_ui()
        if not self.main_window or not self.main_window.canvas.current_bubbles:
            self.text_result.setPlainText("Нет баблов для preview. Сначала выполните SCAN PS.")
            return

        import cv2
        import numpy as np
        from UI.workers.style_detection_worker import (
            _build_local_region_mask,
            _create_style_detector,
        )

        self.text_result.setPlainText("Запуск preview...")

        img_path = self.main_window.canvas.current_image_path
        if not img_path or not __import__('os').path.exists(img_path):
            self.text_result.setPlainText("Ошибка: нет загруженного изображения.")
            return

        try:
            with open(img_path, 'rb') as f:
                nparr = np.frombuffer(f.read(), np.uint8)
            full_img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            if full_img is None:
                self.text_result.setPlainText("Ошибка: не удалось загрузить изображение.")
                return
        except Exception as e:
            self.text_result.setPlainText(f"Ошибка: {e}")
            return

        item = self.main_window.canvas.current_bubbles[0]
        bbox = (item.bubble_data.x, item.bubble_data.y, item.bubble_data.w, item.bubble_data.h)

        detector, backend, warning = _create_style_detector(cfg)
        region_mask = _build_local_region_mask(item.bubble_data)
        if backend == "semantic ensemble":
            styles = detector.detect_styles(
                full_img,
                bbox,
                region_mask=region_mask,
                text_hint=getattr(item.bubble_data, "text_content", ""),
            )
        elif backend == "YOLO-seg":
            styles = detector.detect_styles(full_img, bbox, region_mask=region_mask)
        else:
            styles = detector.detect_styles(full_img, bbox)
        lines = [
            f"backend: {backend}",
            f"warning: {warning}" if warning else "warning: none",
            f"text_color: {styles.get('text_color', '#000000')}",
            f"stroke: enabled={styles.get('stroke', {}).get('enabled', False)}",
        ]
        st = styles.get('stroke', {})
        if st.get('enabled'):
            lines.append(f"  color={st.get('color')}, width={st.get('width')}")
        lines.append(f"double_stroke: enabled={styles.get('double_stroke', {}).get('enabled', False)}")
        st2 = styles.get('double_stroke', {})
        if st2.get('enabled'):
            lines.append(f"  color={st2.get('color')}, width={st2.get('width')}")
        lines.append(f"gradient: enabled={styles.get('gradient', {}).get('enabled', False)}")
        gr = styles.get('gradient', {})
        if gr.get('enabled'):
            lines.append(f"  colors={gr.get('colors')}, angle={gr.get('angle')}")
        lines.append(f"glow: enabled={styles.get('glow', {}).get('enabled', False)}")
        gl = styles.get('glow', {})
        if gl.get('enabled'):
            lines.append(f"  color={gl.get('color')}, size={gl.get('size')}, spread={gl.get('spread')}")
        self.text_result.setPlainText("\n".join(lines))

    def _apply_and_close(self):
        cfg = self._get_config_from_ui()
        self.config.gradient_threshold = cfg.gradient_threshold
        self.config.near_black_threshold = cfg.near_black_threshold
        self.config.near_white_threshold = cfg.near_white_threshold
        self.config.segment_conf = cfg.segment_conf
        self.config.min_text_pixels = cfg.min_text_pixels
        self.config.min_stroke_pixels = cfg.min_stroke_pixels
        self.config.min_glow_pixels = cfg.min_glow_pixels

        if self.main_window and hasattr(self.main_window, 'yolo_style_detector') and self.main_window.yolo_style_detector:
            self.main_window.yolo_style_detector.set_config(self.config)

        self.accept()

    def _refresh_debug_logs(self):
        """Показать содержимое отладочных файлов (perplexity, redakt vector)."""
        import os
        project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        parts = []
        for name in ("debug_perplexity.txt", "debug_redakt_vector.json"):
            path = os.path.join(project_root, name)
            if os.path.isfile(path):
                try:
                    with open(path, "r", encoding="utf-8", errors="replace") as f:
                        parts.append(f"=== {name} ===\n{f.read()}\n")
                except Exception as e:
                    parts.append(f"=== {name} (ошибка: {e}) ===\n")
            else:
                parts.append(f"=== {name} (файл не найден) ===\n")
        self.log_text.setPlainText("".join(parts) if parts else "Нет отладочных файлов.")
