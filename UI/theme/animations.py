# -*- coding: utf-8 -*-
"""
Smooth UI animations for Photoshop Dark theme.
- AnimatedHoverButton: QPropertyAnimation for background-color fade on hover.
- ScanPulseAnimation: pulse/glow on Scan PS button while process is running.
"""

from PyQt6.QtWidgets import QPushButton
from PyQt6.QtCore import QPropertyAnimation, QEasingCurve, pyqtProperty, QObject, QEvent


# Photoshop Dark palette for interpolation
_BG_NORMAL = (0x45, 0x45, 0x45)   # #454545
_BG_HOVER = (0x52, 0x52, 0x52)    # #525252
_BG_PRESSED = (0x26, 0x26, 0x26)  # #262626
_BORDER = "#1A1A1A"


def _lerp_rgb(a, b, t):
    return (
        int(a[0] + (b[0] - a[0]) * t),
        int(a[1] + (b[1] - a[1]) * t),
        int(a[2] + (b[2] - a[2]) * t),
    )


def _rgb_hex(rgb):
    return f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"


class AnimatedHoverButton(QPushButton):
    """
    QPushButton with smooth hover background fade using QPropertyAnimation.
    Use instead of QPushButton where you want hover transition (no CSS transitions in Qt).
    """
    def __init__(self, text="", parent=None, normal_rgb=_BG_NORMAL, hover_rgb=_BG_HOVER,
                 pressed_rgb=_BG_PRESSED, border=_BORDER):
        super().__init__(text, parent)
        self._hover_value = 0.0  # 0 = normal, 1 = hover
        self._normal_rgb = normal_rgb
        self._hover_rgb = hover_rgb
        self._pressed_rgb = pressed_rgb
        self._border = border
        self._pressed = False

        self._anim = QPropertyAnimation(self, b"hoverValue")
        self._anim.setDuration(150)
        self._anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._update_style()

    def get_hover_value(self):
        return self._hover_value

    def set_hover_value(self, value):
        self._hover_value = max(0.0, min(1.0, value))
        self._update_style()

    hoverValue = pyqtProperty(float, get_hover_value, set_hover_value)

    def _update_style(self):
        if self._pressed:
            bg = _rgb_hex(self._pressed_rgb)
        else:
            rgb = _lerp_rgb(self._normal_rgb, self._hover_rgb, self._hover_value)
            bg = _rgb_hex(rgb)
        self.setStyleSheet(f"""
            QPushButton {{
                background-color: {bg};
                color: #FFFFFF;
                border: 1px solid {self._border};
                border-radius: 4px;
                padding: 6px 12px;
                font-size: 13px;
                min-height: 28px;
                outline: none;
            }}
            QPushButton:focus {{
                outline: none;
                border: 1px solid {self._border};
            }}
            QPushButton:disabled {{
                background-color: #2A2A2A;
                color: #666666;
            }}
        """)

    def enterEvent(self, event: QEvent):
        super().enterEvent(event)
        if not self.isEnabled() or self._pressed:
            return
        self._anim.stop()
        self._anim.setStartValue(self._hover_value)
        self._anim.setEndValue(1.0)
        self._anim.start()

    def leaveEvent(self, event: QEvent):
        super().leaveEvent(event)
        self._pressed = False
        self._anim.stop()
        self._anim.setStartValue(self._hover_value)
        self._anim.setEndValue(0.0)
        self._anim.start()

    def mousePressEvent(self, event):
        self._pressed = True
        self._update_style()
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event):
        self._pressed = False
        self._update_style()
        super().mouseReleaseEvent(event)


class ScanPulseAnimation(QObject):
    """
    Pulse/glow effect for the Scan PS button while a process is running.
    Animates border/background intensity (0..1) in a loop.
    """
    def __init__(self, button: QPushButton, parent=None):
        super().__init__(parent)
        self._button = button
        self._pulse_value = 0.0
        self._running = False
        self._anim = QPropertyAnimation(self, b"pulseValue")
        self._anim.setDuration(800)
        self._anim.setEasingCurve(QEasingCurve.Type.InOutSine)
        self._anim.setStartValue(0.0)
        self._anim.setEndValue(1.0)
        self._anim.finished.connect(self._on_cycle_finished)

    def get_pulse_value(self):
        return self._pulse_value

    def set_pulse_value(self, value):
        self._pulse_value = max(0.0, min(1.0, value))
        self._apply_pulse_style()

    pulseValue = pyqtProperty(float, get_pulse_value, set_pulse_value)

    def _apply_pulse_style(self):
        if not self._button:
            return
        alpha = int(80 + 175 * self._pulse_value)  # 80..255
        bg = f"rgba(0, 120, 212, {alpha // 3})"
        border = f"2px solid rgba(0, 120, 212, {alpha})"
        self._button.setStyleSheet(f"""
            QPushButton#scan_button {{
                background-color: {bg};
                border: {border};
                border-radius: 4px;
                color: #FFFFFF;
                padding: 6px 12px;
                font-size: 13px;
                min-height: 28px;
                outline: none;
            }}
            QPushButton#scan_button:focus {{
                outline: none;
            }}
        """)

    def _on_cycle_finished(self):
        if not self._running:
            return
        self._anim.setStartValue(1.0 if self._anim.startValue() == 0.0 else 0.0)
        self._anim.setEndValue(0.0 if self._anim.startValue() == 1.0 else 1.0)
        self._anim.start()

    def start(self):
        if self._running:
            return
        self._running = True
        self._base_style = None
        self._anim.setStartValue(0.0)
        self._anim.setEndValue(1.0)
        self._anim.start()

    def stop(self):
        self._running = False
        self._anim.stop()
        if self._button:
            self._button.setStyleSheet("")  # Restore app theme (PHOTOSHOP_DARK_QSS)
