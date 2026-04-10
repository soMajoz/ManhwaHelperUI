# -*- coding: utf-8 -*-
"""
Photoshop Dark Mode QSS theme.
Color palette: #1E1E1E (window), #323232 (panels), #454545/#525252/#262626 (buttons),
#0078D4 (accent), #1A1A1A (borders).
"""

# Tooltips: Qt applies QToolTip via app stylesheet
PHOTOSHOP_DARK_QSS = """
/* ===== MAIN WINDOW ===== */
QMainWindow {
    background-color: #1E1E1E;
}

/* ===== STATUS BAR ===== */
QStatusBar {
    background-color: #323232;
    color: #E0E0E0;
    border-top: 1px solid #1A1A1A;
    padding: 4px 8px;
    font-size: 12px;
}

/* ===== BUTTONS — flat, 4px radius, no bevel ===== */
QPushButton {
    background-color: #454545;
    color: #FFFFFF;
    border: 1px solid #1A1A1A;
    border-radius: 4px;
    padding: 6px 12px;
    font-size: 13px;
    font-weight: 500;
    min-height: 28px;
    outline: none;
}

QPushButton:focus {
    outline: none;
    border: 1px solid #1A1A1A;
}

QPushButton:hover {
    background-color: #525252;
    border: 1px solid #1A1A1A;
}

QPushButton:pressed {
    background-color: #262626;
    border: 1px solid #1A1A1A;
}

QPushButton:disabled {
    background-color: #2A2A2A;
    color: #666666;
    border: 1px solid #1A1A1A;
}

/* Scan PS — accent when idle */
QPushButton#scan_button {
    background-color: #454545;
    border: 1px solid #1A1A1A;
}

QPushButton#scan_button:hover {
    background-color: #525252;
}

QPushButton#scan_button:pressed {
    background-color: #262626;
}

/* Export — accent tint */
QPushButton#export_button {
    background-color: #0D5A5E;
    border: 1px solid #0078D4;
}

QPushButton#export_button:hover {
    background-color: #0E6C70;
}

QPushButton#export_button:pressed {
    background-color: #084448;
}

/* ===== COMBO BOX — flat, custom arrow ===== */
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
    border: 1px solid #1A1A1A;
}

QComboBox::drop-down {
    subcontrol-origin: padding;
    subcontrol-position: center right;
    width: 24px;
    border: none;
    background: transparent;
}

QComboBox::down-arrow {
    image: none;
    border-left: 5px solid transparent;
    border-right: 5px solid transparent;
    border-top: 6px solid #E0E0E0;
    width: 0;
    height: 0;
    margin-right: 6px;
}

QComboBox QAbstractItemView {
    background-color: #323232;
    color: #FFFFFF;
    border: 1px solid #1A1A1A;
    selection-background-color: #0078D4;
    outline: none;
    padding: 2px;
}

/* ===== LABELS ===== */
QLabel {
    color: #E0E0E0;
    font-size: 13px;
}

/* ===== LEFT TOOLBAR ===== */
QFrame#toolbar, QWidget#toolbar {
    background-color: #323232;
    border-right: 1px solid #1A1A1A;
}

/* ===== TOP CONTROLS ===== */
QWidget#top_controls {
    background-color: #323232;
    border-bottom: 1px solid #1A1A1A;
}

/* ===== CANVAS ===== */
QGraphicsView {
    background-color: #1E1E1E;
    border: none;
}

/* ===== SCROLLBARS — thin, VS Code/Adobe style, сплошной тёмный фон (без клетки) ===== */
QScrollBar:vertical {
    background-color: #1E1E1E;
    width: 8px;
    border: none;
    border-radius: 4px;
    margin: 2px 0;
}

QScrollBar::groove:vertical {
    background-color: #1E1E1E;
    border: none;
}

QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {
    background-color: #1E1E1E;
}

QScrollBar::handle:vertical {
    background-color: #454545;
    border-radius: 4px;
    min-height: 24px;
}

QScrollBar::handle:vertical:hover {
    background-color: #525252;
}

QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0;
    background: transparent;
}

QScrollBar:horizontal {
    background-color: #1E1E1E;
    height: 8px;
    border: none;
    border-radius: 4px;
    margin: 0 2px;
}

QScrollBar::groove:horizontal {
    background-color: #1E1E1E;
    border: none;
}

QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {
    background-color: #1E1E1E;
}

QScrollBar::handle:horizontal {
    background-color: #454545;
    border-radius: 4px;
    min-width: 24px;
}

QScrollBar::handle:horizontal:hover {
    background-color: #525252;
}

QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {
    width: 0;
    background: transparent;
}

/* ===== TOOLTIPS ===== */
QToolTip {
    background-color: #323232;
    color: #FFFFFF;
    border: 1px solid #525252;
    padding: 6px 8px;
    font-size: 12px;
    border-radius: 4px;
}

/* ===== REDAKT PANEL ===== */
QWidget#redakt_panel {
    background-color: #323232;
    border-left: 1px solid #1A1A1A;
}

QWidget#redakt_tab_strip {
    background-color: #323232;
    border: 1px solid #1A1A1A;
    border-right: none;
}

QWidget#redakt_panel_content {
    background-color: #323232;
    border: 1px solid #1A1A1A;
    border-left: none;
}

QPushButton#redakt_toggle_btn {
    background-color: #454545;
    color: #E0E0E0;
    border: 1px solid #1A1A1A;
    border-radius: 4px;
    outline: none;
}

QPushButton#redakt_toggle_btn:focus {
    outline: none;
    border: 1px solid #1A1A1A;
}

QPushButton#redakt_toggle_btn:hover {
    background-color: #525252;
}

QPushButton#redakt_toggle_btn:pressed {
    background-color: #262626;
}

/* ===== MENU BAR ===== */
QMenuBar {
    background-color: #323232;
    color: #E0E0E0;
    border-bottom: 1px solid #1A1A1A;
}

QMenuBar::item:selected {
    background-color: #0078D4;
    color: #FFFFFF;
}

QMenuBar::item:pressed {
    background-color: #262626;
}

QMenu {
    background-color: #323232;
    color: #E0E0E0;
    border: 1px solid #1A1A1A;
}

QMenu::item:selected {
    background-color: #0078D4;
}
"""


def apply_photoshop_dark_theme(widget):
    """Apply the Photoshop Dark QSS to a widget (e.g. QMainWindow)."""
    from PyQt6.QtWidgets import QApplication
    # Apply to app so QToolTip gets the theme
    app = QApplication.instance()
    if app:
        app.setStyleSheet(PHOTOSHOP_DARK_QSS)
    if widget:
        widget.setStyleSheet(PHOTOSHOP_DARK_QSS)
