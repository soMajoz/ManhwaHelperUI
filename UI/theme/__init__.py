# -*- coding: utf-8 -*-
"""Photoshop Dark Mode theme and animations."""

from UI.theme.photoshop_dark import PHOTOSHOP_DARK_QSS, apply_photoshop_dark_theme
from UI.theme.animations import AnimatedHoverButton, ScanPulseAnimation
from UI.theme.dark_title_bar import apply_dark_title_bar

__all__ = [
    "PHOTOSHOP_DARK_QSS",
    "apply_photoshop_dark_theme",
    "apply_dark_title_bar",
    "AnimatedHoverButton",
    "ScanPulseAnimation",
]
