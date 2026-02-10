# -*- coding: utf-8 -*-
"""
Тёмная полоса заголовка окна на Windows (DWM API).
Не влияет на другие ОС.
"""

import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from PyQt6.QtWidgets import QWidget


def apply_dark_title_bar(window: "QWidget") -> None:
    """
    Включить тёмную полосу заголовка для окна (Windows 10/11).
    Вызывать из showEvent() после первого показа, чтобы winId() был валиден.
    На не-Windows ничего не делает.
    """
    if sys.platform != "win32":
        return
    try:
        hwnd = int(window.winId())
        if hwnd == 0:
            return
        import ctypes
        DWMWA_USE_IMMERSIVE_DARK_MODE = 20
        value = ctypes.c_int(2)
        ctypes.windll.dwmapi.DwmSetWindowAttribute(
            hwnd,
            DWMWA_USE_IMMERSIVE_DARK_MODE,
            ctypes.byref(value),
            ctypes.sizeof(value),
        )
    except Exception:
        pass
