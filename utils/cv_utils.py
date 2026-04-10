# -*- coding: utf-8 -*-
"""
Утилиты для работы с OpenCV и NumPy координатами.
"""

def to_int_coord(v: float) -> int:
    """
    Конвертирует float-координату в int для использования в индексации массивов или OpenCV функциях.
    Использует round() для минимизации ошибки квантования.
    """
    if v is None:
        return 0
    try:
        f = float(v)
        return int(f + 0.5) if f >= 0 else int(f - 0.5)
    except (ValueError, TypeError):
        return 0

