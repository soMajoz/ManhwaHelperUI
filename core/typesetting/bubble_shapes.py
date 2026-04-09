# core/typesetting/bubble_shapes.py
"""
Формы баблов для формовки текста.
Маппинг class_name -> приоритетная форма (и запасная); построение полигона из (x, y, w, h).
"""
from __future__ import annotations

import math
from typing import Tuple, List, Any

# Приоритетная форма / запасная для каждого класса
# background -> прямоугольник(приоритет)/квадрат
# speech -> овал(приоритет)/круг
# speech_background -> прямоугольник(приоритет)/квадрат
# square -> прямоугольник(приоритет)/квадрат
# radio -> овал(приоритет)/круг
CLASS_SHAPE_MAP = {
    "background": ("rectangle", "square"),
    "speech": ("oval", "circle"),
    "speech_background": ("rectangle", "square"),
    "square": ("rectangle", "square"),
    "radio": ("oval", "circle"),
    # Остальные классы — по умолчанию прямоугольник/квадрат
    "logo": ("rectangle", "square"),
    "logo_end": ("rectangle", "square"),
    "screams": ("oval", "circle"),
    "system": ("rectangle", "square"),
    "thought": ("oval", "circle"),
}

# Имена форм для логов
SHAPE_NAMES = {
    "rectangle": "прямоугольник",
    "square": "квадрат",
    "oval": "овал",
    "circle": "круг",
}


def get_shape_for_class(class_name: str) -> Tuple[str, str]:
    """
    Возвращает (приоритетная_форма, запасная_форма) для класса.
    Приоритет: rectangle/oval; запас: square/circle.
    """
    if class_name is None:
        class_name = ""
    else:
        class_name = str(class_name)
        
    return CLASS_SHAPE_MAP.get(
        class_name.strip().lower(),
        ("rectangle", "square"),
    )


def _polygon_rectangle(x: float, y: float, w: float, h: float) -> List[Tuple[float, float]]:
    """Прямоугольник: 4 вершины по часовой стрелке."""
    return [
        (x, y),
        (x + w, y),
        (x + w, y + h),
        (x, y + h),
        (x, y),
    ]


def _polygon_square(x: float, y: float, w: float, h: float) -> List[Tuple[float, float]]:
    """Квадрат: вписать в rect, по центру."""
    side = min(w, h)
    cx = x + w * 0.5
    cy = y + h * 0.5
    half = side * 0.5
    return [
        (cx - half, cy - half),
        (cx + half, cy - half),
        (cx + half, cy + half),
        (cx - half, cy + half),
        (cx - half, cy - half),
    ]


def _polygon_ellipse(
    x: float, y: float, w: float, h: float,
    num_points: int = 64,
) -> List[Tuple[float, float]]:
    """Эллипс (овал) как полигон с num_points точками."""
    cx = x + w * 0.5
    cy = y + h * 0.5
    rx = max(1.0, w * 0.5)
    ry = max(1.0, h * 0.5)
    points: List[Tuple[float, float]] = []
    for i in range(num_points + 1):
        t = 2.0 * math.pi * i / num_points
        px = cx + rx * math.cos(t)
        py = cy + ry * math.sin(t)
        points.append((px, py))
    return points


def _polygon_circle(x: float, y: float, w: float, h: float) -> List[Tuple[float, float]]:
    """Круг: вписать в rect (радиус = min(w,h)/2), центр по центру rect."""
    r = min(w, h) * 0.5
    cx = x + w * 0.5
    cy = y + h * 0.5
    num_points = 64
    points: List[Tuple[float, float]] = []
    for i in range(num_points + 1):
        t = 2.0 * math.pi * i / num_points
        points.append((cx + r * math.cos(t), cy + r * math.sin(t)))
    return points

def build_polygon(
    x: float, y: float, w: float, h: float,
    shape: str,
) -> List[Tuple[float, float]]:
    """
    Строит список вершин полигона для заданной формы.
    shape: "rectangle" | "square" | "oval" | "circle"
    """
    if shape is None:
        shape = "rectangle"
    else:
        shape = str(shape)
        
    shape = shape.strip().lower()
    if shape == "square":
        return _polygon_square(x, y, w, h)
    if shape == "oval":
        return _polygon_ellipse(x, y, w, h)
    if shape == "circle":
        return _polygon_circle(x, y, w, h)
    return _polygon_rectangle(x, y, w, h)


def polygon_to_shapely(points: List[Tuple[float, float]]) -> Any:
    """Конвертирует список точек в Shapely Polygon (если доступен)."""
    try:
        from shapely.geometry import Polygon as ShapelyPolygon
        if len(points) < 3:
            return None
        # Убрать дубликат последней точки если есть
        coords = list(points)
        if coords[0] == coords[-1]:
            coords = coords[:-1]
        if len(coords) < 3:
            return None
        return ShapelyPolygon(coords)
    except ImportError:
        return None
