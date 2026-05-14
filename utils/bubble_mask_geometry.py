from __future__ import annotations

import math
from typing import Iterable, List, Optional, Sequence

try:
    from shapely.geometry import Polygon
except Exception:  # pragma: no cover - optional dependency fallback
    Polygon = None


PointList = List[List[float]]


def build_rectangle_polygon(x: float, y: float, w: float, h: float) -> PointList:
    return [
        [float(x), float(y)],
        [float(x + w), float(y)],
        [float(x + w), float(y + h)],
        [float(x), float(y + h)],
    ]


def build_ellipse_polygon(
    x: float,
    y: float,
    w: float,
    h: float,
    samples: int = 24,
) -> PointList:
    cx = float(x + w / 2.0)
    cy = float(y + h / 2.0)
    rx = max(float(w) / 2.0, 1.0)
    ry = max(float(h) / 2.0, 1.0)
    return [
        [
            cx + math.cos((2.0 * math.pi * i) / samples) * rx,
            cy + math.sin((2.0 * math.pi * i) / samples) * ry,
        ]
        for i in range(samples)
    ]


def build_radio_polygon(x: float, y: float, w: float, h: float, chamfer: float = 0.22) -> PointList:
    cut_x = max(1.0, float(w) * chamfer)
    cut_y = max(1.0, float(h) * chamfer)
    return [
        [x + cut_x, y],
        [x + w - cut_x, y],
        [x + w, y + cut_y],
        [x + w, y + h - cut_y],
        [x + w - cut_x, y + h],
        [x + cut_x, y + h],
        [x, y + h - cut_y],
        [x, y + cut_y],
    ]


def polygon_centroid(points: Sequence[Sequence[float]]) -> dict:
    if not points:
        return {"x": 0.0, "y": 0.0}
    if Polygon is not None and len(points) >= 3:
        try:
            poly = Polygon(points)
            if poly.is_valid and not poly.is_empty and poly.area > 0:
                centroid = poly.centroid
                return {"x": float(centroid.x), "y": float(centroid.y)}
        except Exception:
            pass
    xs = [float(point[0]) for point in points]
    ys = [float(point[1]) for point in points]
    return {
        "x": sum(xs) / len(xs),
        "y": sum(ys) / len(ys),
    }


def inset_polygon(points: Sequence[Sequence[float]], inset_px: float) -> PointList:
    if not points:
        return []
    if inset_px <= 0:
        return [[float(px), float(py)] for px, py in points]

    if Polygon is not None and len(points) >= 3:
        try:
            poly = Polygon(points)
            if poly.is_valid and not poly.is_empty and poly.area > 0:
                inset = poly.buffer(-float(inset_px))
                if not inset.is_empty and inset.area > 0:
                    if inset.geom_type == "MultiPolygon":
                        inset = max(inset.geoms, key=lambda geom: geom.area)
                    coords = list(inset.exterior.coords)[:-1]
                    if len(coords) >= 3:
                        return [[float(px), float(py)] for px, py in coords]
        except Exception:
            pass

    centroid = polygon_centroid(points)
    scaled: PointList = []
    for px, py in points:
        vx = float(px) - centroid["x"]
        vy = float(py) - centroid["y"]
        length = math.hypot(vx, vy)
        if length <= inset_px:
            scaled.append([centroid["x"], centroid["y"]])
            continue
        factor = max(0.0, (length - inset_px) / length)
        scaled.append([centroid["x"] + vx * factor, centroid["y"] + vy * factor])
    return scaled


def polygon_inset_from_percent(
    points: Sequence[Sequence[float]],
    inset_percent: float,
    bbox_w: float,
    bbox_h: float,
) -> PointList:
    min_dim = max(1.0, min(float(bbox_w), float(bbox_h)))
    inset_px = min_dim * max(0.0, float(inset_percent)) / 100.0
    return inset_polygon(points, inset_px)
