# -*- coding: utf-8 -*-
"""Evaluate the isolated Windows Qt text rasterizer on Strong glyph atlases."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image
from PyQt6.QtCore import QPointF
from PyQt6.QtGui import QColor, QFont, QFontDatabase, QGuiApplication, QImage, QPainter

from experiments.cooltype_compat_lab import GLYPH_GRID_TEXT, PHASE_COUNT
from experiments.outline_coverage_ablation import evaluate
from utils.font_registry import get_font_path


def render_grid(font_path: str) -> np.ndarray:
    app = QGuiApplication.instance() or QGuiApplication([])
    font_id = QFontDatabase.addApplicationFont(font_path)
    families = QFontDatabase.applicationFontFamilies(font_id)
    if not families:
        raise RuntimeError(f"Qt could not load {font_path}")
    image = QImage(80 * len(GLYPH_GRID_TEXT), 70 * PHASE_COUNT, QImage.Format.Format_ARGB32)
    image.fill(0)
    image.setDotsPerMeterX(int(round(72 / 0.0254)))
    image.setDotsPerMeterY(int(round(72 / 0.0254)))
    painter = QPainter(image)
    painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
    font = QFont(families[0])
    font.setPointSizeF(30.0)
    font.setHintingPreference(QFont.HintingPreference.PreferNoHinting)
    painter.setFont(font)
    painter.setPen(QColor(0, 0, 0, 255))
    for phase in range(PHASE_COUNT):
        for glyph_index, glyph in enumerate(GLYPH_GRID_TEXT):
            painter.drawText(QPointF(glyph_index * 80 + 20 + phase / 64, phase * 70 + 50), glyph)
    painter.end()
    ptr = image.bits()
    ptr.setsize(image.sizeInBytes())
    bgra = np.frombuffer(ptr, dtype=np.uint8).reshape(image.height(), image.bytesPerLine() // 4, 4)
    return bgra[:, : image.width(), 3].copy()


def main() -> int:
    root = Path("tmp/cooltype_glyph_grid")
    report = {}
    for font_name, slug in (("ArialMT", "arial"), ("Georgia", "georgia"), ("Verdana", "verdana")):
        reference = np.asarray(Image.open(root / f"photoshop_{slug}_strong.png").convert("RGBA"))[:, :, 3]
        agreement, iou = evaluate(reference, render_grid(get_font_path(font_name)))
        report[slug] = {"collision_agreement": agreement, "mean_iou": iou}
    (root / "qt_coverage_holdout.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
