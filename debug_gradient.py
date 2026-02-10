#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Автодебаг детекции градиента на debug_pic.png.
Ожидаемые цвета: #6b4114 (тёмный), #ea9a37 (светлый). Угол 90 или 270."""

import os
import sys
import cv2
import numpy as np

# Ожидаемые эталонные цвета (hex)
EXPECTED_DARK = "#6b4114"   # тёмный коричнево-оранжевый
EXPECTED_LIGHT = "#ea9a37"  # светлый золотисто-оранжевый


def hex_to_bgr(hex_str: str) -> np.ndarray:
    h = hex_str.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return np.array([b, g, r], dtype=np.uint8)


def color_distance(c1_bgr, c2_bgr) -> float:
    return float(np.linalg.norm(c1_bgr.astype(float) - c2_bgr.astype(float)))


def _create_text_mask_cv(roi: np.ndarray) -> np.ndarray:
    """Создаёт маску текста: исключаем кремовый фон (все каналы высокие)."""
    h, w = roi.shape[:2]
    # Крем: R>230, G>220, B>200. Текст (градиент): тёмный B~20 или светлый B~55
    b, g, r = roi[:,:,0], roi[:,:,1], roi[:,:,2]
    cream = (r > 230) & (g > 220) & (b > 200)
    text_mask = ~cream
    mask = (text_mask.astype(np.uint8) * 255)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    nz = cv2.countNonZero(mask)
    if nz < h * w * 0.02:
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        mask = cv2.morphologyEx(otsu, cv2.MORPH_CLOSE, kernel)
    return mask


def _run_gradient_direct(roi: np.ndarray, mask: np.ndarray, pct_lo: float = 5, pct_hi: float = 95,
                         filter_bg: bool = True) -> dict:
    """Прямой тест: Y-ось pct_lo%/pct_hi% для крайних цветов."""
    coords = np.column_stack(np.where(mask > 0))
    pixels_bgr = roi[mask > 0]
    if len(coords) < 50:
        return None
    orig_coords, orig_pixels = coords.copy(), pixels_bgr.copy()

    if filter_bg:
        outside = roi[mask == 0]
        if len(outside) > 500:
            outside = outside[::max(1, len(outside)//500)][:500]
        bg_dominant = np.median(outside, axis=0).astype(np.uint8) if len(outside) > 0 else np.array([255,255,255])
        thresh = 28
        dists = np.linalg.norm(pixels_bgr.astype(np.float32) - bg_dominant.astype(np.float32), axis=1)
        keep = dists > thresh
        coords, pixels_bgr = coords[keep], pixels_bgr[keep]
        if len(coords) < 20:
            coords, pixels_bgr = orig_coords, orig_pixels

    y_coord = coords[:, 0]
    y_lo = np.percentile(y_coord, pct_lo)
    y_hi = np.percentile(y_coord, pct_hi)
    top_mask = y_coord <= y_lo
    bot_mask = y_coord >= y_hi
    if np.sum(top_mask) < 3 or np.sum(bot_mask) < 3:
        return None
    color_start = np.median(pixels_bgr[top_mask], axis=0).astype(np.uint8)
    color_end = np.median(pixels_bgr[bot_mask], axis=0).astype(np.uint8)
    lab_s = cv2.cvtColor(color_start.reshape(1,1,3), cv2.COLOR_BGR2LAB)[0,0,0]
    lab_e = cv2.cvtColor(color_end.reshape(1,1,3), cv2.COLOR_BGR2LAB)[0,0,0]
    if lab_s > lab_e:
        color_start, color_end = color_end.copy(), color_start.copy()
    def to_hex(c):
        return "#{:02x}{:02x}{:02x}".format(int(c[2]), int(c[1]), int(c[0]))
    return {"color1": to_hex(color_start), "color2": to_hex(color_end), "angle": 90.0}


def main():
    project_root = os.path.dirname(os.path.abspath(__file__))
    debug_path = os.path.join(project_root, "debug_pic.png")
    if not os.path.exists(debug_path):
        print(f"[ERROR] debug_pic.png not found: {debug_path}")
        return 1

    sys.path.insert(0, project_root)
    img = cv2.imread(debug_path)
    if img is None:
        print(f"[ERROR] Could not load {debug_path}")
        return 1

    h, w = img.shape[:2]
    bbox = (0, 0, w, h)
    print(f"[INFO] Loaded {w}x{h}")

    result = None
    # 1. Пробуем YOLO
    try:
        from utils.yolo_style_detector import YOLOSegmentStyleDetector, YOLOStyleDetectorConfig
        cfg = YOLOStyleDetectorConfig(debug_console=False)
        detector = YOLOSegmentStyleDetector(config=cfg)
        if detector.is_available:
            result = detector.detect_styles(img, bbox)
            print("[INFO] Used YOLOSegmentStyleDetector")
    except Exception as e:
        print(f"[INFO] YOLO skip: {e}")

    # 2. Fallback: StyleDetector (OpenCV)
    if result is None:
        from utils.style_detection import StyleDetector
        detector = StyleDetector(use_ocr=False)
        result = detector.detect_styles(img, bbox)
        print("[INFO] Used StyleDetector (OpenCV)")

    # 3. Прямой тест — центральная область (текст обычно в центре)
    margin = 0.15  # обрезка краёв (яркий фон по краям)
    y0, y1 = int(h * margin), int(h * (1 - margin))
    x0, x1 = int(w * margin), int(w * (1 - margin))
    roi_center = img[y0:y1, x0:x1]
    mask_cv = _create_text_mask_cv(roi_center)
    variants = [
        ("Y 5%/95% + filter", _run_gradient_direct(roi_center, mask_cv, 5, 95, True)),
        ("Y 5%/95% no filter", _run_gradient_direct(roi_center, mask_cv, 5, 95, False)),
        ("Y 10%/90% + filter", _run_gradient_direct(roi_center, mask_cv, 10, 90, True)),
        ("Y 15%/85% + filter", _run_gradient_direct(roi_center, mask_cv, 15, 85, True)),
    ]
    best = None
    best_score = 1e9
    exp_dark_bgr = hex_to_bgr(EXPECTED_DARK)
    exp_light_bgr = hex_to_bgr(EXPECTED_LIGHT)

    gr = result.get("gradient", {}) if result else {}
    enabled = gr.get("enabled", False)
    c1 = gr.get("colors", [None, None])[0] if gr.get("colors") else None
    c2 = gr.get("colors", [None, None])[1] if gr.get("colors") else None
    angle = gr.get("angle", 0)

    print("\n" + "=" * 60)
    print("РЕЗУЛЬТАТ ДЕТЕКЦИИ (detector)")
    print("=" * 60)
    print(f"gradient_enabled: {enabled}")
    print(f"color1: {c1}")
    print(f"color2: {c2}")
    print(f"angle: {angle}°")

    print("\n" + "-" * 40)
    print("ПРЯМЫЕ ТЕСТЫ (разные процентили)")
    for name, d in variants:
        if d:
            s1 = color_distance(hex_to_bgr(d["color1"]), exp_dark_bgr)
            s2 = color_distance(hex_to_bgr(d["color2"]), exp_light_bgr)
            score = s1 + s2
            if score < best_score:
                best_score, best = score, d
            print(f"  {name}: c1={d['color1']} c2={d['color2']} (err={score:.0f})")
    direct = best

    print("\nОЖИДАЕМЫЕ: dark=", EXPECTED_DARK, ", light=", EXPECTED_LIGHT)
    to_check = [("detector c1", c1), ("detector c2", c2)]
    if direct:
        to_check += [("best c1", direct["color1"]), ("best c2", direct["color2"])]

    for label, col in to_check:
        if col:
            cb = hex_to_bgr(col)
            d_dark = color_distance(cb, exp_dark_bgr)
            d_light = color_distance(cb, exp_light_bgr)
            print(f"  {label} {col}: dist to dark={d_dark:.1f}, to light={d_light:.1f}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
