import cv2
import numpy as np
from collections import Counter
import math


class StyleDetector:
    """
    Отказоустойчивый детектор стилей текста манхвы

    Принцип: ВСЕГДА возвращает результат, даже если текст не найден точно
    - OCR - вспомогательный инструмент, а не основа
    - 5 методов бинаризации параллельно
    - Fallback на анализ всего изображения

    Зависимости:
    pip install opencv-python numpy
    (easyocr - опционально)
    """

    def __init__(self, use_ocr=False):  # По умолчанию БЕЗ OCR
        cv_version = cv2.__version__
        print(f"[INFO] OpenCV version: {cv_version}")

        self.use_ocr = use_ocr
        self.ocr_reader = None

        if use_ocr:
            try:
                import easyocr
                self.ocr_reader = easyocr.Reader(['ko', 'ja', 'en'], gpu=False, verbose=False)
                print("[INFO] EasyOCR enabled (optional)")
            except:
                print("[INFO] EasyOCR not available, using CV-only mode")
                self.use_ocr = False
        else:
            print("[INFO] OCR disabled, using CV-only mode (faster)")

        # Пороги
        self.MIN_COLOR_DIFF = 25.0
        self.MIN_STROKE_WIDTH = 1.8
        self.GRADIENT_THRESHOLD = 30.0

    def detect_styles(self, full_image, bbox):
        """
        Главная функция с ГАРАНТИРОВАННЫМ результатом

        Стратегия:
        1. Пробуем найти текст (5 методов)
        2. Если не нашли - анализируем ВСЁ изображение
        3. ВСЕГДА возвращаем результат
        """
        x, y, w, h = bbox

        # Извлекаем ROI
        pad = 5
        h_img, w_img = full_image.shape[:2]
        x1 = max(0, x - pad)
        y1 = max(0, y - pad)
        x2 = min(w_img, x + w + pad)
        y2 = min(h_img, y + h + pad)
        roi = full_image[y1:y2, x1:x2].copy()

        if roi.size == 0 or roi.shape[0] < 10 or roi.shape[1] < 10:
            return self._empty_result()

        # Легкий денойзинг (быстрый)
        denoised = cv2.fastNlMeansDenoisingColored(roi, None, h=3, hColor=3,
                                                   templateWindowSize=5, searchWindowSize=11)

        # ЭТАП 1: Пытаемся найти ТОЧНУЮ маску текста (5 методов)
        text_mask = self._find_text_mask_multi_method(denoised)

        if text_mask is not None:
            # Успех! Нашли текст точно
            print("[SUCCESS] Text mask found, analyzing styles")
            return self._analyze_text_region(denoised, text_mask)
        else:
            # Не нашли текст - анализируем ВСЁ изображение
            print("[FALLBACK] Text mask not found, analyzing entire image")
            return self._analyze_entire_image(denoised)

    # ========== МУЛЬТИМЕТОДНЫЙ ПОИСК ТЕКСТА ==========

    def _find_text_mask_multi_method(self, roi):
        """
        Пробуем 5 методов бинаризации параллельно
        Возвращаем лучший результат
        """
        h, w = roi.shape[:2]
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

        candidates = []

        # МЕТОД 1: Otsu
        try:
            _, binary_otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
            mask1 = self._process_binary(binary_otsu, h, w)
            if mask1 is not None:
                candidates.append(('Otsu', mask1, cv2.countNonZero(mask1)))
        except:
            pass

        # МЕТОД 2: Адаптивный Gaussian
        try:
            binary_adaptive = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                                    cv2.THRESH_BINARY_INV, 25, 8)
            mask2 = self._process_binary(binary_adaptive, h, w)
            if mask2 is not None:
                candidates.append(('Adaptive', mask2, cv2.countNonZero(mask2)))
        except:
            pass

        # МЕТОД 3: Адаптивный Mean
        try:
            binary_mean = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                                cv2.THRESH_BINARY_INV, 21, 10)
            mask3 = self._process_binary(binary_mean, h, w)
            if mask3 is not None:
                candidates.append(('Mean', mask3, cv2.countNonZero(mask3)))
        except:
            pass

        # МЕТОД 4: MSER
        try:
            mask4 = self._mser_mask(gray, h, w)
            if mask4 is not None:
                candidates.append(('MSER', mask4, cv2.countNonZero(mask4)))
        except:
            pass

        # МЕТОД 5: Edge-based (Canny + морфология)
        try:
            edges = cv2.Canny(gray, 50, 150)
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
            edges_closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=3)
            mask5 = self._process_binary(edges_closed, h, w)
            if mask5 is not None:
                candidates.append(('Canny', mask5, cv2.countNonZero(mask5)))
        except:
            pass

        # OCR как дополнительный метод (если включен)
        if self.use_ocr and self.ocr_reader:
            try:
                mask_ocr = self._ocr_mask(roi)
                if mask_ocr is not None:
                    candidates.append(('OCR', mask_ocr, cv2.countNonZero(mask_ocr)))
            except:
                pass

        if len(candidates) == 0:
            print("[WARNING] No text masks found by any method")
            return None

        # Выбираем лучшую маску (оптимальная площадь 15-60% от изображения)
        optimal_area = h * w * 0.35  # Целевая площадь 35%
        best_candidate = min(candidates, key=lambda x: abs(x[2] - optimal_area))

        print(f"[INFO] Selected method: {best_candidate[0]} (area: {best_candidate[2] / (h * w) * 100:.1f}%)")
        return best_candidate[1]

    def _process_binary(self, binary, h, w):
        """Обработка бинарного изображения"""
        # Морфология
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        processed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=2)
        processed = cv2.morphologyEx(processed, cv2.MORPH_OPEN, kernel, iterations=1)

        # Connected Components с фильтрацией
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(processed, connectivity=8)

        mask = np.zeros_like(processed)
        center_x, center_y = w / 2, h / 2
        max_dist = min(w, h) * 0.5  # В центральных 50%

        for i in range(1, num_labels):
            area = stats[i, cv2.CC_STAT_AREA]

            # Фильтры
            if area < 30 or area > h * w * 0.8:
                continue

            cx, cy = centroids[i]
            dist = np.sqrt((cx - center_x) ** 2 + (cy - center_y) ** 2)

            if dist < max_dist:
                bbox_w = stats[i, cv2.CC_STAT_WIDTH]
                bbox_h = stats[i, cv2.CC_STAT_HEIGHT]
                aspect = max(bbox_w, bbox_h) / (min(bbox_w, bbox_h) + 1e-6)

                if aspect < 12:
                    mask[labels == i] = 255

        # Проверка минимальной площади
        text_area = cv2.countNonZero(mask)
        if text_area < h * w * 0.1:  # Минимум 10%
            return None

        return mask

    def _mser_mask(self, gray, h, w):
        """MSER детекция"""
        mser = cv2.MSER_create()

        try:
            regions, _ = mser.detectRegions(gray)
        except:
            return None

        if len(regions) == 0:
            return None

        # Фильтруем регионы
        mask = np.zeros(gray.shape, dtype=np.uint8)
        min_area = 40
        max_area = int(h * w * 0.7)

        for region in regions:
            if min_area <= len(region) <= max_area:
                mask[region[:, 1], region[:, 0]] = 255

        # Морфология
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

        # Центральные регионы
        mask = self._filter_center_regions(mask, h, w, ratio=0.5)

        if cv2.countNonZero(mask) < h * w * 0.1:
            return None

        return mask

    def _ocr_mask(self, roi):
        """OCR маска (опциональный метод)"""
        h, w = roi.shape[:2]
        results = self.ocr_reader.readtext(roi, detail=1)

        if len(results) == 0:
            return None

        mask = np.zeros((h, w), dtype=np.uint8)

        for bbox, text, conf in results:
            if conf < 0.2:
                continue

            pts = np.array(bbox, dtype=np.int32).reshape((-1, 1, 2))
            cv2.fillPoly(mask, [pts], 255)

        if cv2.countNonZero(mask) < h * w * 0.05:
            return None

        # Расширяем слегка
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        mask = cv2.dilate(mask, kernel, iterations=1)

        return mask

    # ========== АНАЛИЗ С МАСКОЙ ТЕКСТА ==========

    def _analyze_text_region(self, roi, text_mask):
        """Анализ когда маска текста найдена точно"""
        result = self._empty_result()

        # Основной цвет текста
        text_color = cv2.mean(roi, mask=text_mask)[:3]
        result['text_color'] = self._bgr_to_hex(text_color)

        # Цвет фона
        bg_mask = cv2.bitwise_not(text_mask)
        bg_color = cv2.mean(roi, mask=bg_mask)[:3]

        # Обводка
        stroke = self._detect_stroke(roi, text_mask, text_color, bg_color)
        if stroke:
            result['stroke'] = stroke

        # Градиент
        gradient = self._detect_gradient(roi, text_mask)
        if gradient:
            result['gradient'] = gradient
            result['text_color'] = gradient['colors'][0]

        # Свечение
        glow = self._detect_glow(roi, text_mask, stroke, bg_color)
        if glow:
            result['glow'] = glow

        return result

    # ========== АНАЛИЗ ВСЕГО ИЗОБРАЖЕНИЯ (FALLBACK) ==========

    def _analyze_entire_image(self, roi):
        """
        Fallback: анализируем всё изображение когда текст не найден

        Логика:
        1. Находим доминирующие цвета (K-means)
        2. Самый частый = текст
        3. Анализируем вариацию цвета
        """
        result = self._empty_result()

        h, w = roi.shape[:2]

        # K-means для нахождения доминирующих цветов
        pixels = roi.reshape(-1, 3).astype(np.float32)

        # Уменьшаем количество пикселей для ускорения
        if len(pixels) > 10000:
            indices = np.random.choice(len(pixels), 10000, replace=False)
            pixels_sample = pixels[indices]
        else:
            pixels_sample = pixels

        # K-means с K=3 (текст, фон, возможно обводка/эффект)
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
        _, labels, centers = cv2.kmeans(pixels_sample, 3, None, criteria, 5, cv2.KMEANS_PP_CENTERS)

        # Считаем частоту кластеров
        unique, counts = np.unique(labels, return_counts=True)
        sorted_indices = np.argsort(counts)[::-1]

        # Доминирующие цвета по частоте
        dominant_colors = [centers[i] for i in sorted_indices]

        # Первый цвет = текст (самый частый)
        text_color = dominant_colors[0]
        result['text_color'] = self._bgr_to_hex(text_color)

        # Проверяем наличие обводки (второй цвет сильно отличается?)
        if len(dominant_colors) >= 2:
            color_diff = np.linalg.norm(dominant_colors[0] - dominant_colors[1])

            if color_diff > self.MIN_COLOR_DIFF:
                # Возможно обводка
                result['stroke'] = {
                    'enabled': True,
                    'color': self._bgr_to_hex(dominant_colors[1]),
                    'width': 2.0  # Приблизительно
                }

        # Проверяем градиент через вариацию цвета
        # Анализируем пространственное распределение цветов
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

        # Разделяем на верх и низ
        h_half = h // 2
        top_half = roi[0:h_half, :]
        bot_half = roi[h_half:, :]

        color_top = cv2.mean(top_half)[:3]
        color_bot = cv2.mean(bot_half)[:3]

        gradient_diff = np.linalg.norm(np.array(color_top) - np.array(color_bot))

        if gradient_diff > self.GRADIENT_THRESHOLD:
            result['gradient'] = {
                'enabled': True,
                'colors': [self._bgr_to_hex(color_top), self._bgr_to_hex(color_bot)],
                'angle': 90.0  # Вертикальный по умолчанию
            }
            result['text_color'] = self._bgr_to_hex(color_top)

        return result

    # ========== ДЕТЕКЦИЯ ЭФФЕКТОВ ==========

    def _detect_stroke(self, roi, text_mask, text_color, bg_color):
        """Детекция обводки"""
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        dilated = cv2.dilate(text_mask, kernel, iterations=3)
        stroke_ring = cv2.subtract(dilated, text_mask)

        if cv2.countNonZero(stroke_ring) < 15:
            return None

        stroke_color = cv2.mean(roi, mask=stroke_ring)[:3]

        diff_text = np.linalg.norm(np.array(stroke_color) - np.array(text_color))
        diff_bg = np.linalg.norm(np.array(stroke_color) - np.array(bg_color))

        if diff_text < self.MIN_COLOR_DIFF or diff_bg < self.MIN_COLOR_DIFF:
            return None

        dist = cv2.distanceTransform(cv2.bitwise_not(text_mask), cv2.DIST_L2, 5)
        stroke_pixels = dist[stroke_ring > 0]

        if len(stroke_pixels) == 0:
            return None

        stroke_width = np.percentile(stroke_pixels, 70)

        if stroke_width < self.MIN_STROKE_WIDTH:
            return None

        _, stddev = cv2.meanStdDev(roi, mask=stroke_ring)
        if np.mean(stddev) > 35:
            return None

        return {
            'enabled': True,
            'color': self._bgr_to_hex(stroke_color),
            'width': float(stroke_width)
        }

    def _detect_gradient(self, roi, text_mask):
        """Детекция градиента"""
        # #region agent log
        import json
        import time
        def _slog(loc, msg, d, hid):
            try:
                with open(r"c:\Users\1\PycharmProjects\ManhwaHelperUI\.cursor\debug.log", "a", encoding="utf-8") as f:
                    f.write(json.dumps({"location": loc, "message": msg, "data": d, "hypothesisId": hid, "timestamp": time.time() * 1000, "sessionId": "debug-session"}, ensure_ascii=False) + "\n")
            except Exception:
                pass
        # #endregion

        coords = np.column_stack(np.where(text_mask > 0))
        if len(coords) < 80:
            _slog("StyleDetector._detect_gradient:coords", "too few coords", {"n": len(coords)}, "E")
            return None

        colors = roi[text_mask > 0]
        colors_lab = cv2.cvtColor(colors.reshape(-1, 1, 3), cv2.COLOR_BGR2LAB).reshape(-1, 3)
        lab_std = float(np.std(colors_lab[:, 0]))
        if lab_std < 10:
            _slog("StyleDetector._detect_gradient:lab_std", "L-channel std too low", {"lab_std": round(lab_std, 2)}, "E")
            return None

        coords_centered = coords - coords.mean(axis=0)
        cov_matrix = np.cov(coords_centered.T)
        eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)
        idx = eigenvalues.argsort()[::-1]
        main_direction = eigenvectors[:, idx[0]]

        projections = coords_centered @ main_direction
        p10 = np.percentile(projections, 10)
        p90 = np.percentile(projections, 90)

        start_mask = projections <= p10
        end_mask = projections >= p90

        if np.sum(start_mask) < 8 or np.sum(end_mask) < 8:
            _slog("StyleDetector._detect_gradient:percentile", "start/end mask too small", {"n_start": int(np.sum(start_mask)), "n_end": int(np.sum(end_mask))}, "E")
            return None

        color_start = np.median(colors[start_mask], axis=0)
        color_end = np.median(colors[end_mask], axis=0)
        color_diff = float(np.linalg.norm(color_start - color_end))
        if color_diff < self.GRADIENT_THRESHOLD:
            _slog("StyleDetector._detect_gradient:color_diff", "color diff below threshold", {"color_diff": round(color_diff, 2), "threshold": self.GRADIENT_THRESHOLD}, "A")
            return None

        angle = np.degrees(np.arctan2(main_direction[0], main_direction[1]))
        angle = (angle + 360) % 360
        standard_angles = [0, 45, 90, 135, 180, 225, 270, 315]
        angle = min(standard_angles, key=lambda x: abs((angle - x + 180) % 360 - 180))

        return {
            'enabled': True,
            'colors': [self._bgr_to_hex(color_start), self._bgr_to_hex(color_end)],
            'angle': float(angle)
        }

    def _detect_glow(self, roi, text_mask, stroke_info, bg_color):
        """Детекция свечения"""
        base_mask = text_mask.copy()

        if stroke_info and stroke_info['enabled']:
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            base_mask = cv2.dilate(base_mask, kernel, iterations=max(1, int(stroke_info['width'])))

        kernel = np.ones((5, 5), np.uint8)
        glow_outer = cv2.dilate(base_mask, kernel, iterations=4)
        glow_inner = cv2.dilate(base_mask, kernel, iterations=1)
        glow_ring = cv2.subtract(glow_outer, glow_inner)

        if cv2.countNonZero(glow_ring) < 25:
            return None

        glow_color = cv2.mean(roi, mask=glow_ring)[:3]

        if np.linalg.norm(np.array(glow_color) - np.array(bg_color)) < 10:
            return None

        if stroke_info and stroke_info['enabled']:
            stroke_bgr = self._hex_to_bgr(stroke_info['color'])
            if np.linalg.norm(np.array(glow_color) - np.array(stroke_bgr)) < 12:
                return None

        return {
            'enabled': True,
            'color': self._bgr_to_hex(glow_color),
            'size': 12.0,
            'spread': 8.0
        }

    # ========== УТИЛИТЫ ==========

    def _filter_center_regions(self, mask, h, w, ratio=0.5):
        """Фильтр центральных регионов"""
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)

        center_x, center_y = w / 2, h / 2
        max_dist = min(w, h) * ratio

        filtered = np.zeros_like(mask)

        for i in range(1, num_labels):
            cx, cy = centroids[i]
            if np.sqrt((cx - center_x) ** 2 + (cy - center_y) ** 2) < max_dist:
                filtered[labels == i] = 255

        return filtered

    def _empty_result(self):
        return {
            'text_color': '#000000',
            'stroke': {'enabled': False},
            'gradient': {'enabled': False},
            'glow': {'enabled': False}
        }

    def _bgr_to_hex(self, bgr):
        b, g, r = [int(max(0, min(255, x))) for x in bgr]
        return "#{:02x}{:02x}{:02x}".format(r, g, b)

    def _hex_to_bgr(self, hex_str):
        hex_str = hex_str.lstrip('#')
        r, g, b = tuple(int(hex_str[i:i + 2], 16) for i in (0, 2, 4))
        return (b, g, r)


# ========== ИСПОЛЬЗОВАНИЕ ==========

if __name__ == "__main__":
    # БЕЗ OCR (рекомендуется - быстрее и надежнее)
    detector = ManhwaStyleDetector(use_ocr=False)

    # С OCR (медленнее, но иногда точнее)
    # detector = ManhwaStyleDetector(use_ocr=True)

    image = cv2.imread("manhwa_page.jpg")
    bubble_bbox = (100, 50, 200, 150)

    result = detector.detect_styles(image, bubble_bbox)

    print("\n=== РЕЗУЛЬТАТ ===")
    print(f"Цвет текста: {result['text_color']}")
    print(f"Обводка: {'✓' if result['stroke']['enabled'] else '✗'}")
    if result['stroke']['enabled']:
        print(f"  Цвет: {result['stroke']['color']}, Ширина: {result['stroke']['width']:.1f}px")
    print(f"Градиент: {'✓' if result['gradient']['enabled'] else '✗'}")
    if result['gradient']['enabled']:
        print(f"  Цвета: {result['gradient']['colors']}, Угол: {result['gradient']['angle']}°")
    print(f"Свечение: {'✓' if result['glow']['enabled'] else '✗'}")
