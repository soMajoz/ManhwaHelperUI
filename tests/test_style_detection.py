import cv2
import numpy as np
import sys
import os

# Импорт вашего детектора
try:
    from utils.detector import BubbleDetector
except ImportError:
    print("Ошибка импорта utils.detector. Убедитесь, что запускаете скрипт из корня проекта.")
    sys.exit(1)


class StyleAnalyzer:
    def __init__(self):
        pass

    def rgb_to_hex(self, rgb):
        r, g, b = int(round(rgb[0])), int(round(rgb[1])), int(round(rgb[2]))
        return '#{:02x}{:02x}{:02x}'.format(r, g, b).upper()

    def clean_color(self, color_array):
        """Очищает цвет от шума (почти белый -> белый, почти черный -> черный)"""
        c = np.where(color_array > 242, 255, color_array)
        c = np.where(c < 13, 0, c)
        return c

    def get_dominant_color_mode(self, pixels, quant_step=5):
        """Ищет самый частый цвет (Mode) через квантование"""
        if len(pixels) == 0: return np.array([0, 0, 0])
        quantized = (pixels // quant_step) * quant_step
        u, indices = np.unique(quantized, return_inverse=True, axis=0)
        if len(u) == 0: return np.mean(pixels, axis=0)
        counts = np.bincount(indices)
        most_frequent_idx = np.argmax(counts)
        dominant_quantized = u[most_frequent_idx]
        mask = np.all(quantized == dominant_quantized, axis=1)
        clean_pixels = pixels[mask]
        return np.mean(clean_pixels, axis=0)

    def get_color_similarity(self, color1, color2):
        # Евклидово расстояние между цветами
        return np.linalg.norm(np.array(color1) - np.array(color2))

    def analyze_crop(self, crop_img, bubble_id, classname):
        h, w = crop_img.shape[:2]
        gray = cv2.cvtColor(crop_img, cv2.COLOR_BGR2GRAY)
        img_rgb = cv2.cvtColor(crop_img, cv2.COLOR_BGR2RGB)

        # 1. Более мягкая бинаризация для получения маски текста
        # Используем сочетание адаптивного порога и Оцу для надежности
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        thresh = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                       cv2.THRESH_BINARY, 21, 10)

        # Чистим мелкий шум
        kernel_clean = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel_clean)

        # Инвертируем, если текст черный на белом (предполагаем, что фон занимает больше места)
        # Простая эвристика: если белых пикселей > 50%, значит фон белый -> инвертируем
        if cv2.countNonZero(thresh) > (h * w) / 2:
            thresh = cv2.bitwise_not(thresh)

        # 2. Определяем опорные маски (Text Core и Background Safe)
        # Text Core: глубокая эрозия, чтобы уйти от краев и сглаживания
        kernel_erode = np.ones((2, 2), np.uint8)
        mask_text_core = cv2.erode(thresh, kernel_erode, iterations=1)

        # BG Safe: инверсия текста + дилатация текста (чтобы уйти от обводки наружу)
        kernel_dilate_wide = np.ones((5, 5), np.uint8)
        mask_text_expanded = cv2.dilate(thresh, kernel_dilate_wide, iterations=2)
        mask_bg_safe = cv2.bitwise_not(mask_text_expanded)

        # 3. Извлекаем эталонные цвета
        def get_mean_color(mask):
            if cv2.countNonZero(mask) < 10: return None
            return cv2.mean(img_rgb, mask=mask)[:3]

        color_text = get_mean_color(mask_text_core)
        color_bg = get_mean_color(mask_bg_safe)

        if color_text is None or color_bg is None:
            return None  # Не удалось надежно найти текст или фон

        hex_main = self.rgb_to_hex(color_text)

        # 4. Анализ зоны перехода (Transition Zone)
        # Это зона, где может быть обводка. Берем широкую границу вокруг текста.
        # То есть (Text + 5px) MINUS (Text - 1px)
        mask_boundary = cv2.subtract(
            cv2.dilate(thresh, np.ones((3, 3), np.uint8), iterations=2),
            cv2.erode(thresh, np.ones((3, 3), np.uint8), iterations=1)
        )

        # Выбираем пиксели из зоны границы
        boundary_pixels = img_rgb[mask_boundary > 0]

        if len(boundary_pixels) < 50:
            return {"text_hex": hex_main, "stroke": False, "stroke_hex": None}

        # 5. Фильтрация "Девиантов" (Кандидатов на обводку)
        # Ищем пиксели, которые далеки и от текста, и от фона

        # В векторизованном виде для скорости
        diff_text = np.linalg.norm(boundary_pixels - np.array(color_text), axis=1)
        diff_bg = np.linalg.norm(boundary_pixels - np.array(color_bg), axis=1)

        # Порог отличия (можно вынести в настройки)
        COLOR_DEV_THRESH = 45.0

        # Пиксель считается обводкой, если он отличается от обоих эталонов
        stroke_candidates_mask = (diff_text > COLOR_DEV_THRESH) & (diff_bg > COLOR_DEV_THRESH)
        stroke_pixels = boundary_pixels[stroke_candidates_mask]

        stroke_detected = False
        hex_stroke = None

        # Если таких пикселей много (например, > 15% от зоны границы), значит это не шум
        if len(stroke_pixels) > len(boundary_pixels) * 0.15:
            # Берем медиану или k-means (k=1) по найденным кандидатам для точности
            stroke_color = np.median(stroke_pixels, axis=0)

            # Финальная проверка: не сливается ли найденный цвет с фоном/текстом
            # (иногда "шум" накапливается, но он все равно похож на фон)
            if (self.get_color_similarity(stroke_color, color_text) > COLOR_DEV_THRESH and
                    self.get_color_similarity(stroke_color, color_bg) > COLOR_DEV_THRESH):
                stroke_detected = True
                hex_stroke = self.rgb_to_hex(stroke_color)

        return {
            "text_hex": hex_main,
            "stroke": stroke_detected,
            "stroke_hex": hex_stroke,
            "grad": False,  # Можно добавить логику градиента позже
            "glow": False
        }


def main(image_path, model_path):
    if not os.path.exists(image_path):
        print(f"Файл не найден: {image_path}");
        return
    if not os.path.exists(model_path):
        print(f"Модель не найдена: {model_path}");
        return

    print("Загрузка YOLO...")
    detector = BubbleDetector(model_path)

    print(f"Сканирование: {image_path}...")
    bubbles = detector.detect(image_path)
    # Фильтр уверенности (убираем слабые детекции)
    bubbles = [b for b in bubbles if b.confidence > 0.35]
    print(f"Найдено баблов (conf>0.35): {len(bubbles)}")

    full_img = cv2.imdecode(np.fromfile(image_path, dtype=np.uint8), cv2.IMREAD_COLOR)
    vis_img = full_img.copy()

    analyzer = StyleAnalyzer()

    for b in bubbles:
        if b.class_id not in [0, 3, 4, 5, 6, 7, 8, 9]: continue

        h_img, w_img = full_img.shape[:2]
        x = max(0, b.x);
        y = max(0, b.y)
        w = min(b.w, w_img - x);
        h = min(b.h, h_img - y)

        # Margin
        margin = 10
        if w < 60 or h < 60: margin = 2

        x_crop = x + margin;
        y_crop = y + margin
        w_crop = w - margin * 2;
        h_crop = h - margin * 2

        if w_crop < 5 or h_crop < 5: continue

        crop = full_img[y_crop:y_crop + h_crop, x_crop:x_crop + w_crop]

        style_info = analyzer.analyze_crop(crop, b.id, b.class_name)

        # Draw
        color_rect = (0, 255, 0)
        cv2.rectangle(vis_img, (x, y), (x + w, y + h), color_rect, 2)
        cv2.putText(vis_img, f"{b.class_name} {b.confidence:.2f}", (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    color_rect, 2)

        if style_info:
            lines = [f"T: {style_info['text_hex']}"]
            if style_info['stroke']:
                lines.append(f"S: {style_info['stroke_hex']}")

            ty = y + 20
            for line in lines:
                cv2.putText(vis_img, line, (x + 5, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
                cv2.putText(vis_img, line, (x + 5, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
                ty += 20

    out_name = "result_" + os.path.basename(image_path)
    is_success, buffer = cv2.imencode(".jpg", vis_img)
    if is_success:
        with open(out_name, "wb") as f:
            f.write(buffer)
    print(f"\nРезультат сохранен в: {out_name}")


if __name__ == "__main__":
    TARGET_IMG = "bubble.jpg"
    MODEL_PATH = os.path.join("../manhwa_models", "manhwa_detect_v4_medium.pt")
    if len(sys.argv) > 1: TARGET_IMG = sys.argv[1]
    main(TARGET_IMG, MODEL_PATH)
