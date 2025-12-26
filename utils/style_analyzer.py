import cv2
import numpy as np


class StyleAnalyzer:
    def __init__(self):
        pass

    def rgb_to_hex(self, rgb):
        # BGR -> RGB -> HEX
        r, g, b = int(rgb[2]), int(rgb[1]), int(rgb[0])
        return '#{:02x}{:02x}{:02x}'.format(r, g, b).upper()

    def get_color_distance(self, c1, c2):
        return np.linalg.norm(np.array(c1) - np.array(c2))

    def analyze_crop(self, crop_img, bubble_id, classname):
        """
        Возвращает словарь со стилями:
        text_color, stroke_data (bool, size, color), gradient (bool, color1, color2), glow (bool, color)
        """
        if crop_img is None or crop_img.size == 0:
            return None

        h, w = crop_img.shape[:2]

        # 1. Препроцессинг и маски
        gray = cv2.cvtColor(crop_img, cv2.COLOR_BGR2GRAY)
        # Адаптивный порог для текста
        blur = cv2.GaussianBlur(gray, (3, 3), 0)
        thresh = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                       cv2.THRESH_BINARY_INV, 21, 10)

        # Очистка шума
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        mask_text_raw = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)

        # Находим основной цвет текста (медиана внутри маски)
        if cv2.countNonZero(mask_text_raw) == 0:
            return None

        text_pixels = crop_img[mask_text_raw > 0]
        text_color_bgr = np.median(text_pixels, axis=0)

        # 2. Определение ГРАДИЕНТА (Сверху-вниз)
        # Делим маску текста на верхнюю и нижнюю половины
        ys, xs = np.where(mask_text_raw > 0)
        if len(ys) > 10:
            min_y, max_y = np.min(ys), np.max(ys)
            mid_y = (min_y + max_y) // 2

            top_mask = np.zeros_like(mask_text_raw)
            top_mask[min_y:mid_y, :] = mask_text_raw[min_y:mid_y, :]

            bot_mask = np.zeros_like(mask_text_raw)
            bot_mask[mid_y:max_y, :] = mask_text_raw[mid_y:max_y, :]

            grad_detected = False
            grad_c1, grad_c2 = None, None

            if cv2.countNonZero(top_mask) > 5 and cv2.countNonZero(bot_mask) > 5:
                top_color = np.median(crop_img[top_mask > 0], axis=0)
                bot_color = np.median(crop_img[bot_mask > 0], axis=0)

                # Если разница цветов существенна (> 30 по Евклиду)
                if self.get_color_distance(top_color, bot_color) > 30:
                    grad_detected = True
                    grad_c1 = self.rgb_to_hex(top_color)  # Верх
                    grad_c2 = self.rgb_to_hex(bot_color)  # Низ
        else:
            grad_detected = False
            grad_c1, grad_c2 = None, None

        # 3. Определение ОБВОДКИ (Stroke)
        # Логика: расширяем маску текста и смотрим на разницу цветов по краям
        dilated = cv2.dilate(mask_text_raw, np.ones((3, 3), np.uint8), iterations=2)
        stroke_area = cv2.subtract(dilated, mask_text_raw)

        stroke_detected = False
        stroke_hex = None
        stroke_size = 0

        # Анализ пикселей в зоне предполагаемой обводки
        stroke_pixels = crop_img[stroke_area > 0]
        if len(stroke_pixels) > 0:
            stroke_color_bgr = np.median(stroke_pixels, axis=0)
            # Если цвет обводки отличается от фона и от текста
            # (Предполагаем фон белым или берем углы картинки как фон)
            bg_sample = crop_img[0, 0]

            dist_text = self.get_color_distance(stroke_color_bgr, text_color_bgr)
            dist_bg = self.get_color_distance(stroke_color_bgr, bg_sample)

            if dist_text > 40 and dist_bg > 20:
                stroke_detected = True
                stroke_hex = self.rgb_to_hex(stroke_color_bgr)
                # Примерная ширина: скан линий (упрощенно ставим 3px или считаем distance transform)
                stroke_size = 3

                # 4. Внешнее свечение (Glow)
        # Зона еще дальше обводки
        glow_detected = False
        glow_hex = None

        dilated_wide = cv2.dilate(mask_text_raw, np.ones((5, 5), np.uint8), iterations=4)
        glow_area = cv2.subtract(dilated_wide, dilated)  # Кольцо вокруг обводки

        if cv2.countNonZero(glow_area) > 0:
            glow_pixels = crop_img[glow_area > 0]
            glow_color_bgr = np.median(glow_pixels, axis=0)

            # Свечение обычно яркое и отличается от фона
            if self.get_color_distance(glow_color_bgr, bg_sample) > 15:
                # И не совпадает с обводкой
                if not stroke_detected or self.get_color_distance(glow_color_bgr, stroke_color_bgr) > 20:
                    glow_detected = True
                    glow_hex = self.rgb_to_hex(glow_color_bgr)

        return {
            "text_hex": self.rgb_to_hex(text_color_bgr),
            "stroke": {
                "enabled": stroke_detected,
                "color": stroke_hex,
                "size": stroke_size
            },
            "gradient": {
                "enabled": grad_detected,
                "top": grad_c1,
                "bottom": grad_c2
            },
            "glow": {
                "enabled": glow_detected,
                "color": glow_hex
            }
        }
