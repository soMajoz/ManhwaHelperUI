from manga_ocr import MangaOcr
import logging


class MangaOCRHandler:
    def __init__(self, use_gpu=True):
        print("[MangaOCR] Инициализация модели (может занять время при первом запуске)...")
        # При первом запуске скачает веса с HuggingFace (~400MB)
        try:
            if use_gpu:
                self.mocr = MangaOcr()  # Автоматически использует CUDA если есть
            else:
                self.mocr = MangaOcr(device='cpu')
            print("[MangaOCR] Модель загружена успешно.")
        except Exception as e:
            print(f"[MangaOCR] Критическая ошибка загрузки: {e}")
            self.mocr = None

    def change_language(self, lang_code):
        # Manga-OCR мультизычная (в основном японский/китайский/корейский),
        # она сама понимает контекст, переключать не нужно.
        # Но для английского она работает ХУЖЕ, чем Paddle/Tesseract.
        print(f"[MangaOCR] Язык установлен глобально (модель универсальна для CJK)")
        pass

    def detect_text(self, img_array, return_details=False):
        if self.mocr is None:
            return "" if not return_details else {"text": "", "lines": []}

        try:
            # Manga-OCR принимает PIL Image или numpy array
            # Но лучше подавать PIL Image
            from PIL import Image
            import numpy as np
            import cv2

            # Конвертация BGR (OpenCV) -> RGB (PIL)
            if isinstance(img_array, np.ndarray):
                img_rgb = cv2.cvtColor(img_array, cv2.COLOR_BGR2RGB)
                pil_img = Image.fromarray(img_rgb)
            else:
                pil_img = img_array

            # Распознавание
            text = self.mocr(pil_img)

            print(f"[MangaOCR] Распознано: {text}")

            if return_details:
                # MangaOCR выдает сразу строку, без bbox'ов (это seq2seq модель)
                # Поэтому мы не можем вернуть координаты отдельных слов.
                return {
                    "text": text,
                    "lines": [{"text": text, "confidence": 1.0, "bbox": []}],
                    "count": 1
                }
            else:
                return text

        except Exception as e:
            print(f"[MangaOCR] Ошибка: {e}")
            return "" if not return_details else {"text": "", "lines": []}
