import easyocr
import numpy as np
import logging

# Глушим лишние логи
logging.getLogger("easyocr").setLevel(logging.ERROR)


class EasyOCRHandler:
    def __init__(self, lang='ko', use_gpu=True):
        """
        EasyOCR инициализация.
        Языки: 'ko' (корейский), 'ch_sim' (китайский упр), 'en' (английский), 'ru' (русский)
        """
        self.use_gpu = use_gpu
        self.lang_map = {
            'korean': ['ko', 'en'],  # Корейский + Английский
            'ch': ['ch_sim', 'en'],
            'en': ['en'],
            'ru': ['ru', 'en'],
            'japan': ['ja', 'en']
        }

        # Дефолтный язык
        target_langs = self.lang_map.get(lang, ['ko', 'en'])

        print(f"[EasyOCR] Загрузка модели для {target_langs}...")
        self.reader = easyocr.Reader(target_langs, gpu=self.use_gpu)
        print("[EasyOCR] Готово.")

    def change_language(self, lang_code):
        target_langs = self.lang_map.get(lang_code, ['ko', 'en'])
        print(f"[EasyOCR] Смена языка на {target_langs}...")
        self.reader = easyocr.Reader(target_langs, gpu=self.use_gpu)

    def detect_text(self, img_array, return_details=False):
        try:
            # EasyOCR принимает numpy array
            # detail=1 возвращает [ [bbox, text, conf], ... ]
            result = self.reader.readtext(img_array, detail=1)

            lines = []
            full_text = []

            for (bbox, text, prob) in result:
                # Фильтр совсем слабого мусора
                if prob < 0.2: continue

                full_text.append(text)

                if return_details:
                    lines.append({
                        "text": text,
                        "confidence": float(prob),
                        "bbox": bbox  # Формат bbox у EasyOCR немного другой, но похожий
                    })

            final_text = " ".join(full_text)
            print(f"[EasyOCR] Распознано: {final_text}")

            if return_details:
                return {"text": final_text, "lines": lines}
            else:
                return final_text

        except Exception as e:
            print(f"[EasyOCR] Ошибка: {e}")
            return "" if not return_details else {"text": "", "lines": []}
