from paddleocr import PaddleOCR
import logging
import os
import paddle
import cv2
import numpy as np
import easyocr
import re
import time

# Глушим технический шум
logging.getLogger("ppocr").setLevel(logging.ERROR)
logging.getLogger("easyocr").setLevel(logging.ERROR)
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"


class OCRHandler:
    def __init__(self, lang='korean', use_gpu=True):
        self.use_gpu = use_gpu
        self.current_lang = lang

        # --- НАСТРОЙКИ ---
        self.debug_mode = True  # Сохраняет картинки в папку debug_ocr

        if self.debug_mode:
            self.debug_dir = os.path.join(os.getcwd(), "debug_ocr")
            os.makedirs(self.debug_dir, exist_ok=True)
            print(f"[OCR] Debug mode ON. Saving images to: {self.debug_dir}")

        # --- 1. PaddleOCR ---
        if self.use_gpu and paddle.device.is_compiled_with_cuda():
            paddle.set_device('gpu')
        else:
            paddle.set_device('cpu')

        print(f"[OCR] Init PaddleOCR ({lang})...")
        try:
            self.paddle_model = PaddleOCR(
                use_angle_cls=True,
                lang=lang,
                use_gpu=self.use_gpu,
                show_log=False,
                det_db_thresh=0.3,
                det_db_box_thresh=0.6,
                det_db_unclip_ratio=1.5,
                rec_image_shape="3, 48, 320"
            )
        except Exception as e:
            print(f"[OCR] Paddle Init Error: {e}")
            self.paddle_model = None

        # --- 2. EasyOCR (Ленивая загрузка) ---
        self.easyocr_reader = None
        self.easyocr_lang_map = {
            'korean': ['ko', 'en'],
            'ch': ['ch_sim', 'en'],
            'en': ['en'],
            'ru': ['ru', 'en'],
            'japan': ['ja', 'en']
        }

    def _init_easyocr(self):
        if self.easyocr_reader is None:
            print("[OCR] Initializing EasyOCR Fallback...")
            try:
                langs = self.easyocr_lang_map.get(self.current_lang, ['ko', 'en'])
                self.easyocr_reader = easyocr.Reader(langs, gpu=self.use_gpu)
                print("[OCR] EasyOCR ready.")
            except Exception as e:
                print(f"[OCR] EasyOCR Init Error: {e}")

    def change_language(self, new_lang):
        if new_lang == self.current_lang: return
        self.__init__(new_lang, self.use_gpu)

    def _make_text_strip(self, img):
        """
        Превращает квадратную картинку в полоску (для CRNN моделей).
        """
        try:
            h, w = img.shape[:2]
            target_w = int(max(w, h * 2.5))

            if target_w > w:
                pad_total = target_w - w
                pad_left = pad_total // 2
                pad_right = pad_total - pad_left

                value = (255, 255, 255) if len(img.shape) == 3 else 255
                img = cv2.copyMakeBorder(
                    img,
                    top=10, bottom=10,
                    left=pad_left, right=pad_right,
                    borderType=cv2.BORDER_CONSTANT,
                    value=value
                )
            else:
                img = cv2.copyMakeBorder(img, 10, 10, 20, 20, cv2.BORDER_CONSTANT, value=(255, 255, 255))
            return img
        except:
            return img

    def _save_debug_image(self, img, prefix="img"):
        if not self.debug_mode: return
        try:
            timestamp = int(time.time() * 1000)
            filename = f"{prefix}_{timestamp}.png"
            path = os.path.join(self.debug_dir, filename)
            cv2.imwrite(path, img)
        except:
            pass

    def _is_valid_content(self, text):
        if not text or len(text.strip()) == 0: return False
        if re.fullmatch(r'[?!.,…~]+', text.strip()): return True  # Пунктуация

        has_lang = bool(re.search(r'[가-힣\u4e00-\u9fffа-яА-ЯёЁa-zA-Z]', text))
        return has_lang

    def _heuristic_punctuation_check(self, img):
        """
        Математический поиск знаков !, ?, ... через анализ контуров.
        Работает, когда нейросети видят только шум.
        """
        try:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            # Инвертируем (белый текст на черном)
            _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

            contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            valid_cnts = [c for c in contours if cv2.contourArea(c) > 5]

            count = len(valid_cnts)
            if count == 0: return None

            boxes = [cv2.boundingRect(c) for c in valid_cnts]
            boxes_y = sorted(boxes, key=lambda b: b[1])  # Сверху вниз

            # "!" (Два контура: палка и точка)
            if count == 2:
                top, bot = boxes_y[0], boxes_y[1]
                # Центры по X должны быть рядом
                center_top = top[0] + top[2] // 2
                center_bot = bot[0] + bot[2] // 2
                if abs(center_top - center_bot) < 15:
                    # Верхний длиннее нижнего
                    if top[3] > bot[3]: return "!"
                    # Или это "?" (крюк шире точки)
                    if top[2] > bot[2]: return "?"

            # "!" (Один контур, если слились)
            if count == 1:
                x, y, w, h = boxes[0]
                ratio = h / w
                if ratio > 2.5: return "!"

            # "..." (Три контура в ряд)
            if count == 3:
                y_coords = [b[1] for b in boxes]
                if (max(y_coords) - min(y_coords)) < 15:  # На одной строке
                    return "..."

            return None
        except:
            return None

    def detect_text(self, img_array, return_details=False):
        if self.paddle_model is None: return ""

        self._save_debug_image(img_array, prefix="01_original")
        stripped_img = self._make_text_strip(img_array)
        self._save_debug_image(stripped_img, prefix="02_strip")

        # 1. PaddleOCR
        try:
            result = self.paddle_model.ocr(stripped_img, cls=True, det=True)
            if result and result[0]:
                text = self._parse_result(result, False, "Paddle")
                if self._is_valid_content(text):
                    if return_details: return self._parse_result(result, True, "Paddle")
                    return text
        except:
            pass

        # 2. EasyOCR
        print("[OCR] Paddle failed. Trying EasyOCR...")
        try:
            self._init_easyocr()
            if self.easyocr_reader:
                result_easy = self.easyocr_reader.readtext(stripped_img, detail=0, paragraph=True)
                raw_text = " ".join(result_easy).strip()
                if self._is_valid_content(raw_text):
                    print(f"[OCR] EasyOCR VALID: {raw_text}")
                    if return_details: return {"text": raw_text, "lines": []}
                    return raw_text
        except:
            pass

        # 3. Heuristics (Последняя надежда для пунктуации)
        print("[OCR] Networks failed. Trying Heuristics...")
        heuristic_res = self._heuristic_punctuation_check(img_array)  # Важно: подаем оригинал
        if heuristic_res:
            print(f"[OCR] Heuristics found: {heuristic_res}")
            if return_details: return {"text": heuristic_res, "lines": []}
            return heuristic_res

        return "" if not return_details else {"text": "", "lines": []}

    def _parse_result(self, result, return_details, source):
        lines = []
        full_text = []
        for line in result[0]:
            text = line[1][0]
            conf = line[1][1]
            full_text.append(text)
            if return_details:
                lines.append({"text": text, "confidence": conf, "bbox": line[0]})

        final_text = " ".join(full_text)
        print(f"[OCR] [{source}] Found: {final_text}")

        if return_details:
            return {"text": final_text, "lines": lines}
        else:
            return final_text
