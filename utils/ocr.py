import os
import sys

# === 1. НАСТРОЙКИ СТАБИЛЬНОСТИ ===
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["FLAGS_fast_eager_deletion_mode"] = "1"
os.environ["FLAGS_eager_delete_tensor_gb"] = "0.0"

import logging
import time
import re
import numpy as np
import atexit

# === 2. ПОРЯДОК ИМПОРТОВ ===
# Если ultralytics используется в проекте, он должен быть импортирован РАНЬШЕ,
# чем paddleocr, иначе будет ошибка shm.dll.
# from ultralytics import YOLO

print("[OCR] Loading libraries (Step 1/3: EasyOCR)...", flush=True)
try:
    import easyocr
except ImportError:
    easyocr = None

print("[OCR] Loading libraries (Step 2/3: OpenCV)...", flush=True)
import cv2

cv2.setNumThreads(0)

print("[OCR] Loading libraries (Step 3/3: PaddleOCR)...", flush=True)
try:
    from paddleocr import PaddleOCR
    import paddle
except ImportError:
    PaddleOCR = None

logging.getLogger("ppocr").setLevel(logging.ERROR)
logging.getLogger("easyocr").setLevel(logging.ERROR)


class OCRHandler:
    def __init__(self, lang='korean', use_gpu=True):
        print(f"[OCR] Initializing OCRHandler (lang={lang}, gpu={use_gpu})...", flush=True)
        self.use_gpu = use_gpu
        self.current_lang = lang

        # --- НАСТРОЙКИ ОТЛАДКИ ---
        self.debug_mode = True  # <--- ВКЛЮЧЕНО (ставьте False для продакшена)
        self.debug_dir = os.path.join(os.getcwd(), "debug_ocr")
        if self.debug_mode:
            os.makedirs(self.debug_dir, exist_ok=True)
            print(f"[OCR] Debug mode ON. Images will be saved to: {self.debug_dir}")

        # --- 1. PaddleOCR ---
        self.paddle_model = None
        if PaddleOCR:
            try:
                if self.use_gpu:
                    if paddle.device.is_compiled_with_cuda():
                        paddle.set_device('gpu')
                    else:
                        paddle.set_device('cpu')
                else:
                    paddle.set_device('cpu')

                print(f"[OCR] Init PaddleOCR ({lang})...", flush=True)
                self.paddle_model = PaddleOCR(
                    use_angle_cls=True,
                    lang=lang,
                    use_gpu=self.use_gpu,
                    show_log=False,
                    det_db_thresh=0.3,
                    det_db_box_thresh=0.5,
                    det_db_unclip_ratio=1.6,
                    enable_mkldnn=False
                )
            except Exception as e:
                print(f"[OCR] Paddle Init Error: {e}", flush=True)

        # --- 2. EasyOCR ---
        self.easyocr_reader = None
        self.easyocr_lang_map = {'korean': ['ko', 'en'], 'ch': ['ch_sim', 'en'], 'en': ['en'], 'ru': ['ru', 'en'],
                                 'japan': ['ja', 'en']}

    def cleanup(self):
        try:
            if self.paddle_model:
                del self.paddle_model
                self.paddle_model = None
            import gc;
            gc.collect()
            if self.use_gpu and PaddleOCR and paddle.device.is_compiled_with_cuda():
                paddle.device.cuda.empty_cache()
        except:
            pass

    def _init_easyocr(self):
        if self.easyocr_reader is None and easyocr:
            try:
                langs = self.easyocr_lang_map.get(self.current_lang, ['ko', 'en'])
                self.easyocr_reader = easyocr.Reader(langs, gpu=False)
            except:
                pass

    def extract_text(self, img, bbox=None):
        try:
            if img is None or img.size == 0: return ""

            roi = img
            if bbox:
                x, y, w, h = map(int, bbox)
                h_img, w_img = img.shape[:2]
                x = max(0, min(x, w_img - 1))
                y = max(0, min(y, h_img - 1))
                w = max(1, min(w, w_img - x))
                h = max(1, min(h, h_img - y))
                roi = img[y:y + h, x:x + w]

            return self.detect_text(roi)
        except Exception as e:
            print(f"[OCR] Error: {e}")
            return ""

    def detect_text(self, img_array, return_details=False):
        if not isinstance(img_array, np.ndarray): return ""

        # Генерируем ID для дебага (время)
        ts = int(time.time() * 1000) % 100000

        # 1. PaddleOCR
        if self.paddle_model:
            # Добавляем рамку
            clean_img = cv2.copyMakeBorder(img_array, 10, 10, 10, 10, cv2.BORDER_CONSTANT, value=(255, 255, 255))

            # [DEBUG] Сохраняем вход
            self._save_debug(clean_img, f"{ts}_1_input")

            try:
                result = self.paddle_model.ocr(clean_img, cls=True, det=True)

                if result and result[0]:
                    lines = result[0]
                    lines.sort(key=lambda r: r[0][0][1])

                    # [DEBUG] Рисуем результат на картинке
                    if self.debug_mode:
                        vis_img = clean_img.copy()
                        for line in lines:
                            box = np.array(line[0]).astype(np.int32).reshape((-1, 1, 2))
                            text, score = line[1]
                            # Рисуем бокс (красный)
                            cv2.polylines(vis_img, [box], True, (0, 0, 255), 2)
                            # Пишем текст (мелко, зеленым)
                            # (OpenCV не умеет корейский, так что текст может быть кракозябрами, но боксы будут видны)
                            cv2.putText(vis_img, f"{score:.2f}", (box[0][0][0], box[0][0][1] - 5),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 0), 1)

                        self._save_debug(vis_img, f"{ts}_2_paddle_out")

                    sorted_result = [lines]
                    text = self._parse_result(sorted_result, False, "Paddle")

                    if self._is_valid_content(text):
                        if return_details: return self._parse_result(sorted_result, True, "Paddle")
                        return text
            except Exception as e:
                pass

        # 2. EasyOCR (Fallback)
        # ... (код EasyOCR без изменений, можно добавить self._save_debug аналогично) ...

        # 3. Эвристика
        heuristic_res = self._heuristic_punctuation_check(img_array)
        if heuristic_res:
            return heuristic_res if not return_details else {"text": heuristic_res, "lines": []}

        return "" if not return_details else {"text": "", "lines": []}

    def _save_debug(self, img, name):
        """Сохраняет картинку в папку debug_ocr"""
        if self.debug_mode and img is not None:
            try:
                path = os.path.join(self.debug_dir, f"ocr_{name}.png")
                cv2.imwrite(path, img)
            except:
                pass

    # ... (Остальные методы _is_valid_content, _heuristic_punctuation_check, _parse_result без изменений) ...
    def _is_valid_content(self, text):
        if not text or not text.strip(): return False
        if re.fullmatch(r'[?!.,…~]+', text.strip()): return True
        has_lang = bool(re.search(r'[가-힣\u4e00-\u9fffа-яА-ЯёЁa-zA-Z]', text))
        return has_lang

    def _heuristic_punctuation_check(self, img):
        try:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
            contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            valid_cnts = [c for c in contours if cv2.contourArea(c) > 5]
            count = len(valid_cnts)
            if count == 0: return None
            boxes = [cv2.boundingRect(c) for c in valid_cnts]
            if count == 2:
                boxes_y = sorted(boxes, key=lambda b: b[1])
                top, bot = boxes_y[0], boxes_y[1]
                if abs((top[0] + top[2] // 2) - (bot[0] + bot[2] // 2)) < 10: return "!"
            if count == 1:
                _, _, w, h = boxes[0]
                if h / w > 3.0: return "!"
            if count == 3:
                y_coords = [b[1] for b in boxes]
                if (max(y_coords) - min(y_coords)) < 10: return "..."
            return None
        except:
            return None

    def _parse_result(self, result, return_details, source):
        lines = []
        full_text = []
        for line in result[0]:
            text = line[1][0]
            conf = float(line[1][1])
            if conf < 0.3: continue
            full_text.append(text)
            if return_details:
                bbox = [[int(p[0]), int(p[1])] for p in line[0]]
                lines.append({"text": text, "confidence": conf, "bbox": bbox})
        final_text = " ".join(full_text)
        print(f"[OCR] [{source}] Result: {final_text}", flush=True)
        return {"text": final_text, "lines": lines} if return_details else final_text
