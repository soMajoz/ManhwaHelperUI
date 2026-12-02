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
try:
    from core.text_detector import YoloTextDetector
except ImportError:
    print("[OCR] YoloTextDetector import failed")
    YoloTextDetector = None

print("[OCR] Loading libraries (Step 1/3: EasyOCR)...", flush=True)
try:
    import easyocr
except ImportError:
    easyocr = None

print("[OCR] Loading libraries (Step 2/3: OpenCV)...", flush=True)
import cv2

cv2.setNumThreads(0)

print("[OCR] Loading libraries (Step 3/3: PaddleOCR)...", flush=True)
PaddleOCR = None
paddle = None
_paddle_import_ok = False
try:
    from paddleocr import PaddleOCR
    import paddle
    _paddle_import_ok = True
except ImportError as e:
    PaddleOCR = None
    paddle = None
    _paddle_import_ok = False
    print(f"[OCR] PaddleOCR import failed: {e}", flush=True)
    import traceback
    traceback.print_exc()
except Exception as e:
    PaddleOCR = None
    paddle = None
    _paddle_import_ok = False
    print(f"[OCR] PaddleOCR load error: {e}", flush=True)
    import traceback
    traceback.print_exc()

logging.getLogger("ppocr").setLevel(logging.ERROR)
logging.getLogger("easyocr").setLevel(logging.ERROR)

# Полный дебаг PaddleOCR: вывод в консоль входов, сырого result, фильтров и валидации.
# Выключить: set DEBUG_PADDLEOCR=0 или в коде DEBUG_PADDLEOCR = False
DEBUG_PADDLEOCR = os.environ.get("DEBUG_PADDLEOCR", "1") == "1"


class OCRHandler:
    def __init__(self, lang='korean', use_gpu=True, use_custom_detector=True):
        print(f"[OCR] Initializing OCRHandler (lang={lang}, gpu={use_gpu})...", flush=True)
        self.use_gpu = use_gpu
        self.current_lang = lang

        # --- НАСТРОЙКИ ОТЛАДКИ ---
        self.debug_mode = True  # <--- ВКЛЮЧЕНО (ставьте False для продакшена)
        self.debug_dir = os.path.join(os.getcwd(), "debug_ocr")
        self._filter_log_path = os.path.join(self.debug_dir, "ocr_filter_log.txt")
        if self.debug_mode:
            os.makedirs(self.debug_dir, exist_ok=True)
            print(f"[OCR] Debug mode ON. Images will be saved to: {self.debug_dir}")
            print(f"[OCR] Filter log (passed/deleted): {self._filter_log_path}")

        # --- 1. PaddleOCR ---
        self.paddle_model = None
        if DEBUG_PADDLEOCR:
            print(f"[OCR][DEBUG] OCRHandler init: PaddleOCR class={PaddleOCR is not None}, paddle_import_ok={_paddle_import_ok}", flush=True)
        if PaddleOCR:
            try:
                device_str = "gpu:0" if self.use_gpu and paddle.device.is_compiled_with_cuda() else "cpu"
                print(f"[OCR] Init PaddleOCR ({lang}, device={device_str})...", flush=True)
                self.paddle_model = PaddleOCR(
                    lang=lang,
                    device=device_str,
                    use_doc_orientation_classify=False,
                    use_doc_unwarping=False,
                    use_textline_orientation=False
                )
                if DEBUG_PADDLEOCR:
                    print(f"[OCR][DEBUG] PaddleOCR init OK", flush=True)
            except Exception as e:
                print(f"[OCR] Paddle Init Error: {e}", flush=True)
                import traceback
                traceback.print_exc()
                if DEBUG_PADDLEOCR:
                    print(f"[OCR][DEBUG] PaddleOCR init FAILED, OCR will use EasyOCR/heuristic fallback", flush=True)

        # --- Custom Detector (YOLO) ---
        self.use_custom_detector = use_custom_detector
        self.custom_detector = None
        if self.use_custom_detector and YoloTextDetector:
            try:
                print(f"[OCR] Initializing Custom YoloTextDetector (refiner='semantic')...", flush=True)
                self.custom_detector = YoloTextDetector(use_gpu=use_gpu, refiner_type='semantic')
                print(f"[OCR] Custom YoloTextDetector init OK", flush=True)
            except Exception as e:
                print(f"[OCR] Custom Detector Init Error: {e}", flush=True)
                self.custom_detector = None

        # --- 2. EasyOCR ---
        self.easyocr_reader = None
        # Языки: korean, ch (китайский упрощённый), en, ru, japan
        self.easyocr_lang_map = {'korean': ['ko', 'en'], 'ch': ['ch_sim', 'en'], 'en': ['en'], 'ru': ['ru', 'en'],
                                 'japan': ['ja', 'en']}

    def change_language(self, lang: str):
        """
        Изменить язык распознавания (реинициализация модели)
        
        Args:
            lang: Код языка ('korean', 'ch', 'en', 'ru', 'japan')
        """
        print(f"[OCR] Changing language from {self.current_lang} to {lang}...", flush=True)
        
        # Очистить старую модель
        if self.paddle_model:
            try:
                del self.paddle_model
                self.paddle_model = None
            except:
                pass
        
        # Обновить текущий язык
        self.current_lang = lang
        
        # Реинициализировать PaddleOCR с новым языком (новый API v3.x)
        if PaddleOCR:
            try:
                device_str = "gpu:0" if self.use_gpu and paddle.device.is_compiled_with_cuda() else "cpu"
                
                print(f"[OCR] Reinitializing PaddleOCR ({lang}, device={device_str})...", flush=True)
                self.paddle_model = PaddleOCR(
                    lang=lang,
                    device=device_str,
                    # Отключаем ненужные модули для детекции
                    use_doc_orientation_classify=False,
                    use_doc_unwarping=False,
                    use_textline_orientation=False
                )
                print(f"[OCR] Language changed successfully to {lang}", flush=True)
            except Exception as e:
                print(f"[OCR] Error changing language: {e}", flush=True)
                import traceback
                traceback.print_exc()
                raise
    
    def cleanup(self):
        try:
            if self.paddle_model:
                del self.paddle_model
                self.paddle_model = None
            import gc;
            gc.collect()
            if self.use_gpu and PaddleOCR and paddle is not None and paddle.device.is_compiled_with_cuda():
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

    def _debug_dump_result(self, result, max_str=500):
        """Вывод сырой структуры result в консоль (обрезаем длинные строки)."""
        if not DEBUG_PADDLEOCR or result is None:
            return
        try:
            s = repr(result)
            if len(s) > max_str:
                s = s[:max_str] + f"... (truncated, total {len(s)} chars)"
            print(f"[OCR][DEBUG] raw result repr: {s}", flush=True)
        except Exception as e:
            print(f"[OCR][DEBUG] raw result repr error: {e}", flush=True)

    def detect_text(self, img_array, return_details=False):
        if not isinstance(img_array, np.ndarray):
            if DEBUG_PADDLEOCR:
                print(f"[OCR][DEBUG] detect_text: invalid input type={type(img_array).__name__}", flush=True)
            return ""

        ts = int(time.time() * 1000) % 100000
        h, w = img_array.shape[:2]
        if DEBUG_PADDLEOCR:
            print(f"[OCR][DEBUG] detect_text: input shape=({h},{w}), dtype={img_array.dtype}, "
                  f"min={float(img_array.min())}, max={float(img_array.max())}, "
                  f"paddle_model={self.paddle_model is not None}", flush=True)

        # Debug: Save input crop (Full Bubble)
        if DEBUG_PADDLEOCR and self.debug_dir:
            try:
                cv2.imwrite(os.path.join(self.debug_dir, f"ocr_{ts}_input.jpg"), img_array)
            except Exception as e:
                print(f"[OCR] Debug save input error: {e}")

        vis_full_img = None
        if DEBUG_PADDLEOCR and self.debug_dir:
            vis_full_img = img_array.copy()

        # --- A) Custom Detector Strategy ---
        if self.use_custom_detector and self.custom_detector:
            try:
                # 1. Detect
                detections = self.custom_detector.detect(img_array, is_crop=True)
                detections.sort(key=lambda x: x['bbox'][1])
                
                full_text_list = []
                details_list = []

                # Debug: Draw all detected boxes first (red)
                if vis_full_img is not None:
                    for det in detections:
                        dbx, dby, dbw, dbh = det['bbox']
                        cv2.rectangle(vis_full_img, (dbx, dby), (dbx+dbw, dby+dbh), (0, 0, 255), 2)
                        
                        # Draw segmentation mask if available
                        if 'mask' in det and det['mask'] is not None:
                            # Create colored overlay
                            mask = det['mask']
                            if mask.shape[:2] == vis_full_img.shape[:2]:
                                # Green overlay for mask
                                color_mask = np.zeros_like(vis_full_img)
                                color_mask[mask > 0] = [0, 255, 0]
                                vis_full_img = cv2.addWeighted(vis_full_img, 1.0, color_mask, 0.3, 0)
                
                for det in detections:
                    x, y, w, h = det['bbox']
                    crop = img_array[max(0, y):min(img_array.shape[0], y+h), 
                                     max(0, x):min(img_array.shape[1], x+w)]
                    
                    if crop.size == 0: continue
                    
                    text = ""
                    score = 0.0
                    
                    # 2. Recognize
                    # Try PaddleOCR first
                    if self.paddle_model:
                        try:
                            # Try with explicit det=False to avoid re-detecting
                            try:
                                rec_res = self.paddle_model.ocr(crop, det=False, rec=True, cls=False)
                            except TypeError:
                                # Fallback: Pipeline might not accept args or expect just img
                                rec_res = self.paddle_model.ocr(crop)
                            
                            if DEBUG_PADDLEOCR:
                                print(f"[PaddleOCR][DEBUG] Raw result type: {type(rec_res)}")

                            # Parse results
                            current_texts = []
                            current_scores = []
                            
                            # Robust recursive parser for various PaddleOCR output formats
                            def parse_paddle_result(res_obj):
                                found_texts = []
                                found_scores = []
                                
                                if isinstance(res_obj, (list, tuple)):
                                    # Check if it's a standard result part: (text, score) or [text, score]
                                    if len(res_obj) == 2 and isinstance(res_obj[0], str) and isinstance(res_obj[1], (float, int)):
                                        return [res_obj[0]], [float(res_obj[1])]
                                    
                                    # Recurse into list/tuple
                                    for item in res_obj:
                                        t, s = parse_paddle_result(item)
                                        found_texts.extend(t)
                                        found_scores.extend(s)
                                        
                                elif isinstance(res_obj, dict):
                                    # Handle dict-based results (e.g. from pipeline)
                                    if 'rec_text' in res_obj:
                                        found_texts.append(res_obj['rec_text'])
                                        if 'rec_score' in res_obj:
                                            found_scores.append(float(res_obj['rec_score']))
                                    elif 'text' in res_obj:
                                        found_texts.append(res_obj['text'])
                                        if 'score' in res_obj:
                                            found_scores.append(float(res_obj['score']))
                                    elif 'rec_texts' in res_obj:
                                        # List of texts
                                        found_texts.extend(res_obj['rec_texts'])
                                        if 'rec_scores' in res_obj:
                                            found_scores.extend([float(x) for x in res_obj['rec_scores']])
                                    else:
                                        # Try to find 'res' or other containers
                                        for key, val in res_obj.items():
                                            if isinstance(val, (list, tuple, dict)):
                                                t, s = parse_paddle_result(val)
                                                found_texts.extend(t)
                                                found_scores.extend(s)
                                                
                                return found_texts, found_scores

                            # Apply parser
                            if rec_res:
                                current_texts, current_scores = parse_paddle_result(rec_res)

                            if DEBUG_PADDLEOCR and not current_texts:
                                print(f"[PaddleOCR][DEBUG] Failed to parse result: {rec_res}")

                            if current_texts:
                                text = " ".join(current_texts)
                                score = sum(current_scores) / len(current_scores) if current_scores else 0.0

                                # Debug: Write recognized text
                                if vis_full_img is not None:
                                     # Draw text near the box
                                     pt = (x, y - 5)
                                     cv2.putText(vis_full_img, f"{text[:10]} {score:.2f}", pt,
                                                 cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 0), 1)

                        except Exception as e:
                            print(f"[OCR] Paddle recognition error: {e}")
                            import traceback
                            traceback.print_exc()
                            pass
                
                    # Fallback to EasyOCR if Paddle failed or unavailable
                    if not text:
                        # Ensure EasyOCR is initialized
                        self._init_easyocr()
                        if self.easyocr_reader:
                            try:
                                 res = self.easyocr_reader.readtext(crop, detail=1)
                                 if res:
                                     text = " ".join([r[1] for r in res])
                                     score = sum([r[2] for r in res]) / len(res)
                            except Exception:
                                pass

                    if text and self._is_valid_content(text):
                        full_text_list.append(text)
                        details_list.append({
                            'text': text,
                            'confidence': float(score),
                            'bbox': det['bbox'],
                            'box': [[x, y], [x+w, y], [x+w, y+h], [x, y+h]],
                            'mask': det.get('mask')
                        })
                
                # Save full result after loop
                if vis_full_img is not None:
                     try:
                         # Ensure debug dir exists slightly redundantly or rely on init
                         cv2.imwrite(os.path.join(self.debug_dir, f"ocr_{ts}_output.jpg"), vis_full_img)
                     except Exception as e:
                         print(f"[OCR] Debug save output error: {e}")

                final_text = ' '.join(full_text_list)
                if return_details:
                    return final_text, details_list
                return final_text

            except Exception as e:
                print(f"[OCR] Custom detector warning: {e}", flush=True)
                # Fallback to standard flow

        # 1. PaddleOCR
        if self.paddle_model:
            clean_img = cv2.copyMakeBorder(img_array, 10, 10, 10, 10, cv2.BORDER_CONSTANT, value=(255, 255, 255))
            self._save_debug(clean_img, f"{ts}_1_input")

            try:
                if DEBUG_PADDLEOCR:
                    t0 = time.perf_counter()
                try:
                    result = self.paddle_model.ocr(clean_img)
                except TypeError:
                    result = self.paddle_model.ocr(clean_img, cls=True, det=True)
                if DEBUG_PADDLEOCR:
                    elapsed = time.perf_counter() - t0
                    print(f"[OCR][DEBUG] paddle_model.ocr() took {elapsed:.3f}s", flush=True)

                # --- Полный дебаг результата ---
                self._debug_dump_result(result)
                print(f"[OCR] PaddleOCR raw result: type={type(result).__name__}, len={len(result) if result is not None else 0}", flush=True)
                if result is not None and isinstance(result, list) and len(result) > 0:
                    print(f"[OCR] PaddleOCR result[0]: type={type(result[0]).__name__}", flush=True)
                    if isinstance(result[0], dict):
                        for k in result[0].keys():
                            v = result[0][k]
                            if isinstance(v, (list, np.ndarray)):
                                print(f"[OCR]   {k}: len={len(v)}", flush=True)
                            else:
                                print(f"[OCR]   {k}: {type(v).__name__}", flush=True)
                    elif isinstance(result[0], list):
                        print(f"[OCR]   (v2 format) lines: {len(result[0])}", flush=True)
                
                # Обработка результата нового API PaddleOCR v3.x
                # Новый формат: словарь с полями rec_texts, rec_scores, rec_polys, dt_polys
                if result is None:
                    print(f"[OCR] PaddleOCR returned None", flush=True)
                elif isinstance(result, list) and len(result) > 0:
                    # Новый формат v3.x: результат - список словарей
                    result_dict = result[0] if isinstance(result[0], dict) else None
                    
                    if result_dict:
                        # Извлекаем тексты и scores из нового формата
                        rec_texts = result_dict.get('rec_texts', [])
                        rec_scores = result_dict.get('rec_scores', [])
                        rec_polys = result_dict.get('rec_polys', [])
                        
                        # Дебаг: каждая строка распознавания
                        for i in range(max(len(rec_texts), len(rec_scores))):
                            t = rec_texts[i] if i < len(rec_texts) else ""
                            sc = rec_scores[i] if i < len(rec_scores) else 0.0
                            print(f"[OCR]   line[{i}] score={sc:.4f} text={repr(t)}", flush=True)
                        if rec_texts:
                            print(f"[OCR]   combined: {repr(' '.join(rec_texts))}", flush=True)
                        
                        if rec_texts and len(rec_texts) > 0:
                            # Объединяем все тексты
                            full_text_parts = []
                            lines_data = []
                            
                            for i, (text, score) in enumerate(zip(rec_texts, rec_scores)):
                                kept = bool(text and text.strip() and score > 0.3)
                                if DEBUG_PADDLEOCR:
                                    print(f"[OCR][DEBUG] line[{i}] score={score:.4f} text={repr(text)} kept={kept}", flush=True)
                                if kept:
                                    full_text_parts.append(text)
                                    if return_details and i < len(rec_polys):
                                        poly = rec_polys[i]
                                        if isinstance(poly, np.ndarray) and poly.shape[0] >= 4:
                                            bbox = [[int(p[0]), int(p[1])] for p in poly]
                                            lines_data.append({"text": text, "confidence": float(score), "bbox": bbox})
                            
                            final_text = " ".join(full_text_parts)
                            
                            # [DEBUG] Рисуем результат на картинке
                            if self.debug_mode:
                                vis_img = clean_img.copy()
                                for i, poly in enumerate(rec_polys):
                                    if i < len(rec_texts) and i < len(rec_scores):
                                        text = rec_texts[i]
                                        score = rec_scores[i]
                                        try:
                                            if isinstance(poly, np.ndarray) and poly.shape[0] >= 4:
                                                box = poly.astype(np.int32).reshape((-1, 1, 2))
                                                # Рисуем бокс (красный)
                                                cv2.polylines(vis_img, [box], True, (0, 0, 255), 2)
                                                # Пишем текст (мелко, зеленым)
                                                if len(box) > 0:
                                                    cv2.putText(vis_img, f"{score:.2f}", (box[0][0][0], box[0][0][1] - 5),
                                                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 0), 1)
                                        except Exception as e:
                                            print(f"[OCR] Error drawing debug box: {e}", flush=True)
                                
                                self._save_debug(vis_img, f"{ts}_2_paddle_out")
                            
                            is_valid, details = self._is_valid_content(final_text, return_details=True)
                            if is_valid:
                                print(f"[OCR] PaddleOCR result: valid=True text={repr(final_text)}", flush=True)
                                self._log_validation_details(final_text, True, details)
                                if return_details:
                                    return {"text": final_text, "lines": lines_data}
                                return final_text
                            else:
                                print(f"[OCR] PaddleOCR result: valid=False (invalid detection) text={repr(final_text)}", flush=True)
                                self._log_validation_details(final_text, False, details)
                                return None  # Специальное значение: детекция недействительна
                        else:
                            print(f"[OCR] PaddleOCR found no text (rec_texts empty or all filtered)", flush=True)
                    elif isinstance(result[0], list) and len(result[0]) > 0:
                        # Старый формат v2.x: список списков
                        lines = result[0]
                        for idx, line in enumerate(lines):
                            text, score = line[1] if len(line) > 1 else ("", 0.0)
                            print(f"[OCR]   line[{idx}] score={score:.4f} text={repr(text)}", flush=True)
                        lines.sort(key=lambda r: r[0][0][1] if isinstance(r[0], (list, np.ndarray)) and len(r[0]) > 0 else 0)
                        combined_v2 = " ".join(line[1][0] if len(line) > 1 else "" for line in lines)
                        print(f"[OCR]   combined (v2): {repr(combined_v2)}", flush=True)

                        # [DEBUG] Рисуем результат на картинке
                        if self.debug_mode:
                            vis_img = clean_img.copy()
                            for line in lines:
                                try:
                                    box = np.array(line[0]).astype(np.int32).reshape((-1, 1, 2))
                                    text, score = line[1]
                                    # Рисуем бокс (красный)
                                    cv2.polylines(vis_img, [box], True, (0, 0, 255), 2)
                                    # Пишем текст (мелко, зеленым)
                                    cv2.putText(vis_img, f"{score:.2f}", (box[0][0][0], box[0][0][1] - 5),
                                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 0), 1)
                                except Exception as e:
                                    print(f"[OCR] Error drawing debug box: {e}", flush=True)

                            self._save_debug(vis_img, f"{ts}_2_paddle_out")

                        sorted_result = [lines]
                        text = self._parse_result(sorted_result, False, "Paddle")

                        is_valid, details = self._is_valid_content(text, return_details=True)
                        if is_valid:
                            print(f"[OCR] PaddleOCR result (v2): valid=True text={repr(text)}", flush=True)
                            self._log_validation_details(text, True, details)
                            if return_details: return self._parse_result(sorted_result, True, "Paddle")
                            return text
                        else:
                            print(f"[OCR] PaddleOCR result (v2): valid=False text={repr(text)}", flush=True)
                            self._log_validation_details(text, False, details)
                            return None  # Детекция недействительна
                    else:
                        print(f"[OCR] PaddleOCR result[0] is empty or invalid format: {type(result[0])}", flush=True)
                else:
                    print(f"[OCR] PaddleOCR returned empty result: {result}", flush=True)
            except Exception as e:
                print(f"[OCR] PaddleOCR recognition error: {e}", flush=True)
                if DEBUG_PADDLEOCR:
                    import traceback
                    traceback.print_exc()
                self._debug_dump_result(None)

        else:
            if DEBUG_PADDLEOCR:
                print(f"[OCR][DEBUG] PaddleOCR skipped: paddle_model is None", flush=True)

        # 2. EasyOCR (Fallback)
        # ... (код EasyOCR без изменений, можно добавить self._save_debug аналогично) ...

        # 3. Эвристика
        if DEBUG_PADDLEOCR:
            print(f"[OCR][DEBUG] Paddle returned nothing, trying heuristic...", flush=True)
        heuristic_res = self._heuristic_punctuation_check(img_array)
        if heuristic_res:
            if DEBUG_PADDLEOCR:
                print(f"[OCR][DEBUG] heuristic result: {repr(heuristic_res)}", flush=True)
            self._log_ocr_filter("VALID", heuristic_res)
            return heuristic_res if not return_details else {"text": heuristic_res, "lines": []}

        if DEBUG_PADDLEOCR:
            print(f"[OCR][DEBUG] No text from Paddle/heuristic, returning empty", flush=True)
        self._log_ocr_filter("INVALID", "", "no text detected")
        return "" if not return_details else {"text": "", "lines": []}

    def _save_debug(self, img, name):
        """Сохраняет картинку в папку debug_ocr"""
        if self.debug_mode and img is not None:
            try:
                path = os.path.join(self.debug_dir, f"ocr_{name}.png")
                cv2.imwrite(path, img)
            except:
                pass

    def _log_ocr_filter(self, kind: str, text: str, reason: str = ""):
        """
        Пишет в файл накопительный лог OCR распознавания с временными метками.
        Args:
            kind: 'VALID' | 'INVALID'
            text: распознанный текст
            reason: причина отклонения (для INVALID)
        """
        if not getattr(self, "_filter_log_path", None):
            return
        try:
            from datetime import datetime
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            safe_text = (text or "").replace("\n", " ").replace("\r", "")
            
            # Формат: [timestamp] STATUS | "text" | reason
            if kind == "INVALID" and reason:
                log_line = f'[{timestamp}] {kind} | "{safe_text}" | Reason: {reason}\n'
            else:
                log_line = f'[{timestamp}] {kind} | "{safe_text}"\n'
            
            with open(self._filter_log_path, "a", encoding="utf-8") as f:
                f.write(log_line)
        except Exception as e:
            print(f"[OCR] Failed to write debug log: {e}", flush=True)
    
    def _log_validation_details(self, text: str, is_valid: bool, details: dict):
        """
        Записывает подробную информацию о валидации текста.
        Args:
            text: распознанный текст
            is_valid: результат валидации
            details: словарь с деталями (has_letter, has_punct, fail_reason, etc.)
        """
        if not is_valid:
            reason = details.get("fail_reason", "unknown")
            self._log_ocr_filter("INVALID", text, reason)
        else:
            self._log_ocr_filter("VALID", text)

    def _is_valid_content(self, text, return_details=False):
        """
        Валидация результата PaddleOCR: недействительно, если пусто или содержит
        только мусор (***, @@@ и т.п.). Отклоняем только при явных признаках мусора.
        
        Args:
            text: текст для валидации
            return_details: если True, возвращает (bool, dict) вместо bool
        
        Returns:
            bool or (bool, dict): результат валидации или кортеж (результат, детали)
        """
        details = {
            "fail_reason": None,
            "has_letter": False,
            "has_punct": False,
            "is_empty": False,
            "has_garbage": False,
            "repeated_garbage": False
        }
        
        if DEBUG_PADDLEOCR:
            print(f"[OCR][DEBUG] _is_valid_content input: {repr(text)[:200]}", flush=True)
        
        if not text or not text.strip():
            details["is_empty"] = True
            details["fail_reason"] = "empty text"
            if DEBUG_PADDLEOCR:
                print(f"[OCR][DEBUG] _is_valid_content: FAIL empty", flush=True)
            return (False, details) if return_details else False
        
        s = text.strip()
        
        # % разрешён (проценты в тексте)
        garbage = re.compile(r'[*#@^&(){}\[\]|\\/\<\>=+`]')
        if garbage.search(s):
            details["has_garbage"] = True
            details["fail_reason"] = "contains garbage characters"
            if DEBUG_PADDLEOCR:
                print(f"[OCR][DEBUG] _is_valid_content: FAIL garbage in text", flush=True)
            return (False, details) if return_details else False
        
        if len(s) >= 3 and len(set(s)) == 1:
            single = s[0]
            if single in '*#@^&(){}\\[]|/\<\>=+`':
                details["repeated_garbage"] = True
                details["fail_reason"] = f"repeated garbage character: '{single}'"
                if DEBUG_PADDLEOCR:
                    print(f"[OCR][DEBUG] _is_valid_content: FAIL repeated garbage char", flush=True)
                return (False, details) if return_details else False
        
        has_letter = bool(re.search(r'[\uAC00-\uD7AF\u3130-\u318F\u4e00-\u9fff\u3040-\u309F\u30A0-\u30FF'
                                    r'a-zA-Zа-яА-ЯёЁ0-9]', s))
        has_punct = bool(re.search(r'[?!.,\-—\u2014…\u3000-\u303F\uFF01\uFF0C\uFF0E\uFF1F]', s))
        
        details["has_letter"] = has_letter
        details["has_punct"] = has_punct
        
        out = has_letter or has_punct
        
        if not out:
            details["fail_reason"] = "no letters or punctuation"
        
        if DEBUG_PADDLEOCR:
            print(f"[OCR][DEBUG] _is_valid_content: has_letter={has_letter} has_punct={has_punct} -> {out}", flush=True)
        
        return (out, details) if return_details else out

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
