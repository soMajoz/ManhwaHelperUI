import cv2
import numpy as np
import os
import time
from typing import List, Dict, Tuple, Optional, Union
from pathlib import Path

try:
    import torch
    import torch.nn as nn
    from ultralytics import YOLO
    
    # --- Compatibility Patches for Loading Older/Custom Models ---
    
    # 1. Patch torch.load to bypass weights_only=True check in PyTorch 2.6+
    _original_torch_load = torch.load
    def _safe_load_wrapper(*args, **kwargs):
        if 'weights_only' not in kwargs:
            kwargs['weights_only'] = False
        return _original_torch_load(*args, **kwargs)
    torch.load = _safe_load_wrapper
    
    # 2. Patch ultralytics.utils.loss classes if missing (renamed/moved in newer versions)
    try:
        import ultralytics.utils.loss
        
        # Define a dummy loss class for missing losses (we only need inference)
        class _DummyLoss:
            def __init__(self, *args, **kwargs): pass
            def __call__(self, *args, **kwargs): return 0
            
        if not hasattr(ultralytics.utils.loss, 'DFLoss'):
            from ultralytics.nn.modules import DFL
            ultralytics.utils.loss.DFLoss = DFL
            
        if not hasattr(ultralytics.utils.loss, 'BCEDiceLoss'):
             ultralytics.utils.loss.BCEDiceLoss = _DummyLoss
             
        # Add other potential missing losses
        for loss_name in ['FocalLoss', 'VarifocalLoss', 'KeypointLoss', 'MultiChannelDiceLoss']:
            if not hasattr(ultralytics.utils.loss, loss_name):
                setattr(ultralytics.utils.loss, loss_name, _DummyLoss)
                
    except (ImportError, AttributeError):
        pass

except ImportError:
    print("[ERROR] ultralytics not installed. Run: pip install ultralytics")
    YOLO = None

from .merger import CharacterMerger
from .refiner import (
    PaddleRefiner,
    ManhwaTextRefiner,
    AlgorithmicRefiner,
    SemanticTextRefiner,
)

# Константы путей к моделям
DEFAULT_BUBBLE_MODEL = r"manhwa_models/manhwa_detect_v4_medium.pt"
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SEGMENT_MODEL = str(
    PROJECT_ROOT / "manhwa_models" / "manhwa_segment_v1_large.pt"
)

class YoloTextDetector:
    """
    Детектор текста на основе YOLOv8 с сегментацией и рефайнментом.
    Пайплайн:
    1. Детекция баблов (YOLOv8 + SAHI для больших изображений)
    2. Сегментация букв в баблах (YOLOv8-seg)
    3. Объединение букв в слова/строки (CharacterMerger)
    4. Рефайнмент масок (SemanticTextRefiner by default; legacy refiners remain optional)
    """

    def __init__(self, 
                 bubble_model_path: str = DEFAULT_BUBBLE_MODEL,
                 segment_model_path: str = DEFAULT_SEGMENT_MODEL,
                 use_gpu: bool = True,
                 use_refinement: bool = True,
                 refiner_type: str = 'semantic',  # 'semantic', 'paddle', 'manhwa', 'algo'
                 refiner_params: Dict = None):
        """
        Args:
            bubble_model_path: Путь к модели детекции баблов
            segment_model_path: Путь к модели сегментации букв
            use_gpu: Использовать GPU
            use_refinement: Включить рефайнмент масок
            refiner_type: Тип рефайнера ('semantic', 'paddle', 'manhwa', 'algo')
            refiner_params: Параметры для рефайнера
        """
        self.use_gpu = use_gpu
        self.device = 'cuda:0' if use_gpu else 'cpu'

        # Загрузка моделей
        print(f"[YoloTextDetector] Loading Bubble Model: {bubble_model_path}")
        self.bubble_model_path = bubble_model_path
        # SAHI модель загружается по требованию или в detect, так как SAHI имеет свою обертку

        print(f"[YoloTextDetector] Loading Segment Model: {segment_model_path}")
        if YOLO:
            try:
                self.segment_model = YOLO(segment_model_path, task='segment')
                self._fix_segment_head(self.segment_model)
            except Exception as e:
                print(f"[YoloTextDetector] Failed to load segment model: {e}")
                self.segment_model = None
        else:
            self.segment_model = None
            print("[YoloTextDetector] YOLO not available")

        # Инициализация рефайнера
        self.refiner = None
        if use_refinement:
            params = refiner_params or {}
            if refiner_type == 'semantic':
                print("[YoloTextDetector] Initializing SemanticTextRefiner...")
                self.refiner = SemanticTextRefiner(**params)
                if not self.refiner.is_available:
                    print("[YoloTextDetector] SemanticTextRefiner unavailable")
                    self.refiner = None
            elif refiner_type == 'paddle':
                print("[YoloTextDetector] Initializing PaddleRefiner...")
                self.refiner = PaddleRefiner(use_gpu=use_gpu, **params)
                if self.refiner.ocr is None:
                    print("[YoloTextDetector] PaddleRefiner init failed")
                    self.refiner = None
            elif refiner_type == 'manhwa':
                print("[YoloTextDetector] Initializing ManhwaTextRefiner...")
                self.refiner = ManhwaTextRefiner(**params)
            elif refiner_type == 'algo':
                print("[YoloTextDetector] Initializing AlgorithmicRefiner...")
                self.refiner = AlgorithmicRefiner(**params)
            else:
                print(f"[YoloTextDetector] Unknown refiner type: {refiner_type}")

        self.merger = CharacterMerger()

    def _fix_segment_head(self, yolo_wrapper):
        """
        Patches Segment head to add 'detect' attribute if missing.
        This fixes issues when loading older models with newer ultralytics versions.
        """
        try:
            from ultralytics.nn.modules.head import Detect, Segment
            
            # Check if model is loaded
            if not hasattr(yolo_wrapper, 'model'):
                return
                
            model = yolo_wrapper.model
            # Traverse modules to find Segment head
            # Usually it's in model.model (nn.Sequential or nn.ModuleList)
            if hasattr(model, 'model'):
                modules = model.model
                if isinstance(modules, (list, torch.nn.Sequential, torch.nn.ModuleList)):
                    for m in modules:
                        if isinstance(m, Segment):
                            if not hasattr(m, 'detect'):
                                print("[YoloTextDetector] Patching Segment head: adding 'detect' attribute", flush=True)
                                m.detect = Detect.forward
        except Exception as e:
            print(f"[YoloTextDetector] Segment head patch failed: {e}", flush=True)

    def detect(self, image: Union[str, np.ndarray], 
               bubble_conf: float = 0.10,
               segment_conf: float = 0.05,
               iou: float = 0.5,
               is_crop: bool = False) -> List[Dict]:
        """
        Основной метод детекции.
        Args:
            image: Изображение
            bubble_conf: Порог уверенности для баблов
            segment_conf: Порог уверенности для сегментации
            iou: Порог IoU
            is_crop: Если True, пропускаем поиск баблов и считаем всё изображение одним баблом
        
        Returns:
            Список словарей с детекциями
        """
        if isinstance(image, str):
            img = cv2.imread(image)
        else:
            img = image

        if img is None:
            return []

        img_h, img_w = img.shape[:2]

        # 1. Детекция баблов
        if is_crop:
            # Если передан кроп, не ищем баблы, а работаем со всем изображением
            bubbles = [{
                'x': 0, 'y': 0, 
                'w': img_w, 'h': img_h, 
                'confidence': 1.0, 
                'is_fallback': False # Explicit crop
            }]
        else:
            bubbles = self._detect_bubbles(img, bubble_conf)
            
            # Fallback сохраняем на всякий случай, если вдруг is_crop=False, 
            # но баблов нет (например, передали кроп, но забыли флаг)
            if not bubbles:
                bubbles = [{
                    'x': 0, 'y': 0, 
                    'w': img_w, 'h': img_h, 
                    'confidence': 1.0, 
                    'is_fallback': True
                }]

        # 2. Сегментация букв
        all_char_detections = []
        for i, bubble in enumerate(bubbles):
            char_dets = self._segment_chars_in_bubble(img, bubble, segment_conf, iou)
            for cd in char_dets:
                cd['bubble_id'] = i
            all_char_detections.extend(char_dets)
        
        # Удаляем дубликаты букв (если баблы пересекались)
        all_char_detections = self._remove_duplicates(all_char_detections)

        # 3. Объединение в слова
        merged_words = self.merger.merge_characters(all_char_detections)

        # 4. Рефайнмент и подготовка результата
        final_detections = []
        for word in merged_words:
            x, y, w, h = word['x'], word['y'], word['w'], word['h']
            word_bbox = (x, y, w, h)
            
            # Собираем маску слова из масок букв
            word_mask = np.zeros((img_h, img_w), dtype=np.uint8)
            has_masks = False
            for char in word['chars']:
                if char.get('yolo_mask') is not None:
                    word_mask = cv2.bitwise_or(word_mask, char['yolo_mask'])
                    has_masks = True
            
            if not has_masks:
                # Если масок нет, делаем прямоугольник
                word_mask[y:y+h, x:x+w] = 255

            refined_mask = None
            refined_bbox = word_bbox

            if self.refiner:
                try:
                    # Разные рефайнеры имеют немного разный API
                    # Унифицируем вызов
                    if isinstance(self.refiner, SemanticTextRefiner):
                        refined_mask = self.refiner.refine_detection(img, word_bbox, yolo_mask=word_mask)
                    elif isinstance(self.refiner, PaddleRefiner):
                        refined_mask = self.refiner.refine_detection(img, word_bbox, yolo_mask=word_mask)
                    elif isinstance(self.refiner, ManhwaTextRefiner):
                        refined_mask = self.refiner.refine_detection(img, word_bbox, yolo_mask=word_mask)
                    elif isinstance(self.refiner, AlgorithmicRefiner):
                        refined_mask = self.refiner.refine_detection(img, word_bbox, yolo_mask=word_mask)
                    
                    if refined_mask is not None:
                        # Обновляем bbox по маске
                        coords = np.column_stack(np.where(refined_mask > 0))
                        if len(coords) > 0:
                            y_min, x_min = coords.min(axis=0)
                            y_max, x_max = coords.max(axis=0)
                            refined_bbox = (int(x_min), int(y_min), int(x_max - x_min), int(y_max - y_min))
                        # Используем уточненную маску
                        result_mask = refined_mask
                    else:
                        result_mask = word_mask
                except Exception as e:
                    print(f"[YoloTextDetector] Refinement error: {e}")
                    result_mask = word_mask
            else:
                result_mask = word_mask

            # Ensure we respect the expansion padding from merger, even if we recalculated from mask
            # The merger already added padding to 'word', but if we used `refined_bbox` from mask, we lost it.
            # So we should re-apply expansion if we recalculated.
            # However, simpler approach: just ensure the final bbox is at least as large as the merged one OR applied padding here.
            
            # Actually, the merger's padding logic is:
            # min_x = max(0, min_x - expansion_px) ...
            # We don't know expansion_px here easily unless we read it from merger.
            
            # Let's read it from merger instance
            expansion = getattr(self.merger, 'expansion_px', 0)
            
            if expansion > 0:
                # Apply expansion to the refined bbox
                rbx, rby, rbw, rbh = refined_bbox
                
                # We need to be careful not to expand twice if refined_bbox WAS word_bbox (which already had padding)
                # refined_bbox IS word_bbox if refiner is None or Failed.
                # word_bbox comes from merger and HAS padding.
                
                # BUT if we recalculated from mask (lines 248-252), we utilize the MASK which does NOT have padding.
                # So we only need to re-expand if we recalculated.
                
                was_recalculated = (refined_bbox != word_bbox)
                
                if was_recalculated:
                    # Apply padding
                    rbx = max(0, rbx - expansion)
                    rby = max(0, rby - expansion)
                    rbw += (expansion * 2)
                    rbh += (expansion * 2)
                    refined_bbox = (rbx, rby, rbw, rbh)

            final_detections.append({
                'bbox': list(refined_bbox),
                'confidence': word['confidence'],
                'mask': result_mask,
                'rotated_box': word.get('rotated_box'),
                'angle': word.get('angle', 0)
            })

        return final_detections

    def _detect_bubbles(self, img: np.ndarray, conf: float) -> List[Dict]:
        """Детекция баблов с поддержкой SAHI для больших изображений"""
        img_h, img_w = img.shape[:2]
        
        # Импортируем SAHI только внутри метода, чтобы не крашиться при инициализации если нет SAHI
        try:
            from sahi import AutoDetectionModel
            from sahi.predict import get_sliced_prediction
        except ImportError:
            # Fallback to standard YOLO
            if not hasattr(self, '_standard_bubble_model'):
                 self._standard_bubble_model = YOLO(self.bubble_model_path, task='detect')
            
            results = self._standard_bubble_model(img, conf=conf, verbose=False)
            bubbles = []
            for r in results:
                for box in r.boxes:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    bubbles.append({
                        'x': int(x1), 'y': int(y1), 
                        'w': int(x2-x1), 'h': int(y2-y1),
                        'confidence': float(box.conf)
                    })
            return bubbles

        # Настройка SAHI
        if not hasattr(self, '_sahi_model'):
             self._sahi_model = AutoDetectionModel.from_pretrained(
                model_type='yolov8',
                model_path=self.bubble_model_path,
                confidence_threshold=conf,
                device=self.device,
            )

        slice_size = 1280
        
        # Временный файл для SAHI (он работает с путями)
        # TODO: Можно переписать на in-memory, но API SAHI предпочитает файлы или PIL
        # SAHI get_sliced_prediction поддерживает numpy array как image
        
        bubble_result = get_sliced_prediction(
            img,
            self._sahi_model,
            slice_height=slice_size,
            slice_width=slice_size,
            overlap_height_ratio=0.2,
            overlap_width_ratio=0.2,
            perform_standard_pred=False,
            verbose=0,
            postprocess_type="NMS",
            postprocess_match_threshold=0.45,
            postprocess_class_agnostic=True
        )

        bubbles = []
        for obj in bubble_result.object_prediction_list:
             bbox = obj.bbox
             bubbles.append({
                 'x': int(bbox.minx), 'y': int(bbox.miny),
                 'w': int(bbox.maxx - bbox.minx), 'h': int(bbox.maxy - bbox.miny),
                 'confidence': obj.score.value
             })
        
        return bubbles

    def _segment_chars_in_bubble(self, img: np.ndarray, bubble: Dict, conf: float, iou: float) -> List[Dict]:
        """Сегментация букв внутри кропа бабла"""
        if self.segment_model is None:
            return []

        x, y, w, h = bubble['x'], bubble['y'], bubble['w'], bubble['h']
        img_h, img_w = img.shape[:2]
        
        # Валидация координат
        x1 = max(0, x)
        y1 = max(0, y)
        x2 = min(img_w, x + w)
        y2 = min(img_h, y + h)
        
        if x2 <= x1 or y2 <= y1:
            return []
            
        bubble_crop = img[y1:y2, x1:x2]
        if bubble_crop.size == 0:
            return []

        # Нарезка бабла если он большой (модель обучена на 640)
        slices = self._slice_image(bubble_crop, slice_size=640, overlap=0.2)
        
        char_detections = []
        
        for slice_img, offset_x, offset_y in slices:
            # Инференс
            try:
                # print(f"DEBUG: calling predict on type {type(self.segment_model)}")
                results = self.segment_model.predict(
                    slice_img,
                    conf=conf,
                    iou=iou,
                    retina_masks=True,
                    verbose=False,
                    device=self.device
                )
            except Exception as e:
                print(f"[YoloTextDetector] Segment predict error: {e}", flush=True)
                import traceback
                traceback.print_exc()
                # If prediction fails, just skip this slice
                continue

            for result in results:
                if result.boxes is None: continue
                
                boxes = result.boxes.xyxy.cpu().numpy()
                confs = result.boxes.conf.cpu().numpy()
                clss = result.boxes.cls.cpu().numpy()
                
                has_masks = result.masks is not None
                if has_masks:
                    masks_data = result.masks.data

                # if not hasattr(self, '_debug_names_printed'):
                #     self._debug_names_printed = True
                #     print(f"[YoloTextDetector] Model Classes: {self.segment_model.names}", flush=True)

                for i, (box, score, cls) in enumerate(zip(boxes, confs, clss)):
                    if int(cls) != 0: continue # Только класс 0 (Text)
                    
                    # print(f"[YoloTextDetector] Detected class: {int(cls)} ({self.segment_model.names[int(cls)]})", flush=True)

                    bx1, by1, bx2, by2 = box
                    
                    # Координаты относительно полного фото
                    abs_x1 = x1 + offset_x + bx1
                    abs_y1 = y1 + offset_y + by1
                    abs_x2 = x1 + offset_x + bx2
                    abs_y2 = y1 + offset_y + by2
                    
                    char_w = abs_x2 - abs_x1
                    char_h = abs_y2 - abs_y1
                    
                    # Извлечение маски
                    char_mask = None
                    if has_masks and masks_data is not None and i < len(masks_data):
                        try:
                            # Маска 640x640 (или размер инференса)
                            m = masks_data[i].cpu().numpy()
                            # Ресайз до размера слайса
                            if m.shape != slice_img.shape[:2]:
                                m = cv2.resize(m, (slice_img.shape[1], slice_img.shape[0]))
                            
                            m_binary = (m > 0.5).astype(np.uint8) * 255
                            
                            # Вставляем в полную маску
                            char_mask = np.zeros((img_h, img_w), dtype=np.uint8)
                            
                            # Координаты в слайсе
                            sx1, sy1 = int(bx1), int(by1)
                            sx2, sy2 = int(bx2), int(by2)
                            
                            # Защита от выхода за границы
                            sx1 = max(0, sx1); sy1 = max(0, sy1)
                            sx2 = min(slice_img.shape[1], sx2); sy2 = min(slice_img.shape[0], sy2)
                            
                            if sx2 > sx1 and sy2 > sy1:
                                crop_mask = m_binary[sy1:sy2, sx1:sx2]
                                
                                # Координаты в полном изображении
                                tx1, ty1 = int(abs_x1), int(abs_y1)
                                tx2 = tx1 + (sx2 - sx1)
                                ty2 = ty1 + (sy2 - sy1)
                                
                                tx1 = max(0, tx1); ty1 = max(0, ty1)
                                tx2 = min(img_w, tx2); ty2 = min(img_h, ty2)
                                
                                if tx2 > tx1 and ty2 > ty1:
                                    # Нужно проверить размеры, т.к. округления могут дать разницу
                                    h_c, w_c = crop_mask.shape
                                    h_t, w_t = ty2-ty1, tx2-tx1
                                    
                                    if h_c != h_t or w_c != w_t:
                                        crop_mask = cv2.resize(crop_mask, (w_t, h_t))
                                        
                                    char_mask[ty1:ty2, tx1:tx2] = crop_mask
                        except Exception as e:
                            # print(f"Mask extraction error: {e}")
                            pass
                            
                    char_detections.append({
                        'x': int(abs_x1), 'y': int(abs_y1),
                        'w': int(char_w), 'h': int(char_h),
                        'confidence': float(score),
                        'yolo_mask': char_mask
                    })
                    
        return char_detections

    def _slice_image(self, img: np.ndarray, slice_size: int = 640, overlap: float = 0.2) -> List[Tuple[np.ndarray, int, int]]:
        img_h, img_w = img.shape[:2]
        step = int(slice_size * (1 - overlap))
        slices = []
        for y in range(0, img_h, step):
            for x in range(0, img_w, step):
                x1 = x
                y1 = y
                x2 = min(x + slice_size, img_w)
                y2 = min(y + slice_size, img_h)
                
                slice_img = img[y1:y2, x1:x2]
                
                # Pad if needed
                if slice_img.shape[0] < slice_size or slice_img.shape[1] < slice_size:
                    padded = np.zeros((slice_size, slice_size, 3), dtype=np.uint8)
                    padded[:slice_img.shape[0], :slice_img.shape[1]] = slice_img
                    slice_img = padded
                
                slices.append((slice_img, x1, y1))
        return slices

    def _remove_duplicates(self, detections: List[Dict], iou_threshold: float = 0.5) -> List[Dict]:
        if not detections: return []
        sorted_dets = sorted(detections, key=lambda d: d['confidence'], reverse=True)
        keep = []
        for det in sorted_dets:
            is_dup = False
            for kept in keep:
                iou = self._calc_iou(det, kept)
                if iou > iou_threshold:
                    is_dup = True
                    break
            if not is_dup:
                keep.append(det)
        return keep

    def _calc_iou(self, box1: Dict, box2: Dict) -> float:
        x1 = max(box1['x'], box2['x'])
        y1 = max(box1['y'], box2['y'])
        x2 = min(box1['x'] + box1['w'], box2['x'] + box2['w'])
        y2 = min(box1['y'] + box1['h'], box2['y'] + box2['h'])
        
        inter_w = max(0, x2 - x1)
        inter_h = max(0, y2 - y1)
        inter_area = inter_w * inter_h
        
        area1 = box1['w'] * box1['h']
        area2 = box2['w'] * box2['h']
        union_area = area1 + area2 - inter_area
        
        return inter_area / union_area if union_area > 0 else 0
