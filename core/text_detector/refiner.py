import cv2
import numpy as np
import os
import tempfile
from typing import Tuple, List, Optional, Dict

# Импорты для продвинутого рефайнмента
try:
    from sklearn.cluster import KMeans
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False
    print("[WARNING] sklearn not available. K-Means clustering will be disabled.")

try:
    import pydensecrf.densecrf as dcrf
    from pydensecrf.utils import unary_from_softmax, create_pairwise_bilateral, create_pairwise_gaussian
    DENSECRF_AVAILABLE = True
except ImportError:
    DENSECRF_AVAILABLE = False
    print("[WARNING] pydensecrf not available. CRF refinement will use GrabCut fallback.")

# PaddleOCR is imported lazily. Importing it while the semantic backend is
# selected otherwise triggers its model-host connectivity check unnecessarily.
PaddleOCR = None
PADDLEOCR_AVAILABLE = False


def _ensure_paddleocr() -> bool:
    global PaddleOCR, PADDLEOCR_AVAILABLE
    if PADDLEOCR_AVAILABLE:
        return True
    try:
        from paddleocr import PaddleOCR as _PaddleOCR
        PaddleOCR = _PaddleOCR
        PADDLEOCR_AVAILABLE = True
    except ImportError:
        PADDLEOCR_AVAILABLE = False
        print("[WARNING] PaddleOCR not available. PaddleRefiner will be disabled.")
    return PADDLEOCR_AVAILABLE


class AlgorithmicRefiner:
    """
    Алгоритмический рефайнмент масок через гибридный подход (Adaptive + OTSU)
    Использует "мыльную" маску YOLO как карту поиска, а реальные границы берет из изображения
    Гибридный подход работает как с тонким, так и с жирным текстом
    """

    def __init__(self,
                 dilate_kernel_size: int = 5,
                 dilate_iterations: int = 4,
                 adaptive_block_size: int = 15,
                 adaptive_c: int = 8,
                 otsu_blur_size: int = 3,
                 clean_kernel_size: int = 2):
        self.dilate_kernel_size = dilate_kernel_size
        self.dilate_iterations = dilate_iterations
        self.adaptive_block_size = adaptive_block_size
        self.adaptive_c = adaptive_c
        self.otsu_blur_size = otsu_blur_size
        self.clean_kernel_size = clean_kernel_size

    def refine_mask_algorithm(self, image: np.ndarray, yolo_mask: np.ndarray) -> np.ndarray:
        if image is None or yolo_mask is None:
            return None

        if image.shape[:2] != yolo_mask.shape[:2]:
            print(f"[AlgorithmicRefiner] Warning: Image shape {image.shape[:2]} != mask shape {yolo_mask.shape}")
            return yolo_mask

        try:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

            # --- ВЕТКА 1: Для тонкого текста и градиентов (Adaptive) ---
            block_size = self.adaptive_block_size
            if block_size % 2 == 0:
                block_size += 1

            mask_adaptive = cv2.adaptiveThreshold(
                gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY_INV, block_size, self.adaptive_c,
            )

            # --- ВЕТКА 2: Для жирного текста и теней (Otsu) ---
            blur = cv2.GaussianBlur(gray, (self.otsu_blur_size, self.otsu_blur_size), 0)
            _, mask_otsu = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

            # --- СИНТЕЗ (Smart Merge) ---
            combined_mask = cv2.bitwise_or(mask_adaptive, mask_otsu)

            # Чистка результата (Морфология OPEN)
            kernel_clean = np.ones((self.clean_kernel_size, self.clean_kernel_size), np.uint8)
            combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_OPEN, kernel_clean)

            # Финальная обрезка по маске YOLO
            kernel_dilate = np.ones((self.dilate_kernel_size, self.dilate_kernel_size), np.uint8)
            loose_yolo = cv2.dilate(yolo_mask, kernel_dilate, iterations=self.dilate_iterations)

            final_mask = cv2.bitwise_and(combined_mask, loose_yolo)

            return final_mask

        except Exception as e:
            print(f"[AlgorithmicRefiner] Error refining mask (universal hybrid): {e}")
            import traceback
            traceback.print_exc()
            return yolo_mask

    def refine_detection(self, image: np.ndarray, bbox: Tuple[int, int, int, int],
                           yolo_mask: np.ndarray = None) -> np.ndarray:
        try:
            x, y, w, h = bbox
            img_h, img_w = image.shape[:2]

            padding = max(w, h) * 0.2
            x1 = max(0, int(x - padding))
            y1 = max(0, int(y - padding))
            x2 = min(img_w, int(x + w + padding))
            y2 = min(img_h, int(y + h + padding))

            crop = image[y1:y2, x1:x2]

            if crop.size == 0 or crop.shape[0] < 10 or crop.shape[1] < 10:
                return None

            crop_x = x - x1
            crop_y = y - y1
            initial_mask = np.zeros((crop.shape[0], crop.shape[1]), dtype=np.uint8)
            initial_mask[crop_y:crop_y+h, crop_x:crop_x+w] = 255

            if yolo_mask is not None:
                mask_crop_yolo = yolo_mask[y1:y2, x1:x2]
                if mask_crop_yolo.shape == initial_mask.shape:
                    initial_mask = mask_crop_yolo

            refined_mask_crop = self.refine_mask_algorithm(crop, initial_mask)

            if refined_mask_crop is None:
                return None

            mask_full = np.zeros((img_h, img_w), dtype=np.uint8)
            crop_h, crop_w = refined_mask_crop.shape
            mask_full[y1:y1+crop_h, x1:x1+crop_w] = refined_mask_crop

            return mask_full

        except Exception as e:
            print(f"[AlgorithmicRefiner] Error refining detection: {e}")
            import traceback
            traceback.print_exc()
            return None

    def refine_detection_from_mask(self, image: np.ndarray, bbox: Tuple[int, int, int, int],
                                   initial_mask: np.ndarray = None) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
        mask = self.refine_detection(image, bbox, initial_mask)

        if mask is None:
            return None, bbox

        coords = np.column_stack(np.where(mask > 0))
        if len(coords) == 0:
            return mask, bbox

        y_min, x_min = coords.min(axis=0)
        y_max, x_max = coords.max(axis=0)
        new_bbox = (int(x_min), int(y_min), int(x_max - x_min), int(y_max - y_min))

        return mask, new_bbox


class SemanticTextRefiner:
    """Refine a word mask with the deployed five-class semantic model.

    This is the detector-side bridge for the PSD-trained model.  It replaces
    Paddle DBNet as a *text-region detector/refiner*; Paddle may still be used
    later by ``OCRHandler`` for character recognition.  The segmenter's text
    class is used as the primary mask, while an existing YOLO character mask
    is retained as a conservative recall supplement.
    """

    def __init__(
        self,
        checkpoint: str | None = None,
        device: str | None = None,
        segmenter=None,
        semantic_config=None,
    ):
        from utils.semantic_style_detector import SemanticTextStyleDetector
        from utils.yolo_style_detector import YOLOStyleDetectorConfig

        config = semantic_config or YOLOStyleDetectorConfig(
            debug_console=False,
            debug_save_seg=False,
        )
        self.detector = SemanticTextStyleDetector(
            checkpoint=checkpoint,
            config=config,
            segmenter=segmenter,
            device=device,
        )
        self.segmenter = getattr(self.detector, "_segmenter", None)

    @property
    def is_available(self) -> bool:
        return bool(self.segmenter is not None and self.detector.is_available)

    def refine_detection(
        self,
        image: np.ndarray,
        bbox: Tuple[int, int, int, int],
        yolo_mask: np.ndarray = None,
    ) -> np.ndarray:
        if image is None or image.size == 0:
            return yolo_mask

        image_height, image_width = image.shape[:2]
        x, y, width, height = (int(value) for value in bbox)
        x1, y1 = max(0, x), max(0, y)
        x2, y2 = min(image_width, x + max(1, width)), min(image_height, y + max(1, height))
        if x2 <= x1 or y2 <= y1 or not self.is_available:
            return yolo_mask

        crop = image[y1:y2, x1:x2]
        try:
            segmented = self.segmenter.segment(crop)
            masks = segmented.get("masks", {}) if isinstance(segmented, dict) else {}
            semantic_mask = np.asarray(masks.get("text")) if masks.get("text") is not None else None
            if semantic_mask is None:
                return yolo_mask
            if semantic_mask.shape[:2] != crop.shape[:2]:
                semantic_mask = cv2.resize(
                    semantic_mask,
                    (crop.shape[1], crop.shape[0]),
                    interpolation=cv2.INTER_NEAREST,
                )
            semantic_mask = (semantic_mask > 0).astype(np.uint8) * 255

            result = np.zeros((image_height, image_width), dtype=np.uint8)
            result[y1:y2, x1:x2] = semantic_mask
            # Keep character pixels found by the existing detector, but do not
            # allow them to escape the requested word crop.
            if yolo_mask is not None and yolo_mask.shape[:2] == result.shape:
                yolo_inside = np.zeros_like(result)
                yolo_inside[y1:y2, x1:x2] = yolo_mask[y1:y2, x1:x2]
                result = cv2.bitwise_or(result, yolo_inside)
            if int(np.count_nonzero(result)) == 0:
                return yolo_mask
            return result
        except Exception as error:
            print(f"[SemanticTextRefiner] Segmentation error: {error}")
            return yolo_mask

    def refine_detection_from_mask(
        self,
        image: np.ndarray,
        bbox: Tuple[int, int, int, int],
        initial_mask: np.ndarray = None,
    ) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
        mask = self.refine_detection(image, bbox, yolo_mask=initial_mask)
        if mask is None:
            return None, bbox
        coords = np.column_stack(np.where(mask > 0))
        if len(coords) == 0:
            return mask, bbox
        y_min, x_min = coords.min(axis=0)
        y_max, x_max = coords.max(axis=0)
        return mask, (int(x_min), int(y_min), int(x_max - x_min), int(y_max - y_min))


class PaddleRefiner:
    """
    Нейросетевая сегментация текста с использованием PaddleOCR v3.x (DBNet)
    """
    
    def __init__(
        self,
        use_gpu: bool = True,
        lang: str = 'en',
        text_det_thresh: float = 0.3,
        text_det_box_thresh: float = 0.6,
        dilation_iter: int = 0,
        dilation_kernel_size: int = 3,
        use_supersampling: bool = True,
        supersample_scale: int = 2,
        use_hybrid_approach: bool = True,
        use_adaptive_threshold: bool = True
    ):
        self.dilation_iter = dilation_iter
        self.dilation_kernel_size = dilation_kernel_size
        self.use_supersampling = use_supersampling
        self.supersample_scale = max(1, min(4, supersample_scale))
        self.use_hybrid_approach = use_hybrid_approach
        self.use_adaptive_threshold = use_adaptive_threshold
        self.ocr = None
        
        if not _ensure_paddleocr():
            print("[PaddleRefiner] PaddleOCR not available, cannot initialize")
            return
        
        try:
            device_str = "gpu:0" if use_gpu else "cpu"
            self.ocr = PaddleOCR(
                lang=lang,
                device=device_str,
                use_doc_orientation_classify=False,
                use_doc_unwarping=False,
                use_textline_orientation=False
            )
            self.text_det_thresh = text_det_thresh
            self.text_det_box_thresh = text_det_box_thresh
        except Exception as e:
            print(f"[PaddleRefiner] Failed to initialize PaddleOCR: {e}")
            self.ocr = None
    
    @staticmethod
    def polys_to_mask(h: int, w: int, polys: List, value: int = 255) -> np.ndarray:
        mask = np.zeros((h, w), dtype=np.uint8)
        for poly in polys:
            try:
                p = np.asarray(poly, dtype=np.int32)
                if p.ndim != 2 or p.shape[1] != 2 or p.shape[0] < 3:
                    continue
                p_reshaped = p.reshape(-1, 1, 2)
                cv2.fillPoly(mask, [p_reshaped], value)
            except Exception as e:
                continue
        return mask
    
    @staticmethod
    def get_real_text_mask(image: np.ndarray, dt_polys: List, use_adaptive: bool = True) -> np.ndarray:
        h, w = image.shape[:2]
        mask_regions = np.zeros((h, w), dtype=np.uint8)
        for poly in dt_polys:
            try:
                pts = np.asarray(poly, dtype=np.int32)
                if pts.ndim == 2 and pts.shape[1] == 2 and pts.shape[0] >= 3:
                    pts_reshaped = pts.reshape((-1, 1, 2))
                    cv2.fillPoly(mask_regions, [pts_reshaped], 255)
            except Exception:
                continue
        
        if np.sum(mask_regions) == 0:
            return mask_regions
        
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        if use_adaptive:
            mask_pixels = cv2.adaptiveThreshold(
                gray, 255, 
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                cv2.THRESH_BINARY_INV, 
                15, 5
            )
        else:
            _, mask_pixels = cv2.threshold(
                gray, 0, 255, 
                cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
            )
        
        final_mask = cv2.bitwise_and(mask_pixels, mask_pixels, mask=mask_regions)
        return final_mask
    
    def refine_detection(
        self,
        image: np.ndarray,
        bbox: Tuple[int, int, int, int],
        yolo_mask: np.ndarray = None
    ) -> np.ndarray:
        if self.ocr is None:
            return None
        
        try:
            x, y, w, h = bbox
            img_h, img_w = image.shape[:2]
            
            padding = max(w, h) * 0.1
            x1 = max(0, int(x - padding))
            y1 = max(0, int(y - padding))
            x2 = min(img_w, int(x + w + padding))
            y2 = min(img_h, int(y + h + padding))
            
            crop = image[y1:y2, x1:x2]
            
            if crop.size == 0 or crop.shape[0] < 10 or crop.shape[1] < 10:
                return None
            
            results = None
            # Workaround for PaddleOCR internal check error with numpy arrays
            with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as tmp:
                tmp_path = tmp.name
                try:
                    cv2.imwrite(tmp_path, crop)
                    # PaddlePipeline (v3+) does not support det=True args.
                    # It runs full pipeline by default.
                    results = self.ocr.ocr(tmp_path)
                except TypeError:
                     # Fallback for legacy PaddleOCR
                    results = self.ocr.ocr(tmp_path, det=True, rec=False, cls=False)
                except Exception as e:
                    print(f"[PaddleRefiner] OCR error: {e}")
                    print(f"[PaddleRefiner] OCR object type: {type(self.ocr)}")
                    print(f"[PaddleRefiner] OCR object dir: {dir(self.ocr)[:20]}...")
                finally:
                    if os.path.exists(tmp_path):
                        try:
                            os.remove(tmp_path)
                        except:
                            pass

            if results is None or len(results) == 0 or results[0] is None:
                return None
            
            # results[0] is a list of boxes, box is [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]
            dt_polys = results[0]
            
            if dt_polys is None or len(dt_polys) == 0:
                return None
            
            crop_h, crop_w = crop.shape[:2]
            mask_crop = np.zeros((crop_h, crop_w), dtype=np.uint8)
            found_any = False
            
            if self.use_hybrid_approach:
                mask_crop = self.get_real_text_mask(crop, dt_polys, use_adaptive=self.use_adaptive_threshold)
                found_any = np.any(mask_crop > 0)
            elif self.use_supersampling and self.supersample_scale > 1:
                scale = self.supersample_scale
                h_super = crop_h * scale
                w_super = crop_w * scale
                polys_super = []
                for poly in dt_polys:
                    try:
                        p = np.asarray(poly, dtype=np.float32)
                        p_scaled = (p * scale).astype(np.int32)
                        polys_super.append(p_scaled)
                    except:
                        continue
                if polys_super:
                    mask_super = self.polys_to_mask(h_super, w_super, polys_super, 255)
                    mask_crop = cv2.resize(mask_super, (crop_w, crop_h), interpolation=cv2.INTER_AREA)
                    _, mask_crop = cv2.threshold(mask_crop, 127, 255, cv2.THRESH_BINARY)
                    found_any = True
            else:
                mask_crop = self.polys_to_mask(crop_h, crop_w, dt_polys, 255)
                found_any = np.any(mask_crop > 0)
            
            if not found_any:
                return None
            
            if self.dilation_iter > 0:
                kernel = np.ones((self.dilation_kernel_size, self.dilation_kernel_size), np.uint8)
                mask_crop = cv2.dilate(mask_crop, kernel, iterations=self.dilation_iter)
            
            mask_full = np.zeros((img_h, img_w), dtype=np.uint8)
            mask_full[y1:y1+crop_h, x1:x1+crop_w] = mask_crop
            
            return mask_full
            
        except Exception as e:
            print(f"[PaddleRefiner] Critical error: {e}")
            import traceback
            traceback.print_exc()
            return None


class ManhwaTextRefiner:
    """
    Продвинутый рефайнмент текста для манхвы с поддержкой glow эффектов
    """
    
    def __init__(
        self,
        use_kmeans: bool = True,
        use_crf: bool = True,
        kmeans_k: int = 3,
        crf_iterations: int = 5,
        crf_xy_std: float = 3.0,
        crf_rgb_std: float = 3.0,
        crf_compat: float = 3.0,
        grabcut_iterations: int = 5,
        adaptive_block_size: int = 15,
        adaptive_c: int = 8,
        otsu_blur_size: int = 3,
        morph_close_kernel: int = 3,
        morph_close_iterations: int = 2,
        noise_removal_size: int = 2
    ):
        self.use_kmeans = use_kmeans and SKLEARN_AVAILABLE
        self.use_crf = use_crf and DENSECRF_AVAILABLE
        self.kmeans_k = kmeans_k
        self.crf_iterations = crf_iterations
        self.crf_xy_std = crf_xy_std
        self.crf_rgb_std = crf_rgb_std
        self.crf_compat = crf_compat
        self.grabcut_iterations = grabcut_iterations
        self.adaptive_block_size = adaptive_block_size
        self.adaptive_c = adaptive_c
        self.otsu_blur_size = otsu_blur_size
        self.morph_close_kernel = morph_close_kernel
        self.morph_close_iterations = morph_close_iterations
        self.noise_removal_size = noise_removal_size
    
    def refine_with_glow_separation(
        self,
        image: np.ndarray,
        yolo_mask: np.ndarray,
        detect_glow: bool = True
    ) -> np.ndarray:
        if image is None or yolo_mask is None:
            return None
        
        if image.shape[:2] != yolo_mask.shape[:2]:
            return yolo_mask
        
        try:
            if detect_glow and self.use_kmeans:
                text_mask, glow_mask = self._separate_text_from_glow(image, yolo_mask)
                threshold_mask = self._adaptive_threshold_refinement(image, yolo_mask)
                combined_mask = cv2.bitwise_or(text_mask, threshold_mask)
                
                kernel_protect = np.ones((3, 3), np.uint8)
                protected_area = cv2.dilate(text_mask, kernel_protect, iterations=3)
                
                glow_to_remove = cv2.bitwise_and(glow_mask, cv2.bitwise_not(protected_area))
                combined_mask = cv2.bitwise_and(combined_mask, cv2.bitwise_not(glow_to_remove))
                
                if np.sum(combined_mask > 0) < np.sum(text_mask > 0) * 0.6:
                    combined_mask = cv2.bitwise_or(text_mask, threshold_mask)
                    protected_area = cv2.dilate(text_mask, kernel_protect, iterations=4)
                    glow_to_remove = cv2.bitwise_and(glow_mask, cv2.bitwise_not(protected_area))
                    combined_mask = cv2.bitwise_and(combined_mask, cv2.bitwise_not(glow_to_remove))
            else:
                combined_mask = self._adaptive_threshold_refinement(image, yolo_mask)
            
            if self.use_crf:
                refined_mask = self._crf_refinement(image, combined_mask, yolo_mask)
            else:
                refined_mask = self._grabcut_refinement(image, combined_mask, yolo_mask)
            
            if refined_mask is None or np.sum(refined_mask > 0) == 0:
                refined_mask = combined_mask
            
            refined_mask = self._morphological_cleanup(refined_mask)
            refined_mask = self._remove_holes_in_letters(refined_mask)
            refined_mask = self._separate_stuck_letters(refined_mask, min_width=5)
            
            kernel_final = np.ones((2, 2), np.uint8)
            refined_mask = cv2.dilate(refined_mask, kernel_final, iterations=1)
            refined_mask = self._remove_holes_in_letters(refined_mask)
            
            refined_mask = cv2.bitwise_and(refined_mask, yolo_mask)
            return refined_mask
            
        except Exception as e:
            print(f"[ManhwaTextRefiner] Error: {e}")
            import traceback
            traceback.print_exc()
            return yolo_mask
    
    def _adaptive_threshold_refinement(self, image: np.ndarray, yolo_mask: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        mask_area = gray[yolo_mask > 0]
        is_dark_background = np.mean(mask_area) < 127 if len(mask_area) > 0 else False
        
        block_size = self.adaptive_block_size
        if block_size % 2 == 0: block_size += 1
        
        thresh_type = cv2.THRESH_BINARY if is_dark_background else cv2.THRESH_BINARY_INV
        mask_adaptive = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            thresh_type, block_size, self.adaptive_c
        )
        
        blur = cv2.GaussianBlur(gray, (self.otsu_blur_size, self.otsu_blur_size), 0)
        _, mask_otsu = cv2.threshold(blur, 0, 255, thresh_type + cv2.THRESH_OTSU)
        
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l_channel = lab[:, :, 0]
        kernel_gradient = np.ones((3, 3), np.uint8)
        gradient = cv2.morphologyEx(l_channel, cv2.MORPH_GRADIENT, kernel_gradient)
        
        if is_dark_background:
            _, mask_gradient = cv2.threshold(gradient, 20, 255, cv2.THRESH_BINARY)
        else:
            _, mask_gradient = cv2.threshold(gradient, 20, 255, cv2.THRESH_BINARY_INV)
        
        b, g, r = cv2.split(image)
        color_diff = cv2.absdiff(cv2.max(b, cv2.max(g, r)), cv2.min(b, cv2.min(g, r)))
        _, color_mask = cv2.threshold(color_diff, 15, 255, cv2.THRESH_BINARY)
        
        min_channel = cv2.min(cv2.min(b, g), r)
        max_channel = cv2.max(cv2.max(b, g), r)
        
        black_outline_mask = np.zeros_like(gray)
        if not is_dark_background:
            black_condition = (min_channel < 80) & (max_channel - min_channel < 30)
            black_outline_mask[black_condition] = 255
        else:
            black_condition = (min_channel < 100) & (max_channel - min_channel < 40)
            black_outline_mask[black_condition] = 255
        
        mask_morph_gradient = cv2.bitwise_or(mask_gradient, color_mask)
        mask_morph_gradient = cv2.bitwise_or(mask_morph_gradient, black_outline_mask)
        
        combined = cv2.bitwise_or(mask_adaptive, mask_otsu)
        combined = cv2.bitwise_or(combined, mask_morph_gradient)
        
        result = cv2.bitwise_and(combined, yolo_mask)
        return result
    
    def _separate_text_from_glow(self, image: np.ndarray, yolo_mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if not self.use_kmeans:
            return yolo_mask, np.zeros_like(yolo_mask)
        
        mask_indices = np.where(yolo_mask > 0)
        if len(mask_indices[0]) == 0:
            return yolo_mask, np.zeros_like(yolo_mask)
        
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        mask_area_gray = gray[yolo_mask > 0]
        mean_brightness = np.mean(mask_area_gray)
        is_dark_background = mean_brightness < 127
        
        pixels = image[mask_indices].reshape(-1, 3).astype(np.float32)
        
        kmeans = KMeans(n_clusters=self.kmeans_k, random_state=42, n_init=10)
        labels = kmeans.fit_predict(pixels)
        centers = kmeans.cluster_centers_
        gray_centers = np.mean(centers, axis=1)
        
        if is_dark_background:
            text_cluster_idx = np.argmax(gray_centers)
        else:
            text_cluster_idx = np.argmin(gray_centers)
        
        text_mask = np.zeros_like(yolo_mask)
        glow_mask = np.zeros_like(yolo_mask)
        
        text_pixel_indices = np.where(labels == text_cluster_idx)[0]
        for idx in text_pixel_indices:
            y, x = mask_indices[0][idx], mask_indices[1][idx]
            text_mask[y, x] = 255
        
        for cluster_idx in range(self.kmeans_k):
            if cluster_idx == text_cluster_idx: continue
            
            cluster_pixel_indices = np.where(labels == cluster_idx)[0]
            for idx in cluster_pixel_indices:
                y, x = mask_indices[0][idx], mask_indices[1][idx]
                glow_mask[y, x] = 255
        
        text_brightness = gray_centers[text_cluster_idx]
        strict_text_mask = np.zeros_like(yolo_mask)
        if is_dark_background:
            brightness_threshold = text_brightness * 0.70
            strict_text_mask[(gray >= brightness_threshold) & (yolo_mask > 0)] = 255
        else:
            brightness_threshold = text_brightness * 1.30
            strict_text_mask[(gray <= brightness_threshold) & (yolo_mask > 0)] = 255
        
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        laplacian_abs = np.abs(laplacian)
        if laplacian_abs.max() > 0:
            laplacian_norm = (laplacian_abs / laplacian_abs.max() * 255).astype(np.uint8)
            gradient_threshold = 30
            gradient_mask = (laplacian_norm > gradient_threshold).astype(np.uint8) * 255
            strict_text_mask = cv2.bitwise_or(strict_text_mask, 
                                             cv2.bitwise_and(gradient_mask, yolo_mask))
        
        text_mask = cv2.bitwise_or(text_mask, strict_text_mask)
        kernel_close = np.ones((2, 2), np.uint8)
        text_mask = cv2.morphologyEx(text_mask, cv2.MORPH_CLOSE, kernel_close, iterations=1)
        
        kernel_dilate = np.ones((2, 2), np.uint8)
        text_mask = cv2.dilate(text_mask, kernel_dilate, iterations=1)
        text_mask = cv2.morphologyEx(text_mask, cv2.MORPH_CLOSE, kernel_close, iterations=1)
        
        glow_mask = cv2.bitwise_and(yolo_mask, cv2.bitwise_not(text_mask))
        
        return text_mask, glow_mask
    
    def _crf_refinement(self, image: np.ndarray, initial_mask: np.ndarray, yolo_mask: np.ndarray) -> np.ndarray:
        if not DENSECRF_AVAILABLE:
            return self._grabcut_refinement(image, initial_mask, yolo_mask)
        
        try:
            h, w = image.shape[:2]
            prob_map = np.zeros((2, h, w), dtype=np.float32)
            prob_map[0] = (initial_mask == 0).astype(np.float32)
            prob_map[1] = (initial_mask > 0).astype(np.float32)
            prob_map = prob_map / (prob_map.sum(axis=0) + 1e-8)
            
            unary = unary_from_softmax(prob_map)
            d = dcrf.DenseCRF2D(w, h, 2)
            d.setUnaryEnergy(unary)
            
            pairwise_gaussian = create_pairwise_gaussian(sdims=(self.crf_xy_std, self.crf_xy_std), shape=(h, w))
            d.addPairwiseEnergy(pairwise_gaussian, compat=self.crf_compat)
            
            pairwise_bilateral = create_pairwise_bilateral(
                sdims=(self.crf_xy_std, self.crf_xy_std),
                schan=(self.crf_rgb_std, self.crf_rgb_std, self.crf_rgb_std),
                img=image,
                chdim=2
            )
            d.addPairwiseEnergy(pairwise_bilateral, compat=self.crf_compat)
            
            Q = d.inference(self.crf_iterations)
            refined = np.argmax(Q, axis=0).reshape((h, w))
            refined_mask = (refined * 255).astype(np.uint8)
            refined_mask = cv2.bitwise_and(refined_mask, yolo_mask)
            return refined_mask
        except Exception as e:
            print(f"[ManhwaTextRefiner] CRF failed: {e}, using GrabCut")
            return self._grabcut_refinement(image, initial_mask, yolo_mask)
    
    def _grabcut_refinement(self, image: np.ndarray, initial_mask: np.ndarray, yolo_mask: np.ndarray) -> np.ndarray:
        try:
            trimap = np.zeros(initial_mask.shape, dtype=np.uint8)
            fgd_pixels = initial_mask > 0
            trimap[fgd_pixels] = cv2.GC_FGD
            
            kernel = np.ones((5, 5), np.uint8)
            dilated = cv2.dilate(initial_mask, kernel, iterations=2)
            probable_fg = cv2.bitwise_and(dilated, cv2.bitwise_not(initial_mask))
            trimap[probable_fg > 0] = cv2.GC_PR_FGD
            
            bgd_pixels = yolo_mask == 0
            trimap[bgd_pixels] = cv2.GC_BGD
            
            probable_bg = cv2.bitwise_and(yolo_mask, cv2.bitwise_not(dilated))
            trimap[probable_bg > 0] = cv2.GC_PR_BGD
            
            num_fgd = np.sum((trimap == cv2.GC_FGD) | (trimap == cv2.GC_PR_FGD))
            num_bgd = np.sum((trimap == cv2.GC_BGD) | (trimap == cv2.GC_PR_BGD))
            
            if num_fgd < 10 or num_bgd < 10:
                refined_mask = self._morphological_cleanup(initial_mask)
                refined_mask = cv2.bitwise_and(refined_mask, yolo_mask)
                return refined_mask
            
            bgd_model = np.zeros((1, 65), np.float64)
            fgd_model = np.zeros((1, 65), np.float64)
            
            cv2.grabCut(image, trimap, None, bgd_model, fgd_model, 
                       self.grabcut_iterations, cv2.GC_INIT_WITH_MASK)
            
            mask2 = np.where((trimap == cv2.GC_FGD) | (trimap == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
            refined_mask = cv2.bitwise_and(mask2, yolo_mask)
            return refined_mask
        except Exception as e:
            print(f"[ManhwaTextRefiner] GrabCut error: {e}, fallback")
            refined_mask = self._morphological_cleanup(initial_mask)
            refined_mask = cv2.bitwise_and(refined_mask, yolo_mask)
            return refined_mask

    def _morphological_cleanup(self, mask: np.ndarray) -> np.ndarray:
        if mask is None or mask.size == 0: return mask
        kernel_close = np.ones((self.morph_close_kernel, self.morph_close_kernel), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_close, iterations=self.morph_close_iterations)
        kernel_open = np.ones((self.noise_removal_size, self.noise_removal_size), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_open)
        return mask

    def _remove_holes_in_letters(self, mask: np.ndarray) -> np.ndarray:
        if mask is None or mask.size == 0: return mask
        contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if len(contours) == 0: return mask
        mask_no_holes = np.zeros_like(mask)
        for i, contour in enumerate(contours):
            if hierarchy is not None and hierarchy[0][i][3] == -1:
                cv2.fillPoly(mask_no_holes, [contour], 255)
        if np.sum(mask_no_holes) == 0: return mask
        return mask_no_holes

    def _separate_stuck_letters(self, mask: np.ndarray, min_width: int = 5) -> np.ndarray:
        if mask is None or mask.size == 0: return mask
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if len(contours) == 0: return mask
        
        separated_mask = np.zeros_like(mask)
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            if w > 30:
                roi = mask[y:y+h, x:x+w]
                vertical_projection = np.sum(roi, axis=0)
                if len(vertical_projection) > 0:
                    max_proj = np.max(vertical_projection)
                    if max_proj > 0:
                        normalized_proj = vertical_projection / max_proj
                        threshold = 0.4
                        narrow_regions = normalized_proj < threshold
                        narrow_mask = (narrow_regions * 255).astype(np.uint8)
                        kernel = np.ones((3,), np.uint8)
                        narrow_mask = cv2.morphologyEx(narrow_mask, cv2.MORPH_CLOSE, kernel)
                        narrow_contours, _ = cv2.findContours(narrow_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                        
                        roi_separated = roi.copy()
                        for narrow_contour in narrow_contours:
                            nx, ny, nw, nh = cv2.boundingRect(narrow_contour)
                            if nw >= min_width:
                                gap_x = nx + nw // 2
                                gap_width = min(3, nw // 2)
                                roi_separated[:, max(0, gap_x - gap_width):min(roi_separated.shape[1], gap_x + gap_width)] = 0
                        separated_mask[y:y+h, x:x+w] = np.maximum(separated_mask[y:y+h, x:x+w], roi_separated)
                    else:
                        separated_mask[y:y+h, x:x+w] = np.maximum(separated_mask[y:y+h, x:x+w], roi)
                else:
                    separated_mask[y:y+h, x:x+w] = np.maximum(separated_mask[y:y+h, x:x+w], roi)
            else:
                cv2.fillPoly(separated_mask, [contour], 255)
        
        if np.sum(separated_mask) == 0: return mask
        return separated_mask

    def refine_detection(
        self,
        image: np.ndarray,
        bbox: Tuple[int, int, int, int],
        yolo_mask: np.ndarray = None,
        detect_glow: bool = True
    ) -> np.ndarray:
        try:
            x, y, w, h = bbox
            img_h, img_w = image.shape[:2]
            
            padding = max(w, h) * 0.2
            x1 = max(0, int(x - padding))
            y1 = max(0, int(y - padding))
            x2 = min(img_w, int(x + w + padding))
            y2 = min(img_h, int(y + h + padding))
            
            crop = image[y1:y2, x1:x2]
            if crop.size == 0 or crop.shape[0] < 10 or crop.shape[1] < 10:
                return None
            
            if yolo_mask is not None:
                crop_yolo_mask = yolo_mask[y1:y2, x1:x2]
            else:
                crop_x = x - x1
                crop_y = y - y1
                crop_yolo_mask = np.zeros((crop.shape[0], crop.shape[1]), dtype=np.uint8)
                crop_yolo_mask[crop_y:crop_y+h, crop_x:crop_x+w] = 255
            
            refined_crop = self.refine_with_glow_separation(crop, crop_yolo_mask, detect_glow)
            if refined_crop is None:
                return None
            
            mask_full = np.zeros((img_h, img_w), dtype=np.uint8)
            crop_h, crop_w = refined_crop.shape
            mask_full[y1:y1+crop_h, x1:x1+crop_w] = refined_crop
            return mask_full
        except Exception as e:
            print(f"[ManhwaTextRefiner] Error: {e}")
            import traceback
            traceback.print_exc()
            return None
