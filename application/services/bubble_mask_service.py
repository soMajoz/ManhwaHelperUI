# -*- coding: utf-8 -*-
from __future__ import annotations

import math
import os
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
from PIL import Image

from utils.bubble_mask_geometry import (
    build_ellipse_polygon,
    build_radio_polygon,
    build_rectangle_polygon,
    polygon_centroid,
    polygon_inset_from_percent,
)


class BubbleMaskService:
    """
    Builds bubble outer/text-safe polygons.
    SAM is optional and lazily loaded; geometry fallback is always available.
    """

    DEFAULT_MODEL_ID = "facebook/sam2.1-hiera-base-plus"

    def __init__(self, model_id: str | None = None):
        self.model_id = model_id or self.DEFAULT_MODEL_ID
        self._sam_processor = None
        self._sam_model = None
        self._sam_checked = False
        self._sam_device = "cpu"
        self._sam_dtype_name = "float32"

    def build_masks_for_bubbles(
        self,
        image_path: Optional[str],
        bubbles: List[Any],
        settings: Any,
        tile_manager: Any = None,
    ) -> List[Dict[str, Any]]:
        results: List[Dict[str, Any]] = []
        image_bgr = None if tile_manager is not None else self.load_image_bgr(image_path)
        for bubble in bubbles or []:
            results.append(
                self._build_single_mask(
                    image_path=image_path,
                    bubble=bubble,
                    settings=settings,
                    image_bgr=image_bgr,
                    tile_manager=tile_manager,
                )
            )
        return results

    def apply_masks_to_bubbles(
        self,
        image_path: Optional[str],
        bubbles: List[Any],
        settings: Any,
    ) -> List[Dict[str, Any]]:
        results = self.build_masks_for_bubbles(image_path=image_path, bubbles=bubbles, settings=settings)
        by_id = {result["id"]: result for result in results}
        for bubble in bubbles or []:
            result = by_id.get(getattr(bubble, "id", None))
            if not result:
                continue
            self.apply_result_to_bubble(bubble, result)
        return results

    def build_mask_for_bubble(
        self,
        image_path: Optional[str],
        bubble: Any,
        settings: Any,
        image_bgr: Optional[np.ndarray] = None,
        tile_manager: Any = None,
    ) -> Dict[str, Any]:
        return self._build_single_mask(
            image_path=image_path,
            bubble=bubble,
            settings=settings,
            image_bgr=image_bgr,
            tile_manager=tile_manager,
        )

    def apply_result_to_bubble(self, bubble: Any, result: Dict[str, Any]) -> None:
        bubble.outer_mask_polygon = result["outer_polygon"]
        bubble.text_safe_polygon = result["text_safe_polygon"]
        bubble.mask_confidence = result["confidence"]
        bubble.mask_status = result["status"]
        bubble.mask_source = result["source"]
        bubble.mask_centroid = result["centroid"]

    def load_image_bgr(self, image_path: Optional[str]) -> Optional[np.ndarray]:
        if not image_path or not os.path.exists(image_path):
            return None
        try:
            with open(image_path, "rb") as file:
                image_bgr = cv2.imdecode(np.frombuffer(file.read(), np.uint8), cv2.IMREAD_COLOR)
            if image_bgr is None:
                self._log(f"Failed to decode image: {image_path}")
                return None
            return image_bgr
        except Exception as error:
            self._log(f"Failed to read image {image_path}: {error}")
            return None

    def _build_single_mask(
        self,
        image_path: Optional[str],
        bubble: Any,
        settings: Any,
        image_bgr: Optional[np.ndarray] = None,
        tile_manager: Any = None,
    ) -> Dict[str, Any]:
        class_name = (getattr(bubble, "class_name", "") or "").strip().lower()
        x = float(getattr(bubble, "x", 0.0))
        y = float(getattr(bubble, "y", 0.0))
        w = max(1.0, float(getattr(bubble, "w", 1.0)))
        h = max(1.0, float(getattr(bubble, "h", 1.0)))

        if class_name == "square":
            outer = build_rectangle_polygon(x, y, w, h)
            result = self._make_result(bubble, outer, settings, class_name, confidence=0.6)
            result["status"] = "fallback"
            result["source"] = "geometry_fallback"
            return result

        sam_result = self._build_with_sam(
            image_path=image_path,
            bubble=bubble,
            settings=settings,
            image_bgr=image_bgr,
            tile_manager=tile_manager,
        )
        if sam_result is not None:
            return sam_result

        outer = self._fallback_outer_polygon(class_name=class_name, x=x, y=y, w=w, h=h)
        result = self._make_result(bubble, outer, settings, class_name, confidence=0.55)
        result["status"] = "fallback"
        result["source"] = "geometry_fallback"
        return result

    def _make_result(
        self,
        bubble: Any,
        outer_polygon: List[List[float]],
        settings: Any,
        class_name: str,
        confidence: float,
    ) -> Dict[str, Any]:
        inset_percent = self._resolve_inset_percent(class_name=class_name, settings=settings)
        text_safe = polygon_inset_from_percent(
            outer_polygon,
            inset_percent=inset_percent,
            bbox_w=float(getattr(bubble, "w", 1.0)),
            bbox_h=float(getattr(bubble, "h", 1.0)),
        )
        return {
            "id": getattr(bubble, "id", None),
            "outer_polygon": outer_polygon,
            "text_safe_polygon": text_safe or outer_polygon,
            "centroid": polygon_centroid(outer_polygon),
            "confidence": float(confidence),
            "status": "ok",
            "source": "sam",
        }

    def _fallback_outer_polygon(self, class_name: str, x: float, y: float, w: float, h: float) -> List[List[float]]:
        if class_name == "radio":
            return build_radio_polygon(x, y, w, h)
        if class_name == "square":
            return build_rectangle_polygon(x, y, w, h)
        return build_ellipse_polygon(x, y, w, h)

    def _resolve_inset_percent(self, class_name: str, settings: Any) -> float:
        use_defaults = bool(getattr(settings, "mask_use_class_defaults", True))
        if use_defaults:
            attr_map = {
                "speech": "mask_speech_inset_percent",
                "thought": "mask_thought_inset_percent",
                "screams": "mask_screams_inset_percent",
                "radio": "mask_radio_inset_percent",
                "square": "mask_square_inset_percent",
            }
            attr_name = attr_map.get(class_name, "mask_text_inset_percent")
            return float(getattr(settings, attr_name, getattr(settings, "mask_text_inset_percent", 10)))
        return float(getattr(settings, "mask_text_inset_percent", 10))

    def _build_with_sam(
        self,
        image_path: Optional[str],
        bubble: Any,
        settings: Any,
        image_bgr: Optional[np.ndarray] = None,
        tile_manager: Any = None,
    ) -> Optional[Dict[str, Any]]:
        if image_bgr is None and tile_manager is None and (not image_path or not os.path.exists(image_path)):
            return None

        if not self._ensure_sam():
            return None

        try:
            x = float(getattr(bubble, "x", 0.0))
            y = float(getattr(bubble, "y", 0.0))
            w = max(1.0, float(getattr(bubble, "w", 1.0)))
            h = max(1.0, float(getattr(bubble, "h", 1.0)))
            class_name = (getattr(bubble, "class_name", "") or "").strip().lower()

            if tile_manager is not None:
                x1, y1, x2, y2 = self._expand_roi(
                    x=x,
                    y=y,
                    w=w,
                    h=h,
                    image_w=int(tile_manager.width),
                    image_h=int(tile_manager.height),
                    margin_ratio=0.18 if class_name == "thought" else 0.12,
                )
                crop_rgb = tile_manager.read_crop((x1, y1, x2 - x1, y2 - y1))
                if crop_rgb.size == 0:
                    return None
                crop_bgr = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2BGR)
            else:
                if image_bgr is None:
                    image_bgr = self.load_image_bgr(image_path)
                if image_bgr is None:
                    return None
                x1, y1, x2, y2 = self._expand_roi(
                    x=x,
                    y=y,
                    w=w,
                    h=h,
                    image_w=image_bgr.shape[1],
                    image_h=image_bgr.shape[0],
                    margin_ratio=0.18 if class_name == "thought" else 0.12,
                )
                crop_bgr = image_bgr[y1:y2, x1:x2]

            if crop_bgr.size == 0:
                return None

            bbox_local = [x - x1, y - y1, x + w - x1, y + h - y1]
            best = self._run_sam_candidates(crop_bgr, bbox_local, class_name)
            if best is None:
                return None

            polygon = self._mask_to_polygon(best["mask"], x1, y1)
            if not polygon or len(polygon) < 3:
                return None

            result = self._make_result(
                bubble=bubble,
                outer_polygon=polygon,
                settings=settings,
                class_name=class_name,
                confidence=best["score"],
            )
            result["status"] = "ok" if best["score"] >= self._score_threshold(class_name) else "fallback"
            result["source"] = "sam" if result["status"] == "ok" else "geometry_fallback"
            if result["status"] != "ok":
                return None
            return result
        except Exception as error:
            bubble_id = getattr(bubble, "id", "?")
            self._log(f"SAM failed for bubble {bubble_id}: {error}")
            return None

    def _ensure_sam(self) -> bool:
        if self._sam_checked:
            return self._sam_model is not None and self._sam_processor is not None
        self._sam_checked = True
        try:
            import torch
            from transformers import Sam2Model, Sam2Processor
            from transformers.utils import logging as hf_logging

            self._log(f"Loading SAM model: {self.model_id}")
            previous_verbosity = hf_logging.get_verbosity()
            hf_logging.set_verbosity_error()
            try:
                self._sam_processor = Sam2Processor.from_pretrained(self.model_id)
                self._sam_model = Sam2Model.from_pretrained(self.model_id)
            finally:
                hf_logging.set_verbosity(previous_verbosity)
            self._sam_device = "cuda" if torch.cuda.is_available() else "cpu"
            self._sam_dtype_name = "bfloat16" if self._sam_device == "cuda" else "float32"
            if self._sam_device == "cuda":
                torch.backends.cuda.matmul.allow_tf32 = True
                torch.backends.cudnn.allow_tf32 = True
            self._sam_model = self._sam_model.to(self._sam_device)
            self._sam_model.eval()
            self._log(f"SAM model ready on {self._sam_device} ({self._sam_dtype_name})")
        except Exception as error:
            self._log(f"SAM unavailable, using geometry fallback: {error}")
            self._sam_processor = None
            self._sam_model = None
        return self._sam_model is not None and self._sam_processor is not None

    def _log(self, message: str) -> None:
        print(f"[BubbleMaskService] {message}")

    @staticmethod
    def _expand_roi(x: float, y: float, w: float, h: float, image_w: int, image_h: int, margin_ratio: float):
        margin = int(max(32, round(max(w, h) * margin_ratio)))
        x1 = max(0, int(round(x - margin)))
        y1 = max(0, int(round(y - margin)))
        x2 = min(image_w, int(round(x + w + margin)))
        y2 = min(image_h, int(round(y + h + margin)))
        return x1, y1, x2, y2

    @staticmethod
    def _clamp_point(x: float, y: float, width: int, height: int) -> List[float]:
        return [
            float(min(max(x, 2.0), max(width - 3.0, 2.0))),
            float(min(max(y, 2.0), max(height - 3.0, 2.0))),
        ]

    def _build_prompt_candidates(self, class_name: str, bbox_local: List[float], crop_w: int, crop_h: int):
        x1, y1, x2, y2 = bbox_local
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0
        bw = max(x2 - x1, 1.0)
        bh = max(y2 - y1, 1.0)

        center = self._clamp_point(cx, cy, crop_w, crop_h)
        quarter_x = bw * 0.22
        quarter_y = bh * 0.22
        inner_grid = [
            self._clamp_point(cx - quarter_x, cy - quarter_y, crop_w, crop_h),
            self._clamp_point(cx + quarter_x, cy - quarter_y, crop_w, crop_h),
            center,
            self._clamp_point(cx - quarter_x, cy + quarter_y, crop_w, crop_h),
            self._clamp_point(cx + quarter_x, cy + quarter_y, crop_w, crop_h),
        ]
        ring_negatives = [
            self._clamp_point(max(4.0, x1 / 2.0), cy, crop_w, crop_h),
            self._clamp_point(min(crop_w - 5.0, x2 + (crop_w - x2) / 2.0), cy, crop_w, crop_h),
            self._clamp_point(cx, max(4.0, y1 / 2.0), crop_w, crop_h),
            self._clamp_point(cx, min(crop_h - 5.0, y2 + (crop_h - y2) / 2.0), crop_w, crop_h),
        ]

        candidates = [("box_only", [], [])]
        if class_name == "screams":
            spikes = [
                center,
                self._clamp_point(x1 + bw * 0.18, cy, crop_w, crop_h),
                self._clamp_point(x2 - bw * 0.18, cy, crop_w, crop_h),
                self._clamp_point(cx, y1 + bh * 0.18, crop_w, crop_h),
                self._clamp_point(cx, y2 - bh * 0.18, crop_w, crop_h),
            ]
            candidates.append(("spikes", spikes, [1] * len(spikes)))
            candidates.append(("spikes_ring", spikes + ring_negatives, [1] * len(spikes) + [0, 0, 0, 0]))
        else:
            candidates.append(("box_center", [center], [1]))
            candidates.append(("box_grid", inner_grid, [1, 1, 1, 1, 1]))
            candidates.append(("box_grid_ring", inner_grid + ring_negatives, [1, 1, 1, 1, 1, 0, 0, 0, 0]))
        return candidates

    def _prepare_inputs(self, crop_rgb: np.ndarray, bbox_local: List[float], points, labels):
        kwargs = {
            "images": Image.fromarray(crop_rgb),
            "input_boxes": [[bbox_local]],
            "return_tensors": "pt",
        }
        if points:
            kwargs["input_points"] = [[points]]
            kwargs["input_labels"] = [[labels]]
        return self._sam_processor(**kwargs)

    @staticmethod
    def _refine_mask(mask: np.ndarray, class_name: str) -> np.ndarray:
        mask_u8 = (mask.astype(np.uint8) * 255).copy()
        contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return mask.astype(bool)
        largest = max(contours, key=cv2.contourArea)
        refined = np.zeros_like(mask_u8)
        cv2.drawContours(refined, [largest], -1, 255, thickness=cv2.FILLED)
        kernel_shape = cv2.MORPH_RECT if class_name == "square" else cv2.MORPH_ELLIPSE
        kernel_size = 3 if class_name in {"thought", "screams"} else 5
        kernel = cv2.getStructuringElement(kernel_shape, (kernel_size, kernel_size))
        refined = cv2.morphologyEx(refined, cv2.MORPH_CLOSE, kernel, iterations=1)
        return refined > 0

    @staticmethod
    def _score_candidate(mask: np.ndarray, bbox_local: List[float], model_iou: float) -> float:
        x1, y1, x2, y2 = [int(round(value)) for value in bbox_local]
        h, w = mask.shape
        x1 = max(0, min(x1, w - 1))
        x2 = max(0, min(x2, w))
        y1 = max(0, min(y1, h - 1))
        y2 = max(0, min(y2, h))
        bbox_area = max(1.0, float((x2 - x1) * (y2 - y1)))
        inside_mask = mask[y1:y2, x1:x2]
        inside_ratio = float(inside_mask.sum()) / bbox_area if inside_mask.size else 0.0
        total_area = max(1.0, float(mask.sum()))
        outside_ratio = max(0.0, float(mask.sum()) - float(inside_mask.sum())) / total_area
        return float(model_iou) + inside_ratio * 0.2 - outside_ratio * 0.25

    def _run_sam_candidates(self, crop_bgr: np.ndarray, bbox_local: List[float], class_name: str) -> Optional[Dict[str, Any]]:
        import torch

        crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        crop_h, crop_w = crop_bgr.shape[:2]
        best = None
        for _, points, labels in self._build_prompt_candidates(class_name, bbox_local, crop_w, crop_h):
            inputs = self._prepare_inputs(crop_rgb, bbox_local, points, labels)
            inputs_on_device = {
                key: value.to(self._sam_device) if hasattr(value, "to") else value
                for key, value in inputs.items()
            }
            with torch.inference_mode():
                if self._sam_device == "cuda":
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        outputs = self._sam_model(**inputs_on_device, multimask_output=True)
                else:
                    outputs = self._sam_model(**inputs_on_device, multimask_output=True)

            masks = self._sam_processor.post_process_masks(
                outputs.pred_masks.float().cpu(),
                inputs["original_sizes"].cpu(),
            )[0][0].numpy()
            ious = outputs.iou_scores[0, 0].float().detach().cpu().numpy()

            for raw_mask, model_iou in zip(masks, ious):
                refined_mask = self._refine_mask(raw_mask.astype(bool), class_name)
                score = self._score_candidate(refined_mask, bbox_local, float(model_iou))
                if best is None or score > best["score"]:
                    best = {"mask": refined_mask, "score": score}
        return best

    @staticmethod
    def _mask_to_polygon(mask: np.ndarray, offset_x: int, offset_y: int) -> List[List[float]]:
        mask_u8 = (mask.astype(np.uint8) * 255)
        contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return []
        largest = max(contours, key=cv2.contourArea)
        epsilon = max(1.0, 0.004 * cv2.arcLength(largest, True))
        approx = cv2.approxPolyDP(largest, epsilon, True)
        if len(approx) < 3:
            approx = largest
        return [
            [float(point[0][0] + offset_x), float(point[0][1] + offset_y)]
            for point in approx
        ]

    @staticmethod
    def _score_threshold(class_name: str) -> float:
        if class_name == "thought":
            return 0.88
        if class_name == "screams":
            return 0.84
        if class_name == "radio":
            return 0.9
        return 0.92
