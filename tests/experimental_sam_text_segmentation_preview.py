from __future__ import annotations

import argparse
import json
import math
import sys
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Iterable

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.text_detector.detector import DEFAULT_SEGMENT_MODEL, YoloTextDetector
from tests.experimental_psd_txt_superellipse_preview import (
    TxtBubble,
    export_bottom_layer,
    list_page_stems,
    parse_txt_metadata,
)


@dataclass
class BubbleSegmentationPreview:
    page: str
    bubble_id: int
    class_name: str
    bbox: tuple[int, int, int, int]
    char_count: int
    yolo_area: int
    sam_area: int
    sam_kept_ratio: float
    combined_area: int = 0
    bubble_area: int = 0
    stroke_area: int = 0
    glow_area: int = 0
    punctuation_area: int = 0
    hf_area: int = 0
    hf_count: int = 0
    hisam_area: int = 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Standalone SAM-vs-current text segmentation preview for PSD/TXT pages."
    )
    parser.add_argument("--inputs", nargs="+", required=True, help="Folders with PSD/TXT pairs.")
    parser.add_argument("--output", required=True, help="Folder for experiment artifacts.")
    parser.add_argument("--pages", nargs="*", default=None, help="Optional page stems like 01 02 03.")
    parser.add_argument("--limit-pages", type=int, default=0, help="Optional page limit per input folder.")
    parser.add_argument("--limit-crops", type=int, default=14, help="Max bubble cards per page.")
    parser.add_argument("--segment-model", default=str(PROJECT_ROOT / DEFAULT_SEGMENT_MODEL))
    parser.add_argument("--sam-checkpoint", default=str(PROJECT_ROOT / "manhwa_models" / "mobile_sam.pt"))
    parser.add_argument("--conf", type=float, default=0.05, help="Current segmentation confidence.")
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--style-layers", action="store_true", help="Build bubble-gated text/style/punctuation layers.")
    parser.add_argument("--hf-yolo-model", default=None, help="Optional external YOLOv8-seg model to compare.")
    parser.add_argument("--hf-imgsz", type=int, default=1024, help="Image size for the external YOLOv8-seg model.")
    parser.add_argument("--hisam-root", default=None, help="Optional local Hi-SAM repo root for stroke-mask comparison.")
    parser.add_argument("--hisam-checkpoint", default=None, help="Optional SAM-TS/Hi-SAM checkpoint path.")
    parser.add_argument("--hisam-model-type", default="vit_b", choices=["vit_b", "vit_l", "vit_h", "vit_s", "vit_t"])
    parser.add_argument("--hisam-patch-mode", action="store_true", help="Use Hi-SAM sliding-window inference.")
    parser.add_argument("--hisam-patch-size", type=int, default=512)
    parser.add_argument("--hisam-stride", type=int, default=384)
    return parser.parse_args()


def safe_slug(path: Path) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in path.name).strip("_") or "input"


def get_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        Path("C:/Windows/Fonts/arial.ttf"),
        Path("C:/Windows/Fonts/segoeui.ttf"),
    ]
    for candidate in candidates:
        if candidate.exists():
            return ImageFont.truetype(str(candidate), size)
    return ImageFont.load_default()


def load_mobile_sam(checkpoint: Path, device: str):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from mobile_sam import SamPredictor, sam_model_registry

    model = sam_model_registry["vit_t"](checkpoint=str(checkpoint))
    model.to(device=device)
    model.eval()
    return SamPredictor(model)


def load_external_yolo(model_path: str | None):
    if not model_path:
        return None
    from ultralytics import YOLO

    return YOLO(model_path, task="segment")


def load_hisam_predictor(root: str | None, checkpoint: str | None, model_type: str, device: str):
    if not root or not checkpoint:
        return None

    hisam_root = Path(root).resolve()
    if str(hisam_root) not in sys.path:
        sys.path.insert(0, str(hisam_root))

    from hi_sam.modeling.build import model_registry
    from hi_sam.modeling.predictor import SamPredictor as HiSamPredictor

    args = SimpleNamespace(
        checkpoint=str(Path(checkpoint).resolve()),
        model_type=model_type,
        device=device,
        hier_det=False,
        input_size=[1024, 1024],
        patch_mode=False,
        attn_layers=1,
        prompt_len=12,
    )

    cwd = Path.cwd()
    try:
        # Hi-SAM resolves the frozen SAM backbone from ./pretrained_checkpoint.
        import os

        os.chdir(hisam_root)
        model = model_registry[model_type](args)
    finally:
        os.chdir(cwd)

    model.eval()
    model.to(device)
    return HiSamPredictor(model)


def normalize_hisam_mask(mask: np.ndarray, threshold: float = 0.0) -> np.ndarray:
    array = np.asarray(mask)
    if array.ndim == 3:
        array = array[0]
    if array.dtype == np.bool_:
        return array.astype(np.uint8) * 255
    if np.issubdtype(array.dtype, np.floating):
        return (array > threshold).astype(np.uint8) * 255
    return (array > 0).astype(np.uint8) * 255


def restrict_mask_to_box(mask: np.ndarray, box_xywh: tuple[int, int, int, int], pad: int = 0) -> np.ndarray:
    h, w = mask.shape[:2]
    x, y, bw, bh = box_xywh
    x1, y1, x2, y2 = clamp_box_xyxy((x, y, x + bw, y + bh), w, h, pad=pad)
    restricted = np.zeros_like(mask, dtype=np.uint8)
    restricted[y1:y2, x1:x2] = normalize_hisam_mask(mask[y1:y2, x1:x2])
    return restricted


def patchify_sliding(image: np.ndarray, patch_size: int, stride: int):
    h, w = image.shape[:2]
    patch_list: list[np.ndarray] = []
    h_slices: list[slice] = []
    w_slices: list[slice] = []
    for y in range(0, h, stride):
        y1 = y
        y2 = y + patch_size
        if y2 > h:
            y1 = max(h - patch_size, 0)
            y2 = h
        for x in range(0, w, stride):
            x1 = x
            x2 = x + patch_size
            if x2 > w:
                x1 = max(w - patch_size, 0)
                x2 = w
            h_slice = slice(y1, y2)
            w_slice = slice(x1, x2)
            h_slices.append(h_slice)
            w_slices.append(w_slice)
            patch_list.append(image[h_slice, w_slice])
    return patch_list, h_slices, w_slices


def run_hisam_page_mask(
    predictor,
    page_bgr: np.ndarray,
    *,
    patch_mode: bool,
    patch_size: int,
    stride: int,
) -> np.ndarray:
    page_rgb = cv2.cvtColor(page_bgr, cv2.COLOR_BGR2RGB)
    if not patch_mode:
        predictor.set_image(page_rgb)
        _, hr_mask, _, _ = predictor.predict(multimask_output=False, return_logits=True)
        return normalize_hisam_mask(hr_mask)

    h, w = page_rgb.shape[:2]
    logits = np.zeros((h, w), dtype=np.float32)
    patches, h_slices, w_slices = patchify_sliding(page_rgb, patch_size, stride)
    for patch, h_slice, w_slice in zip(patches, h_slices, w_slices):
        predictor.set_image(patch)
        _, hr_mask, _, _ = predictor.predict(multimask_output=False, return_logits=True)
        local = np.asarray(hr_mask[0] if np.asarray(hr_mask).ndim == 3 else hr_mask, dtype=np.float32)
        logits[h_slice, w_slice] += local[: h_slice.stop - h_slice.start, : w_slice.stop - w_slice.start]
    return normalize_hisam_mask(logits, threshold=predictor.model.mask_threshold)


def union_yolo_masks(page_shape: tuple[int, int], char_dets: list[dict]) -> np.ndarray:
    h, w = page_shape
    union = np.zeros((h, w), dtype=np.uint8)
    for det in char_dets:
        mask = det.get("yolo_mask")
        if mask is not None:
            union = cv2.bitwise_or(union, mask)
            continue
        x, y, bw, bh = [int(round(det[k])) for k in ("x", "y", "w", "h")]
        x1 = max(0, min(x, w))
        y1 = max(0, min(y, h))
        x2 = max(0, min(x + bw, w))
        y2 = max(0, min(y + bh, h))
        if x2 > x1 and y2 > y1:
            union[y1:y2, x1:x2] = 255
    return union


def detect_chars_in_bubble(
    detector: YoloTextDetector,
    page_bgr: np.ndarray,
    bubble: TxtBubble,
    conf: float,
    iou: float,
) -> list[dict]:
    bubble_dict = {
        "x": int(round(bubble.x)),
        "y": int(round(bubble.y)),
        "w": int(round(bubble.w)),
        "h": int(round(bubble.h)),
        "confidence": float(bubble.confidence),
    }
    return detector._segment_chars_in_bubble(page_bgr, bubble_dict, conf=conf, iou=iou)


def clamp_box_xyxy(box: Iterable[float], width: int, height: int, pad: int = 0) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    return (
        max(0, min(width - 1, x1 - pad)),
        max(0, min(height - 1, y1 - pad)),
        max(1, min(width, x2 + pad)),
        max(1, min(height, y2 + pad)),
    )


def carve_letter_counters(mask: np.ndarray, crop_bgr: np.ndarray, box_xyxy: tuple[int, int, int, int]) -> np.ndarray:
    if not np.any(mask):
        return mask

    h, w = mask.shape
    x1, y1, x2, y2 = clamp_box_xyxy(box_xyxy, w, h, pad=3)
    if x2 <= x1 or y2 <= y1:
        return mask

    roi = crop_bgr[y1:y2, x1:x2]
    roi_mask = mask[y1:y2, x1:x2]
    if roi.size == 0 or np.count_nonzero(roi_mask) < 12:
        return mask

    lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB).reshape((-1, 3)).astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5)
    try:
        _, labels, _ = cv2.kmeans(lab, 2, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
    except cv2.error:
        return mask

    labels_2d = labels.reshape(roi.shape[:2])
    border = np.concatenate(
        [
            labels_2d[0, :],
            labels_2d[-1, :],
            labels_2d[:, 0],
            labels_2d[:, -1],
        ]
    )
    bg_label = int(np.bincount(border.astype(np.int32), minlength=2).argmax())
    text_like = (labels_2d != bg_label).astype(np.uint8) * 255

    refined_roi = cv2.bitwise_and(roi_mask, text_like)
    if np.count_nonzero(refined_roi) < max(8, int(np.count_nonzero(roi_mask) * 0.08)):
        return mask

    refined = mask.copy()
    refined[y1:y2, x1:x2] = refined_roi
    return refined


def collect_allowed_components(
    mask: np.ndarray,
    text_seed: np.ndarray | None = None,
    *,
    reject_border: bool = False,
    max_distance_px: int | None = None,
    max_aspect_ratio: float | None = None,
    min_area: int = 1,
) -> np.ndarray:
    binary = (mask > 0).astype(np.uint8)
    if not np.any(binary):
        return np.zeros_like(mask, dtype=np.uint8)

    seed_near = None
    if text_seed is not None and max_distance_px is not None:
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (max_distance_px * 2 + 1, max_distance_px * 2 + 1),
        )
        seed_near = cv2.dilate((text_seed > 0).astype(np.uint8), kernel, iterations=1) > 0

    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    filtered = np.zeros_like(binary)
    h, w = binary.shape
    for idx in range(1, count):
        x, y, bw, bh, area = stats[idx]
        if area < min_area:
            continue
        if reject_border and (x <= 0 or y <= 0 or x + bw >= w or y + bh >= h):
            continue
        if max_aspect_ratio is not None:
            aspect = max(bw / max(1, bh), bh / max(1, bw))
            if aspect > max_aspect_ratio:
                continue
        component = labels == idx
        if seed_near is not None and not np.any(component & seed_near):
            continue
        filtered[component] = 1
    return (filtered * 255).astype(np.uint8)


def _dominant_lab_color(image_bgr: np.ndarray, sample_mask: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    pixels = lab[sample_mask > 0]
    if pixels.size == 0:
        return np.array([128.0, 128.0, 128.0], dtype=np.float32)
    return np.median(pixels.astype(np.float32), axis=0)


def split_style_ring(
    image_bgr: np.ndarray,
    text_mask: np.ndarray,
    bubble_mask: np.ndarray,
    *,
    stroke_radius: int = 3,
    glow_radius: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    if not np.any(text_mask) or not np.any(bubble_mask):
        empty = np.zeros(text_mask.shape, dtype=np.uint8)
        return empty, empty.copy()

    text_binary = (text_mask > 0).astype(np.uint8)
    bubble_binary = (bubble_mask > 0).astype(np.uint8)
    stroke_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (stroke_radius * 2 + 1, stroke_radius * 2 + 1))
    glow_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (glow_radius * 2 + 1, glow_radius * 2 + 1))
    stroke_ring = cv2.dilate(text_binary, stroke_kernel, iterations=1)
    glow_ring = cv2.dilate(text_binary, glow_kernel, iterations=1)

    near_ring = ((stroke_ring > 0) & (text_binary == 0) & (bubble_binary > 0)).astype(np.uint8) * 255
    far_ring = ((glow_ring > 0) & (stroke_ring == 0) & (bubble_binary > 0)).astype(np.uint8) * 255

    bg_sample = ((bubble_binary > 0) & (glow_ring == 0)).astype(np.uint8) * 255
    bg_lab = _dominant_lab_color(image_bgr, bg_sample)
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    dist_from_bg = np.linalg.norm(lab - bg_lab.reshape(1, 1, 3), axis=2)
    candidate = (dist_from_bg > 18).astype(np.uint8) * 255

    stroke_mask = cv2.bitwise_and(candidate, near_ring)
    glow_mask = cv2.bitwise_and(candidate, far_ring)
    stroke_mask = collect_allowed_components(stroke_mask, text_mask, reject_border=True, max_distance_px=stroke_radius + 1, max_aspect_ratio=18, min_area=2)
    glow_mask = collect_allowed_components(glow_mask, text_mask, reject_border=True, max_distance_px=glow_radius + 1, max_aspect_ratio=24, min_area=3)
    return stroke_mask, glow_mask


def recover_small_punctuation(
    image_bgr: np.ndarray,
    text_mask: np.ndarray,
    bubble_mask: np.ndarray,
    *,
    search_radius: int = 10,
    max_component_area: int = 90,
) -> np.ndarray:
    if not np.any(text_mask) or not np.any(bubble_mask):
        return np.zeros(text_mask.shape, dtype=np.uint8)

    text_binary = (text_mask > 0).astype(np.uint8)
    bubble_binary = (bubble_mask > 0).astype(np.uint8)
    near_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (search_radius * 2 + 1, search_radius * 2 + 1))
    near_text = cv2.dilate(text_binary, near_kernel, iterations=1)
    search_mask = ((near_text > 0) & (text_binary == 0) & (bubble_binary > 0)).astype(np.uint8)

    text_lab = _dominant_lab_color(image_bgr, text_mask)
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    dist_from_text = np.linalg.norm(lab - text_lab.reshape(1, 1, 3), axis=2)
    candidates = ((dist_from_text < 36) & (search_mask > 0)).astype(np.uint8)

    count, labels, stats, _ = cv2.connectedComponentsWithStats(candidates, connectivity=8)
    punctuation = np.zeros_like(candidates)
    h, w = candidates.shape
    for idx in range(1, count):
        x, y, bw, bh, area = stats[idx]
        if area < 1 or area > max_component_area:
            continue
        if x <= 0 or y <= 0 or x + bw >= w or y + bh >= h:
            continue
        if max(bw, bh) > 18:
            continue
        punctuation[labels == idx] = 1
    return (punctuation * 255).astype(np.uint8)


def run_sam_for_chars(
    predictor,
    bubble_crop_bgr: np.ndarray,
    bubble_origin: tuple[int, int],
    char_dets: list[dict],
    device: str,
) -> np.ndarray:
    crop_h, crop_w = bubble_crop_bgr.shape[:2]
    sam_union = np.zeros((crop_h, crop_w), dtype=np.uint8)
    boxes = []
    ox, oy = bubble_origin
    for det in char_dets:
        x1 = float(det["x"] - ox)
        y1 = float(det["y"] - oy)
        x2 = x1 + float(det["w"])
        y2 = y1 + float(det["h"])
        cx1, cy1, cx2, cy2 = clamp_box_xyxy((x1, y1, x2, y2), crop_w, crop_h, pad=1)
        if cx2 > cx1 and cy2 > cy1:
            boxes.append((cx1, cy1, cx2, cy2))

    if not boxes:
        return sam_union

    crop_rgb = cv2.cvtColor(bubble_crop_bgr, cv2.COLOR_BGR2RGB)
    predictor.set_image(crop_rgb)

    with torch.inference_mode():
        box_tensor = torch.tensor(boxes, dtype=torch.float32, device=device)
        transformed = predictor.transform.apply_boxes_torch(box_tensor, crop_rgb.shape[:2])
        masks, _, _ = predictor.predict_torch(
            point_coords=None,
            point_labels=None,
            boxes=transformed,
            multimask_output=False,
        )

    for mask_tensor, box in zip(masks[:, 0], boxes):
        raw = (mask_tensor.detach().cpu().numpy().astype(np.uint8) * 255)
        carved = carve_letter_counters(raw, bubble_crop_bgr, box)
        sam_union = cv2.bitwise_or(sam_union, carved)
    return sam_union


def run_sam_for_bubble(
    predictor,
    page_bgr: np.ndarray,
    bubble: TxtBubble,
    device: str,
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    page_h, page_w = page_bgr.shape[:2]
    margin = max(24, int(round(max(bubble.w, bubble.h) * 0.14)))
    x1, y1, x2, y2 = clamp_box_xyxy(
        (bubble.x, bubble.y, bubble.x + bubble.w, bubble.y + bubble.h),
        page_w,
        page_h,
        pad=margin,
    )
    crop_bgr = page_bgr[y1:y2, x1:x2]
    crop_h, crop_w = crop_bgr.shape[:2]
    if crop_h <= 1 or crop_w <= 1:
        return np.zeros((page_h, page_w), dtype=np.uint8), (x1, y1, x2, y2)

    bx1 = float(bubble.x - x1)
    by1 = float(bubble.y - y1)
    bx2 = float(bubble.x + bubble.w - x1)
    by2 = float(bubble.y + bubble.h - y1)
    local_box = np.array(clamp_box_xyxy((bx1, by1, bx2, by2), crop_w, crop_h, pad=0), dtype=np.float32)
    cx = float((local_box[0] + local_box[2]) / 2.0)
    cy = float((local_box[1] + local_box[3]) / 2.0)
    bw = max(1.0, float(local_box[2] - local_box[0]))
    bh = max(1.0, float(local_box[3] - local_box[1]))
    point_coords = np.array(
        [
            [cx, cy],
            [cx - bw * 0.22, cy],
            [cx + bw * 0.22, cy],
            [cx, cy - bh * 0.22],
            [cx, cy + bh * 0.22],
            [max(2.0, local_box[0] * 0.45), cy],
            [min(crop_w - 3.0, local_box[2] + (crop_w - local_box[2]) * 0.55), cy],
            [cx, max(2.0, local_box[1] * 0.45)],
            [cx, min(crop_h - 3.0, local_box[3] + (crop_h - local_box[3]) * 0.55)],
        ],
        dtype=np.float32,
    )
    point_labels = np.array([1, 1, 1, 1, 1, 0, 0, 0, 0], dtype=np.int32)

    crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    predictor.set_image(crop_rgb)
    with torch.inference_mode():
        masks, scores, _ = predictor.predict(
            point_coords=point_coords,
            point_labels=point_labels,
            box=local_box,
            multimask_output=True,
        )

    local_bbox_area = max(1.0, float((local_box[2] - local_box[0]) * (local_box[3] - local_box[1])))
    best_mask = None
    best_score = -1e9
    for raw_mask, raw_score in zip(masks, scores):
        mask = raw_mask.astype(np.uint8) * 255
        inside = mask[int(local_box[1]) : int(local_box[3]), int(local_box[0]) : int(local_box[2])]
        inside_ratio = float(np.count_nonzero(inside)) / local_bbox_area
        total_area = max(1.0, float(np.count_nonzero(mask)))
        outside_ratio = max(0.0, total_area - float(np.count_nonzero(inside))) / total_area
        score = float(raw_score) + inside_ratio * 0.15 - outside_ratio * 0.25
        if score > best_score:
            best_score = score
            best_mask = mask

    if best_mask is None:
        best_mask = np.zeros((crop_h, crop_w), dtype=np.uint8)
        bx1i, by1i, bx2i, by2i = [int(v) for v in local_box]
        best_mask[by1i:by2i, bx1i:bx2i] = 255

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    best_mask = cv2.morphologyEx(best_mask, cv2.MORPH_OPEN, kernel, iterations=1)
    best_mask = collect_allowed_components(best_mask, None, reject_border=True, max_aspect_ratio=12, min_area=64)
    if not np.any(best_mask):
        bx1i, by1i, bx2i, by2i = [int(v) for v in local_box]
        best_mask[by1i:by2i, bx1i:bx2i] = 255

    full = np.zeros((page_h, page_w), dtype=np.uint8)
    full[y1:y2, x1:x2] = best_mask
    return full, (x1, y1, x2, y2)


def run_external_yolo_for_bubble(
    model,
    page_bgr: np.ndarray,
    bubble: TxtBubble,
    *,
    device: str,
    conf: float,
    iou: float,
    imgsz: int,
    bubble_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, int]:
    page_h, page_w = page_bgr.shape[:2]
    x1, y1, x2, y2 = clamp_box_xyxy(
        (bubble.x, bubble.y, bubble.x + bubble.w, bubble.y + bubble.h),
        page_w,
        page_h,
        pad=8,
    )
    crop_bgr = page_bgr[y1:y2, x1:x2]
    if crop_bgr.size == 0:
        return np.zeros((page_h, page_w), dtype=np.uint8), 0

    results = model.predict(
        crop_bgr,
        conf=conf,
        iou=iou,
        imgsz=imgsz,
        retina_masks=True,
        verbose=False,
        device=device,
    )
    local = np.zeros(crop_bgr.shape[:2], dtype=np.uint8)
    det_count = 0
    for result in results:
        if result.masks is None or result.boxes is None:
            continue
        classes = result.boxes.cls.cpu().numpy() if result.boxes.cls is not None else np.zeros(len(result.masks.data))
        for idx, raw_mask in enumerate(result.masks.data):
            if int(classes[idx]) != 0:
                continue
            mask = raw_mask.cpu().numpy()
            if mask.shape != local.shape:
                mask = cv2.resize(mask, (local.shape[1], local.shape[0]))
            binary = (mask > 0.5).astype(np.uint8) * 255
            local = cv2.bitwise_or(local, binary)
            det_count += 1

    local = collect_allowed_components(local, None, reject_border=False, max_aspect_ratio=30, min_area=2)
    full = np.zeros((page_h, page_w), dtype=np.uint8)
    full[y1:y2, x1:x2] = local
    if bubble_mask is not None and np.any(bubble_mask):
        full = cv2.bitwise_and(full, bubble_mask)
    return full, det_count


def mask_rgba(mask: np.ndarray, color: tuple[int, int, int, int]) -> Image.Image:
    rgba = np.zeros((mask.shape[0], mask.shape[1], 4), dtype=np.uint8)
    rgba[mask > 0] = color
    return Image.fromarray(rgba, "RGBA")


def draw_card(
    page_bgr: np.ndarray,
    bubble: TxtBubble,
    mask: np.ndarray,
    label: str,
    color: tuple[int, int, int, int],
) -> Image.Image:
    h, w = page_bgr.shape[:2]
    x1, y1, x2, y2 = clamp_box_xyxy((bubble.x, bubble.y, bubble.x + bubble.w, bubble.y + bubble.h), w, h, pad=24)
    roi_bgr = page_bgr[y1:y2, x1:x2]
    roi_rgb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2RGB)
    base = Image.fromarray(roi_rgb).convert("RGBA")
    base.alpha_composite(mask_rgba(mask[y1:y2, x1:x2], color))

    draw = ImageDraw.Draw(base)
    font = get_font(max(14, int(min(base.size) * 0.06)))
    bx1 = int(round(bubble.x - x1))
    by1 = int(round(bubble.y - y1))
    bx2 = int(round(bubble.x + bubble.w - x1))
    by2 = int(round(bubble.y + bubble.h - y1))
    draw.rectangle((bx1, by1, bx2, by2), outline=(255, 80, 60, 255), width=2)
    text = f"{label}  id {bubble.id}  {bubble.class_name}"
    text_box = draw.textbbox((0, 0), text, font=font)
    tw = text_box[2] - text_box[0]
    th = text_box[3] - text_box[1]
    draw.rounded_rectangle((8, 8, 20 + tw, 18 + th), radius=6, fill=(0, 0, 0, 175))
    draw.text((14, 12), text, fill=(255, 255, 255, 255), font=font)
    return base.convert("RGB")


def draw_layer_card(
    page_bgr: np.ndarray,
    bubble: TxtBubble,
    layers: dict[str, np.ndarray],
    label: str,
) -> Image.Image:
    h, w = page_bgr.shape[:2]
    x1, y1, x2, y2 = clamp_box_xyxy((bubble.x, bubble.y, bubble.x + bubble.w, bubble.y + bubble.h), w, h, pad=24)
    roi_bgr = page_bgr[y1:y2, x1:x2]
    roi_rgb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2RGB)
    base = Image.fromarray(roi_rgb).convert("RGBA")

    for name, color in (
        ("glow", (170, 80, 255, 82)),
        ("stroke", (255, 120, 30, 100)),
        ("punctuation", (40, 255, 120, 130)),
        ("text", (255, 225, 35, 105)),
    ):
        if name in layers:
            base.alpha_composite(mask_rgba(layers[name][y1:y2, x1:x2], color))

    draw = ImageDraw.Draw(base)
    font = get_font(max(14, int(min(base.size) * 0.055)))
    bx1 = int(round(bubble.x - x1))
    by1 = int(round(bubble.y - y1))
    bx2 = int(round(bubble.x + bubble.w - x1))
    by2 = int(round(bubble.y + bubble.h - y1))
    draw.rectangle((bx1, by1, bx2, by2), outline=(255, 80, 60, 255), width=2)
    text = f"{label}  id {bubble.id}  {bubble.class_name}"
    text_box = draw.textbbox((0, 0), text, font=font)
    tw = text_box[2] - text_box[0]
    th = text_box[3] - text_box[1]
    draw.rounded_rectangle((8, 8, 20 + tw, 18 + th), radius=6, fill=(0, 0, 0, 175))
    draw.text((14, 12), text, fill=(255, 255, 255, 255), font=font)
    return base.convert("RGB")


def make_pair_sheet(
    page_bgr: np.ndarray,
    rows: list[tuple[TxtBubble, np.ndarray, np.ndarray, BubbleSegmentationPreview]],
    limit: int,
) -> Image.Image:
    selected = rows[:limit]
    if not selected:
        return Image.new("RGB", (980, 220), (24, 24, 28))

    row_images: list[Image.Image] = []
    for bubble, yolo_mask, sam_mask, preview in selected:
        left = draw_card(page_bgr, bubble, yolo_mask, "current YOLO-seg", (20, 210, 255, 92))
        right = draw_card(page_bgr, bubble, sam_mask, "MobileSAM", (255, 220, 30, 96))
        target_h = 320
        cards = []
        for card in (left, right):
            scale = target_h / max(1, card.height)
            cards.append(card.resize((max(180, int(card.width * scale)), target_h), Image.Resampling.LANCZOS))

        gap = 16
        info_w = 220
        row_w = cards[0].width + cards[1].width + gap * 3 + info_w
        row = Image.new("RGB", (row_w, target_h), (30, 30, 34))
        row.paste(cards[0], (gap, 0))
        row.paste(cards[1], (gap * 2 + cards[0].width, 0))
        draw = ImageDraw.Draw(row)
        font = get_font(18)
        small = get_font(15)
        ix = gap * 3 + cards[0].width + cards[1].width
        draw.text((ix, 18), f"id {preview.bubble_id}", fill=(245, 245, 245), font=font)
        draw.text((ix, 52), f"chars: {preview.char_count}", fill=(210, 210, 210), font=small)
        draw.text((ix, 78), f"YOLO area: {preview.yolo_area}", fill=(180, 235, 255), font=small)
        draw.text((ix, 104), f"SAM area: {preview.sam_area}", fill=(255, 230, 145), font=small)
        draw.text((ix, 130), f"SAM/YOLO: {preview.sam_kept_ratio:.2f}", fill=(220, 220, 220), font=small)
        row_images.append(row)

    gap = 18
    title_h = 58
    sheet_w = max(row.width for row in row_images) + gap * 2
    sheet_h = title_h + gap + sum(row.height + gap for row in row_images)
    sheet = Image.new("RGB", (sheet_w, sheet_h), (24, 24, 28))
    draw = ImageDraw.Draw(sheet)
    draw.text((gap, 14), "Text segmentation comparison: current model vs MobileSAM", fill=(245, 245, 245), font=get_font(26))
    y = title_h + gap
    for row in row_images:
        sheet.paste(row, (gap, y))
        y += row.height + gap
    return sheet


def make_layer_sheet(
    page_bgr: np.ndarray,
    rows: list[tuple[TxtBubble, np.ndarray, np.ndarray, dict[str, np.ndarray], BubbleSegmentationPreview]],
    limit: int,
) -> Image.Image:
    selected = rows[:limit]
    if not selected:
        return Image.new("RGB", (1180, 220), (24, 24, 28))

    row_images: list[Image.Image] = []
    for bubble, yolo_mask, sam_mask, layers, preview in selected:
        cards = [
            draw_card(page_bgr, bubble, yolo_mask, "current YOLO-seg", (20, 210, 255, 92)),
            draw_card(page_bgr, bubble, sam_mask, "SAM text in bubble", (255, 220, 30, 96)),
            draw_layer_card(page_bgr, bubble, layers, "SAM text+style"),
        ]
        target_h = 300
        resized = []
        for card in cards:
            scale = target_h / max(1, card.height)
            resized.append(card.resize((max(170, int(card.width * scale)), target_h), Image.Resampling.LANCZOS))

        gap = 14
        info_w = 245
        row_w = sum(card.width for card in resized) + gap * (len(resized) + 1) + info_w
        row = Image.new("RGB", (row_w, target_h), (30, 30, 34))
        x = gap
        for card in resized:
            row.paste(card, (x, 0))
            x += card.width + gap
        draw = ImageDraw.Draw(row)
        font = get_font(18)
        small = get_font(14)
        draw.text((x, 16), f"id {preview.bubble_id}", fill=(245, 245, 245), font=font)
        draw.text((x, 48), f"chars: {preview.char_count}", fill=(210, 210, 210), font=small)
        draw.text((x, 72), f"bubble: {preview.bubble_area}", fill=(185, 185, 185), font=small)
        draw.text((x, 96), f"text: {preview.sam_area}", fill=(255, 230, 145), font=small)
        draw.text((x, 120), f"stroke: {preview.stroke_area}", fill=(255, 170, 110), font=small)
        draw.text((x, 144), f"glow: {preview.glow_area}", fill=(215, 170, 255), font=small)
        draw.text((x, 168), f"punct: {preview.punctuation_area}", fill=(145, 255, 180), font=small)
        draw.text((x, 192), f"combined: {preview.combined_area}", fill=(230, 230, 230), font=small)
        row_images.append(row)

    gap = 18
    title_h = 62
    sheet_w = max(row.width for row in row_images) + gap * 2
    sheet_h = title_h + gap + sum(row.height + gap for row in row_images)
    sheet = Image.new("RGB", (sheet_w, sheet_h), (24, 24, 28))
    draw = ImageDraw.Draw(sheet)
    draw.text((gap, 14), "Bubble-gated SAM text/style experiment", fill=(245, 245, 245), font=get_font(26))
    draw.text((gap, 42), "yellow=text, orange=stroke, purple=glow, green=punctuation", fill=(190, 190, 190), font=get_font(14))
    y = title_h + gap
    for row in row_images:
        sheet.paste(row, (gap, y))
        y += row.height + gap
    return sheet


def make_hf_yolo_sheet(
    page_bgr: np.ndarray,
    rows: list[tuple[TxtBubble, np.ndarray, np.ndarray, np.ndarray, BubbleSegmentationPreview]],
    limit: int,
) -> Image.Image:
    selected = rows[:limit]
    if not selected:
        return Image.new("RGB", (1180, 220), (24, 24, 28))

    row_images: list[Image.Image] = []
    for bubble, yolo_mask, sam_mask, hf_mask, preview in selected:
        cards = [
            draw_card(page_bgr, bubble, yolo_mask, "current YOLO-seg", (20, 210, 255, 92)),
            draw_card(page_bgr, bubble, sam_mask, "MobileSAM", (255, 220, 30, 96)),
            draw_card(page_bgr, bubble, hf_mask, "HF comic-text-seg", (255, 80, 180, 100)),
        ]
        target_h = 300
        resized = []
        for card in cards:
            scale = target_h / max(1, card.height)
            resized.append(card.resize((max(170, int(card.width * scale)), target_h), Image.Resampling.LANCZOS))

        gap = 14
        info_w = 245
        row_w = sum(card.width for card in resized) + gap * (len(resized) + 1) + info_w
        row = Image.new("RGB", (row_w, target_h), (30, 30, 34))
        x = gap
        for card in resized:
            row.paste(card, (x, 0))
            x += card.width + gap
        draw = ImageDraw.Draw(row)
        font = get_font(18)
        small = get_font(14)
        draw.text((x, 16), f"id {preview.bubble_id}", fill=(245, 245, 245), font=font)
        draw.text((x, 48), f"chars: {preview.char_count}", fill=(210, 210, 210), font=small)
        draw.text((x, 72), f"current area: {preview.yolo_area}", fill=(180, 235, 255), font=small)
        draw.text((x, 96), f"SAM area: {preview.sam_area}", fill=(255, 230, 145), font=small)
        draw.text((x, 120), f"HF area: {preview.hf_area}", fill=(255, 170, 220), font=small)
        draw.text((x, 144), f"HF dets: {preview.hf_count}", fill=(220, 220, 220), font=small)
        row_images.append(row)

    gap = 18
    title_h = 58
    sheet_w = max(row.width for row in row_images) + gap * 2
    sheet_h = title_h + gap + sum(row.height + gap for row in row_images)
    sheet = Image.new("RGB", (sheet_w, sheet_h), (24, 24, 28))
    draw = ImageDraw.Draw(sheet)
    draw.text((gap, 14), "Text segmentation comparison: current vs MobileSAM vs HF YOLOv8m", fill=(245, 245, 245), font=get_font(26))
    y = title_h + gap
    for row in row_images:
        sheet.paste(row, (gap, y))
        y += row.height + gap
    return sheet


def make_hisam_sheet(
    page_bgr: np.ndarray,
    rows: list[tuple[TxtBubble, np.ndarray, np.ndarray, np.ndarray, BubbleSegmentationPreview]],
    limit: int,
) -> Image.Image:
    selected = rows[:limit]
    if not selected:
        return Image.new("RGB", (1180, 220), (24, 24, 28))

    row_images: list[Image.Image] = []
    for bubble, yolo_mask, sam_mask, hisam_mask, preview in selected:
        cards = [
            draw_card(page_bgr, bubble, yolo_mask, "current YOLO-seg", (20, 210, 255, 92)),
            draw_card(page_bgr, bubble, sam_mask, "MobileSAM", (255, 220, 30, 96)),
            draw_card(page_bgr, bubble, hisam_mask, "Hi-SAM/SAM-TS", (255, 80, 180, 105)),
        ]
        target_h = 300
        resized = []
        for card in cards:
            scale = target_h / max(1, card.height)
            resized.append(card.resize((max(170, int(card.width * scale)), target_h), Image.Resampling.LANCZOS))

        gap = 14
        info_w = 245
        row_w = sum(card.width for card in resized) + gap * (len(resized) + 1) + info_w
        row = Image.new("RGB", (row_w, target_h), (30, 30, 34))
        x = gap
        for card in resized:
            row.paste(card, (x, 0))
            x += card.width + gap
        draw = ImageDraw.Draw(row)
        font = get_font(18)
        small = get_font(14)
        draw.text((x, 16), f"id {preview.bubble_id}", fill=(245, 245, 245), font=font)
        draw.text((x, 48), f"chars: {preview.char_count}", fill=(210, 210, 210), font=small)
        draw.text((x, 72), f"current area: {preview.yolo_area}", fill=(180, 235, 255), font=small)
        draw.text((x, 96), f"MobileSAM area: {preview.sam_area}", fill=(255, 230, 145), font=small)
        draw.text((x, 120), f"Hi-SAM area: {preview.hisam_area}", fill=(255, 170, 220), font=small)
        row_images.append(row)

    gap = 18
    title_h = 58
    sheet_w = max(row.width for row in row_images) + gap * 2
    sheet_h = title_h + gap + sum(row.height + gap for row in row_images)
    sheet = Image.new("RGB", (sheet_w, sheet_h), (24, 24, 28))
    draw = ImageDraw.Draw(sheet)
    draw.text((gap, 14), "Text segmentation comparison: current vs MobileSAM vs Hi-SAM/SAM-TS", fill=(245, 245, 245), font=get_font(26))
    y = title_h + gap
    for row in row_images:
        sheet.paste(row, (gap, y))
        y += row.height + gap
    return sheet


def process_page(
    psd_path: Path,
    txt_path: Path,
    output_dir: Path,
    detector: YoloTextDetector,
    predictor,
    external_yolo,
    hisam_predictor,
    args: argparse.Namespace,
) -> dict:
    originals_dir = output_dir / "originals"
    originals_dir.mkdir(parents=True, exist_ok=True)
    original_png_path = originals_dir / f"{psd_path.stem}_bottom_layer.png"
    page_bgr = export_bottom_layer(psd_path, original_png_path)
    page_h, page_w = page_bgr.shape[:2]
    bubbles = parse_txt_metadata(txt_path)

    rows: list[tuple[TxtBubble, np.ndarray, np.ndarray, BubbleSegmentationPreview]] = []
    layer_rows: list[tuple[TxtBubble, np.ndarray, np.ndarray, dict[str, np.ndarray], BubbleSegmentationPreview]] = []
    hf_rows: list[tuple[TxtBubble, np.ndarray, np.ndarray, np.ndarray, BubbleSegmentationPreview]] = []
    hisam_rows: list[tuple[TxtBubble, np.ndarray, np.ndarray, np.ndarray, BubbleSegmentationPreview]] = []
    hisam_page_mask = None
    if hisam_predictor is not None:
        hisam_page_mask = run_hisam_page_mask(
            hisam_predictor,
            page_bgr,
            patch_mode=args.hisam_patch_mode,
            patch_size=args.hisam_patch_size,
            stride=args.hisam_stride,
        )
    for bubble in bubbles:
        char_dets = detect_chars_in_bubble(detector, page_bgr, bubble, args.conf, args.iou)
        yolo_mask = union_yolo_masks((page_h, page_w), char_dets)

        bubble_mask = None
        bubble_roi = None
        if args.style_layers:
            bubble_mask, bubble_roi = run_sam_for_bubble(predictor, page_bgr, bubble, args.device)

        if bubble_roi is None:
            x1, y1, x2, y2 = clamp_box_xyxy((bubble.x, bubble.y, bubble.x + bubble.w, bubble.y + bubble.h), page_w, page_h, pad=8)
        else:
            x1, y1, x2, y2 = bubble_roi
        crop_bgr = page_bgr[y1:y2, x1:x2]
        sam_local = run_sam_for_chars(predictor, crop_bgr, (x1, y1), char_dets, args.device)
        if bubble_mask is not None:
            bubble_local = bubble_mask[y1:y2, x1:x2]
            sam_local = cv2.bitwise_and(sam_local, bubble_local)
            yolo_local = yolo_mask[y1:y2, x1:x2]
            sam_local = collect_allowed_components(
                sam_local,
                yolo_local if np.any(yolo_local) else None,
                reject_border=True,
                max_distance_px=10,
                max_aspect_ratio=18,
                min_area=2,
            )
        sam_mask = np.zeros((page_h, page_w), dtype=np.uint8)
        sam_mask[y1:y2, x1:x2] = sam_local

        yolo_area = int(np.count_nonzero(yolo_mask))
        sam_area = int(np.count_nonzero(sam_mask))
        preview = BubbleSegmentationPreview(
            page=psd_path.name,
            bubble_id=bubble.id,
            class_name=bubble.class_name,
            bbox=(int(bubble.x), int(bubble.y), int(bubble.w), int(bubble.h)),
            char_count=len(char_dets),
            yolo_area=yolo_area,
            sam_area=sam_area,
            sam_kept_ratio=float(sam_area / yolo_area) if yolo_area else 0.0,
        )
        if args.style_layers and bubble_mask is not None:
            bubble_local = bubble_mask[y1:y2, x1:x2]
            stroke_local, glow_local = split_style_ring(crop_bgr, sam_local, bubble_local)
            punctuation_local = recover_small_punctuation(crop_bgr, sam_local, bubble_local)

            stroke_mask = np.zeros((page_h, page_w), dtype=np.uint8)
            glow_mask = np.zeros((page_h, page_w), dtype=np.uint8)
            punctuation_mask = np.zeros((page_h, page_w), dtype=np.uint8)
            stroke_mask[y1:y2, x1:x2] = stroke_local
            glow_mask[y1:y2, x1:x2] = glow_local
            punctuation_mask[y1:y2, x1:x2] = punctuation_local
            combined_mask = cv2.bitwise_or(sam_mask, stroke_mask)
            combined_mask = cv2.bitwise_or(combined_mask, glow_mask)
            combined_mask = cv2.bitwise_or(combined_mask, punctuation_mask)
            combined_mask = cv2.bitwise_and(combined_mask, bubble_mask)

            preview.bubble_area = int(np.count_nonzero(bubble_mask))
            preview.stroke_area = int(np.count_nonzero(stroke_mask))
            preview.glow_area = int(np.count_nonzero(glow_mask))
            preview.punctuation_area = int(np.count_nonzero(punctuation_mask))
            preview.combined_area = int(np.count_nonzero(combined_mask))
            layer_rows.append(
                (
                    bubble,
                    yolo_mask,
                    sam_mask,
                    {
                        "bubble": bubble_mask,
                        "text": sam_mask,
                        "stroke": stroke_mask,
                        "glow": glow_mask,
                        "punctuation": punctuation_mask,
                        "combined": combined_mask,
                    },
                    preview,
                )
            )
        if external_yolo is not None:
            hf_mask, hf_count = run_external_yolo_for_bubble(
                external_yolo,
                page_bgr,
                bubble,
                device=args.device,
                conf=args.conf,
                iou=args.iou,
                imgsz=args.hf_imgsz,
                bubble_mask=bubble_mask,
            )
            preview.hf_area = int(np.count_nonzero(hf_mask))
            preview.hf_count = int(hf_count)
            hf_rows.append((bubble, yolo_mask, sam_mask, hf_mask, preview))
        if hisam_page_mask is not None:
            hisam_mask = restrict_mask_to_box(
                hisam_page_mask,
                (int(bubble.x), int(bubble.y), int(bubble.w), int(bubble.h)),
                pad=8,
            )
            if bubble_mask is not None:
                hisam_mask = cv2.bitwise_and(hisam_mask, bubble_mask)
            preview.hisam_area = int(np.count_nonzero(hisam_mask))
            hisam_rows.append((bubble, yolo_mask, sam_mask, hisam_mask, preview))
        rows.append((bubble, yolo_mask, sam_mask, preview))

    rows.sort(key=lambda row: (row[3].char_count, row[3].yolo_area), reverse=True)
    layer_rows.sort(key=lambda row: (row[4].char_count, row[4].yolo_area), reverse=True)
    hf_rows.sort(key=lambda row: (row[4].char_count, row[4].yolo_area), reverse=True)
    hisam_rows.sort(key=lambda row: (row[4].char_count, row[4].yolo_area), reverse=True)
    if hisam_predictor is not None:
        sheet = make_hisam_sheet(page_bgr, hisam_rows, args.limit_crops)
    elif external_yolo is not None:
        sheet = make_hf_yolo_sheet(page_bgr, hf_rows, args.limit_crops)
    elif args.style_layers:
        sheet = make_layer_sheet(page_bgr, layer_rows, args.limit_crops)
    else:
        sheet = make_pair_sheet(page_bgr, rows, args.limit_crops)
    compare_path = output_dir / f"{psd_path.stem}_compare_crops.png"
    sheet.save(compare_path)

    return {
        "page": psd_path.name,
        "txt_count": len(bubbles),
        "preview_count": len(rows),
        "compare_path": str(compare_path),
        "original_png_path": str(original_png_path),
        "items": [asdict(row[3]) for row in rows],
    }


def main() -> None:
    args = parse_args()
    output_root = Path(args.output)
    output_root.mkdir(parents=True, exist_ok=True)

    detector = YoloTextDetector(
        segment_model_path=args.segment_model,
        use_gpu=args.device.startswith("cuda"),
        use_refinement=False,
    )
    predictor = load_mobile_sam(Path(args.sam_checkpoint), args.device)
    external_yolo = load_external_yolo(args.hf_yolo_model)
    hisam_predictor = load_hisam_predictor(
        args.hisam_root,
        args.hisam_checkpoint,
        args.hisam_model_type,
        args.device,
    )

    summary = {
        "segment_model": args.segment_model,
        "sam_checkpoint": args.sam_checkpoint,
        "hf_yolo_model": args.hf_yolo_model,
        "hisam_root": args.hisam_root,
        "hisam_checkpoint": args.hisam_checkpoint,
        "hisam_model_type": args.hisam_model_type,
        "hisam_patch_mode": args.hisam_patch_mode,
        "device": args.device,
        "inputs": [],
    }

    for input_raw in args.inputs:
        input_dir = Path(input_raw)
        input_output = output_root / safe_slug(input_dir.parent) / safe_slug(input_dir)
        input_output.mkdir(parents=True, exist_ok=True)
        stems = list_page_stems(input_dir, args.pages)
        if args.limit_pages and args.limit_pages > 0:
            stems = stems[: args.limit_pages]

        input_meta = {"input": str(input_dir), "output": str(input_output), "pages": []}
        for stem in stems:
            psd_path = input_dir / f"{stem}.psd"
            txt_path = input_dir / f"{stem}.txt"
            if not psd_path.exists() or not txt_path.exists():
                continue
            print(f"[sam-text-preview] {input_dir.name}/{stem}", flush=True)
            input_meta["pages"].append(
                process_page(psd_path, txt_path, input_output, detector, predictor, external_yolo, hisam_predictor, args)
            )
        summary["inputs"].append(input_meta)

    summary_path = output_root / "summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[sam-text-preview] summary -> {summary_path}", flush=True)


if __name__ == "__main__":
    main()
