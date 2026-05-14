from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tests.experimental_bubble_boundary_preview import fit_preview, get_font
from tests.experimental_bubble_superellipse_preview import build_fit_source_mask


SEPARATOR = "-" * 80
IMAGE_EXTENSIONS = {".psd"}
TARGET_CLASSES = {"speech", "square", "thought", "radio"}


@dataclass
class TxtBubble:
    id: int
    class_name: str
    x: float
    y: float
    w: float
    h: float
    confidence: float = 1.0
    original_text: str = ""
    stored_original_text: str = ""
    formed_text: str = ""


@dataclass
class AutofitBubble:
    bubble_id: int
    class_name: str
    confidence: float
    original_bbox: tuple[int, int, int, int]
    refined_bbox: tuple[int, int, int, int]
    roi_rect: tuple[int, int, int, int]
    contour_mask: np.ndarray
    fit_score: float
    model_name: str
    exponent_n: float
    sample_count: int
    mask_choice: str
    dx_left: int
    dy_top: int
    dx_right: int
    dy_bottom: int
    original_text: str = ""
    stored_original_text: str = ""
    formed_text: str = ""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Standalone bbox auto-fit experiment for PSD/TXT pairs."
    )
    parser.add_argument("--input", required=True, help="Folder with PSD/TXT pairs.")
    parser.add_argument("--output", required=True, help="Folder for preview artifacts.")
    parser.add_argument("--pages", nargs="*", default=None, help="Optional page stems like 01 02 03.")
    parser.add_argument("--limit-crops", type=int, default=8, help="Max crop cards per page.")
    parser.add_argument("--min-fit-score", type=float, default=0.58, help="Fallback to original bbox below this score.")
    parser.add_argument(
        "--max-side-growth-ratio",
        type=float,
        default=0.14,
        help="Max outward growth per side relative to original size.",
    )
    parser.add_argument(
        "--min-side-growth-px",
        type=int,
        default=8,
        help="Minimum allowed outward growth per side.",
    )
    parser.add_argument(
        "--max-side-shrink-ratio",
        type=float,
        default=0.08,
        help="Max inward shrink per side relative to original size.",
    )
    return parser.parse_args()


def list_page_stems(root: Path, explicit_pages: list[str] | None) -> list[str]:
    if explicit_pages:
        return [Path(name).stem for name in explicit_pages]

    return sorted(
        p.stem
        for p in root.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def parse_txt_metadata(txt_path: Path) -> list[TxtBubble]:
    text = txt_path.read_text(encoding="utf-8", errors="replace")
    blocks = [block.strip() for block in text.split(SEPARATOR) if block.strip()]

    parsed: list[TxtBubble] = []
    for block in blocks:
        fields: dict[str, str] = {}
        current_key: str | None = None
        buffer: list[str] = []

        def flush_buffer() -> None:
            nonlocal buffer, current_key
            if current_key is None:
                return
            fields[current_key] = "\n".join(buffer).rstrip()
            buffer = []

        for raw_line in block.splitlines():
            line = raw_line.rstrip("\n")
            if ": " in line:
                key, value = line.split(": ", 1)
                if key in {"id", "class", "x", "y", "w", "h"}:
                    flush_buffer()
                    current_key = key
                    buffer = [value]
                    continue
            if line.endswith(":") and line[:-1] in {"original_text", "stored_original_text", "formed_text"}:
                flush_buffer()
                current_key = line[:-1]
                buffer = []
                continue
            buffer.append(line)
        flush_buffer()

        try:
            parsed.append(
                TxtBubble(
                    id=int(float(fields["id"])),
                    class_name=str(fields["class"]).strip(),
                    x=float(fields["x"]),
                    y=float(fields["y"]),
                    w=float(fields["w"]),
                    h=float(fields["h"]),
                    original_text=fields.get("original_text", ""),
                    stored_original_text=fields.get("stored_original_text", ""),
                    formed_text=fields.get("formed_text", ""),
                )
            )
        except KeyError:
            continue

    return parsed


def export_bottom_layer(psd_path: Path, output_png_path: Path | None = None) -> np.ndarray:
    from psd_tools import PSDImage

    psd = PSDImage.open(str(psd_path))
    if len(psd) == 0:
        raise RuntimeError(f"No layers in PSD: {psd_path}")

    bottom_layer = psd[0]
    pil_image = bottom_layer.topil()
    if pil_image is None:
        raise RuntimeError(f"Could not rasterize bottom layer for: {psd_path}")
    pil_image = pil_image.convert("RGB")
    if output_png_path is not None:
        pil_image.save(output_png_path)
    return cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)


def bbox_from_local_mask(mask: np.ndarray, roi_rect: tuple[int, int, int, int]) -> tuple[int, int, int, int] | None:
    if mask is None or mask.size == 0:
        return None
    coords = np.column_stack(np.where(mask > 0))
    if len(coords) == 0:
        return None

    y_min, x_min = coords.min(axis=0)
    y_max, x_max = coords.max(axis=0)
    roi_x, roi_y, _, _ = roi_rect
    return (
        int(roi_x + x_min),
        int(roi_y + y_min),
        int(x_max - x_min + 1),
        int(y_max - y_min + 1),
    )


def fill_holes_binary(mask: np.ndarray) -> np.ndarray:
    mask_u8 = (mask > 0).astype(np.uint8) * 255
    h, w = mask_u8.shape[:2]
    flood = mask_u8.copy()
    flood_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
    cv2.floodFill(flood, flood_mask, (0, 0), 255)
    inv = cv2.bitwise_not(flood)
    return cv2.bitwise_or(mask_u8, inv)


def connected_component_for_seed(mask: np.ndarray, seed_mask: np.ndarray) -> np.ndarray:
    mask_u8 = (mask > 0).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
    if num_labels <= 1:
        return mask_u8 * 255

    seeded_labels = labels[seed_mask > 0]
    candidates = [int(v) for v in seeded_labels if int(v) != 0]
    if not candidates:
        return np.zeros_like(mask_u8, dtype=np.uint8)

    best_label = max(candidates, key=lambda label: int(stats[label, cv2.CC_STAT_AREA]))
    result = np.zeros_like(mask_u8, dtype=np.uint8)
    result[labels == best_label] = 255
    return result


def build_center_seed_mask(shape: tuple[int, int], bbox_local: tuple[int, int, int, int], scale: float = 0.12) -> np.ndarray:
    bx, by, bw, bh = bbox_local
    cx = int(round(bx + bw / 2.0))
    cy = int(round(by + bh / 2.0))
    rx = max(6, int(round(bw * scale)))
    ry = max(6, int(round(bh * scale)))
    mask = np.zeros(shape, dtype=np.uint8)
    cv2.ellipse(mask, (cx, cy), (rx, ry), 0, 0, 360, 255, -1)
    return mask


def extract_center_fill_mask(roi_bgr: np.ndarray, bbox_local: tuple[int, int, int, int], class_name: str) -> np.ndarray:
    bx, by, bw, bh = bbox_local
    h, w = roi_bgr.shape[:2]
    cx = bx + bw / 2.0
    cy = by + bh / 2.0
    patch_w = max(14, int(round(bw * 0.22)))
    patch_h = max(14, int(round(bh * 0.22)))
    px = max(0, min(int(round(cx - patch_w / 2.0)), w - patch_w))
    py = max(0, min(int(round(cy - patch_h / 2.0)), h - patch_h))
    blurred = cv2.GaussianBlur(roi_bgr, (5, 5), 0)
    center_patch = blurred[py:py + patch_h, px:px + patch_w]
    if center_patch.size == 0:
        return np.zeros((h, w), dtype=np.uint8)

    search_pad_x = max(8, int(round(bw * 0.20)))
    search_pad_y = max(8, int(round(bh * 0.20)))
    x0 = max(0, bx - search_pad_x)
    y0 = max(0, by - search_pad_y)
    x1 = min(w, bx + bw + search_pad_x)
    y1 = min(h, by + bh + search_pad_y)
    search_mask = np.zeros((h, w), dtype=np.uint8)
    search_mask[y0:y1, x0:x1] = 255

    seed_x = int(round(cx))
    seed_y = int(round(cy))
    seed_x = max(0, min(seed_x, w - 1))
    seed_y = max(0, min(seed_y, h - 1))

    thresholds = [8, 14, 20, 28, 36]
    best_mask = np.zeros((h, w), dtype=np.uint8)
    best_area = 0
    bbox_area = max(1, bw * bh)
    seed_mask = build_center_seed_mask((h, w), bbox_local, scale=0.10)

    for threshold in thresholds:
        flood_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
        flood_mask[1:-1, 1:-1][search_mask == 0] = 1
        flood_flags = 4 | cv2.FLOODFILL_MASK_ONLY | (255 << 8)
        work = blurred.copy()
        cv2.floodFill(
            work,
            flood_mask,
            (seed_x, seed_y),
            (0, 0, 0),
            (threshold, threshold, threshold),
            (threshold, threshold, threshold),
            flood_flags,
        )
        candidate = np.where(flood_mask[1:-1, 1:-1] == 255, 255, 0).astype(np.uint8)
        close_k = 5 if class_name == "square" else 7
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_k, close_k))
        candidate = cv2.morphologyEx(candidate, cv2.MORPH_CLOSE, kernel, iterations=1)
        if class_name != "thought":
            candidate = connected_component_for_seed(candidate, seed_mask)
        candidate = fill_holes_binary(candidate)
        area = int(np.sum(candidate > 0))
        if area < max(32, int(bbox_area * 0.18)):
            continue
        if area > int((x1 - x0) * (y1 - y0) * 0.92):
            continue
        if area > best_area:
            best_area = area
            best_mask = candidate

    return best_mask


def build_outer_outline_mask(roi_bgr: np.ndarray, fill_mask: np.ndarray, class_name: str) -> np.ndarray:
    if fill_mask is None or int(np.sum(fill_mask > 0)) == 0:
        return np.zeros_like(fill_mask)

    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    if class_name == "square":
        outer_k = 11
        inner_k = 5
    else:
        outer_k = 13
        inner_k = 7
    outer = cv2.dilate(fill_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (outer_k, outer_k)), iterations=1)
    inner = cv2.erode(fill_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (inner_k, inner_k)), iterations=1)
    ring = cv2.bitwise_and(outer, cv2.bitwise_not(inner))

    edge_mask = cv2.Canny(gray, 40, 120)
    dark_mask = np.where(gray <= 150, 255, 0).astype(np.uint8)
    outline = cv2.bitwise_or(edge_mask, dark_mask)
    outline = cv2.bitwise_and(outline, ring)
    if class_name == "square":
        outline = cv2.dilate(outline, np.ones((3, 3), np.uint8), iterations=1)

    combined = cv2.bitwise_or(fill_mask, outline)
    seed_mask = build_center_seed_mask(fill_mask.shape, bbox_from_local_mask(fill_mask, (0, 0, fill_mask.shape[1], fill_mask.shape[0])), scale=0.10)
    combined = connected_component_for_seed(combined, seed_mask)
    combined = fill_holes_binary(combined)
    return combined


def contiguous_true_runs(flags: np.ndarray) -> list[tuple[int, int]]:
    runs: list[tuple[int, int]] = []
    start: int | None = None
    for idx, value in enumerate(flags.astype(bool)):
        if value and start is None:
            start = idx
        elif not value and start is not None:
            runs.append((start, idx - 1))
            start = None
    if start is not None:
        runs.append((start, len(flags) - 1))
    return runs


def snap_square_bbox_to_dark_lines(
    roi_bgr: np.ndarray,
    bbox_local: tuple[int, int, int, int],
) -> tuple[tuple[int, int, int, int] | None, np.ndarray | None]:
    bx, by, bw, bh = bbox_local
    h, w = roi_bgr.shape[:2]
    pad_x = max(12, int(round(bw * 0.15)))
    pad_y = max(12, int(round(bh * 0.18)))
    x0 = max(0, bx - pad_x)
    y0 = max(0, by - pad_y)
    x1 = min(w, bx + bw + pad_x)
    y1 = min(h, by + bh + pad_y)
    if x1 <= x0 or y1 <= y0:
        return None, None

    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    dark = np.where(gray <= 95, 255, 0).astype(np.uint8)
    search = dark[y0:y1, x0:x1]
    search_h, search_w = search.shape[:2]
    vertical_k = max(15, int(round(search_h * 0.45))) | 1
    horizontal_k = max(15, int(round(search_w * 0.45))) | 1
    vertical = cv2.morphologyEx(
        search,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (1, vertical_k)),
        iterations=1,
    )
    horizontal = cv2.morphologyEx(
        search,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (horizontal_k, 1)),
        iterations=1,
    )

    v_counts = np.count_nonzero(vertical > 0, axis=0)
    h_counts = np.count_nonzero(horizontal > 0, axis=1)
    v_runs = contiguous_true_runs(v_counts >= max(12, int(round(search_h * 0.55))))
    h_runs = contiguous_true_runs(h_counts >= max(12, int(round(search_w * 0.55))))
    if len(v_runs) < 2 or len(h_runs) < 2:
        return None, None

    left_target = bx - x0
    right_target = bx + bw - 1 - x0
    top_target = by - y0
    bottom_target = by + bh - 1 - y0

    left_run = min((run for run in v_runs if run[1] <= left_target + pad_x), key=lambda run: abs(run[1] - left_target), default=None)
    right_run = min((run for run in v_runs if run[0] >= right_target - pad_x), key=lambda run: abs(run[0] - right_target), default=None)
    top_run = min((run for run in h_runs if run[1] <= top_target + pad_y), key=lambda run: abs(run[1] - top_target), default=None)
    bottom_run = min((run for run in h_runs if run[0] >= bottom_target - pad_y), key=lambda run: abs(run[0] - bottom_target), default=None)
    if left_run is None or right_run is None or top_run is None or bottom_run is None:
        return None, None

    left = x0 + left_run[0]
    right = x0 + right_run[1] + 1
    top = y0 + top_run[0]
    bottom = y0 + bottom_run[1] + 1
    if right <= left or bottom <= top:
        return None, None

    mask = np.zeros((h, w), dtype=np.uint8)
    mask[top:bottom, left:right] = 255
    return (left, top, right - left, bottom - top), mask


def crop_mask_to_bbox(mask: np.ndarray, bbox: tuple[int, int, int, int]) -> np.ndarray:
    x, y, width, height = bbox
    cropped = np.zeros_like(mask)
    cropped[y:y + height, x:x + width] = mask[y:y + height, x:x + width]
    return cropped


def pad_local_bbox(
    bbox: tuple[int, int, int, int],
    image_shape: tuple[int, int],
    padding: int,
) -> tuple[int, int, int, int]:
    x, y, width, height = bbox
    h, w = image_shape
    left = max(0, x - padding)
    top = max(0, y - padding)
    right = min(w, x + width + padding)
    bottom = min(h, y + height + padding)
    return left, top, right - left, bottom - top


def body_profile_bbox_from_fill(fill_mask: np.ndarray) -> tuple[int, int, int, int] | None:
    if fill_mask is None or int(np.sum(fill_mask > 0)) == 0:
        return None

    rows = np.count_nonzero(fill_mask > 0, axis=1)
    cols = np.count_nonzero(fill_mask > 0, axis=0)
    max_row = int(rows.max(initial=0))
    max_col = int(cols.max(initial=0))
    if max_row <= 0 or max_col <= 0:
        return None

    row_flags = rows >= max(6, int(round(max_row * 0.24)))
    col_flags = cols >= max(6, int(round(max_col * 0.24)))
    y_indices = np.flatnonzero(row_flags)
    x_indices = np.flatnonzero(col_flags)
    if len(x_indices) == 0 or len(y_indices) == 0:
        return bbox_from_local_mask(fill_mask, (0, 0, fill_mask.shape[1], fill_mask.shape[0]))
    left = int(x_indices[0])
    right = int(x_indices[-1]) + 1
    top = int(y_indices[0])
    bottom = int(y_indices[-1]) + 1
    return left, top, right - left, bottom - top


def refine_speech_bbox_by_body_profile(
    roi_bgr: np.ndarray,
    bbox_local: tuple[int, int, int, int],
    class_name: str,
) -> tuple[tuple[int, int, int, int] | None, np.ndarray | None]:
    fill_mask = extract_center_fill_mask(roi_bgr, bbox_local, class_name)
    body_bbox = body_profile_bbox_from_fill(fill_mask)
    if body_bbox is None:
        return None, None

    body_fill = crop_mask_to_bbox(fill_mask, body_bbox)
    outer_mask = build_outer_outline_mask(roi_bgr, body_fill, class_name)
    if outer_mask is None or int(np.sum(outer_mask > 0)) == 0:
        outer_mask = body_fill
    refined_bbox = bbox_from_local_mask(outer_mask, (0, 0, roi_bgr.shape[1], roi_bgr.shape[0]))
    if refined_bbox is not None:
        refined_bbox = pad_local_bbox(refined_bbox, roi_bgr.shape[:2], padding=1)
    return refined_bbox, outer_mask


def bbox_outward_deltas(
    original_bbox: tuple[int, int, int, int],
    candidate_bbox: tuple[int, int, int, int],
) -> tuple[int, int, int, int]:
    ox, oy, ow, oh = original_bbox
    cx, cy, cw, ch = candidate_bbox
    return (
        max(0, ox - cx),
        max(0, oy - cy),
        max(0, (cx + cw) - (ox + ow)),
        max(0, (cy + ch) - (oy + oh)),
    )


def count_dark_outline_sides(roi_bgr: np.ndarray, bbox: tuple[int, int, int, int]) -> int:
    x, y, width, height = bbox
    h, w = roi_bgr.shape[:2]
    if width <= 0 or height <= 0:
        return 0
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    dark = gray <= 95
    band = 4
    left = dark[y:y + height, max(0, x - band):min(w, x + band + 1)]
    right = dark[y:y + height, max(0, x + width - band - 1):min(w, x + width + band)]
    top = dark[max(0, y - band):min(h, y + band + 1), x:x + width]
    bottom = dark[max(0, y + height - band - 1):min(h, y + height + band), x:x + width]

    side_hits = 0
    for side in (left, right, top, bottom):
        if side.size == 0:
            continue
        if np.count_nonzero(side) >= max(5, int(round(side.size * 0.018))):
            side_hits += 1
    return side_hits


def speech_profile_is_safe(
    roi_bgr: np.ndarray,
    original_bbox: tuple[int, int, int, int],
    candidate_bbox: tuple[int, int, int, int],
) -> bool:
    left, top, right, bottom = bbox_outward_deltas(original_bbox, candidate_bbox)
    max_allowed_x = max(16, int(round(original_bbox[2] * 0.12)))
    max_allowed_y = max(16, int(round(original_bbox[3] * 0.12)))
    has_large_growth = left > max_allowed_x or right > max_allowed_x or top > max_allowed_y or bottom > max_allowed_y
    if not has_large_growth:
        return True
    dark_side_count = count_dark_outline_sides(roi_bgr, candidate_bbox)
    if left > max_allowed_x and right > max_allowed_x and (top > max_allowed_y or bottom > max_allowed_y):
        return False
    return dark_side_count >= 2


def refine_thought_bbox_by_inner_profile(
    roi_bgr: np.ndarray,
    bbox_local: tuple[int, int, int, int],
    class_name: str,
) -> tuple[tuple[int, int, int, int] | None, np.ndarray | None]:
    fill_mask = extract_center_fill_mask(roi_bgr, bbox_local, class_name)
    body_bbox = body_profile_bbox_from_fill(fill_mask)
    if body_bbox is None:
        return None, None

    body_fill = crop_mask_to_bbox(fill_mask, body_bbox)
    erode_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 3))
    body_fill = cv2.erode(body_fill, erode_kernel, iterations=1)
    body_fill = fill_holes_binary(body_fill)
    refined_bbox = bbox_from_local_mask(body_fill, (0, 0, roi_bgr.shape[1], roi_bgr.shape[0]))
    return refined_bbox, body_fill


def refine_bbox_mask_in_roi(
    roi_bgr: np.ndarray,
    bbox_local: tuple[int, int, int, int],
    class_name: str,
) -> tuple[tuple[int, int, int, int] | None, np.ndarray | None, str]:
    if class_name == "square":
        square_bbox, square_mask = snap_square_bbox_to_dark_lines(roi_bgr, bbox_local)
        if square_bbox is not None and square_mask is not None:
            return square_bbox, square_mask, "square_line_snap"
        bx, by, bw, bh = bbox_local
        fallback_mask = np.zeros(roi_bgr.shape[:2], dtype=np.uint8)
        fallback_mask[by:by + bh, bx:bx + bw] = 255
        return bbox_local, fallback_mask, "square_no_snap"

    if class_name in {"speech", "radio"}:
        speech_bbox, speech_mask = refine_speech_bbox_by_body_profile(roi_bgr, bbox_local, class_name)
        if speech_bbox is not None and speech_mask is not None:
            if not speech_profile_is_safe(roi_bgr, bbox_local, speech_bbox):
                bx, by, bw, bh = bbox_local
                fallback_mask = np.zeros(roi_bgr.shape[:2], dtype=np.uint8)
                fallback_mask[by:by + bh, bx:bx + bw] = 255
                return bbox_local, fallback_mask, "speech_no_snap"
            return speech_bbox, speech_mask, "speech_body_profile"

    if class_name == "thought":
        thought_bbox, thought_mask = refine_thought_bbox_by_inner_profile(roi_bgr, bbox_local, class_name)
        if thought_bbox is not None and thought_mask is not None:
            return thought_bbox, thought_mask, "thought_inner_profile"

    fill_mask = extract_center_fill_mask(roi_bgr, bbox_local, class_name)
    if fill_mask is None or int(np.sum(fill_mask > 0)) == 0:
        return None, None, "none"

    if class_name == "thought":
        fill_mask = cv2.erode(fill_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 3)), iterations=1)
        fill_mask = fill_holes_binary(fill_mask)
        return bbox_from_local_mask(fill_mask, (0, 0, roi_bgr.shape[1], roi_bgr.shape[0])), fill_mask, "inner_direct"

    outer_mask = build_outer_outline_mask(roi_bgr, fill_mask, class_name)
    if outer_mask is None or int(np.sum(outer_mask > 0)) == 0:
        outer_mask = fill_mask
    if class_name in {"speech", "radio"}:
        open_k = max(7, int(round(min(bbox_local[2], bbox_local[3]) * 0.10)) | 1)
        outer_mask = cv2.morphologyEx(
            outer_mask,
            cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_k, open_k)),
            iterations=1,
        )
        outer_mask = fill_holes_binary(outer_mask)
    return bbox_from_local_mask(outer_mask, (0, 0, roi_bgr.shape[1], roi_bgr.shape[0])), outer_mask, "outer_direct"


def refine_bbox_in_roi(
    roi_bgr: np.ndarray,
    bbox_local: tuple[int, int, int, int],
    class_name: str,
) -> tuple[tuple[int, int, int, int] | None, str]:
    bbox, _, mode = refine_bbox_mask_in_roi(
        roi_bgr=roi_bgr,
        bbox_local=bbox_local,
        class_name=class_name,
    )
    return bbox, mode


def limit_bbox_growth(
    original_bbox: tuple[int, int, int, int],
    candidate_bbox: tuple[int, int, int, int],
    image_size: tuple[int, int],
    max_side_growth_ratio: float = 0.14,
    min_side_growth_px: int = 8,
    max_side_shrink_ratio: float = 0.08,
) -> tuple[int, int, int, int]:
    img_h, img_w = image_size
    ox, oy, ow, oh = original_bbox
    cx, cy, cw, ch = candidate_bbox

    grow_x = max(int(round(ow * max_side_growth_ratio)), int(min_side_growth_px))
    grow_y = max(int(round(oh * max_side_growth_ratio)), int(min_side_growth_px))
    shrink_x = max(1, int(round(ow * max_side_shrink_ratio)))
    shrink_y = max(1, int(round(oh * max_side_shrink_ratio)))

    orig_left = ox
    orig_top = oy
    orig_right = ox + ow
    orig_bottom = oy + oh

    cand_left = cx
    cand_top = cy
    cand_right = cx + cw
    cand_bottom = cy + ch

    left = min(max(cand_left, orig_left - grow_x), orig_left + shrink_x)
    top = min(max(cand_top, orig_top - grow_y), orig_top + shrink_y)
    right = min(max(cand_right, orig_right - shrink_x), orig_right + grow_x)
    bottom = min(max(cand_bottom, orig_bottom - shrink_y), orig_bottom + grow_y)

    left = max(0, min(int(left), img_w - 1))
    top = max(0, min(int(top), img_h - 1))
    right = max(left + 1, min(int(right), img_w))
    bottom = max(top + 1, min(int(bottom), img_h))

    return left, top, right - left, bottom - top


def choose_refined_bbox(
    original_bbox: tuple[int, int, int, int],
    candidate_bbox: tuple[int, int, int, int] | None,
    fit_score: float,
    min_fit_score: float = 0.58,
    image_size: tuple[int, int] | None = None,
    max_side_growth_ratio: float = 0.14,
    min_side_growth_px: int = 8,
    max_side_shrink_ratio: float = 0.08,
    min_area_ratio: float = 0.65,
    max_area_ratio: float = 2.20,
    min_total_adjustment_px: int = 4,
) -> tuple[int, int, int, int]:
    if candidate_bbox is None:
        return original_bbox

    orig_area = max(1, original_bbox[2] * original_bbox[3])
    cand_area = max(1, candidate_bbox[2] * candidate_bbox[3])
    area_ratio = cand_area / float(orig_area)
    if fit_score < min_fit_score:
        return original_bbox
    if area_ratio < min_area_ratio or area_ratio > max_area_ratio:
        return original_bbox
    chosen_bbox = candidate_bbox
    if image_size is not None:
        chosen_bbox = limit_bbox_growth(
            original_bbox=original_bbox,
            candidate_bbox=candidate_bbox,
            image_size=image_size,
            max_side_growth_ratio=max_side_growth_ratio,
            min_side_growth_px=min_side_growth_px,
            max_side_shrink_ratio=max_side_shrink_ratio,
        )

    total_delta = sum(abs(v) for v in compute_bbox_deltas(original_bbox, chosen_bbox))
    if total_delta < int(min_total_adjustment_px):
        return original_bbox
    return chosen_bbox


def bbox_growth_limits_for_class(
    class_name: str,
    max_side_growth_ratio: float,
    min_side_growth_px: int,
    max_side_shrink_ratio: float,
) -> tuple[float, int, float]:
    if class_name == "thought":
        return 0.0, 0, max_side_shrink_ratio
    return max_side_growth_ratio, min_side_growth_px, max_side_shrink_ratio


def compute_bbox_deltas(
    original_bbox: tuple[int, int, int, int],
    refined_bbox: tuple[int, int, int, int],
) -> tuple[int, int, int, int]:
    ox, oy, ow, oh = original_bbox
    rx, ry, rw, rh = refined_bbox
    return (
        ox - rx,
        oy - ry,
        (rx + rw) - (ox + ow),
        (ry + rh) - (oy + oh),
    )


def select_mask_for_bbox(
    class_name: str,
    roi_bgr: np.ndarray,
    outer_mask: np.ndarray,
    fit_mask: np.ndarray,
    bbox_local: tuple[int, int, int, int],
    fit_score: float,
    min_fit_score: float,
) -> tuple[np.ndarray, str]:
    if class_name == "thought":
        inner_mask = build_fit_source_mask(
            outer_mask=outer_mask,
            bbox_local=bbox_local,
            class_name=class_name,
            roi_bgr=roi_bgr,
        )
        if inner_mask is not None and int(np.sum(inner_mask > 0)) > 0:
            return inner_mask, "inner"
        if fit_mask is not None and int(np.sum(fit_mask > 0)) > 0:
            return fit_mask, "fit"
        return outer_mask, "outer"

    if fit_mask is not None and int(np.sum(fit_mask > 0)) > 0 and fit_score >= max(0.72, min_fit_score + 0.10):
        return fit_mask, "fit"
    return outer_mask, "outer"


def refine_txt_bubble_bbox(
    page_bgr: np.ndarray,
    bubble: TxtBubble,
    min_fit_score: float,
    max_side_growth_ratio: float,
    min_side_growth_px: int,
    max_side_shrink_ratio: float,
) -> AutofitBubble | None:
    from tests.experimental_bubble_superellipse_preview import refine_bubble_superellipse

    class_name = str(bubble.class_name or "").strip().lower()
    if class_name not in TARGET_CLASSES:
        return None

    refined = refine_bubble_superellipse(page_bgr, bubble)
    if refined is None:
        return None

    original_bbox = tuple(int(v) for v in refined.bbox)
    rx, ry, rw, rh = refined.roi_rect
    roi_bgr = page_bgr[ry:ry + rh, rx:rx + rw].copy()
    bbox_local = (original_bbox[0] - rx, original_bbox[1] - ry, original_bbox[2], original_bbox[3])

    direct_bbox_local, direct_mask, direct_mode = refine_bbox_mask_in_roi(
        roi_bgr=roi_bgr,
        bbox_local=bbox_local,
        class_name=class_name,
    )

    if direct_bbox_local is not None and direct_mask is not None:
        selected_mask = direct_mask
        mask_choice = direct_mode
        candidate_bbox = (
            rx + direct_bbox_local[0],
            ry + direct_bbox_local[1],
            direct_bbox_local[2],
            direct_bbox_local[3],
        )
    else:
        selected_mask, mask_choice = select_mask_for_bbox(
            class_name=class_name,
            roi_bgr=roi_bgr,
            outer_mask=refined.outer_mask,
            fit_mask=refined.fit_mask,
            bbox_local=bbox_local,
            fit_score=float(refined.fit_score),
            min_fit_score=min_fit_score,
        )
        candidate_bbox = bbox_from_local_mask(selected_mask, refined.roi_rect)

    growth_ratio, growth_px, shrink_ratio = bbox_growth_limits_for_class(
        class_name=class_name,
        max_side_growth_ratio=max_side_growth_ratio,
        min_side_growth_px=min_side_growth_px,
        max_side_shrink_ratio=max_side_shrink_ratio,
    )
    final_bbox = choose_refined_bbox(
        original_bbox=original_bbox,
        candidate_bbox=candidate_bbox,
        fit_score=1.0 if mask_choice.endswith("_direct") else float(refined.fit_score),
        min_fit_score=min_fit_score,
        image_size=page_bgr.shape[:2],
        max_side_growth_ratio=growth_ratio,
        min_side_growth_px=growth_px,
        max_side_shrink_ratio=shrink_ratio,
        min_area_ratio=0.35 if class_name == "thought" else 0.65,
        max_area_ratio=1.60 if class_name == "thought" else 2.20,
    )
    dx_left, dy_top, dx_right, dy_bottom = compute_bbox_deltas(original_bbox, final_bbox)

    contour_mask = selected_mask
    return AutofitBubble(
        bubble_id=int(bubble.id),
        class_name=class_name,
        confidence=float(getattr(bubble, "confidence", 1.0)),
        original_bbox=original_bbox,
        refined_bbox=final_bbox,
        roi_rect=tuple(int(v) for v in refined.roi_rect),
        contour_mask=contour_mask,
        fit_score=float(refined.fit_score),
        model_name=str(refined.model_name),
        exponent_n=float(refined.exponent_n),
        sample_count=int(refined.sample_count),
        mask_choice=mask_choice,
        dx_left=int(dx_left),
        dy_top=int(dy_top),
        dx_right=int(dx_right),
        dy_bottom=int(dy_bottom),
        original_text=bubble.original_text,
        stored_original_text=bubble.stored_original_text,
        formed_text=bubble.formed_text,
    )


def draw_mask_contour(target_bgr: np.ndarray, item: AutofitBubble, color: tuple[int, int, int]) -> None:
    rx, ry, _, _ = item.roi_rect
    contours, _ = cv2.findContours(item.contour_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return
    shifted = [c + np.array([[[rx, ry]]], dtype=np.int32) for c in contours]
    cv2.drawContours(target_bgr, shifted, -1, color, 2)


def create_page_overlay(page_bgr: np.ndarray, items: Iterable[AutofitBubble]) -> np.ndarray:
    overlay = page_bgr.copy()
    for item in items:
        ox, oy, ow, oh = item.original_bbox
        rx, ry, rw, rh = item.refined_bbox
        cv2.rectangle(overlay, (ox, oy), (ox + ow, oy + oh), (45, 75, 255), 2)
        cv2.rectangle(overlay, (rx, ry), (rx + rw, ry + rh), (50, 220, 110), 2)
        draw_mask_contour(overlay, item, color=(0, 220, 255))
    return overlay


def crop_card(page_bgr: np.ndarray, item: AutofitBubble) -> Image.Image:
    rx, ry, rw, rh = item.roi_rect
    roi_rgb = cv2.cvtColor(page_bgr[ry:ry + rh, rx:rx + rw], cv2.COLOR_BGR2RGB)
    image = Image.fromarray(roi_rgb).convert("RGB")
    draw = ImageDraw.Draw(image)
    font = get_font(max(14, int(min(image.size) * 0.08)))

    ox, oy, ow, oh = item.original_bbox
    nx, ny, nw, nh = item.refined_bbox
    draw.rectangle((ox - rx, oy - ry, ox - rx + ow, oy - ry + oh), outline=(255, 100, 70), width=3)
    draw.rectangle((nx - rx, ny - ry, nx - rx + nw, ny - ry + nh), outline=(70, 220, 100), width=3)

    label = (
        f"id {item.bubble_id} {item.class_name} score {item.fit_score:.2f} "
        f"dL{item.dx_left:+d} dT{item.dy_top:+d} dR{item.dx_right:+d} dB{item.dy_bottom:+d}"
    )
    tw, th = draw.textbbox((0, 0), label, font=font)[2:]
    draw.rounded_rectangle((8, 8, 20 + tw, 16 + th), radius=8, fill=(0, 0, 0))
    draw.text((14, 11), label, fill=(255, 255, 255), font=font)
    return image


def create_contact_sheet(page_bgr: np.ndarray, items: list[AutofitBubble], limit: int) -> Image.Image:
    selected = sorted(
        items,
        key=lambda item: (
            abs(item.dx_left) + abs(item.dy_top) + abs(item.dx_right) + abs(item.dy_bottom),
            item.fit_score,
        ),
        reverse=True,
    )[:limit]
    if not selected:
        return Image.new("RGB", (800, 220), (28, 28, 28))

    cards: list[Image.Image] = []
    for item in selected:
        card = crop_card(page_bgr, item)
        thumb_h = 340
        scale = thumb_h / max(1, card.size[1])
        new_size = (max(180, int(round(card.size[0] * scale))), thumb_h)
        cards.append(card.resize(new_size, Image.Resampling.LANCZOS))

    gap = 20
    columns = 2
    rows = (len(cards) + columns - 1) // columns
    cell_w = max(card.size[0] for card in cards)
    cell_h = max(card.size[1] for card in cards)
    title_h = 56

    sheet = Image.new(
        "RGB",
        (gap + columns * (cell_w + gap), title_h + gap + rows * (cell_h + gap)),
        (24, 24, 28),
    )
    draw = ImageDraw.Draw(sheet)
    draw.text((gap, 12), "Experimental bbox autofit preview", fill=(240, 240, 240), font=get_font(28))

    for idx, card in enumerate(cards):
        col = idx % columns
        row = idx // columns
        x = gap + col * (cell_w + gap)
        y = title_h + gap + row * (cell_h + gap)
        sheet.paste(card, (x, y))
    return sheet


def format_autofit_entry(item: AutofitBubble) -> str:
    x, y, w, h = item.refined_bbox
    ox, oy, ow, oh = item.original_bbox
    lines = [
        f"id: {item.bubble_id}",
        f"class: {item.class_name}",
        f"x: {float(x):.1f}",
        f"y: {float(y):.1f}",
        f"w: {float(w):.1f}",
        f"h: {float(h):.1f}",
        f"original_bbox: {ox},{oy},{ow},{oh}",
        f"fit_score: {item.fit_score:.4f}",
        f"mask_choice: {item.mask_choice}",
        f"model_name: {item.model_name}",
        f"exponent_n: {item.exponent_n:.4f}",
        f"sample_count: {item.sample_count}",
        f"delta_left: {item.dx_left:+d}",
        f"delta_top: {item.dy_top:+d}",
        f"delta_right: {item.dx_right:+d}",
        f"delta_bottom: {item.dy_bottom:+d}",
        "original_text:",
        item.original_text,
        "stored_original_text:",
        item.stored_original_text,
        "formed_text:",
        item.formed_text,
    ]
    return "\n".join(lines).rstrip()


def write_page_artifacts(
    page_path: Path,
    page_bgr: np.ndarray,
    items: list[AutofitBubble],
    output_dir: Path,
    limit_crops: int,
) -> dict:
    page_name = page_path.stem
    overlay = fit_preview(create_page_overlay(page_bgr, items))
    overlay_path = output_dir / f"{page_name}_overlay.png"
    cv2.imwrite(str(overlay_path), overlay)

    contact = create_contact_sheet(page_bgr, items, limit=limit_crops)
    contact_path = output_dir / f"{page_name}_crops.png"
    contact.save(contact_path)

    txt_path = output_dir / f"{page_name}_autofit.txt"
    with txt_path.open("w", encoding="utf-8") as handle:
        for idx, item in enumerate(items):
            handle.write(format_autofit_entry(item))
            if idx < len(items) - 1:
                handle.write("\n" + SEPARATOR + "\n\n")

    meta = {
        "page": page_path.name,
        "refined_count": len(items),
        "overlay_path": str(overlay_path),
        "contact_path": str(contact_path),
        "autofit_txt_path": str(txt_path),
        "items": [],
    }
    for item in items:
        meta["items"].append(
            {
                "id": item.bubble_id,
                "class_name": item.class_name,
                "original_bbox": list(item.original_bbox),
                "refined_bbox": list(item.refined_bbox),
                "fit_score": round(item.fit_score, 4),
                "mask_choice": item.mask_choice,
                "model_name": item.model_name,
                "exponent_n": round(item.exponent_n, 4),
                "sample_count": item.sample_count,
                "delta_left": item.dx_left,
                "delta_top": item.dy_top,
                "delta_right": item.dx_right,
                "delta_bottom": item.dy_bottom,
            }
        )
    return meta


def main() -> None:
    args = parse_args()
    input_dir = Path(args.input)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    originals_dir = output_dir / "originals"
    originals_dir.mkdir(parents=True, exist_ok=True)

    stems = list_page_stems(input_dir, args.pages)
    if not stems:
        raise SystemExit("No PSD pages found.")

    summary: dict[str, object] = {
        "input": str(input_dir),
        "pages": [],
    }

    for stem in stems:
        psd_path = input_dir / f"{stem}.psd"
        txt_path = input_dir / f"{stem}.txt"
        if not psd_path.exists() or not txt_path.exists():
            continue

        original_png_path = originals_dir / f"{stem}_bottom_layer.png"
        page_bgr = export_bottom_layer(psd_path, original_png_path)
        txt_bubbles = parse_txt_metadata(txt_path)

        items: list[AutofitBubble] = []
        for bubble in txt_bubbles:
            item = refine_txt_bubble_bbox(
                page_bgr=page_bgr,
                bubble=bubble,
                min_fit_score=args.min_fit_score,
                max_side_growth_ratio=args.max_side_growth_ratio,
                min_side_growth_px=args.min_side_growth_px,
                max_side_shrink_ratio=args.max_side_shrink_ratio,
            )
            if item is not None:
                items.append(item)

        page_meta = write_page_artifacts(
            page_path=psd_path,
            page_bgr=page_bgr,
            items=items,
            output_dir=output_dir,
            limit_crops=args.limit_crops,
        )
        page_meta["txt_count"] = len(txt_bubbles)
        page_meta["original_png_path"] = str(original_png_path)
        summary["pages"].append(page_meta)

        print(
            f"[bbox-autofit] {stem}: txt={len(txt_bubbles)} refined={len(items)} "
            f"overlay={page_meta['overlay_path']}"
        )

    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[bbox-autofit] summary -> {summary_path}")


if __name__ == "__main__":
    main()
