from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


TARGET_CLASSES = {"speech", "square", "thought", "radio"}
PAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}


@dataclass
class RefinedBubble:
    bubble_id: int
    class_name: str
    confidence: float
    bbox: tuple[int, int, int, int]
    roi_rect: tuple[int, int, int, int]
    outer_mask: np.ndarray
    usable_mask: np.ndarray
    score: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Standalone experiment for refining bubble boundaries without touching the main app."
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Folder with stitched pages or a single image file.",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Folder for preview artifacts.",
    )
    parser.add_argument(
        "--model",
        default=str(Path("manhwa_models") / "manhwa_detect_v4_medium.pt"),
        help="Path to detection model.",
    )
    parser.add_argument(
        "--pages",
        nargs="*",
        default=None,
        help="Optional page filenames to process. By default processes all supported images.",
    )
    parser.add_argument(
        "--limit-crops",
        type=int,
        default=12,
        help="Max number of crop cards per page in the contact sheet.",
    )
    return parser.parse_args()


def list_pages(input_path: Path, explicit_pages: list[str] | None) -> list[Path]:
    if input_path.is_file():
        return [input_path]

    if explicit_pages:
        pages = [input_path / name for name in explicit_pages]
        return [p for p in pages if p.exists()]

    return sorted(
        p for p in input_path.iterdir()
        if p.is_file() and p.suffix.lower() in PAGE_EXTENSIONS
    )


def ensure_odd(value: int) -> int:
    value = max(3, int(value))
    if value % 2 == 0:
        value += 1
    return value


def clip_rect(x: int, y: int, w: int, h: int, width: int, height: int) -> tuple[int, int, int, int]:
    x = max(0, min(x, width - 1))
    y = max(0, min(y, height - 1))
    w = max(1, min(w, width - x))
    h = max(1, min(h, height - y))
    return x, y, w, h


def biggest_connected_component(mask: np.ndarray, seed_mask: np.ndarray | None = None) -> np.ndarray:
    if mask.dtype != np.uint8:
        mask = mask.astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num_labels <= 1:
        return mask

    best_label = 0
    best_score = -1.0
    seed_labels: set[int] = set()

    if seed_mask is not None and np.any(seed_mask > 0):
        touched = labels[seed_mask > 0]
        seed_labels = {int(v) for v in touched if int(v) != 0}

    for label in range(1, num_labels):
        area = float(stats[label, cv2.CC_STAT_AREA])
        if area <= 0:
            continue
        bonus = 1_000_000.0 if label in seed_labels else 0.0
        score = bonus + area
        if score > best_score:
            best_score = score
            best_label = label

    out = np.zeros_like(mask)
    out[labels == best_label] = 255
    return out


def fill_holes(mask: np.ndarray) -> np.ndarray:
    h, w = mask.shape[:2]
    flood = mask.copy()
    flood_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
    cv2.floodFill(flood, flood_mask, (0, 0), 255)
    inv = cv2.bitwise_not(flood)
    return cv2.bitwise_or(mask, inv)


def build_grabcut_mask(roi_bgr: np.ndarray, bbox_local: tuple[int, int, int, int], class_name: str) -> tuple[np.ndarray, np.ndarray]:
    h, w = roi_bgr.shape[:2]
    bx, by, bw, bh = bbox_local

    mask = np.full((h, w), cv2.GC_PR_BGD, dtype=np.uint8)
    border = max(4, int(min(w, h) * 0.04))
    mask[:border, :] = cv2.GC_BGD
    mask[-border:, :] = cv2.GC_BGD
    mask[:, :border] = cv2.GC_BGD
    mask[:, -border:] = cv2.GC_BGD

    dilate = int(max(10, min(bw, bh) * 0.10))
    px = max(0, bx - dilate)
    py = max(0, by - dilate)
    px2 = min(w, bx + bw + dilate)
    py2 = min(h, by + bh + dilate)
    mask[py:py2, px:px2] = cv2.GC_PR_FGD

    seed_mask = np.zeros((h, w), dtype=np.uint8)
    cx = bx + bw / 2.0
    cy = by + bh / 2.0
    rx = max(8, int(bw * (0.24 if class_name == "thought" else 0.28)))
    ry = max(8, int(bh * (0.24 if class_name == "thought" else 0.28)))
    cv2.ellipse(seed_mask, (int(round(cx)), int(round(cy))), (rx, ry), 0, 0, 360, 255, -1)
    mask[seed_mask > 0] = cv2.GC_FGD

    bgd = np.zeros((1, 65), np.float64)
    fgd = np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(roi_bgr, mask, None, bgd, fgd, 4, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        fallback = np.zeros((h, w), dtype=np.uint8)
        fallback[py:py2, px:px2] = 255
        return fallback, seed_mask

    fg_mask = np.where(
        (mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD),
        255,
        0,
    ).astype(np.uint8)
    return fg_mask, seed_mask


def refine_outer_mask(
    roi_bgr: np.ndarray,
    bbox_local: tuple[int, int, int, int],
    class_name: str,
) -> tuple[np.ndarray, float]:
    fg_mask, seed_mask = build_grabcut_mask(roi_bgr, bbox_local, class_name)
    bx, by, bw, bh = bbox_local
    h, w = roi_bgr.shape[:2]

    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 40, 120)
    if np.any(edges):
        close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, close_kernel, iterations=1)

    flood_seed = fg_mask.copy()
    if np.sum(flood_seed > 0) < 24:
        flood_seed = seed_mask.copy()

    candidate = biggest_connected_component(flood_seed, seed_mask=seed_mask)

    close_k = ensure_odd(max(9, int(min(bw, bh) * 0.10)))
    open_k = ensure_odd(max(5, int(min(bw, bh) * 0.05)))
    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_k, close_k))
    open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_k, open_k))

    candidate = cv2.morphologyEx(candidate, cv2.MORPH_CLOSE, close_kernel, iterations=1)
    candidate = fill_holes(candidate)
    candidate = cv2.morphologyEx(candidate, cv2.MORPH_OPEN, open_kernel, iterations=1)

    edge_penalty = 0.0
    if np.any(edges > 0):
        ring = cv2.morphologyEx(candidate, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
        ring_pixels = max(1, int(np.sum(ring > 0)))
        edge_hits = int(np.sum((ring > 0) & (edges > 0)))
        edge_penalty = edge_hits / ring_pixels

    bbox_area = float(max(1, bw * bh))
    mask_area = float(np.sum(candidate > 0))
    coverage = min(mask_area / bbox_area, 3.0)

    seed_cover = 0.0
    if np.any(seed_mask > 0):
        seed_cover = float(np.sum((candidate > 0) & (seed_mask > 0))) / float(np.sum(seed_mask > 0))

    aspect = mask_area / float(max(1, w * h))
    score = (seed_cover * 0.55) + (min(coverage, 1.25) * 0.35) - (edge_penalty * 0.20) - (aspect * 0.05)

    return candidate, max(0.0, min(1.0, score))


def build_usable_mask(class_name: str, outer_mask: np.ndarray, bbox_local: tuple[int, int, int, int]) -> np.ndarray:
    bx, by, bw, bh = bbox_local
    min_dim = max(1, min(bw, bh))

    if class_name == "thought":
        erode_r = max(8, int(min_dim * 0.11))
        close_r = max(9, int(min_dim * 0.10))
    elif class_name == "square":
        erode_r = max(5, int(min_dim * 0.06))
        close_r = max(7, int(min_dim * 0.07))
    else:
        erode_r = max(6, int(min_dim * 0.08))
        close_r = max(9, int(min_dim * 0.09))

    usable = outer_mask.copy()
    erode_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ensure_odd(erode_r), ensure_odd(erode_r)))
    usable = cv2.erode(usable, erode_kernel, iterations=1)
    usable = biggest_connected_component(usable)

    if np.sum(usable > 0) < 20:
        usable = outer_mask.copy()

    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ensure_odd(close_r), ensure_odd(close_r)))
    usable = cv2.morphologyEx(usable, cv2.MORPH_CLOSE, close_kernel, iterations=1)
    usable = fill_holes(usable)

    return usable


def refine_bubble(page_bgr: np.ndarray, bubble) -> RefinedBubble | None:
    class_name = str(getattr(bubble, "class_name", "") or "").strip().lower()
    if class_name not in TARGET_CLASSES:
        return None

    height, width = page_bgr.shape[:2]
    bx = int(round(getattr(bubble, "x", 0)))
    by = int(round(getattr(bubble, "y", 0)))
    bw = int(round(getattr(bubble, "w", 1)))
    bh = int(round(getattr(bubble, "h", 1)))
    bx, by, bw, bh = clip_rect(bx, by, bw, bh, width, height)

    expand_x = int(max(18, bw * 0.28))
    expand_y = int(max(18, bh * 0.28))
    rx = max(0, bx - expand_x)
    ry = max(0, by - expand_y)
    rx2 = min(width, bx + bw + expand_x)
    ry2 = min(height, by + bh + expand_y)
    rw = max(1, rx2 - rx)
    rh = max(1, ry2 - ry)

    roi = page_bgr[ry:ry2, rx:rx2].copy()
    bbox_local = (bx - rx, by - ry, bw, bh)
    outer_mask, score = refine_outer_mask(roi, bbox_local, class_name)
    usable_mask = build_usable_mask(class_name, outer_mask, bbox_local)

    return RefinedBubble(
        bubble_id=int(getattr(bubble, "id", -1)),
        class_name=class_name,
        confidence=float(getattr(bubble, "confidence", 0.0)),
        bbox=(bx, by, bw, bh),
        roi_rect=(rx, ry, rw, rh),
        outer_mask=outer_mask,
        usable_mask=usable_mask,
        score=float(score),
    )


def draw_mask_contours(target_bgr: np.ndarray, refined: RefinedBubble, color_outer: tuple[int, int, int], color_usable: tuple[int, int, int]) -> None:
    rx, ry, _, _ = refined.roi_rect
    for mask, color, thickness in (
        (refined.outer_mask, color_outer, 2),
        (refined.usable_mask, color_usable, 2),
    ):
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        shifted = [c + np.array([[[rx, ry]]], dtype=np.int32) for c in contours]
        cv2.drawContours(target_bgr, shifted, -1, color, thickness)


def create_page_overlay(page_bgr: np.ndarray, refined_items: Iterable[RefinedBubble]) -> np.ndarray:
    overlay = page_bgr.copy()
    for refined in refined_items:
        bx, by, bw, bh = refined.bbox
        cv2.rectangle(overlay, (bx, by), (bx + bw, by + bh), (45, 75, 255), 2)
        draw_mask_contours(overlay, refined, color_outer=(40, 220, 40), color_usable=(0, 220, 255))
    return overlay


def fit_preview(image_bgr: np.ndarray, max_width: int = 1200, max_height: int = 5000) -> np.ndarray:
    h, w = image_bgr.shape[:2]
    scale = min(max_width / max(1, w), max_height / max(1, h), 1.0)
    if scale >= 1.0:
        return image_bgr
    new_size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
    return cv2.resize(image_bgr, new_size, interpolation=cv2.INTER_AREA)


def mask_to_rgba(mask: np.ndarray, color: tuple[int, int, int, int]) -> Image.Image:
    rgba = np.zeros((mask.shape[0], mask.shape[1], 4), dtype=np.uint8)
    rgba[mask > 0] = color
    return Image.fromarray(rgba, mode="RGBA")


def get_font(size: int) -> ImageFont.ImageFont:
    candidates = [
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/segoeui.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def crop_card(page_bgr: np.ndarray, refined: RefinedBubble) -> Image.Image:
    rx, ry, rw, rh = refined.roi_rect
    roi_rgb = cv2.cvtColor(page_bgr[ry:ry + rh, rx:rx + rw], cv2.COLOR_BGR2RGB)
    base = Image.fromarray(roi_rgb).convert("RGBA")
    base.alpha_composite(mask_to_rgba(refined.outer_mask, (30, 220, 30, 80)))
    base.alpha_composite(mask_to_rgba(refined.usable_mask, (0, 220, 255, 95)))

    draw = ImageDraw.Draw(base)
    font = get_font(max(14, int(min(base.size) * 0.08)))
    bx, by, bw, bh = refined.bbox
    box_local = (
        bx - rx,
        by - ry,
        bx - rx + bw,
        by - ry + bh,
    )
    draw.rectangle(box_local, outline=(255, 90, 60, 255), width=3)
    label = f"id {refined.bubble_id}  {refined.class_name}  score {refined.score:.2f}"
    tw, th = draw.textbbox((0, 0), label, font=font)[2:]
    draw.rounded_rectangle((8, 8, 20 + tw, 16 + th), radius=8, fill=(0, 0, 0, 170))
    draw.text((14, 11), label, fill=(255, 255, 255, 255), font=font)
    return base.convert("RGB")


def create_contact_sheet(page_bgr: np.ndarray, refined_items: list[RefinedBubble], limit: int) -> Image.Image:
    selected = sorted(
        refined_items,
        key=lambda item: (item.class_name != "thought", item.score, item.confidence),
        reverse=True,
    )[:limit]

    cards: list[Image.Image] = []
    for item in selected:
        card = crop_card(page_bgr, item)
        thumb_h = 340
        scale = thumb_h / max(1, card.size[1])
        new_size = (max(180, int(round(card.size[0] * scale))), thumb_h)
        cards.append(card.resize(new_size, Image.Resampling.LANCZOS))

    if not cards:
        return Image.new("RGB", (800, 220), (28, 28, 28))

    gap = 20
    columns = 2
    rows = math.ceil(len(cards) / columns)
    cell_w = max(card.size[0] for card in cards)
    cell_h = max(card.size[1] for card in cards)
    title_h = 56
    sheet = Image.new(
        "RGB",
        (gap + columns * (cell_w + gap), title_h + gap + rows * (cell_h + gap)),
        (24, 24, 28),
    )
    draw = ImageDraw.Draw(sheet)
    title_font = get_font(28)
    draw.text((gap, 12), "Experimental bubble boundary preview", fill=(240, 240, 240), font=title_font)

    for idx, card in enumerate(cards):
        col = idx % columns
        row = idx // columns
        x = gap + col * (cell_w + gap)
        y = title_h + gap + row * (cell_h + gap)
        sheet.paste(card, (x, y))

    return sheet


def write_page_artifacts(page_path: Path, page_bgr: np.ndarray, refined_items: list[RefinedBubble], output_dir: Path, limit_crops: int) -> dict:
    page_name = page_path.stem
    overlay = create_page_overlay(page_bgr, refined_items)
    overlay_small = fit_preview(overlay)
    overlay_path = output_dir / f"{page_name}_overlay.png"
    cv2.imwrite(str(overlay_path), overlay_small)

    contact = create_contact_sheet(page_bgr, refined_items, limit=limit_crops)
    contact_path = output_dir / f"{page_name}_crops.png"
    contact.save(contact_path)

    meta = {
        "page": page_path.name,
        "refined_count": len(refined_items),
        "classes": {},
        "items": [],
        "overlay_path": str(overlay_path),
        "contact_path": str(contact_path),
    }

    for item in refined_items:
        meta["classes"].setdefault(item.class_name, 0)
        meta["classes"][item.class_name] += 1
        meta["items"].append(
            {
                "id": item.bubble_id,
                "class_name": item.class_name,
                "confidence": round(item.confidence, 4),
                "bbox": list(item.bbox),
                "roi_rect": list(item.roi_rect),
                "score": round(item.score, 4),
                "outer_area": int(np.sum(item.outer_mask > 0)),
                "usable_area": int(np.sum(item.usable_mask > 0)),
            }
        )

    return meta


def main() -> None:
    args = parse_args()
    input_path = Path(args.input)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    pages = list_pages(input_path, args.pages)
    if not pages:
        raise SystemExit("No pages found for experiment.")

    from utils.detector import BubbleDetector

    detector = BubbleDetector(str(Path(args.model)))
    summary = {"input": str(input_path), "pages": []}

    for page_path in pages:
        page_bgr = cv2.imread(str(page_path))
        if page_bgr is None:
            continue

        bubbles = detector.detect(str(page_path))
        refined_items: list[RefinedBubble] = []
        for bubble in bubbles:
            refined = refine_bubble(page_bgr, bubble)
            if refined is not None:
                refined_items.append(refined)

        page_meta = write_page_artifacts(
            page_path=page_path,
            page_bgr=page_bgr,
            refined_items=refined_items,
            output_dir=output_dir,
            limit_crops=args.limit_crops,
        )
        summary["pages"].append(page_meta)
        print(
            f"[preview] {page_path.name}: refined={len(refined_items)} "
            f"overlay={page_meta['overlay_path']}"
        )

    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[preview] summary -> {summary_path}")


if __name__ == "__main__":
    main()
