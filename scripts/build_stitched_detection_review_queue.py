from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.text_detector.detector import YoloTextDetector
from scripts.build_detection_expansion_v2 import (
    CROP_MARGIN,
    MODEL_PATH,
    PROBLEM_PAGES_ROOT,
    detections_from_page,
    log,
)
from utils.detector import BubbleDetector


OUTPUT_ROOT = Path(r"D:\detect_bubble_dataset\stitched_review_queue_v1")
PREVIEW_ROOT = OUTPUT_ROOT / "previews"
MANIFEST_PATH = OUTPUT_ROOT / "candidates.json"


def ensure_dirs() -> None:
    PREVIEW_ROOT.mkdir(parents=True, exist_ok=True)


def preview_bounds(
    image_w: int,
    image_h: int,
    x: float,
    y: float,
    w: float,
    h: float,
    min_size: int = 640,
    margin: int = CROP_MARGIN * 2,
) -> tuple[int, int, int, int]:
    x1 = int(max(0, x - margin))
    y1 = int(max(0, y - margin))
    x2 = int(min(image_w, x + w + margin))
    y2 = int(min(image_h, y + h + margin))

    crop_w = x2 - x1
    crop_h = y2 - y1

    if crop_w < min_size:
        extra = min_size - crop_w
        left = extra // 2
        right = extra - left
        x1 = max(0, x1 - left)
        x2 = min(image_w, x2 + right)
        if x2 - x1 < min_size:
            x1 = max(0, x2 - min_size)
            x2 = min(image_w, x1 + min_size)

    if crop_h < min_size:
        extra = min_size - crop_h
        top = extra // 2
        bottom = extra - top
        y1 = max(0, y1 - top)
        y2 = min(image_h, y2 + bottom)
        if y2 - y1 < min_size:
            y1 = max(0, y2 - min_size)
            y2 = min(image_h, y1 + min_size)

    return x1, y1, x2, y2


def text_hits_for_box(text_detector: YoloTextDetector, image_bgr, box) -> int:
    h, w = image_bgr.shape[:2]
    x1, y1, x2, y2 = preview_bounds(w, h, box.x, box.y, box.w, box.h, min_size=320, margin=CROP_MARGIN)
    crop = image_bgr[y1:y2, x1:x2].copy()
    detections = text_detector.detect(crop, is_crop=True)
    return len(detections)


def draw_preview(image_bgr, box, bounds: tuple[int, int, int, int]):
    x1, y1, x2, y2 = bounds
    crop = image_bgr[y1:y2, x1:x2].copy()
    rel_x1 = int(round(box.x - x1))
    rel_y1 = int(round(box.y - y1))
    rel_x2 = int(round(box.x + box.w - x1))
    rel_y2 = int(round(box.y + box.h - y1))
    cv2.rectangle(crop, (rel_x1, rel_y1), (rel_x2, rel_y2), (0, 255, 0), 3)
    cv2.putText(
        crop,
        f"{box.class_name} {box.confidence or 0:.2f}",
        (max(6, rel_x1), max(24, rel_y1 - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )
    return crop


def build_queue() -> dict[str, int]:
    ensure_dirs()
    detector = BubbleDetector(str(MODEL_PATH))
    text_detector = YoloTextDetector(use_gpu=True, use_refinement=False, refiner_type="algo")

    candidates: list[dict] = []
    page_paths = sorted(PROBLEM_PAGES_ROOT.rglob("*.png"))
    candidate_id = 1

    for page_index, page_path in enumerate(page_paths, start=1):
        image_bgr = cv2.imread(str(page_path))
        if image_bgr is None:
            continue
        image_h, image_w = image_bgr.shape[:2]
        detections = detections_from_page(detector, page_path)
        for det_index, box in enumerate(detections, start=1):
            hits = text_hits_for_box(text_detector, image_bgr, box)
            bounds = preview_bounds(image_w, image_h, box.x, box.y, box.w, box.h)
            preview = draw_preview(image_bgr, box, bounds)
            preview_name = f"{candidate_id:06d}_{page_path.parent.name}_{page_path.stem}_{det_index:03d}.png"
            preview_path = PREVIEW_ROOT / preview_name
            cv2.imwrite(str(preview_path), preview)

            candidates.append(
                {
                    "candidate_id": candidate_id,
                    "page_path": str(page_path),
                    "source_group": page_path.parent.name,
                    "preview_path": str(preview_path),
                    "bbox_xywh": [float(box.x), float(box.y), float(box.w), float(box.h)],
                    "class_id": box.class_id,
                    "class_name": box.class_name,
                    "confidence": float(box.confidence or 0.0),
                    "text_hits": hits,
                    "recommended_action": "delete" if hits == 0 else "keep",
                    "page_size": [image_w, image_h],
                    "preview_bounds": list(bounds),
                }
            )
            candidate_id += 1

        if page_index % 10 == 0 or page_index == len(page_paths):
            log(f"review queue pages processed: {page_index}/{len(page_paths)}")

    MANIFEST_PATH.write_text(json.dumps(candidates, ensure_ascii=False, indent=2), encoding="utf-8")
    summary = {
        "pages": len(page_paths),
        "candidates": len(candidates),
        "manifest": str(MANIFEST_PATH),
        "preview_root": str(PREVIEW_ROOT),
    }
    (OUTPUT_ROOT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> int:
    summary = build_queue()
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
