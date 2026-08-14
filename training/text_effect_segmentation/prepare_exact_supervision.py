"""Remove false background labels from PSD-derived segmentation samples.

Photoshop gives an exact difference mask for the selected editable text
layer, but it does not prove that every other pixel is text-free.  In
particular, Korean lettering baked into the source artwork remains visible
after editable text layers are hidden.  Treating the whole crop as
background therefore punishes a detector for finding real text.

This builder keeps exact foreground labels and supervises background only in
regions whose meaning is known:

* the SAM text-safe polygon when one was recorded;
* otherwise the application's bubble rectangle;
* otherwise a narrow local band around the exact rendered glyphs.

All other pixels become IGNORE.  Text-hidden bubble renders are also useful
negative samples, but only inside the same known-clean bubble region.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np

from .bubble_safe_area import polygon_mask
from .labels import IGNORE


def crop_origin(record: dict) -> tuple[int, int]:
    x0, y0, _, _ = map(int, record["bbox"])
    return max(0, x0 - 96), max(0, y0 - 96)


def rectangle_mask(shape: tuple[int, int], record: dict, *, inset: int = 4) -> np.ndarray:
    result = np.zeros(shape, dtype=np.uint8)
    frame = record.get("frame")
    if frame is None:
        return result
    origin_x, origin_y = crop_origin(record)
    x, y, width, height = map(float, frame)
    left = max(0, int(round(x - origin_x)) + inset)
    top = max(0, int(round(y - origin_y)) + inset)
    right = min(shape[1], int(round(x - origin_x + width)) - inset)
    bottom = min(shape[0], int(round(y - origin_y + height)) - inset)
    if right > left and bottom > top:
        result[top:bottom, left:right] = 1
    return result


def known_region(mask: np.ndarray, record: dict, local_radius: int = 16) -> tuple[np.ndarray, str]:
    safe_area = record.get("safe_area") or {}
    polygon = safe_area.get("polygon")
    if polygon:
        region = polygon_mask(mask.shape, polygon)
        if np.any(region):
            return region.astype(bool), "sam_safe_polygon"
    region = rectangle_mask(mask.shape, record)
    if np.any(region):
        return region.astype(bool), "bubble_frame"
    foreground = ((mask > 0) & (mask != IGNORE)).astype(np.uint8)
    diameter = local_radius * 2 + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (diameter, diameter))
    return cv2.dilate(foreground, kernel).astype(bool), "local_foreground_band"


def sanitize_positive(mask: np.ndarray, record: dict, local_radius: int = 16) -> tuple[np.ndarray, str]:
    valid, source = known_region(mask, record, local_radius)
    exact_foreground = (mask > 0) & (mask != IGNORE)
    valid |= exact_foreground
    result = mask.copy()
    result[~valid] = IGNORE
    return result, source


def clean_negative_mask(shape: tuple[int, int], record: dict) -> tuple[np.ndarray | None, str | None]:
    blank = np.zeros(shape, dtype=np.uint8)
    safe_area = record.get("safe_area") or {}
    polygon = safe_area.get("polygon")
    if polygon:
        valid = polygon_mask(shape, polygon).astype(bool)
        source = "sam_safe_polygon"
    else:
        valid = rectangle_mask(shape, record).astype(bool)
        source = "bubble_frame"
    if not np.any(valid):
        return None, None
    result = np.full(shape, IGNORE, dtype=np.uint8)
    result[valid] = 0
    return result, source


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--local-radius", type=int, default=16)
    parser.add_argument("--min-negative-valid-pixels", type=int, default=512)
    args = parser.parse_args()

    rows = json.loads((args.source / "manifest.json").read_text(encoding="utf-8"))
    images_dir, masks_dir = args.output / "images", args.output / "masks"
    images_dir.mkdir(parents=True, exist_ok=True)
    masks_dir.mkdir(parents=True, exist_ok=True)
    output_rows: list[dict] = []
    positive_rows = [row for row in rows if not row.get("negative") and row.get("variant") != "background_negative"]

    for row in positive_rows:
        old_id = str(row["id"])
        source_image = args.source / "images" / f"{old_id}.png"
        source_mask = args.source / "masks" / f"{old_id}.png"
        mask = cv2.imread(str(source_mask), cv2.IMREAD_GRAYSCALE)
        if mask is None or not source_image.exists():
            continue
        mask = np.asarray(mask).squeeze()
        sanitized, supervision = sanitize_positive(mask, row, args.local_radius)
        sample_id = f"exact_{len(output_rows):06d}"
        shutil.copy2(source_image, images_dir / f"{sample_id}.png")
        cv2.imwrite(str(masks_dir / f"{sample_id}.png"), sanitized)
        output_rows.append({
            **row,
            "id": sample_id,
            "supervision": supervision,
            "unknown_background_ignored": True,
        })

    seen_layers: set[tuple[str, str]] = set()
    negative_count = 0
    for row in positive_rows:
        key = (str(row.get("psd", "")), str(row.get("layer_id", "")))
        if key in seen_layers:
            continue
        seen_layers.add(key)
        background = Path(str(row.get("sample", ""))) / "render" / "background.png"
        image = cv2.imread(str(background), cv2.IMREAD_COLOR)
        if image is None:
            continue
        negative, supervision = clean_negative_mask(image.shape[:2], row)
        if negative is None or np.count_nonzero(negative == 0) < args.min_negative_valid_pixels:
            continue
        sample_id = f"exact_{len(output_rows):06d}"
        shutil.copy2(background, images_dir / f"{sample_id}.png")
        cv2.imwrite(str(masks_dir / f"{sample_id}.png"), negative)
        output_rows.append({
            **row,
            "id": sample_id,
            "variant": "trusted_bubble_negative",
            "augment": None,
            "effects": [],
            "negative": True,
            "supervision": supervision,
            "unknown_background_ignored": True,
            "background_source": str(background),
        })
        negative_count += 1

    (args.output / "manifest.json").write_text(json.dumps(output_rows, ensure_ascii=False, indent=2), encoding="utf-8")
    (args.output / "dataset.json").write_text(json.dumps({
        "classes": ["background", "text", "stroke", "double_stroke", "glow"],
        "source": str(args.source),
        "samples": len(output_rows),
        "positive_samples": len(output_rows) - negative_count,
        "trusted_negative_samples": negative_count,
        "unknown_background": "ignore",
        "local_radius": args.local_radius,
    }, indent=2), encoding="utf-8")
    print(json.dumps({"samples": len(output_rows), "trusted_negatives": negative_count}, indent=2))


if __name__ == "__main__":
    main()
