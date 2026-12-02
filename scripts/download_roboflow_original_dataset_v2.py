from __future__ import annotations

import json
import os
import re
import shutil
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests


API_KEY = "D9Tsqw4ZFYskLNYQFVkd"
WORKSPACE = "fhacks-hx0tb"
PROJECT = "manhwa-detect"
VERSION = 8
OUTPUT_ROOT = Path(r"D:\detect_bubble_dataset\original_roboflow_api")
SEARCH_LIMIT = 100
MAX_SWEEPS = 12
DETAIL_WORKERS = 24
DOWNLOAD_WORKERS = 24
TIMEOUT = 60

CLASS_NAMES = [
    "background",
    "logo",
    "logo_end",
    "radio",
    "screams",
    "sfx",
    "speech",
    "speech_background",
    "square",
    "system",
    "thought",
    "watermark",
]


def log(msg: str) -> None:
    print(f"[roboflow-originals] {msg}", flush=True)


def api_get(url: str) -> dict[str, Any]:
    response = requests.get(url, timeout=TIMEOUT)
    response.raise_for_status()
    data = response.json()
    if isinstance(data, dict) and data.get("error"):
        raise RuntimeError(data["error"])
    return data


def api_post(url: str, payload: dict[str, Any]) -> dict[str, Any]:
    response = requests.post(url, json=payload, timeout=TIMEOUT)
    response.raise_for_status()
    data = response.json()
    if isinstance(data, dict) and data.get("error"):
        raise RuntimeError(data["error"])
    return data


def sniff_extension(content: bytes, content_type: str | None, fallback_name: str) -> str:
    lower = fallback_name.lower()
    if content.startswith(b"\x89PNG\r\n\x1a\n"):
        return ".png"
    if content[:3] == b"\xff\xd8\xff":
        return ".jpg"
    if content[:4] == b"RIFF" and content[8:12] == b"WEBP":
        return ".webp"
    if content.startswith((b"GIF87a", b"GIF89a")):
        return ".gif"
    if content_type:
        content_type = content_type.lower()
        if "png" in content_type:
            return ".png"
        if "jpeg" in content_type or "jpg" in content_type:
            return ".jpg"
        if "webp" in content_type:
            return ".webp"
        if "gif" in content_type:
            return ".gif"
    ext = Path(lower).suffix
    return ext or ".png"


def sanitize_name(name: str) -> str:
    stem = Path(name).stem.strip()
    if not stem:
        stem = "image"
    stem = re.sub(r"[^\w\-.]+", "_", stem, flags=re.UNICODE)
    stem = stem.strip("._")
    return stem or "image"


def yolo_line_from_box(class_id: int, x: float, y: float, w: float, h: float, width: int, height: int) -> str:
    cx = (x + w / 2.0) / float(width)
    cy = (y + h / 2.0) / float(height)
    nw = w / float(width)
    nh = h / float(height)
    return f"{class_id} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}"


@dataclass
class ImageRecord:
    image_id: str
    original_name: str
    local_name: str
    width: int
    height: int
    split: str
    created: int | None
    original_url: str
    annotation_url: str | None
    boxes: list[dict[str, Any]]


def fetch_project_summary() -> dict[str, Any]:
    url = f"https://api.roboflow.com/{WORKSPACE}/{PROJECT}?api_key={API_KEY}"
    data = api_get(url)
    project = data["project"]
    version_info = None
    for version in data.get("versions", []):
        if int(str(version["id"]).rstrip("/").split("/")[-1]) == VERSION:
            version_info = version
            break
    if version_info is None:
        raise RuntimeError(f"Version {VERSION} not found in project metadata")
    return {
        "project_images": int(project["images"]),
        "classes": project["classes"],
        "version": version_info,
        "project": project,
    }


def gather_unique_image_rows(expected_count: int) -> list[dict[str, Any]]:
    search_url = f"https://api.roboflow.com/{WORKSPACE}/{PROJECT}/search?api_key={API_KEY}"
    seen: dict[str, dict[str, Any]] = {}
    stale_sweeps = 0

    for sweep in range(1, MAX_SWEEPS + 1):
        before = len(seen)
        offset = 0
        while True:
            payload = {"offset": offset, "limit": SEARCH_LIMIT, "fields": ["id", "name", "created"]}
            rows = api_post(search_url, payload)["results"]
            for row in rows:
                seen[row["id"]] = row
            if len(rows) < SEARCH_LIMIT:
                break
            offset += SEARCH_LIMIT
        delta = len(seen) - before
        log(f"search sweep {sweep}: unique ids {len(seen)} (+{delta})")
        if len(seen) >= expected_count:
            break
        if delta == 0:
            stale_sweeps += 1
            if stale_sweeps >= 3:
                break
        else:
            stale_sweeps = 0
        time.sleep(0.25)

    if len(seen) != expected_count:
        raise RuntimeError(
            f"Failed to enumerate full project image list: expected {expected_count}, got {len(seen)} unique ids"
        )
    return list(seen.values())


def fetch_image_detail(image_id: str) -> dict[str, Any]:
    url = f"https://api.roboflow.com/{WORKSPACE}/{PROJECT}/images/{image_id}?api_key={API_KEY}"
    return api_get(url)["image"]


def assign_unique_local_names(details: list[dict[str, Any]]) -> dict[str, str]:
    used: set[str] = set()
    result: dict[str, str] = {}
    duplicates: Counter[str] = Counter()
    for detail in sorted(details, key=lambda item: (item.get("name", ""), item["id"])):
        original_name = detail.get("name") or f"{detail['id']}.png"
        ext = Path(original_name).suffix or ".png"
        base = sanitize_name(original_name)
        candidate = f"{base}{ext}"
        if candidate in used:
            duplicates[original_name] += 1
            candidate = f"{base}__rf_{detail['id'][:8]}{ext}"
        used.add(candidate)
        result[detail["id"]] = candidate
    if duplicates:
        log(f"duplicate original names handled: {len(duplicates)}")
    return result


def download_one(record: ImageRecord, output_dir: Path) -> tuple[str, str | None]:
    target = output_dir / record.local_name
    response = requests.get(record.original_url, timeout=TIMEOUT)
    response.raise_for_status()
    content = response.content
    ext = sniff_extension(content, response.headers.get("content-type"), record.local_name)
    final_name = f"{Path(record.local_name).stem}{ext}"
    final_target = output_dir / final_name
    if final_target.name != record.local_name:
        target = final_target
    target.write_bytes(content)
    return record.image_id, target.name


def write_dataset(records: list[ImageRecord], output_root: Path) -> dict[str, Any]:
    images_dir = output_root / "images"
    labels_dir = output_root / "labels"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    id_to_final_name: dict[str, str] = {}
    with ThreadPoolExecutor(max_workers=DOWNLOAD_WORKERS) as executor:
        future_map = {executor.submit(download_one, record, images_dir): record for record in records}
        done = 0
        for future in as_completed(future_map):
            record = future_map[future]
            image_id, final_name = future.result()
            id_to_final_name[image_id] = final_name
            done += 1
            if done % 100 == 0 or done == len(records):
                log(f"downloaded {done}/{len(records)} originals")

    coco_images: list[dict[str, Any]] = []
    coco_annotations: list[dict[str, Any]] = []
    annotation_id = 1
    class_counter: Counter[str] = Counter()

    for image_idx, record in enumerate(records, start=1):
        file_name = id_to_final_name[record.image_id]
        coco_images.append(
            {
                "id": image_idx,
                "file_name": file_name,
                "width": record.width,
                "height": record.height,
                "rf_image_id": record.image_id,
                "original_name": record.original_name,
                "split": record.split,
                "created": record.created,
            }
        )

        yolo_lines: list[str] = []
        for box in record.boxes:
            label = box["label"]
            class_id = CLASS_NAMES.index(label)
            x = float(box["x"]) - float(box["width"]) / 2.0
            y = float(box["y"]) - float(box["height"]) / 2.0
            w = float(box["width"])
            h = float(box["height"])
            coco_annotations.append(
                {
                    "id": annotation_id,
                    "image_id": image_idx,
                    "category_id": class_id,
                    "bbox": [x, y, w, h],
                    "area": w * h,
                    "iscrowd": 0,
                }
            )
            yolo_lines.append(yolo_line_from_box(class_id, x, y, w, h, record.width, record.height))
            class_counter[label] += 1
            annotation_id += 1

        (labels_dir / f"{Path(file_name).stem}.txt").write_text("\n".join(yolo_lines), encoding="utf-8")

    coco = {
        "images": coco_images,
        "annotations": coco_annotations,
        "categories": [{"id": idx, "name": name, "supercategory": "bubble"} for idx, name in enumerate(CLASS_NAMES)],
    }
    (output_root / "annotations.coco.json").write_text(json.dumps(coco, ensure_ascii=False, indent=2), encoding="utf-8")

    data_yaml = "\n".join(
        [
            "path: .",
            "train: images",
            "val: images",
            f"nc: {len(CLASS_NAMES)}",
            "names:",
            *[f"  {idx}: {name}" for idx, name in enumerate(CLASS_NAMES)],
            "",
        ]
    )
    (output_root / "data.yaml").write_text(data_yaml, encoding="utf-8")

    metadata = {
        "workspace": WORKSPACE,
        "project": PROJECT,
        "version": VERSION,
        "image_count": len(records),
        "annotation_count": len(coco_annotations),
        "class_counts": dict(class_counter),
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "records": [
            {
                "rf_image_id": record.image_id,
                "original_name": record.original_name,
                "local_name": id_to_final_name[record.image_id],
                "width": record.width,
                "height": record.height,
                "split": record.split,
                "created": record.created,
                "box_count": len(record.boxes),
                "original_url": record.original_url,
            }
            for record in records
        ],
    }
    (output_root / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    return metadata


def main() -> int:
    summary = fetch_project_summary()
    expected_count = summary["project_images"]
    log(f"project reports {expected_count} images in version {VERSION}")

    if OUTPUT_ROOT.exists():
        shutil.rmtree(OUTPUT_ROOT)
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    raw_rows = gather_unique_image_rows(expected_count)
    id_set = {row["id"] for row in raw_rows}

    details: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=DETAIL_WORKERS) as executor:
        future_map = {executor.submit(fetch_image_detail, image_id): image_id for image_id in id_set}
        done = 0
        for future in as_completed(future_map):
            detail = future.result()
            details.append(detail)
            done += 1
            if done % 100 == 0 or done == len(id_set):
                log(f"fetched details {done}/{len(id_set)}")

    name_map = assign_unique_local_names(details)
    records: list[ImageRecord] = []
    for detail in details:
        annotation = detail.get("annotation") or {}
        records.append(
            ImageRecord(
                image_id=detail["id"],
                original_name=detail.get("name") or f"{detail['id']}.png",
                local_name=name_map[detail["id"]],
                width=int(annotation["width"]),
                height=int(annotation["height"]),
                split=detail.get("split") or "valid",
                created=detail.get("created"),
                original_url=detail["urls"]["original"],
                annotation_url=(detail.get("urls") or {}).get("annotation"),
                boxes=list(annotation.get("boxes") or []),
            )
        )
    records.sort(key=lambda rec: rec.local_name.lower())

    metadata = write_dataset(records, OUTPUT_ROOT)
    log(
        f"done: {metadata['image_count']} images, {metadata['annotation_count']} annotations -> "
        f"{OUTPUT_ROOT}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
