from __future__ import annotations

import json
import re
import shutil
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
from pathlib import Path
from typing import Any

import requests


API_KEY = "D9Tsqw4ZFYskLNYQFVkd"
WORKSPACE = "fhacks-hx0tb"
PROJECT = "manhwa-detect"

OUTPUT_ROOT = Path(r"D:\detect_bubble_dataset\roboflow_originals")
IMAGES_ROOT = OUTPUT_ROOT / "images"
LABELS_ROOT = OUTPUT_ROOT / "labels"
SPLITS_ROOT = OUTPUT_ROOT / "splits"
DOWNLOAD_CACHE_ROOT = OUTPUT_ROOT / "_original_cache"
EXPORT_ROOT = Path(r"D:\detect_bubble_dataset\roboflow_downloads\yolov8")
EXPORT_IMAGES_ROOT = EXPORT_ROOT / "valid" / "images"
EXPORT_LABELS_ROOT = EXPORT_ROOT / "valid" / "labels"
MAX_WORKERS = 20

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


def slugify(value: str) -> str:
    value = re.sub(r"[^0-9A-Za-z._-]+", "_", value)
    return value.strip("._") or "image"


def normalize_export_prefix(name: str) -> str:
    stem = name.split(".rf.")[0]
    if stem.endswith("_png"):
        return stem[:-4] + ".png"
    if stem.endswith("_jpg"):
        return stem[:-4] + ".jpg"
    if stem.endswith("_jpeg"):
        return stem[:-5] + ".jpeg"
    if stem.endswith("_webp"):
        return stem[:-5] + ".webp"
    return stem


def ensure_empty_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def rf_get_json(url: str, method: str = "GET", body: dict[str, Any] | None = None) -> dict[str, Any]:
    if method == "POST":
        response = requests.post(url, json=body or {}, timeout=120)
    else:
        response = requests.get(url, timeout=120)
    response.raise_for_status()
    payload = response.json()
    if "error" in payload:
        raise RuntimeError(f"Roboflow API error for {url}: {payload['error']}")
    return payload


def download_binary(url: str) -> bytes:
    response = requests.get(url, timeout=240)
    response.raise_for_status()
    return response.content


def load_project_meta() -> dict[str, Any]:
    return rf_get_json(f"https://api.roboflow.com/{WORKSPACE}/{PROJECT}?api_key={API_KEY}")["project"]


def list_search_results() -> list[dict[str, Any]]:
    url = f"https://api.roboflow.com/{WORKSPACE}/{PROJECT}/search?api_key={API_KEY}"
    offset = 0
    total = None
    results: list[dict[str, Any]] = []
    while total is None or offset < total:
        payload = rf_get_json(
            url,
            method="POST",
            body={"offset": offset, "limit": 250, "fields": ["id", "name", "created", "split"]},
        )
        page = payload.get("results") or []
        total = int(payload.get("total") or len(page))
        results.extend(page)
        offset += len(page)
        print(f"[RoboflowOriginals] search {min(offset, total)}/{total}", flush=True)
        if not page:
            break
    return results


def fetch_image_metadata(stub: dict[str, Any]) -> dict[str, Any]:
    image_id = stub["id"]
    url = f"https://api.roboflow.com/{WORKSPACE}/{PROJECT}/images/{image_id}?api_key={API_KEY}"
    payload = rf_get_json(url)
    image = payload["image"]
    return {
        "id": image["id"],
        "name": image["name"],
        "owner": image.get("owner"),
        "created": image["created"],
        "split": image.get("split") or stub.get("split") or "valid",
        "width": int(image["annotation"]["width"]),
        "height": int(image["annotation"]["height"]),
        "original_url": image["urls"]["original"],
    }


def load_export_items() -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for image_path in sorted(EXPORT_IMAGES_ROOT.iterdir()):
        if not image_path.is_file():
            continue
        label_path = EXPORT_LABELS_ROOT / f"{image_path.stem}.txt"
        if not label_path.exists():
            continue
        normalized_name = normalize_export_prefix(image_path.name)
        items.append(
            {
                "export_name": image_path.name,
                "normalized_name": normalized_name,
                "image_path": image_path,
                "label_path": label_path,
            }
        )
    if not items:
        raise RuntimeError(f"No export items found in {EXPORT_IMAGES_ROOT}")
    return items


def parse_yolo_label_count(label_path: Path) -> int:
    text = label_path.read_text(encoding="utf-8").strip()
    if not text:
        return 0
    return len([line for line in text.splitlines() if line.strip()])


def assign_export_items(
    export_items: list[dict[str, Any]],
    metadata_index: dict[str, list[dict[str, Any]]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    grouped_exports: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in export_items:
        grouped_exports[item["normalized_name"]].append(item)

    assignments: list[dict[str, Any]] = []
    unmatched: list[dict[str, Any]] = []

    for normalized_name, items in grouped_exports.items():
        metas = list(metadata_index.get(normalized_name) or [])
        for idx, item in enumerate(items):
            meta = metas[idx] if idx < len(metas) else (metas[-1] if metas else None)
            assigned = dict(item)
            assigned["meta"] = meta
            if meta is None:
                unmatched.append(assigned)
            assignments.append(assigned)

    assignments.sort(key=lambda item: item["export_name"])
    unmatched.sort(key=lambda item: item["export_name"])
    return assignments, unmatched


def write_cached_original(meta: dict[str, Any]) -> dict[str, Any]:
    original_url = meta["original_url"]
    digest = sha256(original_url.encode("utf-8")).hexdigest()
    ext = Path(meta["name"]).suffix.lower() or ".jpg"
    cache_path = DOWNLOAD_CACHE_ROOT / f"{digest[:16]}{ext}"
    if not cache_path.exists():
        cache_path.write_bytes(download_binary(original_url))
    content_hash = sha256(cache_path.read_bytes()).hexdigest()
    return {
        "meta_id": meta["id"],
        "cache_path": str(cache_path),
        "content_hash": content_hash,
    }


def write_dataset_item(item: dict[str, Any], cache_lookup: dict[str, dict[str, Any]]) -> dict[str, Any]:
    export_name = item["export_name"]
    export_image = item["image_path"]
    export_label = item["label_path"]
    export_stem = Path(export_name).stem
    meta = item.get("meta")

    if meta is not None and meta["id"] in cache_lookup:
        cache_path = Path(cache_lookup[meta["id"]]["cache_path"])
        source_type = "original"
        content_hash = cache_lookup[meta["id"]]["content_hash"]
        ext = cache_path.suffix.lower() or export_image.suffix.lower() or ".jpg"
        target_name = f"{export_stem}__orig{ext}"
        shutil.copy2(cache_path, IMAGES_ROOT / target_name)
        width = meta["width"]
        height = meta["height"]
    else:
        source_type = "export_fallback"
        content_hash = sha256(export_image.read_bytes()).hexdigest()
        target_name = export_name
        shutil.copy2(export_image, IMAGES_ROOT / target_name)
        from PIL import Image  # lazy import

        with Image.open(export_image) as image:
            width, height = image.size

    target_stem = Path(target_name).stem
    shutil.copy2(export_label, LABELS_ROOT / f"{target_stem}.txt")
    split = meta["split"] if meta else "valid"
    return {
        "file_name": target_name,
        "stem": target_stem,
        "width": width,
        "height": height,
        "split": split if split in {"train", "valid", "test"} else "valid",
        "source_type": source_type,
        "source_rf_id": meta["id"] if meta else None,
        "source_rf_name": meta["name"] if meta else None,
        "source_url": meta["original_url"] if meta else None,
        "sha256": content_hash,
        "label_count": parse_yolo_label_count(export_label),
        "export_name": export_name,
        "normalized_name": item["normalized_name"],
    }


def build_coco(records: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    coco_images = []
    coco_annotations = []
    next_ann_id = 1
    for image_id, record in enumerate(records, start=1):
        coco_images.append(
            {
                "id": image_id,
                "file_name": record["file_name"],
                "width": record["width"],
                "height": record["height"],
                "split": record["split"],
                "rf_id": record["source_rf_id"],
                "rf_name": record["source_rf_name"],
                "source_url": record["source_url"],
                "source_type": record["source_type"],
                "sha256": record["sha256"],
                "export_name": record["export_name"],
            }
        )
        label_path = LABELS_ROOT / f"{record['stem']}.txt"
        text = label_path.read_text(encoding="utf-8").strip()
        if not text:
            continue
        for line in text.splitlines():
            parts = line.strip().split()
            if len(parts) != 5:
                continue
            class_id = int(float(parts[0]))
            cx = float(parts[1]) * record["width"]
            cy = float(parts[2]) * record["height"]
            w = float(parts[3]) * record["width"]
            h = float(parts[4]) * record["height"]
            x = cx - w / 2.0
            y = cy - h / 2.0
            coco_annotations.append(
                {
                    "id": next_ann_id,
                    "image_id": image_id,
                    "category_id": class_id,
                    "bbox": [round(x, 4), round(y, 4), round(w, 4), round(h, 4)],
                    "area": round(w * h, 4),
                    "iscrowd": 0,
                }
            )
            next_ann_id += 1
    return coco_images, coco_annotations


def main() -> None:
    ensure_empty_dir(OUTPUT_ROOT)
    for path in [IMAGES_ROOT, LABELS_ROOT, SPLITS_ROOT, DOWNLOAD_CACHE_ROOT]:
        path.mkdir(parents=True, exist_ok=True)

    project_meta = load_project_meta()
    export_items = load_export_items()
    search_results = list_search_results()
    unique_stubs: dict[str, dict[str, Any]] = {}
    for stub in search_results:
        unique_stubs.setdefault(stub["id"], stub)
    print(
        f"[RoboflowOriginals] unique search stubs {len(unique_stubs)} from {len(search_results)} rows",
        flush=True,
    )
    metadata_list = []
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = [executor.submit(fetch_image_metadata, stub) for stub in unique_stubs.values()]
        for idx, future in enumerate(as_completed(futures), start=1):
            metadata_list.append(future.result())
            if idx % 100 == 0 or idx == len(unique_stubs):
                print(f"[RoboflowOriginals] metadata {idx}/{len(unique_stubs)}", flush=True)

    metadata_index = defaultdict(list)
    for meta in metadata_list:
        metadata_index[meta["name"]].append(meta)
    for metas in metadata_index.values():
        metas.sort(key=lambda item: (item["created"], item["id"]))
    assignments, unmatched = assign_export_items(export_items, metadata_index)

    print(
        f"[RoboflowOriginals] export items {len(export_items)} | matched {len(assignments) - len(unmatched)} | unmatched {len(unmatched)}",
        flush=True,
    )

    unique_metas = {}
    for item in assignments:
        meta = item.get("meta")
        if meta is not None:
            unique_metas[meta["id"]] = meta

    cache_lookup: dict[str, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = [executor.submit(write_cached_original, meta) for meta in unique_metas.values()]
        for idx, future in enumerate(as_completed(futures), start=1):
            result = future.result()
            cache_lookup[result["meta_id"]] = result
            if idx % 100 == 0 or idx == len(unique_metas):
                print(f"[RoboflowOriginals] original cache {idx}/{len(unique_metas)}", flush=True)

    records: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = [executor.submit(write_dataset_item, item, cache_lookup) for item in assignments]
        for idx, future in enumerate(as_completed(futures), start=1):
            records.append(future.result())
            if idx % 100 == 0 or idx == len(assignments):
                print(f"[RoboflowOriginals] materialized {idx}/{len(assignments)}", flush=True)

    records.sort(key=lambda item: item["file_name"])
    split_to_files: dict[str, list[str]] = {"train": [], "valid": [], "test": []}
    for record in records:
        split_to_files[record["split"]].append(record["file_name"])

    for split, file_names in split_to_files.items():
        (SPLITS_ROOT / f"{split}.txt").write_text(
            "\n".join((IMAGES_ROOT / name).as_posix() for name in file_names),
            encoding="utf-8",
        )

    yaml_text = (
        f"path: {OUTPUT_ROOT.as_posix()}\n"
        "train: splits/train.txt\n"
        "val: splits/valid.txt\n"
        "test: splits/test.txt\n"
        "names:\n"
        + "\n".join(f"  {idx}: {name}" for idx, name in enumerate(CLASS_NAMES))
        + "\n"
    )
    (OUTPUT_ROOT / "data.yaml").write_text(yaml_text, encoding="utf-8")

    coco_images, coco_annotations = build_coco(records)
    (OUTPUT_ROOT / "_annotations.coco.json").write_text(
        json.dumps(
            {
                "info": {
                    "description": "Roboflow detection dataset with originals where API exposed source files",
                    "project": f"{WORKSPACE}/{PROJECT}",
                },
                "licenses": [],
                "images": coco_images,
                "annotations": coco_annotations,
                "categories": [{"id": idx, "name": name, "supercategory": "bubbles"} for idx, name in enumerate(CLASS_NAMES)],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    source_counter = Counter(record["source_type"] for record in records)
    unmatched_names = [item["export_name"] for item in unmatched]
    (OUTPUT_ROOT / "metadata.json").write_text(
        json.dumps(
            {
                "workspace": WORKSPACE,
                "project": PROJECT,
                "project_images_reported": int(project_meta["images"]),
                "export_items": len(export_items),
                "records_written": len(records),
                "search_rows": len(search_results),
                "search_unique_names": len(metadata_index),
                "search_unique_originals": len(metadata_list),
                "matched_items": len(records) - len(unmatched),
                "unmatched_items": len(unmatched),
                "source_counter": dict(source_counter),
                "class_counts": project_meta["classes"],
                "colors": project_meta["colors"],
                "unmatched_export_names": unmatched_names,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(
        json.dumps(
            {
                "export_items": len(export_items),
                "records_written": len(records),
                "matched_items": len(records) - len(unmatched),
                "unmatched_items": len(unmatched),
                "source_counter": dict(source_counter),
                "annotations": len(coco_annotations),
                "output": str(OUTPUT_ROOT),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
