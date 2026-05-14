from __future__ import annotations

import csv
import hashlib
import json
import shutil
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Iterable
from urllib.parse import quote

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from application.services.bubble_mask_service import BubbleMaskService


OUTPUT_ROOT = Path(r"D:\detect_bubble_dataset")
ROBOFLOW_COCO_ROOT = OUTPUT_ROOT / "roboflow_downloads" / "coco"
LOCAL_UPDATES_ROOT = Path(r"C:\Users\1\PycharmProjects\ManhwaHelperUI\dataset_updates")
PROBLEM_PAGES_ROOT = Path(r"C:\Users\1\Desktop\datasetupd [stitched](RGB)(noise)(Level3)")

MERGED_ROOT = OUTPUT_ROOT / "merged_detection"
MERGED_IMAGES_ROOT = MERGED_ROOT / "images"
MERGED_LABELS_ROOT = MERGED_ROOT / "labels"
MERGED_SPLITS_ROOT = MERGED_ROOT / "splits"
LABEL_STUDIO_ROOT = OUTPUT_ROOT / "label_studio"
PROBLEM_IMAGES_ROOT = OUTPUT_ROOT / "problem_pages" / "images"
SEGMENTATION_ROOT = OUTPUT_ROOT / "segmentation_bubbles"

LABEL_STUDIO_DOC_ROOT = OUTPUT_ROOT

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

BUBBLEISH_CLASSES = [
    "background",
    "radio",
    "screams",
    "speech",
    "speech_background",
    "square",
    "system",
    "thought",
]

SEGMENTATION_CLASSES = [
    "radio",
    "screams",
    "speech",
    "square",
    "thought",
]

CLASS_COLORS = {
    "background": "#808080",
    "logo": "#FF00FF",
    "logo_end": "#800080",
    "radio": "#00FFFF",
    "screams": "#FF4500",
    "sfx": "#FF1493",
    "speech": "#FF0000",
    "speech_background": "#FFA500",
    "square": "#008000",
    "system": "#0000FF",
    "thought": "#FFFF00",
    "watermark": "#00CED1",
}

# Old local crop dataset mapping found in project_context.txt:
# 0 background, 1 logo, 2 logo_end, 3 radio, 4 screams, 5 speech,
# 6 speech_background, 7 square, 8 system, 9 thought
OLD_LOCAL_TO_UNIFIED = {
    0: 0,
    1: 1,
    2: 2,
    3: 3,
    4: 4,
    5: 6,
    6: 7,
    7: 8,
    8: 9,
    9: 10,
}


@dataclass
class ImageRecord:
    image_id: int
    file_name: str
    width: int
    height: int
    sha256: str
    source: str
    source_path: str
    split: str
    annotations: list[dict]


def ensure_dirs(paths: Iterable[Path]) -> None:
    for path in paths:
        path.mkdir(parents=True, exist_ok=True)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_image_size(path: Path) -> tuple[int, int]:
    with Image.open(path) as image:
        return image.size


def sanitize_stem(text: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in text)
    while "__" in cleaned:
        cleaned = cleaned.replace("__", "_")
    return cleaned.strip("_") or "image"


def deterministic_split(file_sha256: str) -> str:
    value = int(file_sha256[:8], 16) % 100
    return "val" if value < 10 else "train"


def local_file_url(path: Path) -> str:
    relative = path.relative_to(LABEL_STUDIO_DOC_ROOT).as_posix()
    return f"/data/local-files/?d={quote(relative, safe='/')}"


def rect_result(
    annotation_id: str,
    class_name: str,
    bbox_xywh: tuple[float, float, float, float],
    width: int,
    height: int,
) -> dict:
    x, y, w, h = bbox_xywh
    return {
        "id": annotation_id,
        "type": "rectanglelabels",
        "from_name": "bbox",
        "to_name": "image",
        "image_rotation": 0,
        "original_width": width,
        "original_height": height,
        "value": {
            "x": (x / width) * 100.0,
            "y": (y / height) * 100.0,
            "width": (w / width) * 100.0,
            "height": (h / height) * 100.0,
            "rotation": 0,
            "rectanglelabels": [class_name],
        },
    }


def polygon_result(
    annotation_id: str,
    class_name: str,
    polygon: list[list[float]],
    width: int,
    height: int,
    score: float,
) -> dict:
    points = [
        [(point[0] / width) * 100.0, (point[1] / height) * 100.0]
        for point in polygon
    ]
    return {
        "id": annotation_id,
        "type": "polygonlabels",
        "from_name": "poly",
        "to_name": "image",
        "original_width": width,
        "original_height": height,
        "image_rotation": 0,
        "score": float(score),
        "value": {
            "points": points,
            "closed": True,
            "polygonlabels": [class_name],
        },
    }


def write_label_studio_detection_config(path: Path) -> None:
    rect_labels = "\n".join(
        f'    <Label value="{name}" background="{CLASS_COLORS[name]}"/>'
        for name in CLASS_NAMES
    )
    content = f"""<View>
  <Header value="Bubble detection dataset"/>
  <Text name="info" value="Import JSON tasks with bbox predictions. You can correct boxes and export updated annotations."/>
  <Image name="image" value="$image" zoom="true" rotateControl="true"/>
  <RectangleLabels name="bbox" toName="image" showInline="true">
{rect_labels}
  </RectangleLabels>
</View>
"""
    path.write_text(content, encoding="utf-8")


def write_label_studio_segmentation_config(path: Path) -> None:
    rect_labels = "\n".join(
        f'    <Label value="{name}" background="{CLASS_COLORS[name]}"/>'
        for name in CLASS_NAMES
    )
    poly_labels = "\n".join(
        f'    <Label value="{name}" background="{CLASS_COLORS[name]}"/>'
        for name in BUBBLEISH_CLASSES
    )
    content = f"""<View>
  <Header value="Bubble segmentation seed dataset"/>
  <Text name="info" value="Rectangle predictions are preloaded. Draw or refine polygons for bubble-like classes."/>
  <Image name="image" value="$image" zoom="true" rotateControl="true"/>
  <RectangleLabels name="bbox" toName="image" showInline="true">
{rect_labels}
  </RectangleLabels>
  <PolygonLabels name="poly" toName="image" showInline="true">
{poly_labels}
  </PolygonLabels>
</View>
"""
    path.write_text(content, encoding="utf-8")


def write_label_studio_readme(path: Path, summary: dict) -> None:
    content = f"""# detect_bubble_dataset

## Что внутри
- `D:\\detect_bubble_dataset\\merged_detection` — объединённый detection dataset
- `D:\\detect_bubble_dataset\\segmentation_bubbles` — SAM seed dataset для сегментации bubble-классов
- `D:\\detect_bubble_dataset\\problem_pages\\images` — проблемные страницы для доразметки
- `D:\\detect_bubble_dataset\\label_studio` — готовые config/task файлы для Label Studio

## Классы
{", ".join(CLASS_NAMES)}

## Итоговая статистика
- Roboflow images: {summary['roboflow_images']}
- Local update crops kept: {summary['local_update_images_kept']}
- Local update duplicates skipped: {summary['local_update_duplicates_skipped']}
- Problem pages kept: {summary['problem_pages_kept']}
- Merged labeled images: {summary['merged_labeled_images']}
- Merged labeled annotations: {summary['merged_labeled_annotations']}
- Segmentation images: {summary['segmentation_images']}
- Segmentation annotations: {summary['segmentation_annotations']}
- Segmentation SAM ok: {summary['segmentation_source_counts'].get('sam', 0)}
- Segmentation fallback: {summary['segmentation_source_counts'].get('geometry_fallback', 0)}

## Label Studio
1. Запусти `D:\\detect_bubble_dataset\\start_label_studio.ps1`
2. Создай проект и вставь XML из:
   - detection: `D:\\detect_bubble_dataset\\label_studio\\project_config_detection.xml`
   - segmentation: `D:\\detect_bubble_dataset\\label_studio\\project_config_segmentation.xml`
3. Импортируй tasks:
   - detection labeled: `D:\\detect_bubble_dataset\\label_studio\\tasks_detection_labeled.json`
   - segmentation seed: `D:\\detect_bubble_dataset\\label_studio\\tasks_segmentation_sam_seed.json`
   - problem pages: `D:\\detect_bubble_dataset\\label_studio\\tasks_problem_pages_unlabeled.json`

## Важно
- Экспорт Roboflow version 8 пришёл как detection-only: COCO `segmentation` поля пустые, YOLO export тоже bbox-only.
- Поэтому для сегментации подготовлен отдельный seed-набор: bbox взяты из detection dataset, а polygon preannotations построены через SAM/geometry fallback и требуют ревью в Label Studio.
"""
    path.write_text(content, encoding="utf-8")


def copy_if_new(src_path: Path, dst_dir: Path, dst_stem: str, seen_hashes: dict[str, Path]) -> tuple[Path | None, str, bool]:
    digest = sha256_file(src_path)
    existing = seen_hashes.get(digest)
    if existing is not None:
        return existing, digest, False
    dst_name = f"{dst_stem}{src_path.suffix.lower()}"
    dst_path = dst_dir / dst_name
    suffix = 1
    while dst_path.exists():
        dst_path = dst_dir / f"{dst_stem}_{suffix}{src_path.suffix.lower()}"
        suffix += 1
    shutil.copy2(src_path, dst_path)
    seen_hashes[digest] = dst_path
    return dst_path, digest, True


def load_roboflow_coco() -> tuple[list[dict], dict[int, str], dict[int, list[dict]]]:
    annotations_path = ROBOFLOW_COCO_ROOT / "valid" / "_annotations.coco.json"
    payload = json.loads(annotations_path.read_text(encoding="utf-8"))
    image_entries = payload["images"]
    category_name_by_id = {item["id"]: item["name"] for item in payload["categories"]}
    annotations_by_image: dict[int, list[dict]] = defaultdict(list)
    for ann in payload["annotations"]:
        annotations_by_image[ann["image_id"]].append(ann)
    return image_entries, category_name_by_id, annotations_by_image


def yolo_line_from_bbox(class_id: int, bbox_xywh: tuple[float, float, float, float], width: int, height: int) -> str:
    x, y, w, h = bbox_xywh
    cx = (x + w / 2.0) / width
    cy = (y + h / 2.0) / height
    nw = w / width
    nh = h / height
    return f"{class_id} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}"


def parse_local_yolo_txt(txt_path: Path, width: int, height: int) -> list[tuple[int, tuple[float, float, float, float]]]:
    results: list[tuple[int, tuple[float, float, float, float]]] = []
    text = txt_path.read_text(encoding="utf-8").strip()
    if not text:
        return results
    for line in text.splitlines():
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        old_cls = int(float(parts[0]))
        if old_cls not in OLD_LOCAL_TO_UNIFIED:
            continue
        unified_cls = OLD_LOCAL_TO_UNIFIED[old_cls]
        cx = float(parts[1]) * width
        cy = float(parts[2]) * height
        w = float(parts[3]) * width
        h = float(parts[4]) * height
        x = cx - w / 2.0
        y = cy - h / 2.0
        results.append((unified_cls, (x, y, w, h)))
    return results


def write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def build_dataset() -> None:
    for path in [MERGED_ROOT, LABEL_STUDIO_ROOT, OUTPUT_ROOT / "problem_pages", SEGMENTATION_ROOT]:
        if path.exists():
            shutil.rmtree(path)
    for path in [OUTPUT_ROOT / "dataset_manifest.csv", OUTPUT_ROOT / "summary.json"]:
        if path.exists():
            path.unlink()

    ensure_dirs(
        [
            OUTPUT_ROOT,
            MERGED_IMAGES_ROOT,
            MERGED_LABELS_ROOT,
            MERGED_SPLITS_ROOT,
            LABEL_STUDIO_ROOT,
            PROBLEM_IMAGES_ROOT,
            SEGMENTATION_ROOT,
        ]
    )

    seen_hashes: dict[str, Path] = {}
    image_records: list[ImageRecord] = []
    label_studio_detection_tasks: list[dict] = []
    label_studio_problem_tasks: list[dict] = []
    manifest_rows: list[dict] = []
    class_counter = Counter()
    next_image_id = 1
    next_annotation_id = 1
    local_duplicate_skips = 0
    local_images_kept = 0
    problem_pages_kept = 0
    problem_pages_skipped = 0
    segmentation_source_counter = Counter()

    images, category_name_by_id, annotations_by_image = load_roboflow_coco()

    for image_meta in sorted(images, key=lambda item: item["file_name"]):
        src_path = ROBOFLOW_COCO_ROOT / "valid" / image_meta["file_name"]
        dst_stem = f"rf_{sanitize_stem(Path(image_meta['file_name']).stem)}"
        copied_path, digest, copied = copy_if_new(src_path, MERGED_IMAGES_ROOT, dst_stem, seen_hashes)
        if copied_path is None:
            continue
        width = int(image_meta["width"])
        height = int(image_meta["height"])
        split = deterministic_split(digest)
        ann_entries = []
        ls_results = []
        yolo_lines = []
        for ann in annotations_by_image.get(image_meta["id"], []):
            category_name = category_name_by_id.get(ann["category_id"])
            if not category_name or category_name == "bubbles":
                continue
            class_id = CLASS_NAMES.index(category_name)
            bbox_xywh = tuple(float(v) for v in ann["bbox"])
            ann_record = {
                "id": next_annotation_id,
                "image_id": next_image_id,
                "category_id": class_id,
                "bbox": [round(v, 4) for v in bbox_xywh],
                "area": float(ann.get("area", bbox_xywh[2] * bbox_xywh[3])),
                "iscrowd": int(ann.get("iscrowd", 0)),
            }
            ann_entries.append(ann_record)
            ls_results.append(rect_result(str(next_annotation_id), category_name, bbox_xywh, width, height))
            yolo_lines.append(yolo_line_from_bbox(class_id, bbox_xywh, width, height))
            class_counter[category_name] += 1
            next_annotation_id += 1

        (MERGED_LABELS_ROOT / f"{copied_path.stem}.txt").write_text("\n".join(yolo_lines), encoding="utf-8")

        image_records.append(
            ImageRecord(
                image_id=next_image_id,
                file_name=copied_path.name,
                width=width,
                height=height,
                sha256=digest,
                source="roboflow_v8_coco",
                source_path=str(src_path),
                split=split,
                annotations=ann_entries,
            )
        )
        label_studio_detection_tasks.append(
            {
                "data": {
                    "image": local_file_url(copied_path),
                    "source": "roboflow_v8_coco",
                    "split": split,
                },
                "predictions": [
                    {
                        "model_version": "roboflow-v8-import",
                        "score": 1.0,
                        "result": ls_results,
                    }
                ],
            }
        )
        manifest_rows.append(
            {
                "file_name": copied_path.name,
                "source": "roboflow_v8_coco",
                "source_path": str(src_path),
                "sha256": digest,
                "width": width,
                "height": height,
                "split": split,
                "annotation_count": len(ann_entries),
                "dedupe_action": "copied" if copied else "reused",
            }
        )
        next_image_id += 1

    for txt_path in sorted(LOCAL_UPDATES_ROOT.rglob("*.txt")):
        image_candidates = [txt_path.with_suffix(".jpg"), txt_path.with_suffix(".png"), txt_path.with_suffix(".jpeg")]
        src_path = next((candidate for candidate in image_candidates if candidate.exists()), None)
        if src_path is None:
            continue
        width, height = read_image_size(src_path)
        parsed = parse_local_yolo_txt(txt_path, width, height)
        if not parsed:
            continue
        folder_name = sanitize_stem(txt_path.parent.name)
        dst_stem = f"upd_{folder_name}_{sanitize_stem(src_path.stem)}"
        copied_path, digest, copied = copy_if_new(src_path, MERGED_IMAGES_ROOT, dst_stem, seen_hashes)
        if not copied:
            local_duplicate_skips += 1
            continue
        split = deterministic_split(digest)
        ann_entries = []
        ls_results = []
        yolo_lines = []
        for unified_cls, bbox_xywh in parsed:
            class_name = CLASS_NAMES[unified_cls]
            ann_entries.append(
                {
                    "id": next_annotation_id,
                    "image_id": next_image_id,
                    "category_id": unified_cls,
                    "bbox": [round(v, 4) for v in bbox_xywh],
                    "area": float(bbox_xywh[2] * bbox_xywh[3]),
                    "iscrowd": 0,
                }
            )
            ls_results.append(rect_result(str(next_annotation_id), class_name, bbox_xywh, width, height))
            yolo_lines.append(yolo_line_from_bbox(unified_cls, bbox_xywh, width, height))
            class_counter[class_name] += 1
            next_annotation_id += 1

        (MERGED_LABELS_ROOT / f"{copied_path.stem}.txt").write_text("\n".join(yolo_lines), encoding="utf-8")

        image_records.append(
            ImageRecord(
                image_id=next_image_id,
                file_name=copied_path.name,
                width=width,
                height=height,
                sha256=digest,
                source="dataset_updates_yolo_oldmap",
                source_path=str(src_path),
                split=split,
                annotations=ann_entries,
            )
        )
        label_studio_detection_tasks.append(
            {
                "data": {
                    "image": local_file_url(copied_path),
                    "source": "dataset_updates_yolo_oldmap",
                    "split": split,
                },
                "predictions": [
                    {
                        "model_version": "dataset-updates-import",
                        "score": 1.0,
                        "result": ls_results,
                    }
                ],
            }
        )
        manifest_rows.append(
            {
                "file_name": copied_path.name,
                "source": "dataset_updates_yolo_oldmap",
                "source_path": str(src_path),
                "sha256": digest,
                "width": width,
                "height": height,
                "split": split,
                "annotation_count": len(ann_entries),
                "dedupe_action": "copied",
            }
        )
        local_images_kept += 1
        next_image_id += 1

    problem_image_paths = sorted(
        path
        for path in PROBLEM_PAGES_ROOT.rglob("*")
        if path.is_file() and path.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}
    )
    problem_seen_hashes: dict[str, Path] = {}
    for src_path in problem_image_paths:
        dst_stem = f"problem_{sanitize_stem(src_path.parent.name)}_{sanitize_stem(src_path.stem)}"
        copied_path, digest, copied = copy_if_new(src_path, PROBLEM_IMAGES_ROOT, dst_stem, problem_seen_hashes)
        if not copied:
            problem_pages_skipped += 1
            continue
        width, height = read_image_size(src_path)
        label_studio_problem_tasks.append(
            {
                "data": {
                    "image": local_file_url(copied_path),
                    "source": "problem_pages_stitched_level3",
                    "width": width,
                    "height": height,
                }
            }
        )
        problem_pages_kept += 1

    train_files = sorted(record.file_name for record in image_records if record.split == "train")
    val_files = sorted(record.file_name for record in image_records if record.split == "val")
    (MERGED_SPLITS_ROOT / "train.txt").write_text(
        "\n".join((MERGED_IMAGES_ROOT / file_name).as_posix() for file_name in train_files),
        encoding="utf-8",
    )
    (MERGED_SPLITS_ROOT / "val.txt").write_text(
        "\n".join((MERGED_IMAGES_ROOT / file_name).as_posix() for file_name in val_files),
        encoding="utf-8",
    )

    yolo_data_yaml = (
        f"path: {MERGED_ROOT.as_posix()}\n"
        "train: splits/train.txt\n"
        "val: splits/val.txt\n"
        "test:\n"
        "names:\n"
        + "\n".join(f"  {idx}: {name}" for idx, name in enumerate(CLASS_NAMES))
        + "\n"
    )
    (MERGED_ROOT / "data.yaml").write_text(yolo_data_yaml, encoding="utf-8")

    all_annotations = []
    all_images = []
    categories = [{"id": idx, "name": name, "supercategory": "bubbles"} for idx, name in enumerate(CLASS_NAMES)]
    for record in image_records:
        all_images.append(
            {
                "id": record.image_id,
                "file_name": record.file_name,
                "width": record.width,
                "height": record.height,
                "split": record.split,
                "source": record.source,
                "sha256": record.sha256,
            }
        )
        all_annotations.extend(record.annotations)
    write_json(
        MERGED_ROOT / "_annotations.coco.json",
        {
            "info": {
                "description": "Merged bubble detection dataset from Roboflow + local updates",
                "version": "1.0",
            },
            "licenses": [],
            "images": all_images,
            "annotations": all_annotations,
            "categories": categories,
        },
    )

    segmentation_summary = build_segmentation_seed_dataset(
        image_records=image_records,
        summary_counter=segmentation_source_counter,
    )

    label_studio_all_tasks = label_studio_detection_tasks + label_studio_problem_tasks
    write_json(LABEL_STUDIO_ROOT / "tasks_detection_labeled.json", label_studio_detection_tasks)
    write_json(LABEL_STUDIO_ROOT / "tasks_segmentation_seed.json", segmentation_summary["tasks"])
    write_json(LABEL_STUDIO_ROOT / "tasks_segmentation_sam_seed.json", segmentation_summary["tasks"])
    write_json(LABEL_STUDIO_ROOT / "tasks_problem_pages_unlabeled.json", label_studio_problem_tasks)
    write_json(LABEL_STUDIO_ROOT / "tasks_all.json", label_studio_all_tasks)
    write_label_studio_detection_config(LABEL_STUDIO_ROOT / "project_config_detection.xml")
    write_label_studio_segmentation_config(LABEL_STUDIO_ROOT / "project_config_segmentation.xml")

    manifest_path = OUTPUT_ROOT / "dataset_manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "file_name",
                "source",
                "source_path",
                "sha256",
                "width",
                "height",
                "split",
                "annotation_count",
                "dedupe_action",
            ],
        )
        writer.writeheader()
        writer.writerows(manifest_rows)

    summary = {
        "roboflow_images": len(images),
        "local_update_images_kept": local_images_kept,
        "local_update_duplicates_skipped": local_duplicate_skips,
        "problem_pages_kept": problem_pages_kept,
        "problem_pages_duplicates_skipped": problem_pages_skipped,
        "merged_labeled_images": len(image_records),
        "merged_labeled_annotations": len(all_annotations),
        "train_images": len(train_files),
        "val_images": len(val_files),
        "class_counts": dict(class_counter),
        "segmentation_classes": SEGMENTATION_CLASSES,
        "segmentation_images": segmentation_summary["image_count"],
        "segmentation_annotations": segmentation_summary["annotation_count"],
        "segmentation_source_counts": dict(segmentation_summary["source_counts"]),
        "old_local_mapping": {
            str(key): CLASS_NAMES[value]
            for key, value in OLD_LOCAL_TO_UNIFIED.items()
        },
        "note": "Roboflow v8 export contained bbox annotations only; detection dataset is full 12-class, while segmentation dataset is generated separately with SAM seeds for bubble classes.",
    }
    write_json(OUTPUT_ROOT / "summary.json", summary)
    write_label_studio_readme(LABEL_STUDIO_ROOT / "README.md", summary)

    print(json.dumps(summary, ensure_ascii=False, indent=2))

def build_segmentation_seed_dataset(image_records: list[ImageRecord], summary_counter: Counter) -> dict:
    service = BubbleMaskService()
    settings = SimpleNamespace(
        mask_text_inset_percent=10,
        mask_use_class_defaults=True,
        mask_speech_inset_percent=10,
        mask_thought_inset_percent=18,
        mask_screams_inset_percent=14,
        mask_radio_inset_percent=12,
        mask_square_inset_percent=8,
    )

    tasks = []
    coco_images = []
    coco_annotations = []
    categories = [{"id": idx, "name": name, "supercategory": "bubble"} for idx, name in enumerate(SEGMENTATION_CLASSES)]
    next_annotation_id = 1
    image_count = 0

    records_by_image = sorted(image_records, key=lambda item: item.file_name)
    segmentation_class_to_id = {name: idx for idx, name in enumerate(SEGMENTATION_CLASSES)}

    for record in records_by_image:
        image_annotations = []
        bubble_objects = []
        for ann in record.annotations:
            class_name = CLASS_NAMES[ann["category_id"]]
            if class_name not in SEGMENTATION_CLASSES:
                continue
            x, y, w, h = ann["bbox"]
            bubble_objects.append(
                SimpleNamespace(
                    id=ann["id"],
                    class_name=class_name,
                    x=float(x),
                    y=float(y),
                    w=float(w),
                    h=float(h),
                )
            )
            image_annotations.append((ann, class_name))

        if not bubble_objects:
            continue

        image_path = MERGED_IMAGES_ROOT / record.file_name
        results = service.build_masks_for_bubbles(str(image_path), bubble_objects, settings)
        result_by_id = {result["id"]: result for result in results}

        prediction_results = []
        for ann, class_name in image_annotations:
            result = result_by_id.get(ann["id"])
            if not result:
                continue
            polygon = result.get("outer_polygon") or []
            if len(polygon) < 3:
                continue
            summary_counter[result["source"]] += 1
            prediction_results.append(
                rect_result(str(ann["id"]), class_name, tuple(ann["bbox"]), record.width, record.height)
            )
            prediction_results.append(
                polygon_result(
                    annotation_id=f"poly-{ann['id']}",
                    class_name=class_name,
                    polygon=polygon,
                    width=record.width,
                    height=record.height,
                    score=float(result.get("confidence", 0.0)),
                )
            )
            flat_polygon = [float(coord) for point in polygon for coord in point]
            coco_annotations.append(
                {
                    "id": next_annotation_id,
                    "image_id": record.image_id,
                    "category_id": segmentation_class_to_id[class_name],
                    "bbox": [round(v, 4) for v in ann["bbox"]],
                    "segmentation": [flat_polygon],
                    "area": float(max(ann["bbox"][2] * ann["bbox"][3], 1.0)),
                    "iscrowd": 0,
                    "source": result["source"],
                    "status": result["status"],
                    "confidence": float(result.get("confidence", 0.0)),
                }
            )
            next_annotation_id += 1

        if not prediction_results:
            continue

        coco_images.append(
            {
                "id": record.image_id,
                "file_name": record.file_name,
                "width": record.width,
                "height": record.height,
                "split": record.split,
                "source": record.source,
            }
        )
        tasks.append(
            {
                "data": {
                    "image": local_file_url(image_path),
                    "source": record.source,
                    "split": record.split,
                },
                "predictions": [
                    {
                        "model_version": "sam-segmentation-seed",
                        "score": 1.0,
                        "result": prediction_results,
                    }
                ],
            }
        )
        image_count += 1

    write_json(
        SEGMENTATION_ROOT / "_annotations.coco.json",
        {
            "info": {
                "description": "SAM-seeded bubble segmentation dataset",
                "version": "1.0",
            },
            "licenses": [],
            "images": coco_images,
            "annotations": coco_annotations,
            "categories": categories,
        },
    )
    (SEGMENTATION_ROOT / "classes.json").write_text(
        json.dumps(SEGMENTATION_CLASSES, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return {
        "tasks": tasks,
        "image_count": image_count,
        "annotation_count": len(coco_annotations),
        "source_counts": summary_counter,
    }


if __name__ == "__main__":
    build_dataset()
