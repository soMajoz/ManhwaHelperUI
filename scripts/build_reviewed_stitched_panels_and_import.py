from __future__ import annotations

import json
import math
import os
import shutil
import sys
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from urllib.parse import quote

import cv2

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.build_detection_expansion_v2 import CLASS_NAMES_12, deterministic_ratio_from_text, deterministic_split_from_sha, yolo_line_from_box
from scripts.build_stitched_detection_review_queue import MANIFEST_PATH


DOC_ROOT = Path(r"D:\detect_bubble_dataset")
OUTPUT_ROOT = DOC_ROOT / "stitched_reviewed_panels_v1"
HOLDOUT_ROOT = DOC_ROOT / "stitched_reviewed_panels_holdout_v1"
TASKS_JSON = DOC_ROOT / "label_studio" / "tasks_stitched_reviewed_panels_v1.json"
DECISIONS_PATH = DOC_ROOT / "stitched_review_queue_v1" / "decisions.json"
PROJECT_ID = 13
HOST = "http://localhost:8080"
SOURCE_TAG = "stitched_reviewed_panels_v1"
PANEL_MAX_HEIGHT = 1280
PANEL_MARGIN = 72
SMALL_CROP_MARGIN = 64
SMALL_CROP_MIN_SIDE = 420
SMALL_CROP_MAX_SIDE = 900
LABEL_STUDIO_ROOT = Path(r"D:\detect_bubble_dataset\.label_studio_venv\Lib\site-packages\label_studio")
LABEL_STUDIO_SITE_PACKAGES = LABEL_STUDIO_ROOT.parent
BATCH_SIZE = 250


def log(msg: str) -> None:
    print(f"[stitched-reviewed] {msg}", flush=True)


def ensure_clean(root: Path) -> None:
    if root.exists():
        shutil.rmtree(root)
    for split in ["train", "val"]:
        (root / split / "images").mkdir(parents=True, exist_ok=True)
        (root / split / "labels").mkdir(parents=True, exist_ok=True)


def local_file_url(path: Path) -> str:
    relative = path.relative_to(DOC_ROOT).as_posix()
    return f"{HOST}/data/local-files/?d={quote(relative, safe='/')}"


def rect_result(annotation_id: str, class_name: str, bbox_xywh: tuple[float, float, float, float], width: int, height: int) -> dict:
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


def load_inputs() -> tuple[list[dict], dict[str, dict]]:
    candidates = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    decisions = json.loads(DECISIONS_PATH.read_text(encoding="utf-8")) if DECISIONS_PATH.exists() else {}
    return candidates, decisions


def panel_keep_ratio(class_names: set[str]) -> float:
    rare_present = any(name not in {"speech", "sfx"} for name in class_names)
    if rare_present:
        return 1.0
    if class_names == {"speech"}:
        return 0.25
    if class_names == {"sfx"}:
        return 0.35
    if class_names == {"speech", "sfx"}:
        return 0.35
    return 1.0


def small_crop_bounds(item: dict, page_w: int, page_h: int) -> tuple[int, int, int, int]:
    x, y, w, h = item["bbox_xywh"]
    cx = x + w / 2.0
    cy = y + h / 2.0
    side = int(max(SMALL_CROP_MIN_SIDE, min(SMALL_CROP_MAX_SIDE, max(w, h) + SMALL_CROP_MARGIN * 2)))
    crop_w = min(page_w, side)
    crop_h = min(page_h, side)
    x1 = int(round(cx - crop_w / 2.0))
    y1 = int(round(cy - crop_h / 2.0))
    x1 = max(0, min(page_w - crop_w, x1))
    y1 = max(0, min(page_h - crop_h, y1))
    x2 = x1 + crop_w
    y2 = y1 + crop_h
    return x1, y1, x2, y2


def band_bounds(group: list[dict], page_h: int) -> tuple[int, int]:
    min_y = min(item["bbox_xywh"][1] for item in group)
    max_y = max(item["bbox_xywh"][1] + item["bbox_xywh"][3] for item in group)
    y1 = max(0, int(math.floor(min_y - PANEL_MARGIN)))
    y2 = min(page_h, int(math.ceil(max_y + PANEL_MARGIN)))
    if y2 - y1 > PANEL_MAX_HEIGHT:
        center = (min_y + max_y) / 2.0
        y1 = int(max(0, min(page_h - PANEL_MAX_HEIGHT, round(center - PANEL_MAX_HEIGHT / 2.0))))
        y2 = min(page_h, y1 + PANEL_MAX_HEIGHT)
    return y1, y2


def group_into_panels(items: list[dict], page_h: int) -> list[list[dict]]:
    items = sorted(items, key=lambda item: item["bbox_xywh"][1] + item["bbox_xywh"][3] / 2.0)
    groups: list[list[dict]] = []
    current: list[dict] = []
    for item in items:
        trial = current + [item]
        y1, y2 = band_bounds(trial, page_h)
        if current and (y2 - y1) > PANEL_MAX_HEIGHT:
            groups.append(current)
            current = [item]
        else:
            current = trial
    if current:
        groups.append(current)
    return groups


def export_dataset(candidates: list[dict], decisions: dict[str, dict]) -> dict:
    ensure_clean(OUTPUT_ROOT)
    ensure_clean(HOLDOUT_ROOT)

    by_page: dict[str, list[dict]] = defaultdict(list)
    for item in candidates:
        decision = decisions.get(str(item["candidate_id"]))
        if decision is None:
            continue
        action = decision.get("action")
        if action not in {"keep", "small_crop"}:
            continue
        enriched = dict(item)
        enriched["action"] = action
        by_page[item["page_path"]].append(enriched)

    tasks: list[dict] = []
    coco_images: list[dict] = []
    coco_annotations: list[dict] = []
    image_id = 1
    ann_id = 1
    kept_counter: Counter[str] = Counter()
    holdout_counter: Counter[str] = Counter()
    panel_index = 1

    for page_idx, (page_path_str, items) in enumerate(sorted(by_page.items()), start=1):
        page_path = Path(page_path_str)
        image_bgr = cv2.imread(str(page_path))
        if image_bgr is None:
            continue
        page_h, page_w = image_bgr.shape[:2]

        keep_items = [item for item in items if item["action"] == "keep"]
        small_items = [item for item in items if item["action"] == "small_crop"]

        panel_groups = group_into_panels(keep_items, page_h)

        samples: list[tuple[str, dict, list[dict], tuple[int, int, int, int]]] = []
        for group_id, group in enumerate(panel_groups, start=1):
            y1, y2 = band_bounds(group, page_h)
            sample_key = f"{page_path.parent.name}|{page_path.stem}|panel|{group_id}"
            samples.append(
                (
                    "panel",
                    {"key": sample_key, "page": page_path, "group_id": group_id},
                    group,
                    (0, y1, page_w, y2),
                )
            )

        for crop_id, item in enumerate(small_items, start=1):
            bounds = small_crop_bounds(item, page_w, page_h)
            sample_key = f"{page_path.parent.name}|{page_path.stem}|small|{crop_id}|{item['candidate_id']}"
            samples.append(
                (
                    "small_crop",
                    {"key": sample_key, "page": page_path, "group_id": crop_id},
                    [item],
                    bounds,
                )
            )

        for sample_type, sample_meta, sample_items, bounds in samples:
            class_names = {item["class_name"] for item in sample_items}
            ratio = panel_keep_ratio(class_names)
            if ratio < 0.999 and deterministic_ratio_from_text(sample_meta["key"]) > ratio:
                for name in class_names:
                    holdout_counter[name] += sum(1 for item in sample_items if item["class_name"] == name)
                target_root = HOLDOUT_ROOT
            else:
                for name in class_names:
                    kept_counter[name] += sum(1 for item in sample_items if item["class_name"] == name)
                target_root = OUTPUT_ROOT

            x1, y1, x2, y2 = bounds
            crop = image_bgr[y1:y2, x1:x2].copy()
            remapped_boxes = []
            for item in sample_items:
                bx, by, bw, bh = item["bbox_xywh"]
                remapped_boxes.append(
                    {
                        "class_id": item["class_id"],
                        "class_name": item["class_name"],
                        "x": float(bx - x1),
                        "y": float(by - y1),
                        "w": float(bw),
                        "h": float(bh),
                    }
                )

            encoded = cv2.imencode(".png", crop, [cv2.IMWRITE_PNG_COMPRESSION, 0])[1]
            crop_sha = sha256(encoded.tobytes()).hexdigest()
            split = deterministic_split_from_sha(crop_sha)
            stem = f"{panel_index:06d}_{SOURCE_TAG}_{page_path.parent.name}_{page_path.stem}_{sample_type}_{sample_meta['group_id']:03d}"
            image_path = target_root / split / "images" / f"{stem}.png"
            label_path = target_root / split / "labels" / f"{stem}.txt"
            image_path.write_bytes(encoded.tobytes())
            label_lines = []
            for box in remapped_boxes:
                from types import SimpleNamespace
                box_obj = SimpleNamespace(class_id=box["class_id"], x=box["x"], y=box["y"], w=box["w"], h=box["h"])
                label_lines.append(yolo_line_from_box(box_obj, crop.shape[1], crop.shape[0]))
            label_path.write_text("\n".join(label_lines), encoding="utf-8")

            if target_root == OUTPUT_ROOT:
                coco_images.append(
                    {
                        "id": image_id,
                        "file_name": f"{split}/images/{image_path.name}",
                        "width": crop.shape[1],
                        "height": crop.shape[0],
                        "source": SOURCE_TAG,
                        "sample_type": sample_type,
                        "page": page_path.name,
                    }
                )
                results = []
                for box in remapped_boxes:
                    coco_annotations.append(
                        {
                            "id": ann_id,
                            "image_id": image_id,
                            "category_id": box["class_id"],
                            "bbox": [box["x"], box["y"], box["w"], box["h"]],
                            "area": box["w"] * box["h"],
                            "iscrowd": 0,
                        }
                    )
                    results.append(rect_result(str(ann_id), box["class_name"], (box["x"], box["y"], box["w"], box["h"]), crop.shape[1], crop.shape[0]))
                    ann_id += 1
                tasks.append(
                    {
                        "data": {
                            "image": local_file_url(image_path),
                            "source": SOURCE_TAG,
                            "split": split,
                            "sample_type": sample_type,
                            "page": page_path.name,
                        },
                        "predictions": [
                            {
                                "model_version": f"{SOURCE_TAG}-import",
                                "score": 1.0,
                                "result": results,
                            }
                        ],
                    }
                )
                image_id += 1

            panel_index += 1

        if page_idx % 10 == 0 or page_idx == len(by_page):
            log(f"reviewed pages exported: {page_idx}/{len(by_page)}")

    coco = {
        "images": coco_images,
        "annotations": coco_annotations,
        "categories": [{"id": idx, "name": name, "supercategory": "bubble"} for idx, name in enumerate(CLASS_NAMES_12)],
    }
    (OUTPUT_ROOT / "_annotations.coco.json").write_text(json.dumps(coco, ensure_ascii=False, indent=2), encoding="utf-8")
    TASKS_JSON.write_text(json.dumps(tasks, ensure_ascii=False, indent=2), encoding="utf-8")
    summary = {
        "pages_reviewed": len(by_page),
        "kept_tasks": len(tasks),
        "kept_annotations": len(coco_annotations),
        "kept_class_counts": dict(kept_counter),
        "holdout_class_counts": dict(holdout_counter),
        "output_root": str(OUTPUT_ROOT),
        "holdout_root": str(HOLDOUT_ROOT),
        "tasks_json": str(TASKS_JSON),
    }
    (OUTPUT_ROOT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def bootstrap_django() -> None:
    os.chdir(LABEL_STUDIO_ROOT)
    sys.path.insert(0, str(LABEL_STUDIO_SITE_PACKAGES))
    sys.path.insert(0, str(LABEL_STUDIO_ROOT))
    os.environ.setdefault("DJANGO_SETTINGS_MODULE", "core.settings.label_studio")
    os.environ.setdefault("LOCAL_FILES_SERVING_ENABLED", "true")
    os.environ.setdefault("LOCAL_FILES_DOCUMENT_ROOT", str(DOC_ROOT))
    import django

    django.setup()


def ensure_storage(project_id: int) -> None:
    bootstrap_django()
    from io_storages.localfiles.models import LocalFilesImportStorage
    from projects.models import Project

    project = Project.objects.get(id=project_id)
    path = str(OUTPUT_ROOT)
    storage = LocalFilesImportStorage.objects.filter(project=project, path=path).first()
    if storage is None:
        storage = LocalFilesImportStorage(
            project=project,
            path=path,
            title=f"{SOURCE_TAG} local files",
            description="Serves reviewed stitched panels.",
            use_blob_urls=True,
            recursive_scan=True,
        )
        storage.validate_connection()
        storage.save()
    else:
        changed = False
        if not storage.use_blob_urls:
            storage.use_blob_urls = True
            changed = True
        if storage.title != f"{SOURCE_TAG} local files":
            storage.title = f"{SOURCE_TAG} local files"
            changed = True
        if changed:
            storage.validate_connection()
            storage.save()


def import_into_project(project_id: int) -> tuple[int, int]:
    bootstrap_django()
    from data_import.serializers import ImportApiSerializer
    from django.db import transaction
    from fsm.models import TaskState
    from projects.models import Project
    from tasks.models import AnnotationDraft, Prediction, Task, TaskCompletion, TaskLock

    project = Project.objects.get(id=project_id)
    old_qs = Task.objects.filter(project_id=project_id, data__contains=SOURCE_TAG)
    old_ids = list(old_qs.values_list("id", flat=True))
    if old_ids:
        Prediction.objects.filter(project_id=project_id, task_id__in=old_ids).delete()
        TaskCompletion.objects.filter(project_id=project_id, task_id__in=old_ids).delete()
        AnnotationDraft.objects.filter(task_id__in=old_ids).delete()
        TaskLock.objects.filter(task_id__in=old_ids).delete()
        TaskState.objects.filter(project_id=project_id, task_id__in=old_ids).delete()
        old_qs.delete()

    tasks = json.loads(TASKS_JSON.read_text(encoding="utf-8"))
    imported = 0
    total_batches = math.ceil(len(tasks) / BATCH_SIZE) if tasks else 0
    for batch_index in range(total_batches):
        batch = tasks[batch_index * BATCH_SIZE : (batch_index + 1) * BATCH_SIZE]
        with transaction.atomic():
            serializer = ImportApiSerializer(data=batch, many=True, context={"project": project})
            serializer.is_valid(raise_exception=True)
            task_batch = serializer.save(project_id=project.id)
            project.update_tasks_counters_and_task_states(
                tasks_queryset=task_batch,
                maximum_annotations_changed=False,
                overlap_cohort_percentage_changed=False,
                tasks_number_changed=True,
                recalculate_stats_counts={
                    "task_count": len(task_batch),
                    "annotation_count": len(serializer.db_annotations),
                    "prediction_count": len(serializer.db_predictions),
                },
            )
            project.summary.update_data_columns(batch)
        imported += len(batch)
        log(f"label studio import batch {batch_index + 1}/{total_batches}: {imported}/{len(tasks)}")
    return Task.objects.filter(project_id=project_id).count(), Prediction.objects.filter(task__project_id=project_id).count()


def main() -> int:
    candidates, decisions = load_inputs()
    if not decisions:
        raise RuntimeError("No review decisions found. Run review_stitched_detection_candidates.py first.")
    summary = export_dataset(candidates, decisions)
    ensure_storage(PROJECT_ID)
    task_count, prediction_count = import_into_project(PROJECT_ID)
    summary["project_id"] = PROJECT_ID
    summary["project_tasks_total"] = task_count
    summary["project_predictions_total"] = prediction_count
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
