from __future__ import annotations

import json
import math
import os
import shutil
import sys
from collections import defaultdict
from pathlib import Path
from urllib.parse import quote


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.build_detection_expansion_v2 import (  # noqa: E402
    CLASS_NAMES_12,
    MODEL_PATH,
    PROBLEM_PAGES_ROOT,
    collect_problem_page_samples,
    deterministic_split_from_sha,
    fill_fingerprints,
    load_detector_model,
    log,
    yolo_line_from_box,
)
from core.text_detector.detector import YoloTextDetector  # noqa: E402
from utils.detector import BubbleDetector  # noqa: E402


OUTPUT_ROOT = Path(r"D:\detect_bubble_dataset\stitched_problem_tight_v1")
TASKS_JSON = Path(r"D:\detect_bubble_dataset\label_studio\tasks_stitched_problem_tight_v1.json")
PROJECT_ID = 13
LABEL_STUDIO_ROOT = Path(r"D:\detect_bubble_dataset\.label_studio_venv\Lib\site-packages\label_studio")
LABEL_STUDIO_DB = Path(r"C:\Users\1\AppData\Local\label-studio\label-studio\label_studio.sqlite3")
USER_ID = 1
BATCH_SIZE = 250
HOST = "http://localhost:8080"
DOC_ROOT = Path(r"D:\detect_bubble_dataset")
SOURCE_TAG = "stitched_problem_tight_v1"


def ensure_clean_output() -> None:
    if OUTPUT_ROOT.exists():
        shutil.rmtree(OUTPUT_ROOT)
    for split in ["train", "val"]:
        (OUTPUT_ROOT / split / "images").mkdir(parents=True, exist_ok=True)
        (OUTPUT_ROOT / split / "labels").mkdir(parents=True, exist_ok=True)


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


def export_dataset_and_tasks() -> tuple[int, int]:
    detector = BubbleDetector(str(MODEL_PATH))
    text_detector = YoloTextDetector(use_gpu=True, use_refinement=False, refiner_type="algo")
    records = collect_problem_page_samples(detector, text_detector)
    fill_fingerprints(records)

    coco_images: list[dict] = []
    coco_annotations: list[dict] = []
    tasks: list[dict] = []
    image_id = 1
    ann_id = 1

    for idx, record in enumerate(records, start=1):
        split = deterministic_split_from_sha(record.fingerprint_sha)
        file_name = f"{idx:06d}_{SOURCE_TAG}_{record.source_group}_{record.image_path.stem}.png"
        image_path = OUTPUT_ROOT / split / "images" / file_name
        label_path = OUTPUT_ROOT / split / "labels" / f"{Path(file_name).stem}.txt"

        import cv2

        cv2.imwrite(str(image_path), record.image_bgr)
        label_path.write_text(
            "\n".join(yolo_line_from_box(box, record.width, record.height) for box in record.boxes),
            encoding="utf-8",
        )

        coco_images.append(
            {
                "id": image_id,
                "file_name": f"{split}/images/{file_name}",
                "width": record.width,
                "height": record.height,
                "source": SOURCE_TAG,
                "source_group": record.source_group,
                "page": record.image_path.name,
            }
        )

        results = []
        for box in record.boxes:
            coco_annotations.append(
                {
                    "id": ann_id,
                    "image_id": image_id,
                    "category_id": box.class_id,
                    "bbox": [box.x, box.y, box.w, box.h],
                    "area": box.area,
                    "iscrowd": 0,
                }
            )
            results.append(rect_result(str(ann_id), CLASS_NAMES_12[box.class_id], (box.x, box.y, box.w, box.h), record.width, record.height))
            ann_id += 1

        tasks.append(
            {
                "data": {
                    "image": local_file_url(image_path),
                    "source": SOURCE_TAG,
                    "split": split,
                    "sha256": record.fingerprint_sha,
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

    coco = {
        "images": coco_images,
        "annotations": coco_annotations,
        "categories": [{"id": idx, "name": name, "supercategory": "bubble"} for idx, name in enumerate(CLASS_NAMES_12)],
    }
    (OUTPUT_ROOT / "_annotations.coco.json").write_text(json.dumps(coco, ensure_ascii=False, indent=2), encoding="utf-8")
    TASKS_JSON.write_text(json.dumps(tasks, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUTPUT_ROOT / "summary.json").write_text(
        json.dumps(
            {
                "source": SOURCE_TAG,
                "images": len(coco_images),
                "annotations": len(coco_annotations),
                "problem_pages_root": str(PROBLEM_PAGES_ROOT),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return len(coco_images), len(coco_annotations)


def bootstrap_django():
    os.chdir(LABEL_STUDIO_ROOT)
    sys.path.insert(0, str(LABEL_STUDIO_ROOT))
    os.environ.setdefault("DJANGO_SETTINGS_MODULE", "core.settings.label_studio")
    import django

    django.setup()


def chunked(items, size):
    for i in range(0, len(items), size):
        yield items[i : i + size]


def import_into_existing_project() -> tuple[int, int]:
    bootstrap_django()

    from data_import.serializers import ImportApiSerializer
    from django.db import transaction
    from projects.models import Project
    from tasks.models import Prediction, Task

    project = Project.objects.get(id=PROJECT_ID)

    # Idempotent rerun: remove older tight-import tasks before adding a fresh set.
    task_qs = Task.objects.filter(project_id=PROJECT_ID, data__contains=SOURCE_TAG)
    old_task_ids = list(task_qs.values_list("id", flat=True))
    if old_task_ids:
        Prediction.objects.filter(project_id=PROJECT_ID, task_id__in=old_task_ids).delete()
        from tasks.models import TaskCompletion, AnnotationDraft, TaskLock
        from fsm.models import TaskState

        TaskCompletion.objects.filter(project_id=PROJECT_ID, task_id__in=old_task_ids).delete()
        AnnotationDraft.objects.filter(task_id__in=old_task_ids).delete()
        TaskLock.objects.filter(task_id__in=old_task_ids).delete()
        TaskState.objects.filter(project_id=PROJECT_ID, task_id__in=old_task_ids).delete()
        task_qs.delete()

    tasks = json.loads(TASKS_JSON.read_text(encoding="utf-8"))
    total = len(tasks)
    total_batches = math.ceil(total / BATCH_SIZE)

    imported = 0
    for batch_index, batch in enumerate(chunked(tasks, BATCH_SIZE), start=1):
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
        log(f"label studio import batch {batch_index}/{total_batches}: {imported}/{total}")

    project.refresh_from_db()
    return (
        Task.objects.filter(project_id=PROJECT_ID).count(),
        Prediction.objects.filter(project_id=PROJECT_ID).count(),
    )


def main() -> int:
    ensure_clean_output()
    images, annotations = export_dataset_and_tasks()
    total_tasks, total_predictions = import_into_existing_project()
    result = {
        "dataset_root": str(OUTPUT_ROOT),
        "tasks_json": str(TASKS_JSON),
        "source": SOURCE_TAG,
        "imported_images": images,
        "imported_annotations": annotations,
        "project_id": PROJECT_ID,
        "project_tasks_total": total_tasks,
        "project_predictions_total": total_predictions,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
