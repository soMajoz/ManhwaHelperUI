from __future__ import annotations

import json
import shutil
import sqlite3
from collections import Counter
from datetime import datetime
from pathlib import Path


PROJECT_ID = 13
LABEL_STUDIO_DB = Path(r"C:\Users\1\AppData\Local\label-studio\label-studio\label_studio.sqlite3")
DATASET_ROOT = Path(r"D:\detect_bubble_dataset\expanded_detection_v2")
TASKS_JSON = Path(r"D:\detect_bubble_dataset\label_studio\tasks_expanded_detection_v2.json")
TRAIN_JSON = Path(r"D:\detect_bubble_dataset\label_studio\tasks_expanded_detection_v2_train.json")
VAL_JSON = Path(r"D:\detect_bubble_dataset\label_studio\tasks_expanded_detection_v2_val.json")
BACKUP_ROOT = Path(r"D:\detect_bubble_dataset\cleanup_backups")
QUARANTINE_ROOT = Path(r"D:\detect_bubble_dataset\quarantine_bad_dataset_updates")
REPORT_PATH = Path(r"D:\detect_bubble_dataset\cleanup_bad_dataset_updates_report.json")


def task_image_name(task_data: str) -> str | None:
    data = json.loads(task_data)
    image_url = data.get("image", "")
    marker = "/data/local-files/?d=expanded_detection_v2/"
    if marker not in image_url:
        return None
    rel = image_url.split(marker, 1)[1]
    return rel.replace("/", "\\")


def prune_task_json(path: Path, removed_relpaths: set[str]) -> None:
    if not path.exists():
        return
    tasks = json.loads(path.read_text(encoding="utf-8"))
    kept = []
    for task in tasks:
        image_url = task.get("data", {}).get("image", "")
        if "/data/local-files/?d=expanded_detection_v2/" not in image_url:
            kept.append(task)
            continue
        rel = image_url.split("/data/local-files/?d=expanded_detection_v2/", 1)[1].replace("/", "\\")
        if rel not in removed_relpaths:
            kept.append(task)
    path.write_text(json.dumps(kept, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> int:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    BACKUP_ROOT.mkdir(parents=True, exist_ok=True)
    QUARANTINE_ROOT.mkdir(parents=True, exist_ok=True)

    db_backup = BACKUP_ROOT / f"label_studio_before_bad_updates_prune_{timestamp}.sqlite3"
    shutil.copy2(LABEL_STUDIO_DB, db_backup)

    con = sqlite3.connect(str(LABEL_STUDIO_DB))
    cur = con.cursor()

    rows = cur.execute(
        "SELECT id, is_labeled, data FROM task WHERE project_id=?",
        (PROJECT_ID,),
    ).fetchall()

    removed_task_ids: list[int] = []
    removed_relpaths: list[str] = []
    preserved_labeled_update_task_ids: list[int] = []

    for task_id, is_labeled, data in rows:
        rel = task_image_name(data)
        if rel is None or "_dataset_updates_" not in rel:
            continue
        if is_labeled:
            preserved_labeled_update_task_ids.append(task_id)
            continue
        removed_task_ids.append(task_id)
        removed_relpaths.append(rel)

    removed_set = set(removed_task_ids)
    removed_relpath_set = set(removed_relpaths)

    quarantine_images = QUARANTINE_ROOT / "images"
    quarantine_labels = QUARANTINE_ROOT / "labels"
    quarantine_images.mkdir(parents=True, exist_ok=True)
    quarantine_labels.mkdir(parents=True, exist_ok=True)

    moved_files = []
    for rel in removed_relpaths:
        image_path = DATASET_ROOT / rel.replace("\\", "/")
        label_path = image_path.parent.parent / "labels" / f"{image_path.stem}.txt"
        dst_image = quarantine_images / image_path.name
        dst_label = quarantine_labels / label_path.name
        if image_path.exists():
            shutil.move(str(image_path), str(dst_image))
            moved_files.append(str(dst_image))
        if label_path.exists():
            shutil.move(str(label_path), str(dst_label))

    for table in ["prediction", "fsm_taskstate", "tasks_annotationdraft", "tasks_tasklock", "task_completion"]:
        cur.execute(
            f"DELETE FROM {table} WHERE task_id IN ({','.join('?' for _ in removed_task_ids)})",
            removed_task_ids,
        ) if removed_task_ids else None
    if removed_task_ids:
        cur.execute(
            f"DELETE FROM task WHERE id IN ({','.join('?' for _ in removed_task_ids)})",
            removed_task_ids,
        )
    con.commit()
    con.close()

    coco_path = DATASET_ROOT / "_annotations.coco.json"
    coco = json.loads(coco_path.read_text(encoding="utf-8"))
    removed_image_ids = {
        image["id"]
        for image in coco["images"]
        if image["file_name"].replace("/", "\\") in removed_relpath_set
    }
    coco["images"] = [
        image for image in coco["images"]
        if image["id"] not in removed_image_ids
    ]
    coco["annotations"] = [
        ann for ann in coco["annotations"]
        if ann["image_id"] not in removed_image_ids
    ]
    coco_path.write_text(json.dumps(coco, ensure_ascii=False, indent=2), encoding="utf-8")

    prune_task_json(TASKS_JSON, removed_relpath_set)
    prune_task_json(TRAIN_JSON, removed_relpath_set)
    prune_task_json(VAL_JSON, removed_relpath_set)

    remaining_counts = Counter()
    for image in coco["images"]:
        remaining_counts[image.get("source", "unknown")] += 1

    report = {
        "project_id": PROJECT_ID,
        "db_backup": str(db_backup),
        "removed_unlabeled_dataset_updates_tasks": len(removed_task_ids),
        "preserved_labeled_dataset_updates_tasks": preserved_labeled_update_task_ids,
        "remaining_images": len(coco["images"]),
        "remaining_annotations": len(coco["annotations"]),
        "remaining_source_counts": dict(remaining_counts),
        "quarantine_root": str(QUARANTINE_ROOT),
    }
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
