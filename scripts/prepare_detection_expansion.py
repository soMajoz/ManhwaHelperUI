from __future__ import annotations

import json
import math
import shutil
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Iterable

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils.detector import BubbleDetector


OUTPUT_ROOT = Path(r"D:\detect_bubble_dataset")
BASE_ROOT = OUTPUT_ROOT / "roboflow_originals"
EXPANDED_ROOT = OUTPUT_ROOT / "main_detection_expanded"
SELECTED_UPDATES_ROOT = OUTPUT_ROOT / "selected_updates"
SPEECH_HOLDOUT_ROOT = OUTPUT_ROOT / "speech_holdout_from_updates"
PROBLEM_POOL_ROOT = OUTPUT_ROOT / "problem_candidates"
LOCAL_UPDATES_ROOT = Path(r"C:\Users\1\PycharmProjects\ManhwaHelperUI\dataset_updates")
PROBLEM_PAGES_ROOT = Path(r"C:\Users\1\Desktop\datasetupd [stitched](RGB)(noise)(Level3)")
MODEL_PATH = REPO_ROOT / "manhwa_models" / "manhwa_detect_v4_medium.pt"

CLASS_NAMES_12 = [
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

MODEL_10_TO_UNIFIED = {
    0: 0,   # background
    1: 1,   # logo
    2: 2,   # logo_end
    3: 3,   # radio
    4: 4,   # screams
    5: 6,   # speech
    6: 7,   # speech_background
    7: 8,   # square
    8: 9,   # system
    9: 10,  # thought
}

MAJORITY_CLASS = "speech"
SPEECH_KEEP_RATIO = 0.30
ABS_MIN_SIDE = 22.0
ABS_MIN_AREA = 900.0
REL_MIN_AREA = 0.0025
CROP_MARGIN = 48
GROUP_LINK_MARGIN = 36


@dataclass
class LabelBox:
    class_id: int
    x: float
    y: float
    w: float
    h: float
    confidence: float | None = None

    @property
    def class_name(self) -> str:
        return CLASS_NAMES_12[self.class_id]

    @property
    def area(self) -> float:
        return self.w * self.h


def ensure_empty_dirs(paths: Iterable[Path]) -> None:
    for path in paths:
        if path.exists():
            shutil.rmtree(path)
        path.mkdir(parents=True, exist_ok=True)


def file_sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def deterministic_ratio_from_text(text: str) -> float:
    return int(sha256(text.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF


def deterministic_split_by_sha(sha_value: str) -> str:
    value = int(sha_value[:8], 16) % 100
    return "val" if value < 10 else "train"


def sanitize_stem(text: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in text)
    while "__" in cleaned:
        cleaned = cleaned.replace("__", "_")
    return cleaned.strip("_") or "image"


def read_image_size(path: Path) -> tuple[int, int]:
    with Image.open(path) as image:
        return image.size


def parse_yolo_txt(txt_path: Path, width: int, height: int, mapping: dict[int, int]) -> list[LabelBox]:
    text = txt_path.read_text(encoding="utf-8").strip()
    boxes: list[LabelBox] = []
    if not text:
        return boxes
    for line in text.splitlines():
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        old_cls = int(float(parts[0]))
        if old_cls not in mapping:
            continue
        cls_id = mapping[old_cls]
        cx = float(parts[1]) * width
        cy = float(parts[2]) * height
        w = float(parts[3]) * width
        h = float(parts[4]) * height
        x = cx - w / 2.0
        y = cy - h / 2.0
        boxes.append(LabelBox(class_id=cls_id, x=x, y=y, w=w, h=h))
    return boxes


def yolo_line(box: LabelBox, width: int, height: int) -> str:
    cx = (box.x + box.w / 2.0) / width
    cy = (box.y + box.h / 2.0) / height
    nw = box.w / width
    nh = box.h / height
    return f"{box.class_id} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}"


def is_small_box(box: LabelBox, image_w: int, image_h: int) -> bool:
    if box.w < ABS_MIN_SIDE or box.h < ABS_MIN_SIDE:
        return True
    if box.area < ABS_MIN_AREA:
        return True
    if box.area / max(image_w * image_h, 1.0) < REL_MIN_AREA:
        return True
    return False


def load_base_records() -> tuple[list[dict], set[str], Counter]:
    coco = json.loads((BASE_ROOT / "_annotations.coco.json").read_text(encoding="utf-8"))
    annotations_by_image = defaultdict(list)
    for ann in coco["annotations"]:
        annotations_by_image[ann["image_id"]].append(ann)
    class_counter = Counter()
    sha_set = set()
    image_records = []
    for image in coco["images"]:
        image_path = BASE_ROOT / "images" / image["file_name"]
        image_sha = image.get("sha256") or file_sha256(image_path)
        sha_set.add(image_sha)
        anns = annotations_by_image.get(image["id"], [])
        for ann in anns:
            class_counter[CLASS_NAMES_12[ann["category_id"]]] += 1
        image_records.append(
            {
                "image_path": image_path,
                "file_name": image["file_name"],
                "width": image["width"],
                "height": image["height"],
                "sha256": image_sha,
                "labels": [
                    LabelBox(
                        class_id=ann["category_id"],
                        x=float(ann["bbox"][0]),
                        y=float(ann["bbox"][1]),
                        w=float(ann["bbox"][2]),
                        h=float(ann["bbox"][3]),
                    )
                    for ann in anns
                ],
            }
        )
    return image_records, sha_set, class_counter


def select_local_updates(base_hashes: set[str]) -> dict:
    selected_records = []
    selected_hashes = set(base_hashes)
    stats = Counter()

    ensure_empty_dirs(
        [
            SELECTED_UPDATES_ROOT / "images",
            SELECTED_UPDATES_ROOT / "labels",
            SPEECH_HOLDOUT_ROOT / "images",
            SPEECH_HOLDOUT_ROOT / "labels",
        ]
    )

    for txt_path in sorted(LOCAL_UPDATES_ROOT.rglob("*.txt")):
        image_path = None
        for candidate in [txt_path.with_suffix(".jpg"), txt_path.with_suffix(".png"), txt_path.with_suffix(".jpeg")]:
            if candidate.exists():
                image_path = candidate
                break
        if image_path is None:
            continue

        width, height = read_image_size(image_path)
        boxes = parse_yolo_txt(txt_path, width, height, OLD_LOCAL_TO_UNIFIED)
        boxes = [box for box in boxes if not is_small_box(box, width, height)]
        if not boxes:
            stats["skipped_no_valid_boxes"] += 1
            continue

        digest = file_sha256(image_path)
        if digest in selected_hashes:
            stats["skipped_duplicate_hash"] += 1
            continue

        classes_present = {box.class_name for box in boxes}
        speech_only = classes_present == {MAJORITY_CLASS}
        keep = True
        if speech_only:
            keep = deterministic_ratio_from_text(digest) < SPEECH_KEEP_RATIO

        target_root = SELECTED_UPDATES_ROOT if keep else SPEECH_HOLDOUT_ROOT
        dst_name = f"upd_{sanitize_stem(txt_path.parent.name)}_{sanitize_stem(image_path.stem)}__{digest[:12]}{image_path.suffix.lower()}"
        dst_image = target_root / "images" / dst_name
        dst_label = target_root / "labels" / f"{Path(dst_name).stem}.txt"
        shutil.copy2(image_path, dst_image)
        dst_label.write_text("\n".join(yolo_line(box, width, height) for box in boxes), encoding="utf-8")

        if keep:
            selected_hashes.add(digest)
            selected_records.append(
                {
                    "image_path": dst_image,
                    "file_name": dst_name,
                    "width": width,
                    "height": height,
                    "sha256": digest,
                    "labels": boxes,
                }
            )
            stats["selected_updates"] += 1
        else:
            stats["speech_holdout_updates"] += 1

    return {"records": selected_records, "stats": stats}


def overlaps(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> bool:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    return max(ax1, bx1) <= min(ax2, bx2) and max(ay1, by1) <= min(ay2, by2)


def expand_box(box: LabelBox, margin: float) -> tuple[float, float, float, float]:
    return box.x - margin, box.y - margin, box.x + box.w + margin, box.y + box.h + margin


def group_boxes(boxes: list[LabelBox]) -> list[list[int]]:
    parents = list(range(len(boxes)))

    def find(x: int) -> int:
        while parents[x] != x:
            parents[x] = parents[parents[x]]
            x = parents[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parents[rb] = ra

    expanded = [expand_box(box, GROUP_LINK_MARGIN) for box in boxes]
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            if overlaps(expanded[i], expanded[j]):
                union(i, j)

    groups = defaultdict(list)
    for idx in range(len(boxes)):
        groups[find(idx)].append(idx)
    return list(groups.values())


def build_smart_crop_bounds(group_boxes_list: list[LabelBox], page_w: int, page_h: int) -> tuple[int, int, int, int]:
    x1 = min(box.x for box in group_boxes_list)
    y1 = min(box.y for box in group_boxes_list)
    x2 = max(box.x + box.w for box in group_boxes_list)
    y2 = max(box.y + box.h for box in group_boxes_list)
    return (
        max(0, int(math.floor(x1 - CROP_MARGIN))),
        max(0, int(math.floor(y1 - CROP_MARGIN))),
        min(page_w, int(math.ceil(x2 + CROP_MARGIN))),
        min(page_h, int(math.ceil(y2 + CROP_MARGIN))),
    )


def collect_problem_candidates() -> dict:
    ensure_empty_dirs(
        [
            PROBLEM_POOL_ROOT / "selected" / "images",
            PROBLEM_POOL_ROOT / "selected" / "meta",
            PROBLEM_POOL_ROOT / "speech_holdout" / "images",
            PROBLEM_POOL_ROOT / "speech_holdout" / "meta",
        ]
    )

    detector = BubbleDetector(str(MODEL_PATH))
    selected_candidates = []
    speech_only_candidates = []
    stats = Counter()

    page_paths = sorted(
        p for p in PROBLEM_PAGES_ROOT.rglob("*")
        if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg"}
    )
    for page_idx, page_path in enumerate(page_paths, start=1):
        print(f"[Expansion] SAHI page {page_idx}/{len(page_paths)}: {page_path}", flush=True)
        width, height = read_image_size(page_path)
        detections = detector.detect(str(page_path))
        boxes = []
        for det in detections:
            cls_id = MODEL_10_TO_UNIFIED.get(int(det.class_id))
            if cls_id is None:
                continue
            box = LabelBox(
                class_id=cls_id,
                x=float(det.x),
                y=float(det.y),
                w=float(det.w),
                h=float(det.h),
                confidence=float(det.confidence),
            )
            if is_small_box(box, width, height):
                stats["filtered_small_problem_boxes"] += 1
                continue
            boxes.append(box)
        if not boxes:
            stats["problem_pages_no_boxes"] += 1
            continue

        groups = group_boxes(boxes)
        with Image.open(page_path) as image:
            for group_id, indices in enumerate(groups):
                group = [boxes[i] for i in indices]
                crop_x1, crop_y1, crop_x2, crop_y2 = build_smart_crop_bounds(group, width, height)
                crop = image.crop((crop_x1, crop_y1, crop_x2, crop_y2))
                classes_present = {box.class_name for box in group}
                speech_only = classes_present == {MAJORITY_CLASS}
                mean_conf = sum(box.confidence or 0.0 for box in group) / max(len(group), 1)
                candidate = {
                    "page_path": str(page_path),
                    "page_name": page_path.name,
                    "group_id": group_id,
                    "crop_bbox": [crop_x1, crop_y1, crop_x2 - crop_x1, crop_y2 - crop_y1],
                    "image": crop,
                    "labels": group,
                    "speech_only": speech_only,
                    "difficulty": 1.0 - mean_conf,
                }
                if speech_only:
                    speech_only_candidates.append(candidate)
                else:
                    selected_candidates.append(candidate)
                    stats["problem_selected_non_speech"] += 1

    speech_only_candidates.sort(key=lambda item: item["difficulty"], reverse=True)
    keep_count = max(1, int(round(len(speech_only_candidates) * SPEECH_KEEP_RATIO))) if speech_only_candidates else 0
    selected_candidates.extend(speech_only_candidates[:keep_count])
    held_out_candidates = speech_only_candidates[keep_count:]
    stats["problem_selected_speech"] = keep_count
    stats["problem_speech_holdout"] = len(held_out_candidates)

    selected_records = []

    def save_candidate(candidate: dict, target_root: Path) -> dict:
        page_stem = sanitize_stem(Path(candidate["page_path"]).parent.name + "_" + Path(candidate["page_path"]).stem)
        file_stem = f"{page_stem}_g{candidate['group_id']:03d}"
        image_path = target_root / "images" / f"{file_stem}.png"
        meta_path = target_root / "meta" / f"{file_stem}.json"
        candidate["image"].save(image_path)
        meta_path.write_text(
            json.dumps(
                {
                    "page_path": candidate["page_path"],
                    "page_name": candidate["page_name"],
                    "group_id": candidate["group_id"],
                    "crop_bbox": candidate["crop_bbox"],
                    "speech_only": candidate["speech_only"],
                    "difficulty": round(candidate["difficulty"], 6),
                    "boxes": [
                        {
                            "class_id": box.class_id,
                            "class_name": box.class_name,
                            "confidence": box.confidence,
                            "bbox_xywh_page": [box.x, box.y, box.w, box.h],
                            "bbox_xywh_crop": [box.x - candidate["crop_bbox"][0], box.y - candidate["crop_bbox"][1], box.w, box.h],
                        }
                        for box in candidate["labels"]
                    ],
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        crop_x, crop_y = candidate["crop_bbox"][0], candidate["crop_bbox"][1]
        cropped_labels = [
            LabelBox(
                class_id=box.class_id,
                x=box.x - crop_x,
                y=box.y - crop_y,
                w=box.w,
                h=box.h,
                confidence=box.confidence,
            )
            for box in candidate["labels"]
        ]
        return {
            "image_path": image_path,
            "file_name": image_path.name,
            "width": candidate["crop_bbox"][2],
            "height": candidate["crop_bbox"][3],
            "sha256": file_sha256(image_path),
            "labels": cropped_labels,
        }

    for candidate in selected_candidates:
        selected_records.append(save_candidate(candidate, PROBLEM_POOL_ROOT / "selected"))
    for candidate in held_out_candidates:
        save_candidate(candidate, PROBLEM_POOL_ROOT / "speech_holdout")

    return {
        "stats": stats,
        "selected_count": len(selected_candidates),
        "holdout_count": len(held_out_candidates),
        "records": selected_records,
    }


def copy_record(record: dict, images_root: Path, labels_root: Path) -> None:
    shutil.copy2(record["image_path"], images_root / record["file_name"])
    width, height = record["width"], record["height"]
    (labels_root / f"{Path(record['file_name']).stem}.txt").write_text(
        "\n".join(yolo_line(box, width, height) for box in record["labels"]),
        encoding="utf-8",
    )


def build_expanded_main_dataset(base_records: list[dict], selected_records: list[dict], problem_records: list[dict]) -> dict:
    ensure_empty_dirs([EXPANDED_ROOT / "images", EXPANDED_ROOT / "labels", EXPANDED_ROOT / "splits"])
    all_records = base_records + selected_records + problem_records
    split_to_files = {"train": [], "val": []}
    class_counter = Counter()
    coco_images = []
    coco_annotations = []
    ann_id = 1

    for idx, record in enumerate(all_records, start=1):
        copy_record(record, EXPANDED_ROOT / "images", EXPANDED_ROOT / "labels")
        split = deterministic_split_by_sha(record["sha256"])
        split_to_files[split].append(record["file_name"])
        coco_images.append(
            {
                "id": idx,
                "file_name": record["file_name"],
                "width": record["width"],
                "height": record["height"],
                "sha256": record["sha256"],
                "source": str(record["image_path"]),
            }
        )
        for box in record["labels"]:
            class_counter[box.class_name] += 1
            coco_annotations.append(
                {
                    "id": ann_id,
                    "image_id": idx,
                    "category_id": box.class_id,
                    "bbox": [box.x, box.y, box.w, box.h],
                    "area": box.area,
                    "iscrowd": 0,
                }
            )
            ann_id += 1

    for split, files in split_to_files.items():
        (EXPANDED_ROOT / "splits" / f"{split}.txt").write_text(
            "\n".join((EXPANDED_ROOT / "images" / name).as_posix() for name in files),
            encoding="utf-8",
        )
    (EXPANDED_ROOT / "data.yaml").write_text(
        (
            f"path: {EXPANDED_ROOT.as_posix()}\n"
            "train: splits/train.txt\n"
            "val: splits/val.txt\n"
            "test:\n"
            "names:\n"
            + "\n".join(f"  {idx}: {name}" for idx, name in enumerate(CLASS_NAMES_12))
            + "\n"
        ),
        encoding="utf-8",
    )
    (EXPANDED_ROOT / "_annotations.coco.json").write_text(
        json.dumps(
            {
                "info": {"description": "Expanded detection dataset"},
                "licenses": [],
                "images": coco_images,
                "annotations": coco_annotations,
                "categories": [{"id": idx, "name": name, "supercategory": "bubbles"} for idx, name in enumerate(CLASS_NAMES_12)],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    summary = {
        "base_images": len(base_records),
        "selected_update_images": len(selected_records),
        "selected_problem_images": len(problem_records),
        "total_images": len(all_records),
        "train_images": len(split_to_files["train"]),
        "val_images": len(split_to_files["val"]),
        "annotations": len(coco_annotations),
        "class_counts": dict(class_counter),
    }
    (EXPANDED_ROOT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    base_records, base_hashes, base_class_counts = load_base_records()
    updates = select_local_updates(base_hashes)
    problem = collect_problem_candidates()
    expanded = build_expanded_main_dataset(base_records, updates["records"], problem["records"])
    summary = {
        "base_class_counts": dict(base_class_counts),
        "updates_stats": dict(updates["stats"]),
        "problem_stats": dict(problem["stats"]),
        "problem_selected_count": problem["selected_count"],
        "problem_holdout_count": problem["holdout_count"],
        "expanded_dataset": expanded,
        "selection_policy": {
            "speech_keep_ratio": SPEECH_KEEP_RATIO,
            "majority_class": MAJORITY_CLASS,
            "small_box_thresholds": {
                "abs_min_side": ABS_MIN_SIDE,
                "abs_min_area": ABS_MIN_AREA,
                "rel_min_area": REL_MIN_AREA,
            },
        },
    }
    (OUTPUT_ROOT / "detection_expansion_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
