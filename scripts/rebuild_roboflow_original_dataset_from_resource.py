from __future__ import annotations

import json
import shutil
from collections import Counter
from pathlib import Path


SOURCE_ROOT = Path(r"D:\resources\manhwa_dataset_original")
SOURCE_IMAGES_ROOT = SOURCE_ROOT / "images"
SOURCE_COCO = SOURCE_ROOT / "annotations.coco.json"

OUTPUT_ROOT = Path(r"D:\detect_bubble_dataset\roboflow_originals")
IMAGES_ROOT = OUTPUT_ROOT / "images"
LABELS_ROOT = OUTPUT_ROOT / "labels"
SPLITS_ROOT = OUTPUT_ROOT / "splits"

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


def ensure_empty_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def main() -> None:
    for path in [OUTPUT_ROOT, IMAGES_ROOT, LABELS_ROOT, SPLITS_ROOT]:
        ensure_empty_dir(path)

    coco = json.loads(SOURCE_COCO.read_text(encoding="utf-8"))
    categories = {category["id"]: category["name"] for category in coco["categories"]}
    expected = {idx + 1: name for idx, name in enumerate(CLASS_NAMES)}
    if {k: categories.get(k) for k in expected} != expected:
        raise RuntimeError(f"Unexpected COCO categories: {categories}")

    annotations_by_image: dict[int, list[dict]] = {}
    for ann in coco["annotations"]:
        if ann["category_id"] == 0:
            continue
        annotations_by_image.setdefault(ann["image_id"], []).append(ann)

    split_to_files = {"train": [], "valid": [], "test": []}
    yolo_coco_images = []
    yolo_coco_annotations = []
    class_counter = Counter()
    next_ann_id = 1

    for image in coco["images"]:
        source_image = SOURCE_IMAGES_ROOT / image["file_name"]
        if not source_image.exists():
            raise FileNotFoundError(source_image)
        target_image = IMAGES_ROOT / image["file_name"]
        shutil.copy2(source_image, target_image)

        width = int(image["width"])
        height = int(image["height"])
        split = "valid"
        split_to_files[split].append(image["file_name"])

        yolo_lines = []
        for ann in annotations_by_image.get(image["id"], []):
            class_id = int(ann["category_id"]) - 1
            x, y, w, h = [float(v) for v in ann["bbox"]]
            cx = (x + w / 2.0) / width
            cy = (y + h / 2.0) / height
            nw = w / width
            nh = h / height
            yolo_lines.append(f"{class_id} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
            class_counter[CLASS_NAMES[class_id]] += 1
            yolo_coco_annotations.append(
                {
                    "id": next_ann_id,
                    "image_id": image["id"],
                    "category_id": class_id,
                    "bbox": [x, y, w, h],
                    "area": float(ann["area"]),
                    "iscrowd": int(ann.get("iscrowd", 0)),
                }
            )
            next_ann_id += 1

        (LABELS_ROOT / f"{Path(image['file_name']).stem}.txt").write_text(
            "\n".join(yolo_lines),
            encoding="utf-8",
        )
        yolo_coco_images.append(
            {
                "id": image["id"],
                "file_name": image["file_name"],
                "width": width,
                "height": height,
                "split": split,
                "file_name_rf": image.get("file_name_rf"),
                "source_name": image.get("extra", {}).get("name"),
            }
        )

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

    (OUTPUT_ROOT / "_annotations.coco.json").write_text(
        json.dumps(
            {
                "info": {
                    "description": "Roboflow original dataset rebuilt from local original resource bundle",
                    "source_root": str(SOURCE_ROOT),
                },
                "licenses": coco.get("licenses", []),
                "images": yolo_coco_images,
                "annotations": yolo_coco_annotations,
                "categories": [{"id": idx, "name": name, "supercategory": "bubbles"} for idx, name in enumerate(CLASS_NAMES)],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    (OUTPUT_ROOT / "metadata.json").write_text(
        json.dumps(
            {
                "source_root": str(SOURCE_ROOT),
                "images": len(yolo_coco_images),
                "annotations": len(yolo_coco_annotations),
                "class_counts": dict(class_counter),
                "source_type": "resource_bundle_originals",
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(
        json.dumps(
            {
                "images": len(yolo_coco_images),
                "annotations": len(yolo_coco_annotations),
                "output": str(OUTPUT_ROOT),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
