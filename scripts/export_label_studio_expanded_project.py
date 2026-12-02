from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from urllib.parse import quote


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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export a detection COCO dataset into Label Studio tasks/config.")
    parser.add_argument(
        "--dataset-root",
        type=Path,
        required=True,
        help="Dataset root that contains _annotations.coco.json and either images/ or train|val/images layout.",
    )
    parser.add_argument(
        "--label-studio-root",
        type=Path,
        default=Path(r"D:\detect_bubble_dataset\label_studio"),
        help="Output folder for Label Studio JSON/XML files.",
    )
    parser.add_argument(
        "--doc-root",
        type=Path,
        default=Path(r"D:\detect_bubble_dataset"),
        help="Label Studio LOCAL_FILES_DOCUMENT_ROOT.",
    )
    parser.add_argument(
        "--host",
        default="http://localhost:8080",
        help="Host prefix used in local-files image URLs.",
    )
    parser.add_argument(
        "--prefix",
        default="expanded_detection_v2",
        help="Prefix for generated files, e.g. expanded_detection_v2 -> tasks_expanded_detection_v2.json",
    )
    parser.add_argument(
        "--header",
        default="Expanded bubble detection dataset",
        help="Human-facing header inside Label Studio config.",
    )
    parser.add_argument(
        "--info",
        default="Review and correct boxes for the expanded detection dataset.",
        help="Human-facing info text inside Label Studio config.",
    )
    return parser.parse_args()


def local_file_url(path: Path, doc_root: Path, host: str) -> str:
    relative = path.relative_to(doc_root).as_posix()
    return f"{host}/data/local-files/?d={quote(relative, safe='/')}"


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


def write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def write_readme(path: Path, dataset_root: Path, summary: dict[str, int], config_name: str, tasks_name: str) -> None:
    content = f"""# Label Studio import

## Config
- `{path.parent / config_name}`

## Tasks
- `{path.parent / tasks_name}`

## Dataset
- root: `{dataset_root}`
- images: {summary['images']}
- annotations: {summary['annotations']}
- train images: {summary['train_images']}
- val images: {summary['val_images']}
"""
    path.write_text(content, encoding="utf-8")


def main() -> None:
    args = parse_args()
    dataset_root = args.dataset_root.resolve()
    label_studio_root = args.label_studio_root.resolve()
    doc_root = args.doc_root.resolve()
    coco_path = dataset_root / "_annotations.coco.json"
    train_split_path = dataset_root / "splits" / "train.txt"
    val_split_path = dataset_root / "splits" / "val.txt"
    flat_images_dir = dataset_root / "images"
    train_images_dir = dataset_root / "train" / "images"
    val_images_dir = dataset_root / "val" / "images"

    if not coco_path.exists():
        raise FileNotFoundError(f"COCO not found: {coco_path}")
    label_studio_root.mkdir(parents=True, exist_ok=True)

    coco = json.loads(coco_path.read_text(encoding="utf-8"))
    images = {image["id"]: image for image in coco["images"]}
    annotations_by_image: dict[int, list[dict]] = defaultdict(list)
    image_path_by_name: dict[str, Path] = {}
    if flat_images_dir.exists():
        image_path_by_name.update({path.name: path for path in flat_images_dir.iterdir() if path.is_file()})
    if train_images_dir.exists():
        image_path_by_name.update({path.name: path for path in train_images_dir.iterdir() if path.is_file()})
    if val_images_dir.exists():
        image_path_by_name.update({path.name: path for path in val_images_dir.iterdir() if path.is_file()})

    if train_split_path.exists() and val_split_path.exists():
        train_files = {
            Path(line.strip()).name
            for line in train_split_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
        val_files = {
            Path(line.strip()).name
            for line in val_split_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
    elif train_images_dir.exists() and val_images_dir.exists():
        train_files = {path.name for path in train_images_dir.iterdir() if path.is_file()}
        val_files = {path.name for path in val_images_dir.iterdir() if path.is_file()}
    else:
        raise FileNotFoundError(
            "Could not infer train/val split. Expected either splits/train.txt + splits/val.txt "
            f"or train/images + val/images under {dataset_root}"
        )

    for ann in coco["annotations"]:
        annotations_by_image[ann["image_id"]].append(ann)

    tasks_all = []
    tasks_train = []
    tasks_val = []

    for image_id in sorted(images):
        image = images[image_id]
        width = int(image["width"])
        height = int(image["height"])
        file_name = Path(str(image["file_name"])).name
        if file_name not in image_path_by_name:
            raise FileNotFoundError(f"Image not found on disk for COCO entry: {image['file_name']}")
        image_path = image_path_by_name[file_name]
        results = []
        for ann in annotations_by_image.get(image_id, []):
            class_name = CLASS_NAMES[int(ann["category_id"])]
            bbox = tuple(float(v) for v in ann["bbox"])
            results.append(rect_result(str(ann["id"]), class_name, bbox, width, height))

        task = {
            "data": {
                "image": local_file_url(image_path, doc_root, args.host),
                "source": dataset_root.name,
                "split": "val" if file_name in val_files else "train",
                "sha256": image.get("sha256"),
            },
            "predictions": [
                {
                    "model_version": f"{dataset_root.name}-import",
                    "score": 1.0,
                    "result": results,
                }
            ],
        }
        tasks_all.append(task)
        if file_name in val_files:
            tasks_val.append(task)
        else:
            tasks_train.append(task)

    prefix = args.prefix
    tasks_name = f"tasks_{prefix}.json"
    tasks_train_name = f"tasks_{prefix}_train.json"
    tasks_val_name = f"tasks_{prefix}_val.json"
    config_name = f"project_config_{prefix}.xml"
    readme_name = f"README_{prefix}.md"

    write_json(label_studio_root / tasks_name, tasks_all)
    write_json(label_studio_root / tasks_train_name, tasks_train)
    write_json(label_studio_root / tasks_val_name, tasks_val)

    rect_labels = "\n".join(
        f'    <Label value="{name}" background="{CLASS_COLORS[name]}"/>'
        for name in CLASS_NAMES
    )
    config = f"""<View>
  <Header value="{args.header}"/>
  <Text name="info" value="{args.info}"/>
  <Image name="image" value="$image" zoom="true" rotateControl="true"/>
  <RectangleLabels name="bbox" toName="image" showInline="true">
{rect_labels}
  </RectangleLabels>
</View>
"""
    (label_studio_root / config_name).write_text(config, encoding="utf-8")

    summary = {
        "images": len(tasks_all),
        "annotations": len(coco["annotations"]),
        "train_images": len(tasks_train),
        "val_images": len(tasks_val),
    }
    write_readme(label_studio_root / readme_name, dataset_root, summary, config_name, tasks_name)
    print(json.dumps({
        "dataset_root": str(dataset_root),
        "tasks": tasks_name,
        "config": config_name,
        **summary,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
