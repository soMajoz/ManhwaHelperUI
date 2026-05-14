from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from urllib.parse import quote


OUTPUT_ROOT = Path(r"D:\detect_bubble_dataset")
LABEL_STUDIO_ROOT = OUTPUT_ROOT / "label_studio"
DATASET_ROOT = OUTPUT_ROOT / "main_detection_expanded"
COCO_PATH = DATASET_ROOT / "_annotations.coco.json"
LABEL_STUDIO_DOC_ROOT = OUTPUT_ROOT
TRAIN_SPLIT_PATH = DATASET_ROOT / "splits" / "train.txt"
VAL_SPLIT_PATH = DATASET_ROOT / "splits" / "val.txt"
LABEL_STUDIO_HOST = "http://localhost:8080"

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


def local_file_url(path: Path) -> str:
    relative = path.relative_to(LABEL_STUDIO_DOC_ROOT).as_posix()
    return f"{LABEL_STUDIO_HOST}/data/local-files/?d={quote(relative, safe='/')}"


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


def write_readme(summary: dict[str, int]) -> None:
    content = f"""# Label Studio imports

## Detection config
- Use: `D:\\detect_bubble_dataset\\label_studio\\project_config_detection.xml`

## Expanded detection project
- All tasks: `D:\\detect_bubble_dataset\\label_studio\\tasks_detection_expanded.json`
- Train only: `D:\\detect_bubble_dataset\\label_studio\\tasks_detection_expanded_train.json`
- Val only: `D:\\detect_bubble_dataset\\label_studio\\tasks_detection_expanded_val.json`

## Dataset summary
- Images: {summary['images']}
- Annotations: {summary['annotations']}
- Train images: {summary['train_images']}
- Val images: {summary['val_images']}

## Notes
- Tasks are generated from `D:\\detect_bubble_dataset\\main_detection_expanded\\_annotations.coco.json`
- Images are loaded from `D:\\detect_bubble_dataset\\main_detection_expanded\\images`
- Predictions are preloaded as rectangle boxes for review/correction
"""
    (LABEL_STUDIO_ROOT / "README_expanded_detection.md").write_text(content, encoding="utf-8")


def main() -> None:
    coco = json.loads(COCO_PATH.read_text(encoding="utf-8"))
    images = {image["id"]: image for image in coco["images"]}
    annotations_by_image: dict[int, list[dict]] = defaultdict(list)
    train_files = {
        Path(line.strip()).name
        for line in TRAIN_SPLIT_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    val_files = {
        Path(line.strip()).name
        for line in VAL_SPLIT_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    for ann in coco["annotations"]:
        annotations_by_image[ann["image_id"]].append(ann)

    tasks_all = []
    tasks_train = []
    tasks_val = []

    for image_id in sorted(images):
        image = images[image_id]
        width = int(image["width"])
        height = int(image["height"])
        image_path = DATASET_ROOT / "images" / image["file_name"]
        results = []
        for ann in annotations_by_image.get(image_id, []):
            class_name = CLASS_NAMES[int(ann["category_id"])]
            bbox = tuple(float(v) for v in ann["bbox"])
            results.append(rect_result(str(ann["id"]), class_name, bbox, width, height))

        task = {
            "data": {
                "image": local_file_url(image_path),
                "source": "main_detection_expanded",
                "split": "val" if image["file_name"] in val_files else "train",
                "sha256": image.get("sha256"),
            },
            "predictions": [
                {
                    "model_version": "expanded-detection-import",
                    "score": 1.0,
                    "result": results,
                }
            ],
        }
        tasks_all.append(task)
        if image["file_name"] in val_files:
            tasks_val.append(task)
        else:
            tasks_train.append(task)

    write_json(LABEL_STUDIO_ROOT / "tasks_detection_expanded.json", tasks_all)
    write_json(LABEL_STUDIO_ROOT / "tasks_detection_expanded_train.json", tasks_train)
    write_json(LABEL_STUDIO_ROOT / "tasks_detection_expanded_val.json", tasks_val)

    rect_labels = "\n".join(
        f'    <Label value="{name}" background="{CLASS_COLORS[name]}"/>'
        for name in CLASS_NAMES
    )
    config = f"""<View>
  <Header value="Expanded bubble detection dataset"/>
  <Text name="info" value="Review and correct boxes for the expanded detection dataset."/>
  <Image name="image" value="$image" zoom="true" rotateControl="true"/>
  <RectangleLabels name="bbox" toName="image" showInline="true">
{rect_labels}
  </RectangleLabels>
</View>
"""
    (LABEL_STUDIO_ROOT / "project_config_detection_expanded.xml").write_text(config, encoding="utf-8")

    summary = {
        "images": len(tasks_all),
        "annotations": len(coco["annotations"]),
        "train_images": len(tasks_train),
        "val_images": len(tasks_val),
    }
    write_readme(summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
