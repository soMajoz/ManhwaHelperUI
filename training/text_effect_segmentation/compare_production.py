"""Compare the production YOLO segmenter with the current semantic model.

The production checkpoint has three foreground classes (text, stroke, glow),
whereas the semantic model also separates the second outline.  The primary
comparison therefore uses a common four-class ontology:

    background, text, outline (stroke + double stroke), glow

The script also reports the semantic model's native five-class scores and
renders a 25-sample paired contact sheet.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from utils.yolo_style_detector import YOLOSegmentStyleDetector, YOLOStyleDetectorConfig

from .evaluate import held_out_ids
from .infer import load_model, predict
from .labels import CLASS_NAMES, IGNORE, NUM_CLASSES


COMMON_NAMES = ("background", "text", "outline", "glow")
COLORS = {
    1: (255, 220, 30),   # text: cyan in BGR
    2: (40, 210, 255),   # first/combined outline: yellow
    3: (220, 40, 255),   # double outline: magenta
    4: (70, 230, 70),    # glow: green
}


@dataclass
class Counts:
    intersection: np.ndarray
    union: np.ndarray
    predicted: np.ndarray
    actual: np.ndarray

    @classmethod
    def empty(cls, classes: int) -> "Counts":
        return cls(*(np.zeros(classes, dtype=np.int64) for _ in range(4)))

    def update(self, prediction: np.ndarray, target: np.ndarray, valid: np.ndarray) -> None:
        for class_id in range(len(self.intersection)):
            pred = (prediction == class_id) & valid
            truth = (target == class_id) & valid
            self.intersection[class_id] += np.count_nonzero(pred & truth)
            self.union[class_id] += np.count_nonzero(pred | truth)
            self.predicted[class_id] += np.count_nonzero(pred)
            self.actual[class_id] += np.count_nonzero(truth)

    def metrics(self, names: tuple[str, ...] | list[str]) -> dict[str, dict[str, float | int | None]]:
        result: dict[str, dict[str, float | int | None]] = {}
        for class_id, name in enumerate(names):
            tp = int(self.intersection[class_id])
            predicted = int(self.predicted[class_id])
            actual = int(self.actual[class_id])
            union = int(self.union[class_id])
            result[name] = {
                "precision": tp / predicted if predicted else None,
                "recall": tp / actual if actual else None,
                "iou": tp / union if union else None,
                "dice": (2 * tp) / (predicted + actual) if predicted + actual else None,
                "predicted_pixels": predicted,
                "actual_pixels": actual,
            }
        return result


def to_common(target: np.ndarray) -> np.ndarray:
    common = np.zeros_like(target, dtype=np.uint8)
    common[target == 1] = 1
    common[(target == 2) | (target == 3)] = 2
    common[target == 4] = 3
    common[target == IGNORE] = IGNORE
    return common


def production_labels(class_masks: dict[int, np.ndarray], shape: tuple[int, int]) -> np.ndarray:
    """Use the same visual priority as the production style analyzer."""
    labels = np.zeros(shape, dtype=np.uint8)
    glow = class_masks.get(2)
    outline = class_masks.get(1)
    text = class_masks.get(0)
    if glow is not None:
        labels[glow > 0] = 3
    if outline is not None:
        labels[outline > 0] = 2
    if text is not None:
        labels[text > 0] = 1
    return labels


def semantic_to_common(labels: np.ndarray) -> np.ndarray:
    result = np.zeros_like(labels, dtype=np.uint8)
    result[labels == 1] = 1
    result[(labels == 2) | (labels == 3)] = 2
    result[labels == 4] = 3
    return result


def binary_metrics(prediction: np.ndarray, target: np.ndarray, valid: np.ndarray) -> dict[str, float | int | None]:
    pred = (prediction > 0) & valid
    truth = (target > 0) & valid
    tp = int(np.count_nonzero(pred & truth))
    predicted = int(np.count_nonzero(pred))
    actual = int(np.count_nonzero(truth))
    union = int(np.count_nonzero(pred | truth))
    return {
        "intersection": tp,
        "predicted": predicted,
        "actual": actual,
        "union": union,
        "precision": tp / predicted if predicted else None,
        "recall": tp / actual if actual else None,
        "iou": tp / union if union else None,
        "dice": (2 * tp) / (predicted + actual) if predicted + actual else None,
    }


def aggregate_binary(rows: list[dict[str, Any]]) -> dict[str, float | int | None]:
    values = {key: sum(int(row[key]) for row in rows) for key in ("intersection", "predicted", "actual", "union")}
    tp, predicted, actual, union = (values[key] for key in ("intersection", "predicted", "actual", "union"))
    return {
        **values,
        "precision": tp / predicted if predicted else None,
        "recall": tp / actual if actual else None,
        "iou": tp / union if union else None,
        "dice": (2 * tp) / (predicted + actual) if predicted + actual else None,
    }


def mean_available_iou(metrics: dict[str, dict[str, Any]], names: tuple[str, ...]) -> float | None:
    """Average only classes represented by ground-truth pixels."""
    values = [metrics[name]["iou"] for name in names if metrics[name]["iou"] is not None]
    return float(np.mean(values)) if values else None


def _overlay(image: np.ndarray, labels: np.ndarray, *, common: bool) -> np.ndarray:
    result = image.copy()
    palette = {1: COLORS[1], 2: COLORS[2], 3: COLORS[4]} if common else COLORS
    for class_id, color in palette.items():
        mask = labels == class_id
        if not np.any(mask):
            continue
        color_layer = np.empty_like(result)
        color_layer[:] = color
        result[mask] = cv2.addWeighted(result, 0.42, color_layer, 0.58, 0)[mask]
    return result


def _fit(image: np.ndarray, width: int, height: int) -> np.ndarray:
    canvas = np.full((height, width, 3), 245, dtype=np.uint8)
    scale = min(width / image.shape[1], height / image.shape[0])
    new_w = max(1, int(round(image.shape[1] * scale)))
    new_h = max(1, int(round(image.shape[0] * scale)))
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    x = (width - new_w) // 2
    y = (height - new_h) // 2
    canvas[y:y + new_h, x:x + new_w] = resized
    return canvas


def _select_examples(rows: list[dict[str, Any]], count: int = 25) -> list[dict[str, Any]]:
    positives = [row for row in rows if row["target_foreground_pixels"] > 0]
    negatives = [row for row in rows if row["target_foreground_pixels"] == 0]
    positives.sort(key=lambda row: row["delta_binary_iou"], reverse=True)
    chosen: list[dict[str, Any]] = []
    chosen.extend(positives[:10])
    chosen.extend(positives[-5:])
    if positives:
        middle = positives[5:-5] if len(positives) > 10 else positives
        for index in np.linspace(0, max(0, len(middle) - 1), min(5, len(middle)), dtype=int):
            chosen.append(middle[int(index)])
    negatives.sort(key=lambda row: row["production_foreground_pixels"], reverse=True)
    chosen.extend(negatives[:5])
    unique: list[dict[str, Any]] = []
    seen: set[str] = set()
    for row in chosen + rows:
        if row["id"] not in seen:
            unique.append(row)
            seen.add(row["id"])
        if len(unique) == count:
            break
    return unique


def render_contact_sheet(
    output: Path,
    rows: list[dict[str, Any]],
    images: dict[str, np.ndarray],
    targets: dict[str, np.ndarray],
    production: dict[str, np.ndarray],
    semantic: dict[str, np.ndarray],
) -> None:
    selected = _select_examples(rows)
    columns = 5
    cell_w, cell_h = 436, 326
    panel_w, panel_h = 210, 132
    sheet = np.full((((len(selected) + columns - 1) // columns) * cell_h, columns * cell_w, 3), 250, dtype=np.uint8)
    for index, row in enumerate(selected):
        sample_id = row["id"]
        image = images[sample_id]
        target = targets[sample_id]
        old = production[sample_id]
        new = semantic[sample_id]
        panels = (
            ("INPUT", image),
            ("GROUND TRUTH", _overlay(image, target, common=False)),
            ("PRODUCTION", _overlay(image, old, common=True)),
            ("CURRENT", _overlay(image, new, common=False)),
        )
        cell = np.full((cell_h, cell_w, 3), 250, dtype=np.uint8)
        cv2.putText(cell, f"{sample_id}  union IoU {row['production_binary_iou']:.3f}->{row['semantic_binary_iou']:.3f}",
                    (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (20, 20, 20), 1, cv2.LINE_AA)
        for panel_index, (title, panel) in enumerate(panels):
            px = 5 + (panel_index % 2) * 216
            py = 23 + (panel_index // 2) * 150
            cv2.putText(cell, title, (px, py + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (35, 35, 35), 1, cv2.LINE_AA)
            cell[py + 15:py + 15 + panel_h, px:px + panel_w] = _fit(panel, panel_w, panel_h)
        row_y = (index // columns) * cell_h
        col_x = (index % columns) * cell_w
        sheet[row_y:row_y + cell_h, col_x:col_x + cell_w] = cell
    output.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output), sheet)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--semantic-checkpoint", type=Path, required=True)
    parser.add_argument("--production-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=417)
    parser.add_argument("--group-by", choices=("layer", "page"), default="page")
    parser.add_argument("--holdout-pages-json", type=Path, default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    holdout_pages = None if args.holdout_pages_json is None else set(json.loads(args.holdout_pages_json.read_text(encoding="utf-8")))
    ids = held_out_ids(args.data, args.seed, args.group_by, holdout_pages)
    images: dict[str, np.ndarray] = {}
    targets: dict[str, np.ndarray] = {}
    for sample_id in ids:
        image = cv2.imread(str(args.data / "images" / f"{sample_id}.png"), cv2.IMREAD_COLOR)
        target = cv2.imread(str(args.data / "masks" / f"{sample_id}.png"), cv2.IMREAD_GRAYSCALE)
        if image is None or target is None:
            raise FileNotFoundError(sample_id)
        # Ultralytics patches cv2.imread in some releases and may preserve a
        # singleton channel even with IMREAD_GRAYSCALE.
        target = np.asarray(target).squeeze()
        if target.ndim != 2:
            raise ValueError(f"Expected a 2D label raster for {sample_id}, got {target.shape}")
        images[sample_id] = image
        targets[sample_id] = target

    production_config = YOLOStyleDetectorConfig(debug_save_seg=False, debug_console=False, segment_conf=0.05)
    production_detector = YOLOSegmentStyleDetector(str(args.production_checkpoint), production_config)
    if not production_detector.is_available:
        raise RuntimeError(production_detector.unavailable_reason)
    production_predictions: dict[str, np.ndarray] = {}
    for index, sample_id in enumerate(ids, 1):
        masks, _ = production_detector._run_segment(images[sample_id])
        production_predictions[sample_id] = production_labels(masks, images[sample_id].shape[:2])
        if index % 10 == 0 or index == len(ids):
            print(f"production {index}/{len(ids)}", flush=True)
    del production_detector
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    semantic_model = load_model(args.semantic_checkpoint, args.device)
    inference = getattr(semantic_model, "inference_config", {})
    tile = int(inference.get("tile", 512))
    overlap = int(inference.get("overlap", 96))
    semantic_predictions: dict[str, np.ndarray] = {}
    for index, sample_id in enumerate(ids, 1):
        labels, _ = predict(images[sample_id], semantic_model, tile=tile, overlap=overlap, device=args.device)
        semantic_predictions[sample_id] = labels
        if index % 10 == 0 or index == len(ids):
            print(f"semantic {index}/{len(ids)}", flush=True)

    production_counts = Counts.empty(len(COMMON_NAMES))
    semantic_common_counts = Counts.empty(len(COMMON_NAMES))
    semantic_native_counts = Counts.empty(NUM_CLASSES)
    production_binary_rows: list[dict[str, Any]] = []
    semantic_binary_rows: list[dict[str, Any]] = []
    sample_rows: list[dict[str, Any]] = []
    negative_valid_pixels = 0
    negative_production_pixels = 0
    negative_semantic_pixels = 0
    positive_samples = 0
    production_hit_samples = 0
    semantic_hit_samples = 0
    production_iou10_samples = 0
    semantic_iou10_samples = 0

    for sample_id in ids:
        target = targets[sample_id]
        valid = target != IGNORE
        common_target = to_common(target)
        old = production_predictions[sample_id]
        new_native = semantic_predictions[sample_id]
        new_common = semantic_to_common(new_native)
        production_counts.update(old, common_target, valid)
        semantic_common_counts.update(new_common, common_target, valid)
        semantic_native_counts.update(new_native, target, valid)
        old_binary = binary_metrics(old, common_target, valid)
        new_binary = binary_metrics(new_common, common_target, valid)
        production_binary_rows.append(old_binary)
        semantic_binary_rows.append(new_binary)
        target_pixels = int(old_binary["actual"])
        old_pixels = int(old_binary["predicted"])
        new_pixels = int(new_binary["predicted"])
        if target_pixels:
            positive_samples += 1
            production_hit_samples += int(old_binary["intersection"] > 0)
            semantic_hit_samples += int(new_binary["intersection"] > 0)
            production_iou10_samples += int(float(old_binary["iou"] or 0.0) >= 0.1)
            semantic_iou10_samples += int(float(new_binary["iou"] or 0.0) >= 0.1)
        else:
            valid_pixels = int(np.count_nonzero(valid))
            negative_valid_pixels += valid_pixels
            negative_production_pixels += old_pixels
            negative_semantic_pixels += new_pixels
        old_iou = float(old_binary["iou"] or 0.0)
        new_iou = float(new_binary["iou"] or 0.0)
        sample_rows.append({
            "id": sample_id,
            "target_foreground_pixels": target_pixels,
            "production_foreground_pixels": old_pixels,
            "semantic_foreground_pixels": new_pixels,
            "production_binary_iou": old_iou,
            "semantic_binary_iou": new_iou,
            "delta_binary_iou": new_iou - old_iou,
        })

    production_common = production_counts.metrics(COMMON_NAMES)
    semantic_common = semantic_common_counts.metrics(COMMON_NAMES)
    native_names = tuple(CLASS_NAMES[index] for index in range(NUM_CLASSES))
    semantic_native = semantic_native_counts.metrics(native_names)
    old_binary_aggregate = aggregate_binary(production_binary_rows)
    new_binary_aggregate = aggregate_binary(semantic_binary_rows)
    foreground_names = COMMON_NAMES[1:]
    old_mean = mean_available_iou(production_common, foreground_names)
    new_mean = mean_available_iou(semantic_common, foreground_names)
    if old_mean is None or new_mean is None:
        raise RuntimeError("Holdout has no foreground classes")

    manifest_rows = json.loads((args.data / "manifest.json").read_text(encoding="utf-8"))
    rows_by_id = {str(row["id"]): row for row in manifest_rows}
    heldout_pages = sorted({str(rows_by_id.get(sample_id, {}).get("psd", sample_id)) for sample_id in ids})
    report = {
        "dataset": str(args.data),
        "heldout": {
            "seed": args.seed,
            "group_by": args.group_by,
            "samples": len(ids),
            "source_pages": len(heldout_pages),
            "positive_samples": positive_samples,
            "negative_samples": len(ids) - positive_samples,
            "ids": ids,
        },
        "production": {
            "checkpoint": str(args.production_checkpoint),
            "classes": ["text", "stroke", "glow"],
            "input_size": 640,
            "confidence": 0.05,
            "common_metrics": production_common,
            "mean_foreground_iou": old_mean,
            "binary_foreground": old_binary_aggregate,
            "positive_sample_any_overlap_recall": production_hit_samples / positive_samples if positive_samples else None,
            "positive_sample_iou_at_0_1_recall": production_iou10_samples / positive_samples if positive_samples else None,
            "negative_pixel_false_positive_rate": negative_production_pixels / negative_valid_pixels if negative_valid_pixels else None,
        },
        "semantic": {
            "checkpoint": str(args.semantic_checkpoint),
            "classes": list(native_names),
            "tile": tile,
            "overlap": overlap,
            "common_metrics": semantic_common,
            "mean_foreground_iou": new_mean,
            "binary_foreground": new_binary_aggregate,
            "native_five_class_metrics": semantic_native,
            "native_mean_foreground_iou": mean_available_iou(semantic_native, native_names[1:]),
            "positive_sample_any_overlap_recall": semantic_hit_samples / positive_samples if positive_samples else None,
            "positive_sample_iou_at_0_1_recall": semantic_iou10_samples / positive_samples if positive_samples else None,
            "negative_pixel_false_positive_rate": negative_semantic_pixels / negative_valid_pixels if negative_valid_pixels else None,
        },
        "difference": {
            "mean_foreground_iou_points": new_mean - old_mean,
            "mean_foreground_iou_relative": (new_mean / old_mean - 1.0) if old_mean else None,
            "binary_iou_points": float(new_binary_aggregate["iou"]) - float(old_binary_aggregate["iou"]),
            "binary_iou_relative": (float(new_binary_aggregate["iou"]) / float(old_binary_aggregate["iou"]) - 1.0) if old_binary_aggregate["iou"] else None,
        },
        "samples": sample_rows,
    }
    report_path = args.output / "comparison_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    render_contact_sheet(
        args.output / "comparison_25.png", sample_rows, images, targets,
        production_predictions, semantic_predictions,
    )
    print(json.dumps({key: report[key] for key in ("heldout", "production", "semantic", "difference")}, ensure_ascii=False, indent=2))
    print(f"report={report_path}")


if __name__ == "__main__":
    main()
