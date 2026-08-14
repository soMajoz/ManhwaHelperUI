"""Grouped, per-class validation report for a text-effect segmentation checkpoint."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from .labels import CLASS_NAMES, NUM_CLASSES
from .model import build_text_effects_model
from .train import EffectsDataset, IGNORE_INDEX, choose_validation_groups


def held_out_ids(root: Path, seed: int, group_by: str = "layer", holdout_pages: set[str] | None = None) -> list[str]:
    ids = sorted(path.stem for path in (root / "images").glob("*.png"))
    rows = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    row_by_id = {str(row["id"]): row for row in rows}
    groups: dict[tuple[str, str], list[str]] = {}
    for sample_id in ids:
        row = row_by_id.get(sample_id, {})
        page = str(row.get("psd", sample_id))
        groups.setdefault((page, "__page__" if group_by == "page" else str(row.get("layer_id", sample_id))), []).append(sample_id)
    if holdout_pages is not None:
        return [sample_id for key, group in groups.items() if key[0] in holdout_pages for sample_id in group]
    wanted = max(1, round(len(ids) * 0.1))
    return [sample_id for group in choose_validation_groups(list(groups.values()), wanted, seed) for sample_id in group]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--train-side", type=int, default=512)
    parser.add_argument("--seed", type=int, default=417)
    parser.add_argument("--group-by", choices=("layer", "page"), default="layer")
    parser.add_argument("--holdout-pages-json", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    device = torch.device(args.device)
    payload = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = build_text_effects_model(payload["config"]).to(device).eval()
    model.load_state_dict(payload["model"])
    holdout_pages = None if args.holdout_pages_json is None else set(json.loads(args.holdout_pages_json.read_text(encoding="utf-8")))
    ids = held_out_ids(args.data, args.seed, args.group_by, holdout_pages)
    loader = DataLoader(EffectsDataset(args.data, ids, augment=False, train_side=args.train_side), args.batch_size)
    intersection = np.zeros(NUM_CLASSES, np.int64); union = np.zeros(NUM_CLASSES, np.int64)
    binary_intersection = binary_union = binary_predicted = binary_actual = 0
    negative_predicted = negative_valid = 0
    with torch.inference_mode():
        for image, target in loader:
            prediction = model(image.to(device)).argmax(1).cpu().numpy()
            actual = target.numpy()
            valid = actual != IGNORE_INDEX
            predicted_foreground = (prediction > 0) & valid
            actual_foreground = (actual > 0) & valid
            binary_intersection += np.count_nonzero(predicted_foreground & actual_foreground)
            binary_union += np.count_nonzero(predicted_foreground | actual_foreground)
            binary_predicted += np.count_nonzero(predicted_foreground)
            binary_actual += np.count_nonzero(actual_foreground)
            for sample_index in range(len(actual)):
                if not np.any(actual_foreground[sample_index]):
                    negative_predicted += np.count_nonzero(predicted_foreground[sample_index])
                    negative_valid += np.count_nonzero(valid[sample_index])
            for class_id in range(NUM_CLASSES):
                predicted_mask = (prediction == class_id) & valid
                actual_mask = (actual == class_id) & valid
                intersection[class_id] += np.count_nonzero(predicted_mask & actual_mask)
                union[class_id] += np.count_nonzero(predicted_mask | actual_mask)
    iou = {CLASS_NAMES[class_id]: float(intersection[class_id] / union[class_id]) if union[class_id] else None for class_id in range(NUM_CLASSES)}
    report = {
        "validation_samples": len(ids),
        "iou": iou,
        "mean_effect_iou": float(np.mean([iou[CLASS_NAMES[i]] for i in range(1, NUM_CLASSES) if iou[CLASS_NAMES[i]] is not None])),
        "binary_foreground": {
            "iou": binary_intersection / binary_union if binary_union else None,
            "precision": binary_intersection / binary_predicted if binary_predicted else None,
            "recall": binary_intersection / binary_actual if binary_actual else None,
            "dice": (2 * binary_intersection) / (binary_predicted + binary_actual) if binary_predicted + binary_actual else None,
            "predicted_pixels": int(binary_predicted),
            "actual_pixels": int(binary_actual),
        },
        "trusted_negative_pixel_false_positive_rate": negative_predicted / negative_valid if negative_valid else None,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
