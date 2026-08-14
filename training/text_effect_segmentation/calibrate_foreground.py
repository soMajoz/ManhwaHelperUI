"""Calibrate a foreground threshold on pages disjoint from its evaluation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .evaluate import held_out_ids
from .infer import load_model, predict
from .labels import IGNORE


def aggregate(items: list[tuple[np.ndarray, np.ndarray, np.ndarray]], threshold: float) -> dict[str, float | int]:
    intersection = predicted = actual = union = 0
    for foreground_probability, target, valid in items:
        prediction = (foreground_probability >= threshold) & valid
        truth = (target > 0) & valid
        intersection += int(np.count_nonzero(prediction & truth))
        predicted += int(np.count_nonzero(prediction))
        actual += int(np.count_nonzero(truth))
        union += int(np.count_nonzero(prediction | truth))
    return {
        "threshold": threshold,
        "intersection": intersection,
        "predicted": predicted,
        "actual": actual,
        "union": union,
        "iou": intersection / union if union else 0.0,
        "precision": intersection / predicted if predicted else 0.0,
        "recall": intersection / actual if actual else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--holdout-pages-json", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    pages = list(map(str, json.loads(args.holdout_pages_json.read_text(encoding="utf-8"))))
    calibration_pages = set(pages[::2])
    evaluation_pages = set(pages[1::2])
    ids = held_out_ids(args.data, 417, "page", set(pages))
    rows = json.loads((args.data / "manifest.json").read_text(encoding="utf-8"))
    rows_by_id = {str(row["id"]): row for row in rows}
    model = load_model(args.checkpoint, args.device)
    inference = getattr(model, "inference_config", {})
    tile = int(inference.get("tile", 768)); overlap = int(inference.get("overlap", 128))
    splits: dict[str, list[tuple[np.ndarray, np.ndarray, np.ndarray]]] = {"calibration": [], "evaluation": []}
    for index, sample_id in enumerate(ids, 1):
        image = cv2.imread(str(args.data / "images" / f"{sample_id}.png"), cv2.IMREAD_COLOR)
        target = np.asarray(cv2.imread(str(args.data / "masks" / f"{sample_id}.png"), cv2.IMREAD_GRAYSCALE)).squeeze()
        _, probabilities = predict(image, model, tile=tile, overlap=overlap, device=args.device)
        foreground_probability = 1.0 - probabilities[0]
        page = str(rows_by_id[sample_id].get("psd"))
        split = "calibration" if page in calibration_pages else "evaluation"
        splits[split].append((foreground_probability, target, target != IGNORE))
        if index % 10 == 0 or index == len(ids):
            print(f"predicted {index}/{len(ids)}", flush=True)

    thresholds = np.linspace(0.08, 0.92, 85)
    calibration_sweep = [aggregate(splits["calibration"], float(threshold)) for threshold in thresholds]
    selected = max(calibration_sweep, key=lambda row: (row["iou"], -abs(row["threshold"] - 0.5)))
    report = {
        "checkpoint": str(args.checkpoint),
        "protocol": "alternating 8-page calibration / 8-page evaluation; threshold selected only on calibration",
        "calibration_pages": sorted(calibration_pages),
        "evaluation_pages": sorted(evaluation_pages),
        "selected_threshold": selected["threshold"],
        "calibration": selected,
        "evaluation": aggregate(splits["evaluation"], float(selected["threshold"])),
        "evaluation_default": aggregate(splits["evaluation"], 0.5),
        "calibration_sweep": calibration_sweep,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("selected_threshold", "calibration", "evaluation", "evaluation_default")}, indent=2))


if __name__ == "__main__":
    main()
