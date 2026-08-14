"""Measure deployed argmax errors on training-only exact PSD samples."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .infer import load_model, predict
from .labels import IGNORE


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--holdout-pages-json", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    holdout_pages = set(map(str, json.loads(args.holdout_pages_json.read_text(encoding="utf-8"))))
    manifest = json.loads((args.data / "manifest.json").read_text(encoding="utf-8"))
    rows = [row for row in manifest if str(row.get("psd")) not in holdout_pages]
    model = load_model(args.checkpoint, args.device)
    inference = getattr(model, "inference_config", {})
    tile, overlap = int(inference.get("tile", 768)), int(inference.get("overlap", 128))
    scores: list[dict] = []
    for index, row in enumerate(rows, 1):
        sample_id = str(row["id"])
        image = cv2.imread(str(args.data / "images" / f"{sample_id}.png"), cv2.IMREAD_COLOR)
        target = cv2.imread(str(args.data / "masks" / f"{sample_id}.png"), cv2.IMREAD_GRAYSCALE)
        if image is None or target is None:
            raise FileNotFoundError(sample_id)
        prediction, _ = predict(image, model, tile=tile, overlap=overlap, device=args.device)
        valid = target != IGNORE
        actual = (target > 0) & valid
        predicted = (prediction > 0) & valid
        intersection = int(np.count_nonzero(predicted & actual))
        predicted_pixels = int(np.count_nonzero(predicted))
        actual_pixels = int(np.count_nonzero(actual))
        union = int(np.count_nonzero(predicted | actual))
        supervised = int(np.count_nonzero(valid))
        scores.append({
            "id": sample_id,
            "psd": row.get("psd"),
            "variant": row.get("variant"),
            "intersection": intersection,
            "predicted": predicted_pixels,
            "actual": actual_pixels,
            "union": union,
            "false_positive": predicted_pixels - intersection,
            "false_negative": actual_pixels - intersection,
            "supervised": supervised,
            "iou": intersection / union if union else 1.0,
        })
        if index % 25 == 0 or index == len(rows):
            print(f"scored {index}/{len(rows)}", flush=True)

    aggregate_intersection = sum(row["intersection"] for row in scores)
    aggregate_union = sum(row["union"] for row in scores)
    report = {
        "checkpoint": str(args.checkpoint),
        "data": str(args.data),
        "protocol": "deployed five-class argmax; fixed holdout pages excluded",
        "samples": len(scores),
        "aggregate_binary_iou": aggregate_intersection / aggregate_union if aggregate_union else 0.0,
        "rows": scores,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("samples", "aggregate_binary_iou")}, indent=2))


if __name__ == "__main__":
    main()
