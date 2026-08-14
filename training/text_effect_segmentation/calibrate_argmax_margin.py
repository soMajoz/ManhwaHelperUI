"""Calibrate the actual five-class argmax foreground decision.

The foreground-gated network preserves conditional effect probabilities.  A
binary decision based on ``1 - p(background)`` is therefore not equivalent to
the deployed five-class argmax: four individually weak foreground classes can
sum above 0.5 while background is still the most likely single class.  This
tool calibrates the deployed score, ``max(foreground logits) - background
logit``, on pages disjoint from evaluation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .evaluate import held_out_ids
from .infer import load_model, predict
from .labels import IGNORE


def aggregate(items: list[tuple[np.ndarray, np.ndarray, np.ndarray]], margin: float) -> dict[str, float | int]:
    intersection = predicted = actual = union = 0
    for score, target, valid in items:
        prediction = (score >= margin) & valid
        truth = (target > 0) & valid
        intersection += int(np.count_nonzero(prediction & truth))
        predicted += int(np.count_nonzero(prediction))
        actual += int(np.count_nonzero(truth))
        union += int(np.count_nonzero(prediction | truth))
    return {
        "margin": margin,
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
    calibration_pages, evaluation_pages = set(pages[::2]), set(pages[1::2])
    ids = held_out_ids(args.data, 417, "page", set(pages))
    rows = json.loads((args.data / "manifest.json").read_text(encoding="utf-8"))
    rows_by_id = {str(row["id"]): row for row in rows}
    model = load_model(args.checkpoint, args.device)
    inference = getattr(model, "inference_config", {})
    tile, overlap = int(inference.get("tile", 768)), int(inference.get("overlap", 128))
    splits: dict[str, list[tuple[np.ndarray, np.ndarray, np.ndarray]]] = {"calibration": [], "evaluation": []}
    for index, sample_id in enumerate(ids, 1):
        image = cv2.imread(str(args.data / "images" / f"{sample_id}.png"), cv2.IMREAD_COLOR)
        target = cv2.imread(str(args.data / "masks" / f"{sample_id}.png"), cv2.IMREAD_GRAYSCALE)
        if image is None or target is None:
            raise FileNotFoundError(sample_id)
        _, probabilities = predict(image, model, tile=tile, overlap=overlap, device=args.device)
        eps = np.finfo(np.float32).tiny
        score = np.log(np.maximum(probabilities[1:].max(axis=0), eps)) - np.log(np.maximum(probabilities[0], eps))
        page = str(rows_by_id[sample_id].get("psd"))
        split = "calibration" if page in calibration_pages else "evaluation"
        splits[split].append((score, target, target != IGNORE))
        if index % 10 == 0 or index == len(ids):
            print(f"predicted {index}/{len(ids)}", flush=True)

    margins = np.linspace(-1.5, 1.5, 121)
    sweep = [aggregate(splits["calibration"], float(margin)) for margin in margins]
    selected = max(sweep, key=lambda row: (row["iou"], -abs(row["margin"])))
    report = {
        "checkpoint": str(args.checkpoint),
        "protocol": "argmax logit margin selected on alternating 8 pages; evaluated on the other 8",
        "calibration_pages": sorted(calibration_pages),
        "evaluation_pages": sorted(evaluation_pages),
        "selected_margin": selected["margin"],
        "calibration": selected,
        "evaluation": aggregate(splits["evaluation"], float(selected["margin"])),
        "evaluation_default_argmax": aggregate(splits["evaluation"], 0.0),
        "calibration_sweep": sweep,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("selected_margin", "calibration", "evaluation", "evaluation_default_argmax")}, indent=2))


if __name__ == "__main__":
    main()
