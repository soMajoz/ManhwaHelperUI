"""Check whether compact and pretrained foreground gates generalize as an ensemble."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .evaluate import held_out_ids
from .infer import load_model, predict
from .labels import IGNORE


def score(samples: list[dict], alpha: float, threshold: float) -> dict[str, float | int]:
    intersection = predicted = actual = union = 0
    for sample in samples:
        first = np.clip(sample["first"], 1e-5, 1.0 - 1e-5)
        second = np.clip(sample["second"], 1e-5, 1.0 - 1e-5)
        first_logit = np.log(first) - np.log1p(-first)
        second_logit = np.log(second) - np.log1p(-second)
        probability = 1.0 / (1.0 + np.exp(-(alpha * first_logit + (1.0 - alpha) * second_logit)))
        prediction = (probability >= threshold) & sample["valid"]
        truth = sample["truth"]
        intersection += int(np.count_nonzero(prediction & truth))
        predicted += int(np.count_nonzero(prediction))
        actual += int(np.count_nonzero(truth))
        union += int(np.count_nonzero(prediction | truth))
    return {
        "alpha_first": alpha, "threshold": threshold,
        "intersection": intersection, "predicted": predicted, "actual": actual, "union": union,
        "iou": intersection / union if union else 0.0,
        "precision": intersection / predicted if predicted else 0.0,
        "recall": intersection / actual if actual else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--first", type=Path, required=True)
    parser.add_argument("--second", type=Path, required=True)
    parser.add_argument("--holdout-pages-json", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    pages = list(map(str, json.loads(args.holdout_pages_json.read_text(encoding="utf-8"))))
    calibration_pages = set(pages[::2]); evaluation_pages = set(pages[1::2])
    ids = held_out_ids(args.data, 417, "page", set(pages))
    rows = json.loads((args.data / "manifest.json").read_text(encoding="utf-8"))
    rows_by_id = {str(row["id"]): row for row in rows}
    first_model = load_model(args.first, args.device); second_model = load_model(args.second, args.device)
    splits: dict[str, list[dict]] = {"calibration": [], "evaluation": []}
    for index, sample_id in enumerate(ids, 1):
        image = cv2.imread(str(args.data / "images" / f"{sample_id}.png"), cv2.IMREAD_COLOR)
        target = np.asarray(cv2.imread(str(args.data / "masks" / f"{sample_id}.png"), cv2.IMREAD_GRAYSCALE)).squeeze()
        _, first_probability = predict(image, first_model, tile=768, overlap=128, device=args.device)
        _, second_probability = predict(image, second_model, tile=768, overlap=128, device=args.device)
        page = str(rows_by_id[sample_id].get("psd"))
        splits["calibration" if page in calibration_pages else "evaluation"].append({
            "first": 1.0 - first_probability[0], "second": 1.0 - second_probability[0],
            "valid": target != IGNORE, "truth": (target > 0) & (target != IGNORE),
        })
        if index % 10 == 0 or index == len(ids):
            print(f"predicted {index}/{len(ids)}", flush=True)

    candidates = [
        score(splits["calibration"], float(alpha), float(threshold))
        for alpha in np.linspace(0.0, 1.0, 21)
        for threshold in np.linspace(0.40, 0.60, 21)
    ]
    selected = max(candidates, key=lambda row: row["iou"])
    evaluation = score(splits["evaluation"], float(selected["alpha_first"]), float(selected["threshold"]))
    first_only = score(splits["evaluation"], 1.0, 0.5)
    second_only = score(splits["evaluation"], 0.0, 0.5)
    report = {
        "protocol": "alpha and threshold selected on alternating 8 pages; evaluated on the other 8",
        "first": str(args.first), "second": str(args.second),
        "selected_calibration": selected, "selected_evaluation": evaluation,
        "first_only_evaluation": first_only, "second_only_evaluation": second_only,
        "delta_vs_best_single_evaluation": evaluation["iou"] - max(first_only["iou"], second_only["iou"]),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
