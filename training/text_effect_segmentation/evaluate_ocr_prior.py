"""Page-disjoint ablation of the bundled ComicTextDetector segmentation prior."""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import cv2
import numpy as np

from .evaluate import held_out_ids
from .infer import load_model, predict
from .labels import IGNORE


def comic_text_probability(net: cv2.dnn.Net, image: np.ndarray, side: int = 1024) -> np.ndarray:
    height, width = image.shape[:2]
    scale = min(side / width, side / height)
    resized_width = max(1, round(width * scale)); resized_height = max(1, round(height * scale))
    resized = cv2.resize(image, (resized_width, resized_height), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((side, side, 3), 114, dtype=np.uint8)
    left = (side - resized_width) // 2; top = (side - resized_height) // 2
    canvas[top:top + resized_height, left:left + resized_width] = resized
    net.setInput(cv2.dnn.blobFromImage(canvas, 1.0 / 255.0, (side, side), swapRB=False, crop=False))
    probability = net.forward(["seg"])[0][0, 0]
    probability = probability[top:top + resized_height, left:left + resized_width]
    return cv2.resize(probability, (width, height), interpolation=cv2.INTER_LINEAR)


def metrics(samples: list[dict], candidate: dict) -> dict[str, float | int]:
    intersection = predicted = actual = union = 0
    kernel = None
    radius = int(candidate.get("radius", 0))
    if radius:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius * 2 + 1, radius * 2 + 1))
    for sample in samples:
        foreground_probability = sample["foreground_probability"]
        prediction = foreground_probability >= float(candidate.get("base_threshold", 0.5))
        if candidate["kind"] == "add_near_ocr":
            core = sample["ocr_probability"] >= float(candidate["ocr_threshold"])
            near = cv2.dilate(core.astype(np.uint8), kernel).astype(bool) if kernel is not None else core
            prediction |= near & (foreground_probability >= float(candidate["near_threshold"]))
        elif candidate["kind"] == "sandwich":
            core = sample["ocr_probability"] >= float(candidate["ocr_threshold"])
            near = cv2.dilate(core.astype(np.uint8), kernel).astype(bool) if kernel is not None else core
            prediction = (foreground_probability >= float(candidate["high_threshold"])) | (
                near & (foreground_probability >= float(candidate["near_threshold"]))
            )
        valid = sample["valid"]
        prediction &= valid
        truth = sample["truth"]
        intersection += int(np.count_nonzero(prediction & truth))
        predicted += int(np.count_nonzero(prediction))
        actual += int(np.count_nonzero(truth))
        union += int(np.count_nonzero(prediction | truth))
    return {
        "intersection": intersection, "predicted": predicted, "actual": actual, "union": union,
        "iou": intersection / union if union else 0.0,
        "precision": intersection / predicted if predicted else 0.0,
        "recall": intersection / actual if actual else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--ocr-model", type=Path, required=True)
    parser.add_argument("--holdout-pages-json", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    pages = list(map(str, json.loads(args.holdout_pages_json.read_text(encoding="utf-8"))))
    calibration_pages = set(pages[::2]); evaluation_pages = set(pages[1::2])
    ids = held_out_ids(args.data, 417, "page", set(pages))
    rows = json.loads((args.data / "manifest.json").read_text(encoding="utf-8"))
    rows_by_id = {str(row["id"]): row for row in rows}
    model = load_model(args.checkpoint, args.device)
    inference = getattr(model, "inference_config", {})
    tile = int(inference.get("tile", 768)); overlap = int(inference.get("overlap", 128))
    ocr = cv2.dnn.readNetFromONNX(str(args.ocr_model))
    splits: dict[str, list[dict]] = {"calibration": [], "evaluation": []}
    for index, sample_id in enumerate(ids, 1):
        image = cv2.imread(str(args.data / "images" / f"{sample_id}.png"), cv2.IMREAD_COLOR)
        target = np.asarray(cv2.imread(str(args.data / "masks" / f"{sample_id}.png"), cv2.IMREAD_GRAYSCALE)).squeeze()
        _, probabilities = predict(image, model, tile=tile, overlap=overlap, device=args.device)
        page = str(rows_by_id[sample_id].get("psd"))
        splits["calibration" if page in calibration_pages else "evaluation"].append({
            "foreground_probability": 1.0 - probabilities[0],
            "ocr_probability": comic_text_probability(ocr, image),
            "valid": target != IGNORE,
            "truth": (target > 0) & (target != IGNORE),
        })
        if index % 5 == 0 or index == len(ids):
            print(f"predicted {index}/{len(ids)}", flush=True)

    candidates = [{"kind": "base", "base_threshold": 0.5}]
    for ocr_threshold, radius, near_threshold in itertools.product(
        (0.15, 0.25, 0.35, 0.45, 0.55), (2, 4, 8, 12, 20, 32), (0.08, 0.15, 0.25, 0.35, 0.45),
    ):
        candidates.append({
            "kind": "add_near_ocr", "base_threshold": 0.5,
            "ocr_threshold": ocr_threshold, "radius": radius, "near_threshold": near_threshold,
        })
    for ocr_threshold, radius, near_threshold, high_threshold in itertools.product(
        (0.2, 0.35, 0.5), (4, 8, 16, 28), (0.15, 0.3, 0.45), (0.55, 0.7, 0.85),
    ):
        candidates.append({
            "kind": "sandwich", "ocr_threshold": ocr_threshold, "radius": radius,
            "near_threshold": near_threshold, "high_threshold": high_threshold,
        })
    ranked = []
    for candidate in candidates:
        ranked.append({"candidate": candidate, "calibration": metrics(splits["calibration"], candidate)})
    selected = max(ranked, key=lambda row: row["calibration"]["iou"])
    selected["evaluation"] = metrics(splits["evaluation"], selected["candidate"])
    baseline = {"candidate": candidates[0], "calibration": metrics(splits["calibration"], candidates[0]), "evaluation": metrics(splits["evaluation"], candidates[0])}
    report = {
        "protocol": "candidate selected only on alternating 8 calibration pages; reported on other 8 pages",
        "selected": selected,
        "baseline": baseline,
        "evaluation_iou_delta": selected["evaluation"]["iou"] - baseline["evaluation"]["iou"],
        "top_calibration": sorted(ranked, key=lambda row: row["calibration"]["iou"], reverse=True)[:20],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("selected", "baseline", "evaluation_iou_delta")}, indent=2))


if __name__ == "__main__":
    main()
