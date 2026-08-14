"""Tiled inference for a flattened comic image or an existing bubble crop."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

from .model import build_text_effects_model


def load_model(checkpoint: Path, device: str | torch.device = "cpu") -> nn.Module:
    payload = torch.load(checkpoint, map_location=device, weights_only=False)
    model = build_text_effects_model(payload["config"])
    model.load_state_dict(payload["model"])
    model.inference_config = payload.get("inference", {})
    return model.to(device).eval()


def _weight(side: int) -> np.ndarray:
    vector = np.hanning(side).astype(np.float32)
    vector = np.maximum(vector, 0.08)
    return np.outer(vector, vector)


def predict(image_bgr: np.ndarray, model: nn.Module, *, tile: int = 512, overlap: int = 96, device: str | torch.device = "cpu") -> tuple[np.ndarray, np.ndarray]:
    """Return (exclusive labels, class probabilities) at original resolution."""
    if tile <= 0 or overlap < 0 or overlap >= tile:
        raise ValueError("tile must be positive and overlap must satisfy 0 <= overlap < tile")
    h, w = image_bgr.shape[:2]
    stride = tile - overlap
    ys = list(range(0, max(h - tile, 0) + 1, stride)); xs = list(range(0, max(w - tile, 0) + 1, stride))
    if not ys or ys[-1] != max(h - tile, 0): ys.append(max(h - tile, 0))
    if not xs or xs[-1] != max(w - tile, 0): xs.append(max(w - tile, 0))
    sums = np.zeros((model.config["num_classes"], h, w), dtype=np.float32)
    preserve_base_foreground = callable(getattr(model, "forward_with_base", None))
    base_sums = np.zeros_like(sums) if preserve_base_foreground else None
    weights = np.zeros((h, w), dtype=np.float32)
    window = _weight(tile)
    with torch.inference_mode():
        for y in ys:
            for x in xs:
                crop = image_bgr[y:y + tile, x:x + tile]
                ch, cw = crop.shape[:2]
                if ch != tile or cw != tile:
                    crop = cv2.copyMakeBorder(crop, 0, tile - ch, 0, tile - cw, cv2.BORDER_REFLECT_101)
                tensor = torch.from_numpy(crop.transpose(2, 0, 1).copy()).float().div_(255).sub_(0.5).div_(0.5)[None].to(device)
                if preserve_base_foreground:
                    refined_logits, base_logits = model.forward_with_base(tensor)
                    probabilities = torch.softmax(refined_logits, dim=1)[0].cpu().numpy()[:, :ch, :cw]
                    base_probabilities = torch.softmax(base_logits, dim=1)[0].cpu().numpy()[:, :ch, :cw]
                else:
                    probabilities = torch.softmax(model(tensor), dim=1)[0].cpu().numpy()[:, :ch, :cw]
                local_window = window[:ch, :cw]
                sums[:, y:y + ch, x:x + cw] += probabilities * local_window
                if base_sums is not None:
                    base_sums[:, y:y + ch, x:x + cw] += base_probabilities * local_window
                weights[y:y + ch, x:x + cw] += local_window
    probabilities = sums / np.maximum(weights, 1e-6)[None]
    labels = probabilities.argmax(axis=0).astype(np.uint8)
    if base_sums is not None:
        base_labels = (base_sums / np.maximum(weights, 1e-6)[None]).argmax(axis=0)
        refined_foreground_class = probabilities[1:].argmax(axis=0).astype(np.uint8) + 1
        labels = np.where(base_labels > 0, refined_foreground_class, 0).astype(np.uint8)
    return labels, probabilities


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--tile", type=int, default=None, help="Override the tile side stored in the checkpoint.")
    parser.add_argument("--overlap", type=int, default=None, help="Override the overlap stored in the checkpoint.")
    args = parser.parse_args()
    image = cv2.imread(str(args.image), cv2.IMREAD_COLOR)
    if image is None: raise FileNotFoundError(args.image)
    model = load_model(args.checkpoint, args.device)
    inference = getattr(model, "inference_config", {})
    tile = args.tile if args.tile is not None else int(inference.get("tile", 512))
    overlap = args.overlap if args.overlap is not None else int(inference.get("overlap", 96))
    labels, probabilities = predict(image, model, tile=tile, overlap=overlap, device=args.device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.output), labels)
    np.save(str(args.output.with_suffix(".npy")), probabilities)


if __name__ == "__main__":
    main()
