"""Application-facing adapter for the PSD-trained text-effect segmenter."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from training.text_effect_segmentation.infer import load_model, predict
from training.text_effect_segmentation.labels import CLASS_NAMES


class TextEffectsSegmenter:
    """Lazy wrapper returning semantic masks for a BGR page or bubble crop."""

    def __init__(self, checkpoint: str | Path, device: str | None = None, *, tile: int | None = None, overlap: int | None = None) -> None:
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = load_model(Path(checkpoint), self.device)
        inference = getattr(self.model, "inference_config", {})
        self.tile = int(tile if tile is not None else inference.get("tile", 512))
        self.overlap = int(overlap if overlap is not None else inference.get("overlap", 96))

    def segment(self, image_bgr: np.ndarray) -> dict[str, np.ndarray]:
        labels, probabilities = predict(image_bgr, self.model, tile=self.tile, overlap=self.overlap, device=self.device)
        masks = {name: (labels == class_id).astype(np.uint8) * 255 for class_id, name in CLASS_NAMES.items()}
        return {"labels": labels, "probabilities": probabilities, "masks": masks}
