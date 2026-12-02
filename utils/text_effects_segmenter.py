"""Application-facing adapter for the PSD-trained text-effect segmenter."""
from __future__ import annotations

from pathlib import Path
import weakref

import numpy as np
import torch

from training.text_effect_segmentation.infer import load_model, predict
from training.text_effect_segmentation.ensemble import (
    ForegroundEnsembleConfig,
    load_ensemble,
    predict_ensemble,
)
from training.text_effect_segmentation.labels import CLASS_NAMES


_SEGMENTER_CACHE: weakref.WeakValueDictionary = weakref.WeakValueDictionary()


class TextEffectsSegmenter:
    """Lazy wrapper returning semantic masks for a BGR page or bubble crop."""

    def __init__(self, checkpoint: str | Path, device: str | None = None, *, tile: int | None = None, overlap: int | None = None) -> None:
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        checkpoint_path = Path(checkpoint)
        self.ensemble_config: ForegroundEnsembleConfig | None = None
        self.first_model = self.second_model = self.conditional_model = None
        if checkpoint_path.suffix.lower() == ".json":
            if tile is not None or overlap is not None:
                raise ValueError("Ensemble members use their checkpoint inference geometry")
            self.ensemble_config = ForegroundEnsembleConfig.from_json(checkpoint_path)
            self.first_model, self.second_model, self.conditional_model = load_ensemble(
                self.ensemble_config,
                self.device,
            )
            self.model = None
            self.tile = self.overlap = None
        else:
            self.model = load_model(checkpoint_path, self.device)
            inference = getattr(self.model, "inference_config", {})
            self.tile = int(tile if tile is not None else inference.get("tile", 512))
            self.overlap = int(overlap if overlap is not None else inference.get("overlap", 96))

    def segment(self, image_bgr: np.ndarray) -> dict[str, np.ndarray]:
        if self.ensemble_config is not None:
            labels, probabilities = predict_ensemble(
                image_bgr,
                self.first_model,
                self.second_model,
                conditional_model=self.conditional_model,
                alpha_first=self.ensemble_config.alpha_first,
                threshold=self.ensemble_config.threshold,
                device=self.device,
            )
        else:
            labels, probabilities = predict(image_bgr, self.model, tile=self.tile, overlap=self.overlap, device=self.device)
        masks = {name: (labels == class_id).astype(np.uint8) * 255 for class_id, name in CLASS_NAMES.items()}
        return {"labels": labels, "probabilities": probabilities, "masks": masks}


def get_text_effects_segmenter(
    checkpoint: str | Path,
    device: str | None = None,
) -> TextEffectsSegmenter:
    """Share one loaded ensemble between OCR detection and style analysis.

    Both application paths use the same PSD-trained model. A weak cache avoids
    loading three large networks twice while still allowing them to be freed
    when no worker or OCR handler references them anymore.
    """
    path = Path(checkpoint).expanduser().resolve()
    resolved_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    key = (str(path), resolved_device)
    cached = _SEGMENTER_CACHE.get(key)
    if cached is not None:
        return cached
    segmenter = TextEffectsSegmenter(path, device=resolved_device)
    _SEGMENTER_CACHE[key] = segmenter
    return segmenter
