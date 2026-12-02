"""Foreground probability fusion for complementary text-effect segmenters."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from torch import nn

from .infer import load_model, predict


@dataclass(frozen=True)
class ForegroundEnsembleConfig:
    first_checkpoint: Path
    second_checkpoint: Path
    alpha_first: float
    threshold: float
    conditional_checkpoint: Path | None = None

    @classmethod
    def from_json(cls, path: Path) -> "ForegroundEnsembleConfig":
        payload = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            first_checkpoint=Path(payload["first_checkpoint"]),
            second_checkpoint=Path(payload["second_checkpoint"]),
            alpha_first=float(payload["alpha_first"]),
            threshold=float(payload["threshold"]),
            conditional_checkpoint=(
                Path(payload["conditional_checkpoint"])
                if payload.get("conditional_checkpoint")
                else None
            ),
        )


def _logit(probability: np.ndarray) -> np.ndarray:
    probability = np.clip(probability, 1e-5, 1.0 - 1e-5)
    return np.log(probability) - np.log1p(-probability)


def _sigmoid(logit: np.ndarray) -> np.ndarray:
    positive = logit >= 0
    result = np.empty_like(logit, dtype=np.float32)
    result[positive] = 1.0 / (1.0 + np.exp(-logit[positive]))
    exponential = np.exp(logit[~positive])
    result[~positive] = exponential / (1.0 + exponential)
    return result


def fuse_foreground_probabilities(
    first: np.ndarray,
    second: np.ndarray,
    *,
    alpha_first: float,
    threshold: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Fuse foreground confidence and keep the second model's effect class.

    Each source contributes the probability mass of every foreground class,
    transformed to log odds before interpolation.  The second (coherent)
    model supplies the conditional text/stroke/double-stroke/glow argmax once
    the fused binary decision accepts a pixel.
    """
    if not 0.0 <= alpha_first <= 1.0:
        raise ValueError("alpha_first must satisfy 0 <= alpha <= 1")
    if not 0.0 < threshold < 1.0:
        raise ValueError("threshold must satisfy 0 < threshold < 1")
    if first.ndim != 3 or second.ndim != 3:
        raise ValueError("class probabilities must have shape CxHxW")
    if first.shape[0] < 2 or second.shape[0] < 2:
        raise ValueError("each model must expose background and foreground classes")
    if first.shape[1:] != second.shape[1:]:
        raise ValueError(
            f"spatial shape mismatch: {first.shape[1:]} != {second.shape[1:]}"
        )

    first_foreground = 1.0 - first[0]
    second_foreground = 1.0 - second[0]
    fused_logit = (
        alpha_first * _logit(first_foreground)
        + (1.0 - alpha_first) * _logit(second_foreground)
    )
    fused_probability = _sigmoid(fused_logit)
    foreground_class = second[1:].argmax(axis=0).astype(np.uint8) + 1
    labels = np.where(
        fused_probability >= threshold,
        foreground_class,
        0,
    ).astype(np.uint8)
    return labels, fused_probability


def predict_ensemble(
    image_bgr: np.ndarray,
    first_model: nn.Module,
    second_model: nn.Module,
    *,
    conditional_model: nn.Module | None = None,
    alpha_first: float,
    threshold: float,
    device: str = "cpu",
) -> tuple[np.ndarray, np.ndarray]:
    """Run both tiled models and return labels plus five-class probabilities."""
    first_inference = getattr(first_model, "inference_config", {})
    second_inference = getattr(second_model, "inference_config", {})
    _, first_probability = predict(
        image_bgr,
        first_model,
        tile=int(first_inference.get("tile", 512)),
        overlap=int(first_inference.get("overlap", 96)),
        device=device,
    )
    _, second_probability = predict(
        image_bgr,
        second_model,
        tile=int(second_inference.get("tile", 512)),
        overlap=int(second_inference.get("overlap", 96)),
        device=device,
    )
    if conditional_model is None or conditional_model is second_model:
        conditional_probability = second_probability
    else:
        conditional_inference = getattr(conditional_model, "inference_config", {})
        _, conditional_probability = predict(
            image_bgr,
            conditional_model,
            tile=int(conditional_inference.get("tile", 512)),
            overlap=int(conditional_inference.get("overlap", 96)),
            device=device,
        )
    _, foreground_probability = fuse_foreground_probabilities(
        first_probability,
        second_probability,
        alpha_first=alpha_first,
        threshold=threshold,
    )
    conditional = conditional_probability[1:].copy()
    conditional /= np.maximum(conditional.sum(axis=0, keepdims=True), 1e-6)
    foreground_class = conditional.argmax(axis=0).astype(np.uint8) + 1
    labels = np.where(
        foreground_probability >= threshold,
        foreground_class,
        0,
    ).astype(np.uint8)
    class_probabilities = np.concatenate((
        (1.0 - foreground_probability)[None],
        conditional * foreground_probability[None],
    ), axis=0).astype(np.float32)
    return labels, class_probabilities


def load_ensemble(
    config: ForegroundEnsembleConfig,
    device: str = "cpu",
) -> tuple[nn.Module, nn.Module, nn.Module]:
    first = load_model(config.first_checkpoint, device)
    second = load_model(config.second_checkpoint, device)
    conditional = (
        second
        if config.conditional_checkpoint is None
        else load_model(config.conditional_checkpoint, device)
    )
    return first, second, conditional

