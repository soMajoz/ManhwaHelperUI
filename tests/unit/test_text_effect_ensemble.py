from __future__ import annotations

import numpy as np
import pytest
from pathlib import Path

from training.text_effect_segmentation.ensemble import (
    ForegroundEnsembleConfig,
    fuse_foreground_probabilities,
    predict_ensemble,
)


def test_fusion_uses_blended_foreground_and_second_conditional_classes():
    first = np.array([
        [[0.10, 0.90]],
        [[0.80, 0.05]],
        [[0.10, 0.05]],
    ], dtype=np.float32)
    second = np.array([
        [[0.40, 0.60]],
        [[0.10, 0.05]],
        [[0.20, 0.25]],
        [[0.25, 0.05]],
        [[0.05, 0.05]],
    ], dtype=np.float32)

    labels, probability = fuse_foreground_probabilities(
        first,
        second,
        alpha_first=0.5,
        threshold=0.5,
    )

    assert probability.shape == (1, 2)
    assert probability[0, 0] > 0.5
    assert probability[0, 1] < 0.5
    assert labels.tolist() == [[3, 0]]


def test_fusion_rejects_invalid_alpha_threshold_and_spatial_shape():
    first = np.full((3, 2, 2), 1 / 3, dtype=np.float32)
    second = np.full((5, 2, 2), 1 / 5, dtype=np.float32)

    with pytest.raises(ValueError, match="alpha"):
        fuse_foreground_probabilities(first, second, alpha_first=1.1, threshold=0.5)
    with pytest.raises(ValueError, match="threshold"):
        fuse_foreground_probabilities(first, second, alpha_first=0.5, threshold=0.0)
    with pytest.raises(ValueError, match="spatial"):
        fuse_foreground_probabilities(
            first,
            np.full((5, 3, 2), 1 / 5, dtype=np.float32),
            alpha_first=0.5,
            threshold=0.5,
        )


def test_ensemble_config_reads_optional_conditional_checkpoint(tmp_path):
    path = tmp_path / "ensemble.json"
    path.write_text(
        '{"first_checkpoint":"a.pt","second_checkpoint":"b.pt",'
        '"conditional_checkpoint":"c.pt","alpha_first":0.2,"threshold":0.58}',
        encoding="utf-8",
    )

    config = ForegroundEnsembleConfig.from_json(path)

    assert config.conditional_checkpoint == Path("c.pt")


def test_predict_ensemble_uses_optional_model_for_output_class(monkeypatch):
    import training.text_effect_segmentation.ensemble as ensemble

    first = object()
    second = object()
    conditional = object()
    first_probability = np.array([[[0.1]], [[0.9]]], dtype=np.float32)
    second_probability = np.array(
        [[[0.1]], [[0.8]], [[0.05]], [[0.03]], [[0.02]]],
        dtype=np.float32,
    )
    conditional_probability = np.array(
        [[[0.1]], [[0.01]], [[0.02]], [[0.07]], [[0.8]]],
        dtype=np.float32,
    )
    by_model = {
        first: first_probability,
        second: second_probability,
        conditional: conditional_probability,
    }
    monkeypatch.setattr(
        ensemble,
        "predict",
        lambda _image, model, **_kwargs: (
            np.zeros((1, 1), dtype=np.uint8),
            by_model[model].copy(),
        ),
    )

    labels, _ = predict_ensemble(
        np.zeros((1, 1, 3), dtype=np.uint8),
        first,
        second,
        conditional_model=conditional,
        alpha_first=0.2,
        threshold=0.58,
    )

    assert labels.tolist() == [[4]]

