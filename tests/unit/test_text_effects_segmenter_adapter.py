from __future__ import annotations

import numpy as np


def test_adapter_exposes_one_mask_for_every_effect_class(monkeypatch, tmp_path):
    import utils.text_effects_segmenter as adapter

    monkeypatch.setattr(adapter, "load_model", lambda *_: object())
    labels = np.array([[0, 1, 2], [3, 4, 1]], dtype=np.uint8)
    probabilities = np.zeros((5, 2, 3), np.float32)
    monkeypatch.setattr(adapter, "predict", lambda *_args, **_kwargs: (labels, probabilities))
    segmenter = adapter.TextEffectsSegmenter(tmp_path / "model.pt", device="cpu")
    result = segmenter.segment(np.zeros((2, 3, 3), np.uint8))
    assert set(result["masks"]) == {"background", "text", "stroke", "double_stroke", "glow"}
    assert result["masks"]["stroke"][0, 2] == 255


def test_adapter_forwards_the_high_resolution_tile(monkeypatch, tmp_path):
    import utils.text_effects_segmenter as adapter

    monkeypatch.setattr(adapter, "load_model", lambda *_: object())
    called = {}
    def fake_predict(*_args, **kwargs):
        called.update(kwargs)
        return np.zeros((1, 1), np.uint8), np.zeros((5, 1, 1), np.float32)
    monkeypatch.setattr(adapter, "predict", fake_predict)
    adapter.TextEffectsSegmenter(tmp_path / "model.pt", device="cpu", tile=768, overlap=128).segment(np.zeros((1, 1, 3), np.uint8))
    assert called["tile"] == 768 and called["overlap"] == 128


def test_adapter_uses_checkpoint_inference_geometry_by_default(monkeypatch, tmp_path):
    import utils.text_effects_segmenter as adapter

    model = type("Model", (), {"inference_config": {"tile": 768, "overlap": 128}})()
    monkeypatch.setattr(adapter, "load_model", lambda *_: model)
    called = {}
    monkeypatch.setattr(adapter, "predict", lambda *_args, **kwargs: (called.update(kwargs) or np.zeros((1, 1), np.uint8), np.zeros((5, 1, 1), np.float32)))
    adapter.TextEffectsSegmenter(tmp_path / "model.pt", device="cpu").segment(np.zeros((1, 1, 3), np.uint8))
    assert called["tile"] == 768 and called["overlap"] == 128
