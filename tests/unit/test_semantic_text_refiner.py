from __future__ import annotations

import os

import numpy as np


class FakeSegmenter:
    def segment(self, image: np.ndarray) -> dict:
        height, width = image.shape[:2]
        text = np.zeros((height, width), dtype=np.uint8)
        text[2:max(3, height - 2), 3:max(4, width - 3)] = 255
        return {"masks": {"text": text}}


def test_semantic_refiner_returns_the_new_model_text_mask_inside_word_bbox():
    from core.text_detector.refiner import SemanticTextRefiner

    image = np.zeros((40, 50, 3), dtype=np.uint8)
    refiner = SemanticTextRefiner(
        segmenter=FakeSegmenter(),
        device="cpu",
    )
    yolo_mask = np.zeros((40, 50), dtype=np.uint8)
    yolo_mask[0:4, 0:4] = 255  # must not escape the requested word crop

    result = refiner.refine_detection(image, (10, 12, 20, 12), yolo_mask=yolo_mask)

    assert refiner.is_available is True
    assert result.shape == (40, 50)
    assert int(result[13, 11]) == 0
    assert int(result[14, 14]) == 255
    assert int(result[:10].sum()) == 0


def test_yolo_text_detector_selects_semantic_refiner_without_initializing_paddle(monkeypatch):
    import core.text_detector.detector as detector_module
    from core.text_detector.refiner import SemanticTextRefiner

    class PaddleMustNotInitialize:
        def __init__(self, *args, **kwargs):
            raise AssertionError("PaddleRefiner must not be initialized for semantic backend")

    monkeypatch.setattr(detector_module, "YOLO", None)
    monkeypatch.setattr(detector_module, "PaddleRefiner", PaddleMustNotInitialize)

    detector = detector_module.YoloTextDetector(
        use_gpu=False,
        refiner_params={"segmenter": FakeSegmenter()},
    )

    assert isinstance(detector.refiner, SemanticTextRefiner)
    assert detector.refiner.is_available is True


def test_ocr_handler_requests_semantic_detector_backend(monkeypatch):
    os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"
    import utils.ocr as ocr_module

    captured = {}

    class FakeDetector:
        def __init__(self, *args, **kwargs):
            captured["refiner_type"] = kwargs.get("refiner_type")

    monkeypatch.setattr(ocr_module, "YoloTextDetector", FakeDetector)
    monkeypatch.setattr(ocr_module, "PaddleOCR", None)

    ocr_module.OCRHandler(use_gpu=False, use_custom_detector=True)

    assert captured["refiner_type"] == "semantic"


def test_ocr_handler_uses_paddle_for_recognition_only_after_semantic_detection(monkeypatch):
    os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"
    import utils.ocr as ocr_module

    captured = {"refiner_type": None, "paddle_calls": []}

    class FakeDetector:
        def __init__(self, *args, **kwargs):
            captured["refiner_type"] = kwargs.get("refiner_type")

        def detect(self, image, is_crop=False):
            return [{"bbox": [0, 0, image.shape[1], image.shape[0]], "mask": None}]

    class FakePaddle:
        def __init__(self, *args, **kwargs):
            pass

        def ocr(self, image, **kwargs):
            captured["paddle_calls"].append(kwargs)
            return [["recognized", 0.95]]

    monkeypatch.setattr(ocr_module, "YoloTextDetector", FakeDetector)
    monkeypatch.setattr(ocr_module, "PaddleOCR", FakePaddle)

    handler = ocr_module.OCRHandler(use_gpu=False, use_custom_detector=True)
    text = handler.detect_text(np.zeros((20, 20, 3), dtype=np.uint8))

    assert captured["refiner_type"] == "semantic"
    assert text == "recognized"
    assert captured["paddle_calls"]
    assert captured["paddle_calls"][0].get("det") is False
