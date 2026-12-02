from __future__ import annotations

import cv2
import numpy as np

from utils.types_struct import BubbleData
from utils.yolo_style_detector import YOLOStyleDetectorConfig


class FakeSegmenter:
    def __init__(self, labels: np.ndarray, probabilities: np.ndarray | None = None):
        self.labels = labels
        self.probabilities = probabilities

    def segment(self, image: np.ndarray) -> dict:
        labels = self.labels.copy()
        probabilities = self.probabilities
        if probabilities is None:
            probabilities = np.eye(5, dtype=np.float32)[labels].transpose(2, 0, 1)
        names = ("background", "text", "stroke", "double_stroke", "glow")
        masks = {
            name: (labels == class_id).astype(np.uint8) * 255
            for class_id, name in enumerate(names)
        }
        return {
            "labels": labels,
            "probabilities": probabilities.copy(),
            "masks": masks,
        }


def nested_effect_sample() -> tuple[np.ndarray, np.ndarray]:
    labels = np.zeros((32, 32), dtype=np.uint8)
    labels[2:30, 2:30] = 4
    labels[4:28, 4:28] = 3
    labels[6:26, 6:26] = 2
    labels[8:24, 8:24] = 1
    image = np.full((32, 32, 3), 255, dtype=np.uint8)
    image[labels == 1] = (0, 0, 0)
    image[labels == 2] = (0, 0, 255)
    image[labels == 3] = (0, 0, 0)
    image[labels == 4] = (0, 255, 0)
    return image, labels


def test_semantic_detector_keeps_distinct_inner_and_outer_strokes():
    from utils.semantic_style_detector import SemanticTextStyleDetector

    image, labels = nested_effect_sample()
    detector = SemanticTextStyleDetector(
        config=YOLOStyleDetectorConfig(debug_console=False, debug_save_seg=False),
        segmenter=FakeSegmenter(labels),
    )

    result = detector.detect_styles(image, (0, 0, 32, 32))

    assert result["text_color"] == "#000000"
    assert result["stroke"]["enabled"] is True
    assert result["stroke"]["color"].upper() == "#FF0000"
    assert result["double_stroke"]["enabled"] is True
    assert result["double_stroke"]["color"] == result["text_color"]
    assert result["double_stroke"]["color"] != result["stroke"]["color"]
    assert result["glow"]["enabled"] is True


def test_semantic_detector_rejects_second_stroke_equal_to_first():
    from utils.semantic_style_detector import SemanticTextStyleDetector

    image, labels = nested_effect_sample()
    image[labels == 3] = image[labels == 2][0]
    # A few anti-aliased/leaked pixels of another color must not be promoted
    # into a fictitious second outline.
    double_points = np.argwhere(labels == 3)[:3]
    for y, x in double_points:
        image[y, x] = (255, 255, 255)
    detector = SemanticTextStyleDetector(
        config=YOLOStyleDetectorConfig(debug_console=False, debug_save_seg=False),
        segmenter=FakeSegmenter(labels),
    )

    result = detector.detect_styles(image, (0, 0, 32, 32))

    assert result["stroke"]["enabled"] is True
    assert result["double_stroke"]["enabled"] is False


def test_ellipsis_uses_low_confidence_text_pixels_instead_of_being_ignored():
    from utils.semantic_style_detector import SemanticTextStyleDetector

    labels = np.zeros((16, 24), dtype=np.uint8)
    probabilities = np.zeros((5, 16, 24), dtype=np.float32)
    probabilities[0] = 1.0
    dots = ((8, 8), (8, 12), (8, 16))
    image = np.full((16, 24, 3), 255, dtype=np.uint8)
    image[:, 0] = (0, 0, 0)  # unrelated border must not be selected as text
    for y, x in dots:
        image[y, x] = (255, 0, 0)
        probabilities[0, y, x] = 0.97
        probabilities[1, y, x] = 0.03
    detector = SemanticTextStyleDetector(
        config=YOLOStyleDetectorConfig(debug_console=False, debug_save_seg=False),
        segmenter=FakeSegmenter(labels, probabilities),
    )

    result = detector.detect_styles(image, (0, 0, 24, 16), text_hint="...")

    assert result["text_color"].upper() == "#0000FF"


def test_semantic_color_rounding_obeys_configured_black_threshold():
    from utils.semantic_style_detector import SemanticTextStyleDetector

    labels = np.zeros((12, 12), dtype=np.uint8)
    labels[4:8, 4:8] = 1
    image = np.full((12, 12, 3), 255, dtype=np.uint8)
    image[labels == 1] = (12, 12, 12)

    snapped = SemanticTextStyleDetector(
        config=YOLOStyleDetectorConfig(
            near_black_threshold=15, debug_console=False, debug_save_seg=False,
        ),
        segmenter=FakeSegmenter(labels),
    ).detect_styles(image, (0, 0, 12, 12))
    preserved = SemanticTextStyleDetector(
        config=YOLOStyleDetectorConfig(
            near_black_threshold=5, debug_console=False, debug_save_seg=False,
        ),
        segmenter=FakeSegmenter(labels),
    ).detect_styles(image, (0, 0, 12, 12))

    assert snapped["text_color"] == "#000000"
    assert preserved["text_color"].upper() == "#0C0C0C"


def test_semantic_rounding_defaults_preserve_intentional_near_extreme_greys():
    from utils.semantic_style_detector import SemanticTextStyleDetector

    labels = np.zeros((12, 24), dtype=np.uint8)
    labels[4:8, 3:9] = 1
    image = np.full((12, 24, 3), 255, dtype=np.uint8)
    image[labels == 1] = (32, 32, 32)
    detector = SemanticTextStyleDetector(
        config=YOLOStyleDetectorConfig(debug_console=False, debug_save_seg=False),
        segmenter=FakeSegmenter(labels),
    )

    dark = detector.detect_styles(image, (0, 0, 24, 12))
    image[labels == 1] = (224, 224, 224)
    light = detector.detect_styles(image, (0, 0, 24, 12))

    assert dark["text_color"].upper() == "#202020"
    assert light["text_color"].upper() == "#E0E0E0"


def test_tiny_neutral_ellipsis_dealiases_to_black_but_coloured_dots_do_not():
    from utils.semantic_style_detector import SemanticTextStyleDetector

    labels = np.zeros((16, 24), dtype=np.uint8)
    for x in (8, 12, 16):
        labels[8, x] = 1
    image = np.full((16, 24, 3), 255, dtype=np.uint8)
    image[labels == 1] = (101, 101, 101)
    detector = SemanticTextStyleDetector(
        config=YOLOStyleDetectorConfig(debug_console=False, debug_save_seg=False),
        segmenter=FakeSegmenter(labels),
    )

    neutral = detector.detect_styles(image, (0, 0, 24, 16), text_hint="...")
    image[labels == 1] = (255, 0, 0)
    coloured = detector.detect_styles(image, (0, 0, 24, 16), text_hint="...")

    assert neutral["text_color"] == "#000000"
    assert coloured["text_color"].upper() == "#0000FF"


def test_style_update_clears_absent_effects_and_roundtrips_double_stroke():
    bubble = BubbleData(
        id=4,
        class_id=0,
        class_name="speech",
        x=0,
        y=0,
        w=100,
        h=50,
        stroke_enabled=True,
        stroke_width=3,
        double_stroke_enabled=True,
        double_stroke_color="#000000",
        double_stroke_width=5,
        glow_enabled=True,
        glow_size=9,
        gradient_enabled=True,
    )

    bubble.update_from_style_detector({
        "text_color": "#123456",
        "stroke": {"enabled": False},
        "double_stroke": {"enabled": False},
        "glow": {"enabled": False},
        "gradient": {"enabled": False},
    })

    assert bubble.text_color == "#123456"
    assert bubble.stroke_enabled is False and bubble.stroke_width == 0.0
    assert bubble.double_stroke_enabled is False and bubble.double_stroke_width == 0.0
    assert bubble.glow_enabled is False and bubble.glow_size == 0.0
    assert bubble.gradient_enabled is False
    restored = BubbleData.from_dict(bubble.to_dict())
    assert restored.double_stroke_enabled is False
    assert restored.double_stroke_color == "#000000"


def test_semantic_text_colour_comes_from_mask_on_a_complex_background():
    """A textured manga crop must not make the background dictate text colour."""
    from utils.semantic_style_detector import SemanticTextStyleDetector

    height, width = 64, 96
    rng = np.random.default_rng(17)
    image = rng.integers(0, 256, (height, width, 3), dtype=np.uint8)
    labels = np.zeros((height, width), dtype=np.uint8)
    labels[22:42, 26:70] = 1
    image[labels == 1] = (40, 170, 220)  # BGR => #DCAA28

    detector = SemanticTextStyleDetector(
        config=YOLOStyleDetectorConfig(debug_console=False, debug_save_seg=False),
        segmenter=FakeSegmenter(labels),
    )

    result = detector.detect_styles(image, (0, 0, width, height))

    assert result["text_color"].upper() == "#DCAA28"


def test_semantic_detector_rejects_a_disconnected_huge_stroke():
    """A remote false-positive component must never become a 1000px outline."""
    from utils.semantic_style_detector import SemanticTextStyleDetector

    size = 64
    image = np.full((size, size, 3), 255, dtype=np.uint8)
    labels = np.zeros((size, size), dtype=np.uint8)
    labels[27:37, 27:37] = 1  # actual glyph
    labels[:20, :20] = 2       # remote predicted stroke component
    image[labels == 1] = (0, 0, 0)
    image[labels == 2] = (255, 0, 0)

    detector = SemanticTextStyleDetector(
        config=YOLOStyleDetectorConfig(debug_console=False, debug_save_seg=False),
        segmenter=FakeSegmenter(labels),
    )

    result = detector.detect_styles(image, (0, 0, size, size))

    assert result["stroke"]["enabled"] is False
    assert result["double_stroke"]["enabled"] is False


def test_semantic_detector_keeps_a_legitimate_thick_connected_stroke():
    from utils.semantic_style_detector import SemanticTextStyleDetector

    size = 64
    image = np.full((size, size, 3), 255, dtype=np.uint8)
    labels = np.zeros((size, size), dtype=np.uint8)
    labels[14:50, 14:50] = 2
    labels[24:40, 24:40] = 1
    image[labels == 2] = (0, 0, 220)
    image[labels == 1] = (0, 0, 0)

    detector = SemanticTextStyleDetector(
        config=YOLOStyleDetectorConfig(debug_console=False, debug_save_seg=False),
        segmenter=FakeSegmenter(labels),
    )

    result = detector.detect_styles(image, (0, 0, size, size))

    assert result["stroke"]["enabled"] is True
    assert 1.0 <= result["stroke"]["width"] <= 128.0


def test_semantic_glow_colour_uses_effect_pixels_on_a_textured_background():
    from utils.semantic_style_detector import SemanticTextStyleDetector

    height, width = 64, 96
    rng = np.random.default_rng(19)
    image = rng.integers(0, 256, (height, width, 3), dtype=np.uint8)
    labels = np.zeros((height, width), dtype=np.uint8)
    labels[16:48, 16:80] = 4
    labels[23:41, 29:67] = 1
    image[labels == 4] = (180, 80, 240)  # BGR => #F050B4
    image[labels == 1] = (0, 0, 0)

    detector = SemanticTextStyleDetector(
        config=YOLOStyleDetectorConfig(debug_console=False, debug_save_seg=False),
        segmenter=FakeSegmenter(labels),
    )

    result = detector.detect_styles(image, (0, 0, width, height))

    assert result["glow"]["enabled"] is True
    assert result["glow"]["color"].upper() == "#F050B4"
    assert 1.0 <= result["glow"]["size"] <= 250.0


def test_bubble_style_update_clamps_effect_sizes():
    bubble = BubbleData(
        id=12,
        class_id=0,
        class_name="speech",
        x=0,
        y=0,
        w=100,
        h=50,
    )

    bubble.update_from_style_detector({
        "text_color": "#FFFFFF",
        "stroke": {"enabled": True, "color": "#000000", "width": 1000},
        "double_stroke": {"enabled": True, "color": "#FF0000", "width": 1000},
        "glow": {"enabled": True, "color": "#00FF00", "size": 1000},
    })

    assert bubble.stroke_width == 128.0
    assert bubble.double_stroke_width == 128.0
    assert bubble.glow_size == 250.0
