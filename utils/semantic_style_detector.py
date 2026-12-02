"""Style reconstruction backed by the five-class text-effect segmenter."""

from __future__ import annotations

import math
import itertools
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np

from training.text_effect_segmentation.labels import (
    DOUBLE_STROKE,
    GLOW,
    INNER_STROKE,
    TEXT,
)
from utils.yolo_style_detector import (
    YOLOSegmentStyleDetector,
    YOLOStyleDetectorConfig,
    _bgr_to_hex,
    _color_from_histogram_mode,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _ellipsis_only(text: str | None) -> bool:
    value = "".join((text or "").split())
    return bool(value) and all(char in ".…·•" for char in value)


def _hex_to_bgr(value: str) -> np.ndarray:
    raw = (value or "").lstrip("#")
    if len(raw) != 6:
        return np.zeros(3, dtype=np.uint8)
    try:
        red, green, blue = (int(raw[index:index + 2], 16) for index in (0, 2, 4))
    except ValueError:
        return np.zeros(3, dtype=np.uint8)
    return np.array([blue, green, red], dtype=np.uint8)


def _lab_distance(first_bgr: np.ndarray, second_bgr: np.ndarray) -> float:
    colors = np.array([[first_bgr, second_bgr]], dtype=np.uint8)
    lab = cv2.cvtColor(colors, cv2.COLOR_BGR2LAB).astype(np.float32)[0]
    return float(np.linalg.norm(lab[0] - lab[1]))


class SemanticTextStyleDetector(YOLOSegmentStyleDetector):
    """Convert exclusive semantic masks into editable Photoshop style data.

    The class inherits only the established color/gradient/glow analysis
    helpers. It deliberately does not load or run the legacy YOLO model and it
    does not invoke the old rescue heuristics when a semantic class is absent.
    """

    DEFAULT_MODEL_PATH = str(
        PROJECT_ROOT / "manhwa_models" / "text_effects_ensemble_v1.json"
    )

    def __init__(
        self,
        checkpoint: str | Path | None = None,
        config: YOLOStyleDetectorConfig | None = None,
        *,
        segmenter: Any | None = None,
        device: str | None = None,
    ) -> None:
        self.config = config or YOLOStyleDetectorConfig()
        configured = getattr(self.config, "semantic_checkpoint", None)
        self.model_path = str(checkpoint or configured or self.DEFAULT_MODEL_PATH)
        self._segmenter = segmenter
        self.unavailable_reason = ""
        self._model = None
        self._sr_model = None
        self._sr_scale = 0

        if segmenter is not None:
            return
        if not getattr(self.config, "semantic_enabled", True):
            self.unavailable_reason = "semantic text-effect detector is disabled"
            return
        if not Path(self.model_path).is_file():
            self.unavailable_reason = f"model not found: {self.model_path}"
            return
        try:
            from utils.text_effects_segmenter import get_text_effects_segmenter

            self._segmenter = get_text_effects_segmenter(self.model_path, device=device)
        except Exception as error:
            self.unavailable_reason = str(error)
            self._segmenter = None

    @property
    def is_available(self) -> bool:
        return self._segmenter is not None

    def set_config(self, config: YOLOStyleDetectorConfig) -> None:
        self.config = config

    @staticmethod
    def _empty_result() -> Dict[str, Any]:
        return {
            "text_color": "#000000",
            "stroke": {"enabled": False},
            "double_stroke": {"enabled": False},
            "gradient": {"enabled": False},
            "glow": {"enabled": False},
        }

    def detect_styles(
        self,
        full_image: np.ndarray,
        bbox: Tuple[int, int, int, int],
        region_mask: Optional[np.ndarray] = None,
        text_hint: str | None = None,
    ) -> Dict[str, Any]:
        if not self.is_available or full_image is None or full_image.size == 0:
            return self._empty_result()

        x, y, width, height = bbox
        image_height, image_width = full_image.shape[:2]
        x1, y1 = max(0, int(x)), max(0, int(y))
        x2 = min(image_width, int(x + width))
        y2 = min(image_height, int(y + height))
        roi = full_image[y1:y2, x1:x2].copy()
        if roi.size == 0 or roi.shape[0] < 1 or roi.shape[1] < 1:
            return self._empty_result()

        segmented = self._segmenter.segment(roi)
        return self.analyze_masks(
            roi,
            segmented.get("masks", {}),
            probabilities=segmented.get("probabilities"),
            region_mask=region_mask,
            text_hint=text_hint,
        )

    @staticmethod
    def _normalized_mask(mask: Any, shape: tuple[int, int]) -> np.ndarray:
        if mask is None:
            return np.zeros(shape, dtype=np.uint8)
        result = np.asarray(mask)
        if result.shape[:2] != shape:
            result = cv2.resize(result, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
        return (result > 0).astype(np.uint8) * 255

    def _snap_color(self, bgr: np.ndarray) -> str:
        return _bgr_to_hex(
            int(bgr[0]),
            int(bgr[1]),
            int(bgr[2]),
            round_extreme=True,
            near_black=self.config.near_black_threshold,
            near_white=self.config.near_white_threshold,
        )

    def _distinct_mask_color(
        self,
        roi: np.ndarray,
        mask: np.ndarray,
        forbidden_hex: list[str],
    ) -> str | None:
        pixels = roi[mask > 0]
        if len(pixels) == 0:
            return None
        quantized = pixels.astype(np.int16) // 8
        keys, inverse, counts = np.unique(quantized, axis=0, return_inverse=True, return_counts=True)
        forbidden = [_hex_to_bgr(value) for value in forbidden_hex if value]
        minimum = float(getattr(self.config, "semantic_adjacent_color_delta", 8.0))
        minimum_share = float(getattr(self.config, "semantic_min_color_share", 0.12))
        for bucket in np.argsort(counts)[::-1]:
            if float(counts[bucket]) / float(len(pixels)) < minimum_share:
                continue
            candidate = np.median(pixels[inverse == bucket], axis=0).astype(np.uint8)
            snapped = self._snap_color(candidate)
            snapped_bgr = _hex_to_bgr(snapped)
            if all(_lab_distance(snapped_bgr, color) >= minimum for color in forbidden):
                return snapped
        return None

    def _ring_width(
        self,
        inner_mask: np.ndarray,
        ring_mask: np.ndarray,
        *,
        max_width: float | None = None,
    ) -> float:
        if not np.any(ring_mask > 0):
            return 0.0
        outside_inner = np.where(inner_mask > 0, 0, 255).astype(np.uint8)
        distances = cv2.distanceTransform(outside_inner, cv2.DIST_L2, 5)[ring_mask > 0]
        if len(distances) == 0:
            return 1.0
        estimate = float(np.percentile(distances, 90))
        if max_width is None:
            max_width = float(getattr(self.config, "semantic_max_effect_width_px", 128.0))
        # A disconnected false-positive mask can be hundreds/thousands of
        # pixels away from the glyph. Reject it instead of turning that gap
        # into a Photoshop stroke.
        if estimate > float(max_width):
            return 0.0
        return float(max(1, math.ceil(estimate)))

    def _ellipsis_mask_from_pixels(
        self,
        roi: np.ndarray,
        allowed: np.ndarray | None,
        text_hint: str | None,
    ) -> np.ndarray:
        """Find tiny dot components when the model's foreground gate rejects them."""
        compact_hint = "".join((text_hint or "").split())
        expected = 3 if "…" in compact_hint else max(1, compact_hint.count("."))
        expected = min(expected, 6)

        sample_mask = np.ones(roi.shape[:2], dtype=bool)
        if allowed is not None:
            sample_mask &= allowed > 0
        border = np.zeros(roi.shape[:2], dtype=bool)
        border_width = max(1, min(4, min(roi.shape[:2]) // 8))
        border[:border_width] = True
        border[-border_width:] = True
        border[:, :border_width] = True
        border[:, -border_width:] = True
        border &= sample_mask
        background_pixels = roi[border]
        if len(background_pixels) < 8:
            background_pixels = roi[sample_mask]
        if len(background_pixels) == 0:
            return np.zeros(roi.shape[:2], dtype=np.uint8)
        background = _color_from_histogram_mode(background_pixels, quantize=16)
        difference = np.linalg.norm(
            roi.astype(np.float32) - background.astype(np.float32), axis=2,
        )
        candidate = (difference > float(self.config.bg_color_threshold)) & sample_mask
        candidate[:1] = False
        candidate[-1:] = False
        candidate[:, :1] = False
        candidate[:, -1:] = False

        count, labels, stats, centroids = cv2.connectedComponentsWithStats(
            candidate.astype(np.uint8), connectivity=8,
        )
        image_area = roi.shape[0] * roi.shape[1]
        maximum_area = max(16, int(round(image_area * 0.01)))
        maximum_width = max(4, int(round(roi.shape[1] * 0.15)))
        maximum_height = max(4, int(round(roi.shape[0] * 0.15)))
        components = []
        for label in range(1, count):
            left, top, width, height, area = map(int, stats[label])
            if area < 1 or area > maximum_area:
                continue
            if width > maximum_width or height > maximum_height:
                continue
            if left <= 0 or top <= 0 or left + width >= roi.shape[1] or top + height >= roi.shape[0]:
                continue
            fill = area / float(max(1, width * height))
            if fill < 0.15:
                continue
            components.append((label, float(centroids[label, 0]), float(centroids[label, 1]), area, width, height))

        if len(components) < expected:
            return np.zeros(roi.shape[:2], dtype=np.uint8)
        center_x, center_y = roi.shape[1] / 2.0, roi.shape[0] / 2.0
        best_group = None
        best_score = float("inf")
        for group in itertools.combinations(components, expected):
            ordered = sorted(group, key=lambda item: item[1])
            ys = np.array([item[2] for item in ordered], dtype=np.float32)
            areas = np.array([item[3] for item in ordered], dtype=np.float32)
            max_height = max(item[5] for item in ordered)
            if float(np.ptp(ys)) > max(3.0, max_height * 1.5):
                continue
            if float(areas.max() / max(1.0, areas.min())) > 4.0:
                continue
            xs = np.array([item[1] for item in ordered], dtype=np.float32)
            gaps = np.diff(xs)
            if len(gaps) and (np.any(gaps <= 0) or float(gaps.max() / max(1.0, gaps.min())) > 3.0):
                continue
            proximity = math.hypot(float(xs.mean() - center_x), float(ys.mean() - center_y))
            score = proximity + float(np.ptp(ys)) * 2.0
            if len(gaps) > 1:
                score += float(np.std(gaps))
            if score < best_score:
                best_group, best_score = ordered, score

        if best_group is None:
            return np.zeros(roi.shape[:2], dtype=np.uint8)
        selected = np.zeros(roi.shape[:2], dtype=np.uint8)
        for label, *_rest in best_group:
            selected[labels == label] = 255
        return selected

    def _stroke_style(
        self,
        roi: np.ndarray,
        mask: np.ndarray,
        inner_mask: np.ndarray,
        forbidden_hex: list[str],
        minimum_pixels: int,
    ) -> Dict[str, Any]:
        if int(np.count_nonzero(mask)) < max(1, minimum_pixels):
            return {"enabled": False}
        max_width = min(
            float(getattr(self.config, "semantic_max_effect_width_px", 128.0)),
            # Allow genuinely thick display lettering, but keep a crop-relative
            # ceiling so a disconnected mask cannot turn its distance to the
            # glyph into an enormous Photoshop outline.
            max(8.0, min(roi.shape[:2]) * 0.5),
        )
        # Drop remote components before estimating colour.  Otherwise a small
        # real outline next to the glyph can be outvoted by a large textured
        # background component predicted as ``stroke``.
        outside_inner = np.where(inner_mask > 0, 0, 255).astype(np.uint8)
        distance_map = cv2.distanceTransform(outside_inner, cv2.DIST_L2, 5)
        local_mask = cv2.bitwise_and(
            mask,
            (distance_map <= max_width).astype(np.uint8) * 255,
        )
        # A real outline is contiguous with the glyph (or the preceding
        # outline). Keep disconnected components only when they reach that
        # boundary within a small anti-aliasing tolerance.
        component_count, component_labels, _stats, _centroids = cv2.connectedComponentsWithStats(
            (local_mask > 0).astype(np.uint8), connectivity=8,
        )
        connected_distance = min(
            max_width,
            max(3.0, float(getattr(self.config, "semantic_ring_connection_px", 8.0))),
        )
        connected_mask = np.zeros_like(local_mask)
        for component in range(1, component_count):
            component_pixels = component_labels == component
            if np.any(distance_map[component_pixels] <= connected_distance):
                connected_mask[component_pixels] = 255
        local_mask = connected_mask
        if int(np.count_nonzero(local_mask)) < max(1, minimum_pixels):
            return {"enabled": False}
        color = self._distinct_mask_color(roi, local_mask, forbidden_hex)
        if color is None:
            return {"enabled": False}
        width = self._ring_width(inner_mask, local_mask, max_width=max_width)
        if width <= 0.0:
            return {"enabled": False}
        return {
            "enabled": True,
            "color": color,
            "width": width,
            "opacity": 100.0,
        }

    def _semantic_text_style(
        self,
        roi: np.ndarray,
        text_mask: np.ndarray,
    ) -> Dict[str, Any]:
        """Estimate text colour from semantic pixels, not a textured ROI.

        The legacy analyser first inferred a single background mode from the
        whole crop. On manga texture that mode can be part of the lettering or
        can remove the actual body colour. The semantic class mask already
        isolates the glyph, so use its robust colour buckets and only retain
        the old spatial gradient check.
        """
        pixels = roi[text_mask > 0]
        if len(pixels) == 0:
            return {"color": "#000000"}

        quantized = pixels.astype(np.int16) // 8
        _, inverse, counts = np.unique(
            quantized, axis=0, return_inverse=True, return_counts=True,
        )
        dominant_bucket = int(np.argmax(counts))
        dominant = np.median(
            pixels[inverse == dominant_bucket], axis=0,
        ).astype(np.uint8)
        result: Dict[str, Any] = {"color": self._snap_color(dominant)}

        if len(pixels) >= 50:
            coords = np.column_stack(np.where(text_mask > 0))
            has_gradient, gradient = self._detect_gradient_kmeans(
                roi, text_mask, pixels, None, coords=coords,
            )
            if has_gradient and gradient:
                start = self._snap_color(np.asarray(gradient["start_color"], dtype=np.uint8))
                end = self._snap_color(np.asarray(gradient["end_color"], dtype=np.uint8))
                if start != end:
                    result["gradient"] = {
                        "enabled": True,
                        "colors": [start, end],
                        "angle": gradient["angle"],
                    }
        return result

    def _semantic_glow_style(
        self,
        roi: np.ndarray,
        glow_mask: np.ndarray,
        solid_mask: np.ndarray,
        background_colors: np.ndarray | None,
    ) -> Dict[str, Any]:
        """Estimate glow colour from semantic pixels and a multi-colour background.

        The legacy glow analyser used one median of the four crop corners as
        background.  That is unreliable on manga panels where corners can be
        line art, screentone, or a second bubble.  Here we compare glow pixels
        against several dominant colours outside the complete foreground and
        then sample the most distinctive semantic pixels.
        """
        pixel_mask = glow_mask > 0
        pixels = roi[pixel_mask]
        minimum = int(getattr(self.config, "min_glow_pixels", 20))
        if len(pixels) < minimum:
            return {"enabled": False}

        candidates = pixels
        if background_colors is not None and len(background_colors) > 0:
            bg = np.asarray(background_colors, dtype=np.uint8)
            if len(bg) > 2048:
                # Deterministic thinning keeps the distance calculation cheap
                # on large page crops without changing the dominant palette.
                bg = bg[np.linspace(0, len(bg) - 1, 2048).astype(np.int32)]
            bg_quantized = bg.astype(np.int16) // 12
            _, inverse, counts = np.unique(
                bg_quantized, axis=0, return_inverse=True, return_counts=True,
            )
            background_modes = np.array([
                np.median(bg[inverse == bucket], axis=0)
                for bucket in np.argsort(counts)[-12:]
            ], dtype=np.float32)
            distances = np.linalg.norm(
                pixels.astype(np.float32)[:, None, :] - background_modes[None, :, :],
                axis=2,
            ).min(axis=1)
            keep = distances >= np.percentile(distances, 65)
            if int(np.count_nonzero(keep)) >= max(5, minimum // 2):
                candidates = pixels[keep]

        # Quantized mode is more stable than taking only the furthest anti-
        # aliased edge pixel, while still allowing several glow intensities.
        quantized = candidates.astype(np.int16) // 8
        _, inverse, counts = np.unique(
            quantized, axis=0, return_inverse=True, return_counts=True,
        )
        bucket = int(np.argmax(counts))
        color_bgr = np.median(candidates[inverse == bucket], axis=0).astype(np.uint8)
        result: Dict[str, Any] = {
            "enabled": True,
            "color": self._snap_color(color_bgr),
            "opacity": 75.0,
        }

        try:
            solid_inv = cv2.bitwise_not(solid_mask)
            distances = cv2.distanceTransform(solid_inv, cv2.DIST_L2, 5)[pixel_mask]
            size_est = float(np.percentile(distances, 95)) if len(distances) else 1.0
        except Exception:
            size_est = 1.0
        max_size = float(getattr(self.config, "semantic_max_glow_size_px", 250.0))
        result["size"] = max(1.0, min(max_size, math.ceil(size_est)))

        try:
            glow_dist = cv2.distanceTransform(glow_mask, cv2.DIST_L2, 5)
            average_thickness = float(np.mean(glow_dist[pixel_mask]))
            result["spread"] = max(
                0.0,
                min(100.0, average_thickness / max(1.0, size_est) * 50.0),
            )
        except Exception:
            result["spread"] = 0.0
        return result

    @staticmethod
    def _dealias_tiny_neutral_ellipsis(
        color: str,
        roi: np.ndarray,
        text_mask: np.ndarray,
        text_hint: str | None,
    ) -> str:
        """Recover black/white dot colour when tiny glyphs contain AA only.

        At very small sizes Photoshop may rasterise a full stop without even
        one opaque source-colour pixel. This correction is intentionally
        limited to small neutral ellipses against a neutral opposite-polarity
        background; coloured dots and ordinary text retain measured colours.
        """
        if not _ellipsis_only(text_hint):
            return color
        text_pixels = int(np.count_nonzero(text_mask))
        if text_pixels == 0 or text_pixels > 64:
            return color

        foreground = _hex_to_bgr(color).astype(np.int16)
        if int(foreground.max() - foreground.min()) > 12:
            return color
        background_pixels = roi[text_mask == 0]
        if len(background_pixels) == 0:
            return color
        background = _color_from_histogram_mode(background_pixels, quantize=16).astype(np.int16)
        if int(background.max() - background.min()) > 12:
            return color

        foreground_luma = float(foreground.mean())
        background_luma = float(background.mean())
        if foreground_luma <= 128.0 and background_luma >= 220.0:
            return "#000000"
        if foreground_luma >= 127.0 and background_luma <= 35.0:
            return "#FFFFFF"
        return color

    def analyze_masks(
        self,
        roi: np.ndarray,
        masks: Dict[str, np.ndarray],
        *,
        probabilities: np.ndarray | None = None,
        region_mask: np.ndarray | None = None,
        text_hint: str | None = None,
    ) -> Dict[str, Any]:
        result = self._empty_result()
        shape = roi.shape[:2]
        text_mask = self._normalized_mask(masks.get("text"), shape)
        stroke_mask = self._normalized_mask(masks.get("stroke"), shape)
        double_mask = self._normalized_mask(masks.get("double_stroke"), shape)
        glow_mask = self._normalized_mask(masks.get("glow"), shape)

        allowed = None
        if region_mask is not None:
            allowed = self._normalized_mask(region_mask, shape)
            text_mask = cv2.bitwise_and(text_mask, allowed)
            stroke_mask = cv2.bitwise_and(stroke_mask, allowed)
            double_mask = cv2.bitwise_and(double_mask, allowed)
            glow_mask = cv2.bitwise_and(glow_mask, allowed)

        minimum_text = max(1, int(getattr(self.config, "semantic_min_text_pixels", 1)))
        if int(np.count_nonzero(text_mask)) < minimum_text and _ellipsis_only(text_hint):
            planes = np.asarray(probabilities) if probabilities is not None else None
            if planes is not None and planes.ndim == 3 and planes.shape[0] > TEXT:
                text_probability = planes[TEXT]
                if text_probability.shape != shape:
                    text_probability = cv2.resize(
                        text_probability, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR,
                    )
                strongest_effect = (
                    np.max(planes[TEXT:], axis=0)
                    if planes.shape[1:] == shape
                    else text_probability
                )
                candidate = (
                    (text_probability >= float(getattr(self.config, "semantic_ellipsis_probability", 0.20)))
                    & (text_probability >= strongest_effect)
                )
                if allowed is not None:
                    candidate &= allowed > 0
                text_mask = candidate.astype(np.uint8) * 255
            if int(np.count_nonzero(text_mask)) < minimum_text:
                rescued = self._ellipsis_mask_from_pixels(roi, allowed, text_hint)
                if np.any(rescued > 0):
                    text_mask = rescued

        text_pixels = int(np.count_nonzero(text_mask))
        if text_pixels < minimum_text:
            return result

        solid_effects = cv2.bitwise_or(stroke_mask, double_mask)
        background_colors = self._get_background_colors(
            roi, text_mask, solid_effects, glow_mask,
        )
        text_style = self._semantic_text_style(roi, text_mask)
        result["text_color"] = self._dealias_tiny_neutral_ellipsis(
            text_style.get("color", "#000000"), roi, text_mask, text_hint,
        )
        if text_style.get("gradient", {}).get("enabled"):
            result["gradient"] = text_style["gradient"]

        forbidden_text = [result["text_color"]]
        forbidden_text.extend(result.get("gradient", {}).get("colors", []))
        minimum_stroke = min(
            int(self.config.min_stroke_pixels),
            max(1, text_pixels // 4),
        )
        stroke_style = self._stroke_style(
            roi, stroke_mask, text_mask, forbidden_text, minimum_stroke,
        )

        # A lone outer-ring prediction is treated as a single nearest stroke;
        # exporting an impossible second stroke without a first would be worse.
        if not stroke_style.get("enabled") and np.any(double_mask > 0):
            promoted = self._stroke_style(
                roi, double_mask, text_mask, forbidden_text, minimum_stroke,
            )
            if promoted.get("enabled"):
                stroke_style = promoted
                double_mask = np.zeros_like(double_mask)
        result["stroke"] = stroke_style

        if stroke_style.get("enabled") and np.any(double_mask > 0):
            inner_union = cv2.bitwise_or(text_mask, stroke_mask)
            result["double_stroke"] = self._stroke_style(
                roi,
                double_mask,
                inner_union,
                [stroke_style["color"]],
                minimum_stroke,
            )

        minimum_glow = min(
            int(self.config.min_glow_pixels),
            max(1, text_pixels // 2),
        )
        if int(np.count_nonzero(glow_mask)) >= minimum_glow:
            solid = cv2.bitwise_or(text_mask, cv2.bitwise_or(stroke_mask, double_mask))
            original_minimum = self.config.min_glow_pixels
            try:
                self.config.min_glow_pixels = minimum_glow
                glow_style = self._semantic_glow_style(
                    roi, glow_mask, solid, background_colors,
                )
            finally:
                self.config.min_glow_pixels = original_minimum
            if glow_style.get("enabled"):
                glow_style["size"] = min(
                    float(getattr(self.config, "semantic_max_glow_size_px", 250.0)),
                    max(1.0, float(glow_style.get("size", 1.0))),
                )
                result["glow"] = glow_style

        return result
