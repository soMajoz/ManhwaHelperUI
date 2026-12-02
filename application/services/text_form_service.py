# application/services/text_form_service.py
"""
Сервис формовки текста под баблы: форма по классу, шейпинг HarfBuzz, раскладка в полигоне.
Подробный дебаг в .cursor/debug.log и в возвращаемом списке строк.
"""
from __future__ import annotations

import os
import sys
import math
import re
from types import SimpleNamespace
from typing import List, Optional, Any, Tuple, Dict, Sequence
from shapely.geometry import LineString

from application.services.text_form_ml_ranker import load_ranker_model, score_candidate

# Лог в файл и в буфер для UI
DEBUG_LOG_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
    ".cursor", "debug.log",
)

# === TUNING CONSTANTS / КОНСТАНТЫ НАСТРОЙКИ ===
# Коэффициент заполнения (Плотность) = (Площадь Текста / Площадь Бабла)
# Увеличьте, чтобы текст был крупнее. Уменьшите, чтобы мельче.
# Decrease to make text smaller, Increase to make text larger.
DENSITY_OVAL = 0.45   # Для овалов/кругов (было ~0.30)
DENSITY_RECT = 0.55   # Для квадратов/прямоугольников (заполняют углы лучше)
DENSITY_DEFAULT = 0.45

# Отступ при авто-центрировании (Collision Padding)
AUTO_CENTER_PADDING = 4.0


def _discrete_font_size_pt(value: float, min_font_size: float, max_font_size: float) -> float:
    """Return the canonical whole-point size used by auto Form Text.

    Fractional point sizes make an exact collision profile a different key for
    every nearly identical bubble.  Auto-fitting therefore works on the same
    finite whole-point grid that the offline profile queue can realistically
    cover.  Manually authored styles are not changed here.
    """
    lower = max(1, int(math.ceil(float(min_font_size))))
    upper = max(lower, int(math.floor(float(max_font_size))))
    try:
        rounded = int(math.floor(float(value) + 0.5))
    except (TypeError, ValueError):
        rounded = lower
    return float(max(lower, min(upper, rounded)))

_WORD_RE = re.compile(r"[A-Za-zА-Яа-яЁё]+(?:-[A-Za-zА-Яа-яЁё]+)*", flags=re.UNICODE)
_SOFT_SHORT_WORDS = {
    "и", "в", "во", "на", "но", "а", "с", "со", "к", "ко",
    "по", "не", "да", "ну", "то", "ли", "же", "бы", "из", "от", "до",
}


def _flatten_text_for_forming(text: str) -> str:
    """
    Flattens editor/manual line-broken text back into one flowing sentence
    before auto-forming. This prevents the layouter from inheriting old line
    breaks and then adding a second generation of breaks on top of them.
    """
    if text is None:
        return ""

    normalized = str(text).replace("\r\n", "\n").replace("\r", "\n")
    if "\n" not in normalized:
        return re.sub(r"[ \t\f\v]+", " ", normalized).strip()

    paragraphs: List[str] = []
    current_lines: List[str] = []

    def _flush_lines(lines: List[str]) -> None:
        if not lines:
            return
        merged = lines[0]
        for line in lines[1:]:
            if merged.endswith("-") and line and line[0].isalpha():
                merged = merged[:-1] + line
            else:
                merged = f"{merged} {line}"
        paragraphs.append(re.sub(r"\s+", " ", merged).strip())

    for raw_line in normalized.split("\n"):
        line = re.sub(r"\s+", " ", raw_line).strip()
        if not line:
            _flush_lines(current_lines)
            current_lines = []
            continue
        current_lines.append(line)

    _flush_lines(current_lines)
    return " ".join(part for part in paragraphs if part).strip()


def _sanitize_formatted_text(text: str) -> str:
    """Removes accidental empty lines produced during reconstruction/escaping."""
    if text is None:
        return ""

    normalized = str(text).replace("\r\n", "\n").replace("\r", "\n")
    lines = [line.strip() for line in normalized.split("\n")]
    lines = [line for line in lines if line]
    return "\r".join(lines)


def _optical_center_y_from_polygon(poly: Any, fallback_center: float) -> float:
    """
    Computes an optical vertical center for irregular masks by weighting each
    scanline by its usable width. This follows the main visual body better
    than the raw bbox center, especially for scream bubbles.
    """
    if poly is None or not hasattr(poly, "bounds"):
        return float(fallback_center)

    try:
        min_x, min_y, max_x, max_y = poly.bounds
        if max_y <= min_y:
            return float(fallback_center)

        total_weight = 0.0
        weighted_y = 0.0
        centroid_y = float(getattr(poly.centroid, "y", fallback_center))

        for idx in range(72):
            t = (idx + 0.5) / 72.0
            y = min_y + (max_y - min_y) * t
            scan = LineString([(min_x - 4.0, y), (max_x + 4.0, y)])
            inter = poly.intersection(scan)
            if inter.is_empty:
                continue

            width = 0.0
            if hasattr(inter, "geoms"):
                for geom in inter.geoms:
                    if hasattr(geom, "length"):
                        width += float(geom.length)
            elif hasattr(inter, "length"):
                width = float(inter.length)

            if width <= 0.0:
                continue

            weight = width * width
            total_weight += weight
            weighted_y += y * weight

        if total_weight <= 0.0:
            return float(fallback_center)

        body_center_y = weighted_y / total_weight
        return (body_center_y * 0.72) + (centroid_y * 0.28)
    except Exception:
        return float(fallback_center)

_LINE_COUNT_MODELS: Dict[str, Dict[str, Any]] = {
    "background": {"scale": 0.144388, "coefficients": {"bubble_width": 0.0960, "bubble_height": 0.2338, "chars_nonspace": 0.1898, "words_count": 0.1368}},
    "screams": {"scale": 0.678495, "coefficients": {"bubble_width": -0.0805, "bubble_height": 0.0882, "chars_nonspace": 0.2459, "words_count": 0.3517}},
    "speech": {"scale": 1.079098, "coefficients": {"bubble_width": -0.2555, "bubble_height": 0.1545, "chars_nonspace": 0.3248, "words_count": 0.3448}},
    "speech_background": {"scale": 0.746689, "coefficients": {"bubble_width": -0.1369, "bubble_height": 0.1688, "chars_nonspace": 0.2060}},
    "square": {"scale": 2.380611, "coefficients": {"bubble_width": -0.4931, "bubble_height": 0.1224, "chars_nonspace": 0.5823, "words_count": 0.1343}},
    "system": {"scale": 0.962685, "coefficients": {"bubble_width": -0.3831, "bubble_height": 0.3133, "chars_nonspace": 0.3848, "words_count": 0.0933}},
    "thought": {"scale": 0.266123, "coefficients": {"bubble_width": -0.0324, "bubble_height": 0.1458, "chars_nonspace": 0.3962, "words_count": 0.2869}},
}

_NO_POST_CENTER_CLASSES = {"background", "speech_background", "system"}

# Manual-reference calibration fitted against completed 350 PPI PSD exports.
# The selector still decides the line breaks; this only nudges the final point
# size toward the sizes used in the finished chapter so high-PPI exports do not
# drift toward either microscopic or oversized text.
_HIGH_PPI_FONT_CALIBRATION_CLASSES = ("background", "screams", "speech", "square", "system")
_HIGH_PPI_FONT_CALIBRATION_COEF = (
    -2.02261166,  # intercept
    0.25552230,   # log(selected_font_size)
    0.39236166,   # log(bubble_width)
    0.33756588,   # log(bubble_height)
    -0.23515652,  # log(chars_nonspace)
    0.0,          # log(words_count)
    0.05479579,   # log(bubble_aspect)
)
_HIGH_PPI_FONT_CALIBRATION_CLASS_COEF = {
    "background": 0.63707626,
    "screams": 0.14521407,
    "speech": -0.03396898,
    "square": 0.06054841,
    "system": 0.15999409,
}
_LARGE_DOCUMENT_FONT_SELECTOR_MIN_WIDTH_PX = 1600.0


def centering_strategy_for_class(class_name: str, text: str = "") -> str:
    """Return post-layout centering strategy for a bubble class."""
    normalized = _normalize_formula_class(class_name) or (class_name or "").strip().lower()
    if normalized in _NO_POST_CENTER_CLASSES:
        return "none"
    if normalized == "screams":
        return "mask_center"
    if _normalized_special_punctuation(text):
        return "detection_center"
    return "fast_alt"

_CLASS_FONT_MODELS: Dict[str, Dict[str, Any]] = {
    "background": {"scale": 2.404878, "coefficients": {"bubble_width": 0.3938, "bubble_height": 0.4002, "chars_nonspace": -0.2576, "words_count": -0.1862, "bubble_aspect": -0.0064}},
    "screams": {"scale": 0.546575, "coefficients": {"bubble_width": 0.5427, "bubble_height": 0.4148, "chars_nonspace": -0.4636, "words_count": 0.0319, "bubble_aspect": 0.1279}},
    "speech": {"scale": 2.892802, "coefficients": {"bubble_width": 0.3631, "bubble_height": 0.2483, "chars_nonspace": -0.4276, "words_count": 0.1322, "bubble_aspect": 0.1148}},
    "speech_background": {"scale": 1.443089, "coefficients": {"bubble_width": 0.4780, "bubble_height": 0.3464, "chars_nonspace": -0.2789, "words_count": -0.1961, "bubble_aspect": 0.1316}},
    "square": {"scale": 2.519177, "coefficients": {"bubble_width": 0.3386, "bubble_height": 0.1974, "chars_nonspace": -0.1766, "bubble_aspect": 0.1412}},
    "system": {"scale": 6.344666, "coefficients": {"bubble_width": 0.3607, "bubble_height": 0.1488, "chars_nonspace": -0.2305, "words_count": -0.0811}},
    "thought": {"scale": 0.462428, "coefficients": {"bubble_width": 0.5731, "bubble_height": 0.3514, "chars_nonspace": -0.4118, "words_count": 0.1116, "bubble_aspect": 0.2217}},
}

_PIECEWISE_FONT_MODELS: Dict[str, Dict[int, Dict[str, Any]]] = {
    "background": {
        1: {"scale": 2.247414, "coefficients": {"bubble_width": 0.3425, "bubble_height": 0.3926, "chars_nonspace": -0.0849, "words_count": -0.2296}},
        2: {"scale": 2.754216, "coefficients": {"bubble_width": 0.5364, "bubble_height": 0.3821, "chars_nonspace": -0.6834, "bubble_aspect": 0.1543}},
        3: {"scale": 1.771713, "coefficients": {"bubble_width": 0.5194, "bubble_height": 0.4642, "chars_nonspace": -0.5990, "bubble_aspect": 0.0552}},
    },
    "screams": {
        1: {"scale": 0.730281, "coefficients": {"bubble_width": 0.5453, "bubble_height": 0.3806, "chars_nonspace": -0.5242, "words_count": -0.1218, "bubble_aspect": 0.1647}},
        2: {"scale": 0.287945, "coefficients": {"bubble_width": 0.7159, "bubble_height": 0.3341, "chars_nonspace": -0.4013, "words_count": -0.0868}},
        3: {"scale": 0.805836, "coefficients": {"bubble_width": 0.5163, "bubble_height": 0.3953, "chars_nonspace": -0.4634, "words_count": -0.0308, "bubble_aspect": 0.1210}},
        4: {"scale": 0.601609, "coefficients": {"bubble_width": 0.7670, "bubble_height": 0.1856, "chars_nonspace": -0.4600, "words_count": -0.0057}},
        5: {"scale": 1.398089, "coefficients": {"bubble_width": 0.6038, "bubble_height": 0.3618, "chars_nonspace": -0.8398, "words_count": 0.3329}},
    },
    "speech": {
        1: {"scale": 5.117838, "coefficients": {"bubble_width": 0.5702, "bubble_height": -0.0090, "chars_nonspace": -0.5840, "words_count": -0.0048}},
        2: {"scale": 1.069097, "coefficients": {"bubble_width": 0.6195, "bubble_height": 0.1640, "chars_nonspace": -0.3858, "words_count": -0.0343}},
        3: {"scale": 2.074241, "coefficients": {"bubble_width": 0.3936, "bubble_height": 0.2719, "chars_nonspace": -0.3579, "words_count": -0.0143, "bubble_aspect": 0.1217}},
        4: {"scale": 1.584316, "coefficients": {"bubble_width": 0.6024, "bubble_height": 0.1302, "chars_nonspace": -0.3752, "words_count": -0.0077}},
        5: {"scale": 1.993282, "coefficients": {"bubble_width": 0.5768, "bubble_height": 0.0965, "chars_nonspace": -0.3386, "words_count": 0.0079}},
        6: {"scale": 2.567678, "coefficients": {"bubble_width": 0.6937, "bubble_height": -0.0181, "chars_nonspace": -0.3571, "words_count": -0.0609}},
        7: {"scale": 1.890183, "coefficients": {"bubble_width": 0.4697, "bubble_height": 0.2618, "chars_nonspace": -0.3874, "bubble_aspect": 0.2079}},
    },
    "speech_background": {
        1: {"scale": 1.469739, "coefficients": {"bubble_width": 0.5884, "bubble_height": 0.2147, "chars_nonspace": -0.2355, "words_count": -0.2110}},
        2: {"scale": 1.417830, "coefficients": {"bubble_width": 0.6775, "bubble_height": 0.3459, "chars_nonspace": -0.6580, "words_count": -0.0752}},
    },
    "square": {
        1: {"scale": 2.021757, "coefficients": {"bubble_width": 0.5769, "bubble_height": 0.1064, "chars_nonspace": -0.4201}},
        2: {"scale": 1.896045, "coefficients": {"bubble_width": 0.5489, "bubble_height": 0.0752, "chars_nonspace": -0.2282, "words_count": -0.0476}},
        3: {"scale": 2.998228, "coefficients": {"bubble_width": 0.3567, "bubble_height": 0.1780, "chars_nonspace": -0.2145, "words_count": -0.0246, "bubble_aspect": 0.1787}},
        4: {"scale": 1.932523, "coefficients": {"bubble_width": 0.3887, "bubble_height": 0.3027, "chars_nonspace": -0.2867, "words_count": -0.0357, "bubble_aspect": 0.0860}},
    },
    "system": {
        1: {"scale": 11.005113, "coefficients": {"bubble_width": 0.2489, "bubble_height": 0.1878, "chars_nonspace": -0.3328, "bubble_aspect": 0.0610}},
        2: {"scale": 6.613930, "coefficients": {"bubble_width": 0.4499, "bubble_height": 0.2039, "chars_nonspace": -0.5951, "bubble_aspect": 0.2460}},
        3: {"scale": 5.916200, "coefficients": {"bubble_width": 0.4365, "bubble_height": 0.1994, "chars_nonspace": -0.3982, "words_count": -0.1386, "bubble_aspect": 0.2371}},
    },
    "thought": {
        1: {"scale": 0.555240, "coefficients": {"bubble_width": 0.5201, "bubble_height": 0.4538, "chars_nonspace": -0.5995, "bubble_aspect": 0.0662}},
        2: {"scale": 0.598467, "coefficients": {"bubble_width": 0.5783, "bubble_height": 0.3269, "chars_nonspace": -0.4557, "words_count": 0.0475, "bubble_aspect": 0.2514}},
        3: {"scale": 0.576187, "coefficients": {"bubble_width": 0.8014, "bubble_height": 0.1351, "chars_nonspace": -0.4514}},
        4: {"scale": 0.671474, "coefficients": {"bubble_width": 0.5848, "bubble_height": 0.3342, "chars_nonspace": -0.4852, "words_count": 0.0770, "bubble_aspect": 0.2506}},
        5: {"scale": 1.154420, "coefficients": {"bubble_width": 0.5039, "bubble_height": 0.2678, "chars_nonspace": -0.3444, "bubble_aspect": 0.2360}},
        6: {"scale": 1.287370, "coefficients": {"bubble_width": 0.8136, "bubble_height": 0.0412, "chars_nonspace": -0.4683, "words_count": -0.0171}},
        7: {"scale": 0.426340, "coefficients": {"bubble_width": 0.9986, "bubble_height": -0.0092, "chars_nonspace": -0.2622, "words_count": -0.2210}},
    },
}

_SPECIAL_PUNCTUATION_FONT_MODELS: Dict[str, Dict[str, Any]] = {
    "speech": {"scale": 5.266026, "coefficients": {"bubble_width": 0.2869, "bubble_height": 0.2267, "bubble_aspect": 0.0602}},
    "screams": {"scale": 6.901556, "coefficients": {"bubble_width": 0.2417, "bubble_height": 0.2465, "bubble_aspect": -0.0047}},
    "thought": {"scale": 1.492676, "coefficients": {"bubble_width": 0.5295, "bubble_height": 0.2110, "bubble_aspect": 0.3185}},
    "speech_background": {"scale": 18.0, "coefficients": {}},
    "background": {"scale": 3.761671, "coefficients": {"bubble_width": 0.3359, "bubble_height": 0.2337, "bubble_aspect": 0.1022}},
}

_SPECIAL_PUNCTUATION_MULTIPLIERS: Dict[Tuple[str, str], float] = {
    ("speech", "..."): 0.99,
    ("speech", "!.."): 1.12,
    ("speech", "?.."): 0.91,
    ("speech", "!!!"): 1.01,
    ("speech", "???"): 0.90,
    ("speech", "?!"): 1.11,
    ("screams", "..."): 0.26,
    ("screams", "!.."): 1.00,
    ("screams", "!!!"): 1.08,
    ("screams", "?!"): 1.08,
    ("thought", "..."): 0.97,
    ("thought", "!!!"): 1.57,
    ("thought", "?!"): 1.05,
}


def _estimate_size_scale_for_text(shape_class: str, char_count: int) -> float:
    """
    Speech bubbles with very short text were being over-inflated because the
    area-based estimate ignores the visual comfort limit of hand lettering.
    We keep long text untouched and softly scale down only short speech/thought
    replicas to reduce size "stairs" between neighbouring bubbles.
    """
    cls = (shape_class or "").strip().lower()
    if cls not in ("speech", "thought", "radio"):
        return 1.0

    if char_count <= 4:
        return 0.68
    if char_count <= 8:
        return 0.74
    if char_count <= 12:
        return 0.80
    if char_count <= 20:
        return 0.86
    if char_count <= 35:
        return 0.92
    return 1.0


def _max_font_size_for_bubble(shape_class: str, w: float, h: float, preset_size: float) -> float:
    """
    Hard ceiling for font growth. This prevents short speech lines from jumping
    straight to 72pt in medium bubbles while preserving larger sizes for
    screams and genuinely large containers.
    """
    cls = (shape_class or "").strip().lower()
    base_cap = max(float(preset_size), 72.0)

    if cls in ("speech", "thought", "radio"):
        geometric_cap = max(30.0, min(float(w) * 0.20, float(h) * 0.24))
        return max(float(preset_size), min(120.0, geometric_cap))

    if cls in ("square", "box", "frame", "rectangle"):
        geometric_cap = max(30.0, min(float(w) * 0.22, float(h) * 0.30))
        return max(float(preset_size), min(120.0, geometric_cap))

    if cls in ("background", "speech_background", "system"):
        geometric_cap = max(42.0, float(w) * 0.18)
        return max(float(preset_size), min(160.0, geometric_cap))

    if cls == "screams":
        geometric_cap = max(42.0, math.sqrt(max(1.0, float(w) * float(h))) * 0.22)
        return max(float(preset_size), min(160.0, geometric_cap))

    return max(float(preset_size), min(120.0, base_cap))


def _normalize_formula_class(shape_class: str) -> Optional[str]:
    cls = (shape_class or "").strip().lower()
    if cls in ("speech", "oval", "circle", "radio"):
        return "speech"
    if cls in ("thought",):
        return "thought"
    if cls in ("square", "box", "frame", "rectangle"):
        return "square"
    if cls in ("background",):
        return "background"
    if cls in ("speech_background",):
        return "speech_background"
    if cls in ("system",):
        return "system"
    if cls in ("screams",):
        return "screams"
    return None


def _plain_text_for_estimation(text: str) -> str:
    text = (text or "").replace("\r", "\n")
    parts = [part.strip() for part in text.splitlines()]
    merged: List[str] = []
    i = 0
    while i < len(parts):
        part = parts[i]
        if part.endswith("-") and i + 1 < len(parts):
            merged.append(part[:-1] + parts[i + 1].strip())
            i += 2
        else:
            if part:
                merged.append(part)
            i += 1
    return " ".join(x for x in merged if x).strip()


def _normalized_special_punctuation(text: str) -> Optional[str]:
    plain = re.sub(r"\s+", "", (text or "").strip())
    if not plain:
        return None
    plain = plain.replace("…", "...")
    if plain in ("...", "!..", "?..", "!!!", "???", "?!"):
        return plain
    return None


def _formula_features(poly: Any, text: str) -> Dict[str, float]:
    minx, miny, maxx, maxy = poly.bounds
    plain = _plain_text_for_estimation(text)
    chars_nonspace = max(1, len(re.sub(r"\s+", "", plain)))
    words_count = max(1, len(_WORD_RE.findall(plain)))
    bubble_width = max(1.0, float(maxx - minx))
    bubble_height = max(1.0, float(maxy - miny))
    return {
        "bubble_width": bubble_width,
        "bubble_height": bubble_height,
        "bubble_area": bubble_width * bubble_height,
        "bubble_aspect": max(0.05, bubble_width / max(bubble_height, 1e-6)),
        "chars_nonspace": float(chars_nonspace),
        "words_count": float(words_count),
    }


def _calibrate_high_ppi_font_size(
    shape_class: str,
    font_size: float,
    poly: Any,
    formatted_text: str,
    dpi: float,
    min_font_size: float,
    max_font_size: float,
    document_size: Optional[Tuple[float, float]] = None,
) -> float:
    if (
        dpi < 120.0
        or not _uses_large_document_font_selector(document_size)
        or poly is None
        or not hasattr(poly, "bounds")
    ):
        return _discrete_font_size_pt(font_size, min_font_size, max_font_size)

    cls = _normalize_formula_class(shape_class)
    if cls not in (*_HIGH_PPI_FONT_CALIBRATION_CLASSES, "thought"):
        return _discrete_font_size_pt(font_size, min_font_size, max_font_size)

    try:
        features = _formula_features(poly, formatted_text)
        coeff = _HIGH_PPI_FONT_CALIBRATION_COEF
        log_value = (
            coeff[0]
            + coeff[1] * math.log(max(float(font_size), 1e-6))
            + coeff[2] * math.log(max(float(features["bubble_width"]), 1e-6))
            + coeff[3] * math.log(max(float(features["bubble_height"]), 1e-6))
            + coeff[4] * math.log(max(float(features["chars_nonspace"]), 1e-6))
            + coeff[5] * math.log(max(float(features["words_count"]), 1e-6))
            + coeff[6] * math.log(max(float(features["bubble_aspect"]), 1e-6))
            + _HIGH_PPI_FONT_CALIBRATION_CLASS_COEF.get(cls, 0.0)
        )
        calibrated = math.exp(log_value)
        if not math.isfinite(calibrated) or calibrated <= 0:
            return _discrete_font_size_pt(font_size, min_font_size, max_font_size)
        lower = max(float(min_font_size), float(font_size) * 0.45)
        upper = min(float(max_font_size), float(font_size) * 1.65)
        return _discrete_font_size_pt(max(lower, min(upper, calibrated)), min_font_size, max_font_size)
    except Exception:
        return _discrete_font_size_pt(font_size, min_font_size, max_font_size)


def _uses_large_document_font_selector(document_size: Optional[Tuple[float, float]]) -> bool:
    if not document_size:
        return False
    try:
        width = max(1.0, float(document_size[0]))
        height = max(1.0, float(document_size[1]))
    except Exception:
        return False
    # The problematic export class is wide high-resolution scans, not simply
    # long webtoon chapters. A normal 720x25000 chapter must stay on the
    # established selector.
    return width >= _LARGE_DOCUMENT_FONT_SELECTOR_MIN_WIDTH_PX


def _layout_profile_for_shape(shape_class: str) -> Optional[str]:
    cls = (shape_class or "").strip().lower()
    if cls in ("speech", "oval", "circle", "radio", "thought"):
        return "oval"
    if cls in ("square", "box", "frame", "rectangle"):
        return "box"
    if cls in ("screams",):
        return "oval"
    if cls in ("background", "speech_background", "system"):
        return "background"
    return None


def _apply_power_formula(scale: float, coefficients: Dict[str, float], features: Dict[str, float]) -> float:
    value = float(scale)
    for name, power in coefficients.items():
        value *= max(1e-6, float(features.get(name, 1.0))) ** float(power)
    return float(value)


def _predict_line_count(shape_class: str, features: Dict[str, float]) -> Optional[int]:
    cls = _normalize_formula_class(shape_class)
    if not cls:
        return None
    model = _LINE_COUNT_MODELS.get(cls)
    if not model:
        return None

    predicted = _apply_power_formula(model["scale"], model["coefficients"], features)
    if not math.isfinite(predicted):
        return None

    lines = int(round(predicted))
    piecewise_map = _PIECEWISE_FONT_MODELS.get(cls, {})
    max_lines = max(piecewise_map.keys(), default=7)
    words_count = int(round(features.get("words_count", 1.0)))
    chars_nonspace = int(round(features.get("chars_nonspace", 1.0)))

    if chars_nonspace <= 10:
        lines = min(lines, 2)
    elif chars_nonspace <= 18:
        lines = min(lines, 3)

    upper_bound = max(1, min(max_lines, words_count + 1))
    return max(1, min(lines, upper_bound))


def _predict_font_size_from_old_work(
    shape_class: str,
    features: Dict[str, float],
    text: str = "",
) -> Optional[Tuple[float, int, str]]:
    cls = _normalize_formula_class(shape_class)
    if not cls:
        return None

    punctuation_key = _normalized_special_punctuation(text)
    if punctuation_key:
        punctuation_model = _SPECIAL_PUNCTUATION_FONT_MODELS.get(cls)
        if punctuation_model:
            punct_value = _apply_power_formula(
                punctuation_model["scale"],
                punctuation_model["coefficients"],
                features,
            )
            punct_value *= _SPECIAL_PUNCTUATION_MULTIPLIERS.get((cls, punctuation_key), 1.0)
            if math.isfinite(punct_value) and punct_value > 0:
                return punct_value, 1, f"punctuation:{punctuation_key}"

    predicted_lines = _predict_line_count(cls, features)
    piecewise_map = _PIECEWISE_FONT_MODELS.get(cls, {})
    class_model = _CLASS_FONT_MODELS.get(cls)
    candidates: List[Tuple[float, str, int]] = []

    if predicted_lines is not None and piecewise_map:
        nearest_lines = min(piecewise_map.keys(), key=lambda n: (abs(n - predicted_lines), n))
        piecewise_model = piecewise_map[nearest_lines]
        piecewise_value = _apply_power_formula(piecewise_model["scale"], piecewise_model["coefficients"], features)
        if math.isfinite(piecewise_value) and piecewise_value > 0:
            candidates.append((piecewise_value, "piecewise", nearest_lines))

    if class_model:
        class_value = _apply_power_formula(class_model["scale"], class_model["coefficients"], features)
        if math.isfinite(class_value) and class_value > 0:
            candidates.append((class_value, "class", predicted_lines or 1))

    if not candidates:
        return None

    if len(candidates) == 1:
        size, source, lines = candidates[0]
        return size, lines, source

    candidates.sort(key=lambda item: 0 if item[1] == "piecewise" else 1)
    piecewise_size, _, lines = candidates[0]
    class_size = candidates[1][0]

    if lines <= 1 and cls in ("speech", "background", "screams", "system", "speech_background"):
        blended = min(piecewise_size, class_size * 1.05)
        return blended, lines, "piecewise_blended"

    return piecewise_size, lines, "piecewise"


def _preferred_line_count_for_layout(poly: Any, text: str, shape_class: str) -> Optional[int]:
    punctuation_key = _normalized_special_punctuation(text)
    if punctuation_key:
        return 1
    cls = _normalize_formula_class(shape_class)
    if not cls:
        return None
    features = _formula_features(poly, text)
    predicted = _predict_line_count(cls, features)
    if predicted is None:
        return None

    if cls in ("speech", "thought"):
        plain = _plain_text_for_estimation(text)
        tokens = _WORD_RE.findall(plain)
        token_lengths = [len(token) for token in tokens]
        chars_nonspace = int(round(features.get("chars_nonspace", 0.0)))
        words_count = len(tokens)
        bubble_aspect = float(features.get("bubble_aspect", 1.0))

        # Very short oval replicas from the corpus often prefer a 2-line manual
        # shape when there is one long word, or a very short lead-in followed by
        # a longer word ("Я / устала...", "Гу / Янджун?..").
        if 8 <= chars_nonspace <= 18 and bubble_aspect <= 1.25:
            if len(tokens) == 1 and max(token_lengths, default=0) >= 10:
                predicted = max(predicted, 2)
            elif len(tokens) == 2 and min(token_lengths, default=99) <= 3 and max(token_lengths, default=0) >= 5:
                predicted = max(predicted, 2)

        # A narrow speech-only correction for medium ovals that still come out
        # one line too flat in the corpus ("На площади Мирового Древа...").
        if cls == "speech" and predicted <= 3 and bubble_aspect <= 1.12:
            if 36 <= chars_nonspace <= 40 and words_count >= 6:
                predicted = 4

        if cls == "speech" and predicted == 2 and 22 <= chars_nonspace <= 38 and bubble_aspect <= 1.40:
            first_token_len = len(tokens[0]) if tokens else 0
            if 4 <= words_count <= 5 and first_token_len <= 2:
                predicted = 3

        if cls == "speech" and len(tokens) == 2:
            if max(token_lengths, default=0) <= 3 and (text or "").strip().endswith("..."):
                predicted = 1

        if cls == "thought":
            if predicted >= 6 and bubble_aspect >= 1.18:
                if 58 <= chars_nonspace <= 74 and words_count >= 11:
                    predicted -= 1
            elif predicted == 5 and bubble_aspect >= 1.18:
                if 46 <= chars_nonspace <= 52 and 8 <= words_count <= 10:
                    predicted = 4
            elif predicted == 4:
                # A very narrow thought-bubble correction for medium phrases
                # where the formula tends to over-segment into 4 lines only by
                # slicing a central long word. The old-work corpus does not
                # materially use this feature band, so we keep it extremely
                # specific.
                if 40 <= chars_nonspace <= 42 and words_count == 5 and 1.18 <= bubble_aspect <= 1.23:
                    predicted = 3

        if cls == "speech" and len(tokens) == 2 and chars_nonspace <= 6:
            if max(token_lengths, default=0) <= 3:
                predicted = 1

    if cls == "screams":
        plain = _plain_text_for_estimation(text)
        chars_nonspace = int(round(features.get("chars_nonspace", 0.0)))
        words_count = len(_WORD_RE.findall(plain))
        bubble_aspect = float(features.get("bubble_aspect", 1.0))

        # Short multi-word exclamations in wide scream bubbles should stay
        # punchy and avoid extra hyphen-driven rows.
        if words_count == 2 and chars_nonspace <= 13 and bubble_aspect >= 1.72:
            predicted = 1
        elif 16 <= chars_nonspace <= 24 and 2 <= words_count <= 3 and bubble_aspect <= 1.75:
            predicted = max(predicted, 2)
        elif 24 <= chars_nonspace <= 34 and 4 <= words_count <= 5 and bubble_aspect <= 1.70:
            predicted = max(predicted, 3)
        elif 20 <= chars_nonspace <= 32 and 4 <= words_count <= 5 and bubble_aspect >= 1.48:
            predicted = 2
        elif 78 <= chars_nonspace <= 86 and 11 <= words_count <= 13 and 1.40 <= bubble_aspect <= 1.55:
            predicted = 4
        elif 18 <= chars_nonspace <= 28 and 3 <= words_count <= 4 and bubble_aspect <= 1.55:
            predicted = max(predicted, 3)
        elif 24 <= chars_nonspace <= 36 and words_count >= 5 and bubble_aspect <= 1.45:
            predicted = max(predicted, 4)

    return predicted


def _shape_penalty_for_candidate(
    shape_class: str,
    lines_count: int,
    placed_lines: Any,
    formatted_text: str,
    include_internal_score: bool = True,
) -> float:
    if not placed_lines or lines_count <= 0:
        return 1e9

    widths = [float(getattr(pl, "line_width_px", 0.0)) for pl in placed_lines if getattr(pl, "line_width_px", 0.0) > 0]
    if not widths:
        return 1e9

    max_w = max(widths)
    ratios = [w / max_w for w in widths]
    penalty = 0.0
    cls = (shape_class or "").strip().lower()
    lines = [line.strip() for line in (formatted_text or "").replace("\r", "\n").split("\n") if line.strip()]

    if cls in ("speech", "oval", "circle", "radio", "thought"):
        if len(ratios) >= 3:
            mid = len(ratios) // 2
            for i in range(mid):
                if ratios[i] > ratios[i + 1]:
                    penalty += (ratios[i] - ratios[i + 1]) * 1200.0
            for i in range(mid, len(ratios) - 1):
                if ratios[i] < ratios[i + 1]:
                    penalty += (ratios[i + 1] - ratios[i]) * 1200.0
        if len(ratios) >= 2 and ratios[-1] < 0.34:
            penalty += (0.34 - ratios[-1]) * 2800.0
        if lines_count >= 4 and lines:
            first_words = [w for w in _WORD_RE.findall(lines[0])]
            first_ratio = ratios[0] if ratios else 0.0
            if len(first_words) >= 2 and first_ratio > 0.70:
                penalty += (first_ratio - 0.70) * 6500.0
            if len(first_words) >= 3:
                penalty += 4200.0
        if placed_lines and getattr(placed_lines[0], "ends_with_hyphen", False):
            first_words = [w for w in _WORD_RE.findall(lines[0])] if lines else []
            penalty += 1400.0
            if len(first_words) >= 2:
                penalty += 2200.0
            if len(first_words) >= 3:
                penalty += 5200.0
            if lines_count <= 2:
                penalty += 7200.0
        if lines_count >= 4 and lines:
            inner_single_word_lines = 0
            for line in lines[1:-1]:
                words = [w for w in _WORD_RE.findall(line)]
                compact_len = len(re.sub(r"\s+", "", line))
                if len(words) == 1:
                    inner_single_word_lines += 1
                    if compact_len <= 8:
                        penalty += 2400.0
                    if line.endswith("-"):
                        penalty += 4200.0
            if inner_single_word_lines >= 2:
                penalty += (inner_single_word_lines - 1) * 7800.0
    elif cls == "square":
        spread = max(ratios) - min(ratios)
        penalty += spread * 2600.0

        for i in range(len(ratios) - 1):
            jump = abs(ratios[i + 1] - ratios[i])
            if jump > 0.12:
                penalty += (jump - 0.12) * 7000.0

        if len(ratios) == 2:
            pair_gap = abs(ratios[0] - ratios[1])
            penalty += pair_gap * 5000.0
            if ratios[0] > 0.94 and ratios[1] < 0.82:
                penalty += (ratios[0] - ratios[1]) * 14000.0

        if len(ratios) >= 3:
            for i in range(1, len(ratios) - 1):
                if ratios[i] < 0.78:
                    penalty += (0.78 - ratios[i]) * 6000.0
            if ratios[-1] < 0.72:
                penalty += (0.72 - ratios[-1]) * 8000.0
            if ratios[0] > 0.96 and ratios[-1] < 0.76:
                penalty += (ratios[0] - ratios[-1]) * 10000.0

        if placed_lines and getattr(placed_lines[0], "ends_with_hyphen", False) and len(lines) <= 2:
            penalty += 4500.0
    elif cls == "screams":
        spread = max(ratios) - min(ratios)
        penalty += spread * 1600.0

        for i in range(len(ratios) - 1):
            jump = abs(ratios[i + 1] - ratios[i])
            if jump > 0.16:
                penalty += (jump - 0.16) * 3200.0

        if len(ratios) >= 3:
            for i in range(1, len(ratios) - 1):
                inner = ratios[i]
                neighbor_floor = min(ratios[i - 1], ratios[i + 1])
                valley = neighbor_floor - inner
                if valley > 0.14:
                    penalty += (valley - 0.14) * 6200.0

                if inner < 0.72 and neighbor_floor > 0.84:
                    penalty += (0.72 - inner) * 4200.0

            if len(ratios) == 3:
                center = ratios[1]
                side_min = min(ratios[0], ratios[2])
                if center < side_min - 0.18:
                    penalty += (side_min - center - 0.18) * 9000.0

        if len(ratios) >= 2 and ratios[-1] < 0.34:
            penalty += (0.34 - ratios[-1]) * 1800.0
        if len(ratios) >= 2 and ratios[0] > 0.92 and ratios[-1] < 0.72:
            penalty += (ratios[0] - ratios[-1]) * 4800.0
    else:
        spread = max(ratios) - min(ratios)
        penalty += spread * 1400.0
        for i in range(len(ratios) - 1):
            jump = abs(ratios[i + 1] - ratios[i])
            if jump > 0.18:
                penalty += (jump - 0.18) * 2400.0
        if len(ratios) >= 2 and ratios[-1] < 0.38:
            penalty += (0.38 - ratios[-1]) * 2200.0

    for idx, line in enumerate(lines):
        words = [w for w in _WORD_RE.findall(line)]
        if 0 < idx < len(lines) - 1 and len(words) <= 1 and len(line.replace(" ", "")) <= 4:
            penalty += 1800.0

    if include_internal_score:
        score_attr = getattr(placed_lines[0], "_shape_score", None)
        if isinstance(score_attr, (int, float)) and math.isfinite(score_attr):
            penalty += float(score_attr) * 0.02

        tier_attr = getattr(placed_lines[0], "_shape_tier", None)
        if isinstance(tier_attr, (int, float)):
            penalty += max(0.0, float(tier_attr) - 1.0) * 800.0

    return penalty


def _candidate_rank(
    shape_class: str,
    preferred_line_count: Optional[int],
    font_size: float,
    lines_count: int,
    placed_lines: Any,
    formatted_text: str,
    poly: Any = None,
) -> Tuple[float, float, float, float]:
    if preferred_line_count is None:
        line_miss = 0.0
        asymmetry = 0.0
    else:
        line_delta = float(lines_count) - float(preferred_line_count)
        plain = _plain_text_for_estimation(formatted_text)
        chars_nonspace = len(re.sub(r"\s+", "", plain))
        words_count = len(_WORD_RE.findall(plain))
        cls = _normalize_formula_class(shape_class)
        dense_oval_text = (
            cls in ("speech", "thought")
            and preferred_line_count >= 4
            and chars_nonspace >= 48
            and words_count >= 7
        )

        if dense_oval_text and line_delta > 0:
            line_miss = line_delta * 0.45
            asymmetry = line_delta * 0.05
        elif dense_oval_text and line_delta < 0:
            line_miss = abs(line_delta) * 1.15
            asymmetry = 0.0
        else:
            line_miss = abs(line_delta)
            asymmetry = max(0.0, line_delta) * 0.25

    shape_penalty = _shape_penalty_for_candidate(shape_class, lines_count, placed_lines, formatted_text)
    cls = _normalize_formula_class(shape_class)
    if cls == "background" and poly is not None and placed_lines:
        try:
            avg_fill, max_fill, vertical_fill = _background_coverage_metrics(poly, placed_lines)
            if max_fill > 0.0 or vertical_fill > 0.0:
                coverage_penalty = (1.0 - avg_fill) * 2600.0 + (1.0 - max_fill) * 1800.0 + (1.0 - vertical_fill) * 2200.0
                return (line_miss, coverage_penalty, shape_penalty, -float(font_size))
        except Exception:
            pass

    return (line_miss, asymmetry, shape_penalty, -float(font_size))


def _background_coverage_metrics(poly: Any, placed_lines: Any) -> Tuple[float, float, float]:
    if poly is None or not placed_lines:
        return (0.0, 0.0, 0.0)

    try:
        minx, miny, maxx, maxy = poly.bounds
        bbox_w = max(1.0, float(maxx - minx))
        bbox_h = max(1.0, float(maxy - miny))
        widths = [
            float(getattr(pl, "line_width_px", 0.0))
            for pl in placed_lines
            if getattr(pl, "line_width_px", 0.0) > 0
        ]
        if not widths:
            return (0.0, 0.0, 0.0)

        avg_fill = sum(min(1.0, w / bbox_w) for w in widths) / len(widths)
        max_fill = min(1.0, max(widths) / bbox_w)

        baselines = [float(getattr(pl, "baseline_y", 0.0)) for pl in placed_lines]
        if len(baselines) >= 2:
            leading_px = (max(baselines) - min(baselines)) / max(1, len(baselines) - 1)
        else:
            leading_px = bbox_h * 0.55
        text_h = max(leading_px, len(placed_lines) * leading_px)
        vertical_fill = min(1.0, text_h / bbox_h)
        return (avg_fill, max_fill, vertical_fill)
    except Exception:
        return (0.0, 0.0, 0.0)


def _build_sample_sizes(estimated_size: float, min_font_size: float, max_font_size: float) -> List[float]:
    current_size = max(min_font_size, min(max_font_size, estimated_size))
    sample_top = min(max_font_size, max(current_size, estimated_size * 1.12))
    lower = max(1, int(math.ceil(min_font_size)))
    upper = max(lower, int(math.floor(sample_top)))
    sample_sizes = {
        lower,
        upper,
        int(_discrete_font_size_pt(current_size, min_font_size, sample_top)),
    }
    if upper - lower > 0:
        for i in range(12):
            frac = i / 11.0
            sample_sizes.add(int(round(lower + (upper - lower) * frac)))
    return [float(size) for size in sorted(sample_sizes, reverse=True)]


def _line_ratio_stats(placed_lines: Any) -> Dict[str, float]:
    widths = [float(getattr(pl, "line_width_px", 0.0)) for pl in placed_lines if getattr(pl, "line_width_px", 0.0) > 0]
    if not widths:
        return {
            "ratio_min": 0.0,
            "ratio_avg": 0.0,
            "ratio_first": 0.0,
            "ratio_last": 0.0,
            "ratio_center": 0.0,
            "ratio_spread": 0.0,
            "ratio_max_jump": 0.0,
            "ratio_valley": 0.0,
        }

    max_w = max(widths)
    if max_w <= 0:
        max_w = 1.0
    ratios = [w / max_w for w in widths]
    max_jump = 0.0
    for i in range(len(ratios) - 1):
        max_jump = max(max_jump, abs(ratios[i + 1] - ratios[i]))

    valley = 0.0
    for i in range(1, len(ratios) - 1):
        valley = max(valley, min(ratios[i - 1], ratios[i + 1]) - ratios[i])

    return {
        "ratio_min": min(ratios),
        "ratio_avg": sum(ratios) / len(ratios),
        "ratio_first": ratios[0],
        "ratio_last": ratios[-1],
        "ratio_center": ratios[len(ratios) // 2],
        "ratio_spread": max(ratios) - min(ratios),
        "ratio_max_jump": max_jump,
        "ratio_valley": max(0.0, valley),
    }


def _candidate_feature_dict(
    shape_class: str,
    preferred_line_count: Optional[int],
    font_size: float,
    lines_count: int,
    placed_lines: Any,
    formatted_text: str,
    poly: Any,
    rank: Tuple[float, float, float, float],
) -> Dict[str, float]:
    plain = _plain_text_for_estimation(formatted_text)
    words = _WORD_RE.findall(plain)
    chars_nonspace = len(re.sub(r"\s+", "", plain))
    lines = [line.strip() for line in (formatted_text or "").replace("\r", "\n").split("\n") if line.strip()]
    longest_line_chars = max((len(re.sub(r"\s+", "", line.rstrip("-"))) for line in lines), default=0)
    avg_line_chars = (
        sum(len(re.sub(r"\s+", "", line.rstrip("-"))) for line in lines) / max(1, len(lines))
        if lines else 0.0
    )
    hyphen_count = float(sum(1 for line in lines if line.endswith("-")))
    short_inner_count = 0.0
    for idx, line in enumerate(lines):
        if 0 < idx < len(lines) - 1:
            line_words = _WORD_RE.findall(line)
            if len(line_words) <= 1 and len(line.replace(" ", "")) <= 4:
                short_inner_count += 1.0

    minx, miny, maxx, maxy = poly.bounds
    bubble_width = max(1.0, float(maxx - minx))
    bubble_height = max(1.0, float(maxy - miny))
    bubble_aspect = bubble_width / max(1.0, bubble_height)
    avg_fill, max_fill, vertical_fill = _background_coverage_metrics(poly, placed_lines)
    ratio_stats = _line_ratio_stats(placed_lines)
    cls = _normalize_formula_class(shape_class) or "unknown"

    features: Dict[str, float] = {
        "font_size": float(font_size),
        "lines_count": float(lines_count),
        "preferred_line_count": float(preferred_line_count or 0.0),
        "line_delta": float(lines_count - (preferred_line_count or lines_count)),
        "heur_line_miss": float(rank[0]),
        "heur_asymmetry": float(rank[1]),
        "heur_shape_penalty": float(rank[2]),
        "bubble_width": bubble_width,
        "bubble_height": bubble_height,
        "bubble_aspect": bubble_aspect,
        "bubble_area": bubble_width * bubble_height,
        "chars_nonspace": float(chars_nonspace),
        "words_count": float(len(words)),
        "longest_line_chars": float(longest_line_chars),
        "avg_line_chars": float(avg_line_chars),
        "hyphen_count": hyphen_count,
        "first_line_hyphen": 1.0 if placed_lines and getattr(placed_lines[0], "ends_with_hyphen", False) else 0.0,
        "short_inner_count": short_inner_count,
        "avg_fill": float(avg_fill),
        "max_fill": float(max_fill),
        "vertical_fill": float(vertical_fill),
    }
    features.update(ratio_stats)
    features["cls_background"] = 1.0 if cls == "background" else 0.0
    features["cls_screams"] = 1.0 if cls == "screams" else 0.0
    features["cls_speech"] = 1.0 if cls == "speech" else 0.0
    features["cls_speech_background"] = 1.0 if cls == "speech_background" else 0.0
    features["cls_square"] = 1.0 if cls == "square" else 0.0
    features["cls_system"] = 1.0 if cls == "system" else 0.0
    features["cls_thought"] = 1.0 if cls == "thought" else 0.0
    return features


def _normalize_guardrail_token(token: str) -> str:
    return token.strip(".,!?;:()[]{}\"'«»…-—–").lower()


def _build_guardrail_features(
    class_name: str,
    formatted_text: str,
    base_features: Dict[str, float],
    mode: str,
) -> Dict[str, float]:
    lines = [line for line in formatted_text.replace("\r", "\n").split("\n") if line]
    words_by_line = [_WORD_RE.findall(line) for line in lines]
    norm_words = [[_normalize_guardrail_token(word) for word in words] for words in words_by_line]
    line_word_counts = [len(words) for words in words_by_line]
    line_char_counts = [len(re.sub(r"\s+", "", line.rstrip("-"))) for line in lines]
    cls = _normalize_formula_class(class_name) or (class_name or "").strip().lower()

    first_word_count = float(line_word_counts[0]) if line_word_counts else 0.0
    last_word_count = float(line_word_counts[-1]) if line_word_counts else 0.0
    first_char_count = float(line_char_counts[0]) if line_char_counts else 0.0
    last_char_count = float(line_char_counts[-1]) if line_char_counts else 0.0

    inner_single_word_count = 0.0
    inner_short_service_count = 0.0
    inner_short_line_count = 0.0
    for idx, words in enumerate(norm_words):
        if idx == 0 or idx == len(norm_words) - 1:
            continue
        if len(words) <= 1:
            inner_single_word_count += 1.0
        if words and len(words) == 1 and (words[0] in _SOFT_SHORT_WORDS or len(words[0]) <= 3):
            inner_short_service_count += 1.0
        if idx < len(line_char_counts) and line_char_counts[idx] <= 4:
            inner_short_line_count += 1.0

    ratio_first = float(base_features.get("ratio_first", 0.0))
    ratio_last = float(base_features.get("ratio_last", 0.0))
    ratio_center = float(base_features.get("ratio_center", 0.0))
    ratio_spread = float(base_features.get("ratio_spread", 0.0))
    ratio_max_jump = float(base_features.get("ratio_max_jump", 0.0))
    ratio_valley = float(base_features.get("ratio_valley", 0.0))
    avg_fill = float(base_features.get("avg_fill", 0.0))
    vertical_fill = float(base_features.get("vertical_fill", 0.0))
    lines_count = float(base_features.get("lines_count", 0.0))
    bubble_aspect = float(base_features.get("bubble_aspect", 1.0))
    hyphen_count = float(base_features.get("hyphen_count", 0.0))

    tail_gap = max(0.0, ratio_center - ratio_last)
    top_gap = max(0.0, ratio_first - ratio_center)
    bottom_bump = max(0.0, ratio_last - ratio_center)
    fill_balance_gap = abs(avg_fill - vertical_fill)

    very_long_first_line_flag = 1.0 if lines_count >= 3 and ratio_first >= 0.92 and first_word_count >= 3 else 0.0
    weak_tail_flag = 1.0 if lines_count >= 3 and ratio_last <= 0.50 else 0.0
    hourglass_flag = 1.0 if lines_count >= 3 and ratio_valley >= 0.22 else 0.0
    underfilled_box_flag = 1.0 if cls in ("square", "background", "system") and avg_fill < 0.55 else 0.0
    overline_background_flag = 1.0 if cls in ("background", "system") and ((bubble_aspect >= 4.0 and lines_count > 2) or (bubble_aspect >= 2.6 and lines_count > 3)) else 0.0

    return {
        "mode_default": 1.0 if mode == "proportional_default" else 0.0,
        "mode_neutral": 1.0 if mode == "proportional_neutral" else 0.0,
        "mode_generic": 1.0 if str(mode).startswith("generic") else 0.0,
        "first_word_count": first_word_count,
        "last_word_count": last_word_count,
        "first_char_count": first_char_count,
        "last_char_count": last_char_count,
        "inner_single_word_count": inner_single_word_count,
        "inner_short_service_count": inner_short_service_count,
        "inner_short_line_count": inner_short_line_count,
        "tail_gap": tail_gap,
        "top_gap": top_gap,
        "bottom_bump": bottom_bump,
        "fill_balance_gap": fill_balance_gap,
        "very_long_first_line_flag": very_long_first_line_flag,
        "weak_tail_flag": weak_tail_flag,
        "hourglass_flag": hourglass_flag,
        "underfilled_box_flag": underfilled_box_flag,
        "overline_background_flag": overline_background_flag,
        "service_word_density": inner_short_service_count / max(1.0, lines_count),
        "hyphen_per_line": hyphen_count / max(1.0, lines_count),
        "box_jump_pressure": ratio_max_jump * ratio_spread,
    }


def _compute_guardrail_penalty(class_name: str, features: Dict[str, float]) -> Tuple[float, bool]:
    cls = _normalize_formula_class(class_name) or (class_name or "").strip().lower()
    lines_count = float(features.get("lines_count", 0.0))
    preferred_line_count = float(features.get("preferred_line_count", 0.0))
    line_delta = float(features.get("line_delta", 0.0))
    ratio_first = float(features.get("ratio_first", 0.0))
    ratio_last = float(features.get("ratio_last", 0.0))
    ratio_center = float(features.get("ratio_center", 0.0))
    ratio_spread = float(features.get("ratio_spread", 0.0))
    ratio_max_jump = float(features.get("ratio_max_jump", 0.0))
    ratio_valley = float(features.get("ratio_valley", 0.0))
    avg_fill = float(features.get("avg_fill", 0.0))
    vertical_fill = float(features.get("vertical_fill", 0.0))
    bubble_aspect = float(features.get("bubble_aspect", 1.0))
    chars_nonspace = float(features.get("chars_nonspace", 0.0))
    words_count = float(features.get("words_count", 0.0))
    hyphen_count = float(features.get("hyphen_count", 0.0))
    inner_short_service_count = float(features.get("inner_short_service_count", 0.0))
    inner_short_line_count = float(features.get("inner_short_line_count", 0.0))
    very_long_first_line_flag = float(features.get("very_long_first_line_flag", 0.0))
    weak_tail_flag = float(features.get("weak_tail_flag", 0.0))
    hourglass_flag = float(features.get("hourglass_flag", 0.0))
    overline_background_flag = float(features.get("overline_background_flag", 0.0))
    tail_gap = float(features.get("tail_gap", 0.0))
    top_gap = float(features.get("top_gap", 0.0))
    mode_generic = float(features.get("mode_generic", 0.0))
    mode_neutral = float(features.get("mode_neutral", 0.0))
    under_target = max(0.0, -line_delta)
    over_target = max(0.0, line_delta)

    penalty = 0.0
    blocked = False

    if cls == "square":
        penalty += max(0.0, ratio_spread - 0.22) * 16.0
        penalty += max(0.0, ratio_max_jump - 0.18) * 18.0
        penalty += weak_tail_flag * 8.0
        penalty += very_long_first_line_flag * 7.0
        penalty += max(0.0, tail_gap - 0.18) * 12.0
        if lines_count >= 3 and ratio_last < 0.40:
            blocked = True
        if ratio_max_jump > 0.42:
            blocked = True
        if ratio_first > 0.97 and ratio_last < 0.72 and lines_count >= 2:
            blocked = True
    elif cls in ("background", "system"):
        penalty += max(0.0, 0.62 - avg_fill) * 18.0
        penalty += max(0.0, 0.40 - vertical_fill) * 18.0
        penalty += overline_background_flag * 12.0
        penalty += hyphen_count * (4.0 if cls == "background" else 5.0)
        if words_count >= 5 and hyphen_count >= 1:
            penalty += hyphen_count * 3.0
        if preferred_line_count >= 2 and chars_nonspace <= 22:
            penalty += over_target * 4.0
        if overline_background_flag > 0.5 and avg_fill < 0.52:
            blocked = True
        if hyphen_count >= 2 and bubble_aspect >= 3.0:
            blocked = True
    elif cls in ("speech", "thought"):
        penalty += inner_short_service_count * 8.0
        penalty += inner_short_line_count * 6.0
        penalty += max(0.0, ratio_valley - 0.24) * 12.0
        penalty += max(0.0, ratio_max_jump - 0.30) * 8.0
        penalty += very_long_first_line_flag * 4.0
        penalty += max(0.0, top_gap - 0.18) * 7.0
        if preferred_line_count >= 3:
            penalty += under_target * (4.5 if cls == "speech" else 5.0)
        if chars_nonspace <= 18 and words_count <= 3:
            penalty += over_target * 5.0
        if mode_generic > 0.5 and preferred_line_count >= 3 and under_target >= 1.0:
            penalty += 3.0
        if mode_neutral > 0.5 and under_target >= 1.0:
            penalty -= 1.0
        penalty += max(0.0, hyphen_count - max(2.0, lines_count - 1.0)) * 2.5
        if inner_short_service_count >= 2 or inner_short_line_count >= 2:
            blocked = True
        if ratio_valley > 0.38 and inner_short_line_count >= 1:
            blocked = True
    elif cls == "screams":
        penalty += hourglass_flag * 8.0
        penalty += max(0.0, ratio_valley - 0.20) * 12.0
        penalty += max(0.0, 0.48 - ratio_center) * 8.0
        if ratio_valley > 0.34 and lines_count >= 3:
            blocked = True

    return penalty, blocked


def _candidate_sort_key(candidate: Dict[str, Any]) -> Tuple[float, float, float, float]:
    rank = candidate["rank"]
    return (
        float(rank[0]),
        float(rank[1]),
        float(rank[2]),
        -float(candidate["font_size"]),
    )


def _shape_roughness_score(features: Dict[str, float]) -> float:
    ratio_spread = float(features.get("ratio_spread", 0.0))
    ratio_max_jump = float(features.get("ratio_max_jump", 0.0))
    ratio_valley = float(features.get("ratio_valley", 0.0))
    top_gap = float(features.get("top_gap", 0.0))
    tail_gap = float(features.get("tail_gap", 0.0))
    return (
        ratio_spread * 8.0
        + ratio_max_jump * 10.0
        + ratio_valley * 12.0
        + max(0.0, top_gap - 0.12) * 8.0
        + max(0.0, tail_gap - 0.18) * 6.0
    )


def _fit_shape_candidate(
    typesetter: Any,
    atoms: List[Any],
    cum_advances: List[float],
    line_positions: List[Tuple[float, float]],
    n: int,
    justify: str,
    margin: float,
    preprocessed_text: str,
    profile: str,
    preferred_line_count: Optional[int],
    shape_candidate: Tuple[int, float, int, List[Tuple[int, int]], List[bool]],
) -> Optional[List[Any]]:
    tier, score, best_n_lines, best_ranges, best_hyphen_flags = shape_candidate
    max_possible_lines = len(line_positions)
    start_idx = (max_possible_lines - best_n_lines) // 2
    start_idx = max(0, min(start_idx, max_possible_lines - best_n_lines))
    selected_lines = line_positions[start_idx:start_idx + best_n_lines]

    candidate_fits = True
    for li, (rstart, rend) in enumerate(best_ranges):
        if rstart >= rend or li >= len(selected_lines):
            continue
        _, avail_w = selected_lines[li]
        usable_w = avail_w - 2 * margin
        if usable_w <= 0:
            candidate_fits = False
            break

        te = rend
        while te > rstart and te - 1 < n and atoms[te - 1].is_space:
            te -= 1
        visual_w = cum_advances[te] - cum_advances[rstart]
        if li < len(best_hyphen_flags) and best_hyphen_flags[li]:
            visual_w += typesetter.hyphen_width_px
        if visual_w > usable_w * 1.01:
            candidate_fits = False
            break

    if not candidate_fits:
        return None

    result: List[Any] = []
    for line_i, (start, end) in enumerate(best_ranges):
        if start >= end or line_i >= len(selected_lines):
            continue
        by, _avail_w = selected_lines[line_i]
        line_atoms = atoms[start:end]
        is_hyphenated = line_i < len(best_hyphen_flags) and best_hyphen_flags[line_i]

        visual_atoms = list(line_atoms)
        while visual_atoms and visual_atoms[-1].is_space:
            visual_atoms = visual_atoms[:-1]

        line_w = sum(a.advance_px for a in visual_atoms)
        if is_hyphenated:
            line_w += typesetter.hyphen_width_px

        seg = _slice_polygon_at_y(typesetter.polygon, by)
        if seg is None:
            seg = (0.0, line_w)

        usable_left = seg[0] + margin
        usable_right = seg[1] - margin
        usable_w = usable_right - usable_left

        if justify == "left":
            start_x = usable_left
        elif justify == "right":
            start_x = usable_right - line_w
        else:
            start_x = usable_left + (usable_w - line_w) * 0.5

        result.append(
            SimpleNamespace(
                baseline_y=by,
                start_x=start_x,
                atoms=line_atoms,
                line_width_px=line_w,
                ends_with_hyphen=is_hyphenated,
            )
        )

    num_placed = len(result)
    char_count = len(preprocessed_text)
    if profile == "oval":
        try:
            minx, miny, maxx, maxy = typesetter.polygon.bounds
            h = maxy - miny
            w = maxx - minx
            bubble_ar = w / h if h > 0 else 1.0
            min_lines_expected = 1
            if preferred_line_count is not None:
                min_lines_expected = max(min_lines_expected, int(preferred_line_count) - 1)
            if bubble_ar < 1.1 and char_count > 15:
                min_lines_expected = max(min_lines_expected, 2)
            if bubble_ar < 0.8 and char_count > 25:
                min_lines_expected = max(min_lines_expected, 3)
            if num_placed < min_lines_expected:
                return None
        except Exception:
            pass

    for placed in result:
        setattr(placed, "_shape_tier", tier)
        setattr(placed, "_shape_score", score)
    return result


def _build_valid_breaks_for_generator(
    n: int,
    break_candidates: Sequence[Tuple[int, bool]],
) -> List[Tuple[int, bool]]:
    valid_breaks: List[Tuple[int, bool]] = []
    seen_ends: set = set()
    for end_excl, is_hyph in break_candidates:
        if end_excl <= 0 or end_excl > n:
            continue
        if end_excl in seen_ends and not is_hyph:
            continue
        seen_ends.add(end_excl)
        valid_breaks.append((end_excl, is_hyph))
    if n not in seen_ends:
        valid_breaks.append((n, False))
    valid_breaks.sort(key=lambda x: x[0])
    return valid_breaks


def _ranges_to_bp_chain_for_generator(
    valid_breaks: Sequence[Tuple[int, bool]],
    ranges: Sequence[Tuple[int, int]],
    hyphen_flags: Sequence[bool],
) -> Optional[List[int]]:
    chain: List[int] = []
    search_start = 0
    for line_idx, (_start, end_excl) in enumerate(ranges):
        is_hyph = bool(hyphen_flags[line_idx]) if line_idx < len(hyphen_flags) else False
        found = -1
        for bp_idx in range(search_start, len(valid_breaks)):
            if valid_breaks[bp_idx] == (end_excl, is_hyph):
                found = bp_idx
                break
        if found < 0:
            return None
        chain.append(found)
        search_start = found + 1
    return chain


def _bp_chain_to_ranges_for_generator(
    atoms: List[Any],
    n: int,
    valid_breaks: Sequence[Tuple[int, bool]],
    bp_chain: Sequence[int],
) -> Tuple[List[Tuple[int, int]], List[bool]]:
    def get_content_start(atom_idx: int) -> int:
        s = atom_idx
        while s < n and atoms[s].is_space:
            s += 1
        return s

    lines_ranges: List[Tuple[int, int]] = []
    hyphen_flags: List[bool] = []
    content_start = 0
    for bp_i in bp_chain:
        end, hyph = valid_breaks[bp_i]
        actual_start = get_content_start(content_start)
        if actual_start > end:
            actual_start = content_start
        if actual_start >= end:
            return [], []
        lines_ranges.append((actual_start, end))
        hyphen_flags.append(hyph)
        content_start = end
    return lines_ranges, hyphen_flags


def _should_use_generator_topk(shape_class: str, profile: str) -> bool:
    cls = _normalize_formula_class(shape_class) or (shape_class or "").strip().lower()
    return profile == "oval" and cls in {"speech", "thought", "screams"}


def _generate_local_shape_variants_for_generator(
    typesetter: Any,
    atoms: List[Any],
    n: int,
    cum_advances: List[float],
    valid_breaks: Sequence[Tuple[int, bool]],
    base_candidate: Tuple[int, float, int, List[Tuple[int, int]], List[bool]],
    profile: str,
    target_ratios: Sequence[float],
    target_aspect_ratio: float,
    preprocessed_text: str,
    bubble_h: float,
    bubble_w: float,
    preferred_line_count: Optional[int],
    max_local_variants: int = 24,
) -> List[Tuple[int, float, int, List[Tuple[int, int]], List[bool]]]:
    _tier, _score, trial_n, ranges, hyphen_flags = base_candidate
    if trial_n <= 1 or len(ranges) != trial_n:
        return []

    bp_chain = _ranges_to_bp_chain_for_generator(valid_breaks, ranges, hyphen_flags)
    if not bp_chain:
        return []

    is_single_word = len(preprocessed_text.split()) <= 1
    is_short_sentence = len(preprocessed_text) < 45
    variants: List[Tuple[int, float, int, List[Tuple[int, int]], List[bool]]] = []
    seen_signatures = {
        tuple((end, bool(hyphen_flags[idx]) if idx < len(hyphen_flags) else False) for idx, (_start, end) in enumerate(ranges))
    }

    def evaluate_chain(trial_chain: Sequence[int]) -> Optional[Tuple[int, float, int, List[Tuple[int, int]], List[bool]]]:
        trial_ranges, trial_hyphen_flags = _bp_chain_to_ranges_for_generator(atoms, n, valid_breaks, trial_chain)
        if not trial_ranges or len(trial_ranges) != trial_n:
            return None

        signature = tuple(
            (end, bool(trial_hyphen_flags[idx]) if idx < len(trial_hyphen_flags) else False)
            for idx, (_start, end) in enumerate(trial_ranges)
        )
        if signature in seen_signatures:
            return None

        eval_res = typesetter._evaluate_candidate_v2(
            trial_n,
            trial_ranges,
            trial_hyphen_flags,
            profile,
            list(target_ratios),
            atoms,
            n,
            cum_advances,
            target_aspect_ratio,
            is_single_word,
            is_short_sentence,
            preprocessed_text,
            bubble_h,
            bubble_w,
            typesetter.leading_px,
            preferred_line_count,
        )
        if eval_res:
            seen_signatures.add(signature)
            variants.append(eval_res)
            return eval_res
        return None

    for line_idx in range(trial_n - 1):
        current_bp = bp_chain[line_idx]
        prev_bp = bp_chain[line_idx - 1] if line_idx > 0 else -1
        next_bp = bp_chain[line_idx + 1] if line_idx + 1 < trial_n else len(valid_breaks) - 1
        for delta in (-2, -1, 1, 2):
            new_bp = current_bp + delta
            if new_bp <= prev_bp or new_bp >= next_bp:
                continue
            trial_chain = list(bp_chain)
            trial_chain[line_idx] = new_bp
            if evaluate_chain(trial_chain) and len(variants) >= max_local_variants:
                return variants

    if trial_n >= 3:
        pair_deltas = (-1, 1)
        for left_idx in range(trial_n - 2):
            for right_idx in range(left_idx + 1, trial_n - 1):
                for left_delta in pair_deltas:
                    for right_delta in pair_deltas:
                        trial_chain = list(bp_chain)
                        trial_chain[left_idx] = bp_chain[left_idx] + left_delta
                        trial_chain[right_idx] = bp_chain[right_idx] + right_delta
                        if any(bp < 0 or bp >= len(valid_breaks) for bp in trial_chain):
                            continue
                        if any(
                            trial_chain[i] <= (trial_chain[i - 1] if i > 0 else -1)
                            for i in range(len(trial_chain))
                        ):
                            continue
                        if evaluate_chain(trial_chain) and len(variants) >= max_local_variants:
                            return variants

    if trial_n >= 3 and len(variants) < max_local_variants:
        frontier: List[Tuple[List[int], float]] = [(list(bp_chain), 0.0)]
        visited_chains = {tuple(bp_chain)}
        beam_width = 8
        max_depth = 3

        for _depth in range(max_depth):
            next_frontier: List[Tuple[List[int], float]] = []
            for chain, _chain_score in frontier:
                for line_idx in range(trial_n - 1):
                    for delta in (-1, 1):
                        neighbor = list(chain)
                        neighbor[line_idx] += delta
                        if any(bp < 0 or bp >= len(valid_breaks) for bp in neighbor):
                            continue
                        if any(
                            neighbor[i] <= (neighbor[i - 1] if i > 0 else -1)
                            for i in range(len(neighbor))
                        ):
                            continue
                        key = tuple(neighbor)
                        if key in visited_chains:
                            continue
                        visited_chains.add(key)
                        eval_res = evaluate_chain(neighbor)
                        if eval_res:
                            next_frontier.append((neighbor, float(eval_res[1])))
                            if len(variants) >= max_local_variants:
                                return variants
            if not next_frontier:
                break
            next_frontier.sort(key=lambda item: item[1])
            frontier = next_frontier[:beam_width]
    return variants


def _collect_topk_shape_candidates_for_generator(
    typesetter: Any,
    atoms: List[Any],
    n: int,
    cum_advances: List[float],
    space_breaks: Sequence[Tuple[int, bool]],
    all_breaks: Sequence[Tuple[int, bool]],
    trial_n: int,
    profile: str,
    target_ratios: Sequence[float],
    target_aspect_ratio: float,
    preprocessed_text: str,
    bubble_h: float,
    bubble_w: float,
    preferred_line_count: Optional[int],
    max_solutions: int = 6,
    beam_per_state: int = 4,
) -> List[Tuple[int, float, int, List[Tuple[int, int]], List[bool]]]:
    if trial_n <= 0 or n <= 0:
        return []

    is_single_word = len(preprocessed_text.split()) <= 1
    is_short_sentence = len(preprocessed_text) < 45
    out: List[Tuple[int, float, int, List[Tuple[int, int]], List[bool]]] = []
    signatures = set()

    def run_for_breaks(break_candidates: Sequence[Tuple[int, bool]]) -> None:
        valid_breaks = _build_valid_breaks_for_generator(n, break_candidates)
        if not valid_breaks:
            return

        bp_ends = [bp[0] for bp in valid_breaks]
        bp_hyph = [bp[1] for bp in valid_breaks]
        num_bp = len(valid_breaks)
        total_w = cum_advances[n]
        if total_w <= 0:
            return

        def get_content_start(atom_idx: int) -> int:
            s = atom_idx
            while s < n and atoms[s].is_space:
                s += 1
            return s

        def line_visual_width(content_start: int, end_excl: int, is_hyph: bool) -> float:
            if content_start >= end_excl:
                return 0.0
            te = end_excl
            if not is_hyph:
                while te > content_start and te - 1 < n and atoms[te - 1].is_space:
                    te -= 1
            w = cum_advances[te] - cum_advances[content_start]
            if is_hyph:
                w += typesetter.hyphen_width_px
            return w

        sum_ratios = sum(target_ratios)
        if sum_ratios <= 0:
            return
        expected_widths = [r * total_w / sum_ratios for r in target_ratios]

        states: List[List[Tuple[float, List[int]]]] = [[] for _ in range(num_bp)]
        content_start0 = get_content_start(0)
        exp_w0 = expected_widths[0]
        for j in range(num_bp):
            w = line_visual_width(content_start0, bp_ends[j], bp_hyph[j])
            if w <= 0 and content_start0 < bp_ends[j]:
                continue
            dev = ((w / exp_w0) - 1.0) ** 2 if exp_w0 > 0 else 0.0
            cost = dev + (0.05 if bp_hyph[j] else 0.0)
            states[j].append((cost, [j]))

        for line_i in range(1, trial_n):
            exp_w = expected_widths[line_i]
            next_states: List[List[Tuple[float, List[int]]]] = [[] for _ in range(num_bp)]
            for j in range(num_bp):
                end_j = bp_ends[j]
                hyph_j = bp_hyph[j]
                candidates: List[Tuple[float, List[int]]] = []
                for k in range(j):
                    if not states[k]:
                        continue
                    end_k = bp_ends[k]
                    cs = get_content_start(end_k)
                    if cs >= end_j:
                        continue
                    w = line_visual_width(cs, end_j, hyph_j)
                    dev = ((w / exp_w) - 1.0) ** 2 if exp_w > 0 else 0.0
                    extra = dev + (0.05 if hyph_j else 0.0)
                    for prev_cost, prev_chain in states[k]:
                        candidates.append((prev_cost + extra, prev_chain + [j]))
                if candidates:
                    candidates.sort(key=lambda item: item[0])
                    next_states[j] = candidates[:beam_per_state]
            states = next_states

        final_candidates: List[Tuple[float, List[int]]] = []
        for j in range(num_bp):
            if bp_ends[j] != n:
                continue
            final_candidates.extend(states[j])
        final_candidates.sort(key=lambda item: item[0])

        for _cost, chain in final_candidates[:max_solutions]:
            ranges, hyphen_flags = _bp_chain_to_ranges_for_generator(atoms, n, valid_breaks, chain)
            if not ranges or len(ranges) != trial_n:
                continue
            signature = tuple(
                (end, bool(hyphen_flags[idx]) if idx < len(hyphen_flags) else False)
                for idx, (_start, end) in enumerate(ranges)
            )
            if signature in signatures:
                continue
            eval_res = typesetter._evaluate_candidate_v2(
                trial_n,
                ranges,
                hyphen_flags,
                profile,
                list(target_ratios),
                atoms,
                n,
                cum_advances,
                target_aspect_ratio,
                is_single_word,
                is_short_sentence,
                preprocessed_text,
                bubble_h,
                bubble_w,
                typesetter.leading_px,
                preferred_line_count,
            )
            if eval_res:
                signatures.add(signature)
                out.append(eval_res)

    run_for_breaks(space_breaks)
    if all_breaks is not space_breaks:
        run_for_breaks(all_breaks)
    out.sort(key=lambda x: (x[0], x[1]))
    return out


def _collect_proportional_variants(
    typesetter: Any,
    atoms: List[Any],
    preprocessed_text: str,
    start_baseline_y: float,
    justify: str,
    max_char_width: float,
    shape_class: str,
    profile: str,
    preferred_line_count: Optional[int],
    max_variants: int,
) -> List[List[Any]]:
    n = len(atoms)
    if n == 0:
        return []

    cum_advances: List[float] = [0.0]
    for atom in atoms:
        cum_advances.append(cum_advances[-1] + atom.advance_px)

    space_breaks: List[Tuple[int, bool]] = []
    for i, atom in enumerate(atoms):
        if atom.is_space:
            space_breaks.append((i + 1, False))

    all_breaks: List[Tuple[int, bool]] = list(space_breaks)
    if typesetter._dic:
        hyphen_candidates = typesetter._get_break_candidates(atoms, preprocessed_text)
        for bc in hyphen_candidates:
            end_excl = bc + 1
            if not atoms[bc].is_space:
                all_breaks.append((end_excl, True))
        all_breaks.sort(key=lambda x: x[0])
    valid_breaks = _build_valid_breaks_for_generator(n, all_breaks)

    baseline_y = start_baseline_y
    _minx, _miny, _maxx, maxy = typesetter.polygon.bounds
    line_positions: List[Tuple[float, float]] = []
    while baseline_y < maxy - typesetter.leading_px * 0.3:
        width = typesetter._available_width_at_baseline(baseline_y)
        if width > 0:
            line_positions.append((baseline_y, width))
        baseline_y += typesetter.leading_px
    if not line_positions:
        return []

    max_possible_lines = len(line_positions)
    max_avail_w = max(width for _, width in line_positions)
    max_avail_h = max_possible_lines * typesetter.leading_px
    target_aspect_ratio = max_avail_w / max_avail_h if max_avail_h > 0 else 1.0

    margin = max_char_width if max_char_width > 0 else 0.0
    if max_avail_w > 0 and 2 * margin > max_avail_w * 0.1:
        margin = max_avail_w * 0.05

    minx, miny, maxx, maxy = typesetter.polygon.bounds
    bubble_h = maxy - miny
    shape_candidates = typesetter._get_shape_candidates(
        atoms,
        n,
        cum_advances,
        space_breaks,
        all_breaks,
        max_possible_lines,
        margin,
        target_aspect_ratio,
        preprocessed_text=preprocessed_text,
        profile=profile,
        bubble_h=bubble_h,
        bubble_w=maxx - minx,
        preferred_line_count=preferred_line_count,
    )

    enable_topk = _should_use_generator_topk(shape_class, profile)
    expanded_candidates: List[Tuple[int, float, int, List[Tuple[int, int]], List[bool]]] = list(shape_candidates[:max_variants])
    if enable_topk:
        trial_ns: List[int] = []
        for cand in expanded_candidates[:4]:
            n_lines = int(cand[2])
            if n_lines not in trial_ns:
                trial_ns.append(n_lines)
        if preferred_line_count is not None and preferred_line_count not in trial_ns:
            trial_ns.append(int(preferred_line_count))

        topk_candidates: List[Tuple[int, float, int, List[Tuple[int, int]], List[bool]]] = []
        for trial_n in trial_ns[:4]:
            target_ratios = typesetter._get_shape_ratios(trial_n, profile)
            topk_candidates.extend(
                _collect_topk_shape_candidates_for_generator(
                    typesetter=typesetter,
                    atoms=atoms,
                    n=n,
                    cum_advances=cum_advances,
                    space_breaks=space_breaks,
                    all_breaks=all_breaks,
                    trial_n=trial_n,
                    profile=profile,
                    target_ratios=target_ratios,
                    target_aspect_ratio=target_aspect_ratio,
                    preprocessed_text=preprocessed_text,
                    bubble_h=bubble_h,
                    bubble_w=maxx - minx,
                    preferred_line_count=preferred_line_count,
                    max_solutions=4,
                    beam_per_state=3,
                )
            )
        topk_candidates.sort(key=lambda x: (x[0], x[1]))
        expanded_candidates.extend(topk_candidates[: max_variants])

        local_candidates: List[Tuple[int, float, int, List[Tuple[int, int]], List[bool]]] = []
        for shape_candidate in shape_candidates[: min(len(shape_candidates), max_variants)]:
            trial_n = shape_candidate[2]
            target_ratios = typesetter._get_shape_ratios(trial_n, profile)
            local_candidates.extend(
                _generate_local_shape_variants_for_generator(
                    typesetter=typesetter,
                    atoms=atoms,
                    n=n,
                    cum_advances=cum_advances,
                    valid_breaks=valid_breaks,
                    base_candidate=shape_candidate,
                    profile=profile,
                    target_ratios=target_ratios,
                    target_aspect_ratio=target_aspect_ratio,
                    preprocessed_text=preprocessed_text,
                    bubble_h=bubble_h,
                    bubble_w=maxx - minx,
                    preferred_line_count=preferred_line_count,
                    max_local_variants=12,
                )
            )
            if len(local_candidates) >= max_variants * 2:
                break
        local_candidates.sort(key=lambda x: (x[0], x[1]))
        expanded_candidates.extend(local_candidates)

    variants: List[List[Any]] = []
    seen_texts: set = set()
    for shape_candidate in expanded_candidates:
        placed = _fit_shape_candidate(
            typesetter=typesetter,
            atoms=atoms,
            cum_advances=cum_advances,
            line_positions=line_positions,
            n=n,
            justify=justify,
            margin=margin,
            preprocessed_text=preprocessed_text,
            profile=profile,
            preferred_line_count=preferred_line_count,
            shape_candidate=shape_candidate,
        )
        if not placed:
            continue
        formatted = _reconstruct_text(placed, preprocessed_text).strip()
        if formatted in seen_texts:
            continue
        seen_texts.add(formatted)
        variants.append(placed)
        if len(variants) >= max_variants * 2:
            break
    return variants


def _collect_candidates_for_size(
    text: str,
    poly: Any,
    style: Any,
    font_path: str,
    font_size: float,
    dpi: float,
    shape_class: str,
    max_variants_per_pass: int = 10,
) -> List[Dict[str, Any]]:
    from core.typesetting.shaper import AdvancedTextShaper
    from core.typesetting.layout import ShapeTypesetter

    typeset_style = _text_style_to_typeset(style, font_path, font_size)
    shaper = AdvancedTextShaper(font_path, typeset_style, dpi=dpi)
    atoms, preprocessed, ascender_px, _descender_px = shaper.shape_to_atoms(text, calc_tight_bounds=True)
    if not atoms:
        return []

    em_px = font_size * (dpi / 72.0)
    leading_px = typeset_style.effective_leading_px(em_px)
    min_width = em_px * 3.0
    start_y = _get_usable_start_y(poly, leading_px, min_width)
    start_baseline_y = start_y + (ascender_px if ascender_px > 0 else leading_px * 0.8)
    h_atoms, _, _, _ = shaper.shape_to_atoms("-", calc_tight_bounds=False)
    hyphen_width_px = sum(a.advance_px for a in h_atoms) if h_atoms else 0.0

    typesetter = ShapeTypesetter(poly, typeset_style, dpi=dpi, hyphen_width_px=hyphen_width_px)
    layout_profile = _layout_profile_for_shape(shape_class)
    preferred_line_count = _preferred_line_count_for_layout(poly, text, shape_class)

    variants: List[Tuple[str, List[Any], Optional[int]]] = []

    if layout_profile is not None:
        max_char_width = 0.0
        for atom in atoms:
            if not atom.is_space:
                max_char_width = max(max_char_width, atom.advance_px)

        default_variants = _collect_proportional_variants(
            typesetter=typesetter,
            atoms=atoms,
            preprocessed_text=preprocessed,
            start_baseline_y=start_baseline_y,
            justify=typeset_style.justification,
            max_char_width=max_char_width,
            shape_class=shape_class,
            profile=layout_profile or "oval",
            preferred_line_count=preferred_line_count,
            max_variants=max_variants_per_pass,
        )
        for placed in default_variants:
            variants.append(("proportional_default", placed, preferred_line_count))

        if preferred_line_count is not None:
            neutral_variants = _collect_proportional_variants(
                typesetter=typesetter,
                atoms=atoms,
                preprocessed_text=preprocessed,
                start_baseline_y=start_baseline_y,
                justify=typeset_style.justification,
                max_char_width=max_char_width,
                shape_class=shape_class,
                profile=layout_profile or "oval",
                preferred_line_count=None,
                max_variants=max_variants_per_pass,
            )
            for placed in neutral_variants:
                variants.append(("proportional_neutral", placed, None))

        generic_lines = typesetter.layout(
            atoms,
            preprocessed,
            start_baseline_y=start_baseline_y,
            justify=typeset_style.justification,
        )
        if generic_lines:
            variants.append(("generic", generic_lines, preferred_line_count))
    else:
        generic_lines = typesetter.layout(
            atoms,
            preprocessed,
            start_baseline_y=start_baseline_y,
            justify=typeset_style.justification,
        )
        if generic_lines:
            variants.append(("generic", generic_lines, preferred_line_count))

    dedup: Dict[str, Dict[str, Any]] = {}
    for mode_name, placed_lines, pref in variants:
        if not placed_lines:
            continue
        formatted_text = _reconstruct_text(placed_lines, preprocessed)
        rank = _candidate_rank(
            shape_class=shape_class,
            preferred_line_count=pref,
            font_size=font_size,
            lines_count=len(placed_lines),
            placed_lines=placed_lines,
            formatted_text=formatted_text,
            poly=poly,
        )
        candidate = {
            "mode": mode_name,
            "rank": rank,
            "font_size": float(font_size),
            "lines_count": int(len(placed_lines)),
            "placed_lines": placed_lines,
            "formatted_text": formatted_text,
            "features": _candidate_feature_dict(
                shape_class=shape_class,
                preferred_line_count=pref,
                font_size=font_size,
                lines_count=len(placed_lines),
                placed_lines=placed_lines,
                formatted_text=formatted_text,
                poly=poly,
                rank=rank,
            ),
        }
        key = formatted_text.strip()
        previous = dedup.get(key)
        if previous is None or _candidate_sort_key(candidate) < _candidate_sort_key(previous):
            dedup[key] = candidate

    return list(dedup.values())


def _collect_layout_candidates(
    text: str,
    poly: Any,
    style: Any,
    font_path: str,
    dpi: float,
    shape_class: str,
    preferred_line_count: Optional[int],
    estimated_size: float,
    min_font_size: float,
    max_font_size: float,
) -> List[Dict[str, Any]]:
    del preferred_line_count
    dedup: Dict[str, Dict[str, Any]] = {}
    for size in _build_sample_sizes(estimated_size, min_font_size, max_font_size):
        size_candidates: List[Dict[str, Any]] = []
        try:
            size_candidates = _collect_candidates_for_size(
                text=text,
                poly=poly,
                style=style,
                font_path=font_path,
                font_size=size,
                dpi=dpi,
                shape_class=shape_class,
            )
        except Exception:
            size_candidates = []

        if not size_candidates:
            success, lines_count, placed_lines, preprocessed = _try_layout_at_size(
                text, poly, style, font_path, size, dpi, shape_class
            )
            if success and placed_lines:
                formatted_text = _reconstruct_text(placed_lines, preprocessed)
                rank = _candidate_rank(
                    shape_class=shape_class,
                    preferred_line_count=_preferred_line_count_for_layout(poly, text, shape_class),
                    font_size=size,
                    lines_count=lines_count,
                    placed_lines=placed_lines,
                    formatted_text=formatted_text,
                    poly=poly,
                )
                size_candidates = [
                    {
                        "mode": "legacy_fallback",
                        "rank": rank,
                        "font_size": float(size),
                        "lines_count": int(lines_count),
                        "placed_lines": placed_lines,
                        "formatted_text": formatted_text,
                        "features": _candidate_feature_dict(
                            shape_class=shape_class,
                            preferred_line_count=_preferred_line_count_for_layout(poly, text, shape_class),
                            font_size=size,
                            lines_count=lines_count,
                            placed_lines=placed_lines,
                            formatted_text=formatted_text,
                            poly=poly,
                            rank=rank,
                        ),
                    }
                ]

        for candidate in size_candidates:
            key = candidate["formatted_text"].strip()
            previous = dedup.get(key)
            if previous is None or _candidate_sort_key(candidate) < _candidate_sort_key(previous):
                dedup[key] = candidate
    return list(dedup.values())


def _select_candidate_with_ml_v2(
    model_bundle: Dict[str, Any],
    class_name: str,
    candidates: List[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    cls = _normalize_formula_class(class_name) or (class_name or "").strip().lower()

    def objective(candidate: Dict[str, Any]) -> Optional[Tuple[float, float, float, float, float, float]]:
        pred_loss = score_candidate(model_bundle, cls, candidate["features"])
        if pred_loss is None:
            return None
        guard, _blocked = _compute_guardrail_penalty(class_name, candidate["features"])
        rank = candidate["rank"]
        return (
            float(pred_loss + guard * 0.20),
            float(guard),
            float(rank[0]),
            float(rank[1]),
            float(rank[2]),
            -float(candidate["font_size"]),
        )

    rescored: List[Tuple[Dict[str, Any], float, bool]] = []
    for candidate in candidates:
        base_features = dict(candidate.get("features", {}))
        guard_features = _build_guardrail_features(
            class_name,
            candidate.get("formatted_text", ""),
            base_features,
            str(candidate.get("mode", "unknown")),
        )
        merged_features = dict(base_features)
        merged_features.update(guard_features)
        candidate["features"] = merged_features
        guard, blocked = _compute_guardrail_penalty(class_name, merged_features)
        rescored.append((candidate, guard, blocked))

    scored_survivors: List[Tuple[Dict[str, Any], Tuple[float, float, float, float, float, float]]] = []
    scored_all: List[Tuple[Dict[str, Any], Tuple[float, float, float, float, float, float]]] = []
    for candidate, _guard, blocked in rescored:
        key = objective(candidate)
        if key is None:
            continue
        scored_all.append((candidate, key))
        if not blocked:
            scored_survivors.append((candidate, key))

    pool = scored_survivors if scored_survivors else scored_all
    if not pool:
        return None

    best_candidate, best_obj = min(pool, key=lambda item: item[1])

    if cls in ("speech", "thought"):
        selected = best_candidate
        selected_obj = best_obj
        selected_lines = int(round(float(selected["features"].get("lines_count", 0.0))))
        selected_hyphens = float(selected["features"].get("hyphen_count", 0.0))
        selected_mode = str(selected.get("mode", ""))
        chars_nonspace = float(selected["features"].get("chars_nonspace", 0.0))
        words_count = float(selected["features"].get("words_count", 0.0))
        preferred = float(selected["features"].get("preferred_line_count", 0.0))
        selected_roughness = _shape_roughness_score(selected["features"])

        def better_alt(predicate, objective_margin: float) -> Optional[Dict[str, Any]]:
            choice: Optional[Dict[str, Any]] = None
            choice_key: Optional[Tuple[float, float, float, float, float, float]] = None
            for cand, key in pool:
                if cand is selected or not predicate(cand):
                    continue
                if float(key[0]) > float(selected_obj[0]) + objective_margin:
                    continue
                if choice_key is None or key < choice_key:
                    choice = cand
                    choice_key = key
            return choice

        if chars_nonspace <= 18 and words_count <= 3 and selected_lines >= 2:
            alt = better_alt(
                lambda cand: int(round(float(cand["features"].get("lines_count", 0.0)))) < selected_lines
                and float(cand["features"].get("hyphen_count", 0.0)) <= selected_hyphens
                and float(cand["features"].get("chars_nonspace", 0.0)) <= 20,
                objective_margin=6.0,
            )
            if alt is not None:
                return alt

        if selected_mode == "proportional_default" and selected_lines >= 3:
            alt = better_alt(
                lambda cand: str(cand.get("mode", "")).startswith("proportional_neutral")
                and int(round(float(cand["features"].get("lines_count", 0.0)))) <= selected_lines
                and (
                    float(cand["features"].get("hyphen_count", 0.0)) <= selected_hyphens
                    or _shape_roughness_score(cand["features"]) + 0.9 < selected_roughness
                )
                and (
                    int(round(float(cand["features"].get("lines_count", 0.0)))) < selected_lines
                    or float(cand["features"].get("hyphen_count", 0.0)) < selected_hyphens
                    or _shape_roughness_score(cand["features"]) + 0.9 < selected_roughness
                ),
                objective_margin=5.0,
            )
            if alt is not None:
                return alt

        if selected_hyphens >= 1.0:
            alt = better_alt(
                lambda cand: int(round(float(cand["features"].get("lines_count", 0.0)))) == selected_lines
                and float(cand["features"].get("hyphen_count", 0.0)) < selected_hyphens
                and _shape_roughness_score(cand["features"]) <= selected_roughness + 0.45,
                objective_margin=4.5,
            )
            if alt is not None:
                return alt

        if selected_lines >= 3:
            alt = better_alt(
                lambda cand: int(round(float(cand["features"].get("lines_count", 0.0)))) in (selected_lines, selected_lines + 1)
                and float(cand["features"].get("hyphen_count", 0.0)) >= selected_hyphens
                and _shape_roughness_score(cand["features"]) + 1.1 < selected_roughness,
                objective_margin=4.5,
            )
            if alt is not None:
                return alt

        if preferred >= 3 and selected_lines < preferred:
            alt = better_alt(
                lambda cand: str(cand.get("mode", "")).startswith("generic")
                and int(round(float(cand["features"].get("lines_count", 0.0)))) in (selected_lines + 1, selected_lines + 2)
                and float(cand["features"].get("hyphen_count", 0.0)) <= selected_hyphens + 1.0,
                objective_margin=4.0,
            )
            if alt is not None:
                return alt

    return best_candidate


def _select_candidate_with_ml(
    shape_class: str,
    candidates: List[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    model_bundle = load_ranker_model()
    if not model_bundle or not candidates:
        return None

    cls = _normalize_formula_class(shape_class) or (shape_class or "").strip().lower()
    if int(model_bundle.get("version", 1)) >= 2:
        return _select_candidate_with_ml_v2(model_bundle, cls, candidates)

    best_candidate: Optional[Dict[str, Any]] = None
    best_key: Optional[Tuple[float, float, float, float, float]] = None
    for candidate in candidates:
        features = dict(candidate.get("features", {}))
        ml_score = score_candidate(model_bundle, cls, features)
        if ml_score is None:
            return None
        candidate["ml_score"] = float(ml_score)
        rank = candidate["rank"]
        key = (float(ml_score), float(rank[0]), float(rank[1]), float(rank[2]), -float(candidate["font_size"]))
        if best_key is None or key < best_key:
            best_candidate = candidate
            best_key = key
    return best_candidate


def _maximize_background_size(
    text: str,
    poly: Any,
    style: Any,
    font_path: str,
    dpi: float,
    min_font_size: float,
    max_font_size: float,
    shape_class: str,
    base_size: float,
    target_lines: int,
    base_placed_lines: Any,
    base_formatted_text: str,
) -> Tuple[float, int, Any, str]:
    cls = _normalize_formula_class(shape_class)
    if cls != "background" or target_lines <= 0:
        return base_size, target_lines, base_placed_lines, base_formatted_text

    best_size = _discrete_font_size_pt(base_size, min_font_size, max_font_size)
    best_lines = target_lines
    best_placed = base_placed_lines
    best_text = base_formatted_text
    best_metrics = _background_coverage_metrics(poly, base_placed_lines)

    low = int(best_size)
    high = max(low, int(math.floor(max(max_font_size, base_size))))
    if high <= low:
        return best_size, best_lines, best_placed, best_text

    for _ in range(14):
        if low > high:
            break
        mid = (low + high) // 2

        success, lines_count, placed_lines, preprocessed = _try_layout_at_size(
            text, poly, style, font_path, float(mid), dpi, shape_class
        )
        if not success or not placed_lines or lines_count != target_lines:
            high = mid - 1
            continue

        formatted_text = _reconstruct_text(placed_lines, preprocessed)
        metrics = _background_coverage_metrics(poly, placed_lines)
        better_fill = (
            metrics[1] > best_metrics[1] + 0.002
            or metrics[2] > best_metrics[2] + 0.002
            or metrics[0] > best_metrics[0] + 0.002
        )
        if better_fill or mid >= int(best_size):
            best_size = float(mid)
            best_lines = lines_count
            best_placed = placed_lines
            best_text = formatted_text
            best_metrics = metrics
            low = mid + 1
        else:
            high = mid - 1

    return best_size, best_lines, best_placed, best_text


def _normalize_short_word_breaks(formatted_text: str, shape_class: str) -> str:
    cls = _normalize_formula_class(shape_class)
    if cls not in ("thought", "screams"):
        return formatted_text

    lines = [line.strip() for line in (formatted_text or "").replace("\r", "\n").split("\n") if line.strip()]
    if len(lines) != 2:
        return formatted_text

    changed = False
    for idx in range(1, len(lines)):
        prev = lines[idx - 1].rstrip()
        curr_words = lines[idx].split()
        if len(curr_words) < 2 or prev.endswith("-"):
            continue

        leading_norm = re.sub(r"^[^\wа-яёА-ЯЁ-]+|[^\wа-яёА-ЯЁ-]+$", "", curr_words[0]).lower()
        if leading_norm not in _SOFT_SHORT_WORDS:
            continue

        lines[idx - 1] = f"{prev} {curr_words[0]}".strip()
        lines[idx] = " ".join(curr_words[1:]).strip()
        changed = True

    if not changed or any(not line for line in lines):
        return formatted_text
    return "\r".join(lines)




def _debug_log(
    section: str,
    event: str,
    data: dict,
    level: str = "I",
    lines_out: Optional[List[str]] = None,
) -> None:
    """Пишет в .cursor/debug.log и при желании в lines_out."""
    import json
    try:
        os.makedirs(os.path.dirname(DEBUG_LOG_PATH), exist_ok=True)
        with open(DEBUG_LOG_PATH, "a", encoding="utf-8") as f:
            line = f"[FORM][{level}] [{section}] {event} {json.dumps(data, ensure_ascii=False)}\n"
            f.write(line)
    except Exception:
        pass
    if lines_out is not None:
        lines_out.append(f"[FORM][{level}] [{section}] {event} {data}")


def _resolve_font_path(font_name: str) -> str:
    """
    Ищет путь к шрифту по имени через FontRegistry.
    """
    from utils.font_registry import get_font_path
    return get_font_path(font_name)


def _text_style_to_typeset(style: Any, font_path: str, override_font_size: Optional[float] = None) -> Any:
    """Конвертирует TextStyle (preset) в TypesetTextStyle."""
    from core.typesetting.style import TypesetTextStyle
    leading = getattr(style, "leading", None)
    leading_px = None
    if isinstance(leading, (int, float)):
        leading_px = float(leading)
    justification = getattr(style, "justification", "center") or "center"
    if justification not in ("left", "center", "right", "justify"):
        justification = "center"
    
    font_size = override_font_size if override_font_size else float(getattr(style, "font_size", 12) or 12)
    
    return TypesetTextStyle(
        font_path=font_path,
        font_size_pt=font_size,
        leading_px=leading_px,
        leading_percent=120.0,
        tracking=float(getattr(style, "tracking", 0) or 0),
        horizontal_scale=float(getattr(style, "horizontal_scale", 100) or 100),
        vertical_scale=float(getattr(style, "vertical_scale", 100) or 100),
        justification=justification,
        faux_bold=bool(getattr(style, "faux_bold", False)),
        faux_italic=bool(getattr(style, "faux_italic", False)),
        all_caps=bool(getattr(style, "all_caps", False)),
        small_caps=bool(getattr(style, "small_caps", False)),
        standard_ligatures=bool(getattr(style, "ligatures", True)),
        contextual_alternates=bool(getattr(style, "contextual_alternates", False)),
        kerning=True,
        hyphenation_enabled=True,
        hyphenation_lang="ru",
    )


def _apply_metric_centering_to_bubble(
    bubble: Any,
    placed_lines: Sequence[Any],
    font_size: float,
    dpi: float,
    shaper: Any = None,
) -> bool:
    """Provide the non-Photoshop fallback for special-punctuation centering.

    The full exact mask, if calibrated, refines this during export.  For an
    unknown run, punctuation must still remain centred in its detection rather
    than falling back to the generic Alt-drag path.  This intentionally leaves
    normal text untouched: only ``detection_center`` owns this override.
    """
    del dpi
    if centering_strategy_for_class(
        getattr(bubble, "class_name", "speech"), getattr(bubble, "text_content", "")
    ) != "detection_center" or not placed_lines:
        return False

    first_line, last_line = placed_lines[0], placed_lines[-1]
    try:
        metric_asc, metric_desc = shaper.get_font_metrics() if shaper is not None else (0.0, 0.0)
    except Exception:
        metric_asc, metric_desc = 0.0, 0.0
    default_asc = max(0.0, float(metric_asc or 0.0), float(font_size) * 0.8)
    default_desc = min(0.0, float(metric_desc or 0.0), -float(font_size) * 0.2)

    def _line_extent(line: Any, *, top: bool) -> float:
        values = []
        for atom in getattr(line, "atoms", ()) or ():
            extent = getattr(atom, "vertical_extents", None)
            if not getattr(atom, "is_space", False) and extent:
                values.append(float(extent[0 if top else 1]))
        if values:
            return max(values) if top else min(values)
        return default_asc if top else default_desc

    top = float(first_line.baseline_y) - _line_extent(first_line, top=True)
    bottom = float(last_line.baseline_y) - _line_extent(last_line, top=False)
    visual_height = bottom - top
    if not math.isfinite(visual_height) or visual_height <= 0:
        return False
    frame_y = float(getattr(bubble, "y", 0.0))
    frame_h = max(1.0, float(getattr(bubble, "h", 1.0)))
    bubble.auto_centered_coords = {
        "mode": "detection_center",
        "y": frame_y + (frame_h - visual_height) / 2.0,
        "h": frame_h,
        "collision_source": "metric_detection_fallback",
    }
    return True


def _get_usable_start_y(poly: Any, leading_px: float, min_width: float) -> float:
    """
    Finds the first Y coordinate (from top) where the polygon width is at least min_width.
    """
    minx, miny, maxx, maxy = poly.bounds
    y = miny
    limit = miny + (maxy - miny) * 0.6  # Don't search past 60% of height
    step = leading_px * 0.5
    
    # Safety check
    if step <= 0: return miny
    
    while y < limit:
        line = LineString([(minx - 1, y), (maxx + 1, y)])
        inter = poly.intersection(line)
        
        width = 0.0
        if not inter.is_empty:
             if hasattr(inter, "length"):
                 width = inter.length
             elif hasattr(inter, "geoms"):
                 width = sum(g.length for g in inter.geoms)
                 
        if width >= min_width:
            return y
            
        y += step
        
    return miny


def _try_layout_at_size(
    text: str,
    poly: Any,
    style: Any,
    font_path: str,
    font_size: float,
    dpi: float,
    shape_class: str = "speech",
) -> Tuple[bool, int, Any, str]:
    """
    Попытка разместить текст с заданным размером шрифта.
    Возвращает (success, lines_count, placed_lines, preprocessed_text).
    """
    from core.typesetting.shaper import AdvancedTextShaper
    from core.typesetting.layout import ShapeTypesetter
    
    try:
        typeset_style = _text_style_to_typeset(style, font_path, font_size)
        shaper = AdvancedTextShaper(font_path, typeset_style, dpi=dpi)
        # Use calc_tight_bounds=True to get actual visual height
        atoms, preprocessed, ascender_px, descender_px = shaper.shape_to_atoms(text, calc_tight_bounds=True)
        
        em_px = font_size * (dpi / 72.0)
        leading_px = typeset_style.effective_leading_px(em_px)
        
        # SMART START Y: Find first Y with width >= 3 chars
        # Min width roughly 3 * em to ensure decently long words fit
        min_width = em_px * 3.0
        start_y = _get_usable_start_y(poly, leading_px, min_width)
        
        # Baseline is approx leading down from top of line
        start_baseline_y = start_y + (ascender_px if ascender_px > 0 else leading_px * 0.8) 
        
        # Calculate hyphen width for typesetter
        h_atoms, _, _, _ = shaper.shape_to_atoms("-", calc_tight_bounds=False)
        hyphen_width_px = sum(a.advance_px for a in h_atoms) if h_atoms else 0.0
        
        typesetter = ShapeTypesetter(poly, typeset_style, dpi=dpi, hyphen_width_px=hyphen_width_px)
        layout_profile = _layout_profile_for_shape(shape_class)
        preferred_line_count = _preferred_line_count_for_layout(poly, text, shape_class)
        
        # Use candidate-scored layout for classes where we have explicit shape preferences.
        use_proportional = layout_profile is not None
        print(
            f"DEBUG: Bubble class='{shape_class}' proportional={use_proportional} "
            f"profile={layout_profile} preferred_lines={preferred_line_count} poly_bounds={poly.bounds}"
        )
        
        if use_proportional:
            # Calculate widest character for margin rule
            max_char_width = 0.0
            for a in atoms:
                if not a.is_space:
                    max_char_width = max(max_char_width, a.advance_px)
            
            placed_lines = typesetter.layout_proportional(
                atoms,
                preprocessed,
                start_baseline_y=start_baseline_y,
                justify=typeset_style.justification,
                max_char_width=max_char_width,
                profile=layout_profile or "oval",
                preferred_line_count=preferred_line_count,
            )
            if not placed_lines and _normalize_formula_class(shape_class) in ("thought", "speech", "square"):
                # Keep shape-first behavior for ovals, but don't fail hard when
                # strict proportional scoring rejects every candidate. Falling
                # back to the generic DP layout rescues valid bubbles that
                # otherwise return zero lines at all.
                placed_lines = typesetter.layout(
                    atoms,
                    preprocessed,
                    start_baseline_y=start_baseline_y,
                    justify=typeset_style.justification,
                )
        else:
            placed_lines = typesetter.layout(
                atoms,
                preprocessed,
                start_baseline_y=start_baseline_y,
                justify=typeset_style.justification,
            )
        
        # Проверяем, влез ли весь текст
        # Подсчитываем количество атомов, не символов (атомы могут быть разные)
        total_atoms_placed = sum(len(pl.atoms) for pl in placed_lines)
        total_atoms = len(atoms)
        
        # Также считаем по символам если доступно
        try:
            total_chars_placed = sum(
                sum(getattr(a, 'end_idx', 1) - getattr(a, 'start_idx', 0) for a in pl.atoms)
                for pl in placed_lines
            )
        except Exception:
            total_chars_placed = total_atoms_placed
            
        text_len = len(preprocessed.strip())
        
        # Считаем успехом если разместили хотя бы 90% атомов ИЛИ есть строки
        success = (total_atoms_placed >= total_atoms * 0.9) or (len(placed_lines) > 0 and total_atoms_placed > 0)
        
        # Debug logging
        print(f"[LAYOUT_DEBUG] size={font_size:.1f}pt atoms={total_atoms} placed={total_atoms_placed} lines={len(placed_lines)} success={success}", flush=True)
        
        if success and placed_lines:
            # VERTICAL CENTERING with per-line tight metrics
            # Use actual visual bounds of first/last line content (not global metrics)
            top_line = placed_lines[0]
            bottom_line = placed_lines[-1]
            
            # 1. Top Line: find tallest ascender among its atoms
            max_asc = ascender_px  # fallback to global
            if top_line.atoms:
                local_max = -10000.0
                found = False
                for a in top_line.atoms:
                    if not a.is_space and a.vertical_extents:
                        a_asc, _ = a.vertical_extents
                        if a_asc > local_max:
                            local_max = a_asc
                            found = True
                if found:
                    max_asc = local_max
                    
            # 2. Bottom Line: find deepest descender among its atoms
            min_desc = descender_px  # fallback to global
            if bottom_line.atoms:
                local_min = 10000.0
                found = False
                for a in bottom_line.atoms:
                    if not a.is_space and a.vertical_extents:
                        _, a_desc = a.vertical_extents
                        if a_desc < local_min:
                            local_min = a_desc
                            found = True
                if found:
                    min_desc = local_min

            # Visual extent of text block using per-line tight metrics
            visual_top = top_line.baseline_y - max_asc
            visual_bottom = bottom_line.baseline_y - min_desc
            
            text_height = visual_bottom - visual_top
            text_mid_y = visual_top + text_height / 2.0
            
            # Poly bounds
            minx, miny, maxx, maxy = poly.bounds
            poly_height = maxy - miny
            poly_mid_y = miny + poly_height / 2.0
            
            offset_y = poly_mid_y - text_mid_y
            
            # Shift all placed lines vertically
            for pl in placed_lines:
                pl.baseline_y += offset_y
            
            # Re-calculate X positions for centered justification at new Y
            from core.typesetting.layout import _slice_polygon_at_y
            for pl in placed_lines:
                seg = _slice_polygon_at_y(poly, pl.baseline_y)
                if seg:
                    box_w = seg[1] - seg[0]
                    # center alignment
                    pl.start_x = seg[0] + (box_w - pl.line_width_px) * 0.5
            
            # POST-CENTERING OVERFLOW CHECK
            # Centering may have shifted lines to narrower parts of the polygon.
            # If any line overflows, try re-layout with corrected start_baseline_y
            has_centering_overflow = False
            for pl in placed_lines:
                seg = _slice_polygon_at_y(poly, pl.baseline_y)
                if seg:
                    avail_w = seg[1] - seg[0]
                    if pl.line_width_px > avail_w * 1.01:  # 1% tolerance
                        has_centering_overflow = True
                        break
            
            if has_centering_overflow and use_proportional:
                # Retry layout with corrected start_y so algorithm sees actual widths
                corrected_start_y = start_baseline_y + offset_y
                placed_lines_retry = typesetter.layout_proportional(
                    atoms,
                    preprocessed,
                    start_baseline_y=corrected_start_y,
                    justify=typeset_style.justification,
                    max_char_width=max_char_width,
                    profile=layout_profile or "oval",
                    preferred_line_count=preferred_line_count,
                )
                
                if placed_lines_retry:
                    # Verify the retry has no overflow (no centering needed since Y is already correct)
                    retry_ok = True
                    for pl in placed_lines_retry:
                        seg = _slice_polygon_at_y(poly, pl.baseline_y)
                        if seg:
                            avail_w = seg[1] - seg[0]
                            if pl.line_width_px > avail_w * 1.01:
                                retry_ok = False
                                break
                    
                    if retry_ok:
                        placed_lines = placed_lines_retry
                        has_centering_overflow = False
                
                if has_centering_overflow:
                    success = False
        
        return success, len(placed_lines), placed_lines, preprocessed
        
    except Exception as e:
        print(f"[LAYOUT_DEBUG] ERROR at size={font_size:.1f}pt: {e}", flush=True)
        import traceback
        traceback.print_exc()
        return False, 0, None, text


def _reconstruct_text(placed_lines, preprocessed_text: str) -> str:
    """
    Reconstructs text from placed lines, inserting '\r' line breaks.
    Preserves text content from preprocessed_text based on atom clusters.
    """
    if not placed_lines:
        return preprocessed_text

    final_parts = []
    
    # Sort lines by Y just in case, though they should be sorted
    sorted_lines = sorted(placed_lines, key=lambda l: l.baseline_y)
    
    for i, line in enumerate(sorted_lines):
        if not line.atoms:
            continue
            
        # Start index of this line
        start_cluster = line.atoms[0].start_idx
        
        # End index is start of next line, or end of text for last line
        if i < len(sorted_lines) - 1 and sorted_lines[i+1].atoms:
            end_cluster = sorted_lines[i+1].atoms[0].start_idx
        else:
            end_cluster = len(preprocessed_text)
            
        # Extract substring
        # Clamp indices just to be safe
        start = max(0, min(len(preprocessed_text), start_cluster))
        end = max(0, min(len(preprocessed_text), end_cluster))
        
        if start > end: # Should not happen if monotonic
             segment = ""
        else:
             segment = preprocessed_text[start:end]
        
        # Remove soft hyphens
        segment = segment.replace('\u00ad', '')
        
        # Remove existing newlines from the segment end, because we join with \r
        segment = segment.rstrip('\n\r')
        
        # Add hyphen if line ended with one
        if getattr(line, "ends_with_hyphen", False):
            segment += "-"

        segment = segment.strip()
        if not segment:
            continue

        final_parts.append(segment)

    return _sanitize_formatted_text("\r".join(final_parts))


def _estimate_font_size(poly: Any, text: str, dpi: float, shape_class: str = "speech") -> float:
    """
    Estimates font size based on target density.
    p = TargetDensity (configurable at top of file)
    Formula: FontSize = sqrt( (p * BubbleArea) / (0.5 * CharCount) )
    """
    if not text or not poly:
        return 12.0
        
    try:
        features = _formula_features(poly, text)
        char_count = int(features["chars_nonspace"])
        formula_estimate = _predict_font_size_from_old_work(shape_class, features, text)
        if formula_estimate:
            formula_size_pt, predicted_lines, formula_source = formula_estimate
            if math.isfinite(formula_size_pt) and formula_size_pt > 0:
                if os.environ.get("MHELPER_DEBUG_FORMULA_ESTIMATE") == "1":
                    print(
                        f"[FORMULA_ESTIMATE] class={shape_class} lines={predicted_lines} "
                        f"source={formula_source} size={formula_size_pt:.2f}pt",
                        flush=True,
                    )
                return max(6.0, min(160.0, formula_size_pt))

        area_px = poly.area
        if area_px <= 0:
            return 12.0

        if char_count == 0:
            return 12.0

        if shape_class in ("box", "frame", "rectangle", "square"):
            target_density = DENSITY_RECT
        elif shape_class in ("oval", "circle", "speech"):
            target_density = DENSITY_OVAL
        else:
            target_density = DENSITY_DEFAULT

        font_size_px = math.sqrt((target_density * area_px) / (0.5 * char_count))
        font_size_pt = font_size_px * (72.0 / dpi)
        font_size_pt *= _estimate_size_scale_for_text(shape_class, char_count)
        return max(6.0, min(120.0, font_size_pt))
    except Exception:
        return 24.0  # Fallback


def _estimate_font_size_from_area_only(poly: Any, text: str, dpi: float, shape_class: str = "speech") -> float:
    """Area-only ceiling used for mask-safe polygons on multiline layouts."""
    if not text or not poly:
        return 12.0

    try:
        features = _formula_features(poly, text)
        char_count = int(features["chars_nonspace"])
        area_px = float(poly.area)
        if area_px <= 0 or char_count <= 0:
            return 12.0

        if shape_class in ("box", "frame", "rectangle", "square"):
            target_density = DENSITY_RECT
        elif shape_class in ("oval", "circle", "speech", "thought", "radio", "screams"):
            target_density = DENSITY_OVAL
        else:
            target_density = DENSITY_DEFAULT

        font_size_px = math.sqrt((target_density * area_px) / (0.5 * char_count))
        font_size_pt = font_size_px * (72.0 / dpi)
        font_size_pt *= _estimate_size_scale_for_text(shape_class, char_count)
        return max(6.0, min(160.0, font_size_pt))
    except Exception:
        return 24.0


def _polygon_from_bubble_mask(data: Any) -> Optional[Any]:
    points = getattr(data, "text_safe_polygon", None)
    if not points or len(points) < 3:
        return None

    offset_x = float(getattr(data, "x", 0.0))
    offset_y = float(getattr(data, "y", 0.0))
    local_points = []
    for point in points:
        if not isinstance(point, (list, tuple)) or len(point) < 2:
            continue
        local_points.append((float(point[0]) - offset_x, float(point[1]) - offset_y))

    if len(local_points) < 3:
        return None

    try:
        from shapely.geometry import Polygon

        poly = Polygon(local_points)
        if poly.is_valid and not poly.is_empty and poly.area > 0:
            return poly
    except Exception:
        return None
    return None



def _fit_text_to_bubble(
    text: str,
    poly: Any,
    style: Any,
    font_path: str,
    dpi: float,
    min_font_size: float = 6.0,
    max_font_size: float = 120.0,
    shape_class: str = "speech",
    use_mask_area_ceiling: bool = False,
    estimation_poly: Any = None,
    document_size: Optional[Tuple[float, float]] = None,
) -> Tuple[float, int, bool, Any, str]:
    """
    Подбирает размер шрифта с приоритетом формы над размером.
    """
    source_text = _flatten_text_for_forming(text)
    estimate_source_poly = estimation_poly if estimation_poly is not None else poly
    estimated_size = _estimate_font_size(estimate_source_poly, source_text, dpi, shape_class)
    print(f"[FORM] Estimated Size: {estimated_size:.2f}pt (class={shape_class}) for text len {len(source_text)}", flush=True)

    preferred_line_count = _preferred_line_count_for_layout(estimate_source_poly, source_text, shape_class)
    if use_mask_area_ceiling and preferred_line_count is not None and preferred_line_count >= 3:
        mask_area_size = _estimate_font_size_from_area_only(poly, source_text, dpi, shape_class)
        max_font_size = min(max_font_size, max(min_font_size, mask_area_size))
        estimated_size = min(estimated_size, max_font_size)
        print(
            f"[FORM] Mask area ceiling: {max_font_size:.2f}pt (preferred_lines={preferred_line_count})",
            flush=True,
        )

    candidates = _collect_layout_candidates(
        text=source_text,
        poly=poly,
        style=style,
        font_path=font_path,
        dpi=dpi,
        shape_class=shape_class,
        preferred_line_count=preferred_line_count,
        estimated_size=estimated_size,
        min_font_size=min_font_size,
        max_font_size=max_font_size,
    )

    heuristic_best_candidate = None
    if candidates:
        heuristic_best_candidate = min(
            candidates,
            key=lambda item: (
                float(item["rank"][0]),
                float(item["rank"][1]),
                float(item["rank"][2]),
                -float(item["font_size"]),
            ),
        )

    best_candidate = _select_candidate_with_ml(shape_class, candidates)
    if best_candidate is None:
        best_candidate = heuristic_best_candidate
    elif heuristic_best_candidate is not None:
        ml_size = float(best_candidate["font_size"])
        heur_size = float(heuristic_best_candidate["font_size"])
        ml_rank = best_candidate["rank"]
        heur_rank = heuristic_best_candidate["rank"]
        if (
            ml_size <= 6.05
            and heur_size >= 8.0
            and float(heur_rank[0]) <= float(ml_rank[0]) + 1.0
        ):
            best_candidate = heuristic_best_candidate

    fallback_candidate = None
    if candidates:
        fallback_candidate = max(candidates, key=lambda item: float(item["font_size"]))

    if best_candidate:
        best_size = float(best_candidate["font_size"])
        best_lines = int(best_candidate["lines_count"])
        best_placed = best_candidate["placed_lines"]
        formatted_text = best_candidate["formatted_text"]
        if best_size <= 6.05 and candidates:
            rescue_candidates = [
                item for item in candidates
                if float(item["font_size"]) >= 8.0
                and float(item["rank"][0]) <= float(best_candidate["rank"][0]) + 1.0
            ]
            if rescue_candidates:
                best_candidate = min(
                    rescue_candidates,
                    key=lambda item: (
                        float(item["rank"][0]),
                        float(item["rank"][1]),
                        float(item["rank"][2]),
                        -float(item["font_size"]),
                    ),
                )
                best_size = float(best_candidate["font_size"])
                best_lines = int(best_candidate["lines_count"])
                best_placed = best_candidate["placed_lines"]
                formatted_text = best_candidate["formatted_text"]
        if _normalize_formula_class(shape_class) == "background":
            best_size, best_lines, best_placed, formatted_text = _maximize_background_size(
                text=source_text,
                poly=poly,
                style=style,
                font_path=font_path,
                dpi=dpi,
                min_font_size=min_font_size,
                max_font_size=max_font_size,
                shape_class=shape_class,
                base_size=best_size,
                target_lines=best_lines,
                base_placed_lines=best_placed,
                base_formatted_text=formatted_text,
            )
        best_size = _calibrate_high_ppi_font_size(
            shape_class=shape_class,
            font_size=best_size,
            poly=poly,
            formatted_text=formatted_text,
            dpi=dpi,
            min_font_size=min_font_size,
            max_font_size=max_font_size,
            document_size=document_size,
        )
        formatted_text = _sanitize_formatted_text(_normalize_short_word_breaks(formatted_text, shape_class))
        return best_size, best_lines, True, best_placed, formatted_text

    if fallback_candidate:
        best_size = float(fallback_candidate["font_size"])
        best_lines = int(fallback_candidate["lines_count"])
        best_placed = fallback_candidate["placed_lines"]
        formatted_text = _sanitize_formatted_text(fallback_candidate["formatted_text"])
        return best_size, best_lines, True, best_placed, formatted_text

    return 0.0, 0, False, None, source_text


def run_form_for_bubbles(
    bubbles: List[Any],
    preset_manager: Any,
    current_preset_name: str,
    dpi: float = 96.0,
    document_size: Optional[Tuple[float, float]] = None,
    exact_collision_service: Any = None,
) -> Tuple[int, List[str]]:
    """
    Формовка текста под все переданные баблы.
    Для каждого: форма по class_name (rectangle/square/oval/circle), полигон, шейпинг, layout.
    Возвращает (количество обработанных, список строк дебага).
    """
    from core.typesetting.bubble_shapes import (
        get_shape_for_class,
        build_polygon,
        polygon_to_shapely,
        SHAPE_NAMES,
    )
    from core.typesetting.shaper import AdvancedTextShaper
    from core.typesetting.layout import ShapeTypesetter

    lines_out: List[str] = []
    processed = 0

    def log(section: str, event: str, data: dict, level: str = "I"):
        _debug_log(section, event, data, level, lines_out)

    log("FORM_SERVICE", "START", {
        "bubbles_count": len(bubbles),
        "preset": current_preset_name,
        "dpi": dpi,
        "document_size": document_size,
    }, "I")

    if not bubbles:
        log("FORM_SERVICE", "SKIP", {"reason": "no_bubbles"}, "W")
        return 0, lines_out

    preset = preset_manager.get_preset(current_preset_name) if preset_manager else None
    if not preset:
        log("FORM_SERVICE", "SKIP", {"reason": "preset_not_found", "name": current_preset_name}, "W")
        return 0, lines_out

    for bubble in bubbles:
        # Поддержка BubbleItem (canvas) и BubbleData
        data = getattr(bubble, "bubble_data", bubble)
        bid = getattr(data, "id", None)
        class_name = getattr(data, "class_name", "") or "speech"
        raw_text = getattr(data, "text_content", "")
        raw_text_str = str(raw_text if raw_text is not None else "")
        text = _flatten_text_for_forming(raw_text_str)
        x = int(getattr(data, "x", 0))
        y = int(getattr(data, "y", 0))
        w = max(1, int(getattr(data, "w", 100)))
        h = max(1, int(getattr(data, "h", 100)))

        log("BUBBLE", "ENTER", {
            "id": bid,
            "class_name": class_name,
            "rect": (x, y, w, h),
            "text_len": len(text),
            "text_preview": (text[:50] + "…") if len(text) > 50 else text,
        }, "I")

        # 1) Форма по классу
        if raw_text_str.strip() != text:
            log("BUBBLE", "TEXT_NORMALIZED", {
                "id": bid,
                "raw_len": len(raw_text_str),
                "normalized_len": len(text),
            }, "D")

        shape_primary, shape_fallback = get_shape_for_class(class_name)
        
        # 1.5) Override with geometric detection if available
        detected_shape = getattr(data, "detected_shape", None)
        if detected_shape:
             shape_primary = detected_shape
             log("SHAPE", "DETECTED_OVERRIDE", {"shape": detected_shape}, "I")
             
        shape_used = shape_primary
        log("SHAPE", "CLASS_MAP", {
            "class_name": class_name,
            "primary": shape_primary,
            "fallback": shape_fallback,
            "primary_ru": SHAPE_NAMES.get(shape_primary, shape_primary),
            "detected": detected_shape,
        }, "I")

        # 2) Полигон в локальных координатах бабла (0,0,w,h)
        poly = _polygon_from_bubble_mask(data)
        if poly is not None:
            points = list(poly.exterior.coords)[:-1]
            log("POLYGON", "MASK_OVERRIDE", {"id": bid, "vertices": len(points)}, "I")
            estimate_points = build_polygon(0.0, 0.0, float(w), float(h), shape_used)
            estimation_poly = polygon_to_shapely(estimate_points)
        else:
            points = build_polygon(0.0, 0.0, float(w), float(h), shape_used)
            poly = polygon_to_shapely(points)
            estimation_poly = poly
        if poly is None:
            log("BUBBLE", "SKIP", {"id": bid, "reason": "shapely_not_available"}, "W")
            continue
        log("POLYGON", "BUILT", {
            "id": bid,
            "shape": shape_used,
            "vertices": len(points),
            "bounds": poly.bounds if hasattr(poly, "bounds") else None,
        }, "I")

        # 3) Стиль из пресета
        style = preset.get_style_merged(class_name)
        font_name = getattr(style, "font_name", "ArialMT") or "ArialMT"
        font_path = _resolve_font_path(font_name)
        if not font_path:
            log("BUBBLE", "SKIP", {
                "id": bid,
                "reason": "font_path_not_found",
                "font_name": font_name,
            }, "W")
            continue

        log("STYLE", "RESOLVED", {
            "id": bid,
            "font_name": font_name,
            "font_path": font_path,
            "preset_font_size": getattr(style, "font_size", None),
        }, "I")

        # 4) Пустой текст — пропускаем с успехом
        if not text.strip():
            log("BUBBLE", "EMPTY_TEXT", {"id": bid}, "I")
            data.form_success = True
            data.form_shape = shape_used
            processed += 1
            continue

        # 5) Автоподбор размера шрифта и layout
        preset_size = float(getattr(style, "font_size", 24) or 24)
        max_size = _max_font_size_for_bubble(class_name, w, h, preset_size)
        
        try:
            use_mask_area_ceiling = poly is not None and getattr(data, "text_safe_polygon", None) is not None
            fit_kwargs = {
                "text": text,
                "poly": poly,
                "style": style,
                "font_path": font_path,
                "dpi": dpi,
                "min_font_size": 6.0,
                "max_font_size": max_size,
                "shape_class": class_name,
                "use_mask_area_ceiling": use_mask_area_ceiling,
                "estimation_poly": estimation_poly,
            }
            if document_size is not None:
                fit_kwargs["document_size"] = document_size
            computed_size, lines_count, success, placed_lines, formatted_text = _fit_text_to_bubble(**fit_kwargs)
        except Exception as e:
            log("BUBBLE", "SKIP", {"id": bid, "reason": "fit_failed", "error": str(e)}, "E")
            data.form_success = False
            continue

        # 6) Сохраняем результаты формовки в bubble
        if not success or not placed_lines or computed_size <= 0:
            data.computed_font_size = None
            data.form_shape = shape_used
            data.form_lines_count = 0
            data.form_success = False
            data.auto_centered_coords = None
            if hasattr(data, "_placed_lines"):
                data._placed_lines = None
            log("FIT_RESULT", "FAILED", {
                "id": bid,
                "preset_size": preset_size,
                "computed_size": computed_size,
                "shape": shape_used,
            }, "W")
            continue

        data.computed_font_size = _discrete_font_size_pt(computed_size, 6.0, max_size)
        data.form_shape = shape_used
        data.form_lines_count = lines_count
        data.form_success = success
        
        # Cache placed_lines + font metrics for reuse by calculate_auto_centering
        if placed_lines:
            data._placed_lines = placed_lines
            # Re-compute per-atom tight metrics for this final size for centering use
            try:
                typeset_st = _text_style_to_typeset(style, font_path, computed_size)
                sh = AdvancedTextShaper(font_path, typeset_st, dpi=dpi)
                _, _, a_px, d_px = sh.shape_to_atoms(text, calc_tight_bounds=True)
                data._layout_asc_px = a_px
                data._layout_desc_px = d_px
                # Get metric ascender/descender
                m_asc, m_desc = sh.get_font_metrics()
                data._layout_metric_asc_px = m_asc
            except Exception:
                data._layout_asc_px = 0.0
                data._layout_desc_px = 0.0
                data._layout_metric_asc_px = 0.0
        
        # Обновляем текст с учетом переносов строк и препроцессинга (caps и т.д.)
        if formatted_text:
            data.text_content = formatted_text
            log("FIT_RESULT", "TEXT_UPDATE", {"id": bid, "new_text": formatted_text}, "D")

        # Exact masks are an additional post-layout gate.  They never replace
        # shaping for an unknown run: such a run is queued offline and retains
        # the existing deterministic layout until promoted.
        if exact_collision_service is not None and document_size is not None:
            try:
                from application.services.export_psd_folder_service import ExportPSDFolderService
                page = SimpleNamespace(original_width=int(document_size[0]), original_height=int(document_size[1]))
                spec = ExportPSDFolderService._build_exact_collision_spec(data, style, dpi, page)
                collision = exact_collision_service.route_and_validate_safe_polygon(
                    spec,
                    list(poly.exterior.coords),
                    origin_x=float(getattr(data, "x", 0.0)),
                    origin_y=float(getattr(data, "y", 0.0)),
                )
                if collision.get("action") == "use_exact_text_mask" and not collision.get("validated"):
                    data.form_success = False
                    data.auto_centered_coords = None
                    log("EXACT_COLLISION", "OUTSIDE_SAFE_MASK", {"id": bid, "outside_pixels": collision.get("outside_pixels", 0)}, "W")
                    continue
                log("EXACT_COLLISION", "ROUTE", {"id": bid, "action": collision.get("action"), "validated": collision.get("validated")}, "D")
            except Exception as error:
                # A promoted profile must never be silently accepted when its
                # validation path is unavailable or malformed.  Unknown runs
                # are routed normally above; this branch is a true failure of
                # a supposedly exact validation.
                data.form_success = False
                data.auto_centered_coords = None
                log("EXACT_COLLISION", "UNAVAILABLE", {"id": bid, "error": type(error).__name__}, "W")
                continue

        log("FIT_RESULT", "COMPUTED", {
            "id": bid,
            "preset_size": preset_size,
            "computed_size": round(computed_size, 1),
            "lines_count": lines_count,
            "success": success,
            "shape": shape_used,
        }, "I")

        if placed_lines:
            for li, pl in enumerate(placed_lines):
                log("LAYOUT", "LINE", {
                    "id": bid,
                    "line_index": li,
                    "baseline_y": round(pl.baseline_y, 2),
                    "start_x": round(pl.start_x, 2),
                    "line_width_px": round(pl.line_width_px, 2),
                    "atoms_in_line": len(pl.atoms),
                }, "D")

        processed += 1

    log("FORM_SERVICE", "DONE", {"processed": processed, "total": len(bubbles)}, "I")
    return processed, lines_out


def calculate_auto_centering(
    bubbles: List[Any],
    preset_manager: Any,
    current_preset_name: str,
    dpi: float = 96.0,
) -> int:
    """
    Calculates collision-based centering coordinates.
    Emulates Photoshop "Alt-drag borders to text boundaries" — tight text bbox.
    Uses cached placed_lines from run_form_for_bubbles to avoid re-running layout.
    Updates bubble.auto_centered_coords with tight VERTICAL bounds only (y, h).
    Horizontal bounds (x, w) are NOT changed — they stay at the original bubble rect.
    """
    from core.typesetting.bubble_shapes import get_shape_for_class, build_polygon, polygon_to_shapely
    from core.typesetting.shaper import AdvancedTextShaper
    from core.typesetting.layout import ShapeTypesetter

    processed = 0
    preset = preset_manager.get_preset(current_preset_name) if preset_manager else None

    for bubble in bubbles:
        data = getattr(bubble, "bubble_data", bubble)
        if not data:
            continue

        centering_strategy = centering_strategy_for_class(
            getattr(data, "class_name", "speech"),
            getattr(data, "text_content", ""),
        )
        if centering_strategy == "none":
            data.auto_centered_coords = None
            continue

        font_size = getattr(data, 'computed_font_size', None)
        text = getattr(data, 'text_content', None)
        if not font_size or not text:
            continue

        poly = _polygon_from_bubble_mask(data)

        # --- Try to reuse cached placed_lines from run_form_for_bubbles ---
        placed_lines = getattr(data, '_placed_lines', None)
        asc_px = getattr(data, '_layout_asc_px', 0.0)
        desc_px = getattr(data, '_layout_desc_px', 0.0)

        if not placed_lines:
            # Fallback: re-run layout (if center_text called without form_text first)
            class_name = getattr(data, 'class_name', 'speech')
            style = preset.get_style_merged(class_name) if preset else None
            font_name = getattr(style, 'font_name', 'ArialMT') if style else 'ArialMT'
            font_path = _resolve_font_path(font_name)
            if not font_path:
                continue

            shape_primary, _ = get_shape_for_class(class_name)
            detected_shape = getattr(data, 'detected_shape', None)
            if detected_shape:
                shape_primary = detected_shape

            w = max(1, getattr(data, 'w', 100))
            h = max(1, getattr(data, 'h', 100))
            if poly is None:
                points = build_polygon(0.0, 0.0, float(w), float(h), shape_primary)
                poly = polygon_to_shapely(points)
            if not poly:
                continue

            typeset_style = _text_style_to_typeset(style, font_path, font_size)
            shaper = AdvancedTextShaper(font_path, typeset_style, dpi=dpi)
            atoms, preprocessed, asc_px, desc_px = shaper.shape_to_atoms(text, calc_tight_bounds=True)

            em_px = font_size * (dpi / 72.0)
            leading_px = typeset_style.effective_leading_px(em_px)
            min_width = em_px * 3.0
            start_y = _get_usable_start_y(poly, leading_px, min_width)
            start_baseline_y = start_y + (asc_px if asc_px > 0 else leading_px * 0.8)

            h_atoms, _, _, _ = shaper.shape_to_atoms("-", calc_tight_bounds=False)
            hyphen_width_px = sum(a.advance_px for a in h_atoms) if h_atoms else 0.0

            typesetter = ShapeTypesetter(poly, typeset_style, dpi=dpi, hyphen_width_px=hyphen_width_px)
            layout_profile = _layout_profile_for_shape(class_name)
            preferred_line_count = _preferred_line_count_for_layout(poly, text, class_name)
            use_proportional = layout_profile is not None
            if use_proportional:
                max_char_width = 0.0
                for a in atoms:
                    if not a.is_space:
                        max_char_width = max(max_char_width, a.advance_px)
                placed_lines = typesetter.layout_proportional(
                    atoms,
                    preprocessed,
                    start_baseline_y=start_baseline_y,
                    justify=typeset_style.justification,
                    max_char_width=max_char_width,
                    profile=layout_profile or "oval",
                    preferred_line_count=preferred_line_count,
                )
            else:
                placed_lines = typesetter.layout(
                    atoms,
                    preprocessed,
                    start_baseline_y=start_baseline_y,
                    justify=typeset_style.justification
                )

        if not placed_lines:
            continue

        # --- TIGHT VERTICAL BOUNDS (per-atom metrics for first/last lines) ---
        first_line = placed_lines[0]
        last_line = placed_lines[-1]

        # Top line: tallest ascender among its non-space atoms
        top_asc = asc_px  # fallback to global
        if first_line.atoms:
            local_max = -1e9
            found = False
            for a in first_line.atoms:
                if not a.is_space and a.vertical_extents:
                    a_asc, _ = a.vertical_extents
                    if a_asc > local_max:
                        local_max = a_asc
                        found = True
            if found:
                top_asc = local_max

        # Bottom line: deepest descender among its non-space atoms
        bot_desc = desc_px  # fallback to global
        if last_line.atoms:
            local_min = 1e9
            found = False
            for a in last_line.atoms:
                if not a.is_space and a.vertical_extents:
                    _, a_desc = a.vertical_extents
                    if a_desc < local_min:
                        local_min = a_desc
                        found = True
            if found:
                bot_desc = local_min

        # Visual top = first baseline - ascender (positive, goes UP)
        # Visual bottom = last baseline - descender (descender is negative, so -neg goes DOWN)
        visual_top = first_line.baseline_y - top_asc
        visual_bottom = last_line.baseline_y - bot_desc
        
        # Safety: ensure visual_bottom > visual_top
        if visual_bottom <= visual_top:
            em_px_f = font_size * (dpi / 72.0)
            visual_top = first_line.baseline_y - em_px_f * 0.8
            visual_bottom = last_line.baseline_y + em_px_f * 0.2

        visual_height = visual_bottom - visual_top

        # --- VERTICAL ONLY: apply padding ---
        padding = AUTO_CENTER_PADDING
        
        # Calculate Offset: The difference between Tight Ascender (Ink) and Metric Ascender (Layout).
        # Photoshop positions the first line based on Metric Ascender.
        # InkTop = BoxY - offset.
        # We want InkTop = visual_top (exact alignment).
        # BoxY = visual_top + offset.
        # Note: This means the Box Top Handle will be 'offset' lower than the Ink Top.
        # If offset > padding, the text will visually overflow the box top.
        # This is the only way to get correct text positioning without baseline shift.
        
        # Get metric ascender (with fallback to tight if missing/zero)
        metric_asc_px = data._layout_metric_asc_px if hasattr(data, '_layout_metric_asc_px') and data._layout_metric_asc_px > 0 else top_asc
        
        offset = top_asc - metric_asc_px
        
        final_y_local = visual_top + offset
        
        # We want BoxBottom = visual_bottom (tight fit).
        # BoxBottom = BoxY + final_h
        # visual_bottom = (visual_top + offset) + final_h
        # final_h = (visual_bottom - visual_top) - offset
        # final_h = visual_height - offset
        
        # NOTE: Original code added + padding. User reported "Empty space" at bottom.
        # So we remove padding to clamp the box to the text bottom.
        final_h = visual_height - offset
        
        if final_h < 10:
            final_h = 10
            
        # --- EXPLICIT VERTICAL CENTERING ---
        # Scream masks are optically asymmetric, so center those against mask
        # mass. Background-like classes were skipped before this point.
        if centering_strategy == "mask_center":
            optical_center_local = _optical_center_y_from_polygon(poly, data.h / 2.0)
            vertical_padding = optical_center_local - (visual_height / 2.0)
        else:
            vertical_padding = (data.h - visual_height) / 2.0
        vertical_padding = max(0.0, min(vertical_padding, max(0.0, data.h - visual_height)))
        final_y_local = vertical_padding + offset

        # Convert to global Y coordinate
        final_y = data.y + final_y_local

        # Store ONLY y and h — horizontal bounds stay at original bubble rect
        if centering_strategy == "mask_center":
            data.auto_centered_coords = {
                'mode': 'mask_center',
                'y': int(round(final_y)),
                'h': int(round(data.h)),
            }
        elif centering_strategy == "detection_center":
            data.auto_centered_coords = {
                'mode': 'detection_center',
                'y': int(round(final_y)),
                'h': int(round(data.h)),
            }
        else:
            data.auto_centered_coords = {
                'y': int(round(final_y)),
                'h': int(round(final_h)),
            }

        print(f"[CENTER] Bubble {getattr(data, 'id', '?')}: "
              f"visual_top={visual_top:.1f} visual_bot={visual_bottom:.1f} "
              f"top_asc={top_asc:.1f} bot_desc={bot_desc:.1f} "
              f"vh={visual_height:.1f} "
              f"coords={data.auto_centered_coords}")
        processed += 1

    return processed
