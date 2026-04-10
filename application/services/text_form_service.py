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
from typing import List, Optional, Any, Tuple, Dict
from shapely.geometry import LineString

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

_WORD_RE = re.compile(r"[^\W\d_]+(?:-[^\W\d_]+)*", flags=re.UNICODE)

_LINE_COUNT_MODELS: Dict[str, Dict[str, Any]] = {
    "background": {"scale": 0.144388, "coefficients": {"bubble_width": 0.0960, "bubble_height": 0.2338, "chars_nonspace": 0.1898, "words_count": 0.1368}},
    "screams": {"scale": 0.678495, "coefficients": {"bubble_width": -0.0805, "bubble_height": 0.0882, "chars_nonspace": 0.2459, "words_count": 0.3517}},
    "speech": {"scale": 1.079098, "coefficients": {"bubble_width": -0.2555, "bubble_height": 0.1545, "chars_nonspace": 0.3248, "words_count": 0.3448}},
    "speech_background": {"scale": 0.746689, "coefficients": {"bubble_width": -0.1369, "bubble_height": 0.1688, "chars_nonspace": 0.2060}},
    "square": {"scale": 2.380611, "coefficients": {"bubble_width": -0.4931, "bubble_height": 0.1224, "chars_nonspace": 0.5823, "words_count": 0.1343}},
    "system": {"scale": 0.962685, "coefficients": {"bubble_width": -0.3831, "bubble_height": 0.3133, "chars_nonspace": 0.3848, "words_count": 0.0933}},
    "thought": {"scale": 0.266123, "coefficients": {"bubble_width": -0.0324, "bubble_height": 0.1458, "chars_nonspace": 0.3962, "words_count": 0.2869}},
}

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


def _layout_profile_for_shape(shape_class: str) -> Optional[str]:
    cls = (shape_class or "").strip().lower()
    if cls in ("speech", "oval", "circle", "radio", "thought"):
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
    return _predict_line_count(cls, features)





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
        
        final_parts.append(segment)
        
    return "\r".join(final_parts)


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



def _fit_text_to_bubble(
    text: str,
    poly: Any,
    style: Any,
    font_path: str,
    dpi: float,
    min_font_size: float = 6.0,
    max_font_size: float = 120.0,
    shape_class: str = "speech",
) -> Tuple[float, int, bool, Any, str]:
    """
    Подбирает размер шрифта бинарным поиском.
    """
    # 1. Estimate optimal size based on density
    estimated_size = _estimate_font_size(poly, text, dpi, shape_class)
    print(f"[FORM] Estimated Size: {estimated_size:.2f}pt (class={shape_class}) for text len {len(text)}", flush=True)

    # 2. Try the estimated size first
    current_size = estimated_size
    
    # Cap by max_font_size
    if current_size > max_font_size:
        current_size = max_font_size
    if current_size < min_font_size:
        current_size = min_font_size
    
    # Пробуем текущий размер
    success, lines_count, placed_lines, preprocessed = _try_layout_at_size(
        text, poly, style, font_path, current_size, dpi, shape_class
    )
    
    if success:
        # If it fits great! 
        # But if density is too low (text very small), maybe we should try larger?
        # Since estimated_size targets 0.30 density, it should be good.
        formatted_text = _reconstruct_text(placed_lines, preprocessed)
        return current_size, lines_count, True, placed_lines, formatted_text
    
    # 3. If estimated didn't fit, Binary Search DOWNWARDS
    # We know estimated_size is too big.
    low = min_font_size
    high = current_size # estimated_size which failed
    best_size = 0.0
    best_lines = 0
    best_placed = None
    best_preprocessed = text
    
    for _ in range(10):  # Максимум 10 итераций
        mid = (low + high) / 2
        success, lines_count, placed_lines, preprocessed = _try_layout_at_size(
            text, poly, style, font_path, mid, dpi, shape_class
        )
        
        if success:
            best_size = mid
            best_lines = lines_count
            best_placed = placed_lines
            best_preprocessed = preprocessed
            low = mid  # Пробуем увеличить
        else:
            high = mid  # Уменьшаем
        
        if high - low < 0.5:  # Достаточная точность
            break
            
    # Возвращаем лучший найденный результат
    if best_placed is None:
        return 0.0, 0, False, None, text

    formatted_text = _reconstruct_text(best_placed, best_preprocessed)
    return best_size, best_lines, True, best_placed, formatted_text


def run_form_for_bubbles(
    bubbles: List[Any],
    preset_manager: Any,
    current_preset_name: str,
    dpi: float = 96.0,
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
        text = str(raw_text if raw_text is not None else "").strip()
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
        points = build_polygon(0.0, 0.0, float(w), float(h), shape_used)
        poly = polygon_to_shapely(points)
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
            computed_size, lines_count, success, placed_lines, formatted_text = _fit_text_to_bubble(
                text=text,
                poly=poly,
                style=style,
                font_path=font_path,
                dpi=dpi,
                min_font_size=6.0,
                max_font_size=max_size,
                shape_class=class_name,
            )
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

        data.computed_font_size = round(computed_size, 1)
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

        font_size = getattr(data, 'computed_font_size', None)
        text = getattr(data, 'text_content', None)
        if not font_size or not text:
            continue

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
        # Ignore layout position (which might be top-aligned) and force geometric centering.
        # We want the text block (height=visual_height) to be in the middle of bubble (height=data.h).
        # vertical_padding = (BubbleH - TextH) / 2
        # TextTop (relative to bubble) = vertical_padding.
        # InkTop = BoxY - offset.
        # BoxY = InkTop + offset = vertical_padding + offset.
        
        vertical_padding = (data.h - visual_height) / 2.0
        final_y_local = vertical_padding + offset

        # Convert to global Y coordinate
        final_y = data.y + final_y_local

        # Store ONLY y and h — horizontal bounds stay at original bubble rect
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
