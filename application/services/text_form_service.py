# application/services/text_form_service.py
"""
Сервис формовки текста под баблы: форма по классу, шейпинг HarfBuzz, раскладка в полигоне.
Подробный дебаг в .cursor/debug.log и в возвращаемом списке строк.
"""
from __future__ import annotations

import os
import sys
import math
from typing import List, Optional, Any, Tuple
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
# Decrease to make text smaller, Increase to make text larger.
# Based on analysis of 3000+ bubbles: typical fill density is ~0.28 (28%)
DENSITY_OVAL = 0.25   # Slightly looser for perfect oval match
DENSITY_RECT = 0.40   # Tighter for box fills
DENSITY_DEFAULT = 0.25
SQUARE_ESTIMATE_MIN_CHARS = 36  # Prevent short square captions from inflating too aggressively

# Отступ при авто-центрировании (Collision Padding)
AUTO_CENTER_PADDING = 4.0

# Suppress verbose debug output when TYPESET_QUIET=1 (e.g. benchmarking)
_QUIET = os.environ.get("TYPESET_QUIET", "0") == "1"
def _qprint(*args, **kwargs):
    if not _QUIET:
        print(*args, **kwargs)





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
            # 5) VERTICAL FILL PENALTY (CRITICAL FOR ACCURACY)
            # Prefer layouts that fill 60-90% of the bubble height
            # This helps match the reference which avoids tiny font/1-line clusters
            # in large bubbles.
            # We don't have the bubble height here, but we can penalize very low line counts
            # relative to the text length.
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
) -> Tuple[bool, int, int, Any, str]:
    """
    Попытка разместить текст с заданным размером шрифта.
    Возвращает (success, tier, lines_count, placed_lines, preprocessed_text).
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
        
        # Use proportional layout for oval/circle shapes AND box/screams (for balanced blocky text)
        proportional_shapes = (
            "oval", "circle", "speech", "thought",
            "screams", "box", "square", "rectangle", "system",
            "background", "speech_background"
        )
        use_proportional = shape_class in proportional_shapes
        
        # Determine strict profile
        if shape_class in ("background", "speech_background", "system"):
            profile = "background"
        elif shape_class in ("screams", "box", "square", "rectangle"):
            profile = "box"
        else:
            profile = "oval"
            
        _qprint(f"DEBUG: Bubble class='{shape_class}' proportional={use_proportional} profile='{profile}' poly_bounds={poly.bounds}")
        
        if use_proportional:
            # Calculate widest character for margin rule
            # UPDATE: User requested "minimum 1 symbol of this font (average size)".
            # Using actual characters can resolve to tiny margins if text is just "..." or "i".
            # Usage of em_px (nominal font size) is robust and represents "1 font size space".
            # margin_px = em_px  <-- This ensures 1 em margin.
            
            # max_char_width = 0.0
            # for a in atoms:
            #     if not a.is_space:
            #         max_char_width = max(max_char_width, a.advance_px)
            
            # Use shape-specific margin
            if shape_class in ("background", "speech_background", "system"):
                # No margin for background/system fills
                margin_px = 0.0
            elif shape_class == "square":
                # Square captions want a safer inner box than generic rectangles.
                # This nudges borderline 2-line cases toward calmer breaks and smaller sizes.
                # Estimate width from poly bounds
                minx, miny, maxx, maxy = poly.bounds
                width = maxx - minx
                margin_px = width * 0.14
            else:
                 # Standard 1 em margin
                 margin_px = em_px
            
            # Adjust density targets based on shape class
            # Lower values = more "roundy" / sparse text (diamond-like)
            # Higher values = more "boxy" / dense text (fills corners)
            if profile in ("box", "background"):
                # Rectangular/Square needs high density to fill corners
                density_target = 0.55
            else:
                # Oval/Diamond: 0.45 is a good balance for modern manga
                density_target = 0.45
            
            placed_lines = typesetter.layout_proportional(
                atoms,
                preprocessed,
                start_baseline_y=start_baseline_y,
                justify=typeset_style.justification,
                max_char_width=margin_px,
                profile=profile,
            )

            # If box/square profile failed to produce any shaped result, fall back
            # to the oval (speech) profile — softer shape requirements, usually finds a candidate.
            if not placed_lines and profile == "box":
                _qprint(f"[LAYOUT_DEBUG] Box profile returned [], retrying with oval profile", flush=True)
                placed_lines = typesetter.layout_proportional(
                    atoms,
                    preprocessed,
                    start_baseline_y=start_baseline_y,
                    justify=typeset_style.justification,
                    max_char_width=margin_px,
                    profile="oval",
                )

            # Terminal fallback removed: to enforce strict monotonicity rules ("не допускается делать иначе"), 
            # we rely entirely on `layout_proportional`. 
            # If proportional layout produces nothing, it means the font size is too large or no monotonic shape
            # could be formed. The binary search will naturally reduce the font size until a monotonic shape fits.
            if not placed_lines:
                _qprint(f"[LAYOUT_DEBUG] Proportional layout empty — relying on binary search downscaling to fix.", flush=True)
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
        
        # Считаем успехом ТОЛЬКО если разместили 100% символов.
        # Allowing partial placement (e.g. 90%) was a critical bug leading to line-count mismatch.
        success = (total_atoms_placed >= total_atoms)
        
        # Debug logging
        _qprint(f"[LAYOUT_DEBUG] size={font_size:.1f}pt atoms={total_atoms} placed={total_atoms_placed} lines={len(placed_lines)} success={success}", flush=True)
        
        # Определяем tier (уже присвоен первой строке в layout.py)
        tier = 3 # default fallback
        
        if success and placed_lines:
            tier = getattr(placed_lines[0], '_shape_tier', 3)
            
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
            # Or the layout_proportional returned a fallback that already overflowed.
            has_overflow = False
            for pl in placed_lines:
                seg = _slice_polygon_at_y(poly, pl.baseline_y)
                if seg:
                    avail_w = seg[1] - seg[0]
                    if pl.line_width_px > avail_w * 1.05:  # 5% tolerance
                        has_overflow = True
                        _qprint(f"[LAYOUT_DEBUG] OVERFLOW: line_w={pl.line_width_px:.1f} > avail={avail_w:.1f}")
                        break
            
            if has_overflow and use_proportional:
                # Retry layout with corrected start_y so algorithm sees actual widths
                corrected_start_y = start_baseline_y + offset_y
                _qprint(f"[LAYOUT_DEBUG] Attempting retry due to overflow at new Y offset.")
                placed_lines_retry = typesetter.layout_proportional(
                    atoms,
                    preprocessed,
                    start_baseline_y=corrected_start_y,
                    justify=typeset_style.justification,
                    max_char_width=margin_px,
                    profile=profile,
                )
                
                if placed_lines_retry:
                    placed_lines = placed_lines_retry
                    offset_y = 0  # Prevent double vertical offset
                    
                    # RE-CHECK overflow after retry!
                    has_overflow = False
                    for pl in placed_lines:
                        seg = _slice_polygon_at_y(poly, pl.baseline_y)
                        if seg:
                            avail_w = seg[1] - seg[0]
                            if pl.line_width_px > avail_w * 1.05:
                                has_overflow = True
                                break
            
            if has_overflow:
                success = False
        
        return success, tier, len(placed_lines), placed_lines, preprocessed
        
    except Exception as e:
        _qprint(f"[LAYOUT_DEBUG] ERROR at size={font_size:.1f}pt: {e}", flush=True)
        import traceback
        traceback.print_exc()
        return False, 4, 0, None, text


def _reconstruct_text(placed_lines, preprocessed_text: str) -> str:
    """
    Reconstructs text from placed lines by joining atoms directly.
    This is much more robust than index-based slicing.
    """
    if not placed_lines:
        return preprocessed_text

    final_parts = []
    # Sort by Y to ensure top-to-bottom reading
    sorted_lines = sorted(placed_lines, key=lambda l: l.baseline_y)
    
    for line in sorted_lines:
        if not line.atoms:
            continue
            
        line_text = ""
        for atom in line.atoms:
            start = atom.start_idx
            end = atom.end_idx
            line_text += preprocessed_text[start:end]
            
        # Add hyphen if line ended with one
        if getattr(line, "ends_with_hyphen", False):
            line_text = line_text.rstrip() + "-"
            
        final_parts.append(line_text.strip())
        
    return "\n".join(final_parts)


def _estimate_font_size(poly: Any, text: str, dpi: float, shape_class: str = "speech") -> float:
    """
    Estimates font size based on target density.
    ORIGINAL formula: FontSize = sqrt( (density * BubbleArea) / (0.5 * CharCount) )
    where density = DENSITY_OVAL (0.25) or DENSITY_RECT (0.40).
    """
    if not text or not poly:
        return 12.0
        
    try:
        area_px = poly.area
        if area_px <= 0:
            return 12.0
            
        char_count = len(text)
        if char_count == 0:
             return 12.0

        import re
        is_punctuation_only = bool(re.match(r'^[!?.,\s]+$', text))
        
        if is_punctuation_only:
             # Super-boost for "!!!", "?!", "..." etc.
             divisor = 1.0 * char_count + 2.0
        else:
            # ORIGINAL density formula: divisor = 0.5 * N / density
            if shape_class in ("box", "frame", "rectangle", "square"):
                density = DENSITY_RECT  # 0.40 — rectangles fill space more efficiently
                if shape_class == "square":
                    char_count = max(char_count, SQUARE_ESTIMATE_MIN_CHARS)
            else:
                density = DENSITY_OVAL  # 0.25 — oval/speech bubbles
            divisor = 0.5 * char_count / density

        # For background/speech_background/system, fill the space.
        if shape_class in ("background", "speech_background", "system"):
             return 500.0
        
        font_size_px = math.sqrt( area_px / divisor )
        
        # Convert px to pt
        font_size_pt = font_size_px * (72.0 / dpi)
        
        # Clamp reasonable values
        return max(6.0, min(350.0, font_size_pt))
    except Exception:
        return 24.0  # Fallback



def _fit_text_to_bubble(
    text: str,
    poly: Any,
    style: Any,
    font_path: str,
    dpi: float,
    min_font_size: float = 6.0,
    max_font_size: float = 350.0,
    shape_class: str = "speech",
) -> Tuple[float, int, bool, Any, str]:
    """
    Подбирает размер шрифта бинарным поиском.
    Использует Tier систему (1/2/3) для гарантированного приоритета формы над размером текста.
    """
    # 0. SCALE POLYGON TO TARGET DPI
    # Internally everything in typesetter (font, leading) uses dpi-pixels.
    # We must scale the poly (which is 72-dpi) to match.
    from shapely.affinity import scale as shapely_scale
    scale_factor = dpi / 72.0
    poly_dpi = shapely_scale(poly, xfact=scale_factor, yfact=scale_factor, origin=(0, 0))
    
    # 1. Estimate optimal size based on density
    # Passing the scaled poly to estimate ensures density logic is consistent
    estimated_size = _estimate_font_size(poly_dpi, text, dpi, shape_class)

    # Dictionary to track best results for each shape Tier
    best_by_tier = {
        1: {"size": 0.0, "lines": 0, "placed": None, "text": text, "score": float("inf")},
        2: {"size": 0.0, "lines": 0, "placed": None, "text": text, "score": float("inf")},
        3: {"size": 0.0, "lines": 0, "placed": None, "text": text, "score": float("inf")},
    }

    if shape_class in ("background", "speech_background", "system"):
        selection_mode = "content_first"
    elif shape_class == "square":
        selection_mode = "square"
    elif shape_class in ("rectangle", "box", "screams"):
        selection_mode = "balanced"
    else:
        selection_mode = "shape_first"

    def test_size(size: float) -> Tuple[bool, int]:
        if size < min_font_size or size > max_font_size:
            return False, 4
            
        success, tier, lines_count, placed_lines, preprocessed = _try_layout_at_size(
            text, poly_dpi, style, font_path, size, dpi, shape_class
        )
        
        if success and tier in best_by_tier:
            shape_score = float("inf")
            if placed_lines:
                shape_score = float(getattr(placed_lines[0], "_shape_score", float("inf")))

            current = best_by_tier[tier]
            quality_margin = 2500.0
            size_margin = 1.0
            min_size_ratio_for_quality_win = 0.90

            if selection_mode == "content_first":
                quality_margin = 9000.0
                size_margin = 0.5
                min_size_ratio_for_quality_win = 0.78
            elif selection_mode == "square":
                quality_margin = 3200.0
                size_margin = 0.6
                min_size_ratio_for_quality_win = 0.80
            elif selection_mode == "balanced":
                quality_margin = 5000.0
                size_margin = 0.8
                min_size_ratio_for_quality_win = 0.84

            larger_and_close = (
                size > current["size"] + size_margin
                and shape_score <= current["score"] + quality_margin
            )
            much_cleaner_without_shrinking_too_much = (
                shape_score < current["score"] - quality_margin
                and (
                    current["size"] <= 0.0
                    or size >= current["size"] * min_size_ratio_for_quality_win
                )
            )
            should_replace = (
                current["placed"] is None
                or larger_and_close
                or much_cleaner_without_shrinking_too_much
                or (
                    abs(shape_score - current["score"]) <= quality_margin
                    and size > current["size"]
                )
            )

            if should_replace:
                best_by_tier[tier] = {
                    "size": size,
                    "lines": lines_count,
                    "placed": placed_lines,
                    "text": preprocessed,
                    "score": shape_score,
                }
        return success, tier

    # Seed search: probe min size only; estimated_size IS max_font_size (the ceiling).
    test_size(min_font_size)

    def find_max_size_for_tier(target_tier: int, low_bound: float, high_bound: float) -> bool:
        low = low_bound
        high = high_bound
        found_any = False
        
        for _ in range(12):  # Максимум 12 итераций (~0.03pt precision for 120-6 range)
            mid = (low + high) / 2
            success, tier = test_size(mid)
            
            # Update bounds based on success and required tier
            if success and tier <= target_tier:
                low = mid  # Пробуем увеличить размер
                found_any = True
            else:
                high = mid  # Уменьшаем размер
                
            if high - low < 0.5:
                break
                
        return found_any

    # TIERED SEARCH CASCADE
    # 1. Search for Max Font for Tier 1
    found_t1 = find_max_size_for_tier(1, min_font_size, max_font_size)
    
    # 2. If no Tier 1 found globally, fallback to Tier 2
    if not found_t1:
        found_t2 = find_max_size_for_tier(2, min_font_size, max_font_size)
        
        # 3. If no Tier 2 found globally, fallback to Tier 3 (just anything that fits)
        if not found_t2:
            find_max_size_for_tier(3, min_font_size, max_font_size)
            
    # RETURN ABSOLUTE BEST COMBINATION
    # Returns the lowest possible Tier with the highest possible font size (enforced by the tracking dict)
    for t in (1, 2, 3):
        res = best_by_tier[t]
        if res["placed"] is not None:
             _qprint(
                 f"[FORM] FINAL SELECTION: Tier {t} | Score {res['score']:.1f} | "
                 f"Size {res['size']:.1f}pt | Lines {res['lines']}",
                 flush=True
             )
             formatted_text = _reconstruct_text(res["placed"], res["text"])
             return res["size"], res["lines"], True, res["placed"], formatted_text
             
    # Если мы здесь, значит текст вообще не влез
    # Возвращаем fallback (минимум)
    return min_font_size, 0, False, None, text


def run_form_for_bubbles(
    bubbles: List[Any],
    preset_manager: Any,
    current_preset_name: str,
    dpi: float = 72.0,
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
        # Формула даёт ПОТОЛОК размера: бинарный поиск идёт только вниз от него.
        estimated_max = _estimate_font_size(poly, text, dpi, class_name)
        max_size = max(6.1, min(estimated_max, 350.0))
        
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
            
            # Request 5: fallback to speech if square fails
            if not success and class_name == "square":
                log("BUBBLE", "FALLBACK_SPEECH", {"id": bid}, "W")
                computed_size, lines_count, success, placed_lines, formatted_text = _fit_text_to_bubble(
                    text=text,
                    poly=poly,
                    style=style,
                    font_path=font_path,
                    dpi=dpi,
                    min_font_size=6.0,
                    max_font_size=max_size,
                    shape_class="speech",
                )
                
        except Exception as e:
            log("BUBBLE", "SKIP", {"id": bid, "reason": "fit_failed", "error": str(e)}, "E")
            data.form_success = False
            continue

        # 6) Сохраняем результаты формовки в bubble
        data.computed_font_size = round(computed_size, 1)
        data.form_shape = shape_used
        data.form_lines_count = lines_count
        data.form_success = success
        
        # Cache placed_lines + font metrics for reuse by calculate_auto_centering
        if placed_lines:
            data._placed_lines = placed_lines
            # Persist typography values needed by Photoshop export.
            # NOTE: line atoms produced by _fit_text_to_bubble already contain
            # tight per-glyph metrics (shape_to_atoms(calc_tight_bounds=True)).
            # Re-shaping here used to rely on a non-existent best_by_tier
            # variable, which silently dropped computed_leading and caused
            # Photoshop to fall back to autoLeading. That desynchronized line
            # spacing between Python layout and PS export, producing random
            # bottom gaps.
            try:
                typeset_st = _text_style_to_typeset(style, font_path, computed_size)
                sh = AdvancedTextShaper(font_path, typeset_st, dpi=dpi)

                atom_metrics = [
                    atom.metrics
                    for line in placed_lines
                    for atom in line.atoms
                    if getattr(atom, "metrics", None)
                ]
                if atom_metrics:
                    data._layout_asc_px = max(m[0] for m in atom_metrics)
                    data._layout_desc_px = min(m[1] for m in atom_metrics)
                else:
                    data._layout_asc_px = 0.0
                    data._layout_desc_px = 0.0

                # Get metric ascender/descender
                m_asc, m_desc = sh.get_font_metrics()
                data._layout_metric_asc_px = m_asc
                data._layout_metric_desc_px = m_desc
                
                # Calculate and store explicit leading (converted to pt for PS)
                em_px = computed_size * (dpi / 72.0)
                l_px = typeset_st.effective_leading_px(em_px)
                # Store as points (PS default unit)
                data.computed_leading = l_px * (72.0 / dpi)

                log("FORM_SERVICE", "METRICS_READY", {
                    "id": bid,
                    "tight_asc": round(data._layout_asc_px, 2),
                    "tight_desc": round(data._layout_desc_px, 2),
                    "metric_asc": round(m_asc, 2),
                    "metric_desc": round(m_desc, 2),
                    "computed_leading": round(data.computed_leading, 2),
                }, "D")
            except Exception as e:
                log("FORM_SERVICE", f"Error calculating metrics for {bid}: {e}", {}, "W")
                data._layout_asc_px = 0.0
                data._layout_desc_px = 0.0
                data._layout_metric_asc_px = 0.0
                data.computed_leading = None

        
        # Обновляем текст с учетом переносов строк и препроцессинга (caps и т.д.)
        if formatted_text:
            data.text_content = formatted_text
            log("FIT_RESULT", "TEXT_UPDATE", {"id": bid, "new_text": formatted_text}, "D")

        log("FIT_RESULT", "COMPUTED", {
            "id": bid,
            "ceiling_size": round(estimated_max, 1),
            "computed_size": round(computed_size, 1),
            "lines_count": lines_count,
            "success": success,
            "shape": shape_used,
        }, "I")

    # --- AUTO CENTERING (PHOTOSHOP COMPATIBLE) ---
        if success and placed_lines:
             _apply_metric_centering_to_bubble(data, placed_lines, computed_size, dpi, sh)
             log("AUTO_CENTER", "COMPUTED", {
                 "id": bid,
                 "coords": data.auto_centered_coords
             }, "I")

        processed += 1

    log("FORM_SERVICE", "DONE", {"processed": processed, "total": len(bubbles)}, "I")
    return processed, lines_out


def calculate_auto_centering(data: Any, placed_lines: Any = None, font_size: Any = None, dpi: float = 72.0, shaper: Any = None) -> int:
    """
    Dispatcher for auto-centering. Supports:
    1) Internal call (single bubble): calculate_auto_centering(data, placed_lines, size, dpi, shaper)
    2) UI call (list of bubbles): calculate_auto_centering(list_of_bubbles, preset_manager, preset_name, dpi)
    """
    if isinstance(data, list):
        # Case: List of bubbles (UI call)
        # data=bubbles, placed_lines=preset_manager, font_size=preset_name
        return _calculate_centering_for_list(data, placed_lines, font_size, dpi)
    
    # Case: Single bubble (Internal call)
    # data=single_bubble_data, placed_lines=placed_lines, font_size=size, dpi=dpi, shaper=shaper
    _apply_metric_centering_to_bubble(data, placed_lines, font_size, dpi, shaper)
    return 1


def _calculate_centering_for_list(bubbles: List[Any], preset_manager: Any, current_preset_name: str, dpi: float) -> int:
    """
    Manual centering triggered from UI. 
    Iterates over bubbles and applies the UNKILLABLE METRIC engine.
    """
    from core.typesetting.shaper import AdvancedTextShaper
    
    processed = 0
    preset = preset_manager.get_preset(current_preset_name) if preset_manager else None
    if not preset:
        return 0

    for bubble in bubbles:
        # Support both BubbleItem (canvas) and BubbleData
        b_data = getattr(bubble, "bubble_data", bubble)
        
        # We need placed_lines (calculated during 'Form') and the font size used.
        p_lines = getattr(b_data, "_placed_lines", None)
        c_size = getattr(b_data, "computed_font_size", 0.0)
        c_name = getattr(b_data, "class_name", "speech") or "speech"
        
        if not p_lines or c_size <= 0:
            # Bubble hasn't been 'formed' or has no text. Skip.
            continue
            
        # 1. Resolve style and font path
        style = preset.get_style_merged(c_name)
        f_name = getattr(style, "font_name", "ArialMT") or "ArialMT"
        f_path = _resolve_font_path(f_name)
        if not f_path: 
            continue
        
        try:
            # 2. Instantiate Shaper for metric extraction
            t_style = _text_style_to_typeset(style, f_path, c_size)
            sh = AdvancedTextShaper(f_path, t_style, dpi=dpi)
            
            # 3. Apply the metric-based centering logic
            _apply_metric_centering_to_bubble(b_data, p_lines, c_size, dpi, sh)
            processed += 1
        except Exception as e:
            _qprint(f"[UI_CENTER_ERROR] Bubble {getattr(b_data, 'id', '?')}: {e}")
            continue
            
    return processed


def _apply_metric_centering_to_bubble(data: Any, placed_lines: List[Any], font_size: float, dpi: float, shaper: Any):
    """
    Calculates precise Photoshop-compatible centering coordinates for a single bubble.
    Uses TIGHT VISUAL VOLUME logic with FORCED METRIC EXTRACTION.
    """
    if not placed_lines or not font_size:
        return

    if not placed_lines or not font_size:
        return

    # 1. Base Constants & Normalization Factor
    to_canvas = 72.0 / dpi
    
    # 2. Extract Lines and Baselines (DPI Pixels)
    first_line = placed_lines[0]
    last_line = placed_lines[-1]
    
    b_start_dpi = first_line.baseline_y
    b_end_dpi = last_line.baseline_y
    
    # 3. Calculate Visual Extents (DPI Pixels)
    # UNKILLABLE METRIC ENGINE: We use visual ink bounds (ascenders to descenders) 
    # to center the text block perfectly within the bubble.
    
    # Calculate Cap Height fallback if metrics missing
    cap_h_dpi = getattr(shaper, "cap_height_px", font_size * (dpi/72.0) * 0.72)
    if cap_h_dpi <= 0:
        cap_h_dpi = font_size * (dpi/72.0) * 0.72

    # Tallest ascender on first line
    if first_line.atoms:
        valid_metrics = [a.metrics[0] for a in first_line.atoms if a.metrics]
        if valid_metrics:
            asc_dpi = max(valid_metrics)
        else:
            # If mapping failed, use Cap Height if all caps, else standard ascender
            asc_dpi = cap_h_dpi
    else:
        asc_dpi = cap_h_dpi
        
    # Deepest descender on last line.
    # IMPORTANT: to mimic Photoshop's symmetric Alt-collapse we should only
    # keep *real* bottom ink. A synthetic descender floor creates the exact
    # symptom we see in production: the frame looks centered, but there is
    # persistent empty space below all-caps lines.
    em_px = font_size * (dpi / 72.0)
    desc_threshold_dpi = em_px * 0.10
    desc_dpi = 0.0
    if last_line.atoms:
        valid_desc = [abs(a.metrics[1]) for a in last_line.atoms if a.metrics]
        if valid_desc:
            real_desc_dpi = max(valid_desc)
            # Treat tiny descenders as noise. This keeps caps/punctuation from
            # reserving phantom bottom space while preserving true descenders
            # on lines containing glyphs like g/p/y/j/q.
            if real_desc_dpi >= desc_threshold_dpi:
                desc_dpi = real_desc_dpi

    # 4. Convert all to 72-DPI Points (Canvas Space)
    b_start_72 = b_start_dpi * to_canvas
    b_end_72 = b_end_dpi * to_canvas
    asc_72 = asc_dpi * to_canvas
    desc_72 = desc_dpi * to_canvas
    
    # Visual volume in 72-DPI
    visual_top_72 = b_start_72 - asc_72
    visual_bottom_72 = b_end_72 + desc_72
    visual_height_72 = visual_bottom_72 - visual_top_72
    
    # 5. Calculate Center-Shift (72-DPI)
    # Midpoints of text and bubble
    visual_mid_72 = (visual_top_72 + visual_bottom_72) / 2.0
    bubble_mid_72 = data.y + (data.h / 2.0)
    
    # Shift required to move visual center to bubble center
    v_shift_72 = bubble_mid_72 - visual_mid_72
    
    # 6. Final Outputs (Points)
    # The box height fits the visual content + padding
    final_h = visual_height_72 + 2.0
    # The box Y starts such that content is shifted and includes padding
    final_y = visual_top_72 + v_shift_72 - 1.0
    
    # The baseline fixed offset from the top of the box
    # Result should be exactly (VisualTop -> Baseline) + padding
    fixed_baseline_px = asc_72 + 1.0
    
    # Preservation of horizontal stability
    final_x = data.x
    final_w = data.w

    _qprint(
        f"[METRIC_CENTER_NORMALIZED] id={getattr(data, 'id', '?')} lines={len(placed_lines)} "
        f"v_h_72={visual_height_72:.2f} shift_72={v_shift_72:.2f} "
        f"final_y={final_y:.1f} final_h={final_h:.1f} fixed_bl={fixed_baseline_px:.1f}",
        flush=True
    )

    # 7. Store results in 72-DPI "Points"
    # ExportPSDFolderService will later multiply these by page.scale
    data.auto_centered_coords = {
        'x': int(round(final_x)),
        'y': int(round(final_y)),
        'w': int(round(final_w)),
        'h': int(round(final_h)),
        'fixed_baseline_px': fixed_baseline_px,
        'computed_leading': getattr(data, 'computed_leading', None)
    }
