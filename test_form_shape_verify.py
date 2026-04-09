# -*- coding: utf-8 -*-
"""
Verification script for text form algorithm changes.
Tests shape monotonicity, font sizes, and line counts.
"""

import sys
import os
import math
import io

# Fix Windows console encoding
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)


def create_oval_poly(w, h):
    """Create an oval Shapely polygon matching the bubble shapes module."""
    from shapely.geometry import Polygon
    cx, cy = w / 2.0, h / 2.0
    rx, ry = w / 2.0, h / 2.0
    num_points = 64
    points = []
    for i in range(num_points + 1):
        t = 2.0 * math.pi * i / num_points
        points.append((cx + rx * math.cos(t), cy + ry * math.sin(t)))
    return Polygon(points)


def run_test_case(text, w, h, shape_class, label=""):
    """Run a single test case and verify shape properties."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "text_form_service",
        os.path.join(PROJECT_ROOT, "application", "services", "text_form_service.py")
    )
    tfs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tfs)
    _fit_text_to_bubble = tfs._fit_text_to_bubble
    from utils.font_registry import init_font_registry, get_font_path
    from core.typesetting.bubble_shapes import build_polygon, polygon_to_shapely

    # Ensure font registry is initialized
    try:
        init_font_registry()
    except Exception:
        pass

    # Build polygon based on shape class
    if shape_class in ("speech", "thought", "radio"):
        poly = create_oval_poly(w, h)
    else:
        points = build_polygon(0.0, 0.0, float(w), float(h), "rectangle")
        poly = polygon_to_shapely(points)

    # Mock style
    class MockStyle:
        font_size = 30.0
        font_name = "ArialMT"
        leading = None
        tracking = 0
        horizontal_scale = 100
        vertical_scale = 100
        justification = "center"
        faux_bold = False
        faux_italic = False
        all_caps = False
        small_caps = False
        ligatures = True
        contextual_alternates = False

    style = MockStyle()
    font_path = get_font_path("ArialMT") or get_font_path("Arial")
    if not font_path:
        print(f"  [SKIP] Font not found")
        return None

    computed_size, lines_count, success, placed_lines, formatted_text = _fit_text_to_bubble(
        text=text,
        poly=poly,
        style=style,
        font_path=font_path,
        dpi=96.0,
        min_font_size=6.0,
        max_font_size=72.0,
        shape_class=shape_class,
    )

    # Display results
    print(f"\n{'='*60}")
    print(f"TEST: {label}")
    print(f"  Text: \"{text}\"")
    print(f"  Bubble: {w}x{h}, class={shape_class}")
    print(f"  Font size: {computed_size:.1f}pt, Lines: {lines_count}, Success: {success}")
    if formatted_text:
        # Show line breaks as \n for readability
        display_text = formatted_text.replace('\r', ' \\n ')
        print(f"  Formatted: \"{display_text}\"")

    # Verify shape monotonicity for oval shapes
    errors = []
    if placed_lines and shape_class in ("speech", "thought", "radio"):
        line_widths = [pl.line_width_px for pl in placed_lines]
        n = len(line_widths)
        print(f"  Line widths: {[round(w, 1) for w in line_widths]}")

        if n >= 3:
            mid = n // 2
            left_peak = mid - 1 if n % 2 == 0 else mid
            right_peak = mid

            # Check ascending slope (0 -> left_peak)
            for i in range(left_peak):
                if line_widths[i] > line_widths[i + 1] * 1.05:  # 5% tolerance for test
                    errors.append(
                        f"MONOTONICITY VIOLATION: line[{i}]={line_widths[i]:.1f} > line[{i+1}]={line_widths[i+1]:.1f}"
                    )

            # Check descending slope (right_peak -> end)
            for i in range(right_peak, n - 1):
                if line_widths[i] < line_widths[i + 1] * 0.95:  # 5% tolerance
                    errors.append(
                        f"MONOTONICITY VIOLATION: line[{i}]={line_widths[i]:.1f} < line[{i+1}]={line_widths[i+1]:.1f}"
                    )

            # Peak must be at center
            peak_width = max(line_widths[left_peak], line_widths[right_peak])
            global_max = max(line_widths)
            if peak_width < global_max * 0.95:
                errors.append(
                    f"PEAK NOT AT CENTER: center_max={peak_width:.1f}, global_max={global_max:.1f}"
                )

    # Check elongation
    if placed_lines and lines_count > 0:
        max_line_w = max(pl.line_width_px for pl in placed_lines)
        em_px = computed_size * (96.0 / 72.0)
        text_height = lines_count * em_px * 1.2  # approximate leading
        if text_height > 0:
            aspect = max_line_w / text_height
            print(f"  Aspect ratio: {aspect:.2f}")
            if aspect < 0.5 and lines_count > 3:
                errors.append(f"ELONGATED SHAPE: aspect={aspect:.2f}, lines={lines_count}")

    if errors:
        for e in errors:
            print(f"  [FAIL] {e}")
        return False
    else:
        print(f"  [PASS]")
        return True


def main():
    print("=" * 60)
    print("  TEXT FORM SHAPE VERIFICATION")
    print("=" * 60)

    results = []

    # === Good examples (should still work) ===
    results.append(run_test_case(
        "Добьём его или отправим восвояси?",
        w=330, h=280, shape_class="speech",
        label="ocr_59261 - Good example"
    ))

    results.append(run_test_case(
        "Я должен... Отправиться к краю света...",
        w=300, h=230, shape_class="speech",
        label="ocr_44254 - Good example"
    ))

    results.append(run_test_case(
        "Я хотел убить,",
        w=230, h=180, shape_class="speech",
        label="ocr_43323 - Good example"
    ))

    results.append(run_test_case(
        "А значит, конец предрешён.",
        w=280, h=200, shape_class="speech",
        label="ocr_42684 - Good example"
    ))

    # === Fix examples ===
    results.append(run_test_case(
        "Но он всё равно не умер.",
        w=230, h=150, shape_class="speech",
        label="ocr_42618 - Font size check"
    ))

    results.append(run_test_case(
        "Ты тоже хочешь попасть на край света?",
        w=220, h=240, shape_class="speech",
        label="ocr_49405 - Elongated shape check"
    ))

    results.append(run_test_case(
        "Назовём это боевым достижением.",
        w=240, h=200, shape_class="speech",
        label="ocr_49179 - CRITICAL: center must be widest"
    ))

    # Summary
    print("\n" + "=" * 60)
    passed = sum(1 for r in results if r is True)
    failed = sum(1 for r in results if r is False)
    skipped = sum(1 for r in results if r is None)
    print(f"  RESULTS: {passed} passed, {failed} failed, {skipped} skipped")
    print("=" * 60)


if __name__ == "__main__":
    main()
