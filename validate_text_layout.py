"""
Visual validator for text layout & centering.
Renders debug images showing:
  - Polygon boundary (green)
  - Text lines with baselines (blue)
  - Tight bounding box from auto_centered_coords (red dashed)
  - Original bubble rect (gray)
"""
import sys
import os
import types
import io

# Force UTF-8 output on Windows
if sys.stdout.encoding != 'utf-8':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Pre-register application.services as empty module to avoid __init__ importing PyQt6
if 'application.services' not in sys.modules:
    _fake_pkg = types.ModuleType('application.services')
    _fake_pkg.__path__ = [os.path.join(os.path.dirname(__file__), 'application', 'services')]
    _fake_pkg.__package__ = 'application.services'
    sys.modules['application.services'] = _fake_pkg

from dataclasses import dataclass
from typing import List, Optional
from PIL import Image, ImageDraw, ImageFont


def run_validation():
    from utils.types_struct import BubbleData
    
    # Import text_form_service directly (bypass application.services.__init__ which pulls PyQt6)
    import importlib
    tfs = importlib.import_module("application.services.text_form_service")
    run_form_for_bubbles = tfs.run_form_for_bubbles
    calculate_auto_centering = tfs.calculate_auto_centering
    _resolve_font_path = tfs._resolve_font_path
    
    from core.typesetting.bubble_shapes import get_shape_for_class, build_polygon, polygon_to_shapely
    from core.typesetting.shaper import AdvancedTextShaper
    from utils.text_presets import PresetManager

    pm = PresetManager()
    preset_name = "Default"
    dpi = 96.0

    # --- Define test cases ---
    test_cases = [
        {
            "id": 1,
            "class_name": "speech",
            "w": 200, "h": 200,
            "text": "Я думал что это будет легко",
        },
        {
            "id": 2,
            "class_name": "speech",
            "w": 250, "h": 150,
            "text": "КАКОЙ УЖАС! КАК ТЫ МОГ ТАК ПОСТУПИТЬ?!",
        },
        {
            "id": 3,
            "class_name": "thought",
            "w": 180, "h": 250,
            "text": "Надо подумать... Что если он прав?",
        },
        {
            "id": 4,
            "class_name": "speech",
            "w": 300, "h": 120,
            "text": "Тест коротких строк",
        },
    ]

    # Wrap into mock bubble objects
    class MockBubble:
        def __init__(self, data):
            self.bubble_data = data

    bubbles = []
    for tc in test_cases:
        data = BubbleData(
            id=tc["id"],
            class_id=0,
            class_name=tc["class_name"],
            x=0, y=0, w=tc["w"], h=tc["h"],
            text_content=tc["text"],
        )
        bubbles.append(MockBubble(data))

    # Run form text
    print("=== Running Form Text ===")
    processed, debug_lines = run_form_for_bubbles(
        bubbles, pm, preset_name, dpi=dpi
    )
    print(f"Form Text processed: {processed}/{len(bubbles)}")

    # Run center text
    print("\n=== Running Center Text ===")
    centered = calculate_auto_centering(bubbles, pm, preset_name, dpi=dpi)
    print(f"Center Text processed: {centered}/{len(bubbles)}")

    # --- Render visualizations ---
    padding = 40
    gap = 30
    total_w = sum(tc["w"] + gap for tc in test_cases) + gap
    max_h = max(tc["h"] for tc in test_cases)
    canvas_w = total_w + padding * 2
    canvas_h = max_h + padding * 2 + 80  # extra for labels

    img = Image.new("RGB", (canvas_w, canvas_h), "white")
    draw = ImageDraw.Draw(img)

    try:
        label_font = ImageFont.truetype("arial.ttf", 12)
    except:
        label_font = ImageFont.load_default()

    x_offset = padding
    for i, bubble in enumerate(bubbles):
        data = bubble.bubble_data
        tc = test_cases[i]
        bw, bh = tc["w"], tc["h"]

        # --- Draw original bubble rect (gray) ---
        draw.rectangle(
            [x_offset, padding, x_offset + bw, padding + bh],
            outline="gray", width=2
        )
        draw.text((x_offset, padding - 15),
                   f"#{data.id} {data.class_name} {bw}x{bh}",
                   fill="gray", font=label_font)

        # --- Draw polygon (green) ---
        shape_primary, _ = get_shape_for_class(data.class_name)
        detected_shape = getattr(data, 'detected_shape', None)
        if detected_shape:
            shape_primary = detected_shape
        points = build_polygon(0.0, 0.0, float(bw), float(bh), shape_primary)
        poly_pts = [(x_offset + p[0], padding + p[1]) for p in points]
        if len(poly_pts) > 2:
            draw.polygon(poly_pts, outline="green")

        # --- Draw placed lines (blue) ---
        placed_lines = getattr(data, '_placed_lines', None)
        if placed_lines:
            for pl in placed_lines:
                by = padding + pl.baseline_y
                sx = x_offset + pl.start_x
                # Baseline
                draw.line([(sx, by), (sx + pl.line_width_px, by)],
                          fill="blue", width=1)
                # Ascender mark
                asc = getattr(data, '_layout_asc_px', 0)
                if asc > 0:
                    draw.line([(sx, by - asc), (sx + pl.line_width_px, by - asc)],
                              fill="lightblue", width=1)

        # --- Draw auto_centered_coords (red dashed) ---
        acc = data.auto_centered_coords
        if acc:
            # acc now only has y/h (vertical-only centering)
            # Use original bubble x/w for horizontal
            ax = acc.get('x', 0)
            ay = acc.get('y', 0)
            aw = acc.get('w', bw)
            ah = acc.get('h', bh)
            # Shift to canvas
            rx = x_offset + ax
            ry = padding + ay
            # Draw dashed rect (approximate with thin rect)
            for dash_start in range(0, aw, 8):
                dash_end = min(dash_start + 5, aw)
                draw.line([(rx + dash_start, ry), (rx + dash_end, ry)],
                          fill="red", width=2)
                draw.line([(rx + dash_start, ry + ah), (rx + dash_end, ry + ah)],
                          fill="red", width=2)
            for dash_start in range(0, ah, 8):
                dash_end = min(dash_start + 5, ah)
                draw.line([(rx, ry + dash_start), (rx, ry + dash_end)],
                          fill="red", width=2)
                draw.line([(rx + aw, ry + dash_start), (rx + aw, ry + dash_end)],
                          fill="red", width=2)

        # --- Metrics label ---
        metrics_y = padding + bh + 10
        lines = []
        if data.computed_font_size:
            lines.append(f"font: {data.computed_font_size}pt")
        lines.append(f"lines: {data.form_lines_count}")
        if acc:
            acc_h = acc.get('h', bh)
            lines.append(f"tight_h: {acc_h}")
            save_pct = 100.0 * (1.0 - acc_h / max(1, bh))
            lines.append(f"save: {save_pct:.0f}%")
        for j, line in enumerate(lines):
            draw.text((x_offset, metrics_y + j * 14), line,
                      fill="black", font=label_font)

        x_offset += bw + gap

    # Legend
    legend_y = canvas_h - 25
    draw.rectangle([10, legend_y, 25, legend_y + 10], outline="gray", width=2)
    draw.text((30, legend_y - 2), "Bubble rect", fill="gray", font=label_font)
    draw.rectangle([130, legend_y, 145, legend_y + 10], outline="green")
    draw.text((150, legend_y - 2), "Polygon", fill="green", font=label_font)
    draw.line([(230, legend_y + 5), (260, legend_y + 5)], fill="blue", width=1)
    draw.text((265, legend_y - 2), "Baseline", fill="blue", font=label_font)
    draw.line([(340, legend_y + 5), (370, legend_y + 5)], fill="red", width=2)
    draw.text((375, legend_y - 2), "Tight bbox", fill="red", font=label_font)

    out_path = os.path.join(os.path.dirname(__file__), "validate_text_layout.png")
    img.save(out_path)
    print(f"\n[OK] Saved visualization to: {out_path}")

    # --- Print summary ---
    print("\n=== VALIDATION SUMMARY ===")
    for bubble in bubbles:
        data = bubble.bubble_data
        acc = data.auto_centered_coords
        bw, bh = data.w, data.h
        print(f"\nBubble #{data.id} ({data.class_name} {bw}x{bh}):")
        print(f"  Text: {data.text_content[:40]}...")
        print(f"  Font size: {data.computed_font_size}")
        print(f"  Lines: {data.form_lines_count}")
        print(f"  Form success: {data.form_success}")
        if acc:
            acc_y = acc.get('y', 0)
            acc_h = acc.get('h', bh)
            print(f"  Tight box: y={acc_y} h={acc_h} (vertical only)")
            h_savings = 100.0 * (1.0 - acc_h / max(1, bh))
            print(f"  Height savings: {h_savings:.1f}%")
            
            if acc_h > bh:
                print(f"  WARNING: Tight height LARGER than bubble!")
            elif h_savings < 5:
                print(f"  WARNING: Minimal savings (<5%)")
            else:
                print(f"  OK: significant height reduction")
        else:
            print(f"  WARNING: No auto_centered_coords computed")

    return True


if __name__ == "__main__":
    try:
        success = run_validation()
        sys.exit(0 if success else 1)
    except Exception as e:
        import traceback
        traceback.print_exc()
        sys.exit(1)
