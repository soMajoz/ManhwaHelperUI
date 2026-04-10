
import sys
import os
import math
from typing import List, Tuple, Any
from dataclasses import dataclass
from PIL import Image, ImageDraw, ImageFont
from shapely.geometry import LineString, Polygon as ShapelyPolygon

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from core.typesetting.bubble_shapes import build_polygon, polygon_to_shapely
from core.typesetting.shaper import AdvancedTextShaper
from core.typesetting.layout import ShapeTypesetter
from utils.font_registry import FontRegistry
from core.typesetting.style import TypesetTextStyle

# Local helper copies
def _get_usable_start_y(poly: Any, leading_px: float, min_width: float) -> float:
    minx, miny, maxx, maxy = poly.bounds
    y = miny
    limit = miny + (maxy - miny) * 0.6  # Don't search past 60% of height
    step = leading_px * 0.5
    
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

def _reconstruct_text(placed_lines, preprocessed_text: str) -> str:
    if not placed_lines:
        return preprocessed_text

    final_parts = []
    sorted_lines = sorted(placed_lines, key=lambda l: l.baseline_y)
    
    for i, line in enumerate(sorted_lines):
        if not line.atoms:
            continue
            
        start_cluster = line.atoms[0].start_idx
        if i < len(sorted_lines) - 1 and sorted_lines[i+1].atoms:
            end_cluster = sorted_lines[i+1].atoms[0].start_idx
        else:
            end_cluster = len(preprocessed_text)
            
        start = max(0, min(len(preprocessed_text), start_cluster))
        end = max(0, min(len(preprocessed_text), end_cluster))
        
        if start > end:
             segment = ""
        else:
             segment = preprocessed_text[start:end]
        segment = segment.replace('\u00ad', '')
        final_parts.append(segment)
        
    return "\r".join(final_parts)

AUTO_CENTER_PADDING = 4.0

def debug_center_text_logic():
    print("Initializing FontRegistry...")
    registry = FontRegistry.instance()
    registry.scan()
    
    font_path = registry.find("ArialMT")
    if not font_path:
        font_path = registry.find("Arial")
    
    if not font_path:
        print("ERROR: Arial font not found. Please install Arial.")
        return

    print(f"Using font: {font_path}")

    # Test Data
    # Test Data from Photoshop (bubble_7)
    # Content: "ДОБЬЁМ ЕГО\rИЛИ ОТПРАВИМ\rВОСВОЯСИ?"
    text_content = "ДОБЬЁМ ЕГО\rИЛИ ОТПРАВИМ\rВОСВОЯСИ?"
    
    font_name = "2v_CCWildWordsRoman" 
    font_path = registry.find(font_name)
    if not font_path:
        print(f"WARN: Font '{font_name}' not found. Using Arial.")
        font_path = registry.find("Arial")
        
    print(f"Using font: {font_path}")

    # PS Data: Size=41.3, Leading=AUTO
    font_size_pt = 41.3
    
    w = 523
    h = 300 # Arbitrary container
    dpi = 72.0 # Photoshop points
    
    # Style
    style = TypesetTextStyle(
        font_path=font_path,
        font_size_pt=font_size_pt,
        leading_percent=120.0, # Auto leading is usually 120%
        justification="center",
        kerning=True,
        hyphenation_enabled=False
    )
    
    # Build Polygon (Oval) - Re-added as it was overwritten
    points = build_polygon(0.0, 0.0, float(w), float(h), "oval")
    poly = polygon_to_shapely(points)
    
    # 1. Shaping with Tight Bounds
    print("\n--- SHAPING ---")
    typeset_style = TypesetTextStyle(font_path=font_path, font_size_pt=font_size_pt) # Simplified for shaper init
    shaper = AdvancedTextShaper(font_path, typeset_style, dpi=dpi)
    
    # Inspect Metrics
    import freetype
    face = freetype.Face(font_path)
    # Set char size to match our settings (size in pt, dpi)
    # set_char_size(width, height, h_res, v_res)
    # width/height in 26.6 fractional points. 
    # If width is 0, it means same as height.
    # size_pt * 64.0 = size_26_6
    size_26_6 = int(font_size_pt * 64.0)
    face.set_char_size(0, size_26_6, int(dpi), int(dpi))
    
    # 26.6 format -> pixel = unit / 64.0
    def to_px(val_26_6): return val_26_6 / 64.0
    
    print("\n--- FONT METRICS INSPECTION ---")
    print(f"Face Size Ascender (Used by FT): {to_px(face.size.ascender)}")
    print(f"Face Size Descender (Used by FT): {to_px(face.size.descender)}")
    print(f"Face Ascender (OS/2 Win or Typo scaled): {face.ascender * (face.size.y_scale/65536.0) / 64.0}")
    
    # Try to check OS/2 table if possible
    try:
        # Load OS/2 table (tag 'OS/2')
        os2_data = face.get_sfnt_table(freetype.TT_OS2)
        if os2_data:
            print(f"OS/2 sTypoAscender: {os2_data.sTypoAscender}")
            print(f"OS/2 usWinAscent: {os2_data.usWinAscent}")
            # Scale them to pixels
            scale = face.size.y_scale / 65536.0 / 64.0
            print(f"OS/2 sTypoAscender (px): {os2_data.sTypoAscender * scale}")
            print(f"OS/2 usWinAscent (px): {os2_data.usWinAscent * scale}")
    except Exception as e:
        print(f"Could not read OS/2 table: {e}")

    # Important: calc_tight_bounds=True
    atoms, preprocessed, asc_px, desc_px = shaper.shape_to_atoms(text_content, calc_tight_bounds=True)
    
    print(f"Ascender PX (Tight): {asc_px}")
    print(f"Descender PX (Tight): {desc_px}")
    
    # 2. Layout
    print("\n--- LAYOUT ---")
    em_px = font_size_pt * (dpi / 72.0)
    leading_px = style.effective_leading_px(em_px)
    
    min_width = em_px * 3.0
    start_y = _get_usable_start_y(poly, leading_px, min_width)
    print(f"Start Y: {start_y}")
    start_baseline_y = start_y + leading_px * 0.8
    
    typesetter = ShapeTypesetter(poly, style, dpi=dpi)
    placed_lines = typesetter.layout(
        atoms, preprocessed, start_baseline_y=start_baseline_y, justify="center"
    )
    
    print("\n--- PLACED LINES ---")
    print(f"Count: {len(placed_lines)}")
    print(f"Leading: {typesetter.leading_px} px")
    for i, line in enumerate(placed_lines):
        line_text = "".join(preprocessed[a.start_idx:a.end_idx] for a in line.atoms)
        print(f"Line {i}: bas={line.baseline_y:.2f}, text='{line_text}'")

    if not placed_lines:
        print("Layout failed to place lines.")
        return

    print("\n--- VERTICAL CENTERING (Standard) ---")
    first_line_top = placed_lines[0].baseline_y - leading_px
    last_line_bottom = placed_lines[-1].baseline_y
    
    # Debug last line atoms
    print("--- LAST LINE ATOMS ---")
    ll = placed_lines[-1]
    g_desc = 1e9
    for a in ll.atoms:
        if not a.is_space and a.vertical_extents:
            _, d = a.vertical_extents
            # Try to identify the atom using text slicing
            s = a.start_idx
            e = a.end_idx
            # text_content is available in scope
            atom_text = text_content[s:e] if s is not None and e is not None else "?"
            
            print(f"Atom '{atom_text}' ({s}-{e}): desc={d}")
            if d < g_desc:
                g_desc = d
    print(f"Calculated Last Line Descender: {g_desc}")

    text_height = last_line_bottom - first_line_top
    text_mid_y = first_line_top + text_height / 2.0
    
    minx, miny, maxx, maxy = poly.bounds
    poly_height = maxy - miny
    poly_mid_y = miny + poly_height / 2.0
    
    offset_y = poly_mid_y - text_mid_y
    
    print(f"Text Mid Y (Raw): {text_mid_y}")
    print(f"Poly Mid Y: {poly_mid_y}")
    print(f"Offset Y: {offset_y}")
    
    # Apply offset to layout lines
    moved_lines = []
    for pl in placed_lines:
        new_y = pl.baseline_y + offset_y
        pl.baseline_y = new_y
        moved_lines.append(pl)
        
    # 4. Collision Calculation (Auto-Center Logic)
    print("\n--- COLLISION CALCULATION ---")
    first_line = moved_lines[0]
    last_line = moved_lines[-1]
    
    top_baseline = first_line.baseline_y
    bottom_baseline = last_line.baseline_y
    
    # Visual Bounds
    visual_top = top_baseline - (asc_px if asc_px else 0)
    visual_bottom = bottom_baseline - (desc_px if desc_px else 0)
    
    visual_height = visual_bottom - visual_top
    print(f"Visual Top: {visual_top}")
    print(f"Visual Bottom: {visual_bottom}")
    print(f"Visual Height: {visual_height}")

    # Center based on Visual Height
    visual_mid_y = visual_top + visual_height / 2.0
    correction_vy = poly_mid_y - visual_mid_y
    
    final_box_cy = poly_mid_y
    final_box_h = visual_height + AUTO_CENTER_PADDING * 2
    final_box_top = final_box_cy - final_box_h / 2.0
    
    # 5. DRAW DEBUG IMAGE
    print("\n--- DRAWING DEBUG IMAGE ---")
    im = Image.new("RGBA", (w, h), (255, 255, 255, 255)) # White bg
    draw = ImageDraw.Draw(im)
    
    # Draw Poly
    if poly.geom_type == 'Polygon':
        p_coords = list(poly.exterior.coords)
        draw.polygon(p_coords, outline="blue", fill=None)
    
    # Draw Fonts
    try:
        font = ImageFont.truetype(font_path, int(font_size_pt * (dpi/72)))
    except:
        font = None
        
    # Draw Text
    reconstructed = _reconstruct_text(moved_lines, preprocessed)
    lines_str = reconstructed.split('\r')
    for i, line_str in enumerate(lines_str):
        if i < len(moved_lines):
            l = moved_lines[i]
            # Draw baseline
            draw.line([(0, l.baseline_y), (w, l.baseline_y)], fill="red", width=1)
            # Draw text - PIL anchor 'ls' = left baseline
            draw.text((l.start_x, l.baseline_y), line_str, fill="black", font=font, anchor="ls")

    # Draw Visual Bounds (Green Box - The Calculated Collision)
    draw.rectangle([
        (w/2 - 100, visual_top), 
        (w/2 + 100, visual_bottom)
    ], outline="green", width=2)
    
    # --- COMPARISON: BUG vs FIX ---
    m_asc, _ = shaper.get_font_metrics()
    print(f"\n--- FIX VALIDATION ---")
    print(f"Metric Ascender: {m_asc}")
    print(f"Top Ascender (Tight): {asc_px}")
    
    # BUGGY behavior: metric_asc missing -> fallback to top_asc
    offset_buggy = asc_px - asc_px
    final_y_buggy = visual_top + offset_buggy
    final_h_buggy = visual_height - offset_buggy
    print(f"[BUG] Offset: {offset_buggy} -> Box moves by 0. Box Top = Ink Top.")
    print(f"      Photoshop places FirstBaseline at BoxTop + MetricAsc = {final_y_buggy + m_asc}")
    print(f"      Actual FirstBaseline is at {top_baseline}")
    print(f"      Shift = (BoxTop + Metric) - Actual = {final_y_buggy + m_asc - top_baseline} (Positive = Down)")
    
    # FIXED behavior (New Logic with Baseline Shift & Threshold)
    offset = asc_px - m_asc # This offset is used in the new logic
    # 1. Calc Bot Desc with threshold
    threshold = font_size_pt * (dpi / 72.0) * 0.1
    bot_desc_fixed = 0.0
    if abs(desc_px) < threshold:
        bot_desc_fixed = 0.0
        print(f"[FIX] Ignored shallow descender {desc_px} (Threshold {threshold})")
    else:
        bot_desc_fixed = desc_px

    # 2. Recalculate Visual Bounds
    # Visual Top is unchanged (TopAsc)
    # Visual Bottom uses bot_desc_fixed
    visual_bottom_fixed = float(last_line.baseline_y) - bot_desc_fixed
    visual_height_fixed = visual_bottom_fixed - visual_top
    
    # 3. Calculate Final Params
    # Offset logic is same (TopAsc - MetricAsc)
    # Unified Formula: visual_height - min(0, offset)
    # (Matches text_form_service.py update)
    final_h = visual_height_fixed - min(0.0, offset)
    
    # Final Y: visual_top + min(0, offset)
    final_y_local = visual_top + min(0.0, offset)
    
    # Baseline Shift logic
    baseline_shift = -offset if offset > 0 else 0.0
    
    print(f"[FIX v2] Offset (Tight - Metric): {offset}")
    print(f"         Box Top: {final_y_local}")
    print(f"         Box Height: {final_h}")
    print(f"         Baseline Shift: {baseline_shift}")
    
    ps_baseline_default = final_y_local + m_asc # Changed from final_y_fixed to final_y_local
    print(f"         PS Default Baseline: {ps_baseline_default}")
    print(f"         Actual Ink Baseline: {top_baseline}")
    
    # If we apply baseline shift -offset (moves char down by offset):
    # Visual position of char baseline = PS Default Baseline + (-BaselineShift?? No, shift moves glyph)
    # Glyph moves vertically by 'pixel value' corresponding to shift points?
    # Assuming shift is in points, and we calculated pixels... we need to convert?
    # No, ps_bridge handles units. We pass 'points' typically?
    # Wait, my logic in text_form_service uses 'px' separation.
    # In ps_bridge: var baseline_pt = {f(typo['baseline_shift'])} * ratio;
    # It converts the passed value (assuming it's in px? or pt?)
    # In text_form_service: offset is in px.
    # We pass 'bs' in px. ps_bridge converts it to pt using ratio.
    # So we pass px value.
    
    resulting_visual_baseline = ps_baseline_default - baseline_shift # Metric + Offset = Tight
    print(f"         Resulting Visual Baseline: {resulting_visual_baseline} (Target: {top_baseline})")
    print(f"         Diff: {resulting_visual_baseline - top_baseline}")

    # Draw "Calculated Final Box" (Cyan - What we export) - FIXED
    draw.rectangle([
        (w/2 - 110, final_box_top),
        (w/2 + 110, final_box_top + final_box_h)
    ], outline="cyan", width=2)
    
    # Markers
    draw.line([(0, top_baseline - asc_px), (50, top_baseline - asc_px)], fill="magenta", width=3) # Ascender
    draw.line([(0, bottom_baseline - desc_px), (50, bottom_baseline - desc_px)], fill="cyan", width=3) # Descender
    
    im.save("debug_center_text.png")
    print("Saved debug_center_text.png")

if __name__ == "__main__":
    try:
        debug_center_text_logic()
    except Exception as e:
        import traceback
        traceback.print_exc()
