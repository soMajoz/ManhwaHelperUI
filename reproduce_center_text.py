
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
    # Text: "НУЖНО ЗАМЕДЛИТЬ ЭТУ ТВАРЬ ХОТЯ БЫ НА СЕКУНДУ!!!"
    text_content = "НУЖНО ЗАМЕДЛИТЬ ЭТУ ТВАРЬ ХОТЯ БЫ НА СЕКУНДУ!!!"
    
    w = 400
    h = 250
    dpi = 96.0
    
    # Build Polygon (Oval)
    points = build_polygon(0.0, 0.0, float(w), float(h), "oval")
    poly = polygon_to_shapely(points)
    
    # Font Size
    font_size_pt = 24.0 
    
    # Style
    style = TypesetTextStyle(
        font_path=font_path,
        font_size_pt=font_size_pt,
        leading_percent=120.0,
        justification="center",
        kerning=True,
        hyphenation_enabled=False
    )
    
    # 1. Shaping with Tight Bounds
    print("\n--- SHAPING ---")
    shaper = AdvancedTextShaper(font_path, style, dpi=dpi)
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
    
    if not placed_lines:
        print("Layout failed to place lines.")
        return

    # 3. Apply Vertical Centering (Standard Logic)
    print("\n--- VERTICAL CENTERING (Standard) ---")
    first_line_top = placed_lines[0].baseline_y - leading_px
    last_line_bottom = placed_lines[-1].baseline_y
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
    
    # Draw "Calculated Final Box" (Cyan - What we export)
    # The Cyan box represents where the text box WOULD be if we centered it perfectly visually.
    # In reality, we assume the user will reposition the bubble or we update the bubble coordinates.
    # But wait, 'calculate_auto_centering' updates 'y' and 'h' of the bubble data.
    # So it MOVES the bubbles 'y' and changes 'h'.
    # If we draw the Cyan box here, it shows the target Y and H.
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
