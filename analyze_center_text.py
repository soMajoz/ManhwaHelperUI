import sys
import os
import math
import uuid
from typing import List, Tuple, Any, Dict
from dataclasses import dataclass, field

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from utils.ps_bridge import PhotoshopClient
from core.typesetting.bubble_shapes import build_polygon, polygon_to_shapely
from core.typesetting.shaper import AdvancedTextShaper
from core.typesetting.layout import ShapeTypesetter
from utils.font_registry import FontRegistry
from core.typesetting.style import TypesetTextStyle
from utils.types_struct import BubbleData
from utils.text_presets import StrokeSettings
from infrastructure.photoshop.jsx_generator import JSXScriptGenerator

# --- Mock Data Classes ---
@dataclass
class MockStyle:
    font_name: str = "Arial"
    font_size: float = 24.0
    leading: Any = "auto"
    justification: str = "center"
    tracking: float = 0
    horizontal_scale: float = 100
    vertical_scale: float = 100
    faux_bold: bool = False
    faux_italic: bool = False
    all_caps: bool = False
    small_caps: bool = False
    ligatures: bool = True
    contextual_alternates: bool = False
    color_hex: str = "000000"
    stroke: Any = None
    glow: Any = None
    gradient: Any = None
    anti_alias_method: str = "sharp"
    hyphenation: bool = False
    hanging_punctuation: bool = False
    baseline_shift: float = 0.0

# --- Helper Functions (Copied from text_form_service.py to ensure identical logic) ---
def _get_usable_start_y(poly: Any, leading_px: float, min_width: float) -> float:
    from shapely.geometry import LineString
    minx, miny, maxx, maxy = poly.bounds
    y = miny
    limit = miny + (maxy - miny) * 0.6
    step = leading_px * 0.5
    if step <= 0: return miny
    while y < limit:
        line = LineString([(minx - 1, y), (maxx + 1, y)])
        inter = poly.intersection(line)
        width = 0.0
        if not inter.is_empty:
             if hasattr(inter, "length"): width = inter.length
             elif hasattr(inter, "geoms"): width = sum(g.length for g in inter.geoms)
        if width >= min_width: return y
        y += step
    return miny

def _text_style_to_typeset(style: Any, font_path: str, override_font_size: float) -> TypesetTextStyle:
    leading = getattr(style, "leading", None)
    leading_px = float(leading) if isinstance(leading, (int, float)) else None
    
    return TypesetTextStyle(
        font_path=font_path,
        font_size_pt=override_font_size,
        leading_px=leading_px,
        leading_percent=120.0,
        tracking=getattr(style, "tracking", 0),
        horizontal_scale=getattr(style, "horizontal_scale", 100),
        vertical_scale=getattr(style, "vertical_scale", 100),
        justification=getattr(style, "justification", "center"),
        faux_bold=getattr(style, "faux_bold", False),
        faux_italic=getattr(style, "faux_italic", False),
        all_caps=getattr(style, "all_caps", False),
        small_caps=getattr(style, "small_caps", False),
        standard_ligatures=getattr(style, "ligatures", True),
        contextual_alternates=getattr(style, "contextual_alternates", False),
        kerning=True,
        hyphenation_enabled=getattr(style, "hyphenation", True),
        hyphenation_lang="ru",
    )

def analyze_center_text():
    print("--- STARTING CENTER TEXT ANALYSIS ---")
    
    # 1. Setup Data
    text_content = "УСПОКОЙСЯ,\rБЕРГА."  # Use \r for line break simulation as per app logic
    font_name = "2v_CCWildWordsRoman" # Target font
    font_size_pt = 30.0

    # ... (rest of setup) is fine

    # Modify measure_jsx to return content
    measure_jsx = f"""
    (function() {{
        try {{
            var doc = app.activeDocument;
            var layer = doc.activeLayer;
            
            // Get Text Content
            var content = layer.textItem.contents;
            var fontUsed = layer.textItem.font;
            
            // ... (rest)
            
            // Alert or return info
            var report = "REPORT:" + boxW + ":" + boxH + ":" + contentW + ":" + contentH + ":" + y1 + ":" + y2 + ":CONTENT=" + content + ":FONT=" + fontUsed;
             
            // ...
    """
    
    # Registry
    registry = FontRegistry.instance()
    registry.scan()
    font_path = registry.find(font_name)
    if not font_path:
        print(f"WARN: Font '{font_name}' not found. Falling back to Arial.")
        font_name = "Arial"
        font_path = registry.find("Arial")
        
    print(f"Font: {font_name} ({font_path})")
    
    # Bubble setup
    x, y, w, h = 100, 100, 400, 300
    points = build_polygon(0.0, 0.0, float(w), float(h), "oval")
    poly = polygon_to_shapely(points)
    
    style = MockStyle(font_name=font_name, font_size=font_size_pt)
    dpi = 72.0 # Photoshop standard for points
    
    # 2. Run Layout (Simulation of text_form_service)
    typeset_style = _text_style_to_typeset(style, font_path, font_size_pt)
    shaper = AdvancedTextShaper(font_path, typeset_style, dpi=dpi)
    
    # Calc Tight Bounds (HarfBuzz)
    print("\n--- HARFBUZZ METRICS ---")
    atoms, preprocessed, asc_px, desc_px = shaper.shape_to_atoms(text_content.replace('\r', '\n'), calc_tight_bounds=True)
    print(f"Global Ascender: {asc_px}")
    print(f"Global Descender: {desc_px}")
    
    # Analyze Font Face Metrics directly
    import freetype
    face = freetype.Face(font_path)
    upm = face.units_per_EM
    scale = font_size_pt * (dpi / 72.0) / upm
    print(f"\n--- FONT METRICS (px at {font_size_pt}pt) ---")
    print(f"UPM: {upm}, Scale: {scale}")
    print(f"Face.ascender: {face.ascender * scale} (Raw: {face.ascender})")
    print(f"Face.descender: {face.descender * scale} (Raw: {face.descender})")
    print(f"Face.height: {face.height * scale} (Raw: {face.height})")
    print(f"BBox YMax: {face.bbox.yMax * scale}")
    print(f"BBox YMin: {face.bbox.yMin * scale}")
    
    # Try to access OS/2 table for usWinAscent
    try:
        # 0x4F532F32 is tag for 'OS/2'
        os2 = face.get_sfnt_table(freetype.FT_Sfnt_Tag.FT_SFNT_OS2)
        if os2:
            print(f"OS/2 usWinAscent: {os2.usWinAscent * scale} (Raw: {os2.usWinAscent})")
            print(f"OS/2 usWinDescent: {os2.usWinDescent * scale} (Raw: {os2.usWinDescent})")
            print(f"OS/2 sTypoAscender: {os2.sTypoAscender * scale} (Raw: {os2.sTypoAscender})")
            print(f"OS/2 sTypoDescender: {os2.sTypoDescender * scale} (Raw: {os2.sTypoDescender})")
            print(f"OS/2 sTypoLineGap: {os2.sTypoLineGap * scale} (Raw: {os2.sTypoLineGap})")
    except Exception as e:
        print(f"Could not read OS/2 table: {e}")
        
    print("-" * 30)

    # Layout using global metrics first
    em_px = font_size_pt * (dpi / 72.0)
    leading_px = typeset_style.effective_leading_px(em_px)
    min_width = em_px * 3.0
    
    start_y = _get_usable_start_y(poly, leading_px, min_width)
    start_baseline_y = start_y + (asc_px if asc_px > 0 else leading_px * 0.8)
    
    h_atoms, _, _, _ = shaper.shape_to_atoms("-", calc_tight_bounds=False)
    hyphen_width_px = sum(a.advance_px for a in h_atoms) if h_atoms else 0.0
    
    typesetter = ShapeTypesetter(poly, typeset_style, dpi=dpi, hyphen_width_px=hyphen_width_px)
    placed_lines = typesetter.layout(atoms, preprocessed, start_baseline_y=start_baseline_y, justify="center")
    
    if not placed_lines:
        print("ERROR: Layout failed.")
        return

    # --- VERTICAL CENTERING SIMULATION (Match _try_layout_at_size) ---
    print("\n--- VERTICAL CENTERING LOGIC ---")
    # 1. Calculate current visual bounds of placed lines (Top Aligned)
    first_line = placed_lines[0]
    last_line = placed_lines[-1]
    
    top_asc_local = asc_px
    if first_line.atoms:
         lm = -1e9
         found = False
         for a in first_line.atoms:
             if not a.is_space and a.vertical_extents:
                 if a.vertical_extents[0] > lm:
                     lm = a.vertical_extents[0]
                     found = True
         if found: top_asc_local = lm
         
    bot_desc_local = desc_px
    if last_line.atoms:
         lm = 1e9
         found = False
         for a in last_line.atoms:
              if not a.is_space and a.vertical_extents:
                  if a.vertical_extents[1] < lm:
                      lm = a.vertical_extents[1]
                      found = True
         if found: bot_desc_local = lm
         
    visual_top_aligned = first_line.baseline_y - top_asc_local
    visual_bottom_aligned = last_line.baseline_y - bot_desc_local
    text_height = visual_bottom_aligned - visual_top_aligned
    text_mid_y = visual_top_aligned + text_height / 2.0
    
    print(f"Top Aligned: Top={visual_top_aligned:.2f}, Bottom={visual_bottom_aligned:.2f}, Height={text_height:.2f}")
    
    # 2. Calculate Centering Offset
    minx, miny, maxx, maxy = poly.bounds
    poly_height = maxy - miny
    poly_mid_y = miny + poly_height / 2.0
    
    offset_y = poly_mid_y - text_mid_y
    print(f"Poly Mid: {poly_mid_y:.2f}, Text Mid: {text_mid_y:.2f}, Shift: {offset_y:.2f}")
    
    # 3. Apply Shift
    visual_top = visual_top_aligned + offset_y
    visual_bottom = visual_bottom_aligned + offset_y
    print(f"Centered: Top={visual_top:.2f}, Bottom={visual_bottom:.2f}")

    # 4. Calculate Final Box Coords (Auto Centering)
    # Top line max ascender (for offset calc) - reuse local max
    top_asc = top_asc_local
    
    # Calculate offset
    # Get Metric Ascender from Shaper
    m_asc, _ = shaper.get_font_metrics()
    print(f"Metric Ascender: {m_asc}")
    
    # Logic from text_form_service
    metric_asc_px = m_asc if m_asc > 0 else top_asc
    offset = top_asc - metric_asc_px
    print(f"Offset (Ink - Metric): {offset}")
    
    padding = 0.0 # tight fit
    
    # FIX APPLIED
    visual_height = text_height
    final_h = visual_height - offset
    final_y_local = visual_top + offset
    
    print(f"Final Height (sent to PS): {final_h:.2f}")
    print(f"Final Y Local: {final_y_local:.2f}")
    print(f"Padding: {padding}")

    # 4. Integrate with Photoshop
    print("\n--- PHOTOSHOP GENERATION ---")
    ps_client = PhotoshopClient()
    if not ps_client._verify_connection():
        print("ERROR: Photoshop not found.")
        return

    abs_y = y + final_y_local
    abs_h = final_h
    abs_x = x 
    abs_w = w 
    
    bubble = BubbleData(
        id=1,
        class_id=0,
        class_name="speech",
        x=int(abs_x),
        y=int(abs_y),
        w=int(abs_w),
        h=int(abs_h)
    )
    bubble.computed_font_size = font_size_pt
    bubble.font_family = font_name
    bubble.text_content = text_content
    bubble.text_color = "#000000"
    
    # Generate CSV/JSX
    jsx_gen = JSXScriptGenerator()
    script = jsx_gen.generate_text_layer_script(bubble, style=style, document_dpi=dpi)
    
    # Run Script
    ps_client._run_jsx(script)
    print("Layer created in Photoshop.")
    
    # 5. Measure Actual Bounds in PS
    print("\n--- MEASURING IN PHOTOSHOP ---")
    
    # JSX to get bounds
    measure_jsx = f"""
    (function() {{
        try {{
            var doc = app.activeDocument;
            var layer = doc.activeLayer;
            
            // Get Layer Name
            var name = layer.name;
            
            // 1. Get Text Item bounds (The box)
            var boxW = layer.textItem.width.as('px');
            var boxH = layer.textItem.height.as('px');
            var content = layer.textItem.contents;
            var fontUsed = layer.textItem.font;
            
            // 2. Get Raster Bounds (The content)
            var clone = layer.duplicate();
            clone.rasterize(RasterizeType.ENTIRELAYER);
            var x1 = clone.bounds[0].as('px');
            var y1 = clone.bounds[1].as('px');
            var x2 = clone.bounds[2].as('px');
            var y2 = clone.bounds[3].as('px');
            clone.remove();
            
            var contentW = x2 - x1;
            var contentH = y2 - y1;
            
            var report = "REPORT:" + boxW + ":" + boxH + ":" + contentW + ":" + contentH + ":" + y1 + ":" + y2 + ":CONTENT=" + content + ":FONT=" + fontUsed;
            
            var f = new File(Folder.temp + "/ps_analysis_result.txt");
            f.open("w");
            f.write(report);
            f.close();
        }} catch(e) {{
            var f = new File(Folder.temp + "/ps_analysis_result.txt");
            f.open("w");
            f.write("ERROR:" + e.message);
            f.close();
        }}
    }})();
    """
    
    ps_client._run_jsx(measure_jsx)
    
    # Read result
    temp_file = os.path.join(tempfile.gettempdir(), "ps_analysis_result.txt")
    if os.path.exists(temp_file):
        with open(temp_file, "r") as f:
            data = f.read()
        print(f"PS Report: {data}")
        
        if data.startswith("REPORT:"):
            parts = data.split(":")
            box_w = float(parts[1])
            box_h = float(parts[2])
            content_w = float(parts[3])
            content_h = float(parts[4])
            abs_content_y1 = float(parts[5])
            abs_content_y2 = float(parts[6])
            
            print(f"\n--- COMPARISON ---")
            print(f"Calculated Height (final_h): {final_h:.2f}")
            print(f"PS Text Box Height: {box_h:.2f}")
            print(f"PS Content Height (Raster): {content_h:.2f}")
            print(f"Difference (Box - Content): {box_h - content_h:.2f}")
            print(f"Padding x2: {padding * 2}")
            
            # Analyze Top/Bottom Gap
            # Our Box Y (Top) sent to PS: abs_y
            # Actual Content Top: abs_content_y1
            top_gap = abs_content_y1 - abs_y
            bottom_gap = (abs_y + box_h) - abs_content_y2
            
            print(f"Sent Box Top Y: {abs_y:.2f}")
            print(f"Actual Content Top Y: {abs_content_y1:.2f}")
            print(f"Top Gap: {top_gap:.2f}")
            print(f"Bottom Gap: {bottom_gap:.2f}")
            
            if bottom_gap > padding * 3:
                print(">> DETECTED EXCESS BOTTOM SPACE <<")
    else:
        print("Could not read result file from PS.")

if __name__ == "__main__":
    import tempfile
    analyze_center_text()
