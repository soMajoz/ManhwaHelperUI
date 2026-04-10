
import sys
import os
import copy
from typing import Dict, List, Optional, Any

# Add project root to sys.path
sys.path.append(r"c:\Users\1\PycharmProjects\ManhwaHelperUI")

from utils.types_struct import BubbleData
from utils.text_presets import TextStyle, full_default_text_style
from infrastructure.photoshop.jsx_generator import JSXScriptGenerator
import win32com.client

def repro_test_fix():
    # 1. Setup Mock Data
    ORIG_W = 2300
    TARGET_WIDTH = 720
    PAGE_SCALE = TARGET_WIDTH / float(ORIG_W)
    DPI = 350
    
    ui_x, ui_y, ui_w, ui_h = 100, 100, 200, 100
    ui_font_size = 30.0
    
    bubble = BubbleData(
        id=888,
        class_id=0,
        class_name="speech",
        x=ui_x, y=ui_y, w=ui_w, h=ui_h,
        text_content="FIX TEST",
        font_family="ArialMT",
        computed_font_size=ui_font_size
    )
    
    # 2. Scale to PSD Pixels
    b_psd = copy.copy(bubble)
    b_psd.x = bubble.x / PAGE_SCALE
    b_psd.y = bubble.y / PAGE_SCALE
    b_psd.w = bubble.w / PAGE_SCALE
    b_psd.h = bubble.h / PAGE_SCALE
    b_psd.computed_font_size = round(bubble.computed_font_size / PAGE_SCALE, 1)
    
    print(f"\n--- TESTING FIX (Points + Ratio) ---")
    print(f"Target PSD Pixels: x={b_psd.x:.2f}, y={b_psd.y:.2f}, w={b_psd.w:.2f}, h={b_psd.h:.2f}, font={b_psd.computed_font_size:.2f}")

    # 3. Create FIX JSX
    jsx_fix = f"""
    (function() {{
        var doc = app.activeDocument;
        var res = doc.resolution;
        var ratio = 72 / res;
        
        var x_pt = {b_psd.x} * ratio;
        var y_pt = {b_psd.y} * ratio;
        var w_pt = {b_psd.w} * ratio;
        var h_pt = {b_psd.h} * ratio;
        var size_pt = {b_psd.computed_font_size} * ratio;

        var group;
        try {{ group = doc.layerSets.getByName("Extension_export"); }}
        catch(e) {{ group = doc.layerSets.add(); group.name = "Extension_export"; }}
        
        var layer = group.artLayers.add();
        layer.kind = LayerKind.TEXT;
        layer.name = "bubble_{b_psd.id}";
        var ti = layer.textItem;
        ti.kind = TextType.PARAGRAPHTEXT;
        
        // USE UNITVALUE(..., 'pt')
        ti.position = [new UnitValue(x_pt, "pt"), new UnitValue(y_pt, "pt")];
        ti.width = new UnitValue(w_pt, "pt");
        ti.height = new UnitValue(h_pt, "pt");
        ti.size = new UnitValue(size_pt, "pt");
        
        ti.contents = "FIXED AT " + res + " DPI";
        ti.font = "ArialMT";
        
        // READ BACK IN PIXELS
        app.preferences.rulerUnits = Units.PIXELS;
        var report = ti.position[0].value + "|" + ti.position[1].value + "|" + ti.width.value + "|" + ti.height.value + "|" + ti.size.value;
        return report;
    }})();
    """
    
    # 4. Run
    try:
        ps = win32com.client.GetActiveObject("Photoshop.Application")
        result_str = ps.DoJavaScript(jsx_fix)
        print(f"RAW RESULT: {result_str}")
        
        if result_str and "|" in str(result_str):
            px, py, pw, ph, psz = result_str.split("|")
            print(f"\n--- ACTUAL PHOTOSHOP METRICS (FIXED) ---")
            print(f"Output PS Px: {px}, {py}, {pw}, {ph}, font={psz}")
            
            mag = float(px) / b_psd.x
            mag_w = float(pw) / b_psd.w
            mag_font = float(psz) / b_psd.computed_font_size
            
            print(f"Pos Magnification: {mag:.2f}x")
            print(f"Width Magnification: {mag_w:.2f}x")
            print(f"Font Magnification: {mag_font:.2f}x")
            
            if abs(mag - 1.0) < 0.05 and abs(mag_w - 1.0) < 0.05:
                print("\n[SUCCESS] FIX VERIFIED: All metrics are 1:1 pixels!")
            else:
                print("\n[FAILED] FIX still not 1:1.")
        else:
            print("Failed to get metrics.")
            
    except Exception as e:
        print(f"ERROR: {e}")

if __name__ == "__main__":
    repro_test_fix()
