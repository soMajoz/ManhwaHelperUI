
import sys
import os
import copy
import win32com.client

# Add project root to sys.path
sys.path.append(r"c:\Users\1\PycharmProjects\ManhwaHelperUI")
from utils.types_struct import BubbleData

def repro_test_hybrid():
    ORIG_W = 2300
    TARGET_WIDTH = 720
    PAGE_SCALE = TARGET_WIDTH / float(ORIG_W)
    DPI = 350
    
    ui_x, ui_y, ui_w, ui_h = 100, 100, 200, 100
    ui_font_size = 30.0
    
    # PSD Pixels
    psd_x = 100 / PAGE_SCALE # 319.44
    psd_y = 100 / PAGE_SCALE
    psd_w = 200 / PAGE_SCALE # 638.89
    psd_h = 100 / PAGE_SCALE
    psd_font = 30.0 / PAGE_SCALE # 95.8
    
    print(f"\n--- TESTING HYBRID FIX ---")
    print(f"Target: x={psd_x:.2f}, w={psd_w:.2f}, font={psd_font:.2f}")

    jsx_hybrid = f"""
    (function() {{
        var doc = app.activeDocument;
        var res = doc.resolution;
        var ratio = 72 / res;
        
        // HYBRID: 
        // box = Pixels (assuming RulerUnits=Pixels)
        // font = Points (TypeUnits=Points)
        
        app.preferences.rulerUnits = Units.PIXELS;
        app.preferences.typeUnits = TypeUnits.POINTS;

        var group;
        try {{ group = doc.layerSets.getByName("Extension_export"); }}
        catch(e) {{ group = doc.layerSets.add(); group.name = "Extension_export"; }}
        
        var layer = group.artLayers.add();
        layer.kind = LayerKind.TEXT;
        layer.name = "bubble_hybrid";
        var ti = layer.textItem;
        ti.kind = TextType.PARAGRAPHTEXT;
        
        // Use RAW PIXELS for position/size
        ti.position = [new UnitValue({psd_x}, "px"), new UnitValue({psd_y}, "px")];
        ti.width = new UnitValue({psd_w}, "px");
        ti.height = new UnitValue({psd_h}, "px");
        
        // Use POINTS for font
        ti.size = new UnitValue({psd_font} * ratio, "pt");
        
        ti.contents = "HYBRID FIX " + res + " DPI";
        
        // READ BACK
        var report = ti.position[0].value + "|" + ti.position[1].value + "|" + ti.width.value + "|" + ti.height.value + "|" + ti.size.value;
        return report;
    }})();
    """
    
    try:
        ps = win32com.client.GetActiveObject("Photoshop.Application")
        result_str = ps.DoJavaScript(jsx_hybrid)
        print(f"RAW RESULT: {result_str}")
        
        if result_str and "|" in str(result_str):
            px, py, pw, ph, psz = result_str.split("|")
            print(f"\n--- ACTUAL PHOTOSHOP METRICS (HYBRID) ---")
            print(f"Output PS Px: {px}, {py}, {pw}, {ph}, font={psz}")
            
            mag = float(px) / psd_x
            mag_w = float(pw) / psd_w
            # Note: ti.Size might return Points if TypeUnits is Points!
            # Let's see what it returns.
            print(f"Pos Magnification: {mag:.2f}x")
            print(f"Width Magnification: {mag_w:.2f}x")
        else:
            print("Failed.")
            
    except Exception as e:
        print(f"ERROR: {e}")

if __name__ == "__main__":
    repro_test_hybrid()
