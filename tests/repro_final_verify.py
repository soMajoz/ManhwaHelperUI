
import sys
import os
import copy
import win32com.client

# Add project root to sys.path
sys.path.append(r"c:\Users\1\PycharmProjects\ManhwaHelperUI")

def repro_final_check():
    # Target 350 DPI, 2300px wide
    DPI = 350
    RATIO = 72 / DPI
    
    # Desired pixel dimensions (from UI 100 on 720p)
    psd_px = 100 * (2300/720) # 319.44
    psd_w = 200 * (2300/720) # 638.89
    
    print(f"TARGET PSD PIXELS: x={psd_px:.2f}, w={psd_w:.2f}")

    jsx = f"""
    (function() {{
        var doc = app.activeDocument;
        var res = doc.resolution;
        var ratio = 72 / res;
        
        app.preferences.rulerUnits = Units.PIXELS;
        app.preferences.typeUnits = TypeUnits.POINTS;

        var group;
        try {{ group = doc.layerSets.getByName("Extension_export"); }}
        catch(e) {{ group = doc.layerSets.add(); group.name = "Extension_export"; }}
        
        var layer = group.artLayers.add();
        layer.kind = LayerKind.TEXT;
        layer.name = "FINAL_VERIFY";
        var ti = layer.textItem;
        ti.kind = TextType.PARAGRAPHTEXT;
        
        // Convert Pixels to Points for assignment
        var x_pt = {psd_px} * ratio;
        var w_pt = {psd_w} * ratio;
        
        ti.position = [new UnitValue(x_pt, "pt"), new UnitValue(x_pt, "pt")];
        ti.width = new UnitValue(w_pt, "pt");
        ti.height = new UnitValue(w_pt, "pt"); // square for test
        ti.size = new UnitValue(30 * (2300/720) * ratio, "pt");
        
        ti.contents = "THIS SHOULD BE CORRECT SIZE";
        
        // Measure visually (bounds)
        // doc.activeLayer.bounds returns pixels if rulerUnits=Pixels
        var bounds = layer.bounds;
        var b_w = bounds[2].value - bounds[0].value;
        var b_h = bounds[3].value - bounds[1].value;
        
        return bounds[0].value + "|" + bounds[1].value + "|" + b_w + "|" + b_h;
    }})();
    """
    
    try:
        ps = win32com.client.GetActiveObject("Photoshop.Application")
        result = ps.DoJavaScript(jsx)
        print(f"READ VIA BOUNDS (PIXELS): {result}")
        
        if "|" in str(result):
            rx, ry, rw, rh = result.split("|")
            print(f"Output Pixels: x={rx}, y={ry}, w={rw}, h={rh}")
            print(f"Ratio x: {float(rx)/psd_px:.2f}")
            print(f"Ratio w: {float(rw)/psd_w:.2f}")
    except Exception as e:
        print(f"ERROR: {e}")

if __name__ == "__main__":
    repro_final_check()
