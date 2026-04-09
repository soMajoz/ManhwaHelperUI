
import sys
import os
import copy
import win32com.client

# Add project root to sys.path
sys.path.append(r"c:\Users\1\PycharmProjects\ManhwaHelperUI")

def repro_confirm_bug():
    # Target 350 DPI, 2300px wide
    DPI = 350
    psd_px = 319.44
    psd_w = 638.89
    
    print(f"TESTING BUGGY PATH (NEW UNITVALUE(PX)): target x={psd_px}, w={psd_w}")

    jsx = f"""
    (function() {{
        var doc = app.activeDocument;
        app.preferences.rulerUnits = Units.PIXELS;
        app.preferences.typeUnits = TypeUnits.POINTS;

        var group;
        try {{ group = doc.layerSets.getByName("Extension_export"); }}
        catch(e) {{ group = doc.layerSets.add(); group.name = "Extension_export"; }}
        
        var layer = group.artLayers.add();
        layer.kind = LayerKind.TEXT;
        layer.name = "BUG_CONFIRM";
        var ti = layer.textItem;
        ti.kind = TextType.PARAGRAPHTEXT;
        
        // BUGGY PATH: Use Pixels directly
        ti.position = [new UnitValue({psd_px}, "px"), new UnitValue({psd_px}, "px")];
        ti.width = new UnitValue({psd_w}, "px");
        ti.height = new UnitValue({psd_w}, "px");
        ti.size = new UnitValue(95.8, "px");
        
        ti.contents = "BUGGY AT " + doc.resolution + " DPI";
        
        var bounds = layer.bounds;
        return bounds[0].value + "|" + bounds[1].value + "|" + (bounds[2].value - bounds[0].value) + "|" + (bounds[3].value - bounds[1].value);
    }})();
    """
    
    try:
        ps = win32com.client.GetActiveObject("Photoshop.Application")
        result = ps.DoJavaScript(jsx)
        print(f"READ VIA BOUNDS (PIXELS): {result}")
        
        if "|" in str(result):
            rx, ry, rw, rh = result.split("|")
            mag_x = float(rx)/psd_px
            print(f"Magnification: {mag_x:.2f}x")
            
            if mag_x > 2.0:
                 print(f"[REPRODUCED] The region is {mag_x:.2f}x larger than intended!")
    except Exception as e:
        print(f"ERROR: {e}")

if __name__ == "__main__":
    repro_confirm_bug()
