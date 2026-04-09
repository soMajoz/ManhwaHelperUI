
import sys
import os
import win32com.client

def verify_coord_system():
    # Target 350 DPI
    DPI = 350
    RATIO = 72 / DPI
    psd_x = 319.44
    
    print(f"VERIFYING PURE COORDINATES ON {DPI} DPI...")

    jsx = f"""
    (function() {{
        var doc = app.activeDocument;
        app.preferences.rulerUnits = Units.PIXELS;
        
        var layer = doc.artLayers.add();
        layer.name = "COORD_TEST";
        
        // Try to place a generic layer using Points
        // Note: Generic Layers don't have .position, we must use .translate or selection
        // Let's use a Text Layer but with NO font metrics issues (just a dot!)
        
        layer.kind = LayerKind.TEXT;
        var ti = layer.textItem;
        ti.kind = TextType.POINTTEXT; // Point text is simpler for coordinates
        ti.position = [new UnitValue({psd_x} * {RATIO}, "pt"), new UnitValue({psd_x} * {RATIO}, "pt")];
        ti.contents = ".";
        
        var b = layer.bounds;
        return b[0].value;
    }})();
    """
    
    try:
        ps = win32com.client.GetActiveObject("Photoshop.Application")
        result = ps.DoJavaScript(jsx)
        print(f"Result X: {result} (Target: {psd_x})")
        print(f"Drift: {float(result)/psd_x:.2f}x")
    except Exception as e:
        print(f"ERROR: {e}")

if __name__ == "__main__":
    verify_coord_system()
