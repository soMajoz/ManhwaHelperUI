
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

def repro_test():
    # 1. Setup Mock Data (Mirroring ExportPSDFolderService)
    ORIG_W = 2300
    TARGET_WIDTH = 720
    PAGE_SCALE = TARGET_WIDTH / float(ORIG_W)
    DPI = 350
    
    ui_x, ui_y, ui_w, ui_h = 100, 100, 200, 100
    ui_font_size = 30.0
    
    bubble = BubbleData(
        id=777,
        class_id=0,
        class_name="speech",
        x=ui_x, y=ui_y, w=ui_w, h=ui_h,
        text_content="REPRO",
        font_family="ArialMT",
        computed_font_size=ui_font_size
    )
    
    # 2. Scale
    b_psd = copy.copy(bubble)
    b_psd.x = bubble.x / PAGE_SCALE
    b_psd.y = bubble.y / PAGE_SCALE
    b_psd.w = max(10.0, bubble.w / PAGE_SCALE)
    b_psd.h = max(10.0, bubble.h / PAGE_SCALE)
    b_psd.computed_font_size = round(bubble.computed_font_size / PAGE_SCALE, 1)
    
    # 3. Generate JSX and PATCH it to return values
    style = full_default_text_style()
    generator = JSXScriptGenerator()
    jsx_original = generator.generate_text_layer_script(b_psd, style)
    
    # We insert the validation report right before the final 'finally' block or at the end of 'try'
    # But for a dirty hack in repro, let's just replace the IIFE closing with validation
    
    validate_snippet = """
        // Validation inside the IIFE
        var ti_final = textLayer.textItem;
        app.preferences.rulerUnits = Units.PIXELS;
        var report = ti_final.position[0].value + "|" + ti_final.position[1].value + "|" + ti_final.width.value + "|" + ti_final.height.value + "|" + ti_final.size.value;
        return report;
    """
    
    # Insert before the last '}' of the try block
    # In current generator, the try block ends before '} catch(e)'
    jsx_final = jsx_original.replace("} catch(e)", validate_snippet + "\n    } catch(e)")
    
    with open("debug_repro.jsx", "w", encoding="utf-8") as f:
        f.write(jsx_final)

    # 4. Run
    try:
        ps = win32com.client.GetActiveObject("Photoshop.Application")
        print("\n--- REPRO TEST ---")
        print(f"Input PSD Px: x={b_psd.x:.2f}, y={b_psd.y:.2f}, w={b_psd.w:.2f}, h={b_psd.h:.2f}, font={b_psd.computed_font_size:.2f}")
        
        result_str = ps.DoJavaScript(jsx_final)
        print(f"RAW RESULT: {result_str}")
        
        if result_str and "|" in str(result_str):
            px, py, pw, ph, psz = result_str.split("|")
            print(f"\n--- PHOTOSHOP METRICS ---")
            print(f"Output PS Px: {px}, {py}, {pw}, {ph}, font={psz}")
            
            mag = float(px) / b_psd.x
            mag_font = float(psz) / b_psd.computed_font_size
            print(f"Pos Magnification: {mag:.2f}x")
            print(f"Font Magnification: {mag_font:.2f}x")
        else:
            print("Failed to get metrics. Check Photoshop for errors.")
            
    except Exception as e:
        print(f"COM ERROR: {e}")

if __name__ == "__main__":
    repro_test()
