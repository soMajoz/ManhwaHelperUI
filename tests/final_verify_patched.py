
import sys
import os
import copy
import win32com.client

# Add project root to sys.path
sys.path.append(r"c:\Users\1\PycharmProjects\ManhwaHelperUI")

from utils.types_struct import BubbleData
from utils.text_presets import TextStyle, full_default_text_style
from infrastructure.photoshop.jsx_generator import JSXScriptGenerator

def final_verify_patched():
    # 1. Setup Data
    ORIG_W = 2300
    TARGET_WIDTH = 720
    PAGE_SCALE = TARGET_WIDTH / float(ORIG_W)
    
    ui_x, ui_y, ui_w, ui_h = 100, 100, 200, 100
    ui_font_size = 30.0
    
    bubble = BubbleData(
        id=999, # New ID
        class_id=0,
        class_name="speech",
        x=ui_x, y=ui_y, w=ui_w, h=ui_h,
        text_content="FINAL PATCHED VERIFY",
        font_family="ArialMT",
        computed_font_size=ui_font_size
    )
    
    # 2. Scale exactly as ExportPSDFolderService does
    b_psd = copy.copy(bubble)
    b_psd.x = bubble.x / PAGE_SCALE
    b_psd.y = bubble.y / PAGE_SCALE
    b_psd.w = max(10.0, bubble.w / PAGE_SCALE)
    b_psd.h = max(10.0, bubble.h / PAGE_SCALE)
    b_psd.computed_font_size = round(bubble.computed_font_size / PAGE_SCALE, 1)
    
    print(f"--- VERIFYING PATCHED CODE ---")
    print(f"Target PSD Pixels: x={b_psd.x:.2f}, w={b_psd.w:.2f}")

    # 3. Generate JSX using ACTUAL codebase
    style = full_default_text_style()
    generator = JSXScriptGenerator()
    jsx_code = generator.generate_text_layer_script(b_psd, style)
    
    # Validation block
    jsx_final = jsx_code.replace("} catch(e)", """
        var bounds = textLayer.bounds;
        var b_w = bounds[2].value - bounds[0].value;
        app.preferences.rulerUnits = Units.PIXELS;
        return bounds[0].value + "|" + b_w + "|" + textLayer.textItem.size.value;
    } catch(e)""")

    # 4. Run
    try:
        ps = win32com.client.GetActiveObject("Photoshop.Application")
        result = ps.DoJavaScript(jsx_final)
        print(f"RESULT FROM PS: {result}")
        
        if result and "|" in str(result):
            rx, rw, rsz = result.split("|")
            print(f"Output Pixels: x={rx}, w={rw}")
            print(f"Ratio x: {float(rx)/b_psd.x:.2f}")
            print(f"Ratio w (visual): {float(rw)/b_psd.w:.2f}")
            
            if abs(float(rx)/b_psd.x - 1.0) < 0.05:
                print("\n[SUCCESS] FIX VERIFIED IN MAIN CODEBASE!")
            else:
                print("\n[FAILED] Still scaling.")
    except Exception as e:
        print(f"ERROR: {e}")

if __name__ == "__main__":
    final_verify_patched()
