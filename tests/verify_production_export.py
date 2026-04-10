import os
import sys
import re
from typing import List, Dict, Any, Optional
from dataclasses import dataclass

# Add project root
sys.path.append(os.getcwd())

from core.typesetting.style import TypesetTextStyle
from application.services.export_psd_folder_service import ExportPSDFolderService
from infrastructure.photoshop.photoshop_client_adapter import PhotoshopClientAdapter
from utils.types_struct import BubbleData

@dataclass
class MockPage:
    psd_path: str
    scale: float = 1.0 
    y_start: float = 0.0

def run_production_test():
    det_path = r"D:\клин\Восхождение тирана\171\01.txt"
    psd_path = r"D:\клин\Восхождение тирана\171\01.psd"
    dpi = 300.0
    
    # 1. Parse detections
    bubbles = []
    with open(det_path, "r", encoding="utf-8") as f:
        for line in f:
            match = re.match(r"(\d+): x=([\d.]+), y=([\d.]+), w=([\d.]+), h=([\d.]+)", line.strip())
            if match:
                b_id = int(match.group(1))
                bubbles.append(BubbleData(
                    id=b_id, 
                    class_id=0,
                    class_name="speech",
                    x=float(match.group(2)), y=float(match.group(3)),
                    w=float(match.group(4)), h=float(match.group(5)),
                    text_content="Я всё понимаю.\nДавай успокоимся..."
                ))
    
    print(f"Loaded {len(bubbles)} bubbles.")

    # 2. Setup Service
    service = ExportPSDFolderService(psd_folder_service=None)
    
    font_path = "C:\\Windows\\Fonts\\arial.ttf" # Use a real system font for testing
    style = TypesetTextStyle(
        font_path=font_path,
        font_size_pt=35.0, # Large target to test fitting
        leading_percent=120.0
    )
    
    # 3. Connect to PS
    bridge = PhotoshopClientAdapter()
    if not bridge.connect():
        print("Error: PS not connected")
        return
    
    print(f"Opening PSD: {psd_path}")
    os.system(f'start "" "{psd_path}"')
    import time
    time.sleep(3)

    # 4. Typeset using PRODUCTION logic
    for b in bubbles:
        print(f"\n--- Processing Bubble {b.id} ---")
        # Real-world fitting + centering
        service._typeset_bubble(b, style, dpi)
        
        print(f"  Final font size: {b.computed_font_size:.1f} pt")
        
        acc = getattr(b, "auto_centered_coords", None)
        if acc:
            print(f"  Refined Box: y={acc['y']:.1f}, h={acc['h']:.1f}, bl={acc.get('fixed_baseline_px')}")
        
        # 5. Push to PS via fixed bridge
        print(f"  Pushing to Photoshop...")
        bridge.create_text_layer(b, style)

    print("\n[VERIFICATION DONE] Check Photoshop.")

if __name__ == "__main__":
    run_production_test()
