import os
import torch
import cv2
import numpy as np
from utils.detector import BubbleDetector

def test_gpu_integration():
    model_path = r"manhwa_models/manhwa_detect_v4_medium.pt"
    if not os.path.exists(model_path):
        print(f"Skipping test: model {model_path} not found.")
        return

    detector = BubbleDetector(model_path)
    
    # Create a dummy large image (or use temp_scan.png if it exists)
    if os.path.exists("temp_scan.png"):
        image_path = "temp_scan.png"
        print(f"Testing with real image: {image_path}")
    else:
        image_path = "test_large.png"
        print(f"Creating dummy large image: {image_path}")
        dummy_img = np.zeros((5000, 2000, 3), dtype=np.uint8)
        cv2.imwrite(image_path, dummy_img)
    
    print("Running detection...")
    try:
        bubbles = detector.detect(image_path)
        print(f"Success! Detected {len(bubbles)} bubbles.")
        
        # Verify no temp files left
        temp_resized = image_path + ".temp_resized.jpg"
        if os.path.exists(temp_resized):
            print(f"FAIL: Temp file {temp_resized} still exists (optimization failed).")
        else:
            print("Verified: No temp file created (SAHI optimization successful).")
            
    except Exception as e:
        print(f"Error during detection: {e}")
        import traceback
        traceback.print_exc()
    finally:
        if not os.path.exists("temp_scan.png") and os.path.exists(image_path):
            os.remove(image_path)

if __name__ == "__main__":
    test_gpu_integration()
