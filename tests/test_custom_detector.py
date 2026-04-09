import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import cv2
import numpy as np
import time
from utils.ocr import OCRHandler

# Пути
IMAGE_PATH = r"tests/temp_scan.png"
OUTPUT_DIR = r"tests/debug_custom_detect"

def test_custom_detector():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    print("=== STARTING CUSTOM DETECTOR TEST ===")
    
    # 1. Init OCRHandler with custom detector
    try:
        ocr_handler = OCRHandler(lang='korean', use_gpu=True, use_custom_detector=True)
    except Exception as e:
        print(f"Failed to init OCRHandler: {e}")
        return

    # 2. Load image
    if not os.path.exists(IMAGE_PATH):
        print(f"Image not found: {IMAGE_PATH}")
        return
        
    img = cv2.imread(IMAGE_PATH)
    if img is None:
        print("Failed to load image")
        return
    
    print(f"Loaded image: {img.shape}")

    # 3. Detect text
    start_time = time.time()
    
    # We use return_details=True to get boxes
    text, details = ocr_handler.detect_text(img, return_details=True)
    
    end_time = time.time()
    print(f"Detection took: {end_time - start_time:.2f}s")
    
    print(f"Found text: {text}")
    print(f"Found {len(details)} text blocks")
    
    # 4. Visualize
    vis_img = img.copy()
    
    for i, det in enumerate(details):
        bbox = det['bbox']
        conf = det['confidence']
        txt = det['text']
        
        x, y, w, h = bbox
        
        # Draw rect
        cv2.rectangle(vis_img, (x, y), (x+w, y+h), (0, 255, 0), 2)
        
        # Draw text
        cv2.putText(vis_img, f"{i}: {txt[:10]} ({conf:.2f})", (x, y-5), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        
        # Draw mask if available
        mask = det.get('mask')
        if mask is not None:
            # Color overlay
            color_mask = np.zeros_like(img)
            color_mask[:, :] = (0, 0, 255) # Red
            
            # Resize mask to img size if needed (it should match)
            if mask.shape[:2] != img.shape[:2]:
                mask = cv2.resize(mask, (img.shape[1], img.shape[0]))
                
            # Apply mask to color_mask
            mask_bool = mask > 0
            
            # Blend
            vis_img[mask_bool] = cv2.addWeighted(vis_img[mask_bool], 0.7, color_mask[mask_bool], 0.3, 0).squeeze()

    out_path = os.path.join(OUTPUT_DIR, "result.png")
    cv2.imwrite(out_path, vis_img)
    print(f"Saved result to {out_path}")
    
    # 5. Check if we actually used Custom Detector
    if ocr_handler.custom_detector is None:
        print("[WARNING] Custom detector was NOT used (fallback to Paddle?)")
    else:
        print("[SUCCESS] Custom detector was initialized and used.")

if __name__ == "__main__":
    test_custom_detector()
