import cv2
import os
import sys
import json

# Add project root to path
sys.path.append(os.getcwd())

from utils.style_detection import StyleDetector

def main():
    test_files = [
        # Filename,                                      Ref ID for logs
        ("debug_ocr/ocr_71846_input.jpg",               "Ex1"), # Normal
        ("debug_ocr/ocr_64007_input.jpg",               "Ex2"), # Stroke + Glow
        ("debug_ocr/ocr_32979_input.jpg",               "Ex3"), # Gradient
        ("debug_ocr/ocr_32611_input.jpg",               "Ex4"), # White
        ("debug_ocr/ocr_48345_input.jpg",               "Ex5"), # Gradient
        ("debug_ocr/ocr_94663_input.jpg",               "Ex6"), # Gradient Reverse
        ("debug_ocr/ocr_59403_input.jpg",               "Ex7"), # Gradient + Stroke
    ]

    detector = StyleDetector(use_ocr=False) # Use CV-only mode as default

    results = {}

    print(f"{'ID':<5} | {'File':<30} | {'Status':<10}")
    print("-" * 60)

    for rel_path, ref_id in test_files:
        abs_path = os.path.abspath(rel_path)
        
        if not os.path.exists(abs_path):
            print(f"{ref_id:<5} | {rel_path:<30} | MISSING")
            continue
            
        img = cv2.imread(abs_path)
        if img is None:
            print(f"{ref_id:<5} | {rel_path:<30} | LOAD FAIL")
            continue

        h, w = img.shape[:2]
        # Simulate bbox as entire image for these crops
        bbox = (0, 0, w, h)
        
        try:
            res = detector.detect_styles(img, bbox)
            results[rel_path] = res
            print(f"{ref_id:<5} | {rel_path:<30} | OK")
        except Exception as e:
            print(f"{ref_id:<5} | {rel_path:<30} | ERROR: {e}")

    print("\n=== RESULTS JSON ===")
    print(json.dumps(results, indent=2))

if __name__ == "__main__":
    main()
