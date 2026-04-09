
import os
import cv2
import numpy as np
from utils.yolo_style_detector import YOLOSegmentStyleDetector, YOLOStyleDetectorConfig

# Expected results from user prompt
# Format: filename: { 'color': ..., 'gradient': bool, 'stroke': color/None, 'glow': color/None }
# Note: For exact color matching we'll use loose comparison or just print the diff.
TEST_CASES = [
    {
        "path": r"C:\Users\1\PycharmProjects\ManhwaHelperUI\debug_ocr\ocr_10012_1_input.png",
        "expected": {"color": "#000000", "gradient": False, "stroke": None, "glow": None}
    },
    {
        "path": r"C:\Users\1\PycharmProjects\ManhwaHelperUI\debug_ocr\ocr_8724_input.jpg",
        "expected": {"color": "#000000", "gradient": False, "stroke": None, "glow": None}
    },
    {
        "path": r"C:\Users\1\PycharmProjects\ManhwaHelperUI\debug_ocr\ocr_8805_input.jpg",
        "expected": {"color": "#000000", "gradient": False, "stroke": None, "glow": None}
    },
    {
        "path": r"C:\Users\1\PycharmProjects\ManhwaHelperUI\debug_ocr\ocr_8999_input.jpg",
        "expected": {"color": "#000000", "gradient": False, "stroke": None, "glow": None}
    },
    {
        "path": r"C:\Users\1\PycharmProjects\ManhwaHelperUI\debug_ocr\ocr_9164_input.jpg",
        "expected": {"color": "#FFFFFF", "gradient": False, "stroke": "#e5796f", "glow": None} # User mentions shadow/double stroke, but let's check basic detection first
    },
    {
        "path": r"C:\Users\1\PycharmProjects\ManhwaHelperUI\debug_ocr\ocr_67249_input.jpg",
        "expected": {"color": "#000000", "gradient": False, "stroke": "#FFFFFF", "glow": None}
    },
    {
        "path": r"C:\Users\1\PycharmProjects\ManhwaHelperUI\debug_ocr\ocr_1120_input.jpg",
        "expected": {"color": "#FFFFFF", "gradient": False, "stroke": "#000000", "glow": "#787d93"}
    },
    {
        "path": r"C:\Users\1\PycharmProjects\ManhwaHelperUI\debug_ocr\ocr_14917_input.jpg",
        "expected": {"color": "#1d91b8", "gradient": False, "stroke": None, "glow": None}
    },
    {
        "path": r"C:\Users\1\PycharmProjects\ManhwaHelperUI\debug_ocr\ocr_14962_input.jpg",
        "expected": {"color": "#fa6060", "gradient": False, "stroke": None, "glow": None}
    },
    {
        "path": r"C:\Users\1\PycharmProjects\ManhwaHelperUI\debug_ocr\ocr_20288_input.jpg",
        "expected": {"color": "gradient", "gradient": True, "stroke": "#FFFFFF", "glow": None} # Gradient c76c67 to 53292a
    },
    {
        "path": r"C:\Users\1\PycharmProjects\ManhwaHelperUI\debug_ocr\ocr_17731_input.jpg",
        "expected": {"color": "#FFFFFF", "gradient": False, "stroke": "#000000", "glow": "#4a5d87"}
    }
]

def hex_dist(h1, h2):
    if not h1 or not h2: return 999
    c1 = tuple(int(h1.lstrip('#')[i:i+2], 16) for i in (0, 2, 4))
    c2 = tuple(int(h2.lstrip('#')[i:i+2], 16) for i in (0, 2, 4))
    return np.mean(np.abs(np.array(c1) - np.array(c2)))

def run_reproduction():
    config = YOLOStyleDetectorConfig(debug_console=False, debug_save_seg=True)
    detector = YOLOSegmentStyleDetector(config=config)
    
    if not detector.is_available:
        print("Detector model not found or libraries missing.")
        return

    print(f"{'FILE':<20} | {'STATUS':<10} | {'DETAILS'}")
    print("-" * 100)

    for case in TEST_CASES:
        path = case["path"]
        fname = os.path.basename(path)
        if not os.path.exists(path):
            print(f"{fname:<20} | MISSING    | File not found")
            continue
            
        img = cv2.imread(path)
        if img is None:
            print(f"{fname:<20} | INVALID    | Could not read image")
            continue
            
        h, w = img.shape[:2]
        # Assume whole image is the bbox since these look like crops
        bbox = (0, 0, w, h)
        
        result = detector.detect_styles(img, bbox)
        
        expected = case["expected"]
        issues = []
        
        # Check Gradient
        is_grad = result.get('gradient', {}).get('enabled', False)
        if is_grad != expected['gradient']:
            issues.append(f"Gradient: exp {expected['gradient']} vs got {is_grad}")
            
        # Check Main Color
        # If gradient is expected, strict main color check might be skipped or checked against gradient colors
        if not expected['gradient']:
            got_color = result.get('text_color')
            if hex_dist(got_color, expected['color']) > 30: # relax tolerance
                 issues.append(f"Color: exp {expected['color']} vs got {got_color}")

        # Check Stroke
        got_stroke = result.get('stroke', {}).get('enabled', False)
        exp_stroke = expected['stroke'] is not None
        if got_stroke != exp_stroke:
             issues.append(f"Stroke: exp {exp_stroke} vs got {got_stroke}")
        elif got_stroke and exp_stroke:
             got_stroke_color = result.get('stroke', {}).get('color')
             if hex_dist(got_stroke_color, expected['stroke']) > 30:
                 issues.append(f"StrokeColor: exp {expected['stroke']} vs got {got_stroke_color}")

        # Check Glow
        got_glow = result.get('glow', {}).get('enabled', False)
        exp_glow = expected['glow'] is not None
        if got_glow != exp_glow:
             issues.append(f"Glow: exp {exp_glow} vs got {got_glow}")
        elif got_glow and exp_glow:
             got_glow_color = result.get('glow', {}).get('color')
             if hex_dist(got_glow_color, expected['glow']) > 30:
                 issues.append(f"GlowColor: exp {expected['glow']} vs got {got_glow_color}")

        status = "FAIL" if issues else "PASS"
        details = "; ".join(issues) if issues else "OK"
        print(f"{fname:<20} | {status:<10} | {details}")
        
if __name__ == "__main__":
    run_reproduction()
