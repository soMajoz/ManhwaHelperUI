import cv2
import numpy as np
import os
from core.text_detector.detector import YoloTextDetector

# Process multiple images
images_to_process = [
    r"debug_ocr/ocr_29647_output.jpg",
    r"debug_ocr/ocr_8311_1_input.png"
]

model_path = r"manhwa_models/manhwa_detect_v4_medium.pt"
segment_path = r"manhwa_models/manhwa_segment_v1_large.pt"

print("Initializing YoloTextDetector...")
detector = YoloTextDetector(
    bubble_model_path=model_path,
    segment_model_path=segment_path,
    use_gpu=True, 
    use_refinement=False 
)

for image_path in images_to_process:
    if not os.path.exists(image_path):
        print(f"Image not found: {image_path}")
        continue

    print(f"Detecting on {image_path}...")
    try:
        # 1. Get raw detections (before merge) to analyze gaps
        # We need to access internal method or duplicate logic?
        # Easier to just modify the merger temporarily or infer from result?
        # Actually detector.detect calls merger internally.
        
        # Let's inspect the process by calling internal methods if possible, 
        # or just run detect and rely on the fact that I can tweak the parameter in the class init?
        
        # Re-init detector with specific threshold for testing if needed
        # detector.merger.space_threshold_multiplier = 1.0 # Verify effect?
        
        detections = detector.detect(image_path, is_crop=True)
        print(f"Found {len(detections)} detection(s).")
        
        # Print bbox info to see if words are split
        for i, det in enumerate(detections):
            print(f"Det {i}: {det['bbox']} Conf: {det['confidence']:.2f}")

        img = cv2.imread(image_path)
        for i, det in enumerate(detections):
            # Draw processed bbox (AABB) in Green
            x, y, w, h = det['bbox']
            cv2.rectangle(img, (x, y), (x+w, y+h), (0, 255, 0), 2)
            
            # Draw rotated_box in Blue
            if det.get('rotated_box'):
                pts = np.array(det['rotated_box'], dtype=np.int32)
                cv2.polylines(img, [pts], True, (255, 0, 0), 2)

        base_name = os.path.splitext(os.path.basename(image_path))[0]
        output_path = f"debug_ocr/{base_name}_result.jpg"
        cv2.imwrite(output_path, img)
        print(f"Saved result to {output_path}")
    except Exception as e:
        print(f"Error processing {image_path}: {e}")
        import traceback
        traceback.print_exc()
