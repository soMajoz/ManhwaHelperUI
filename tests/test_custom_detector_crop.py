
import cv2
import sys
import os
import numpy as np

# Добавляем корневую папку в sys.path
sys.path.append(os.getcwd())

from core.text_detector import YoloTextDetector

def test_crop_detection():
    print("Testing YoloTextDetector with a cropped image...")
    
    detector = YoloTextDetector(use_gpu=True)
    
    # Создаем фейковый кроп (белый фон + текст)
    # В реальности лучше взять реальный кроп, но сгенерируем
    img = np.ones((100, 300, 3), dtype=np.uint8) * 255
    cv2.putText(img, "TEST TEXT", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 0), 2)
    
    # Сохраним для дебага
    cv2.imwrite("tests/debug_crop_input.png", img)
    
    # Запускаем детекцию с явным флагом is_crop=True
    detections = detector.detect(img, is_crop=True)
    
    print(f"Detections found: {len(detections)}")
    for i, d in enumerate(detections):
        print(f"  Det {i}: confidence={d['confidence']:.2f}, bbox={d['bbox']}")
        
    if len(detections) > 0:
        print("SUCCESS: Text detected in crop (using is_crop=True)")
    else:
        print("FAILURE: No text detected in crop")

if __name__ == "__main__":
    test_crop_detection()
