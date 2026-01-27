# --- ПРАВИЛЬНЫЙ ПОРЯДОК ИМПОРТОВ ---
import os
# 1. Сначала Torch (через YOLO), чтобы он занял свои DLL
from ultralytics import YOLO

# 2. Потом все остальное
import cv2
import numpy as np
import time
from paddleocr import PaddleOCR

# НАСТРОЙКИ
IMAGE_PATH = r"C:\Users\1\PycharmProjects\ManhwaHelperUI\tests\temp_scan.png"
MODEL_YOLO_PATH = r"C:\Users\1\PycharmProjects\ManhwaHelperUI\manhwa_models\manhwa_detect_v4_medium.pt"
DEBUG_DIR = r"C:\Users\1\PycharmProjects\ManhwaHelperUI\tests\debug_paddle"


def run_paddle_bench():
    print("=== PADDLE-ONLY BENCHMARK ===")
    os.makedirs(DEBUG_DIR, exist_ok=True)

    # 1. Инициализация (Одна модель делает всё: и детект строк, и чтение)
    # use_angle_cls=True помогает если текст чуть под наклоном
    # det_db_thresh=0.3 - порог детекции (можно снизить до 0.1 если пропускает текст)
    # det_db_box_thresh=0.5 - порог боксов
    ocr = PaddleOCR(lang='korean', use_angle_cls=True, show_log=False)

    # 2. YOLO
    yolo = YOLO(MODEL_YOLO_PATH)

    # 3. Картинка
    img_bgr = cv2.imread(IMAGE_PATH)
    if img_bgr is None: return

    # 4. Поиск бабблов
    results = yolo(img_bgr, verbose=False)[0]
    bubbles = []
    for box in results.boxes.data.cpu().numpy():
        x1, y1, x2, y2, conf, cls = box
        if conf < 0.3: continue
        bubbles.append((int(x1), int(y1), int(x2 - x1), int(y2 - y1)))
    bubbles.sort(key=lambda b: b[1])

    print(f"Found {len(bubbles)} bubbles.")

    for i, (bx, by, bw, bh) in enumerate(bubbles):
        # Кроп баббла
        bubble_img = img_bgr[by:by + bh, bx:bx + bw]
        if bubble_img.size == 0: continue

        # --- PADDLE DET + REC ---
        # Он сам найдет строки и прочитает их
        start_t = time.time()
        result = ocr.ocr(bubble_img, cls=True)

        full_text = []

        # Визуализация
        debug_img = bubble_img.copy()

        if result and result[0]:
            for line in result[0]:
                # line = [ [[x1,y1], [x2,y2], ...], (text, score) ]
                coords = line[0]
                text, score = line[1]

                if score > 0.5:
                    full_text.append(text)

                    # Рисуем бокс
                    pts = np.array(coords, np.int32).reshape((-1, 1, 2))
                    cv2.polylines(debug_img, [pts], True, (0, 0, 255), 2)

        print(f"Bubble #{i + 1}: {' '.join(full_text)}")

        # Сохраняем отладку
        cv2.imwrite(f"{DEBUG_DIR}/bubble_{i + 1}_paddle.png", debug_img)


if __name__ == "__main__":
    run_paddle_bench()
