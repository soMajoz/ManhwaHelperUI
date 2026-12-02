import cv2
import numpy as np
import os
from datetime import datetime


def save_training_crop(original_image_path, center_x, center_y, output_root="dataset_updates"):
    """
    Вырезает квадрат 1280x1280 вокруг точки клика, делает letterbox (если вылезли за края)
    и сохраняет в папку с сегодняшней датой.
    """
    if not os.path.exists(original_image_path):
        return None

    # Читаем оригинал
    # Используем imdecode для поддержки русских путей в Windows
    img = cv2.imdecode(np.fromfile(original_image_path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None: return None

    h_img, w_img = img.shape[:2]

    # Размер кропа для дообучения (обычно равен размеру входа сети)
    CROP_SIZE = 1280
    HALF = CROP_SIZE // 2

    # Координаты выреза (могут быть отрицательными)
    x1 = int(center_x - HALF)
    y1 = int(center_y - HALF)
    x2 = x1 + CROP_SIZE
    y2 = y1 + CROP_SIZE

    # Создаем черный холст
    canvas = np.zeros((CROP_SIZE, CROP_SIZE, 3), dtype=np.uint8)

    # Вычисляем пересечение кропа с изображением
    # Координаты на исходном изображении (обрезаем по границам)
    src_x1 = max(0, x1)
    src_y1 = max(0, y1)
    src_x2 = min(w_img, x2)
    src_y2 = min(h_img, y2)

    # Координаты на холсте (куда вставлять)
    dst_x1 = src_x1 - x1
    dst_y1 = src_y1 - y1
    dst_x2 = dst_x1 + (src_x2 - src_x1)
    dst_y2 = dst_y1 + (src_y2 - src_y1)

    # Копируем кусок
    if src_x2 > src_x1 and src_y2 > src_y1:
        crop = img[src_y1:src_y2, src_x1:src_x2]
        canvas[dst_y1:dst_y2, dst_x1:dst_x2] = crop

    # Формируем путь сохранения
    date_str = datetime.now().strftime("%Y-%m-%d")
    save_dir = os.path.join(output_root, f"{date_str}_train")
    os.makedirs(save_dir, exist_ok=True)

    # Имя файла: timestamp + координаты
    timestamp = datetime.now().strftime("%H-%M-%S")
    filename = f"crop_{timestamp}_x{int(center_x)}_y{int(center_y)}.png"
    full_path = os.path.join(save_dir, filename)

    # Сохраняем
    # Используем imencode для русских путей
    is_success, buffer = cv2.imencode(
        ".png",
        canvas,
        [cv2.IMWRITE_PNG_COMPRESSION, 0],
    )
    if is_success:
        with open(full_path, "wb") as f:
            f.write(buffer)

        # БОНУС: Создаем пустой txt файл для разметки (LabelImg style)
        txt_path = full_path.replace(".png", ".txt")
        open(txt_path, 'a').close()

        return full_path

    return None
