import os
import argparse
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from ultralytics import YOLO


IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def is_image(p: Path) -> bool:
    return p.suffix.lower() in IMG_EXTS


def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


def iou_xyxy(a, b):
    # a: (4,), b: (N,4)
    ax1, ay1, ax2, ay2 = a
    bx1 = b[:, 0]
    by1 = b[:, 1]
    bx2 = b[:, 2]
    by2 = b[:, 3]

    inter_x1 = np.maximum(ax1, bx1)
    inter_y1 = np.maximum(ay1, by1)
    inter_x2 = np.minimum(ax2, bx2)
    inter_y2 = np.minimum(ay2, by2)

    inter_w = np.maximum(0.0, inter_x2 - inter_x1)
    inter_h = np.maximum(0.0, inter_y2 - inter_y1)
    inter = inter_w * inter_h

    area_a = np.maximum(0.0, ax2 - ax1) * np.maximum(0.0, ay2 - ay1)
    area_b = np.maximum(0.0, bx2 - bx1) * np.maximum(0.0, by2 - by1)
    union = area_a + area_b - inter + 1e-9
    return inter / union


def nms_class_aware(boxes, scores, classes, iou_thr=0.5):
    # boxes: (N,4), scores:(N,), classes:(N,)
    if len(boxes) == 0:
        return np.array([], dtype=np.int64)

    keep = []
    idxs = np.argsort(scores)[::-1]

    while idxs.size > 0:
        i = idxs[0]
        keep.append(i)

        rest = idxs[1:]
        if rest.size == 0:
            break

        same_cls = classes[rest] == classes[i]
        rest_same = rest[same_cls]
        rest_diff = rest[~same_cls]

        if rest_same.size > 0:
            ious = iou_xyxy(boxes[i], boxes[rest_same])
            rest_same = rest_same[ious < iou_thr]

        idxs = np.concatenate([rest_same, rest_diff])

    return np.array(keep, dtype=np.int64)


def iter_tiles(h, tile_h, stride_y, offset_y):
    # yields (tile_index, tiles_count, y0, y1)
    if h <= tile_h:
        yield 0, 1, 0, h
        return

    y_starts = list(range(offset_y, h, stride_y))
    # гарантируем, что последний тайл "прижмется" к низу, чтобы покрыть хвост
    if y_starts[-1] + tile_h < h:
        y_starts.append(h - tile_h)

    # убираем дубликаты и сортируем
    y_starts = sorted(set([max(0, min(y, h - tile_h)) for y in y_starts]))

    tiles_count = len(y_starts)
    for ti, y0 in enumerate(y_starts):
        y1 = min(h, y0 + tile_h)
        yield ti, tiles_count, y0, y1


def filter_border_boxes_xyxy(boxes, tile_h, tile_index, tiles_count, margin=32):
    # boxes: (N,4) in tile coords
    if boxes.size == 0:
        return boxes

    y1 = boxes[:, 1]
    y2 = boxes[:, 3]

    touch_top = y1 <= margin
    touch_bot = y2 >= (tile_h - margin)

    # верхнюю границу разрешаем только первому тайлу
    drop_top = touch_top & (tile_index != 0)
    # нижнюю границу разрешаем только последнему тайлу
    drop_bot = touch_bot & (tile_index != tiles_count - 1)

    keep_mask = ~(drop_top | drop_bot)
    return boxes[keep_mask], keep_mask


def detect_with_two_passes(
    model: YOLO,
    img_bgr: np.ndarray,
    tile_w=2300,
    tile_h=1280,
    overlap_y=0.35,
    conf=0.25,
    iou_merge=0.5,
    border_margin=32,
):
    h, w = img_bgr.shape[:2]

    stride_y = max(1, int(tile_h * (1.0 - overlap_y)))
    offsets = [0, stride_y // 2]  # второй проход со сдвигом

    all_boxes = []
    all_scores = []
    all_classes = []

    for pass_id, off in enumerate(offsets):
        for ti, tc, y0, y1 in iter_tiles(h, tile_h, stride_y, off):
            x0 = 0
            x1 = min(w, tile_w)  # у вас ширина страницы 2300, но на всякий случай
            tile = img_bgr[y0:y1, x0:x1]

            # YOLO inference
            res = model.predict(tile, conf=conf, verbose=False)[0]
            if res.boxes is None or len(res.boxes) == 0:
                continue

            boxes = res.boxes.xyxy.cpu().numpy()  # tile coords
            scores = res.boxes.conf.cpu().numpy()
            classes = res.boxes.cls.cpu().numpy().astype(np.int32)

            # border filter (по вертикали тайла)
            boxes_f, keep_mask = filter_border_boxes_xyxy(
                boxes, tile_h=(y1 - y0), tile_index=ti, tiles_count=tc, margin=border_margin
            )
            if boxes_f.size == 0:
                continue
            scores_f = scores[keep_mask]
            classes_f = classes[keep_mask]

            # to global coords
            boxes_f[:, [0, 2]] += x0
            boxes_f[:, [1, 3]] += y0

            all_boxes.append(boxes_f)
            all_scores.append(scores_f)
            all_classes.append(classes_f)

    if not all_boxes:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.int32)

    boxes = np.concatenate(all_boxes, axis=0)
    scores = np.concatenate(all_scores, axis=0)
    classes = np.concatenate(all_classes, axis=0)

    keep = nms_class_aware(boxes, scores, classes, iou_thr=iou_merge)
    return boxes[keep], scores[keep], classes[keep]


def draw_dets(img_bgr, boxes, scores, classes, names):
    out = img_bgr.copy()
    for (x1, y1, x2, y2), sc, cl in zip(boxes, scores, classes):
        x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])
        label = names.get(int(cl), f"cls_{int(cl)}")
        text = f"{label} {sc:.2f}"

        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 0), 2)
        # подпись у верхнего левого угла
        tx, ty = x1, max(0, y1 - 6)
        cv2.putText(out, text, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(out, text, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1, cv2.LINE_AA)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_dir", required=True, help="Папка со сканами (рекурсивно).")
    ap.add_argument("--model", required=True, help="Путь к YOLO .pt (ваша модель бабблов).")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou_merge", type=float, default=0.5)
    ap.add_argument("--tile_w", type=int, default=2300)
    ap.add_argument("--tile_h", type=int, default=1280)
    ap.add_argument("--overlap_y", type=float, default=0.35)
    ap.add_argument("--border_margin", type=int, default=32)
    args = ap.parse_args()

    in_dir = Path(args.input_dir)
    out_dir = Path(str(in_dir) + "_output")
    ensure_dir(out_dir)

    model = YOLO(args.model)
    names = model.names if isinstance(model.names, dict) else {i: n for i, n in enumerate(model.names)}

    images = [p for p in in_dir.rglob("*") if p.is_file() and is_image(p)]
    if not images:
        print(f"No images found in: {in_dir}")
        return

    for p in tqdm(images, desc="Processing"):
        rel = p.relative_to(in_dir)
        out_path = out_dir / rel
        ensure_dir(out_path.parent)

        img = cv2.imread(str(p))
        if img is None:
            continue

        boxes, scores, classes = detect_with_two_passes(
            model=model,
            img_bgr=img,
            tile_w=args.tile_w,
            tile_h=args.tile_h,
            overlap_y=args.overlap_y,
            conf=args.conf,
            iou_merge=args.iou_merge,
            border_margin=args.border_margin,
        )

        vis = draw_dets(img, boxes, scores, classes, names)
        cv2.imwrite(str(out_path), vis)


if __name__ == "__main__":
    main()
