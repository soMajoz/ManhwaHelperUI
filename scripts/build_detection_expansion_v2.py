from __future__ import annotations

import json
import math
import os
import shutil
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    import torch
    _original_torch_load = torch.load

    def _safe_load_wrapper(*args, **kwargs):
        if "weights_only" not in kwargs:
            kwargs["weights_only"] = False
        return _original_torch_load(*args, **kwargs)

    torch.load = _safe_load_wrapper
except Exception:
    torch = None

try:
    import ultralytics.utils.loss

    class _DummyLoss:
        def __init__(self, *args, **kwargs):
            pass

        def __call__(self, *args, **kwargs):
            return 0

    if not hasattr(ultralytics.utils.loss, "DFLoss"):
        from ultralytics.nn.modules import DFL

        ultralytics.utils.loss.DFLoss = DFL
    for loss_name in ["BCEDiceLoss", "FocalLoss", "VarifocalLoss", "KeypointLoss", "MultiChannelDiceLoss"]:
        if not hasattr(ultralytics.utils.loss, loss_name):
            setattr(ultralytics.utils.loss, loss_name, _DummyLoss)
except Exception:
    pass

from ultralytics import YOLO

from utils.detector import BubbleDetector
from core.text_detector.detector import YoloTextDetector


OUTPUT_ROOT = Path(r"D:\detect_bubble_dataset")
BASE_ROOT = OUTPUT_ROOT / "original_roboflow_api"
EXPANDED_ROOT = OUTPUT_ROOT / "expanded_detection_v2"
SELECTED_UPDATES_ROOT = OUTPUT_ROOT / "selected_updates_v2"
SPEECH_HOLDOUT_ROOT = OUTPUT_ROOT / "speech_holdout_from_updates_v2"
PROBLEM_SELECTED_ROOT = OUTPUT_ROOT / "problem_candidates_v2" / "selected"
PROBLEM_SPEECH_HOLDOUT_ROOT = OUTPUT_ROOT / "problem_candidates_v2" / "speech_holdout"
HARD_NEGATIVE_ROOT = OUTPUT_ROOT / "hard_negatives_v2"
LOCAL_UPDATES_ROOT = REPO_ROOT / "dataset_updates"
PROBLEM_PAGES_ROOT = Path(r"C:\Users\1\Desktop\datasetupd [stitched](RGB)(noise)(Level3)")
MODEL_PATH = REPO_ROOT / "manhwa_models" / "manhwa_detect_v4_medium.pt"

CLASS_NAMES_12 = [
    "background",
    "logo",
    "logo_end",
    "radio",
    "screams",
    "sfx",
    "speech",
    "speech_background",
    "square",
    "system",
    "thought",
    "watermark",
]

OLD_LOCAL_TO_UNIFIED = {
    0: 0,
    1: 1,
    2: 2,
    3: 3,
    4: 4,
    5: 6,
    6: 7,
    7: 8,
    8: 9,
    9: 10,
}

MODEL_10_TO_UNIFIED = {
    0: 0,
    1: 1,
    2: 2,
    3: 3,
    4: 4,
    5: 6,
    6: 7,
    7: 8,
    8: 9,
    9: 10,
}

ABS_MIN_SIDE = 22.0
ABS_MIN_AREA = 900.0
REL_MIN_AREA = 0.0025
SMART_CROP_SIZE = 1280
CROP_MARGIN = 56
GROUP_LINK_MARGIN = 44
TEXT_MIN_DETECTIONS = 1
BATCH_SIZE = 16
CONF_THRESHOLD = 0.10
IOU_THRESHOLD = 0.50


def log(msg: str) -> None:
    print(f"[expand-detection-v2] {msg}", flush=True)


def ensure_clean_dirs(paths: Iterable[Path]) -> None:
    for path in paths:
        if path.exists():
            shutil.rmtree(path)
        path.mkdir(parents=True, exist_ok=True)


def file_sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def deterministic_ratio_from_text(text: str) -> float:
    return int(sha256(text.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF


def deterministic_split_from_sha(sha_value: str) -> str:
    return "val" if int(sha_value[:8], 16) % 100 < 10 else "train"


def yolo_line_from_box(box: "LabelBox", width: int, height: int) -> str:
    cx = (box.x + box.w / 2.0) / float(width)
    cy = (box.y + box.h / 2.0) / float(height)
    nw = box.w / float(width)
    nh = box.h / float(height)
    return f"{box.class_id} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}"


def compute_phash(image_bgr: np.ndarray, size: int = 32, low_size: int = 8) -> int:
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA)
    dct = cv2.dct(np.float32(resized))
    low = dct[:low_size, :low_size]
    values = low.flatten()[1:]
    median = np.median(values) if len(values) else 0
    bits = (low > median).flatten()
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return value


def compute_dhash(image_bgr: np.ndarray, width: int = 9, height: int = 8) -> int:
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (width, height), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    value = 0
    for bit in diff.flatten():
        value = (value << 1) | int(bit)
    return value


def hamming_distance(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def aligned_similarity(image_a: np.ndarray, image_b: np.ndarray) -> tuple[float, float, float]:
    gray_a = cv2.cvtColor(image_a, cv2.COLOR_BGR2GRAY)
    gray_b = cv2.cvtColor(image_b, cv2.COLOR_BGR2GRAY)
    target_size = (256, 256)
    a = cv2.resize(gray_a, target_size, interpolation=cv2.INTER_AREA).astype(np.float32)
    b = cv2.resize(gray_b, target_size, interpolation=cv2.INTER_AREA).astype(np.float32)
    shift, response = cv2.phaseCorrelate(a, b)
    dx, dy = shift
    warp = np.float32([[1, 0, dx], [0, 1, dy]])
    b_aligned = cv2.warpAffine(b, warp, target_size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    diff_score = 1.0 - float(np.mean(np.abs(a - b_aligned)) / 255.0)

    edges_a = cv2.Canny(a.astype(np.uint8), 60, 180)
    edges_b = cv2.Canny(b_aligned.astype(np.uint8), 60, 180)
    inter = np.logical_and(edges_a > 0, edges_b > 0).sum()
    union = np.logical_or(edges_a > 0, edges_b > 0).sum()
    edge_iou = float(inter / union) if union else 1.0
    shift_mag = math.hypot(dx, dy)
    return diff_score, edge_iou, shift_mag + max(0.0, 0.0 if response >= 0 else 10.0)


@dataclass
class LabelBox:
    class_id: int
    x: float
    y: float
    w: float
    h: float
    confidence: float | None = None

    @property
    def class_name(self) -> str:
        return CLASS_NAMES_12[self.class_id]

    @property
    def area(self) -> float:
        return self.w * self.h


@dataclass
class SampleRecord:
    source: str
    source_group: str
    image_path: Path
    boxes: list[LabelBox]
    image_bgr: np.ndarray
    prediction_count: int
    prediction_classes: tuple[str, ...]
    text_detector_hits: int = 0
    fingerprint_sha: str = ""
    phash: int = 0
    dhash: int = 0
    class_signature: tuple[int, ...] = field(default_factory=tuple)
    width: int = 0
    height: int = 0
    keep_reason: str = ""

    def __post_init__(self) -> None:
        self.height, self.width = self.image_bgr.shape[:2]
        if not self.class_signature:
            self.class_signature = tuple(sorted({box.class_id for box in self.boxes}))

    @property
    def primary_class_name(self) -> str:
        counts = Counter(box.class_name for box in self.boxes)
        return counts.most_common(1)[0][0] if counts else "none"

    @property
    def is_pure_speech(self) -> bool:
        return bool(self.boxes) and all(box.class_name == "speech" for box in self.boxes)


class NearDuplicateIndex:
    def __init__(self) -> None:
        self.by_signature: dict[tuple[int, ...], list[SampleRecord]] = defaultdict(list)

    def is_duplicate(self, candidate: SampleRecord) -> bool:
        for existing in self.by_signature[candidate.class_signature]:
            if candidate.fingerprint_sha == existing.fingerprint_sha:
                return True
            if abs(candidate.width - existing.width) > 96 or abs(candidate.height - existing.height) > 96:
                continue
            if hamming_distance(candidate.phash, existing.phash) > 10 and hamming_distance(candidate.dhash, existing.dhash) > 12:
                continue
            diff_score, edge_iou, shift_mag = aligned_similarity(candidate.image_bgr, existing.image_bgr)
            if diff_score >= 0.965 and edge_iou >= 0.72 and shift_mag <= 24.0:
                return True
        return False

    def add(self, sample: SampleRecord) -> None:
        self.by_signature[sample.class_signature].append(sample)


def load_base_class_counts() -> Counter[str]:
    metadata_path = BASE_ROOT / "metadata.json"
    data = json.loads(metadata_path.read_text(encoding="utf-8"))
    return Counter(data["class_counts"])


def keep_ratio_for_class_counts(base_counts: Counter[str]) -> dict[str, float]:
    ratios: dict[str, float] = {}
    for class_name in CLASS_NAMES_12:
        count = base_counts.get(class_name, 0)
        if class_name == "speech":
            ratios[class_name] = 0.30
        elif count >= 700:
            ratios[class_name] = 0.45
        elif count >= 300:
            ratios[class_name] = 0.65
        elif count >= 150:
            ratios[class_name] = 0.85
        else:
            ratios[class_name] = 1.0
    return ratios


def parse_yolo_labels(path: Path, remap: dict[int, int]) -> list[LabelBox]:
    image = cv2.imread(str(path))
    if image is None:
        return []
    height, width = image.shape[:2]
    txt_path = path.with_suffix(".txt")
    if not txt_path.exists():
        return []
    raw = txt_path.read_text(encoding="utf-8", errors="ignore").strip()
    if not raw:
        return []
    boxes: list[LabelBox] = []
    for line in raw.splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        cls_old = int(float(parts[0]))
        cls_id = remap.get(cls_old)
        if cls_id is None:
            continue
        cx, cy, nw, nh = map(float, parts[1:5])
        w = nw * width
        h = nh * height
        x = (cx * width) - w / 2.0
        y = (cy * height) - h / 2.0
        boxes.append(LabelBox(class_id=cls_id, x=x, y=y, w=w, h=h))
    return boxes


def load_update_candidates() -> list[tuple[Path, list[LabelBox]]]:
    candidates: list[tuple[Path, list[LabelBox]]] = []
    image_paths = sorted(
        [
            path
            for pattern in ("*.png", "*.jpg", "*.jpeg")
            for path in LOCAL_UPDATES_ROOT.rglob(pattern)
        ]
    )
    for image_path in image_paths:
        boxes = parse_yolo_labels(image_path, OLD_LOCAL_TO_UNIFIED)
        candidates.append((image_path, boxes))
    return candidates


def load_detector_model() -> YOLO:
    model = YOLO(str(MODEL_PATH))
    return model


def filter_model_boxes(result, width: int, height: int) -> list[LabelBox]:
    filtered: list[LabelBox] = []
    if result.boxes is None:
        return filtered
    xyxy = result.boxes.xyxy.cpu().numpy()
    confs = result.boxes.conf.cpu().numpy()
    clss = result.boxes.cls.cpu().numpy()
    for box_xyxy, conf, cls in zip(xyxy, confs, clss):
        cls_id = MODEL_10_TO_UNIFIED.get(int(cls))
        if cls_id is None:
            continue
        x1, y1, x2, y2 = map(float, box_xyxy)
        w = x2 - x1
        h = y2 - y1
        area = w * h
        if min(w, h) < ABS_MIN_SIDE or area < ABS_MIN_AREA or area / float(width * height) < REL_MIN_AREA:
            continue
        filtered.append(LabelBox(class_id=cls_id, x=x1, y=y1, w=w, h=h, confidence=float(conf)))
    return filtered


def run_model_on_update_candidates(model: YOLO, candidates: list[tuple[Path, list[LabelBox]]]) -> list[SampleRecord]:
    records: list[SampleRecord] = []
    paths = [str(path) for path, _ in candidates]

    for start in range(0, len(paths), BATCH_SIZE):
        batch_paths = paths[start : start + BATCH_SIZE]
        results = model.predict(
            source=batch_paths,
            conf=CONF_THRESHOLD,
            iou=IOU_THRESHOLD,
            imgsz=1280,
            verbose=False,
            device=0 if torch and torch.cuda.is_available() else "cpu",
            stream=False,
        )
        for local_index, result in enumerate(results):
            image_path, manual_boxes = candidates[start + local_index]
            image_bgr = cv2.imread(str(image_path))
            pred_boxes = filter_model_boxes(result, image_bgr.shape[1], image_bgr.shape[0])
            pred_classes = tuple(sorted({box.class_name for box in pred_boxes}))
            records.append(
                SampleRecord(
                    source="dataset_updates",
                    source_group=image_path.parent.name,
                    image_path=image_path,
                    boxes=manual_boxes,
                    image_bgr=image_bgr,
                    prediction_count=len(pred_boxes),
                    prediction_classes=pred_classes,
                )
            )
        processed = min(start + BATCH_SIZE, len(paths))
        if processed % 200 == 0 or processed == len(paths):
            log(f"model pass on dataset_updates: {processed}/{len(paths)}")
    return records


def crop_with_padding(image_bgr: np.ndarray, bounds: tuple[int, int, int, int], fill_value: int = 114) -> tuple[np.ndarray, tuple[int, int]]:
    x1, y1, x2, y2 = bounds
    h, w = image_bgr.shape[:2]
    pad_left = max(0, -x1)
    pad_top = max(0, -y1)
    pad_right = max(0, x2 - w)
    pad_bottom = max(0, y2 - h)
    crop = image_bgr[max(0, y1) : min(h, y2), max(0, x1) : min(w, x2)].copy()
    if pad_left or pad_top or pad_right or pad_bottom:
        crop = cv2.copyMakeBorder(
            crop,
            pad_top,
            pad_bottom,
            pad_left,
            pad_right,
            cv2.BORDER_CONSTANT,
            value=(fill_value, fill_value, fill_value),
        )
    return crop, (pad_left, pad_top)


def text_detector_hits(text_detector: YoloTextDetector, image_bgr: np.ndarray, box: LabelBox) -> int:
    x1 = int(box.x) - CROP_MARGIN
    y1 = int(box.y) - CROP_MARGIN
    x2 = int(box.x + box.w) + CROP_MARGIN
    y2 = int(box.y + box.h) + CROP_MARGIN
    crop, _ = crop_with_padding(image_bgr, (x1, y1, x2, y2))
    detections = text_detector.detect(crop, is_crop=True)
    return len(detections)


def detections_from_page(detector: BubbleDetector, image_path: Path) -> list[LabelBox]:
    bubbles = detector.detect(str(image_path))
    image = cv2.imread(str(image_path))
    if image is None:
        return []
    width, height = image.shape[1], image.shape[0]
    out: list[LabelBox] = []
    for bubble in bubbles:
        cls_id = MODEL_10_TO_UNIFIED.get(int(bubble.class_id))
        if cls_id is None:
            continue
        area = bubble.w * bubble.h
        if min(bubble.w, bubble.h) < ABS_MIN_SIDE or area < ABS_MIN_AREA or area / float(width * height) < REL_MIN_AREA:
            continue
        out.append(
            LabelBox(
                class_id=cls_id,
                x=float(bubble.x),
                y=float(bubble.y),
                w=float(bubble.w),
                h=float(bubble.h),
                confidence=float(bubble.confidence),
            )
        )
    return out


def group_boxes_for_smart_crops(boxes: list[LabelBox]) -> list[list[LabelBox]]:
    groups: list[list[LabelBox]] = []
    for box in sorted(boxes, key=lambda item: (item.y, item.x)):
        placed = False
        for group in groups:
            xs = [b.x for b in group] + [box.x]
            ys = [b.y for b in group] + [box.y]
            x2s = [b.x + b.w for b in group] + [box.x + box.w]
            y2s = [b.y + b.h for b in group] + [box.y + box.h]
            union_w = max(x2s) - min(xs)
            union_h = max(y2s) - min(ys)
            if union_w <= SMART_CROP_SIZE - 2 * CROP_MARGIN and union_h <= SMART_CROP_SIZE - 2 * CROP_MARGIN:
                expanded = (
                    min(xs) - GROUP_LINK_MARGIN,
                    min(ys) - GROUP_LINK_MARGIN,
                    max(x2s) + GROUP_LINK_MARGIN,
                    max(y2s) + GROUP_LINK_MARGIN,
                )
                existing = (
                    min(b.x for b in group) - GROUP_LINK_MARGIN,
                    min(b.y for b in group) - GROUP_LINK_MARGIN,
                    max(b.x + b.w for b in group) + GROUP_LINK_MARGIN,
                    max(b.y + b.h for b in group) + GROUP_LINK_MARGIN,
                )
                if not (
                    expanded[2] < existing[0]
                    or expanded[0] > existing[2]
                    or expanded[3] < existing[1]
                    or expanded[1] > existing[3]
                ):
                    group.append(box)
                    placed = True
                    break
        if not placed:
            groups.append([box])
    return groups


def make_smart_crop(image_bgr: np.ndarray, boxes: list[LabelBox]) -> tuple[np.ndarray, list[LabelBox]]:
    min_x = min(box.x for box in boxes)
    min_y = min(box.y for box in boxes)
    max_x = max(box.x + box.w for box in boxes)
    max_y = max(box.y + box.h for box in boxes)
    image_h, image_w = image_bgr.shape[:2]

    crop_x1 = max(0, int(math.floor(min_x - CROP_MARGIN)))
    crop_y1 = max(0, int(math.floor(min_y - CROP_MARGIN)))
    crop_x2 = min(image_w, int(math.ceil(max_x + CROP_MARGIN)))
    crop_y2 = min(image_h, int(math.ceil(max_y + CROP_MARGIN)))
    crop = image_bgr[crop_y1:crop_y2, crop_x1:crop_x2].copy()

    remapped: list[LabelBox] = []
    for box in boxes:
        remapped.append(
            LabelBox(
                class_id=box.class_id,
                x=box.x - crop_x1,
                y=box.y - crop_y1,
                w=box.w,
                h=box.h,
                confidence=box.confidence,
            )
        )
    return crop, remapped


def collect_problem_page_samples(detector: BubbleDetector, text_detector: YoloTextDetector) -> list[SampleRecord]:
    page_paths = sorted(PROBLEM_PAGES_ROOT.rglob("*.png"))
    samples: list[SampleRecord] = []
    for page_index, page_path in enumerate(page_paths, start=1):
        image_bgr = cv2.imread(str(page_path))
        if image_bgr is None:
            continue
        detections = detections_from_page(detector, page_path)
        filtered: list[LabelBox] = []
        for box in detections:
            hits = text_detector_hits(text_detector, image_bgr, box)
            if hits >= TEXT_MIN_DETECTIONS:
                filtered.append(box)
        if not filtered:
            continue
        for crop_index, group in enumerate(group_boxes_for_smart_crops(filtered), start=1):
            crop_bgr, remapped_boxes = make_smart_crop(image_bgr, group)
            samples.append(
                SampleRecord(
                    source="stitched_problem",
                    source_group=page_path.parent.name,
                    image_path=page_path,
                    boxes=remapped_boxes,
                    image_bgr=crop_bgr,
                    prediction_count=len(group),
                    prediction_classes=tuple(sorted({box.class_name for box in group})),
                    text_detector_hits=sum(text_detector_hits(text_detector, crop_bgr, box) for box in remapped_boxes),
                )
            )
        if page_index % 10 == 0 or page_index == len(page_paths):
            log(f"stitched pages processed: {page_index}/{len(page_paths)}")
    return samples


def fill_fingerprints(records: list[SampleRecord]) -> None:
    for record in records:
        _, encoded = cv2.imencode(".png", record.image_bgr)
        record.fingerprint_sha = sha256(encoded.tobytes()).hexdigest()
        record.phash = compute_phash(record.image_bgr)
        record.dhash = compute_dhash(record.image_bgr)


def choose_records_for_expansion(
    update_records: list[SampleRecord],
    problem_records: list[SampleRecord],
    base_counts: Counter[str],
) -> tuple[list[SampleRecord], list[SampleRecord], list[SampleRecord]]:
    keep_ratios = keep_ratio_for_class_counts(base_counts)
    selected: list[SampleRecord] = []
    speech_holdout: list[SampleRecord] = []
    hard_negatives: list[SampleRecord] = []
    dedupe = NearDuplicateIndex()

    def maybe_accept(record: SampleRecord) -> None:
        if not record.boxes:
            if record.prediction_count == 0:
                record.keep_reason = "hard_negative_empty"
                if not dedupe.is_duplicate(record):
                    dedupe.add(record)
                    hard_negatives.append(record)
            return

        present_classes = {box.class_name for box in record.boxes}
        per_class_ratios = [keep_ratios.get(name, 1.0) for name in present_classes]
        keep_all = any(ratio >= 0.999 for ratio in per_class_ratios if ratio == 1.0)
        if keep_all:
            decision = True
            record.keep_reason = f"minority_present:{','.join(sorted(present_classes))}"
        else:
            effective_ratio = max(per_class_ratios) if per_class_ratios else 1.0
            basis = f"{record.source}|{record.source_group}|{record.image_path.name}|{sorted(present_classes)}"
            decision = deterministic_ratio_from_text(basis) <= effective_ratio
            record.keep_reason = f"ratio_{effective_ratio:.2f}:{','.join(sorted(present_classes))}"

        if record.is_pure_speech and not decision:
            if not dedupe.is_duplicate(record):
                dedupe.add(record)
                speech_holdout.append(record)
            return
        if not decision:
            return
        if dedupe.is_duplicate(record):
            return
        dedupe.add(record)
        selected.append(record)

    for record in update_records:
        maybe_accept(record)
    for record in problem_records:
        maybe_accept(record)
    return selected, speech_holdout, hard_negatives


def copy_record(record: SampleRecord, root: Path, index: int) -> None:
    root.mkdir(parents=True, exist_ok=True)
    image_dir = root / "images"
    label_dir = root / "labels"
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)

    base_name = f"{index:06d}_{record.source}_{record.source_group}_{Path(record.image_path).stem}"
    image_path = image_dir / f"{base_name}.png"
    label_path = label_dir / f"{base_name}.txt"

    cv2.imwrite(str(image_path), record.image_bgr)
    lines = [yolo_line_from_box(box, record.width, record.height) for box in record.boxes]
    label_path.write_text("\n".join(lines), encoding="utf-8")


def build_final_dataset(base_root: Path, selected: list[SampleRecord]) -> dict[str, Any]:
    ensure_clean_dirs([EXPANDED_ROOT])
    for split in ["train", "val"]:
        (EXPANDED_ROOT / split / "images").mkdir(parents=True, exist_ok=True)
        (EXPANDED_ROOT / split / "labels").mkdir(parents=True, exist_ok=True)

    with (base_root / "metadata.json").open("r", encoding="utf-8") as fh:
        base_metadata = json.load(fh)

    manifest_rows: list[dict[str, Any]] = []
    class_counter: Counter[str] = Counter()
    image_id = 1
    ann_id = 1
    coco_images: list[dict[str, Any]] = []
    coco_annotations: list[dict[str, Any]] = []

    for record_meta in base_metadata["records"]:
        src_img = base_root / "images" / record_meta["local_name"]
        src_lbl = base_root / "labels" / f"{Path(record_meta['local_name']).stem}.txt"
        split = deterministic_split_from_sha(sha256(record_meta["local_name"].encode("utf-8")).hexdigest())
        dst_img = EXPANDED_ROOT / split / "images" / src_img.name
        dst_lbl = EXPANDED_ROOT / split / "labels" / src_lbl.name
        shutil.copy2(src_img, dst_img)
        shutil.copy2(src_lbl, dst_lbl)
        coco_images.append(
            {
                "id": image_id,
                "file_name": f"{split}/images/{dst_img.name}",
                "width": record_meta["width"],
                "height": record_meta["height"],
                "source": "roboflow_original",
            }
        )
        lbl_raw = dst_lbl.read_text(encoding="utf-8").strip()
        if lbl_raw:
            for line in lbl_raw.splitlines():
                cls_id, cx, cy, nw, nh = line.split()
                cls_id = int(cls_id)
                width = record_meta["width"]
                height = record_meta["height"]
                w = float(nw) * width
                h = float(nh) * height
                x = float(cx) * width - w / 2.0
                y = float(cy) * height - h / 2.0
                coco_annotations.append(
                    {
                        "id": ann_id,
                        "image_id": image_id,
                        "category_id": cls_id,
                        "bbox": [x, y, w, h],
                        "area": w * h,
                        "iscrowd": 0,
                    }
                )
                class_counter[CLASS_NAMES_12[cls_id]] += 1
                ann_id += 1
        manifest_rows.append({"source": "roboflow_original", "split": split, "image": dst_img.name})
        image_id += 1

    for idx, record in enumerate(selected, start=1):
        split = deterministic_split_from_sha(record.fingerprint_sha)
        name = f"{idx:06d}_{record.source}_{record.source_group}_{record.image_path.stem}.png"
        dst_img = EXPANDED_ROOT / split / "images" / name
        dst_lbl = EXPANDED_ROOT / split / "labels" / f"{Path(name).stem}.txt"
        cv2.imwrite(str(dst_img), record.image_bgr)
        lines = [yolo_line_from_box(box, record.width, record.height) for box in record.boxes]
        dst_lbl.write_text("\n".join(lines), encoding="utf-8")

        coco_images.append(
            {
                "id": image_id,
                "file_name": f"{split}/images/{dst_img.name}",
                "width": record.width,
                "height": record.height,
                "source": record.source,
                "source_group": record.source_group,
                "keep_reason": record.keep_reason,
            }
        )
        for box in record.boxes:
            coco_annotations.append(
                {
                    "id": ann_id,
                    "image_id": image_id,
                    "category_id": box.class_id,
                    "bbox": [box.x, box.y, box.w, box.h],
                    "area": box.area,
                    "iscrowd": 0,
                }
            )
            class_counter[box.class_name] += 1
            ann_id += 1
        manifest_rows.append({"source": record.source, "split": split, "image": dst_img.name, "reason": record.keep_reason})
        image_id += 1

    coco = {
        "images": coco_images,
        "annotations": coco_annotations,
        "categories": [{"id": idx, "name": name, "supercategory": "bubble"} for idx, name in enumerate(CLASS_NAMES_12)],
    }
    (EXPANDED_ROOT / "_annotations.coco.json").write_text(json.dumps(coco, ensure_ascii=False, indent=2), encoding="utf-8")

    data_yaml = "\n".join(
        [
            f"path: {EXPANDED_ROOT.as_posix()}",
            "train: train/images",
            "val: val/images",
            f"nc: {len(CLASS_NAMES_12)}",
            "names:",
            *[f"  {idx}: {name}" for idx, name in enumerate(CLASS_NAMES_12)],
            "",
        ]
    )
    (EXPANDED_ROOT / "data.yaml").write_text(data_yaml, encoding="utf-8")
    return {
        "images": len(coco_images),
        "annotations": len(coco_annotations),
        "class_counts": dict(class_counter),
        "manifest_rows": manifest_rows,
    }


def export_side_roots(records: list[SampleRecord], root: Path) -> None:
    ensure_clean_dirs([root])
    for idx, record in enumerate(records, start=1):
        copy_record(record, root, idx)


def main() -> int:
    if not BASE_ROOT.exists():
        raise RuntimeError(f"Base dataset not found: {BASE_ROOT}")

    base_counts = load_base_class_counts()
    log(f"base counts: {dict(base_counts)}")

    ensure_clean_dirs(
        [
            SELECTED_UPDATES_ROOT,
            SPEECH_HOLDOUT_ROOT,
            PROBLEM_SELECTED_ROOT,
            PROBLEM_SPEECH_HOLDOUT_ROOT,
            HARD_NEGATIVE_ROOT,
        ]
    )

    log("loading current model")
    model = load_detector_model()
    detector = BubbleDetector(str(MODEL_PATH))
    text_detector = YoloTextDetector(use_gpu=True, use_refinement=False, refiner_type="algo")

    update_candidates = load_update_candidates()
    log(f"dataset_updates files: {len(update_candidates)}")
    update_records = run_model_on_update_candidates(model, update_candidates)
    fill_fingerprints(update_records)

    problem_records = collect_problem_page_samples(detector, text_detector)
    fill_fingerprints(problem_records)

    selected, speech_holdout, hard_negatives = choose_records_for_expansion(update_records, problem_records, base_counts)
    selected_updates = [record for record in selected if record.source == "dataset_updates"]
    selected_problem = [record for record in selected if record.source == "stitched_problem"]
    problem_speech_holdout = [record for record in speech_holdout if record.source == "stitched_problem"]
    update_speech_holdout = [record for record in speech_holdout if record.source == "dataset_updates"]

    export_side_roots(selected_updates, SELECTED_UPDATES_ROOT)
    export_side_roots(update_speech_holdout, SPEECH_HOLDOUT_ROOT)
    export_side_roots(selected_problem, PROBLEM_SELECTED_ROOT)
    export_side_roots(problem_speech_holdout, PROBLEM_SPEECH_HOLDOUT_ROOT)
    export_side_roots(hard_negatives, HARD_NEGATIVE_ROOT)

    final_summary = build_final_dataset(BASE_ROOT, selected)
    summary = {
        "base_counts": dict(base_counts),
        "selected_updates": len(selected_updates),
        "selected_problem": len(selected_problem),
        "speech_holdout_updates": len(update_speech_holdout),
        "speech_holdout_problem": len(problem_speech_holdout),
        "hard_negatives": len(hard_negatives),
        "expanded_images": final_summary["images"],
        "expanded_annotations": final_summary["annotations"],
        "expanded_class_counts": final_summary["class_counts"],
    }
    (OUTPUT_ROOT / "detection_expansion_summary_v2.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    log(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
