from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.text_detector.detector import DEFAULT_SEGMENT_MODEL, YoloTextDetector
from tests.experimental_psd_txt_superellipse_preview import (
    export_bottom_layer,
    list_page_stems,
    parse_txt_metadata,
)
from tests.experimental_sam_text_segmentation_preview import (
    clamp_box_xyxy,
    detect_chars_in_bubble,
    load_mobile_sam,
    run_sam_for_chars,
    union_yolo_masks,
)


@dataclass
class BubblePrompts:
    id: int
    class_name: str
    bbox: tuple[int, int, int, int]
    chars: list[dict]
    yolo_area: int
    yolo_seconds: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark current YOLO text segmentation vs MobileSAM mask refinement.")
    parser.add_argument("--inputs", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--pages", nargs="*", default=None)
    parser.add_argument("--limit-pages", type=int, default=0)
    parser.add_argument("--segment-model", default=str(PROJECT_ROOT / DEFAULT_SEGMENT_MODEL))
    parser.add_argument("--sam-checkpoint", default=str(PROJECT_ROOT / "manhwa_models" / "mobile_sam.pt"))
    parser.add_argument("--conf", type=float, default=0.05)
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def sync(device: str) -> None:
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


def reset_cuda_peak(device: str) -> None:
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def cuda_stats(device: str) -> dict:
    if not device.startswith("cuda") or not torch.cuda.is_available():
        return {}
    sync(device)
    return {
        "allocated_mb": round(torch.cuda.memory_allocated() / 1024**2, 1),
        "reserved_mb": round(torch.cuda.memory_reserved() / 1024**2, 1),
        "peak_allocated_mb": round(torch.cuda.max_memory_allocated() / 1024**2, 1),
        "peak_reserved_mb": round(torch.cuda.max_memory_reserved() / 1024**2, 1),
        "nvidia_smi_process_mb": query_nvidia_smi_process_mb(),
    }


def query_nvidia_smi_process_mb() -> int | None:
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,used_memory",
                "--format=csv,noheader,nounits",
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except Exception:
        return None

    pid = str(os.getpid())
    for line in result.stdout.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) >= 2 and parts[0] == pid:
            try:
                return int(parts[1])
            except ValueError:
                return None
    return None


def safe_slug(path: Path) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in path.name).strip("_") or "input"


def page_paths(inputs: list[str], pages: list[str] | None, limit_pages: int) -> list[tuple[Path, str]]:
    paths: list[tuple[Path, str]] = []
    for raw in inputs:
        input_dir = Path(raw)
        stems = list_page_stems(input_dir, pages)
        if limit_pages > 0:
            stems = stems[:limit_pages]
        for stem in stems:
            if (input_dir / f"{stem}.psd").exists() and (input_dir / f"{stem}.txt").exists():
                paths.append((input_dir, stem))
    return paths


def strip_char_det(det: dict) -> dict:
    clean = {
        "x": int(round(det["x"])),
        "y": int(round(det["y"])),
        "w": int(round(det["w"])),
        "h": int(round(det["h"])),
        "confidence": float(det.get("confidence", 0.0)),
    }
    return clean


def run_yolo_stage(args: argparse.Namespace, paths: list[tuple[Path, str]], output_root: Path) -> tuple[dict, dict]:
    reset_cuda_peak(args.device)
    t0 = time.perf_counter()
    detector = YoloTextDetector(
        segment_model_path=args.segment_model,
        use_gpu=args.device.startswith("cuda"),
        use_refinement=False,
    )
    sync(args.device)
    load_seconds = time.perf_counter() - t0
    load_cuda = cuda_stats(args.device)

    stage = {
        "name": "current_yolo_seg",
        "model_path": args.segment_model,
        "model_size_mb": round(Path(args.segment_model).stat().st_size / 1024**2, 1),
        "load_seconds": round(load_seconds, 4),
        "load_cuda": load_cuda,
        "pages": [],
    }
    prompts_by_page: dict[str, dict] = {}

    total_seconds = 0.0
    total_bubbles = 0
    total_chars = 0
    total_area = 0
    for input_dir, stem in paths:
        psd_path = input_dir / f"{stem}.psd"
        txt_path = input_dir / f"{stem}.txt"
        original_path = output_root / "originals" / safe_slug(input_dir.parent) / safe_slug(input_dir) / f"{stem}.png"
        original_path.parent.mkdir(parents=True, exist_ok=True)
        page_bgr = export_bottom_layer(psd_path, original_path)
        page_h, page_w = page_bgr.shape[:2]
        bubbles = parse_txt_metadata(txt_path)
        page_seconds = 0.0
        page_chars = 0
        page_area = 0
        page_bubbles: list[BubblePrompts] = []
        for bubble in bubbles:
            sync(args.device)
            t1 = time.perf_counter()
            char_dets = detect_chars_in_bubble(detector, page_bgr, bubble, args.conf, args.iou)
            sync(args.device)
            elapsed = time.perf_counter() - t1
            yolo_area = int(np.count_nonzero(union_yolo_masks((page_h, page_w), char_dets)))
            clean_chars = [strip_char_det(det) for det in char_dets]
            page_bubbles.append(
                BubblePrompts(
                    id=int(bubble.id),
                    class_name=bubble.class_name,
                    bbox=(int(bubble.x), int(bubble.y), int(bubble.w), int(bubble.h)),
                    chars=clean_chars,
                    yolo_area=yolo_area,
                    yolo_seconds=elapsed,
                )
            )
            page_seconds += elapsed
            page_chars += len(clean_chars)
            page_area += yolo_area

        key = f"{input_dir}|{stem}"
        prompts_by_page[key] = {
            "input": str(input_dir),
            "stem": stem,
            "shape": [page_h, page_w],
            "bubbles": [asdict(row) for row in page_bubbles],
        }
        stage["pages"].append(
            {
                "input": str(input_dir),
                "stem": stem,
                "bubbles": len(page_bubbles),
                "chars": page_chars,
                "mask_area": page_area,
                "seconds": round(page_seconds, 4),
                "seconds_per_bubble": round(page_seconds / len(page_bubbles), 4) if page_bubbles else 0,
                "seconds_per_char": round(page_seconds / page_chars, 5) if page_chars else 0,
            }
        )
        total_seconds += page_seconds
        total_bubbles += len(page_bubbles)
        total_chars += page_chars
        total_area += page_area
        print(f"[bench] YOLO {input_dir.name}/{stem}: {page_seconds:.3f}s, bubbles={len(page_bubbles)}, chars={page_chars}", flush=True)

    stage["total"] = {
        "pages": len(paths),
        "bubbles": total_bubbles,
        "chars": total_chars,
        "mask_area": total_area,
        "inference_seconds": round(total_seconds, 4),
        "seconds_per_page": round(total_seconds / len(paths), 4) if paths else 0,
        "seconds_per_bubble": round(total_seconds / total_bubbles, 4) if total_bubbles else 0,
        "seconds_per_char": round(total_seconds / total_chars, 5) if total_chars else 0,
    }
    stage["final_cuda"] = cuda_stats(args.device)
    del detector
    gc.collect()
    reset_cuda_peak(args.device)
    return stage, prompts_by_page


def run_mobile_sam_stage(args: argparse.Namespace, paths: list[tuple[Path, str]], prompts_by_page: dict, output_root: Path) -> dict:
    reset_cuda_peak(args.device)
    t0 = time.perf_counter()
    predictor = load_mobile_sam(Path(args.sam_checkpoint), args.device)
    sync(args.device)
    load_seconds = time.perf_counter() - t0
    load_cuda = cuda_stats(args.device)

    stage = {
        "name": "mobile_sam_mask_only_after_yolo_prompts",
        "model_path": args.sam_checkpoint,
        "model_size_mb": round(Path(args.sam_checkpoint).stat().st_size / 1024**2, 1),
        "load_seconds": round(load_seconds, 4),
        "load_cuda": load_cuda,
        "pages": [],
    }

    total_seconds = 0.0
    total_bubbles = 0
    total_chars = 0
    total_area = 0
    for input_dir, stem in paths:
        key = f"{input_dir}|{stem}"
        prompt_page = prompts_by_page[key]
        psd_path = input_dir / f"{stem}.psd"
        original_path = output_root / "originals_mobile" / safe_slug(input_dir.parent) / safe_slug(input_dir) / f"{stem}.png"
        original_path.parent.mkdir(parents=True, exist_ok=True)
        page_bgr = export_bottom_layer(psd_path, original_path)
        page_h, page_w = page_bgr.shape[:2]
        page_seconds = 0.0
        page_chars = 0
        page_area = 0
        for bubble in prompt_page["bubbles"]:
            x, y, bw, bh = bubble["bbox"]
            x1, y1, x2, y2 = clamp_box_xyxy((x, y, x + bw, y + bh), page_w, page_h, pad=8)
            crop_bgr = page_bgr[y1:y2, x1:x2]
            sync(args.device)
            t1 = time.perf_counter()
            sam_local = run_sam_for_chars(predictor, crop_bgr, (x1, y1), bubble["chars"], args.device)
            sync(args.device)
            elapsed = time.perf_counter() - t1
            page_seconds += elapsed
            page_chars += len(bubble["chars"])
            page_area += int(np.count_nonzero(sam_local))

        stage["pages"].append(
            {
                "input": str(input_dir),
                "stem": stem,
                "bubbles": len(prompt_page["bubbles"]),
                "chars": page_chars,
                "mask_area": page_area,
                "seconds": round(page_seconds, 4),
                "seconds_per_bubble": round(page_seconds / len(prompt_page["bubbles"]), 4) if prompt_page["bubbles"] else 0,
                "seconds_per_char": round(page_seconds / page_chars, 5) if page_chars else 0,
            }
        )
        total_seconds += page_seconds
        total_bubbles += len(prompt_page["bubbles"])
        total_chars += page_chars
        total_area += page_area
        print(f"[bench] MobileSAM {input_dir.name}/{stem}: {page_seconds:.3f}s, bubbles={len(prompt_page['bubbles'])}, chars={page_chars}", flush=True)

    stage["total"] = {
        "pages": len(paths),
        "bubbles": total_bubbles,
        "chars": total_chars,
        "mask_area": total_area,
        "inference_seconds": round(total_seconds, 4),
        "seconds_per_page": round(total_seconds / len(paths), 4) if paths else 0,
        "seconds_per_bubble": round(total_seconds / total_bubbles, 4) if total_bubbles else 0,
        "seconds_per_char": round(total_seconds / total_chars, 5) if total_chars else 0,
    }
    stage["final_cuda"] = cuda_stats(args.device)
    del predictor
    gc.collect()
    reset_cuda_peak(args.device)
    return stage


def main() -> None:
    args = parse_args()
    output_root = Path(args.output)
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "originals").mkdir(parents=True, exist_ok=True)
    (output_root / "originals_mobile").mkdir(parents=True, exist_ok=True)

    paths = page_paths(args.inputs, args.pages, args.limit_pages)
    yolo_stage, prompts_by_page = run_yolo_stage(args, paths, output_root)
    mobile_stage = run_mobile_sam_stage(args, paths, prompts_by_page, output_root)

    report = {
        "device": args.device,
        "inputs": args.inputs,
        "pages": [{"input": str(input_dir), "stem": stem} for input_dir, stem in paths],
        "stages": [yolo_stage, mobile_stage],
        "pipeline_total_if_mobile_sam_uses_yolo_prompts": {
            "inference_seconds": round(yolo_stage["total"]["inference_seconds"] + mobile_stage["total"]["inference_seconds"], 4),
            "seconds_per_page": round(
                (yolo_stage["total"]["inference_seconds"] + mobile_stage["total"]["inference_seconds"]) / len(paths),
                4,
            )
            if paths
            else 0,
            "seconds_per_bubble": round(
                (yolo_stage["total"]["inference_seconds"] + mobile_stage["total"]["inference_seconds"])
                / max(1, yolo_stage["total"]["bubbles"]),
                4,
            ),
        },
    }
    summary_path = output_root / "benchmark_summary.json"
    summary_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[bench] summary -> {summary_path}", flush=True)


if __name__ == "__main__":
    main()
