from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from tests.experimental_bubble_boundary_preview import (
    TARGET_CLASSES,
    PAGE_EXTENSIONS,
    biggest_connected_component,
    build_usable_mask,
    clip_rect,
    ensure_odd,
    fill_holes,
    fit_preview,
    get_font,
    list_pages,
    mask_to_rgba,
    refine_outer_mask,
)


FULL_CIRCLE = 2.0 * math.pi


@dataclass
class SuperellipseBubble:
    bubble_id: int
    class_name: str
    confidence: float
    bbox: tuple[int, int, int, int]
    roi_rect: tuple[int, int, int, int]
    outer_mask: np.ndarray
    fit_mask: np.ndarray
    fit_score: float
    exponent_n: float
    sample_count: int
    model_name: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ray-based bubble fitting experiment with candidate-shape selection."
    )
    parser.add_argument("--input", required=True, help="Folder with stitched pages or a single image.")
    parser.add_argument("--output", required=True, help="Folder for preview artifacts.")
    parser.add_argument(
        "--model",
        default=str(Path("manhwa_models") / "manhwa_detect_v4_medium.pt"),
        help="Path to detection model.",
    )
    parser.add_argument("--pages", nargs="*", default=None, help="Optional page filenames.")
    parser.add_argument("--limit-crops", type=int, default=10, help="Max crop cards per page.")
    return parser.parse_args()


def normalize_angle(theta: float) -> float:
    return theta % FULL_CIRCLE


def angular_delta(a: float, b: float) -> float:
    diff = abs(normalize_angle(a) - normalize_angle(b))
    return min(diff, FULL_CIRCLE - diff)


def superellipse_radius(theta: float, a: float, b: float, n_value: float) -> float:
    c = abs(math.cos(theta)) / max(a, 1e-6)
    s = abs(math.sin(theta)) / max(b, 1e-6)
    denom = (c ** n_value) + (s ** n_value)
    if denom <= 0:
        return 0.0
    return denom ** (-1.0 / n_value)


def build_superellipse_polygon(
    center_x: float,
    center_y: float,
    a: float,
    b: float,
    n_value: float,
    num_points: int = 180,
) -> np.ndarray:
    points: list[list[int]] = []
    for i in range(num_points):
        theta = (FULL_CIRCLE * i) / num_points
        radius = superellipse_radius(theta, a, b, n_value)
        px = int(round(center_x + math.cos(theta) * radius))
        py = int(round(center_y + math.sin(theta) * radius))
        points.append([px, py])
    return np.array(points, dtype=np.int32)


def polygon_to_mask(points: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    mask = np.zeros(shape, dtype=np.uint8)
    if len(points) >= 3:
        cv2.fillPoly(mask, [points], 255)
    return mask


def rounded_rect_mask(
    shape: tuple[int, int],
    bbox_local: tuple[float, float, float, float],
    radius_x: float,
    radius_y: float | None = None,
) -> np.ndarray:
    height, width = shape
    bx, by, bw, bh = bbox_local
    bx = int(round(max(0.0, bx)))
    by = int(round(max(0.0, by)))
    bw = int(round(max(1.0, bw)))
    bh = int(round(max(1.0, bh)))
    bx, by, bw, bh = clip_rect(bx, by, bw, bh, width, height)

    rx = int(round(max(0.0, min(radius_x, bw / 2.0))))
    ry = int(round(max(0.0, min(radius_y if radius_y is not None else radius_x, bh / 2.0))))
    if rx <= 1 or ry <= 1:
        return rectangle_mask(shape, (bx, by, bw, bh))

    mask = np.zeros(shape, dtype=np.uint8)
    cv2.rectangle(mask, (bx + rx, by), (bx + bw - rx, by + bh), 255, thickness=-1)
    cv2.rectangle(mask, (bx, by + ry), (bx + bw, by + bh - ry), 255, thickness=-1)
    cv2.ellipse(mask, (bx + rx, by + ry), (rx, ry), 180, 0, 90, 255, -1)
    cv2.ellipse(mask, (bx + bw - rx, by + ry), (rx, ry), 270, 0, 90, 255, -1)
    cv2.ellipse(mask, (bx + bw - rx, by + bh - ry), (rx, ry), 0, 0, 90, 255, -1)
    cv2.ellipse(mask, (bx + rx, by + bh - ry), (rx, ry), 90, 0, 90, 255, -1)
    return mask


def rectangle_mask(shape: tuple[int, int], bbox_local: tuple[float, float, float, float]) -> np.ndarray:
    height, width = shape
    bx, by, bw, bh = bbox_local
    bx = int(round(max(0.0, bx)))
    by = int(round(max(0.0, by)))
    bw = int(round(max(1.0, bw)))
    bh = int(round(max(1.0, bh)))
    bx, by, bw, bh = clip_rect(bx, by, bw, bh, width, height)
    mask = np.zeros(shape, dtype=np.uint8)
    cv2.rectangle(mask, (bx, by), (bx + bw, by + bh), 255, thickness=-1)
    return mask


def build_center_seed_mask(
    shape: tuple[int, int],
    bbox_local: tuple[int, int, int, int],
    class_name: str,
) -> np.ndarray:
    bx, by, bw, bh = bbox_local
    cx = int(round(bx + bw / 2.0))
    cy = int(round(by + bh / 2.0))
    min_dim = max(1, min(bw, bh))
    if class_name == "thought":
        scale = 0.20
    elif class_name in {"speech", "radio"}:
        scale = 0.18
    else:
        scale = 0.22

    rx = max(8, int(round(bw * scale)))
    ry = max(8, int(round(bh * scale)))
    mask = np.zeros(shape, dtype=np.uint8)
    cv2.ellipse(mask, (cx, cy), (rx, ry), 0, 0, 360, 255, -1)
    return mask


def build_distance_core_mask(
    source_mask: np.ndarray,
    bbox_local: tuple[int, int, int, int],
    class_name: str,
) -> np.ndarray:
    if np.sum(source_mask > 0) < 32:
        return source_mask.copy()

    seed_mask = build_center_seed_mask(source_mask.shape, bbox_local, class_name)
    dist = cv2.distanceTransform((source_mask > 0).astype(np.uint8), cv2.DIST_L2, 5)
    bx, by, bw, bh = bbox_local
    min_dim = max(1, min(bw, bh))

    if class_name == "thought":
        thresholds = [0.16, 0.13, 0.10]
        grow_ratio = 0.08
    elif class_name in {"speech", "radio"}:
        thresholds = [0.14, 0.11, 0.09]
        grow_ratio = 0.06
    else:
        thresholds = [0.12, 0.09]
        grow_ratio = 0.05

    core = np.zeros_like(source_mask)
    min_target_area = max(48, int(bw * bh * (0.10 if class_name == "thought" else 0.07)))
    for ratio in thresholds:
        threshold = float(min_dim * ratio)
        core = np.where(dist >= threshold, 255, 0).astype(np.uint8)
        core = biggest_connected_component(core, seed_mask=seed_mask)
        if np.sum(core > 0) >= min_target_area:
            break

    if np.sum(core > 0) < 24:
        return source_mask.copy()

    grow = ensure_odd(max(5, int(round(min_dim * grow_ratio))))
    grow_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (grow, grow))
    core = cv2.dilate(core, grow_kernel, iterations=1)
    core = cv2.bitwise_and(core, source_mask)
    core = biggest_connected_component(core, seed_mask=seed_mask)
    core = fill_holes(core)
    return core


def build_fit_source_mask(
    outer_mask: np.ndarray,
    bbox_local: tuple[int, int, int, int],
    class_name: str,
    roi_bgr: np.ndarray | None = None,
) -> np.ndarray:
    bx, by, bw, bh = bbox_local
    pad_ratio = 0.08 if class_name == "thought" else 0.05
    pad_x = int(round(bw * pad_ratio))
    pad_y = int(round(bh * pad_ratio))
    clip_mask = np.zeros_like(outer_mask)
    x0, y0, ww, hh = clip_rect(
        bx - pad_x,
        by - pad_y,
        bw + pad_x * 2,
        bh + pad_y * 2,
        outer_mask.shape[1],
        outer_mask.shape[0],
    )
    cv2.rectangle(clip_mask, (x0, y0), (x0 + ww, y0 + hh), 255, thickness=-1)

    if class_name == "square":
        return rectangle_mask(outer_mask.shape, bbox_local)

    if class_name == "thought":
        source = build_usable_mask(class_name, outer_mask, bbox_local)
        if roi_bgr is not None:
            fill_mask = build_thought_fill_mask(roi_bgr, bbox_local, source)
            if np.sum(fill_mask > 0) >= max(48, int(bw * bh * 0.18)):
                return fill_mask
        return cv2.bitwise_and(source, clip_mask)

    if class_name in {"speech", "radio"}:
        return cv2.bitwise_and(outer_mask, clip_mask)

    return cv2.bitwise_and(outer_mask, clip_mask)


def build_thought_fill_mask(
    roi_bgr: np.ndarray,
    bbox_local: tuple[int, int, int, int],
    fallback_mask: np.ndarray,
) -> np.ndarray:
    bx, by, bw, bh = bbox_local
    h, w = roi_bgr.shape[:2]
    cx = bx + bw / 2.0
    cy = by + bh / 2.0

    inner_w = max(16, int(round(bw * 0.24)))
    inner_h = max(16, int(round(bh * 0.24)))
    sx = int(round(cx - inner_w / 2.0))
    sy = int(round(cy - inner_h / 2.0))
    sx, sy, inner_w, inner_h = clip_rect(sx, sy, inner_w, inner_h, w, h)

    lab = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2LAB)
    center_patch = lab[sy:sy + inner_h, sx:sx + inner_w]
    if center_patch.size == 0:
        return fallback_mask

    target = np.median(center_patch.reshape(-1, 3), axis=0).astype(np.float32)
    diff = lab.astype(np.float32) - target.reshape(1, 1, 3)
    color_dist = np.sqrt(np.sum(diff * diff, axis=2))

    bbox_mask = np.zeros((h, w), dtype=np.uint8)
    inset_x = int(round(bw * 0.04))
    inset_y = int(round(bh * 0.04))
    mx, my, mw, mh = clip_rect(
        bx - inset_x,
        by - inset_y,
        bw + inset_x * 2,
        bh + inset_y * 2,
        w,
        h,
    )
    cv2.rectangle(bbox_mask, (mx, my), (mx + mw, my + mh), 255, thickness=-1)

    allowed = color_dist[bbox_mask > 0]
    if allowed.size < 64:
        allowed = color_dist.reshape(-1)
    base_threshold = max(10.0, float(np.percentile(allowed, 28)))
    thresholds = [
        min(52.0, base_threshold * 0.9),
        min(58.0, base_threshold * 1.05),
        min(66.0, base_threshold * 1.2),
    ]

    seed_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.ellipse(
        seed_mask,
        (int(round(cx)), int(round(cy))),
        (max(8, int(round(bw * 0.12))), max(8, int(round(bh * 0.12)))),
        0,
        0,
        360,
        255,
        -1,
    )

    best = np.zeros((h, w), dtype=np.uint8)
    min_area = max(64, int(bw * bh * 0.18))
    max_area = int(bw * bh * 0.92)

    for threshold in thresholds:
        candidate = np.where((color_dist <= threshold) & (bbox_mask > 0), 255, 0).astype(np.uint8)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ensure_odd(max(5, int(min(bw, bh) * 0.05))),) * 2)
        candidate = cv2.morphologyEx(candidate, cv2.MORPH_CLOSE, kernel, iterations=1)
        candidate = biggest_connected_component(candidate, seed_mask=seed_mask)
        candidate = fill_holes(candidate)
        area = int(np.sum(candidate > 0))
        if min_area <= area <= max_area:
            best = candidate
            break
        if area > np.sum(best > 0):
            best = candidate

    if np.sum(best > 0) < min_area:
        return fallback_mask

    # Prevent lateral spill: thought inner fill should not hug the bbox side walls.
    side_margin_x = max(8, int(round(bw * 0.06)))
    side_margin_y = max(8, int(round(bh * 0.06)))
    guard = np.zeros((h, w), dtype=np.uint8)
    gx, gy, gw, gh = clip_rect(
        bx + side_margin_x,
        by + side_margin_y,
        max(1, bw - side_margin_x * 2),
        max(1, bh - side_margin_y * 2),
        w,
        h,
    )
    cv2.rectangle(guard, (gx, gy), (gx + gw, gy + gh), 255, thickness=-1)
    trimmed = cv2.bitwise_and(best, guard)
    trimmed = biggest_connected_component(trimmed, seed_mask=seed_mask)
    trimmed = fill_holes(trimmed)

    if np.sum(trimmed > 0) >= max(48, int(np.sum(best > 0) * 0.7)):
        best = trimmed

    smooth = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ensure_odd(max(7, int(min(bw, bh) * 0.08))),) * 2)
    best = cv2.morphologyEx(best, cv2.MORPH_CLOSE, smooth, iterations=1)
    best = fill_holes(best)
    return best


def ray_exit_radius(mask: np.ndarray, center_x: float, center_y: float, theta: float, max_radius: float) -> float:
    last_inside = 0.0
    was_inside = False
    for radius in np.linspace(0.0, max_radius, num=max(40, int(max_radius * 2.0))):
        x = int(round(center_x + math.cos(theta) * radius))
        y = int(round(center_y + math.sin(theta) * radius))
        if x < 0 or y < 0 or y >= mask.shape[0] or x >= mask.shape[1]:
            break
        inside = mask[y, x] > 0
        if inside:
            last_inside = float(radius)
            was_inside = True
        elif was_inside:
            break
    return last_inside


def ray_boundary_near_expected(
    mask: np.ndarray,
    center_x: float,
    center_y: float,
    theta: float,
    expected_radius: float,
    search_band: float,
    max_radius: float,
) -> tuple[float, float]:
    sample_count = max(80, int(max_radius * 2.4))
    radii = np.linspace(0.0, max_radius, num=sample_count, dtype=np.float32)
    inside = np.zeros(sample_count, dtype=np.uint8)

    cos_theta = math.cos(theta)
    sin_theta = math.sin(theta)
    for idx, radius in enumerate(radii):
        x = int(round(center_x + cos_theta * float(radius)))
        y = int(round(center_y + sin_theta * float(radius)))
        if x < 0 or y < 0 or y >= mask.shape[0] or x >= mask.shape[1]:
            break
        inside[idx] = 1 if mask[y, x] > 0 else 0

    transitions: list[float] = []
    for idx in range(sample_count - 1):
        if inside[idx] != inside[idx + 1]:
            radius = float((radii[idx] + radii[idx + 1]) * 0.5)
            if abs(radius - expected_radius) <= search_band:
                transitions.append(radius)

    if transitions:
        best = min(transitions, key=lambda value: abs(value - expected_radius))
        confidence = max(0.25, 1.0 - (abs(best - expected_radius) / max(search_band, 1e-6)))
        return best, float(confidence)

    fallback = ray_exit_radius(mask, center_x, center_y, theta, max_radius=max_radius)
    if fallback > 1.0 and abs(fallback - expected_radius) <= search_band * 1.35:
        confidence = max(0.12, 0.55 - (abs(fallback - expected_radius) / max(search_band * 1.35, 1e-6)))
        return float(fallback), float(confidence)

    return float(expected_radius), 0.08


def build_edge_map(roi_bgr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 40, 120)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)
    return edges


def center_patch_lab(roi_bgr: np.ndarray, bbox_local: tuple[int, int, int, int], scale: float = 0.22) -> np.ndarray:
    bx, by, bw, bh = bbox_local
    cx = bx + bw / 2.0
    cy = by + bh / 2.0
    patch_w = max(16, int(round(bw * scale)))
    patch_h = max(16, int(round(bh * scale)))
    px, py, patch_w, patch_h = clip_rect(
        int(round(cx - patch_w / 2.0)),
        int(round(cy - patch_h / 2.0)),
        patch_w,
        patch_h,
        roi_bgr.shape[1],
        roi_bgr.shape[0],
    )
    lab = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    patch = lab[py:py + patch_h, px:px + patch_w]
    return np.median(patch.reshape(-1, 3), axis=0).astype(np.float32)


def build_center_seed(
    shape: tuple[int, int],
    bbox_local: tuple[int, int, int, int],
    scale: float = 0.12,
) -> np.ndarray:
    bx, by, bw, bh = bbox_local
    cx = int(round(bx + bw / 2.0))
    cy = int(round(by + bh / 2.0))
    rx = max(8, int(round(bw * scale)))
    ry = max(8, int(round(bh * scale)))
    mask = np.zeros(shape, dtype=np.uint8)
    cv2.ellipse(mask, (cx, cy), (rx, ry), 0, 0, 360, 255, -1)
    return mask


def build_soft_abstract_fill_mask(
    roi_bgr: np.ndarray,
    bbox_local: tuple[int, int, int, int],
    outer_mask: np.ndarray,
) -> np.ndarray:
    bx, by, bw, bh = bbox_local
    h, w = roi_bgr.shape[:2]
    target = center_patch_lab(roi_bgr, bbox_local, scale=0.22)
    lab = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    diff = lab - target.reshape(1, 1, 3)
    color_dist = np.sqrt(np.sum(diff * diff, axis=2))

    bbox_mask = np.zeros((h, w), dtype=np.uint8)
    pad_x = int(round(bw * 0.04))
    pad_y = int(round(bh * 0.04))
    x0, y0, ww, hh = clip_rect(bx - pad_x, by - pad_y, bw + pad_x * 2, bh + pad_y * 2, w, h)
    cv2.rectangle(bbox_mask, (x0, y0), (x0 + ww, y0 + hh), 255, thickness=-1)
    allowed = color_dist[(bbox_mask > 0) & (outer_mask > 0)]
    if allowed.size < 64:
        allowed = color_dist[bbox_mask > 0]
    threshold = float(np.clip(np.percentile(allowed, 42), 10.0, 42.0))

    candidate = np.where((color_dist <= threshold) & (bbox_mask > 0), 255, 0).astype(np.uint8)
    seed_mask = build_center_seed((h, w), bbox_local, scale=0.12)
    candidate = biggest_connected_component(candidate, seed_mask=seed_mask)
    candidate = cv2.bitwise_and(candidate, bbox_mask)
    kernel_size = ensure_odd(max(7, int(min(bw, bh) * 0.07)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    candidate = cv2.morphologyEx(candidate, cv2.MORPH_CLOSE, kernel, iterations=1)
    candidate = fill_holes(candidate)
    return candidate


def detect_abstract_soft_speech(
    roi_bgr: np.ndarray,
    bbox_local: tuple[int, int, int, int],
    outer_mask: np.ndarray,
    fill_mask: np.ndarray,
    edge_map: np.ndarray,
) -> bool:
    bx, by, bw, bh = bbox_local
    fill_area = float(np.sum(fill_mask > 0))
    outer_area = float(np.sum(outer_mask > 0))
    if fill_area < bw * bh * 0.20 or outer_area <= fill_area * 1.05:
        return False

    halo_mask = cv2.bitwise_and(outer_mask, cv2.bitwise_not(cv2.dilate(fill_mask, np.ones((9, 9), np.uint8), iterations=1)))
    halo_area = float(np.sum(halo_mask > 0))
    halo_ratio = halo_area / max(1.0, fill_area)

    lab = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    target = center_patch_lab(roi_bgr, bbox_local, scale=0.22)
    diff = lab - target.reshape(1, 1, 3)
    color_dist = np.sqrt(np.sum(diff * diff, axis=2))
    fill_mean = float(np.mean(color_dist[fill_mask > 0])) if np.any(fill_mask > 0) else 0.0
    halo_mean = float(np.mean(color_dist[halo_mask > 0])) if np.any(halo_mask > 0) else fill_mean

    outer_boundary = cv2.morphologyEx(outer_mask, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    edge_support = candidate_edge_score(outer_boundary, edge_map)

    return (
        halo_ratio >= 0.06
        and halo_mean >= fill_mean + 6.0
        and edge_support <= 0.24
    )


def smooth_circular(values: np.ndarray, radius: int) -> np.ndarray:
    if len(values) == 0 or radius <= 0:
        return values.copy()
    padded = np.concatenate([values[-radius:], values, values[:radius]])
    kernel = np.ones(radius * 2 + 1, dtype=np.float32)
    kernel /= kernel.sum()
    smoothed = np.convolve(padded, kernel, mode="same")
    return smoothed[radius:-radius].astype(np.float32)


def polar_radii_to_polygon(
    center_x: float,
    center_y: float,
    angles: np.ndarray,
    radii: np.ndarray,
) -> np.ndarray:
    points = np.column_stack(
        (
            center_x + np.cos(angles) * radii,
            center_y + np.sin(angles) * radii,
        )
    )
    return np.round(points).astype(np.int32)


def collapse_to_quadrant_profile(
    angles: np.ndarray,
    radii: np.ndarray,
    weights: np.ndarray,
    bin_count: int = 24,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if len(angles) == 0:
        return angles, radii, weights

    quadrant_angles = np.mod(angles, math.pi / 2.0)
    quadrant_angles = np.minimum(quadrant_angles, (math.pi / 2.0) - quadrant_angles)
    quadrant_angles = np.clip(quadrant_angles, 0.0, math.pi / 2.0)

    bins = np.linspace(0.0, math.pi / 2.0, num=bin_count + 1, dtype=np.float32)
    out_angles: list[float] = []
    out_radii: list[float] = []
    out_weights: list[float] = []

    for idx in range(bin_count):
        if idx == bin_count - 1:
            mask = (quadrant_angles >= bins[idx]) & (quadrant_angles <= bins[idx + 1])
        else:
            mask = (quadrant_angles >= bins[idx]) & (quadrant_angles < bins[idx + 1])
        if not np.any(mask):
            continue

        local_weights = weights[mask]
        local_radii = radii[mask]
        if float(np.sum(local_weights)) <= 1e-6:
            continue

        mean_angle = float(np.average(quadrant_angles[mask], weights=local_weights))
        mean_radius = float(np.average(local_radii, weights=local_weights))
        total_weight = float(np.clip(np.sum(local_weights) / max(1.0, len(local_weights)), 0.05, 4.0))
        out_angles.append(mean_angle)
        out_radii.append(mean_radius)
        out_weights.append(total_weight)

    if not out_angles:
        return angles, radii, weights

    return (
        np.array(out_angles, dtype=np.float32),
        np.array(out_radii, dtype=np.float32),
        np.array(out_weights, dtype=np.float32),
    )


def collect_thought_boundary_samples(
    roi_bgr: np.ndarray,
    outer_mask: np.ndarray,
    bbox_local: tuple[int, int, int, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    bx, by, bw, bh = bbox_local
    cx = bx + bw / 2.0
    cy = by + bh / 2.0
    a = bw / 2.0
    b = bh / 2.0
    max_radius = max(a, b) * 1.35

    lab = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    inner_w = max(16, int(round(bw * 0.22)))
    inner_h = max(16, int(round(bh * 0.22)))
    sx, sy, inner_w, inner_h = clip_rect(
        int(round(cx - inner_w / 2.0)),
        int(round(cy - inner_h / 2.0)),
        inner_w,
        inner_h,
        roi_bgr.shape[1],
        roi_bgr.shape[0],
    )
    center_patch = lab[sy:sy + inner_h, sx:sx + inner_w]
    target = np.median(center_patch.reshape(-1, 3), axis=0).astype(np.float32)

    ray_count = 128
    angles: list[float] = []
    radii: list[float] = []
    weights: list[float] = []

    for i in range(ray_count):
        theta = (FULL_CIRCLE * i) / ray_count
        expected = superellipse_radius(theta, a, b, 2.5)
        outer_limit = ray_exit_radius(outer_mask, cx, cy, theta, max_radius=max_radius)
        search_end = max(expected * 1.10, min(outer_limit, expected * 1.30))
        sample_count = max(48, int(search_end * 2.0))
        radial_positions = np.linspace(0.0, search_end, num=sample_count, dtype=np.float32)
        dist_profile = np.zeros(sample_count, dtype=np.float32)

        cos_theta = math.cos(theta)
        sin_theta = math.sin(theta)
        for idx, radius in enumerate(radial_positions):
            x = int(round(cx + cos_theta * float(radius)))
            y = int(round(cy + sin_theta * float(radius)))
            if x < 0 or y < 0 or y >= roi_bgr.shape[0] or x >= roi_bgr.shape[1]:
                dist_profile[idx] = dist_profile[idx - 1] if idx > 0 else 0.0
                continue
            pixel = lab[y, x]
            dist_profile[idx] = float(np.linalg.norm(pixel - target))

        dist_profile = smooth_circular(dist_profile, radius=2)
        gradient = np.diff(dist_profile, prepend=dist_profile[0])
        start_radius = expected * 0.52
        start_idx = int(np.searchsorted(radial_positions, start_radius))
        end_idx = int(np.searchsorted(radial_positions, search_end * 0.98))
        if end_idx <= start_idx + 2:
            chosen_radius = expected
            confidence = 0.12
        else:
            score = gradient[start_idx:end_idx].copy()
            baseline = float(np.median(dist_profile[:max(8, start_idx)])) if start_idx > 0 else float(dist_profile[0])
            score += np.clip((dist_profile[start_idx:end_idx] - baseline) * 0.08, 0.0, 6.0)
            local_idx = int(np.argmax(score))
            chosen_idx = start_idx + local_idx
            chosen_radius = float(radial_positions[chosen_idx])
            gradient_strength = float(max(0.0, score[local_idx]))
            confidence = float(np.clip(0.20 + gradient_strength / 18.0, 0.10, 1.0))

        angles.append(theta)
        radii.append(chosen_radius)
        weights.append(confidence)

    angle_arr = np.array(angles, dtype=np.float32)
    radii_arr = np.array(radii, dtype=np.float32)
    weight_arr = np.array(weights, dtype=np.float32)
    radii_arr = smooth_circular(radii_arr, radius=4)
    points = np.column_stack(
        (
            cx + np.cos(angle_arr) * radii_arr,
            cy + np.sin(angle_arr) * radii_arr,
        )
    ).astype(np.float32)
    return angle_arr, radii_arr, weight_arr, points


def collect_abstract_speech_samples(
    roi_bgr: np.ndarray,
    bbox_local: tuple[int, int, int, int],
    outer_mask: np.ndarray,
    fill_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    bx, by, bw, bh = bbox_local
    cx = bx + bw / 2.0
    cy = by + bh / 2.0
    a = bw / 2.0
    b = bh / 2.0
    max_radius = max(a, b) * 1.30

    lab = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    target = center_patch_lab(roi_bgr, bbox_local, scale=0.22)
    fill_boundary = cv2.morphologyEx(fill_mask, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))

    ray_count = 128
    angles: list[float] = []
    radii: list[float] = []
    weights: list[float] = []

    for i in range(ray_count):
        theta = (FULL_CIRCLE * i) / ray_count
        expected = superellipse_radius(theta, a, b, 2.2)
        outer_limit = ray_exit_radius(outer_mask, cx, cy, theta, max_radius=max_radius)
        search_end = max(expected * 1.05, min(outer_limit, expected * 1.20))
        sample_count = max(56, int(search_end * 2.0))
        radial_positions = np.linspace(0.0, search_end, num=sample_count, dtype=np.float32)
        dist_profile = np.zeros(sample_count, dtype=np.float32)
        boundary_hits = np.zeros(sample_count, dtype=np.float32)

        cos_theta = math.cos(theta)
        sin_theta = math.sin(theta)
        for idx, radius in enumerate(radial_positions):
            x = int(round(cx + cos_theta * float(radius)))
            y = int(round(cy + sin_theta * float(radius)))
            if x < 0 or y < 0 or y >= roi_bgr.shape[0] or x >= roi_bgr.shape[1]:
                dist_profile[idx] = dist_profile[idx - 1] if idx > 0 else 0.0
                continue
            pixel = lab[y, x]
            dist_profile[idx] = float(np.linalg.norm(pixel - target))
            boundary_hits[idx] = 1.0 if fill_boundary[y, x] > 0 else 0.0

        dist_profile = smooth_circular(dist_profile, radius=2)
        gradient = np.diff(dist_profile, prepend=dist_profile[0])
        start_idx = int(np.searchsorted(radial_positions, expected * 0.58))
        end_idx = int(np.searchsorted(radial_positions, search_end * 0.98))
        if end_idx <= start_idx + 2:
            chosen_radius = expected
            confidence = 0.10
        else:
            score = gradient[start_idx:end_idx].copy()
            score += boundary_hits[start_idx:end_idx] * 4.0
            local_idx = int(np.argmax(score))
            chosen_idx = start_idx + local_idx
            chosen_radius = float(radial_positions[chosen_idx])
            confidence = float(np.clip(0.18 + score[local_idx] / 20.0, 0.10, 1.0))

        angles.append(theta)
        radii.append(chosen_radius)
        weights.append(confidence)

    angle_arr = np.array(angles, dtype=np.float32)
    radii_arr = smooth_circular(np.array(radii, dtype=np.float32), radius=4)
    weight_arr = np.array(weights, dtype=np.float32)
    points = np.column_stack(
        (
            cx + np.cos(angle_arr) * radii_arr,
            cy + np.sin(angle_arr) * radii_arr,
        )
    ).astype(np.float32)
    return angle_arr, radii_arr, weight_arr, points


def angular_weight(class_name: str, theta: float) -> float:
    flat_angles = [0.0, math.pi / 2.0, math.pi, 3.0 * math.pi / 2.0]
    nearest_flat = min(angular_delta(theta, anchor) for anchor in flat_angles)
    if class_name in {"speech", "radio"} and nearest_flat < math.radians(20):
        return 0.70
    if class_name == "thought":
        return 1.0
    return 0.85


def collect_boundary_samples(
    source_mask: np.ndarray,
    bbox_local: tuple[int, int, int, int],
    class_name: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    bx, by, bw, bh = bbox_local
    cx = bx + bw / 2.0
    cy = by + bh / 2.0
    a = bw / 2.0
    b = bh / 2.0
    max_radius = max(a, b) * 1.55
    aspect = bw / max(1.0, bh)
    if class_name == "thought":
        base_n = 2.9 if 0.84 <= aspect <= 1.18 else 2.6
    elif class_name in {"speech", "radio"}:
        if 0.90 <= aspect <= 1.10:
            base_n = 2.0
        elif 0.75 <= aspect <= 1.35:
            base_n = 2.15
        else:
            base_n = 2.0
    else:
        base_n = 2.0

    search_band = min(a, b) * (0.18 if class_name in {"speech", "radio"} else 0.22)

    sample_angles: list[float] = []
    sample_radii: list[float] = []
    sample_weights: list[float] = []

    cardinal = {
        0.0: a,
        math.pi / 2.0: b,
        math.pi: a,
        3.0 * math.pi / 2.0: b,
    }

    for theta, radius in cardinal.items():
        sample_angles.append(theta)
        sample_radii.append(radius)
        sample_weights.append(3.0)

    ray_count = 96
    for i in range(ray_count):
        theta = (FULL_CIRCLE * i) / ray_count
        if any(angular_delta(theta, anchor) < 1e-6 for anchor in cardinal):
            continue
        expected = superellipse_radius(theta, a, b, base_n)
        radius, confidence = ray_boundary_near_expected(
            source_mask,
            cx,
            cy,
            theta,
            expected_radius=expected,
            search_band=search_band,
            max_radius=max_radius,
        )
        sample_angles.append(theta)
        sample_radii.append(radius)
        sample_weights.append(angular_weight(class_name, theta) * confidence)

    angles = np.array(sample_angles, dtype=np.float32)
    radii = np.array(sample_radii, dtype=np.float32)
    weights = np.array(sample_weights, dtype=np.float32)

    if len(angles) == 0:
        return angles, radii, weights, np.zeros((0, 2), dtype=np.float32)

    order = np.argsort(angles)
    angles = angles[order]
    radii = radii[order]
    weights = weights[order]

    local_window = 4
    local_threshold = 0.14 if class_name in {"speech", "radio"} else 0.18
    smooth_weights = weights.copy()
    for idx in range(len(radii)):
        neighborhood = []
        for shift in range(-local_window, local_window + 1):
            neighborhood.append(radii[(idx + shift) % len(radii)])
        local_median = float(np.median(neighborhood))
        if local_median <= 1e-6:
            continue
        deviation = abs(math.log(max(float(radii[idx]), 1e-6) / max(local_median, 1e-6)))
        damp = math.exp(-((deviation / local_threshold) ** 2))
        smooth_weights[idx] *= float(damp)

    sector_count = 8
    sector_medians = np.zeros(sector_count, dtype=np.float32)
    sector_iqr = np.zeros(sector_count, dtype=np.float32)
    sector_ids = np.floor((angles / FULL_CIRCLE) * sector_count).astype(int) % sector_count
    for sector in range(sector_count):
        values = radii[sector_ids == sector]
        if len(values) >= 3:
            sector_medians[sector] = float(np.median(values))
            q75, q25 = np.percentile(values, [75, 25])
            sector_iqr[sector] = float(q75 - q25)

    protrusion_ratio = 1.12 if class_name in {"speech", "radio"} else 1.18
    protrusion_iqr = 0.06 if class_name in {"speech", "radio"} else 0.10
    for sector in range(sector_count):
        median_value = float(sector_medians[sector])
        if median_value <= 0.0:
            continue
        neighbor_values = [
            float(sector_medians[(sector - 1) % sector_count]),
            float(sector_medians[(sector + 1) % sector_count]),
            float(sector_medians[(sector + 4) % sector_count]),
        ]
        baseline = float(np.median([value for value in neighbor_values if value > 0.0] or [median_value]))
        if baseline <= 0.0:
            continue
        if median_value > baseline * protrusion_ratio and sector_iqr[sector] > median_value * protrusion_iqr:
            smooth_weights[sector_ids == sector] *= 0.35

    weights = np.maximum(smooth_weights, 0.04)
    sample_points = np.column_stack(
        (
            cx + np.cos(angles) * radii,
            cy + np.sin(angles) * radii,
        )
    ).astype(np.float32)

    return angles, radii, weights, sample_points


def estimate_soft_bbox(
    sample_points: np.ndarray,
    sample_angles: np.ndarray,
    sample_weights: np.ndarray,
    bbox_local: tuple[int, int, int, int],
    class_name: str,
) -> tuple[float, float, float, float]:
    bx, by, bw, bh = bbox_local
    cx = bx + bw / 2.0
    cy = by + bh / 2.0
    left = float(bx)
    right = float(bx + bw)
    top = float(by)
    bottom = float(by + bh)

    if len(sample_points) < 8:
        return left, top, float(bw), float(bh)

    cos_values = np.cos(sample_angles)
    sin_values = np.sin(sample_angles)
    valid = sample_weights > 0.08
    side_window = 0.82

    max_shift_x = bw * (0.12 if class_name in {"speech", "radio"} else 0.18)
    max_shift_y = bh * (0.12 if class_name in {"speech", "radio"} else 0.18)
    blend = 0.65 if class_name in {"speech", "radio"} else 0.55

    def median_or(default: float, values: np.ndarray) -> float:
        if len(values) < 4:
            return default
        return float(np.median(values))

    right_observed = median_or(right, sample_points[valid & (cos_values > side_window), 0])
    left_observed = median_or(left, sample_points[valid & (cos_values < -side_window), 0])
    bottom_observed = median_or(bottom, sample_points[valid & (sin_values > side_window), 1])
    top_observed = median_or(top, sample_points[valid & (sin_values < -side_window), 1])

    right = (1.0 - blend) * right + blend * right_observed
    left = (1.0 - blend) * left + blend * left_observed
    bottom = (1.0 - blend) * bottom + blend * bottom_observed
    top = (1.0 - blend) * top + blend * top_observed

    right = float(np.clip(right, bx - max_shift_x, bx + bw + max_shift_x))
    left = float(np.clip(left, bx - max_shift_x, bx + bw + max_shift_x))
    bottom = float(np.clip(bottom, by - max_shift_y, by + bh + max_shift_y))
    top = float(np.clip(top, by - max_shift_y, by + bh + max_shift_y))

    min_w = max(18.0, bw * 0.60)
    min_h = max(18.0, bh * 0.60)
    if right - left < min_w:
        center_x = (left + right) / 2.0
        left = center_x - min_w / 2.0
        right = center_x + min_w / 2.0
    if bottom - top < min_h:
        center_y = (top + bottom) / 2.0
        top = center_y - min_h / 2.0
        bottom = center_y + min_h / 2.0

    return left, top, right - left, bottom - top


def compute_side_flatness(
    sample_points: np.ndarray,
    sample_angles: np.ndarray,
    sample_weights: np.ndarray,
    bbox_local: tuple[float, float, float, float],
) -> dict[str, float]:
    bx, by, bw, bh = bbox_local
    windows = {
        "right": 0.0,
        "bottom": math.pi / 2.0,
        "left": math.pi,
        "top": 3.0 * math.pi / 2.0,
    }
    flatness: dict[str, float] = {}
    for side, anchor in windows.items():
        mask = np.array([angular_delta(theta, anchor) < math.radians(28) for theta in sample_angles]) & (sample_weights > 0.08)
        if np.sum(mask) < 4:
            flatness[side] = 0.0
            continue
        if side in {"top", "bottom"}:
            values = sample_points[mask, 1]
            norm = max(1.0, bh * 0.045)
        else:
            values = sample_points[mask, 0]
            norm = max(1.0, bw * 0.045)
        std = float(np.std(values))
        flatness[side] = float(np.clip(1.0 - (std / norm), 0.0, 1.0))
    flatness["avg"] = float(np.mean(list(flatness.values())))
    flatness["horizontal"] = float((flatness.get("top", 0.0) + flatness.get("bottom", 0.0)) * 0.5)
    flatness["vertical"] = float((flatness.get("left", 0.0) + flatness.get("right", 0.0)) * 0.5)
    return flatness


def points_to_polar(points: np.ndarray, center_x: float, center_y: float) -> tuple[np.ndarray, np.ndarray]:
    dx = points[:, 0] - center_x
    dy = points[:, 1] - center_y
    angles = np.arctan2(dy, dx)
    angles = np.mod(angles, FULL_CIRCLE)
    radii = np.sqrt(dx * dx + dy * dy)
    return angles.astype(np.float32), radii.astype(np.float32)


def fit_superellipse_exponent(
    angles: np.ndarray,
    observed_radii: np.ndarray,
    base_weights: np.ndarray,
    a: float,
    b: float,
    class_name: str,
) -> tuple[float, float]:
    if len(angles) < 8:
        return 2.0, 0.0

    candidate_ns = np.linspace(1.35, 8.0, 134)
    weights = base_weights.astype(np.float64).copy()
    best_n = 2.0
    best_cost = float("inf")
    sigma = 0.18 if class_name in {"speech", "radio"} else 0.24

    for _ in range(3):
        best_n = 2.0
        best_cost = float("inf")
        for n_value in candidate_ns:
            predicted = np.array(
                [superellipse_radius(float(theta), a, b, float(n_value)) for theta in angles],
                dtype=np.float64,
            )
            log_ratio = np.log(np.maximum(predicted, 1e-6) / np.maximum(observed_radii, 1e-6))
            clipped = np.clip(log_ratio, -0.7, 0.7)
            cost = float(np.sum(weights * (clipped ** 2)))
            if cost < best_cost:
                best_cost = cost
                best_n = float(n_value)

        predicted = np.array(
            [superellipse_radius(float(theta), a, b, float(best_n)) for theta in angles],
            dtype=np.float64,
        )
        log_ratio = np.log(np.maximum(predicted, 1e-6) / np.maximum(observed_radii, 1e-6))
        robust = np.exp(-((log_ratio / sigma) ** 2))
        weights = base_weights * robust
        weights[:4] = np.maximum(weights[:4], 3.0)

    residual = float(np.sqrt(best_cost / max(1, len(angles))))
    return best_n, residual


def candidate_edge_score(candidate_mask: np.ndarray, edge_map: np.ndarray) -> float:
    boundary = cv2.morphologyEx(candidate_mask, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    if np.sum(boundary > 0) == 0:
        return 0.0
    edge_hits = float(np.sum((boundary > 0) & (edge_map > 0)))
    boundary_pixels = float(np.sum(boundary > 0))
    return min(1.0, edge_hits / max(1.0, boundary_pixels))


def candidate_radial_score(
    candidate_mask: np.ndarray,
    center_x: float,
    center_y: float,
    sample_angles: np.ndarray,
    observed_radii: np.ndarray,
) -> float:
    if len(sample_angles) < 6:
        return 0.0

    max_radius = max(candidate_mask.shape) * 1.2
    predicted = []
    for theta in sample_angles:
        predicted.append(ray_exit_radius(candidate_mask, center_x, center_y, float(theta), max_radius=max_radius))
    predicted_radii = np.array(predicted, dtype=np.float32)
    valid = (predicted_radii > 1.0) & (observed_radii > 1.0)
    if np.sum(valid) < 6:
        return 0.0
    log_error = np.log(np.maximum(predicted_radii[valid], 1e-6) / np.maximum(observed_radii[valid], 1e-6))
    rmse = float(np.sqrt(np.mean(np.clip(log_error, -0.7, 0.7) ** 2)))
    return float(math.exp(-((rmse / 0.18) ** 2)))


def candidate_prior_score(model_name: str, class_name: str, flatness: dict[str, float]) -> float:
    boxiness = flatness.get("avg", 0.0)
    if class_name == "square":
        return 1.0 if model_name == "rectangle" else 0.2

    if class_name in {"speech", "radio"}:
        if model_name == "abstract_ellipse":
            return float(np.clip(0.96 - boxiness * 0.16, 0.62, 1.0))
        if model_name == "abstract_superellipse":
            return float(np.clip(0.92 + boxiness * 0.12, 0.58, 1.0))
        if model_name == "fallback_ellipse":
            return 0.82
        if model_name == "ellipse":
            return float(np.clip(1.04 - boxiness * 0.72, 0.38, 1.0))
        if model_name == "superellipse":
            return float(np.clip(0.88 + (0.26 - abs(boxiness - 0.24)), 0.45, 1.0))
        if model_name == "rounded_rect":
            return float(np.clip(0.60 + boxiness * 0.78, 0.45, 1.0))
        if model_name == "boxy_superellipse":
            return float(np.clip(0.62 + boxiness * 0.55, 0.40, 1.0))
        return 0.6

    if class_name == "thought":
        if model_name == "ellipse":
            return float(np.clip(0.80 - boxiness * 0.40, 0.32, 0.92))
        if model_name == "superellipse":
            return float(np.clip(0.78 + boxiness * 0.12, 0.40, 0.92))
        if model_name == "thought_superellipse":
            return float(np.clip(0.96 + boxiness * 0.10, 0.72, 1.0))
        if model_name == "rounded_rect":
            return float(np.clip(0.84 + boxiness * 0.34, 0.50, 1.0))
        if model_name == "thought_envelope":
            return float(np.clip(0.92 + boxiness * 0.16, 0.60, 1.0))
        if model_name == "thought_hybrid":
            return float(np.clip(0.95 + boxiness * 0.12, 0.68, 1.0))
        if model_name == "boxy_superellipse":
            return float(np.clip(0.80 + boxiness * 0.20, 0.45, 0.96))
        return 0.7

    return 0.7


def candidate_failure_score(
    best_score: float,
    sample_weights: np.ndarray,
    observed_radii: np.ndarray,
    bbox_local: tuple[int, int, int, int],
) -> bool:
    if len(sample_weights) == 0 or len(observed_radii) == 0:
        return True
    avg_conf = float(np.mean(sample_weights))
    bx, by, bw, bh = bbox_local
    expected = np.array(
        [bw / 2.0, bw / 2.0, bh / 2.0, bh / 2.0],
        dtype=np.float32,
    )
    radius_spread = float(np.std(observed_radii) / max(1.0, min(bw, bh)))
    return bool(best_score < 0.72 or avg_conf < 0.16 or radius_spread > 0.22)


def mask_bounds(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return None
    x0 = int(xs.min())
    x1 = int(xs.max()) + 1
    y0 = int(ys.min())
    y1 = int(ys.max()) + 1
    return x0, y0, x1 - x0, y1 - y0


def candidate_bbox_score(
    candidate_mask: np.ndarray,
    bbox_local: tuple[int, int, int, int],
    class_name: str,
) -> float:
    bounds = mask_bounds(candidate_mask)
    if bounds is None:
        return 0.0

    bx, by, bw, bh = bbox_local
    cx, cy, cw, ch = bounds
    box_sides = np.array([bx, bx + bw, by, by + bh], dtype=np.float32)
    cand_sides = np.array([cx, cx + cw, cy, cy + ch], dtype=np.float32)

    if class_name == "thought":
        tolerance_x = bw * 0.16
        tolerance_y = bh * 0.16
    elif class_name in {"speech", "radio"}:
        tolerance_x = bw * 0.12
        tolerance_y = bh * 0.12
    else:
        tolerance_x = bw * 0.10
        tolerance_y = bh * 0.10

    penalties = [
        max(0.0, abs(float(cand_sides[0] - box_sides[0])) - tolerance_x) / max(1.0, bw),
        max(0.0, abs(float(cand_sides[1] - box_sides[1])) - tolerance_x) / max(1.0, bw),
        max(0.0, abs(float(cand_sides[2] - box_sides[2])) - tolerance_y) / max(1.0, bh),
        max(0.0, abs(float(cand_sides[3] - box_sides[3])) - tolerance_y) / max(1.0, bh),
    ]
    total = float(sum(penalties))
    return float(math.exp(-((total / 0.18) ** 2)))


def candidate_symmetry_score(candidate_mask: np.ndarray, class_name: str) -> float:
    if class_name not in {"speech", "radio"}:
        return 1.0

    bounds = mask_bounds(candidate_mask)
    if bounds is None:
        return 0.0

    x, y, w, h = bounds
    local = candidate_mask[y:y + h, x:x + w]
    if local.size == 0:
        return 0.0

    mid_x = w // 2
    mid_y = h // 2
    left = float(np.sum(local[:, :mid_x] > 0))
    right = float(np.sum(local[:, mid_x:] > 0))
    top = float(np.sum(local[:mid_y, :] > 0))
    bottom = float(np.sum(local[mid_y:, :] > 0))

    lr = abs(left - right) / max(1.0, left + right)
    tb = abs(top - bottom) / max(1.0, top + bottom)
    asymmetry = (lr * 0.55) + (tb * 0.45)
    return float(np.clip(1.0 - asymmetry * 1.6, 0.0, 1.0))


def candidate_mask_score(
    candidate_mask: np.ndarray,
    source_mask: np.ndarray,
    edge_map: np.ndarray,
    class_name: str,
    model_name: str,
    flatness: dict[str, float],
    bbox_local: tuple[int, int, int, int],
    center_x: float,
    center_y: float,
    sample_angles: np.ndarray,
    observed_radii: np.ndarray,
) -> float:
    candidate_area = float(max(1, np.sum(candidate_mask > 0)))
    source_area = float(max(1, np.sum(source_mask > 0)))
    inter = float(np.sum((candidate_mask > 0) & (source_mask > 0)))
    union = max(1.0, candidate_area + source_area - inter)
    precision = inter / candidate_area
    recall = inter / source_area
    iou = inter / union
    radial_score = candidate_radial_score(candidate_mask, center_x, center_y, sample_angles, observed_radii)
    edge_score = candidate_edge_score(candidate_mask, edge_map)
    prior = candidate_prior_score(model_name, class_name, flatness)
    bbox_score = candidate_bbox_score(candidate_mask, bbox_local, class_name)
    symmetry_score = candidate_symmetry_score(candidate_mask, class_name)
    size_balance = 1.0 - min(abs(candidate_area - source_area) / source_area, 1.0)

    score = (
        precision * 0.14
        + recall * 0.08
        + iou * 0.12
        + radial_score * 0.28
        + edge_score * 0.18
        + bbox_score * 0.08
        + symmetry_score * 0.05
        + prior * 0.05
        + size_balance * 0.02
    )
    return float(np.clip(score, 0.0, 1.0))


def fit_candidate_shape(
    roi_bgr: np.ndarray,
    outer_mask: np.ndarray,
    bbox_local: tuple[int, int, int, int],
    class_name: str,
) -> tuple[np.ndarray, float, float, int, str]:
    if class_name == "square":
        rect = rectangle_mask(outer_mask.shape, bbox_local)
        return rect, 1.0, 99.0, 4, "rectangle"

    source_mask = build_fit_source_mask(outer_mask, bbox_local, class_name, roi_bgr=roi_bgr)
    score_mask = source_mask.copy()
    edge_map = build_edge_map(roi_bgr)

    abstract_mode = False
    if class_name in {"speech", "radio"}:
        abstract_fill_mask = build_soft_abstract_fill_mask(roi_bgr, bbox_local, outer_mask)
        abstract_mode = detect_abstract_soft_speech(
            roi_bgr=roi_bgr,
            bbox_local=bbox_local,
            outer_mask=outer_mask,
            fill_mask=abstract_fill_mask,
            edge_map=edge_map,
        )
        if abstract_mode:
            source_mask = abstract_fill_mask
            score_mask = cv2.dilate(source_mask, np.ones((9, 9), np.uint8), iterations=1)

    if class_name == "thought":
        dilate_k = ensure_odd(max(9, int(min(bbox_local[2], bbox_local[3]) * 0.10)))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_k, dilate_k))
        score_mask = cv2.dilate(score_mask, kernel, iterations=1)
        sample_angles, observed_radii, sample_weights, sample_points = collect_thought_boundary_samples(
            roi_bgr=roi_bgr,
            outer_mask=outer_mask,
            bbox_local=bbox_local,
        )
    elif abstract_mode:
        sample_angles, observed_radii, sample_weights, sample_points = collect_abstract_speech_samples(
            roi_bgr=roi_bgr,
            bbox_local=bbox_local,
            outer_mask=outer_mask,
            fill_mask=source_mask,
        )
    else:
        sample_angles, observed_radii, sample_weights, sample_points = collect_boundary_samples(source_mask, bbox_local, class_name)
    if len(sample_angles) < 8:
        fallback = rectangle_mask(outer_mask.shape, bbox_local)
        return fallback, 0.0, 0.0, len(sample_angles), "fallback"

    flatness = compute_side_flatness(sample_points, sample_angles, sample_weights, bbox_local)

    adj_left, adj_top, adj_width, adj_height = map(float, bbox_local)
    adj_cx = adj_left + adj_width / 2.0
    adj_cy = adj_top + adj_height / 2.0
    adjusted_angles = sample_angles
    adjusted_radii = observed_radii
    a = adj_width / 2.0
    b = adj_height / 2.0
    if class_name == "thought":
        quadrant_angles, quadrant_radii, quadrant_weights = collapse_to_quadrant_profile(
            adjusted_angles,
            adjusted_radii,
            sample_weights,
        )
        exponent_n, _ = fit_superellipse_exponent(
            quadrant_angles,
            quadrant_radii,
            quadrant_weights,
            a,
            b,
            class_name,
        )
        exponent_n = float(np.clip(exponent_n, 2.2, 6.8))
    elif abstract_mode:
        quadrant_angles, quadrant_radii, quadrant_weights = collapse_to_quadrant_profile(
            adjusted_angles,
            adjusted_radii,
            sample_weights,
        )
        exponent_n, _ = fit_superellipse_exponent(
            quadrant_angles,
            quadrant_radii,
            quadrant_weights,
            a,
            b,
            class_name,
        )
        exponent_n = float(np.clip(exponent_n, 1.9, 4.2))
    else:
        exponent_n, _ = fit_superellipse_exponent(
            adjusted_angles,
            adjusted_radii,
            sample_weights,
            a,
            b,
            class_name,
        )

    candidate_specs: list[tuple[str, np.ndarray, float]] = []
    scale_candidates = [1.0]
    if class_name in {"speech", "radio"}:
        scale_candidates = [0.98, 1.0, 1.02]
    elif class_name == "thought":
        scale_candidates = [0.92, 0.96, 1.0]

    min_dim = min(adj_width, adj_height)
    rounded_ratios = [0.10, 0.14, 0.18, 0.24, 0.30]
    if class_name == "thought":
        rounded_ratios = []

    for scale in scale_candidates:
        scaled_w = adj_width * scale
        scaled_h = adj_height * scale
        scaled_bbox = (
            adj_cx - scaled_w / 2.0,
            adj_cy - scaled_h / 2.0,
            scaled_w,
            scaled_h,
        )
        scaled_a = scaled_w / 2.0
        scaled_b = scaled_h / 2.0

        ellipse_poly = build_superellipse_polygon(adj_cx, adj_cy, scaled_a, scaled_b, 2.0)
        if class_name == "thought":
            candidate_specs.append(("thought_superellipse", polygon_to_mask(ellipse_poly, outer_mask.shape), 2.0))
            arc_poly = build_superellipse_polygon(adj_cx, adj_cy, scaled_a, scaled_b, exponent_n)
            candidate_specs.append(("thought_superellipse", polygon_to_mask(arc_poly, outer_mask.shape), exponent_n))
            if exponent_n > 3.6:
                boxy_n = min(6.8, max(3.8, exponent_n))
                boxy_poly = build_superellipse_polygon(adj_cx, adj_cy, scaled_a, scaled_b, boxy_n)
                candidate_specs.append(("thought_superellipse", polygon_to_mask(boxy_poly, outer_mask.shape), boxy_n))
        elif abstract_mode:
            candidate_specs.append(("abstract_ellipse", polygon_to_mask(ellipse_poly, outer_mask.shape), 2.0))
            arc_poly = build_superellipse_polygon(adj_cx, adj_cy, scaled_a, scaled_b, exponent_n)
            candidate_specs.append(("abstract_superellipse", polygon_to_mask(arc_poly, outer_mask.shape), exponent_n))
        else:
            candidate_specs.append(("ellipse", polygon_to_mask(ellipse_poly, outer_mask.shape), 2.0))

            superellipse_poly = build_superellipse_polygon(adj_cx, adj_cy, scaled_a, scaled_b, exponent_n)
            candidate_specs.append(("superellipse", polygon_to_mask(superellipse_poly, outer_mask.shape), exponent_n))

            if exponent_n > 3.1:
                boxy_n = min(8.0, max(4.0, exponent_n))
                boxy_poly = build_superellipse_polygon(adj_cx, adj_cy, scaled_a, scaled_b, boxy_n)
                candidate_specs.append(("boxy_superellipse", polygon_to_mask(boxy_poly, outer_mask.shape), boxy_n))

            for ratio in rounded_ratios:
                rx = min_dim * ratio * scale
                ry = rx * (0.94 + flatness.get("horizontal", 0.0) * 0.12)
                rr_mask = rounded_rect_mask(outer_mask.shape, scaled_bbox, rx, ry)
                candidate_specs.append(("rounded_rect", rr_mask, ratio))

    best_mask = candidate_specs[0][1]
    best_score = -1.0
    best_param = 2.0
    best_model = "ellipse"

    for model_name, candidate_mask, param in candidate_specs:
        score = candidate_mask_score(
            candidate_mask=candidate_mask,
            source_mask=score_mask,
            edge_map=edge_map,
            class_name=class_name,
            model_name=model_name,
            flatness=flatness,
            bbox_local=bbox_local,
            center_x=adj_cx,
            center_y=adj_cy,
            sample_angles=adjusted_angles,
            observed_radii=adjusted_radii,
        )
        if score > best_score:
            best_score = score
            best_mask = candidate_mask
            best_param = float(param)
            best_model = model_name

    if class_name in {"speech", "radio"} and not abstract_mode:
        source_area = float(np.sum(score_mask > 0))
        outer_area = float(np.sum(outer_mask > 0))
        if (
            best_score < 0.82
            and (
                best_model == "rounded_rect"
                or (outer_area > source_area * 1.16 and best_model in {"superellipse", "boxy_superellipse"})
            )
        ):
            fallback_poly = build_superellipse_polygon(adj_cx, adj_cy, a, b, 2.0)
            fallback_mask = polygon_to_mask(fallback_poly, outer_mask.shape)
            fallback_score = candidate_mask_score(
                candidate_mask=fallback_mask,
                source_mask=score_mask,
                edge_map=edge_map,
                class_name=class_name,
                model_name="fallback_ellipse",
                flatness=flatness,
                bbox_local=bbox_local,
                center_x=adj_cx,
                center_y=adj_cy,
                sample_angles=adjusted_angles,
                observed_radii=observed_radii,
            )
            if fallback_score >= best_score - 0.03:
                return fallback_mask, float(fallback_score), 2.0, len(sample_angles), "fallback_ellipse"

    if abstract_mode and candidate_failure_score(best_score, sample_weights, observed_radii, bbox_local):
        fallback_poly = build_superellipse_polygon(adj_cx, adj_cy, a, b, 2.0)
        fallback_mask = polygon_to_mask(fallback_poly, outer_mask.shape)
        fallback_score = candidate_mask_score(
            candidate_mask=fallback_mask,
            source_mask=score_mask,
            edge_map=edge_map,
            class_name=class_name,
            model_name="fallback_ellipse",
            flatness=flatness,
            bbox_local=bbox_local,
            center_x=adj_cx,
            center_y=adj_cy,
            sample_angles=adjusted_angles,
            observed_radii=observed_radii,
        )
        return fallback_mask, float(fallback_score), 2.0, len(sample_angles), "fallback_ellipse"

    return best_mask, float(np.clip(best_score, 0.0, 1.0)), best_param, len(sample_angles), best_model


def refine_bubble_superellipse(page_bgr: np.ndarray, bubble) -> SuperellipseBubble | None:
    class_name = str(getattr(bubble, "class_name", "") or "").strip().lower()
    if class_name not in TARGET_CLASSES:
        return None

    height, width = page_bgr.shape[:2]
    bx = int(round(getattr(bubble, "x", 0)))
    by = int(round(getattr(bubble, "y", 0)))
    bw = int(round(getattr(bubble, "w", 1)))
    bh = int(round(getattr(bubble, "h", 1)))
    bx, by, bw, bh = clip_rect(bx, by, bw, bh, width, height)

    expand_x = int(max(18, bw * 0.28))
    expand_y = int(max(18, bh * 0.28))
    rx = max(0, bx - expand_x)
    ry = max(0, by - expand_y)
    rx2 = min(width, bx + bw + expand_x)
    ry2 = min(height, by + bh + expand_y)
    roi = page_bgr[ry:ry2, rx:rx2].copy()
    bbox_local = (bx - rx, by - ry, bw, bh)

    outer_mask, _ = refine_outer_mask(roi, bbox_local, class_name)
    fit_mask, fit_score, exponent_n, sample_count, model_name = fit_candidate_shape(
        roi_bgr=roi,
        outer_mask=outer_mask,
        bbox_local=bbox_local,
        class_name=class_name,
    )

    return SuperellipseBubble(
        bubble_id=int(getattr(bubble, "id", -1)),
        class_name=class_name,
        confidence=float(getattr(bubble, "confidence", 0.0)),
        bbox=(bx, by, bw, bh),
        roi_rect=(rx, ry, roi.shape[1], roi.shape[0]),
        outer_mask=outer_mask,
        fit_mask=fit_mask,
        fit_score=float(fit_score),
        exponent_n=float(exponent_n),
        sample_count=int(sample_count),
        model_name=model_name,
    )


def draw_contours(target_bgr: np.ndarray, refined: SuperellipseBubble) -> None:
    rx, ry, _, _ = refined.roi_rect
    for mask, color, thickness in (
        (refined.outer_mask, (40, 220, 40), 2),
        (refined.fit_mask, (0, 220, 255), 2),
    ):
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        shifted = [c + np.array([[[rx, ry]]], dtype=np.int32) for c in contours]
        cv2.drawContours(target_bgr, shifted, -1, color, thickness)


def create_page_overlay(page_bgr: np.ndarray, refined_items: Iterable[SuperellipseBubble]) -> np.ndarray:
    overlay = page_bgr.copy()
    for item in refined_items:
        bx, by, bw, bh = item.bbox
        cv2.rectangle(overlay, (bx, by), (bx + bw, by + bh), (45, 75, 255), 2)
        draw_contours(overlay, item)
    return overlay


def crop_card(page_bgr: np.ndarray, refined: SuperellipseBubble) -> Image.Image:
    rx, ry, rw, rh = refined.roi_rect
    roi_rgb = cv2.cvtColor(page_bgr[ry:ry + rh, rx:rx + rw], cv2.COLOR_BGR2RGB)
    base = Image.fromarray(roi_rgb).convert("RGBA")
    base.alpha_composite(mask_to_rgba(refined.outer_mask, (30, 220, 30, 72)))
    base.alpha_composite(mask_to_rgba(refined.fit_mask, (255, 220, 40, 70)))

    draw = ImageDraw.Draw(base)
    font = get_font(max(14, int(min(base.size) * 0.08)))
    bx, by, bw, bh = refined.bbox
    box_local = (bx - rx, by - ry, bx - rx + bw, by - ry + bh)
    draw.rectangle(box_local, outline=(255, 90, 60, 255), width=3)
    label = (
        f"id {refined.bubble_id}  {refined.class_name}  score {refined.fit_score:.2f}  "
        f"{refined.model_name} {refined.exponent_n:.2f}"
    )
    tw, th = draw.textbbox((0, 0), label, font=font)[2:]
    draw.rounded_rectangle((8, 8, 20 + tw, 16 + th), radius=8, fill=(0, 0, 0, 170))
    draw.text((14, 11), label, fill=(255, 255, 255, 255), font=font)
    return base.convert("RGB")


def create_contact_sheet(page_bgr: np.ndarray, refined_items: list[SuperellipseBubble], limit: int) -> Image.Image:
    selected = sorted(
        refined_items,
        key=lambda item: (item.class_name == "square", item.fit_score, item.confidence),
        reverse=True,
    )[:limit]

    cards: list[Image.Image] = []
    for item in selected:
        card = crop_card(page_bgr, item)
        thumb_h = 360
        scale = thumb_h / max(1, card.size[1])
        new_size = (max(180, int(round(card.size[0] * scale))), thumb_h)
        cards.append(card.resize(new_size, Image.Resampling.LANCZOS))

    if not cards:
        return Image.new("RGB", (800, 220), (28, 28, 28))

    gap = 20
    columns = 2
    rows = math.ceil(len(cards) / columns)
    cell_w = max(card.size[0] for card in cards)
    cell_h = max(card.size[1] for card in cards)
    title_h = 56
    sheet = Image.new(
        "RGB",
        (gap + columns * (cell_w + gap), title_h + gap + rows * (cell_h + gap)),
        (24, 24, 28),
    )
    draw = ImageDraw.Draw(sheet)
    title_font = get_font(28)
    draw.text((gap, 12), "Ray-fitted V6 candidate-shape preview", fill=(240, 240, 240), font=title_font)

    for idx, card in enumerate(cards):
        col = idx % columns
        row = idx // columns
        x = gap + col * (cell_w + gap)
        y = title_h + gap + row * (cell_h + gap)
        sheet.paste(card, (x, y))

    return sheet


def write_page_artifacts(
    page_path: Path,
    page_bgr: np.ndarray,
    refined_items: list[SuperellipseBubble],
    output_dir: Path,
    limit_crops: int,
) -> dict:
    page_name = page_path.stem
    overlay = fit_preview(create_page_overlay(page_bgr, refined_items))
    overlay_path = output_dir / f"{page_name}_overlay.png"
    cv2.imwrite(str(overlay_path), overlay)

    contact = create_contact_sheet(page_bgr, refined_items, limit=limit_crops)
    contact_path = output_dir / f"{page_name}_crops.png"
    contact.save(contact_path)

    meta = {
        "page": page_path.name,
        "refined_count": len(refined_items),
        "classes": {},
        "items": [],
        "overlay_path": str(overlay_path),
        "contact_path": str(contact_path),
    }

    for item in refined_items:
        meta["classes"].setdefault(item.class_name, 0)
        meta["classes"][item.class_name] += 1
        meta["items"].append(
            {
                "id": item.bubble_id,
                "class_name": item.class_name,
                "confidence": round(item.confidence, 4),
                "bbox": list(item.bbox),
                "fit_score": round(item.fit_score, 4),
                "exponent_n": round(item.exponent_n, 4),
                "sample_count": item.sample_count,
                "model_name": item.model_name,
                "outer_area": int(np.sum(item.outer_mask > 0)),
                "fit_area": int(np.sum(item.fit_mask > 0)),
            }
        )

    return meta


def main() -> None:
    args = parse_args()
    input_path = Path(args.input)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    pages = list_pages(input_path, args.pages)
    if not pages:
        raise SystemExit("No pages found for superellipse experiment.")

    from utils.detector import BubbleDetector

    detector = BubbleDetector(str(Path(args.model)))
    summary = {"input": str(input_path), "pages": []}

    for page_path in pages:
        page_bgr = cv2.imread(str(page_path))
        if page_bgr is None:
            continue

        bubbles = detector.detect(str(page_path))
        refined_items: list[SuperellipseBubble] = []
        for bubble in bubbles:
            refined = refine_bubble_superellipse(page_bgr, bubble)
            if refined is not None:
                refined_items.append(refined)

        page_meta = write_page_artifacts(
            page_path=page_path,
            page_bgr=page_bgr,
            refined_items=refined_items,
            output_dir=output_dir,
            limit_crops=args.limit_crops,
        )
        summary["pages"].append(page_meta)
        print(
            f"[superellipse-preview] {page_path.name}: refined={len(refined_items)} "
            f"overlay={page_meta['overlay_path']}"
        )

    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[superellipse-preview] summary -> {summary_path}")


if __name__ == "__main__":
    main()
