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
from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tests.experimental_bubble_boundary_preview import fit_preview, get_font, mask_to_rgba
from tests.experimental_bubble_superellipse_preview import (
    FULL_CIRCLE,
    angular_delta,
    biggest_connected_component,
    build_center_seed,
    build_edge_map,
    build_superellipse_polygon,
    candidate_edge_score,
    center_patch_lab,
    clip_rect,
    ensure_odd,
    fill_holes,
    polygon_to_mask,
    ray_exit_radius,
    smooth_circular,
    superellipse_radius,
)


@dataclass
class ScreamBubble:
    bubble_id: int
    class_name: str
    confidence: float
    bbox: tuple[int, int, int, int]
    roi_rect: tuple[int, int, int, int]
    rough_mask: np.ndarray
    fit_mask: np.ndarray
    fill_mask: np.ndarray
    fit_score: float
    spike_count: int
    sample_count: int
    model_name: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Standalone scream-bubble mask fitting experiment on image pages."
    )
    parser.add_argument("--input", required=True, help="Folder with stitched pages or a single image.")
    parser.add_argument("--output", required=True, help="Folder for preview artifacts.")
    parser.add_argument("--pages", nargs="*", default=None, help="Optional page filenames.")
    parser.add_argument("--limit-crops", type=int, default=10, help="Max crop cards per page.")
    return parser.parse_args()


def center_color_thresholds(color_dist: np.ndarray, bbox_mask: np.ndarray) -> list[float]:
    allowed = color_dist[bbox_mask > 0]
    if allowed.size < 64:
        allowed = color_dist.reshape(-1)
    p30 = float(np.percentile(allowed, 30))
    p40 = float(np.percentile(allowed, 40))
    p55 = float(np.percentile(allowed, 55))
    return [
        float(np.clip(p30, 10.0, 34.0)),
        float(np.clip(p40, 12.0, 42.0)),
        float(np.clip(p55, 14.0, 54.0)),
    ]


def smooth_linear_profile(values: np.ndarray, radius: int) -> np.ndarray:
    if len(values) == 0 or radius <= 0:
        return values.copy()
    kernel = np.ones(radius * 2 + 1, dtype=np.float32)
    kernel /= kernel.sum()
    padded = np.pad(values.astype(np.float32), (radius, radius), mode="edge")
    out = np.convolve(padded, kernel, mode="same")
    return out[radius:-radius].astype(np.float32)


def circular_median(values: np.ndarray, radius: int) -> np.ndarray:
    if len(values) == 0 or radius <= 0:
        return values.copy()
    out = np.zeros_like(values, dtype=np.float32)
    length = len(values)
    for idx in range(length):
        window = [float(values[(idx + shift) % length]) for shift in range(-radius, radius + 1)]
        out[idx] = float(np.median(window))
    return out


def build_scream_signal_maps(
    roi_bgr: np.ndarray,
    bbox_local: tuple[int, int, int, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    bx, by, bw, bh = bbox_local
    lab = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    target = center_patch_lab(roi_bgr, bbox_local, scale=0.20)
    diff = lab - target.reshape(1, 1, 3)
    color_dist = np.sqrt(np.sum(diff * diff, axis=2))

    h, w = roi_bgr.shape[:2]
    bbox_mask = np.zeros((h, w), dtype=np.uint8)
    pad_x = int(round(bw * 0.05))
    pad_y = int(round(bh * 0.05))
    x0, y0, ww, hh = clip_rect(bx - pad_x, by - pad_y, bw + pad_x * 2, bh + pad_y * 2, w, h)
    cv2.rectangle(bbox_mask, (x0, y0), (x0 + ww, y0 + hh), 255, thickness=-1)

    allowed = color_dist[bbox_mask > 0]
    if allowed.size < 64:
        allowed = color_dist.reshape(-1)
    scale = float(np.clip(np.percentile(allowed, 42), 10.0, 38.0))
    similarity = np.exp(-((color_dist / max(scale, 1e-6)) ** 2)).astype(np.float32)

    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    sobel_x = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
    grad = cv2.magnitude(sobel_x, sobel_y)
    grad = grad / max(1.0, float(np.percentile(grad, 98)))
    grad = np.clip(grad, 0.0, 1.0).astype(np.float32)

    edge = (build_edge_map(roi_bgr).astype(np.float32) / 255.0).astype(np.float32)
    darkness = np.clip((target[0] - lab[:, :, 0]) / 28.0, 0.0, 1.0).astype(np.float32)
    return similarity, grad, edge, darkness


def build_scream_fill_mask(
    roi_bgr: np.ndarray,
    bbox_local: tuple[int, int, int, int],
) -> np.ndarray:
    bx, by, bw, bh = bbox_local
    h, w = roi_bgr.shape[:2]
    lab = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    target = center_patch_lab(roi_bgr, bbox_local, scale=0.22)
    diff = lab - target.reshape(1, 1, 3)
    color_dist = np.sqrt(np.sum(diff * diff, axis=2))

    pad_x = int(round(bw * 0.08))
    pad_y = int(round(bh * 0.08))
    x0, y0, ww, hh = clip_rect(bx - pad_x, by - pad_y, bw + pad_x * 2, bh + pad_y * 2, w, h)
    bbox_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.rectangle(bbox_mask, (x0, y0), (x0 + ww, y0 + hh), 255, thickness=-1)

    seed_mask = build_center_seed((h, w), bbox_local, scale=0.11)
    best = np.zeros((h, w), dtype=np.uint8)
    min_area = max(64, int(bw * bh * 0.18))
    max_area = int(bw * bh * 0.95)
    kernel_size = ensure_odd(max(7, int(round(min(bw, bh) * 0.08))))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))

    for threshold in center_color_thresholds(color_dist, bbox_mask):
        candidate = np.where((color_dist <= threshold) & (bbox_mask > 0), 255, 0).astype(np.uint8)
        candidate = cv2.morphologyEx(candidate, cv2.MORPH_CLOSE, kernel, iterations=1)
        candidate = biggest_connected_component(candidate, seed_mask=seed_mask)
        candidate = fill_holes(candidate)
        area = int(np.sum(candidate > 0))
        if area >= min_area:
            best = candidate
            if area <= max_area:
                break
        elif area > np.sum(best > 0):
            best = candidate

    if np.sum(best > 0) < min_area:
        ellipse = build_superellipse_polygon(
            bx + bw / 2.0,
            by + bh / 2.0,
            bw / 2.0,
            bh / 2.0,
            2.0,
        )
        return polygon_to_mask(ellipse, (h, w))

    return best


def build_scream_rough_mask(
    roi_bgr: np.ndarray,
    bbox_local: tuple[int, int, int, int],
    fill_mask: np.ndarray,
) -> np.ndarray:
    bx, by, bw, bh = bbox_local
    h, w = roi_bgr.shape[:2]
    dilate = ensure_odd(max(7, int(round(min(bw, bh) * 0.07))))
    grow_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate, dilate))
    rough = cv2.dilate(fill_mask, grow_kernel, iterations=1)

    border_mask = np.zeros((h, w), dtype=np.uint8)
    pad_x = int(round(bw * 0.08))
    pad_y = int(round(bh * 0.08))
    x0, y0, ww, hh = clip_rect(bx - pad_x, by - pad_y, bw + pad_x * 2, bh + pad_y * 2, w, h)
    cv2.rectangle(border_mask, (x0, y0), (x0 + ww, y0 + hh), 255, thickness=-1)
    rough = cv2.bitwise_and(rough, border_mask)

    close_k = ensure_odd(max(7, int(round(min(bw, bh) * 0.05))))
    open_k = ensure_odd(max(3, int(round(min(bw, bh) * 0.02))))
    rough = cv2.morphologyEx(rough, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_k, close_k)), iterations=1)
    rough = fill_holes(rough)
    rough = cv2.morphologyEx(rough, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_k, open_k)), iterations=1)
    rough = biggest_connected_component(rough, seed_mask=fill_mask)
    rough = fill_holes(rough)
    return rough


def local_maxima_indices(values: np.ndarray, threshold: float) -> list[int]:
    if len(values) < 3:
        return []
    indices: list[int] = []
    for idx in range(len(values)):
        prev_value = float(values[(idx - 1) % len(values)])
        curr_value = float(values[idx])
        next_value = float(values[(idx + 1) % len(values)])
        if curr_value >= prev_value and curr_value >= next_value and curr_value > threshold:
            indices.append(idx)
    return indices


def detect_spike_count(spike_signal: np.ndarray, min_dim: float) -> int:
    threshold = max(3.0, min_dim * 0.035)
    return len(local_maxima_indices(spike_signal, threshold=threshold))


def sample_scream_radii(
    roi_bgr: np.ndarray,
    fill_mask: np.ndarray,
    rough_mask: np.ndarray,
    bbox_local: tuple[int, int, int, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    bx, by, bw, bh = bbox_local
    cx = bx + bw / 2.0
    cy = by + bh / 2.0
    a = bw / 2.0
    b = bh / 2.0
    min_dim = float(min(bw, bh))
    max_radius = max(a, b) * 1.28
    aspect = bw / max(1.0, bh)
    base_n = 2.0 if 0.88 <= aspect <= 1.12 else 2.10
    similarity_map, grad_map, edge_map, darkness_map = build_scream_signal_maps(roi_bgr, bbox_local)
    ray_count = 180
    angles: list[float] = []
    tip_radii: list[float] = []
    weights: list[float] = []
    expected_radii: list[float] = []

    for i in range(ray_count):
        theta = (FULL_CIRCLE * i) / ray_count
        expected = superellipse_radius(theta, a, b, base_n)
        fill_exit = ray_exit_radius(fill_mask, cx, cy, theta, max_radius=max_radius)
        rough_exit = ray_exit_radius(rough_mask, cx, cy, theta, max_radius=max_radius)

        if fill_exit <= 1.0:
            fill_exit = expected * 0.78

        search_start = max(expected * 0.48, fill_exit * 0.88, 6.0)
        search_end = min(
            max_radius,
            max(search_start + 6.0, min(expected * 1.10, max(fill_exit + min_dim * 0.18, rough_exit * 1.02))),
        )

        radial_positions = np.linspace(
            search_start,
            search_end,
            num=max(32, int((search_end - search_start) * 3.0)),
            dtype=np.float32,
        )
        sim_values = np.zeros(len(radial_positions), dtype=np.float32)
        grad_values = np.zeros(len(radial_positions), dtype=np.float32)
        edge_values = np.zeros(len(radial_positions), dtype=np.float32)
        dark_values = np.zeros(len(radial_positions), dtype=np.float32)

        cos_theta = math.cos(theta)
        sin_theta = math.sin(theta)
        for idx, radius in enumerate(radial_positions):
            x = int(round(cx + cos_theta * float(radius)))
            y = int(round(cy + sin_theta * float(radius)))
            if x < 0 or y < 0 or y >= roi_bgr.shape[0] or x >= roi_bgr.shape[1]:
                continue
            sim_values[idx] = similarity_map[y, x]
            grad_values[idx] = grad_map[y, x]
            edge_values[idx] = edge_map[y, x]
            dark_values[idx] = darkness_map[y, x]

        sim_smooth = smooth_linear_profile(sim_values, radius=2)
        grad_smooth = smooth_linear_profile(grad_values, radius=1)
        edge_smooth = smooth_linear_profile(edge_values, radius=1)
        dark_smooth = smooth_linear_profile(dark_values, radius=1)

        sim_drop = np.zeros_like(sim_smooth)
        if len(sim_smooth) >= 5:
            sim_drop[2:-2] = np.clip(sim_smooth[:-4] - sim_smooth[4:], 0.0, 1.0)

        radius_penalty = np.exp(-(((radial_positions - fill_exit) / max(6.0, min_dim * 0.12)) ** 2) * 0.35)
        score = (
            grad_smooth * 0.32
            + edge_smooth * 0.28
            + sim_drop * 0.26
            + dark_smooth * 0.14
        ) * radius_penalty.astype(np.float32)

        best_idx = int(np.argmax(score)) if len(score) else 0
        chosen_radius = float(radial_positions[best_idx]) if len(radial_positions) else expected
        chosen_radius = float(np.clip(chosen_radius, expected * 0.78, search_end))

        confidence = 0.16
        if len(score):
            confidence += min(0.56, float(score[best_idx]) * 0.95)
        if abs(chosen_radius - fill_exit) <= min_dim * 0.10:
            confidence += 0.10
        if len(sim_smooth) and sim_smooth[max(0, best_idx - 1)] >= 0.42:
            confidence += 0.08

        angles.append(theta)
        tip_radii.append(chosen_radius)
        weights.append(float(np.clip(confidence, 0.10, 1.0)))
        expected_radii.append(float(expected))

    angle_arr = np.array(angles, dtype=np.float32)
    observed = np.array(tip_radii, dtype=np.float32)
    weight_arr = np.array(weights, dtype=np.float32)
    expected_arr = np.array(expected_radii, dtype=np.float32)

    denoised = circular_median(observed, radius=1)
    base_radii = smooth_circular(denoised, radius=8)
    spike_signal = np.abs(denoised - base_radii)
    spike_threshold = max(2.0, min_dim * 0.018)
    spike_signal[spike_signal < spike_threshold] = 0.0

    spike_count = detect_spike_count(spike_signal, min_dim=min_dim)
    final_radii = denoised.copy()
    final_radii = 0.82 * final_radii + 0.18 * smooth_circular(final_radii, radius=2)
    final_radii = np.maximum(final_radii, expected_arr * 0.72)
    final_radii = np.minimum(final_radii, max_radius)

    points = np.column_stack(
        (
            cx + np.cos(angle_arr) * final_radii,
            cy + np.sin(angle_arr) * final_radii,
        )
    ).astype(np.float32)
    return angle_arr, final_radii.astype(np.float32), weight_arr, points, spike_count


def build_scan_score(
    sim_values: np.ndarray,
    grad_values: np.ndarray,
    edge_values: np.ndarray,
    dark_values: np.ndarray,
    direction: str,
) -> np.ndarray:
    sim_values = sim_values.astype(np.float32)
    grad_values = grad_values.astype(np.float32)
    edge_values = edge_values.astype(np.float32)
    dark_values = dark_values.astype(np.float32)

    inward_gain = np.zeros_like(sim_values)
    if len(sim_values) >= 5:
        if direction in {"top", "left"}:
            inward_gain[2:-2] = np.clip(sim_values[4:] - sim_values[:-4], 0.0, 1.0)
        else:
            inward_gain[2:-2] = np.clip(sim_values[:-4] - sim_values[4:], 0.0, 1.0)

    score = (
        grad_values * 0.34
        + edge_values * 0.28
        + inward_gain * 0.26
        + dark_values * 0.12
    )
    return smooth_linear_profile(score, radius=1)


def choose_index_near_anchor(
    positions: np.ndarray,
    scores: np.ndarray,
    anchor_pos: float,
    window: float,
) -> tuple[float, float]:
    if len(positions) == 0:
        return float(anchor_pos), 0.0

    band = np.abs(positions - float(anchor_pos)) <= max(2.0, float(window))
    if not np.any(band):
        idx = int(np.argmax(scores))
        return float(positions[idx]), float(scores[idx])

    local_positions = positions[band]
    local_scores = scores[band]
    idx = int(np.argmax(local_scores))
    return float(local_positions[idx]), float(local_scores[idx])


def scan_top_profile(
    similarity_map: np.ndarray,
    grad_map: np.ndarray,
    edge_map: np.ndarray,
    darkness_map: np.ndarray,
    fill_mask: np.ndarray,
    bbox_local: tuple[int, int, int, int],
) -> tuple[np.ndarray, np.ndarray]:
    bx, by, bw, bh = bbox_local
    xs = np.linspace(bx, bx + bw - 1, num=max(36, bw // 6), dtype=np.float32)
    ys: list[float] = []
    confidences: list[float] = []
    max_lift = max(12, int(round(bh * 0.18)))
    max_down = max(8, int(round(bh * 0.06)))

    for x_float in xs:
        x = int(round(x_float))
        fill_hits = np.where(fill_mask[:, x] > 0)[0]
        fill_top = int(fill_hits.min()) if len(fill_hits) else int(round(by + bh * 0.18))
        y0 = max(0, fill_top - max_lift)
        y1 = min(similarity_map.shape[0] - 1, fill_top + max_down)
        positions = np.arange(y0, y1 + 1, dtype=np.float32)
        sim_values = similarity_map[y0:y1 + 1, x]
        grad_values = grad_map[y0:y1 + 1, x]
        edge_values = edge_map[y0:y1 + 1, x]
        dark_values = darkness_map[y0:y1 + 1, x]
        score = build_scan_score(sim_values, grad_values, edge_values, dark_values, direction="top")
        chosen, conf = choose_index_near_anchor(positions, score, anchor_pos=fill_top - 2.0, window=max_lift * 0.7)
        ys.append(chosen)
        confidences.append(conf)

    return xs, np.array(ys, dtype=np.float32)


def scan_bottom_profile(
    similarity_map: np.ndarray,
    grad_map: np.ndarray,
    edge_map: np.ndarray,
    darkness_map: np.ndarray,
    fill_mask: np.ndarray,
    bbox_local: tuple[int, int, int, int],
) -> tuple[np.ndarray, np.ndarray]:
    bx, by, bw, bh = bbox_local
    xs = np.linspace(bx, bx + bw - 1, num=max(36, bw // 6), dtype=np.float32)
    ys: list[float] = []
    max_lift = max(12, int(round(bh * 0.18)))
    max_up = max(8, int(round(bh * 0.06)))

    for x_float in xs:
        x = int(round(x_float))
        fill_hits = np.where(fill_mask[:, x] > 0)[0]
        fill_bottom = int(fill_hits.max()) if len(fill_hits) else int(round(by + bh * 0.82))
        y0 = max(0, fill_bottom - max_up)
        y1 = min(similarity_map.shape[0] - 1, fill_bottom + max_lift)
        positions = np.arange(y0, y1 + 1, dtype=np.float32)
        sim_values = similarity_map[y0:y1 + 1, x]
        grad_values = grad_map[y0:y1 + 1, x]
        edge_values = edge_map[y0:y1 + 1, x]
        dark_values = darkness_map[y0:y1 + 1, x]
        score = build_scan_score(sim_values, grad_values, edge_values, dark_values, direction="bottom")
        chosen, _ = choose_index_near_anchor(positions, score, anchor_pos=fill_bottom + 2.0, window=max_lift * 0.7)
        ys.append(chosen)

    return xs, np.array(ys, dtype=np.float32)


def scan_left_profile(
    similarity_map: np.ndarray,
    grad_map: np.ndarray,
    edge_map: np.ndarray,
    darkness_map: np.ndarray,
    fill_mask: np.ndarray,
    bbox_local: tuple[int, int, int, int],
) -> tuple[np.ndarray, np.ndarray]:
    bx, by, bw, bh = bbox_local
    ys = np.linspace(by, by + bh - 1, num=max(36, bh // 6), dtype=np.float32)
    xs: list[float] = []
    max_lift = max(12, int(round(bw * 0.18)))
    max_in = max(8, int(round(bw * 0.06)))

    for y_float in ys:
        y = int(round(y_float))
        fill_hits = np.where(fill_mask[y, :] > 0)[0]
        fill_left = int(fill_hits.min()) if len(fill_hits) else int(round(bx + bw * 0.18))
        x0 = max(0, fill_left - max_lift)
        x1 = min(similarity_map.shape[1] - 1, fill_left + max_in)
        positions = np.arange(x0, x1 + 1, dtype=np.float32)
        sim_values = similarity_map[y, x0:x1 + 1]
        grad_values = grad_map[y, x0:x1 + 1]
        edge_values = edge_map[y, x0:x1 + 1]
        dark_values = darkness_map[y, x0:x1 + 1]
        score = build_scan_score(sim_values, grad_values, edge_values, dark_values, direction="left")
        chosen, _ = choose_index_near_anchor(positions, score, anchor_pos=fill_left - 2.0, window=max_lift * 0.7)
        xs.append(chosen)

    return np.array(xs, dtype=np.float32), ys


def scan_right_profile(
    similarity_map: np.ndarray,
    grad_map: np.ndarray,
    edge_map: np.ndarray,
    darkness_map: np.ndarray,
    fill_mask: np.ndarray,
    bbox_local: tuple[int, int, int, int],
) -> tuple[np.ndarray, np.ndarray]:
    bx, by, bw, bh = bbox_local
    ys = np.linspace(by, by + bh - 1, num=max(36, bh // 6), dtype=np.float32)
    xs: list[float] = []
    max_lift = max(12, int(round(bw * 0.18)))
    max_in = max(8, int(round(bw * 0.06)))

    for y_float in ys:
        y = int(round(y_float))
        fill_hits = np.where(fill_mask[y, :] > 0)[0]
        fill_right = int(fill_hits.max()) if len(fill_hits) else int(round(bx + bw * 0.82))
        x0 = max(0, fill_right - max_in)
        x1 = min(similarity_map.shape[1] - 1, fill_right + max_lift)
        positions = np.arange(x0, x1 + 1, dtype=np.float32)
        sim_values = similarity_map[y, x0:x1 + 1]
        grad_values = grad_map[y, x0:x1 + 1]
        edge_values = edge_map[y, x0:x1 + 1]
        dark_values = darkness_map[y, x0:x1 + 1]
        score = build_scan_score(sim_values, grad_values, edge_values, dark_values, direction="right")
        chosen, _ = choose_index_near_anchor(positions, score, anchor_pos=fill_right + 2.0, window=max_lift * 0.7)
        xs.append(chosen)

    return np.array(xs, dtype=np.float32), ys


def profile_smooth(values: np.ndarray, limit: float, radius: int = 3) -> np.ndarray:
    smoothed = smooth_linear_profile(values, radius=radius)
    baseline = smooth_linear_profile(smoothed, radius=max(radius + 2, 6))
    out = baseline + np.clip(smoothed - baseline, -limit, limit)
    return out.astype(np.float32)


def build_profile_candidate_mask(
    roi_bgr: np.ndarray,
    fill_mask: np.ndarray,
    bbox_local: tuple[int, int, int, int],
) -> tuple[np.ndarray, int]:
    bx, by, bw, bh = bbox_local
    similarity_map, grad_map, edge_map, darkness_map = build_scream_signal_maps(roi_bgr, bbox_local)

    top_x, top_y = scan_top_profile(similarity_map, grad_map, edge_map, darkness_map, fill_mask, bbox_local)
    bottom_x, bottom_y = scan_bottom_profile(similarity_map, grad_map, edge_map, darkness_map, fill_mask, bbox_local)
    left_x, left_y = scan_left_profile(similarity_map, grad_map, edge_map, darkness_map, fill_mask, bbox_local)
    right_x, right_y = scan_right_profile(similarity_map, grad_map, edge_map, darkness_map, fill_mask, bbox_local)

    top_y = profile_smooth(top_y, limit=max(4.0, bh * 0.05), radius=3)
    bottom_y = profile_smooth(bottom_y, limit=max(4.0, bh * 0.05), radius=3)
    left_x = profile_smooth(left_x, limit=max(4.0, bw * 0.05), radius=3)
    right_x = profile_smooth(right_x, limit=max(4.0, bw * 0.05), radius=3)

    top_points = np.column_stack((top_x, top_y))
    right_points = np.column_stack((right_x, right_y))
    bottom_points = np.column_stack((bottom_x[::-1], bottom_y[::-1]))
    left_points = np.column_stack((left_x[::-1], left_y[::-1]))

    polygon = np.vstack((top_points, right_points, bottom_points, left_points)).astype(np.float32)
    contour = np.round(polygon).astype(np.int32)
    mask = polygon_to_mask(contour, roi_bgr.shape[:2])
    mask = fill_holes(mask)

    center_x = bx + bw / 2.0
    center_y = by + bh / 2.0
    angles = np.mod(np.arctan2(polygon[:, 1] - center_y, polygon[:, 0] - center_x), FULL_CIRCLE)
    radii = np.sqrt((polygon[:, 0] - center_x) ** 2 + (polygon[:, 1] - center_y) ** 2)
    order = np.argsort(angles)
    if len(order) > 0:
        spike_signal = np.abs(radii[order] - smooth_circular(radii[order].astype(np.float32), radius=8))
        spike_count = detect_spike_count(spike_signal, min_dim=float(min(bw, bh)))
    else:
        spike_count = 0
    return mask, spike_count


def catmull_rom_closed(points: np.ndarray, samples_per_segment: int = 18) -> np.ndarray:
    if len(points) < 4:
        return points.astype(np.float32)
    out: list[np.ndarray] = []
    count = len(points)
    for idx in range(count):
        p0 = points[(idx - 1) % count].astype(np.float32)
        p1 = points[idx].astype(np.float32)
        p2 = points[(idx + 1) % count].astype(np.float32)
        p3 = points[(idx + 2) % count].astype(np.float32)
        for step in range(samples_per_segment):
            t = step / float(samples_per_segment)
            t2 = t * t
            t3 = t2 * t
            point = 0.5 * (
                (2.0 * p1)
                + (-p0 + p2) * t
                + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
                + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
            )
            out.append(point)
    return np.array(out, dtype=np.float32)


def choose_anchor_radius(
    similarity_map: np.ndarray,
    grad_map: np.ndarray,
    edge_map: np.ndarray,
    darkness_map: np.ndarray,
    fill_mask: np.ndarray,
    center_x: float,
    center_y: float,
    theta: float,
    expected_radius: float,
    min_radius: float,
    max_radius: float,
    target_radius: float,
) -> tuple[float, float]:
    radii = np.linspace(min_radius, max_radius, num=max(28, int((max_radius - min_radius) * 2.5)), dtype=np.float32)
    sim_values = np.zeros(len(radii), dtype=np.float32)
    grad_values = np.zeros(len(radii), dtype=np.float32)
    edge_values = np.zeros(len(radii), dtype=np.float32)
    dark_values = np.zeros(len(radii), dtype=np.float32)

    cos_theta = math.cos(theta)
    sin_theta = math.sin(theta)
    for idx, radius in enumerate(radii):
        x = int(round(center_x + cos_theta * float(radius)))
        y = int(round(center_y + sin_theta * float(radius)))
        if x < 0 or y < 0 or y >= similarity_map.shape[0] or x >= similarity_map.shape[1]:
            continue
        sim_values[idx] = similarity_map[y, x]
        grad_values[idx] = grad_map[y, x]
        edge_values[idx] = edge_map[y, x]
        dark_values[idx] = darkness_map[y, x]

    sim_smooth = smooth_linear_profile(sim_values, radius=2)
    grad_smooth = smooth_linear_profile(grad_values, radius=1)
    edge_smooth = smooth_linear_profile(edge_values, radius=1)
    dark_smooth = smooth_linear_profile(dark_values, radius=1)
    sim_drop = np.zeros_like(sim_smooth)
    if len(sim_smooth) >= 5:
        sim_drop[2:-2] = np.clip(sim_smooth[:-4] - sim_smooth[4:], 0.0, 1.0)
    prior = np.exp(-(((radii - target_radius) / max(6.0, abs(max_radius - min_radius) * 0.40)) ** 2) * 0.7)
    score = (
        grad_smooth * 0.32
        + edge_smooth * 0.30
        + sim_drop * 0.24
        + dark_smooth * 0.14
    ) * prior.astype(np.float32)

    if len(score) == 0:
        return float(expected_radius), 0.0
    best_idx = int(np.argmax(score))
    return float(radii[best_idx]), float(score[best_idx])


def build_anchor_candidate_mask(
    roi_bgr: np.ndarray,
    fill_mask: np.ndarray,
    bbox_local: tuple[int, int, int, int],
) -> tuple[np.ndarray, int]:
    bx, by, bw, bh = bbox_local
    cx = bx + bw / 2.0
    cy = by + bh / 2.0
    a = bw / 2.0
    b = bh / 2.0
    max_radius = max(a, b) * 1.22

    similarity_map, grad_map, edge_map, darkness_map = build_scream_signal_maps(roi_bgr, bbox_local)
    template = [
        (-90.0, 1.00),
        (-60.0, 0.90),
        (-30.0, 0.98),
        (0.0, 0.84),
        (30.0, 0.97),
        (60.0, 0.88),
        (90.0, 0.82),
        (120.0, 0.88),
        (150.0, 0.97),
        (180.0, 0.84),
        (210.0, 0.98),
        (240.0, 0.90),
    ]

    anchor_points: list[list[float]] = []
    angle_values: list[float] = []
    observed_strength: list[float] = []

    for deg, multiplier in template:
        theta = math.radians(deg)
        theta_norm = theta % FULL_CIRCLE
        expected = superellipse_radius(theta_norm, a, b, 2.02)
        fill_exit = ray_exit_radius(fill_mask, cx, cy, theta_norm, max_radius=max_radius)
        target = max(fill_exit * 0.98, expected * multiplier)
        min_r = max(expected * (0.74 if multiplier < 0.9 else 0.86), fill_exit * 0.96)
        max_r = min(max_radius, expected * (1.04 if multiplier >= 0.96 else 0.96))

        chosen_radius, strength = choose_anchor_radius(
            similarity_map=similarity_map,
            grad_map=grad_map,
            edge_map=edge_map,
            darkness_map=darkness_map,
            fill_mask=fill_mask,
            center_x=cx,
            center_y=cy,
            theta=theta_norm,
            expected_radius=expected,
            min_radius=min_r,
            max_radius=max(max_r, min_r + 4.0),
            target_radius=target,
        )
        anchor_points.append([
            cx + math.cos(theta_norm) * chosen_radius,
            cy + math.sin(theta_norm) * chosen_radius,
        ])
        angle_values.append(theta_norm)
        observed_strength.append(strength)

    if observed_strength:
        strengths = np.array(observed_strength, dtype=np.float32)
        if float(np.mean(strengths)) > 0.10:
            adjusted_points: list[list[float]] = []
            for idx, (deg, multiplier) in enumerate(template):
                theta = math.radians(deg) % FULL_CIRCLE
                expected = superellipse_radius(theta, a, b, 2.02)
                strength_scale = float(np.clip(0.82 + strengths[idx] * 0.55, 0.82, 1.12))
                target = expected * (1.0 + (multiplier - 1.0) * strength_scale)
                adjusted_points.append([
                    cx + math.cos(theta) * target,
                    cy + math.sin(theta) * target,
                ])
            anchor_points = adjusted_points

    spline = catmull_rom_closed(np.array(anchor_points, dtype=np.float32), samples_per_segment=22)
    polygon = np.round(spline).astype(np.int32)
    mask = polygon_to_mask(polygon, roi_bgr.shape[:2])
    mask = fill_holes(mask)

    center_x = cx
    center_y = cy
    angles = np.mod(np.arctan2(spline[:, 1] - center_y, spline[:, 0] - center_x), FULL_CIRCLE)
    radii = np.sqrt((spline[:, 0] - center_x) ** 2 + (spline[:, 1] - center_y) ** 2)
    order = np.argsort(angles)
    spike_signal = np.abs(radii[order] - smooth_circular(radii[order].astype(np.float32), radius=10))
    spike_count = detect_spike_count(spike_signal, min_dim=float(min(bw, bh)))
    return mask, spike_count


def build_family_candidate_mask(
    roi_shape: tuple[int, int],
    bbox_local: tuple[int, int, int, int],
    sample_angles: np.ndarray,
    observed_radii: np.ndarray,
    sample_weights: np.ndarray,
) -> tuple[np.ndarray, int]:
    bx, by, bw, bh = bbox_local
    cx = bx + bw / 2.0
    cy = by + bh / 2.0
    a = bw / 2.0
    b = bh / 2.0

    if len(sample_angles) < 24:
        base = build_superellipse_polygon(cx, cy, a, b, 2.0)
        return polygon_to_mask(base, roi_shape), 0

    def weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
        order = np.argsort(values)
        v = values[order]
        w = weights[order]
        cdf = np.cumsum(w)
        if float(cdf[-1]) <= 1e-6:
            return float(np.median(values))
        target = q * float(cdf[-1])
        idx = int(np.searchsorted(cdf, target, side="left"))
        idx = max(0, min(idx, len(v) - 1))
        return float(v[idx])

    def sector_value(center_deg: float, half_deg: float, mode: str, fallback_mult: float) -> float:
        center = math.radians(center_deg) % FULL_CIRCLE
        half = math.radians(half_deg)
        mask = np.array([angular_delta(float(theta), center) <= half for theta in sample_angles])
        if np.sum(mask) < 4:
            return float(superellipse_radius(center, a, b, 2.02) * fallback_mult)
        values = observed_radii[mask].astype(np.float32)
        weights = np.clip(sample_weights[mask].astype(np.float32), 0.05, 1.0)
        expected_value = float(superellipse_radius(center, a, b, 2.02))
        if mode == "peak":
            chosen = weighted_quantile(values, weights, 0.82)
            return float(np.clip(chosen, expected_value * 0.92, expected_value * 1.10))
        chosen = weighted_quantile(values, weights, 0.22)
        return float(np.clip(chosen, expected_value * 0.76, expected_value * 0.96))

    anchor_spec = [
        (-90.0, 22.0, "peak", 1.00),
        (-40.0, 18.0, "valley", 0.86),
        (0.0, 22.0, "peak", 1.00),
        (50.0, 18.0, "valley", 0.84),
        (90.0, 24.0, "peak", 0.98),
        (130.0, 18.0, "valley", 0.84),
        (180.0, 22.0, "peak", 1.00),
        (230.0, 18.0, "valley", 0.86),
    ]

    anchor_angles = np.array([math.radians(deg) % FULL_CIRCLE for deg, _, _, _ in anchor_spec], dtype=np.float32)
    anchor_radii = np.array(
        [sector_value(deg, half_deg, mode, fallback_mult) for deg, half_deg, mode, fallback_mult in anchor_spec],
        dtype=np.float32,
    )

    dense_angles = np.linspace(0.0, FULL_CIRCLE, num=240, endpoint=False, dtype=np.float32)
    wrapped_angles = np.concatenate([anchor_angles - FULL_CIRCLE, anchor_angles, anchor_angles + FULL_CIRCLE]).astype(np.float32)
    wrapped_radii = np.concatenate([anchor_radii, anchor_radii, anchor_radii]).astype(np.float32)
    dense_radii = np.interp(dense_angles, wrapped_angles, wrapped_radii).astype(np.float32)
    dense_radii = 0.84 * dense_radii + 0.16 * smooth_circular(dense_radii.astype(np.float32), radius=4)

    points = np.column_stack(
        (
            cx + np.cos(dense_angles) * dense_radii,
            cy + np.sin(dense_angles) * dense_radii,
        )
    ).astype(np.float32)
    polygon = np.round(points).astype(np.int32)
    mask = polygon_to_mask(polygon, roi_shape)
    mask = fill_holes(mask)

    signal = np.abs(dense_radii - smooth_circular(dense_radii.astype(np.float32), radius=10))
    spike_count = detect_spike_count(signal.astype(np.float32), min_dim=float(min(bw, bh)))
    return mask, spike_count


def build_scream_candidate_mask(
    roi_shape: tuple[int, int],
    points: np.ndarray,
) -> np.ndarray:
    polygon = np.round(points).astype(np.int32)
    mask = polygon_to_mask(polygon, roi_shape)
    mask = fill_holes(mask)
    return mask


def score_scream_candidate(
    candidate_mask: np.ndarray,
    rough_mask: np.ndarray,
    fill_mask: np.ndarray,
    roi_bgr: np.ndarray,
    sample_weights: np.ndarray,
    spike_count: int,
    bbox_local: tuple[int, int, int, int],
) -> float:
    inter = float(np.sum((candidate_mask > 0) & (rough_mask > 0)))
    cand_area = float(max(1, np.sum(candidate_mask > 0)))
    rough_area = float(max(1, np.sum(rough_mask > 0)))
    union = max(1.0, cand_area + rough_area - inter)
    iou = inter / union
    precision = inter / cand_area
    recall = inter / rough_area
    edge_score = candidate_edge_score(candidate_mask, build_edge_map(roi_bgr))

    fill_area = float(np.sum(fill_mask > 0))
    fill_cover = float(np.sum((candidate_mask > 0) & (fill_mask > 0))) / max(1.0, fill_area)
    avg_conf = float(np.mean(sample_weights)) if len(sample_weights) else 0.0
    spike_bonus = float(np.clip(spike_count / 10.0, 0.0, 1.0))

    bx, by, bw, bh = bbox_local
    bounds = np.where(candidate_mask > 0)
    if len(bounds[0]) == 0:
        return 0.0
    cand_h = float(bounds[0].max() - bounds[0].min() + 1)
    cand_w = float(bounds[1].max() - bounds[1].min() + 1)
    bbox_agreement = float(
        math.exp(
            -(
                abs(cand_w - bw) / max(1.0, bw) * 1.3
                + abs(cand_h - bh) / max(1.0, bh) * 1.3
            )
        )
    )

    area_ratio = cand_area / max(1.0, bw * bh)
    area_prior = float(np.clip(1.0 - abs(area_ratio - 0.62) / 0.38, 0.0, 1.0))

    score = (
        iou * 0.12
        + precision * 0.08
        + recall * 0.08
        + edge_score * 0.28
        + fill_cover * 0.20
        + avg_conf * 0.12
        + bbox_agreement * 0.06
        + area_prior * 0.04
        + spike_bonus * 0.02
    )
    return float(np.clip(score, 0.0, 1.0))


def fallback_scream_mask(
    rough_mask: np.ndarray,
    bbox_local: tuple[int, int, int, int],
) -> tuple[np.ndarray, str]:
    rough_area = int(np.sum(rough_mask > 0))
    bx, by, bw, bh = bbox_local
    bbox_area = max(1, bw * bh)
    if rough_area >= int(bbox_area * 0.55):
        return rough_mask, "fallback_rough"

    ellipse = build_superellipse_polygon(
        bx + bw / 2.0,
        by + bh / 2.0,
        bw / 2.0,
        bh / 2.0,
        2.0,
    )
    return polygon_to_mask(ellipse, rough_mask.shape), "fallback_ellipse"


def fit_scream_mask(
    roi_bgr: np.ndarray,
    bbox_local: tuple[int, int, int, int],
) -> tuple[np.ndarray, np.ndarray, float, int, int, str]:
    fill_mask = build_scream_fill_mask(roi_bgr, bbox_local)
    rough_mask = build_scream_rough_mask(roi_bgr, bbox_local, fill_mask)
    angles, radii, weights, points, spike_count = sample_scream_radii(
        roi_bgr=roi_bgr,
        fill_mask=fill_mask,
        rough_mask=rough_mask,
        bbox_local=bbox_local,
    )

    if len(angles) < 24:
        fallback_mask, fallback_name = fallback_scream_mask(rough_mask, bbox_local)
        return fill_mask, fallback_mask, 0.0, spike_count, len(angles), fallback_name

    radial_mask = build_scream_candidate_mask(rough_mask.shape, points)
    radial_score = score_scream_candidate(
        candidate_mask=radial_mask,
        rough_mask=rough_mask,
        fill_mask=fill_mask,
        roi_bgr=roi_bgr,
        sample_weights=weights,
        spike_count=spike_count,
        bbox_local=bbox_local,
    )
    profile_mask, profile_spikes = build_profile_candidate_mask(
        roi_bgr=roi_bgr,
        fill_mask=fill_mask,
        bbox_local=bbox_local,
    )
    profile_score = score_scream_candidate(
        candidate_mask=profile_mask,
        rough_mask=rough_mask,
        fill_mask=fill_mask,
        roi_bgr=roi_bgr,
        sample_weights=weights,
        spike_count=profile_spikes,
        bbox_local=bbox_local,
    )
    anchor_mask, anchor_spikes = build_anchor_candidate_mask(
        roi_bgr=roi_bgr,
        fill_mask=fill_mask,
        bbox_local=bbox_local,
    )
    anchor_score = score_scream_candidate(
        candidate_mask=anchor_mask,
        rough_mask=rough_mask,
        fill_mask=fill_mask,
        roi_bgr=roi_bgr,
        sample_weights=weights,
        spike_count=anchor_spikes,
        bbox_local=bbox_local,
    )
    family_mask, family_spikes = build_family_candidate_mask(
        roi_shape=rough_mask.shape,
        bbox_local=bbox_local,
        sample_angles=angles,
        observed_radii=radii,
        sample_weights=weights,
    )
    family_score = score_scream_candidate(
        candidate_mask=family_mask,
        rough_mask=rough_mask,
        fill_mask=fill_mask,
        roi_bgr=roi_bgr,
        sample_weights=weights,
        spike_count=family_spikes,
        bbox_local=bbox_local,
    )

    if family_score >= radial_score - 0.20 and family_score >= max(anchor_score, profile_score) - 0.10:
        candidate_mask = family_mask
        score = family_score
        chosen_spikes = family_spikes
        chosen_model = "scream_family"
    elif anchor_score >= profile_score and anchor_score >= radial_score:
        candidate_mask = anchor_mask
        score = anchor_score
        chosen_spikes = anchor_spikes
        chosen_model = "scream_anchor"
    elif profile_score >= radial_score:
        candidate_mask = profile_mask
        score = profile_score
        chosen_spikes = profile_spikes
        chosen_model = "scream_profile"
    else:
        candidate_mask = radial_mask
        score = radial_score
        chosen_spikes = spike_count
        chosen_model = "scream_star"

    avg_conf = float(np.mean(weights)) if len(weights) else 0.0
    min_dim = float(min(bbox_local[2], bbox_local[3]))
    radius_spread = float(np.std(radii) / max(1.0, min_dim))
    failed = bool(score < 0.73 or avg_conf < 0.24 or radius_spread > 0.26)
    if failed:
        fallback_mask, fallback_name = fallback_scream_mask(rough_mask, bbox_local)
        fallback_score = score_scream_candidate(
            candidate_mask=fallback_mask,
            rough_mask=rough_mask,
            fill_mask=fill_mask,
            roi_bgr=roi_bgr,
            sample_weights=weights,
            spike_count=spike_count,
            bbox_local=bbox_local,
        )
        return fill_mask, fallback_mask, float(fallback_score), chosen_spikes, len(angles), fallback_name

    if chosen_model == "scream_profile":
        model_name = "scream_profile"
    elif chosen_model == "scream_anchor":
        model_name = "scream_anchor"
    elif chosen_model == "scream_family":
        model_name = "scream_family"
    else:
        model_name = "scream_star" if chosen_spikes >= 4 else "scream_soft_star"
    return fill_mask, candidate_mask, float(score), chosen_spikes, len(angles), model_name


def refine_scream_bubble(page_bgr: np.ndarray, bubble) -> ScreamBubble | None:
    class_name = str(getattr(bubble, "class_name", "") or "").strip().lower()
    if class_name != "screams":
        return None

    height, width = page_bgr.shape[:2]
    bx = int(round(getattr(bubble, "x", 0)))
    by = int(round(getattr(bubble, "y", 0)))
    bw = int(round(getattr(bubble, "w", 1)))
    bh = int(round(getattr(bubble, "h", 1)))
    bx, by, bw, bh = clip_rect(bx, by, bw, bh, width, height)

    expand_x = int(max(22, bw * 0.26))
    expand_y = int(max(22, bh * 0.26))
    rx = max(0, bx - expand_x)
    ry = max(0, by - expand_y)
    rx2 = min(width, bx + bw + expand_x)
    ry2 = min(height, by + bh + expand_y)
    roi = page_bgr[ry:ry2, rx:rx2].copy()
    bbox_local = (bx - rx, by - ry, bw, bh)

    fill_mask, fit_mask, fit_score, spike_count, sample_count, model_name = fit_scream_mask(roi, bbox_local)
    rough_mask = build_scream_rough_mask(roi, bbox_local, fill_mask)

    return ScreamBubble(
        bubble_id=int(getattr(bubble, "id", -1)),
        class_name=class_name,
        confidence=float(getattr(bubble, "confidence", 1.0)),
        bbox=(bx, by, bw, bh),
        roi_rect=(rx, ry, roi.shape[1], roi.shape[0]),
        rough_mask=rough_mask,
        fit_mask=fit_mask,
        fill_mask=fill_mask,
        fit_score=float(fit_score),
        spike_count=int(spike_count),
        sample_count=int(sample_count),
        model_name=model_name,
    )


def draw_contours(target_bgr: np.ndarray, refined: ScreamBubble) -> None:
    rx, ry, _, _ = refined.roi_rect
    for mask, color, thickness in (
        (refined.rough_mask, (40, 220, 40), 2),
        (refined.fit_mask, (0, 220, 255), 2),
    ):
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        shifted = [c + np.array([[[rx, ry]]], dtype=np.int32) for c in contours]
        cv2.drawContours(target_bgr, shifted, -1, color, thickness)


def create_page_overlay(page_bgr: np.ndarray, refined_items: Iterable[ScreamBubble]) -> np.ndarray:
    overlay = page_bgr.copy()
    for item in refined_items:
        bx, by, bw, bh = item.bbox
        cv2.rectangle(overlay, (bx, by), (bx + bw, by + bh), (45, 75, 255), 2)
        draw_contours(overlay, item)
    return overlay


def crop_card(page_bgr: np.ndarray, refined: ScreamBubble) -> Image.Image:
    rx, ry, rw, rh = refined.roi_rect
    roi_rgb = cv2.cvtColor(page_bgr[ry:ry + rh, rx:rx + rw], cv2.COLOR_BGR2RGB)
    base = Image.fromarray(roi_rgb).convert("RGBA")
    base.alpha_composite(mask_to_rgba(refined.fill_mask, (255, 230, 60, 70)))
    base.alpha_composite(mask_to_rgba(refined.rough_mask, (30, 220, 30, 70)))
    base.alpha_composite(mask_to_rgba(refined.fit_mask, (255, 90, 60, 72)))

    draw = ImageDraw.Draw(base)
    font = get_font(max(14, int(min(base.size) * 0.08)))
    bx, by, bw, bh = refined.bbox
    box_local = (bx - rx, by - ry, bx - rx + bw, by - ry + bh)
    draw.rectangle(box_local, outline=(255, 90, 60, 255), width=3)
    label = (
        f"id {refined.bubble_id}  {refined.class_name}  score {refined.fit_score:.2f}  "
        f"{refined.model_name}  spikes {refined.spike_count}"
    )
    tw, th = draw.textbbox((0, 0), label, font=font)[2:]
    draw.rounded_rectangle((8, 8, 20 + tw, 16 + th), radius=8, fill=(0, 0, 0, 170))
    draw.text((14, 11), label, fill=(255, 255, 255, 255), font=font)
    return base.convert("RGB")


def create_contact_sheet(page_bgr: np.ndarray, refined_items: list[ScreamBubble], limit: int) -> Image.Image:
    selected = sorted(
        refined_items,
        key=lambda item: (item.fit_score, item.spike_count, item.confidence),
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
    draw.text((gap, 12), "Scream mask preview", fill=(240, 240, 240), font=title_font)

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
    refined_items: list[ScreamBubble],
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
        "items": [],
        "overlay_path": str(overlay_path),
        "contact_path": str(contact_path),
    }

    for item in refined_items:
        meta["items"].append(
            {
                "id": item.bubble_id,
                "class_name": item.class_name,
                "confidence": round(item.confidence, 4),
                "bbox": list(item.bbox),
                "fit_score": round(item.fit_score, 4),
                "spike_count": item.spike_count,
                "sample_count": item.sample_count,
                "model_name": item.model_name,
                "rough_area": int(np.sum(item.rough_mask > 0)),
                "fit_area": int(np.sum(item.fit_mask > 0)),
                "fill_area": int(np.sum(item.fill_mask > 0)),
            }
        )

    return meta


def main() -> None:
    args = parse_args()
    input_path = Path(args.input)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "input": str(input_path),
        "note": "Use the PSD+TXT runner for real scream experiments.",
        "pages": [],
    }
    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[scream-preview] summary -> {summary_path}")


if __name__ == "__main__":
    main()
