# -*- coding: utf-8 -*-
"""Font-agnostic per-pixel CoolType support classifier."""

from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from sklearn.ensemble import HistGradientBoostingClassifier

from experiments.cooltype_compat_lab import GLYPH_GRID_TEXT, PHASE_COUNT, SPARSE_GLYPH_GRID_TEXT, SPARSE_PHASES, collision_probe_agreement, _iou, render_local_glyph_phase_grid, render_local_sparse_glyph_phase_grid
from utils.font_registry import get_font_path

TILE_W, TILE_H = 80, 70


def tile_features(mask: np.ndarray, phase: int):
    binary = mask > 0
    kernel = np.ones((5, 5), np.uint8)
    region = cv2.dilate(binary.astype(np.uint8), kernel) > 0
    ys, xs = np.nonzero(region)
    padded = np.pad(mask.astype(np.float32) / 255.0, 1)
    inside_distance = cv2.distanceTransform(binary.astype(np.uint8), cv2.DIST_L2, 3)
    outside_distance = cv2.distanceTransform((~binary).astype(np.uint8), cv2.DIST_L2, 3)
    glyph_ys, glyph_xs = np.nonzero(binary)
    if not len(glyph_xs):
        return np.empty((0, 17), np.float32), ys, xs
    left, right = glyph_xs.min(), glyph_xs.max(); top, bottom = glyph_ys.min(), glyph_ys.max()
    rows = []
    for y, x in zip(ys, xs):
        neighborhood = padded[y:y+3, x:x+3].reshape(-1)
        rows.append([
            *neighborhood,
            math.sin(phase*2*math.pi/64), math.cos(phase*2*math.pi/64),
            (x-left)/max(right-left, 1), (y-top)/max(bottom-top, 1),
            inside_distance[y, x], outside_distance[y, x],
            float(x == left), float(x == right),
        ])
    return np.asarray(rows, dtype=np.float32), ys, xs


def load_font_samples(reference_path: Path, font_path: str, training: bool):
    reference = np.asarray(Image.open(reference_path).convert("RGBA"))[:, :, 3]
    local = render_local_glyph_phase_grid(font_path, 30.0, 72.0)
    x_rows, y_rows = [], []
    tiles = []
    for phase in range(PHASE_COUNT):
        for glyph_index in range(len(GLYPH_GRID_TEXT)):
            x1, x2 = glyph_index*TILE_W, (glyph_index+1)*TILE_W; y1, y2 = phase*TILE_H, (phase+1)*TILE_H
            src, ref = local[y1:y2, x1:x2], reference[y1:y2, x1:x2]
            features, ys, xs = tile_features(src, phase)
            if training:
                x_rows.append(features); y_rows.append((ref[ys, xs] > 0).astype(np.uint8))
            tiles.append((features, ys, xs, src, ref))
    return (np.concatenate(x_rows), np.concatenate(y_rows), tiles) if training else tiles


def load_sparse_font_samples(reference_path: Path, font_path: str, training: bool = True):
    reference=np.asarray(Image.open(reference_path).convert("RGBA"))[:,:,3];local=render_local_sparse_glyph_phase_grid(font_path)
    x_rows=[];y_rows=[];tiles=[]
    for row,phase in enumerate(SPARSE_PHASES):
        for glyph_index in range(len(SPARSE_GLYPH_GRID_TEXT)):
            x1,x2=glyph_index*TILE_W,(glyph_index+1)*TILE_W;y1,y2=row*TILE_H,(row+1)*TILE_H
            src,ref=local[y1:y2,x1:x2],reference[y1:y2,x1:x2];features,ys,xs=tile_features(src,phase)
            if training:x_rows.append(features);y_rows.append((ref[ys,xs]>0).astype(np.uint8))
            tiles.append((features,ys,xs,src,ref))
    return (np.concatenate(x_rows),np.concatenate(y_rows),tiles) if training else tiles


def evaluate(model, tiles, probability_threshold: float = 0.5) -> dict:
    matches = tests = intersections = unions = 0
    mask_ratios = []
    changed_ratios = []
    confidence_margins = []
    for features, ys, xs, src, ref_alpha in tiles:
        candidate = np.zeros_like(src, dtype=bool)
        if len(features):
            probabilities = model.predict_proba(features)[:, 1]
            candidate[ys, xs] = probabilities >= probability_threshold
            confidence_margins.append(float(np.mean(np.abs(probabilities - probability_threshold))))
        reference = ref_alpha > 0
        baseline = src > 0
        mask_ratios.append(float(np.count_nonzero(candidate)) / max(int(np.count_nonzero(baseline)), 1))
        changed_ratios.append(float(np.count_nonzero(candidate != baseline)) / max(int(np.count_nonzero(baseline)), 1))
        m, t = collision_probe_agreement(reference, candidate); matches += m; tests += t
        intersections += int(np.count_nonzero(reference & candidate)); unions += int(np.count_nonzero(reference | candidate))
    return {
        "collision_decision_agreement": matches/tests,
        "binary_iou": intersections/unions,
        "mean_mask_ratio_to_freetype": float(np.mean(mask_ratios)),
        "mean_changed_ratio_to_freetype": float(np.mean(changed_ratios)),
        "mean_confidence_margin": float(np.mean(confidence_margins)),
    }


def main() -> int:
    specs = [
        ("photoshop_smooth.png", "2v_CCWildWordsRoman"),
        ("photoshop_arial_smooth.png", "ArialMT"),
        ("photoshop_comic_smooth.png", "ComicSansMS"),
        ("photoshop_impact_smooth.png", "Impact"),
        ("photoshop_times_smooth.png", "TimesNewRomanPSMT"),
        ("photoshop_verdana_smooth.png", "Verdana"),
        ("photoshop_trebuchet_smooth.png", "TrebuchetMS"),
        ("photoshop_calibri_smooth.png", "Calibri"),
        ("photoshop_bookman_smooth.png", "BookmanOldStyle"),
    ]
    datasets = [load_font_samples(Path("tmp/cooltype_glyph_grid")/filename, get_font_path(name), True) for filename, name in specs]
    sparse_specs = [
        ("photoshop_cambria.png", "Cambria"),
        ("photoshop_tahoma.png", "Tahoma"),
        ("photoshop_segoe.png", "SegoeUI"),
        ("photoshop_courier.png", "CourierNewPSMT"),
    ]
    datasets += [load_sparse_font_samples(Path("tmp/cooltype_sparse")/filename, get_font_path(name), True) for filename, name in sparse_specs]
    x_train = np.concatenate([item[0] for item in datasets]); y_train = np.concatenate([item[1] for item in datasets])
    model = HistGradientBoostingClassifier(max_iter=220, learning_rate=0.08, max_leaf_nodes=7, l2_regularization=0.3, class_weight="balanced", random_state=42)
    model.fit(x_train, y_train)
    validation_sets={
        "CenturySchoolbook":load_font_samples(Path("tmp/cooltype_glyph_grid/photoshop_century_schoolbook_smooth.png"),get_font_path("CenturySchoolbook"),False),
        "PalatinoLinotype":load_font_samples(Path("tmp/cooltype_glyph_grid/photoshop_palatino_smooth.png"),get_font_path("PalatinoLinotype"),False),
    }
    heldout = load_font_samples(Path("tmp/cooltype_glyph_grid/photoshop_georgia_smooth.png"), get_font_path("Georgia"), False)
    threshold_candidates=[]
    for t in list(np.linspace(.05,.95,19))+[.96,.97,.98,.99]:
        per_font={name:evaluate(model,tiles,float(t)) for name,tiles in validation_sets.items()}
        threshold_candidates.append({"probability_threshold":float(t),"minimum_collision_agreement":min(v["collision_decision_agreement"] for v in per_font.values()),"mean_collision_agreement":float(np.mean([v["collision_decision_agreement"] for v in per_font.values()])),"per_font":per_font})
    ratio_trials=[]
    for target_ratio in np.linspace(.70,.98,29):
        per_font={}
        for font_name in validation_sets:
            chosen=min(threshold_candidates,key=lambda item:abs(item["per_font"][font_name]["mean_mask_ratio_to_freetype"]-target_ratio))
            per_font[font_name]={"probability_threshold":chosen["probability_threshold"],**chosen["per_font"][font_name]}
        ratio_trials.append({"target_mask_ratio":float(target_ratio),"minimum_collision_agreement":min(v["collision_decision_agreement"] for v in per_font.values()),"minimum_binary_iou":min(v["binary_iou"] for v in per_font.values()),"per_font":per_font})
    viable=[item for item in ratio_trials if item["minimum_binary_iou"]>=.85]
    calibration_status="ok" if viable else "validation_fidelity_failed"
    selection_pool=viable if viable else ratio_trials
    selected=max(selection_pool,key=lambda item:(item["minimum_binary_iou"],item["minimum_collision_agreement"]))
    heldout_threshold_rows=[{"probability_threshold":float(t),**evaluate(model,heldout,float(t))} for t in list(np.linspace(.05,.95,19))+[.96,.97,.98,.99]]
    heldout_choice=min(heldout_threshold_rows,key=lambda item:abs(item["mean_mask_ratio_to_freetype"]-selected["target_mask_ratio"]))
    heldout_result = heldout_choice
    diagnostic_sweep=[{"probability_threshold":float(t),**evaluate(model,heldout,float(t))} for t in np.linspace(.60,.99,40)]
    diagnostic_best=max(diagnostic_sweep,key=lambda item:(item["collision_decision_agreement"],item["binary_iou"]))
    report = {"train_fonts": [name for _, name in specs] + [name for _, name in sparse_specs], "validation_fonts":list(validation_sets), "calibration":"adaptive mask ratio", "calibration_status":calibration_status, "selected_on_validation":selected, "held_out_font": "Georgia", "train_pixels": int(len(x_train)), "heldout_result": heldout_result, "diagnostic_oracle_threshold_on_heldout":diagnostic_best}
    root=Path("tmp/pixel_edge_cooltype");root.mkdir(parents=True,exist_ok=True);(root/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(report,ensure_ascii=False,indent=2));return 0


if __name__ == "__main__": raise SystemExit(main())
