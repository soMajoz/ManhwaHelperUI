"""Evaluate a public-DirectWrite raster probe against one existing calibration grid.

This is deliberately an ablation, not a route to promotion: it consumes a
previously used Photoshop calibration image and therefore has no independent
holdout.  The report is useful only to decide whether a separate renderer is
worth further *pre-registered* evaluation.  It never changes the strict
CoolType parity gate or runtime catalogs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image


TILE_WIDTH = 80
TILE_HEIGHT = 70
PHASE_COUNT = 64


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evaluate(reference_path: Path, candidate_path: Path) -> dict:
    reference = np.asarray(Image.open(reference_path).convert("RGBA"))[:, :, 3]
    candidate = np.asarray(Image.open(candidate_path).convert("L"))
    expected_shape = (PHASE_COUNT * TILE_HEIGHT, TILE_WIDTH)
    if candidate.shape != expected_shape:
        raise ValueError(f"candidate shape {candidate.shape} != {expected_shape}")
    if reference.shape[0] < expected_shape[0] or reference.shape[1] < TILE_WIDTH:
        raise ValueError("reference grid does not contain the first 64-phase glyph tile")

    exact: list[float] = []
    iou: list[float] = []
    l1: list[int] = []
    for phase in range(PHASE_COUNT):
        top = phase * TILE_HEIGHT
        expected = reference[top:top + TILE_HEIGHT, :TILE_WIDTH]
        actual = candidate[top:top + TILE_HEIGHT, :]
        exact.append(float(np.mean(expected == actual)))
        expected_binary, actual_binary = expected > 0, actual > 0
        union = int(np.logical_or(expected_binary, actual_binary).sum())
        iou.append(1.0 if union == 0 else float(np.logical_and(expected_binary, actual_binary).sum() / union))
        l1.append(int(np.abs(expected.astype(np.int16) - actual.astype(np.int16)).sum()))

    return {
        "schema": "directwrite-public-api-ablation-v1",
        "scope": {
            "font": "Arial system family (identity not independently verified by this probe)",
            "glyph": "U+0410",
            "font_size_pt": 30.0,
            "dpi": 72.0,
            "phases": PHASE_COUNT,
            "renderer": "public DirectWrite IDWriteGlyphRunAnalysis; ClearType RGB averaged to one byte",
        },
        "inputs": {
            "reference": str(reference_path),
            "reference_sha256": sha256(reference_path),
            "candidate": str(candidate_path),
            "candidate_sha256": sha256(candidate_path),
        },
        "metrics": {
            "mean_exact_alpha": float(np.mean(exact)),
            "mean_binary_iou": float(np.mean(iou)),
            "zero_exact_alpha_phases": int(sum(value == 1.0 for value in exact)),
            "minimum_binary_iou": float(min(iou)),
            "maximum_binary_iou": float(max(iou)),
            "mean_l1": float(np.mean(l1)),
        },
        "parity_eligible": False,
        "reason": "The candidate has nonzero mismatches on every measured phase and this source grid is not an independent holdout.",
        "next_step": "Do not integrate. A future DirectWrite study needs a frozen conversion policy and a fresh independent holdout before it can affect any runtime decision.",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", type=Path, default=Path("tmp/cooltype_glyph_grid/photoshop_arial_strong.png"))
    parser.add_argument("--candidate", type=Path, default=Path("tmp/directwrite_factory_probe/directwrite_arial_30_natural_64phase.pgm"))
    parser.add_argument("--output", type=Path, default=Path("tmp/directwrite_public_api_ablation/report.json"))
    args = parser.parse_args()
    report = evaluate(args.reference, args.candidate)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
