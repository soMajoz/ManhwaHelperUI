# -*- coding: utf-8 -*-
"""Audit exact font-face identity for Photoshop CoolType holdouts.

Photoshop text parity cannot key calibration only by family name: a family can
map to several files/faces/styles, and a wrong face swamps any raster policy
improvement.  This script stays in the experimental sandbox and records the
effect on sparse collision probes.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from experiments.binary_fine_grid_edge_holdout import load_sparse_font, score
from utils.font_registry import get_font_path


def sparse_score(reference_filename: str, font_path: str) -> dict:
    root = Path("tmp/cooltype_glyph_grid")
    rows = load_sparse_font(root, Path(font_path).stem, Path(font_path).stem, reference_filename, font_path)
    prediction_rows = [(target, baseline, baseline) for _, _, _, target, baseline in rows]
    return score(prediction_rows, 0)


def nonzero_alpha(reference_filename: str) -> dict:
    alpha = np.asarray(Image.open(Path("tmp/cooltype_sparse") / reference_filename).convert("RGBA"))[:, :, 3]
    active = alpha[alpha > 0]
    return {
        "size": list(alpha.shape[::-1]),
        "nonzero": int(active.size),
        "max": int(alpha.max()),
        "mean_nonzero": float(active.mean()) if active.size else 0.0,
    }


def main() -> int:
    user_fonts = Path.home() / "AppData" / "Local" / "Microsoft" / "Windows" / "Fonts"
    candidates = {
        "cambria_registry": get_font_path("Cambria"),
        "cambria_regular_ttc_face0": str(user_fonts / "cambria.ttc"),
        "garamond_registry": get_font_path("Garamond"),
        "garamond_regular": str(user_fonts / "GARA.TTF"),
        "garamond_bold": str(user_fonts / "GARABD.TTF"),
        "garamond_italic": str(user_fonts / "GARAIT.TTF"),
    }
    report = {
        "note": "Family-name lookup is not a safe calibration key; exact file/face/style is required.",
        "references": {
            "cambria_sparse": nonzero_alpha("photoshop_cambria.png"),
            "garamond_sparse": nonzero_alpha("photoshop_garamond.png"),
        },
        "paths": candidates,
        "scores": {
            "cambria_registry_vs_reference": sparse_score("photoshop_cambria.png", candidates["cambria_registry"]),
            "cambria_regular_ttc_face0_vs_reference": sparse_score("photoshop_cambria.png", candidates["cambria_regular_ttc_face0"]),
            "garamond_registry_vs_reference": sparse_score("photoshop_garamond.png", candidates["garamond_registry"]),
            "garamond_regular_vs_reference": sparse_score("photoshop_garamond.png", candidates["garamond_regular"]),
            "garamond_bold_vs_reference": sparse_score("photoshop_garamond.png", candidates["garamond_bold"]),
            "garamond_italic_vs_reference": sparse_score("photoshop_garamond.png", candidates["garamond_italic"]),
        },
    }
    output = Path("tmp/cooltype_glyph_grid/font_face_identity_audit.json")
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
