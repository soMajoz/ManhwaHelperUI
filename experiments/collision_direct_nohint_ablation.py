"""Compare direct unhinted FreeType coverage with the current supersampled source.

Static CoolType analysis showed raw table parsing and the independent Strong
ablation rejected ordinary FreeType hinting.  This report evaluates the direct
unhinted renderer on exactly the current collision validation/heldout splits;
it changes no runtime code and cannot open the parity gate.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from experiments.binary_fine_grid_edge_holdout import DISCOVERY, DISCOVERY_SIZES, SPARSE_DISCOVERY, score
from experiments.cooltype_compat_lab import render_local_glyph_phase_grid, render_local_sparse_glyph_phase_grid
from experiments.cooltype_static_xref import DEFAULT_OUTPUT as STATIC_XREF_REPORT
from utils.font_registry import get_font_path


ROOT = Path("tmp/cooltype_glyph_grid")
OUTPUT = ROOT / "collision_direct_nohint_ablation.json"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _rows(reference: np.ndarray, local: np.ndarray, *, tile_h: int = 70, tile_w: int = 80) -> list:
    if reference.shape != local.shape:
        raise RuntimeError(f"reference/local geometry mismatch: {reference.shape} vs {local.shape}")
    rows = []
    for y1 in range(0, reference.shape[0], tile_h):
        for x1 in range(0, reference.shape[1], tile_w):
            target = reference[y1:y1 + tile_h, x1:x1 + tile_w] > 0
            candidate = local[y1:y1 + tile_h, x1:x1 + tile_w] > 0
            rows.append((target, candidate, candidate))
    return rows


def load_full(font_name: str, slug: str, size_pt: float = 30.0) -> list:
    suffix = "" if size_pt == 30.0 else f"_{int(size_pt)}pt"
    reference = np.asarray(Image.open(ROOT / f"photoshop_{slug}{suffix}_strong.png").convert("RGBA"))[:, :, 3]
    local = render_local_glyph_phase_grid(get_font_path(font_name), size_pt, 72.0)
    return _rows(reference, local)


def load_sparse(font_name: str, slug: str) -> list:
    reference = np.asarray(Image.open(ROOT.parent / "cooltype_sparse" / f"photoshop_{slug}_strong.png").convert("RGBA"))[:, :, 3]
    local = render_local_sparse_glyph_phase_grid(get_font_path(font_name), 30.0, 72.0)
    return _rows(reference, local)


def build_ablation(output_path: Path = OUTPUT) -> dict:
    if not STATIC_XREF_REPORT.exists():
        raise RuntimeError("static CoolType xref report is required before this hypothesis")
    datasets = {
        "validation_full": load_full("TimesNewRomanPSMT", "times"),
        "validation_sparse": load_sparse("TimesNewRomanPSMT", "times"),
        "heldout_full": load_full("Verdana", "verdana"),
        "heldout_sparse": load_sparse("Verdana", "verdana"),
        "heldout_12pt": load_full("Verdana", "verdana", 12.0),
        "heldout_18pt": load_full("Verdana", "verdana", 18.0),
    }
    # Discovery is reported only for orientation; it is not used to pick a
    # policy in this raw-source comparison.
    discovery = {
        f"{font}_{size:g}": score(load_full(font, slug, size), 0)
        for font, slug, size in ((*[(font, slug, 30.0) for font, slug in DISCOVERY], *DISCOVERY_SIZES))
    }
    discovery.update({f"{font}_sparse": score(load_sparse(font, slug), 0) for font, slug in SPARSE_DISCOVERY})
    metrics = {name: score(rows, 0) for name, rows in datasets.items()}
    total = sum(int(value["probe_mismatches"]) for value in metrics.values())
    report = {
        "schema": "cooltype-collision-direct-nohint-ablation-v1",
        "method": "direct PhaseAwareOfflineGlyphRenderer with FT_LOAD_NO_HINTING; no CoolType DLL load/call",
        "static_xref_report_sha256": _sha256(STATIC_XREF_REPORT),
        "selection_protocol": "raw source only; validation and heldouts are never used to tune it",
        "validation_and_heldout": metrics,
        "total_probe_mismatches": total,
        "discovery_orientation": discovery,
        "decision": "candidate_source_only" if total == 0 else "rejected_nonzero_direct_nohint_source",
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(build_ablation(), ensure_ascii=False, indent=2))
