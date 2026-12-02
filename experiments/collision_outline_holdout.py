"""Freeze and measure an independent collision holdout before model work.

This is deliberately a measurement contract, not a runtime artifact.  The
capture uses Photoshop once, offline; all later verification is local and
checks the exact font file and exported PNG checksum.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from experiments.cooltype_compat_lab import GLYPH_GRID_TEXT, PHASE_COUNT, capture_glyph_phase_grid
from experiments.local_cooltype_api import FontFaceIdentity
from utils.font_registry import get_font_path


ROOT = Path("tmp/collision_outline_holdout")
FREEZE_PATH = ROOT / "route_freeze.json"
REPORT_PATH = ROOT / "measurement_report.json"
REFERENCE_PATH = ROOT / "photoshop_tahoma_30pt_strong.png"
FONT_NAME = "Tahoma"
FONT_SIZE_PT = 30.0
DPI = 72.0
PROFILE = "strong"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _source_hashes() -> dict[str, str]:
    sources = (
        Path("experiments/collision_outline_holdout.py"),
        Path("experiments/cooltype_compat_lab.py"),
    )
    return {str(path).replace("\\", "/"): _sha256(path) for path in sources}


def _identity_payload(identity: FontFaceIdentity) -> dict[str, Any]:
    return {
        "path": identity.path,
        "face_index": identity.face_index,
        "postscript_name": identity.postscript_name,
        "sha256": identity.sha256,
        "units_per_em": identity.units_per_em,
        "font_revision": identity.font_revision,
    }


def freeze_holdout(root: Path = ROOT) -> dict[str, Any]:
    """Write the immutable capture contract, before any Photoshop data exists."""
    freeze_path = root / FREEZE_PATH.name
    if freeze_path.exists():
        return json.loads(freeze_path.read_text(encoding="utf-8"))
    identity = FontFaceIdentity.from_file(get_font_path(FONT_NAME))
    payload = {
        "schema": "cooltype-collision-outline-holdout-freeze-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "independent post-selection collision holdout; never discovery or threshold selection",
        "contract": {
            "font_name": FONT_NAME,
            "font_identity": _identity_payload(identity),
            "font_size_pt": FONT_SIZE_PT,
            "dpi": DPI,
            "anti_alias": PROFILE,
            "glyphs": GLYPH_GRID_TEXT,
            "phase_count": PHASE_COUNT,
            "tile_width_px": 80,
            "tile_height_px": 70,
            "reference_filename": REFERENCE_PATH.name,
            "expected_alpha_shape": [PHASE_COUNT * 70, len(GLYPH_GRID_TEXT) * 80],
        },
        "capture_sources_sha256": _source_hashes(),
    }
    root.mkdir(parents=True, exist_ok=True)
    freeze_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def _read_freeze(root: Path) -> dict[str, Any]:
    path = root / FREEZE_PATH.name
    if not path.exists():
        raise RuntimeError("holdout must be frozen before Photoshop capture")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema") != "cooltype-collision-outline-holdout-freeze-v1":
        raise RuntimeError("unsupported collision holdout freeze schema")
    if payload.get("capture_sources_sha256") != _source_hashes():
        raise RuntimeError("capture source changed after holdout freeze; capture is invalid")
    return payload


def capture_and_seal_holdout(root: Path = ROOT) -> dict[str, Any]:
    """Perform the one permitted offline measurement and seal its checksum."""
    freeze = _read_freeze(root)
    contract = freeze["contract"]
    reference_path = root / contract["reference_filename"]
    report_path = root / REPORT_PATH.name
    if report_path.exists():
        return verify_holdout(root)
    if reference_path.exists():
        raise RuntimeError("unsealed holdout PNG exists; delete it only after auditing its provenance")
    capture_glyph_phase_grid(
        reference_path,
        contract["font_name"],
        float(contract["font_size_pt"]),
        float(contract["dpi"]),
        str(contract["anti_alias"]),
        glyphs=str(contract["glyphs"]),
        phase_count=int(contract["phase_count"]),
    )
    alpha = np.asarray(Image.open(reference_path).convert("RGBA"))[:, :, 3]
    if list(alpha.shape) != contract["expected_alpha_shape"] or not np.any(alpha):
        raise RuntimeError("captured holdout does not match its frozen geometry")
    report = {
        "schema": "cooltype-collision-outline-holdout-measurement-v1",
        "freeze_sha256": _sha256(root / FREEZE_PATH.name),
        "reference_sha256": _sha256(reference_path),
        "alpha_shape": list(alpha.shape),
        "ink_pixels": int(np.count_nonzero(alpha)),
        "sealed_utc": datetime.now(timezone.utc).isoformat(),
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return verify_holdout(root)


def verify_holdout(root: Path = ROOT) -> dict[str, Any]:
    """Verify the frozen contract and return the sealed measurement metadata."""
    freeze = _read_freeze(root)
    report_path = root / REPORT_PATH.name
    if not report_path.exists():
        raise RuntimeError("holdout is frozen but not measured")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report.get("schema") != "cooltype-collision-outline-holdout-measurement-v1":
        raise RuntimeError("unsupported collision holdout report schema")
    if report.get("freeze_sha256") != _sha256(root / FREEZE_PATH.name):
        raise RuntimeError("holdout freeze changed after measurement")
    contract = freeze["contract"]
    identity = FontFaceIdentity.from_file(contract["font_identity"]["path"], int(contract["font_identity"]["face_index"]))
    if _identity_payload(identity) != contract["font_identity"]:
        raise RuntimeError("Tahoma font identity changed after holdout freeze")
    reference_path = root / contract["reference_filename"]
    if not reference_path.exists() or report.get("reference_sha256") != _sha256(reference_path):
        raise RuntimeError("holdout reference checksum mismatch")
    alpha = np.asarray(Image.open(reference_path).convert("RGBA"))[:, :, 3]
    if list(alpha.shape) != contract["expected_alpha_shape"] or list(alpha.shape) != report.get("alpha_shape"):
        raise RuntimeError("holdout reference geometry mismatch")
    if int(np.count_nonzero(alpha)) != int(report.get("ink_pixels", -1)):
        raise RuntimeError("holdout reference ink changed")
    return {"freeze": freeze, "report": report, "reference_path": str(reference_path.resolve())}


if __name__ == "__main__":
    freeze_holdout()
    print(json.dumps(capture_and_seal_holdout(), ensure_ascii=False, indent=2))
