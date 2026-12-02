"""Local runtime probe for a checksum-bound horizontal exact-run route."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from experiments.exact_document_horizontal_collision_policy import ExactDocumentHorizontalCollisionPolicy
from experiments.exact_document_horizontal_phase_atlas import ExactDocumentHorizontalPhaseAtlas, ExactDocumentHorizontalPhaseAtlasCatalog
from experiments.exact_document_run_atlas import _spec_from_payload
from experiments.exact_document_run_backend import ExactDocumentRunBackend


def probe(root: Path, phase: int) -> dict:
    """Verify visual/collision consistency and fail-closed similar-run lookup."""
    root = Path(root)
    freeze = json.loads((root / "route_freeze.json").read_text(encoding="utf-8"))
    spec = _spec_from_payload(freeze["spec"])
    visual_manifest, collision_manifest = root / "visual_manifest.json", root / "collision_manifest.json"
    visual = ExactDocumentHorizontalPhaseAtlas.from_manifest(spec, visual_manifest)
    collision = ExactDocumentHorizontalCollisionPolicy.from_manifest(spec, collision_manifest)
    backend = ExactDocumentRunBackend(ExactDocumentHorizontalPhaseAtlasCatalog((visual,)), (collision,))
    alpha = backend.visual_alpha(spec, phase)
    mask = backend.collision_mask(spec, phase)
    similar_rejected = False
    try:
        backend.visual_alpha(replace(spec, text=spec.text + "?"), phase)
    except LookupError:
        similar_rejected = True
    if not similar_rejected:
        raise RuntimeError("exact backend accepted an unmeasured similar run")
    if not np.array_equal(mask, alpha > 0):
        raise RuntimeError("measured collision policy differs from its visual alpha contract")
    return {
        "schema": "cooltype-exact-document-horizontal-runtime-probe-v1",
        "visual_manifest_sha256": hashlib.sha256(visual_manifest.read_bytes()).hexdigest(),
        "collision_manifest_sha256": hashlib.sha256(collision_manifest.read_bytes()).hexdigest(),
        "phase": phase,
        "visual_shape": list(alpha.shape),
        "visual_nonzero": int(np.count_nonzero(alpha)),
        "collision_nonzero": int(np.count_nonzero(mask)),
        "similar_unmeasured_run_rejected": similar_rejected,
        "passed": True,
    }


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--phase", type=int, required=True)
    args = parser.parse_args()
    print(json.dumps(probe(args.root, args.phase), ensure_ascii=False, indent=2))
