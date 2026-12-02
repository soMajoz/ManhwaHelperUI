import json
from pathlib import Path

import numpy as np
from PIL import Image

from experiments.exact_paragraph_run_atlas import ExactParagraphRunSpec, build_manifest
from experiments.exact_paragraph_run_capture_worker import _spec_payload
from experiments.exact_paragraph_run_holdout_worker import freeze_holdout
from experiments.exact_paragraph_run_integration_gate import route_status
from experiments.local_cooltype_api import FontFaceIdentity
from utils.font_registry import get_font_path


def test_gate_requires_frozen_checksum_bound_fifteen_case_exact_holdout(tmp_path):
    spec = ExactParagraphRunSpec(FontFaceIdentity.from_file(get_font_path("ArialMT")), "smooth", 20, 72, "A", 8, 8, 1, 1, 6, 6, 24, "left", phase_count=16)
    spec_path = tmp_path / "spec.json"; spec_path.write_text(json.dumps(_spec_payload(spec)), encoding="utf-8")
    phase_paths = {}
    for phase in range(16):
        image = np.zeros((8, 8, 4), dtype=np.uint8); image[2, 2, 3] = 255
        path = tmp_path / f"atlas_{phase}.png"; Image.fromarray(image).save(path); phase_paths[phase] = path
    atlas_path = tmp_path / "atlas.json"; build_manifest(spec, phase_paths, atlas_path)
    root = tmp_path / "holdout"; phases = tuple(range(15)); freeze_holdout(root, spec_path=spec_path, atlas_path=atlas_path, phases=phases)
    cases = []
    for phase in phases:
        reference = root / "photoshop" / f"phase_{phase:04d}.png"; reference.parent.mkdir(parents=True, exist_ok=True); Image.open(phase_paths[phase]).save(reference)
        import hashlib
        cases.append({"phase": phase, "reference_path": str(reference.resolve()), "reference_sha256": hashlib.sha256(reference.read_bytes()).hexdigest(), "mismatches": 0, "exact_alpha_ratio": 1.0})
    import hashlib
    freeze = root / "route_freeze.json"
    (root / "report.json").write_text(json.dumps({"schema": "cooltype-exact-paragraph-run-holdout-report-v1", "holdout_route_frozen": True, "route_freeze_path": str(freeze.resolve()), "route_freeze_sha256": hashlib.sha256(freeze.read_bytes()).hexdigest(), "case_count": 15, "cases": cases, "all_exact_alpha": True}), encoding="utf-8")
    assert route_status(root)["eligible"]
    Path(cases[0]["reference_path"]).write_bytes(b"changed")
    assert not route_status(root)["eligible"]
