import hashlib
import json

from experiments.glyph_atlas_integration_gate import incremental_route_status, route_status
from experiments.offline_glyph_atlas_calibration_queue import PROMOTION_SCHEMA


def test_gate_requires_checksum_bound_promotion_and_fifteen_passing_cases(tmp_path):
    manifest, independent = tmp_path / "atlas.json", tmp_path / "phase.png"; manifest.write_bytes(b"atlas"); independent.write_bytes(b"phase")
    promotion = tmp_path / "promotion.json"; promotion.write_text(json.dumps({"schema": PROMOTION_SCHEMA, "passed": True, "manifest_file": str(manifest), "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(), "independent_phase_file": str(independent), "independent_phase_sha256": hashlib.sha256(independent.read_bytes()).hexdigest(), "independent_phase": {"mismatches": 0, "exact_alpha_ratio": 1.0}}), encoding="utf-8")
    refs = [{"path": str(independent), "sha256": hashlib.sha256(independent.read_bytes()).hexdigest()} for _ in range(15)]
    holdout = tmp_path / "holdout.json"; holdout.write_text(json.dumps({"holdout_route_frozen": True, "references": refs, "all_mutual_support_within_1px": True, "cases": [{"mutual_support_within_1px": True} for _ in range(15)]}), encoding="utf-8")
    assert route_status(promotion, holdout)["eligible"]
    manifest.write_bytes(b"changed")
    assert not route_status(promotion, holdout)["eligible"]


def test_incremental_gate_requires_every_part(tmp_path):
    manifest, phase = tmp_path / "a", tmp_path / "p"; manifest.write_bytes(b"a"); phase.write_bytes(b"p")
    holdout = tmp_path / "h"; holdout.write_text(json.dumps({"holdout_route_frozen": True, "references": [{"path": str(phase), "sha256": hashlib.sha256(phase.read_bytes()).hexdigest()} for _ in range(15)], "all_mutual_support_within_1px": True, "cases": [{"mutual_support_within_1px": True} for _ in range(15)]}), encoding="utf-8")
    paths = []
    for index in range(2):
        path = tmp_path / f"promotion{index}.json"; path.write_text(json.dumps({"schema": PROMOTION_SCHEMA, "passed": True, "manifest_file": str(manifest), "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(), "independent_phase_file": str(phase), "independent_phase_sha256": hashlib.sha256(phase.read_bytes()).hexdigest(), "independent_phase": {"mismatches": 0, "exact_alpha_ratio": 1.0}}), encoding="utf-8"); paths.append(path)
    holdout.touch()
    assert incremental_route_status(tuple(paths), holdout)["eligible"]
