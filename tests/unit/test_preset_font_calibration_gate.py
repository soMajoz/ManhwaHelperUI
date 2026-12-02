import hashlib
import json

from experiments.preset_font_calibration_gate import build_gate
from experiments.preset_font_glyph_calibration import _job_key
from experiments.preset_font_training_scope import SCHEMA


def test_gate_accepts_only_hash_verified_completed_profiles(tmp_path):
    preset_file = tmp_path / "presets.json"
    preset_file.write_text("{}", encoding="utf-8")
    face = tmp_path / "face.ttf"
    face.write_bytes(b"face")
    job = {
        "font_name": "Face",
        "font_size_pt": 20.0,
        "anti_alias": "smooth",
        "font_identity": {"path": str(face), "face_index": 0, "sha256": hashlib.sha256(face.read_bytes()).hexdigest()},
    }
    scope = tmp_path / "scope.json"
    scope.write_text(json.dumps({
        "schema": SCHEMA,
        "presets_file": str(preset_file),
        "presets_sha256": hashlib.sha256(preset_file.read_bytes()).hexdigest(),
        "calibration_jobs": [job],
    }), encoding="utf-8")
    folder = tmp_path / "profiles" / f"Face_{_job_key(job)}"
    folder.mkdir(parents=True)
    profile = folder / "profile.json"
    reference = folder / "reference.png"
    profile.write_bytes(b"profile")
    reference.write_bytes(b"reference")
    record = {
        "job": job,
        "profile_file": profile.name,
        "reference_file": reference.name,
        "profile_sha256": hashlib.sha256(profile.read_bytes()).hexdigest(),
        "reference_sha256": hashlib.sha256(reference.read_bytes()).hexdigest(),
        "metrics": {"mean_binary_iou": 1.0, "collision_decision_agreement": 1.0, "exact_alpha_ratio": 1.0},
    }
    (folder / "calibration_record.json").write_text(json.dumps(record), encoding="utf-8")

    result = build_gate(scope, tmp_path / "profiles")

    assert result["all_artifacts_verified"] is True
    assert result["strict_exact_parity"] is True
    profile.write_bytes(b"tampered")
    result = build_gate(scope, tmp_path / "profiles")
    assert result["all_artifacts_verified"] is False
    assert result["strict_exact_parity"] is False
