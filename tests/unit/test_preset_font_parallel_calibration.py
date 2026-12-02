import hashlib
import json

from experiments.preset_font_parallel_calibration import _completed


def test_parallel_pipeline_reuses_only_checksum_bound_completed_job(tmp_path):
    job = {"font_name": "Face", "font_size_pt": 20.0}
    profile, reference, record = tmp_path / "profile.json", tmp_path / "reference.png", tmp_path / "record.json"
    profile.write_bytes(b"profile")
    reference.write_bytes(b"reference")
    scope_sha = "scope"
    record.write_text(json.dumps({
        "scope_sha256": scope_sha, "job": job,
        "profile_sha256": hashlib.sha256(profile.read_bytes()).hexdigest(),
        "reference_sha256": hashlib.sha256(reference.read_bytes()).hexdigest(),
    }), encoding="utf-8")
    assert _completed(record, profile, reference, job, scope_sha)
    profile.write_bytes(b"changed")
    assert not _completed(record, profile, reference, job, scope_sha)
