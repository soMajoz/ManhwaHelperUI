import hashlib
import json

from experiments.preset_font_glyph_calibration import eligible_jobs, phase_chunks
from experiments.preset_font_training_scope import SCHEMA


def test_eligible_jobs_rejects_a_stale_preset_scope_and_keeps_only_exact_jobs(tmp_path):
    font = tmp_path / "face.ttf"; font.write_bytes(b"face")
    presets = tmp_path / "presets.json"; presets.write_text("{}", encoding="utf-8")
    scope = tmp_path / "scope.json"
    scope.write_text(json.dumps({
        "schema": SCHEMA, "presets_file": str(presets),
        "presets_sha256": hashlib.sha256(presets.read_bytes()).hexdigest(),
        "calibration_jobs": [{"font_name": "Face", "font_size_pt": 20.0, "anti_alias": "smooth", "font_identity": {"path": str(font), "face_index": 0, "sha256": hashlib.sha256(font.read_bytes()).hexdigest()}}],
    }), encoding="utf-8")
    _scope, jobs = eligible_jobs(scope)
    assert [job["font_name"] for job in jobs] == ["Face"]
    presets.write_text('{"changed": true}', encoding="utf-8")
    try:
        eligible_jobs(scope)
    except LookupError as error:
        assert "stale" in str(error)
    else:
        raise AssertionError("stale preset scope was accepted")


def test_phase_chunks_cover_all_64_phases_without_overlap():
    chunks = phase_chunks()
    assert chunks == ((0, 16), (16, 16), (32, 16), (48, 16))
    assert [phase for start, rows in chunks for phase in range(start, start + rows)] == list(range(64))
