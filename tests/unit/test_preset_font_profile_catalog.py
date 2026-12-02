import hashlib
import json

import pytest

from experiments.local_cooltype_api import FontFaceIdentity, phase_profile_runtime_key
from experiments.preset_font_glyph_calibration import _job_key
from experiments.preset_font_profile_catalog import engine_from_catalog, publish_catalog
from experiments.preset_font_training_scope import SCHEMA
from utils.font_registry import get_font_path


def test_catalog_publishes_verified_profile_and_runtime_rejects_other_size(tmp_path):
    preset_file = tmp_path / "presets.json"
    preset_file.write_text("{}", encoding="utf-8")
    identity = FontFaceIdentity.from_file(get_font_path("ArialMT"))
    job = {
        "font_name": identity.postscript_name,
        "font_size_pt": 20.0,
        "anti_alias": "smooth",
        "horizontal_scale": 85.0,
        "faux_italic": True,
        "font_identity": {
            "path": identity.path, "face_index": identity.face_index,
            "postscript_name": identity.postscript_name, "sha256": identity.sha256,
            "units_per_em": identity.units_per_em,
        },
    }
    scope = tmp_path / "scope.json"
    scope.write_text(json.dumps({
        "schema": SCHEMA, "presets_file": str(preset_file),
        "presets_sha256": hashlib.sha256(preset_file.read_bytes()).hexdigest(),
        "calibration_jobs": [job],
    }), encoding="utf-8")
    root = tmp_path / "profiles"
    folder = root / f"{identity.postscript_name}_{_job_key(job)}"
    folder.mkdir(parents=True)
    profile = folder / "local_profile.json"
    profile.write_text(json.dumps({"phases": [{"alpha_threshold": 1}] * 64}), encoding="utf-8")
    reference = folder / "reference.png"
    reference.write_bytes(b"reference")
    record = {
        "job": job, "profile_file": profile.name, "reference_file": reference.name,
        "profile_sha256": hashlib.sha256(profile.read_bytes()).hexdigest(),
        "reference_sha256": hashlib.sha256(reference.read_bytes()).hexdigest(),
        "metrics": {},
    }
    (folder / "calibration_record.json").write_text(json.dumps(record), encoding="utf-8")

    catalog = tmp_path / "catalog.json"
    publish_catalog(scope, root, catalog)
    engine = engine_from_catalog(catalog, [0, 0, 0, 0, 0.75])
    key = phase_profile_runtime_key(identity, "smooth", 20.0, 72.0, 85.0, 100.0, False, True, 0.0)
    assert len(engine.phase_profiles[key]) == 64
    with pytest.raises(LookupError):
        engine._phase_filters(identity.postscript_name, "smooth", identity, font_size_pt=21.0, dpi=72.0)
    with pytest.raises(LookupError):
        engine._phase_filters(identity.postscript_name, "smooth", identity, font_size_pt=20.0, dpi=72.0)


def test_catalog_refuses_partial_calibration(tmp_path):
    preset_file = tmp_path / "presets.json"
    preset_file.write_text("{}", encoding="utf-8")
    scope = tmp_path / "scope.json"
    scope.write_text(json.dumps({
        "schema": SCHEMA, "presets_file": str(preset_file),
        "presets_sha256": hashlib.sha256(preset_file.read_bytes()).hexdigest(),
        "calibration_jobs": [{"font_name": "Absent", "font_size_pt": 20.0, "anti_alias": "smooth", "font_identity": {"path": str(tmp_path / "none.ttf"), "face_index": 0, "sha256": "x"}}],
    }), encoding="utf-8")
    with pytest.raises((LookupError, ValueError)):
        publish_catalog(scope, tmp_path / "profiles", tmp_path / "catalog.json")
