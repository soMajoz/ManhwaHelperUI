import json
from pathlib import Path

from experiments.local_cooltype_api import FontFaceIdentity
from experiments.preset_font_training_scope import SCHEMA, collect_scope


def test_scope_contains_only_fonts_referenced_by_current_preset_fixture(tmp_path):
    presets = tmp_path / "presets.json"
    presets.write_text(json.dumps({
        "Comic": {"styles": {
            "speech": {"font_name": "PresetFace", "font_size": 24, "anti_alias_method": "smooth"},
            "missing": {"font_name": "AbsentFace", "font_size": 18},
            "wrong_face": {"font_name": "WrongFace", "font_size": 18},
        }},
    }), encoding="utf-8")
    font_file = tmp_path / "PresetFace.otf"
    font_file.write_bytes(b"fixture")
    identity = FontFaceIdentity(str(font_file), 0, "PresetFace", "a" * 64, 1000, "1.0")

    scope = collect_scope(
        presets,
        resolve_font=lambda name: str(font_file) if name in {"PresetFace", "WrongFace"} else "",
        identity_from_file=lambda _path: identity,
    )

    assert scope["schema"] == SCHEMA
    assert [item["font_name"] for item in scope["resolved_fonts"]] == ["PresetFace"]
    assert [item["font_name"] for item in scope["missing_fonts"]] == ["AbsentFace"]
    assert [item["requested_font_name"] for item in scope["identity_mismatches"]] == ["WrongFace"]
    assert [(item["font_name"], item["font_size_pt"], item["anti_alias"]) for item in scope["calibration_jobs"]] == [("PresetFace", 24.0, "smooth")]
    assert scope["ready_for_calibration"] is False
    assert "no_system_font_discovery" in scope["policy"]


def test_scope_expands_only_preset_fonts_to_the_requested_size_range(tmp_path):
    presets = tmp_path / "presets.json"
    presets.write_text(json.dumps({"Comic": {"styles": {
        "speech": {"font_name": "PresetFace", "font_size": 24, "anti_alias_method": "smooth"},
    }}}), encoding="utf-8")
    font_file = tmp_path / "PresetFace.otf"; font_file.write_bytes(b"fixture")
    identity = FontFaceIdentity(str(font_file), 0, "PresetFace", "a" * 64, 1000, "1.0")

    scope = collect_scope(presets, resolve_font=lambda _name: str(font_file), identity_from_file=lambda _path: identity, size_range=(1, 3))

    assert scope["size_range_pt"] == [1, 3]
    assert [(job["font_name"], job["font_size_pt"], job["anti_alias"]) for job in scope["calibration_jobs"]] == [
        ("PresetFace", 1.0, "smooth"), ("PresetFace", 2.0, "smooth"), ("PresetFace", 3.0, "smooth"),
    ]


def test_scope_splits_calibration_jobs_when_raster_style_differs(tmp_path):
    presets = tmp_path / "presets.json"
    presets.write_text(json.dumps({"Comic": {"styles": {
        "regular": {"font_name": "PresetFace", "font_size": 24, "anti_alias_method": "smooth", "horizontal_scale": 100},
        "condensed_italic": {"font_name": "PresetFace", "font_size": 24, "anti_alias_method": "smooth", "horizontal_scale": 85, "faux_italic": True},
    }}}), encoding="utf-8")
    font_file = tmp_path / "PresetFace.otf"; font_file.write_bytes(b"fixture")
    identity = FontFaceIdentity(str(font_file), 0, "PresetFace", "a" * 64, 1000, "1.0")

    scope = collect_scope(presets, resolve_font=lambda _name: str(font_file), identity_from_file=lambda _path: identity)

    jobs = scope["calibration_jobs"]
    assert [(job["horizontal_scale"], job["faux_italic"]) for job in jobs] == [(85.0, True), (100.0, False)]
