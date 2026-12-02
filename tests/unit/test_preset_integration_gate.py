import json

from experiments.local_cooltype_api import FontFaceIdentity, phase_profile_runtime_key
from experiments.preset_integration_gate import run


def test_gate_does_not_apply_regular_midas_holdout_to_italic_raster_key(tmp_path):
    identity = {
        "path": "C:/fonts/midas.ttf", "face_index": 0, "postscript_name": "midas_speech",
        "sha256": "a" * 64, "units_per_em": 1000,
    }
    jobs = []
    for size, italic in ((20.0, True), (24.0, False)):
        jobs.append({"font_name": "midas_speech", "font_identity": identity, "font_size_pt": size, "anti_alias": "smooth", "horizontal_scale": 85.0, "vertical_scale": 100.0, "faux_bold": False, "faux_italic": italic, "baseline_shift": 0.0})
    scope = {"calibration_jobs": jobs, "identity_mismatches": []}
    face = FontFaceIdentity(identity["path"], 0, "midas_speech", identity["sha256"], 1000)
    catalog = {"profiles": [{"runtime_profile_key": list(phase_profile_runtime_key(face, "smooth", job["font_size_pt"], 72.0, 85.0, 100.0, False, job["faux_italic"], 0.0))} for job in jobs]}
    holdout = {"cases": [{"id": f"midas_speech_24_{n:02d}", "font_name": "midas_speech", "mutual_support_within_1px": True} for n in range(15)]}
    paths = [tmp_path / name for name in ("scope.json", "catalog.json", "holdout.json", "gate.json")]
    for path, data in zip(paths[:3], (scope, catalog, holdout)):
        path.write_text(json.dumps(data), encoding="utf-8")
    report = run(*paths)
    italic, regular = report["jobs"]
    assert italic["holdout_cases"] == 0
    assert "insufficient_independent_centered_holdout" in italic["reasons"]
    assert regular["holdout_cases"] == 15
    assert regular["ready"]
