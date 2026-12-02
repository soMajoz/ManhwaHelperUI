import hashlib
import json

from experiments.adaptive_profile_family import build_family_catalog, queue_unknown_profile, resolve_profile


def _record(root, size, identity):
    folder = root / f"size_{size}"; folder.mkdir(parents=True)
    profile = folder / "profile.json"
    profile.write_text(json.dumps({"phases": [{"alpha_threshold": size, "gamma": 1.0, "gain": 1.0, "offset_x_px": 0, "offset_y_px": 0, "morphology_px": 0}] * 64}), encoding="utf-8")
    reference = folder / "reference.png"; reference.write_bytes(b"ref")
    job = {"font_name": "Face", "font_identity": identity, "font_size_pt": float(size), "anti_alias": "smooth"}
    (folder / "calibration_record.json").write_text(json.dumps({"job": job, "profile_file": profile.name, "profile_sha256": hashlib.sha256(profile.read_bytes()).hexdigest(), "reference_file": reference.name, "reference_sha256": hashlib.sha256(reference.read_bytes()).hexdigest()}), encoding="utf-8")


def test_family_resolves_exact_interpolated_and_deduplicated_unknown_request(tmp_path):
    identity = {"path": "face.ttf", "face_index": 0, "postscript_name": "Face", "sha256": "a" * 64, "units_per_em": 1000}
    _record(tmp_path / "profiles", 10, identity); _record(tmp_path / "profiles", 12, identity)
    catalog = tmp_path / "family.json"; build_family_catalog(tmp_path / "profiles", catalog)
    assert resolve_profile(catalog, identity, 10, "smooth")["status"] == "exact"
    middle = resolve_profile(catalog, identity, 11, "smooth")
    assert middle["status"] == "approximate_interpolation"
    assert middle["phases"][0]["alpha_threshold"] == 11
    queue = tmp_path / "queue.json"
    queue_unknown_profile(queue, "Face", identity, 101, "smooth")
    queue_unknown_profile(queue, "Face", identity, 101, "smooth")
    assert len(json.loads(queue.read_text(encoding="utf-8"))["requests"]) == 1
