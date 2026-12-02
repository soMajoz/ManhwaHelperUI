import json
from types import SimpleNamespace

import numpy as np
import pytest

from experiments.local_cooltype_api import FontFaceIdentity, LocalTextSpec, phase_profile_runtime_key
from experiments.profiled_alt_drag_frame import CONTRACT, SCHEMA, _read, predict


def test_profiled_frame_catalog_rejects_missing_or_duplicate_exact_keys(tmp_path):
    path = tmp_path / "frames.json"
    key = ["a"] * 10
    path.write_text(json.dumps({"schema": SCHEMA, "contract": CONTRACT, "profiles": [
        {"runtime_profile_key": key, "base_height_px": 20.0},
    ]}), encoding="utf-8")
    assert _read(path) == {tuple(key): 20.0}
    path.write_text(json.dumps({"schema": SCHEMA, "contract": CONTRACT, "profiles": [
        {"runtime_profile_key": key, "base_height_px": 20.0},
        {"runtime_profile_key": key, "base_height_px": 21.0},
    ]}), encoding="utf-8")
    with pytest.raises(LookupError, match="invalid"):
        _read(path)


def test_profiled_prediction_uses_one_base_plus_each_local_line_interval(tmp_path, monkeypatch):
    identity = FontFaceIdentity("C:/test.ttf", 0, "TestPS", "a" * 64, 1000)
    key = phase_profile_runtime_key(identity, "smooth", 30.0, 72.0)
    frames = tmp_path / "frames.json"
    frames.write_text(json.dumps({"schema": SCHEMA, "contract": CONTRACT, "profiles": [
        {"runtime_profile_key": list(key), "base_height_px": 22.75},
    ]}), encoding="utf-8")
    engine = SimpleNamespace(
        font_manifest=None,
        evaluate=lambda _spec: SimpleNamespace(line_count=4, logical_bounds=(1, 2, 3, 4), collision_mask=np.ones((2, 3), dtype=np.uint8)),
    )
    spec = LocalTextSpec("four lines", "TestPS", 30.0, 420.0, 36.0, font_identity=identity)
    monkeypatch.setattr("experiments.profiled_alt_drag_frame._codepoints_for", lambda *_: frozenset(map(ord, spec.text)))
    result = predict(engine, spec, frames, 10.0, 260.0)
    assert result.height == 130.75
    assert result.line_count == 4
    assert result.collision_pixels == 6


def test_profiled_prediction_fails_closed_for_unmeasured_visible_fallback(tmp_path, monkeypatch):
    identity = FontFaceIdentity("C:/test.ttf", 0, "TestPS", "b" * 64, 1000)
    key = phase_profile_runtime_key(identity, "smooth", 30.0, 72.0)
    frames = tmp_path / "frames.json"
    frames.write_text(json.dumps({"schema": SCHEMA, "contract": CONTRACT, "profiles": [
        {"runtime_profile_key": list(key), "base_height_px": 22.75},
    ]}), encoding="utf-8")
    monkeypatch.setattr("experiments.profiled_alt_drag_frame._codepoints_for", lambda *_: frozenset({ord("A")}))
    engine = SimpleNamespace(font_manifest=None, evaluate=lambda _spec: pytest.fail("must not render fallback"))
    spec = LocalTextSpec("A1", "TestPS", 30.0, 420.0, 36.0, font_identity=identity)
    with pytest.raises(LookupError, match="fallback characters"):
        predict(engine, spec, frames, 0.0, 260.0)
