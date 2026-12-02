import json
from pathlib import Path

import pytest

from experiments import collision_outline_holdout as holdout


def test_holdout_freeze_is_idempotent_and_has_no_measurement(tmp_path, monkeypatch):
    monkeypatch.setattr(holdout, "get_font_path", lambda _: "C:/fonts/Tahoma.ttf")
    monkeypatch.setattr(holdout.FontFaceIdentity, "from_file", lambda *_: type("I", (), {
        "path": "C:/fonts/Tahoma.ttf", "face_index": 0, "postscript_name": "Tahoma",
        "sha256": "a" * 64, "units_per_em": 2048, "font_revision": 1.0,
    })())
    monkeypatch.setattr(holdout, "_source_hashes", lambda: {"stable": "b" * 64})
    first = holdout.freeze_holdout(tmp_path)
    second = holdout.freeze_holdout(tmp_path)
    assert first == second
    assert first["contract"]["font_name"] == "Tahoma"
    assert not (tmp_path / "measurement_report.json").exists()
    assert json.loads((tmp_path / "route_freeze.json").read_text(encoding="utf-8"))["contract"]["phase_count"] == 64


def test_capture_requires_freeze(tmp_path):
    with pytest.raises(RuntimeError, match="frozen"):
        holdout.capture_and_seal_holdout(tmp_path)
