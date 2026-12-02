import numpy as np
import pytest
from PIL import Image

import experiments.chunked_glyph_atlas_capture as capture_module
from experiments.chunked_glyph_atlas_capture import AtlasCaptureRequest, build_manifest, complete, validate_chunk
from experiments.local_cooltype_api import FontFaceIdentity
from utils.font_registry import get_font_path


def _request() -> AtlasCaptureRequest:
    return AtlasCaptureRequest(FontFaceIdentity.from_file(get_font_path("ArialMT")), "strong", 30.0, 72.0, "ABCDE", 2)


def test_chunk_manifest_preserves_exact_request_and_tile_shapes():
    manifest = build_manifest(_request())
    assert [chunk["glyphs"] for chunk in manifest["chunks"]] == ["AB", "CD", "E"]
    assert manifest["chunks"][0]["expected_shape"] == [4480, 160]
    assert len(manifest["request"]["runtime_profile_key_v2"]) == 10


def test_chunk_validation_and_completion_require_all_saved_pngs(tmp_path):
    manifest = build_manifest(_request())
    assert not complete(manifest, tmp_path)
    for chunk in manifest["chunks"]:
        Image.fromarray(np.zeros(chunk["expected_shape"], dtype=np.uint8)).save(tmp_path / chunk["image_file"])
        chunk["status"] = "complete"
    assert validate_chunk(tmp_path / "chunk_0000.png", [4480, 160])
    assert complete(manifest, tmp_path)


def test_capture_request_rejects_duplicate_glyphs():
    identity = FontFaceIdentity.from_file(get_font_path("ArialMT"))
    with pytest.raises(ValueError, match="unique"):
        AtlasCaptureRequest(identity, "strong", 30.0, 72.0, "ABA", 2)


def test_capture_resume_skips_valid_completed_chunks(monkeypatch, tmp_path):
    calls = []

    def fake_capture(path, _font, _size, _dpi, _aa, *, glyphs):
        calls.append(glyphs)
        Image.fromarray(np.zeros((4480, len(glyphs) * 80), dtype=np.uint8)).save(path)

    monkeypatch.setattr(capture_module, "capture_glyph_phase_grid", fake_capture)
    request = _request()
    first = capture_module.capture_or_resume(request, tmp_path)
    assert calls == ["AB", "CD", "E"]
    assert complete(first, tmp_path)
    second = capture_module.capture_or_resume(request, tmp_path)
    assert calls == ["AB", "CD", "E"]
    assert complete(second, tmp_path)
