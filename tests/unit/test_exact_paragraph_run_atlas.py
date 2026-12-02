import numpy as np
import pytest
from PIL import Image

from experiments.exact_paragraph_run_atlas import ExactParagraphRunAtlas, ExactParagraphRunSpec, build_manifest
from experiments.exact_paragraph_run_capture_worker import _spec_from_payload, _spec_payload
from experiments.local_cooltype_api import FontFaceIdentity
from utils.font_registry import get_font_path


def _spec():
    return ExactParagraphRunSpec(
        FontFaceIdentity.from_file(get_font_path("ArialMT")), "smooth", 20.0, 72.0, "A\rB", 12, 8,
        2, 2, 7, 5, 24, "center", stroke_px=3.0, phase_count=2,
    )


def test_complete_checksum_bound_paragraph_run_rejects_unknown_phase_and_corruption(tmp_path):
    spec = _spec(); paths = {}
    for phase in range(2):
        image = np.zeros((8, 12, 4), dtype=np.uint8); image[2:5, phase + 2:phase + 5, 3] = 128 + phase
        path = tmp_path / f"phase_{phase}.png"; Image.fromarray(image).save(path); paths[phase] = path
    manifest = tmp_path / "atlas.json"; build_manifest(spec, paths, manifest)
    atlas = ExactParagraphRunAtlas.from_manifest(spec, manifest)
    assert atlas.collision_phase(1).sum() == 9
    with pytest.raises(LookupError, match="not calibrated"):
        atlas.alpha_phase(2)
    paths[0].write_bytes(b"changed")
    with pytest.raises(LookupError, match="checksum"):
        ExactParagraphRunAtlas.from_manifest(spec, manifest)


def test_paragraph_run_manifest_refuses_similar_text_geometry(tmp_path):
    spec = _spec(); paths = {}
    for phase in range(2):
        image = np.zeros((8, 12, 4), dtype=np.uint8); image[2, 2, 3] = 255
        path = tmp_path / f"phase_{phase}.png"; Image.fromarray(image).save(path); paths[phase] = path
    manifest = tmp_path / "atlas.json"; build_manifest(spec, paths, manifest)
    unknown = ExactParagraphRunSpec(spec.font_identity, spec.anti_alias, spec.font_size_pt, spec.dpi, "A\rC", spec.canvas_width, spec.canvas_height, spec.x, spec.y, spec.text_width, spec.text_height, spec.leading, spec.justification, spec.stroke_px, spec.phase_count)
    with pytest.raises(LookupError, match="exact run key"):
        ExactParagraphRunAtlas.from_manifest(unknown, manifest)


def test_auto_leading_is_a_distinct_round_trippable_exact_contract():
    explicit = _spec()
    auto = ExactParagraphRunSpec(
        explicit.font_identity, "sharp", explicit.font_size_pt, explicit.dpi, explicit.text,
        explicit.canvas_width, explicit.canvas_height, explicit.x, explicit.y, explicit.text_width,
        explicit.text_height, 0.0, explicit.justification, explicit.stroke_px, explicit.phase_count,
        auto_leading=True,
    )
    assert explicit.runtime_key != auto.runtime_key
    restored = _spec_from_payload(_spec_payload(auto))
    assert restored.auto_leading is True and restored.runtime_key == auto.runtime_key
