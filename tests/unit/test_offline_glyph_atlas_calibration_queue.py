import json
import os

import numpy as np
from PIL import Image

from experiments.exact_glyph_phase_atlas import ExactGlyphPhaseAtlas, ExactGlyphPhaseAtlasCatalog, ExactGlyphPhaseAtlasSpec, build_manifest
from experiments.local_cooltype_api import FontFaceIdentity
from experiments.offline_glyph_atlas_calibration_queue import action_for_request, promote_request, request_key, write_request
from utils.font_registry import get_font_path


def _spec():
    return ExactGlyphPhaseAtlasSpec(FontFaceIdentity.from_file(get_font_path("ArialMT")), "smooth", 20.0, 72.0, 85.0, 100.0, False, True, 0.0, (7, 9), phase_count=2, tile_width=3, tile_height=2, tile_left=1, tile_baseline=1)


def _image(spec):
    result = np.zeros((spec.tile_height * spec.phase_count, spec.tile_width * len(spec.glyph_ids), 4), dtype=np.uint8)
    for phase in range(spec.phase_count):
        result[phase*spec.tile_height:(phase+1)*spec.tile_height, :, 3] = phase + 1
    return result


def test_unknown_glyph_atlas_writes_queue_request_and_promotion_needs_independent_phase(tmp_path):
    spec = _spec(); request_path = tmp_path / "request.json"; request = write_request(spec, request_path)
    assert request["request_key"] == request_key(spec)
    assert json.loads(request_path.read_text(encoding="utf-8"))["spec"]["glyph_ids"] == [7, 9]
    assert len(request["capture_glyphs"]) == 2
    image = tmp_path / "grid.png"; Image.fromarray(_image(spec)).save(image)
    manifest = tmp_path / "atlas.json"; build_manifest(spec, image, manifest)
    catalog = ExactGlyphPhaseAtlasCatalog((ExactGlyphPhaseAtlas.from_manifest(spec, manifest),))
    assert action_for_request(catalog, spec) == "use_measured_glyph_atlas"
    unknown = ExactGlyphPhaseAtlasSpec(spec.font_identity, "smooth", 20.0, 72.0, 85.0, 100.0, False, True, 0.0, (7, 10), phase_count=2, tile_width=3, tile_height=2, tile_left=1, tile_baseline=1)
    assert action_for_request(catalog, unknown) == "queue_offline_glyph_atlas_calibration"
    independent = tmp_path / "independent.png"; Image.fromarray(_image(spec)[2:4]).save(independent)
    promotion = promote_request(request_path, manifest, independent, 1, tmp_path / "promotion.json")
    assert promotion["passed"] is True and promotion["independent_phase"]["mismatches"] == 0
    old = request_path.stat().st_mtime_ns - 1_000_000
    os.utime(independent, ns=(old, old))
    try:
        promote_request(request_path, manifest, independent, 1, tmp_path / "stale.json")
    except LookupError as error:
        assert "predates" in str(error)
    else:
        raise AssertionError("stale independent evidence must be rejected")
