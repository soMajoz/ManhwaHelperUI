from pathlib import Path

import numpy as np
from PIL import Image

from experiments.exact_glyph_phase_atlas import ExactGlyphPhaseAtlasSpec
from experiments.local_cooltype_api import FontFaceIdentity
from experiments.offline_glyph_atlas_calibration_queue import write_request
from experiments.offline_glyph_atlas_capture_worker import capture_and_promote, freeze_route
from utils.font_registry import get_font_path


def test_resumable_capture_worker_promotes_fake_independent_grid(tmp_path):
    identity = FontFaceIdentity.from_file(get_font_path("ArialMT"))
    spec = ExactGlyphPhaseAtlasSpec(identity, "smooth", 20.0, 72.0, 85.0, 100.0, False, True, 0.0, (7, 9), phase_count=4, tile_width=3, tile_height=2, tile_left=1, tile_baseline=1)
    request = tmp_path / "request.json"; write_request(spec, request); freeze_route(request, tmp_path, glyphs_per_chunk=1, phase_rows=2, verification_phase=3)
    calls, restarts = [], []
    def fake_capture(**kwargs):
        calls.append((kwargs["glyphs"], kwargs["phase_start"], kwargs["phase_rows"]))
        image = np.zeros((kwargs["phase_rows"] * 2, len(kwargs["glyphs"]) * 3, 4), dtype=np.uint8)
        for index in range(kwargs["phase_rows"]): image[index*2:(index+1)*2, :, 3] = kwargs["phase_start"] + index + 1
        Image.fromarray(image).save(kwargs["output_path"])
    result = capture_and_promote(tmp_path, capture_fn=fake_capture, restart_fn=lambda: restarts.append(True))
    assert result["passed"] is True and result["independent_phase"]["mismatches"] == 0 and not restarts
    first_count = len(calls); capture_and_promote(tmp_path, capture_fn=fake_capture, restart_fn=lambda: restarts.append(True))
    assert len(calls) == first_count  # every valid chunk and independent row was resumed, not repeated


def test_capture_worker_restarts_and_retries_one_failed_chunk(tmp_path):
    identity = FontFaceIdentity.from_file(get_font_path("ArialMT"))
    spec = ExactGlyphPhaseAtlasSpec(identity, "smooth", 20.0, 72.0, 85.0, 100.0, False, True, 0.0, (7, 9), phase_count=2, tile_width=3, tile_height=2, tile_left=1, tile_baseline=1)
    request = tmp_path / "request.json"; write_request(spec, request); freeze_route(request, tmp_path, glyphs_per_chunk=2, phase_rows=1, verification_phase=1)
    attempts, restarts = [0], []
    def fake_capture(**kwargs):
        attempts[0] += 1
        if attempts[0] == 1: raise RuntimeError("simulated Photoshop COM failure")
        image = np.zeros((kwargs["phase_rows"] * 2, len(kwargs["glyphs"]) * 3, 4), dtype=np.uint8)
        image[:, :, 3] = kwargs["phase_start"] + 1; Image.fromarray(image).save(kwargs["output_path"])
    assert capture_and_promote(tmp_path, capture_fn=fake_capture, restart_fn=lambda: restarts.append(True))["passed"]
    assert len(restarts) == 1 and attempts[0] == 4  # two rows, independent row, and one retry
