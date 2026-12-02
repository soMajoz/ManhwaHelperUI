import pytest
from dataclasses import replace
import numpy as np

from experiments.exact_line_context_cache import ExactLineContextCache
from experiments.exact_paragraph_run_atlas import ExactParagraphRunAtlas, ExactParagraphRunSpec
from experiments.local_cooltype_api import FontFaceIdentity
from experiments.offline_exact_line_context_calibration_queue import PROMOTION_SCHEMA, action_for_line, promotion_status, request_key, write_request
from utils.font_registry import get_font_path


def _spec(text="ABCD"):
    return ExactParagraphRunSpec(FontFaceIdentity.from_file(get_font_path("ArialMT")), "smooth", 20, 72, text, 80, 80, 20, 20.2, 40, 40, 24, "left", phase_count=2)


def test_unknown_line_becomes_offline_request_and_runtime_fails_closed(tmp_path):
    request = write_request(_spec(), tmp_path / "request.json")
    assert request["request_key"] == request_key(_spec())
    assert action_for_line(ExactLineContextCache(()), _spec()) == "queue_offline_exact_line_context_calibration"
    assert "Photoshop_prohibited_at_runtime" in request["runtime_policy"]


def test_multiline_request_is_rejected():
    with pytest.raises(LookupError, match="one visual line"):
        write_request(_spec("A\nB"), "ignored.json")


def test_request_path_is_immutable_but_idempotent(tmp_path):
    path = tmp_path / "request.json"
    first = write_request(_spec(), path)
    assert write_request(_spec(), path) == first
    with pytest.raises(LookupError, match="already bound"):
        write_request(replace(_spec(), font_size_pt=21), path)


def test_horizontal_subpixel_phase_mismatch_is_queued_not_reused():
    source = _spec(); alpha = np.zeros((80, 80), dtype=np.uint8); alpha[21, 21] = 255
    cache = ExactLineContextCache(((source, ExactParagraphRunAtlas(source, {0: alpha, 1: alpha})),))
    assert action_for_line(cache, replace(source, x=40.0, y=40.2)) == "use_measured_exact_line_context"
    assert action_for_line(cache, replace(source, x=40.5, y=40.2)) == "queue_offline_exact_line_context_calibration"


def test_missing_line_promotion_fails_closed(tmp_path):
    assert not promotion_status(tmp_path / "missing-promotion.json")["eligible"]
    fake = tmp_path / "fake-promotion.json"; fake.write_text('{"schema": "' + PROMOTION_SCHEMA + '", "passed": true}', encoding="utf-8")
    assert not promotion_status(fake)["eligible"]
