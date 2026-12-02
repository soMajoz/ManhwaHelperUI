from dataclasses import replace

import pytest

from experiments.exact_paragraph_run_atlas import ExactParagraphRunSpec
from experiments.local_cooltype_api import FontFaceIdentity
from experiments.offline_exact_paragraph_run_calibration_queue import PROMOTION_SCHEMA, action_for_request, promoted_request_keys, promotion_status, request_key, write_request
from utils.font_registry import get_font_path


def _spec(text="A\rB\rC\rD"):
    return ExactParagraphRunSpec(FontFaceIdentity.from_file(get_font_path("ArialMT")), "smooth", 20, 72, text, 100, 100, 20, 20, 60, 60, 24, "left", phase_count=2)


def test_multiline_run_is_queued_immutably_and_can_be_promoted_by_key(tmp_path):
    path = tmp_path / "request.json"; request = write_request(_spec(), path)
    assert request["request_key"] == request_key(_spec())
    assert write_request(_spec(), path) == request
    assert action_for_request(frozenset(), _spec()) == "queue_offline_exact_paragraph_run_calibration"
    assert action_for_request({request["request_key"]}, _spec()) == "use_measured_exact_paragraph_run"
    assert action_for_request({request["request_key"]}, replace(_spec(), x=20.5)) == "queue_offline_exact_paragraph_run_calibration"
    with pytest.raises(LookupError, match="already bound"):
        write_request(replace(_spec(), text="X\rY"), path)


def test_empty_paragraph_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="invalid exact paragraph"):
        write_request(_spec(""), tmp_path / "empty.json")


def test_missing_or_unvalidated_promotion_never_exposes_a_runtime_key(tmp_path):
    assert promoted_request_keys((tmp_path / "missing-promotion.json",)) == frozenset()
    fake = tmp_path / "fake-promotion.json"; fake.write_text('{"schema": "' + PROMOTION_SCHEMA + '", "passed": true}', encoding="utf-8")
    assert not promotion_status(fake)["eligible"]
