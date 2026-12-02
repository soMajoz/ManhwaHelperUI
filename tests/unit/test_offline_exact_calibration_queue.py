import json

import pytest

from experiments.exact_alt_frame_atlas import ExactAltFrameSpec
from experiments.exact_document_run_atlas import ExactDocumentRunSpec
from experiments.exact_typography_contract import require_matching_typography
from experiments.offline_exact_calibration_queue import action_for_request, request_key, write_request
from experiments.local_cooltype_api import FontFaceIdentity
from utils.font_registry import get_font_path


def _matching_specs():
    identity = FontFaceIdentity.from_file(get_font_path("ArialMT"))
    run = ExactDocumentRunSpec(identity, "strong", 30.0, 72.0, "AB", 400, 260, 80, 150)
    frame = ExactAltFrameSpec(identity, "AB", 30.0, 36.0, 400.0, 260.0, anti_alias="strong")
    return run, frame


def test_unknown_request_is_queued_and_request_key_is_checksum_stable(tmp_path):
    run, frame = _matching_specs()
    path = tmp_path / "request.json"
    request = write_request(run, frame, path)
    assert request["request_key"] == request_key(run, frame)
    assert json.loads(path.read_text(encoding="utf-8"))["request_key"] == request["request_key"]
    assert action_for_request({}, run, frame) == "queue_offline_calibration"
    assert action_for_request({request["request_key"]: {"schema": "cooltype-offline-exact-calibration-promotion-v1", "passed": True}}, run, frame) == "use_promoted_exact_route"


def test_request_rejects_an_aa_or_geometry_mismatch():
    run, frame = _matching_specs()
    with pytest.raises(LookupError, match="different typography"):
        require_matching_typography(run, ExactAltFrameSpec(frame.font_identity, "AB", 30.0, 36.0, 400.0, 260.0, anti_alias="crisp"))
    with pytest.raises(LookupError, match="different typography"):
        require_matching_typography(run, ExactAltFrameSpec(frame.font_identity, "AB", 30.0, 36.0, 399.0, 260.0, anti_alias="strong"))
