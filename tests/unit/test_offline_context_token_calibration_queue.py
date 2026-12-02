import json

from experiments.context_token_atlas import ContextTokenAtlasSpec, ContextWindowPolicy, TokenCrop
from experiments.offline_context_token_calibration_queue import action_for_text, required_text_tokens, write_request
from experiments.local_cooltype_api import FontFaceIdentity
from utils.font_registry import get_font_path


def _spec() -> ContextTokenAtlasSpec:
    return ContextTokenAtlasSpec(
        FontFaceIdentity.from_file(get_font_path("ArialMT")), "smooth", 20.0, 72.0,
        64, "half_up", 40, 40, 160, 100, TokenCrop(0, 0, 160, 100), True,
    )


def test_unknown_context_is_queued_and_never_implies_photoshop_runtime(tmp_path):
    policy = ContextWindowPolicy(radius=1)
    request = write_request(_spec(), policy, "Z AVAVA\rZ M456?\rVQWY Z\rABCD Z", tmp_path / "request.json")

    assert request["runtime_policy"].startswith("unknown_context_is_queue")
    assert action_for_text(_spec(), policy, request["text"], frozenset()) == "queue_offline_context_token_calibration"
    stored = json.loads((tmp_path / "request.json").read_text(encoding="utf-8"))
    assert stored["request_key"] == request["request_key"]
    assert len(stored["request"]["tokens"]) > 0
    assert all(item["token"] not in {"\r", "\n"} for item in stored["request"]["tokens"])


def test_only_complete_context_coverage_can_use_measured_route():
    policy = ContextWindowPolicy(radius=1)
    text = "ABCD"
    tokens = set(required_text_tokens(policy, text))

    assert action_for_text(_spec(), policy, text, tokens) == "use_measured_context_atlas"
    tokens.pop()
    assert action_for_text(_spec(), policy, text, tokens) == "queue_offline_context_token_calibration"


def test_unverified_document_geometry_cannot_enable_context_runtime_route():
    verified = _spec()
    unverified = ContextTokenAtlasSpec(
        verified.font_identity, verified.anti_alias, verified.font_size_pt, verified.dpi,
        verified.phase_count, verified.phase_tie_policy, verified.anchor_x, verified.anchor_y,
        verified.tile_width, verified.tile_height, verified.crop,
    )
    policy = ContextWindowPolicy(radius=1)
    text = "ABCD"

    assert action_for_text(unverified, policy, text, set(required_text_tokens(policy, text))) == "queue_offline_context_token_calibration"


def test_context_queue_request_key_binds_vertical_subpixel_phase(tmp_path):
    base = _spec(); shifted = ContextTokenAtlasSpec(
        base.font_identity, base.anti_alias, base.font_size_pt, base.dpi, base.phase_count,
        base.phase_tie_policy, base.anchor_x, base.anchor_y, base.tile_width, base.tile_height,
        base.crop, base.document_geometry_verified, 0.2,
    )
    policy = ContextWindowPolicy(radius=1)
    first = write_request(base, policy, "ABCD", tmp_path / "base.json")
    second = write_request(shifted, policy, "ABCD", tmp_path / "shifted.json")

    assert first["request_key"] != second["request_key"]
    assert "vertical_phase_y" in second["request"]["runtime_key"]
