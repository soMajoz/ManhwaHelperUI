from experiments.exact_paragraph_run_atlas import ExactParagraphRunSpec
from experiments.exact_text_constraint_runtime import collision_key
from experiments.local_cooltype_api import FontFaceIdentity
from experiments.text_collision_base_profile_queue import queue_base_specs
from utils.font_registry import get_font_path


def _spec(text, stroke):
    return ExactParagraphRunSpec(
        FontFaceIdentity.from_file(get_font_path("ArialMT")), "smooth", 20, 72, text,
        100, 100, 20, 20, 60, 60, 24, "left", stroke_px=stroke, phase_count=2,
    )


def test_collision_base_queue_normalizes_stroke_and_deduplicates(tmp_path):
    first, second = _spec("A", 1), _spec("A", 2)
    actions = queue_base_specs((first, second), tmp_path)
    assert [item["action"] for item in actions] == ["queue_base_profile", "deduplicated_pending_base_profile"]
    assert actions[0]["collision_key"] == collision_key(first) == collision_key(second)
    assert len(list(tmp_path.glob("*.json"))) == 1


def test_collision_base_queue_reuses_promoted_zero_stroke_profile(tmp_path):
    styled, base = _spec("A", 1), _spec("A", 0)
    actions = queue_base_specs((styled,), tmp_path, available_specs=(base,))
    assert actions == [{"collision_key": collision_key(styled), "action": "use_existing_base_profile"}]
    assert not list(tmp_path.iterdir())
