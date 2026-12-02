import numpy as np

from experiments.exact_paragraph_run_atlas import ExactParagraphRunAtlas, ExactParagraphRunSpec
from experiments.exact_text_constraint_runtime import ExactTextConstraintRuntime, collision_key
from experiments.local_cooltype_api import FontFaceIdentity
from experiments.text_collision_calibration_router import TextCollisionCalibrationRouter
from utils.font_registry import get_font_path


def _spec(text="A", stroke=1):
    return ExactParagraphRunSpec(FontFaceIdentity.from_file(get_font_path("ArialMT")), "smooth", 20, 72, text, 8, 6, 1, 1, 6, 4, 24, "left", stroke_px=stroke, phase_count=2)


def _base_atlas():
    spec = _spec(stroke=0)
    phases = {phase: np.zeros((6, 8), dtype=np.uint8) for phase in range(2)}
    return ExactParagraphRunAtlas(spec, phases)


def test_known_stroked_visual_reuses_normalized_base_without_writing(tmp_path):
    base = _base_atlas()
    runtime = ExactTextConstraintRuntime((base,), eligible_request_keys=(collision_key(base.spec),))
    result = TextCollisionCalibrationRouter(runtime, tmp_path).route(_spec(stroke=3))
    assert result == {"action": "use_exact_text_mask", "collision_key": collision_key(_spec(stroke=3))}
    assert not list(tmp_path.iterdir())


def test_unknown_visual_writes_one_idempotent_zero_stroke_request(tmp_path):
    runtime = ExactTextConstraintRuntime((), eligible_request_keys=())
    router = TextCollisionCalibrationRouter(runtime, tmp_path)
    first, second = router.route(_spec("B", stroke=4)), router.route(_spec("B", stroke=1))
    assert first == second
    assert first["action"] == "queue_offline_exact_paragraph_run_calibration"
    assert len(list(tmp_path.glob("*.json"))) == 1
    assert '"stroke_px": 0.0' in next(tmp_path.glob("*.json")).read_text(encoding="utf-8")
