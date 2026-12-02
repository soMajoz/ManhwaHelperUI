import json

from experiments.exact_paragraph_run_atlas import ExactParagraphRunSpec
from experiments.exact_paragraph_run_capture_worker import _spec_from_payload, _spec_payload, freeze_route
from experiments.local_cooltype_api import FontFaceIdentity
from utils.font_registry import get_font_path


def _spec():
    return ExactParagraphRunSpec(FontFaceIdentity.from_file(get_font_path("ArialMT")), "smooth", 20, 72, "A\rB", 60, 70, 4, 5, 30, 40, 24, "center", 3, 4)


def test_paragraph_worker_freezes_exact_payload_and_rejects_stale_sources(tmp_path):
    spec = _spec(); assert _spec_from_payload(_spec_payload(spec)).runtime_key == spec.runtime_key
    frozen = freeze_route(tmp_path, spec, phase_rows=2, verification_phase=1)
    assert frozen["spec"] == _spec_payload(spec)
    assert json.loads((tmp_path / "route_freeze.json").read_text(encoding="utf-8"))["runtime_policy"].startswith("offline_worker_only")
