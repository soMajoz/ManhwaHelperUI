import json
from pathlib import Path

import pytest

from experiments.exact_paragraph_run_atlas import ExactParagraphRunSpec, build_manifest
from experiments.exact_paragraph_run_capture_worker import _spec_payload
from experiments.exact_paragraph_run_holdout_worker import freeze_holdout
from experiments.local_cooltype_api import FontFaceIdentity
from utils.font_registry import get_font_path


def test_holdout_requires_fifteen_distinct_phases_before_capture(tmp_path):
    spec = ExactParagraphRunSpec(FontFaceIdentity.from_file(get_font_path("ArialMT")), "smooth", 20, 72, "A", 10, 10, 1, 1, 8, 8, 24, "left", phase_count=16)
    spec_path = tmp_path / "spec.json"; spec_path.write_text(json.dumps(_spec_payload(spec)), encoding="utf-8")
    with pytest.raises(ValueError, match="15 unique"):
        freeze_holdout(tmp_path / "holdout", spec_path=spec_path, atlas_path=tmp_path / "missing.json", phases=tuple(range(14)))


def test_holdout_worker_module_declares_cli_entrypoint():
    source = Path(__file__).parents[2] / "experiments" / "exact_paragraph_run_holdout_worker.py"
    assert 'if __name__ == "__main__":' in source.read_text(encoding="utf-8")
