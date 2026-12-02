import json
from pathlib import Path

import pytest

from experiments.offline_glyph_atlas_holdout_worker import _case_payloads, freeze_holdout


def test_holdout_freeze_requires_fifteen_texts_before_reading_promotions(tmp_path):
    with pytest.raises(ValueError, match="15"):
        freeze_holdout((tmp_path / "missing.json",), tmp_path / "root", {"texts": ["A"] * 14})


def test_holdout_freeze_is_not_written_on_invalid_promotion(tmp_path):
    promotion = tmp_path / "promotion.json"
    promotion.write_text(json.dumps({"passed": False}), encoding="utf-8")
    with pytest.raises(LookupError, match="not passed"):
        freeze_holdout((promotion,), tmp_path / "root", {"texts": ["A"] * 15})
    assert not (tmp_path / "root" / "route_freeze.json").exists()


def test_holdout_cases_copy_effects_to_the_photoshop_capture_payload(tmp_path):
    class Spec:
        font_size_pt = 20.0
        horizontal_scale = 85.0
        vertical_scale = 100.0
        faux_bold = False
        faux_italic = True
        baseline_shift = 0.0

        class font_identity:
            postscript_name = "ExamplePS"

    cases = _case_payloads(tmp_path, Spec(), {
        "texts": ["A"] * 15,
        "effects": {"stroke_px": 3.0, "glow_size_px": 4.0, "glow_opacity": 0.5},
    })
    assert cases[0]["stroke_px"] == 3.0
    assert cases[0]["glow_size_px"] == 4.0
    assert cases[0]["glow_opacity"] == 0.5
