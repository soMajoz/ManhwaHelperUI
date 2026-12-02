from types import SimpleNamespace

import pytest

from experiments.preset_glyph_atlas_job import DEFAULT_TEXTS, require_exact_postscript_name, style_to_holdout_config


def _style(**overrides):
    style = {
        "font_name": "Example", "font_size": 20.0, "leading": "auto", "justification": "center",
        "stroke": {"enabled": False}, "glow": {"enabled": False},
    }
    style.update(overrides)
    return style


def test_preset_job_translates_auto_leading_and_effect_geometry():
    config = style_to_holdout_config(_style(
        stroke={"enabled": True, "size": 3, "opacity": 100, "position": "outside"},
        glow={"enabled": True, "size": 4, "opacity": 50, "spread": 0},
    ))
    assert len(config["texts"]) == len(DEFAULT_TEXTS) == 15
    assert config["leading"] == 24.0
    assert config["effects"] == {"stroke_px": 3.0, "glow_size_px": 4.0, "glow_opacity": 0.5}


def test_preset_job_rejects_unmodeled_stroke_or_glow_geometry():
    with pytest.raises(LookupError, match="stroke"):
        style_to_holdout_config(_style(stroke={"enabled": True, "size": 3, "opacity": 90, "position": "outside"}))
    with pytest.raises(LookupError, match="glow spread"):
        style_to_holdout_config(_style(glow={"enabled": True, "size": 4, "opacity": 100, "spread": 1}))


def test_preset_job_refuses_a_registry_substitute_for_the_requested_face():
    with pytest.raises(LookupError, match="different PostScript"):
        require_exact_postscript_name("ShantellSans-Regular", SimpleNamespace(postscript_name="ShantellSans-Bold"))
