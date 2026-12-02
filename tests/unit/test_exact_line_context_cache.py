import numpy as np
import pytest
from dataclasses import replace

from experiments.exact_line_context_cache import ExactLineContextCache, ExactLineContextKey
from experiments.exact_paragraph_run_atlas import ExactParagraphRunAtlas, ExactParagraphRunSpec
from experiments.local_cooltype_api import FontFaceIdentity
from utils.font_registry import get_font_path


def _spec(*, x=20.0, y=20.2, text="VQWY Z"):
    return ExactParagraphRunSpec(FontFaceIdentity.from_file(get_font_path("ArialMT")), "smooth", 20, 72, text, 100, 80, x, y, 60, 50, 24, "center", 3, 1)


def test_line_cache_reuses_only_same_vertical_phase_with_integer_translation():
    source = _spec(); alpha = np.zeros((80, 100), dtype=np.uint8); alpha[21, 22] = 201
    cache = ExactLineContextCache(((source, ExactParagraphRunAtlas(source, {0: alpha})),))
    target = _spec(x=40, y=40.2)
    assert int(cache.alpha_phase(target, 0)[41, 42]) == 201
    with pytest.raises(LookupError, match="vertical phase"):
        cache.alpha_phase(_spec(y=40.6), 0)
    with pytest.raises(LookupError, match="integer translation"):
        cache.alpha_phase(_spec(x=40.5, y=40.2), 0)
    with pytest.raises(LookupError, match="no exact reusable"):
        cache.alpha_phase(replace(target, canvas_width=101), 0)


def test_line_key_refuses_multiline_text():
    with pytest.raises(LookupError, match="one visual line"):
        ExactLineContextKey.from_spec(_spec(text="A\rB"))


def test_line_cache_composition_requires_resolved_same_canvas_lines():
    source = _spec(); alpha = np.zeros((80, 100), dtype=np.uint8); alpha[21, 22] = 201
    cache = ExactLineContextCache(((source, ExactParagraphRunAtlas(source, {0: alpha})),))
    target = _spec(x=40, y=40.2)
    assert int(cache.compose_alpha((target,), 0)[41, 42]) == 201
    with pytest.raises(ValueError, match="at least one"):
        cache.compose_alpha((), 0)
