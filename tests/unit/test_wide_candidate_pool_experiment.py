from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


MODULE_PATH = Path(r"C:\Users\1\PycharmProjects\ManhwaHelperUI\tmp\wide_candidate_pool_experiment.py")


def load_module():
    spec = importlib.util.spec_from_file_location("wide_candidate_pool_experiment", MODULE_PATH)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    original_stdout = sys.stdout
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.stdout = original_stdout
    return module


def test_preferred_line_count_variants_include_neighbors_and_none():
    module = load_module()

    assert module._preferred_line_count_variants(None) == [None]
    assert module._preferred_line_count_variants(1) == [1, 2, 3, None]
    assert module._preferred_line_count_variants(3) == [3, 2, 4, 1, 5, None]


def test_should_use_local_break_shift_only_for_target_classes():
    module = load_module()

    assert module._should_use_local_break_shift("speech") is True
    assert module._should_use_local_break_shift("thought") is True
    assert module._should_use_local_break_shift("screams") is True
    assert module._should_use_local_break_shift("background") is True
    assert module._should_use_local_break_shift("square") is False
    assert module._should_use_local_break_shift("speech_background") is False
    assert module._should_use_local_break_shift("system") is False


def test_collect_candidates_for_size_accepts_custom_variant_count(monkeypatch):
    module = load_module()

    seen = []

    def fake_collect_proportional_variants(**kwargs):
        seen.append(kwargs.get("preferred_line_count"))
        return []

    monkeypatch.setattr(module, "AdvancedTextShaper", lambda *args, **kwargs: None)
    monkeypatch.setattr(module, "_text_style_to_typeset", lambda *args, **kwargs: type("S", (), {"effective_leading_px": lambda self, em: 10.0, "justification": "center"})())

    class FakeShaper:
        def __init__(self, *args, **kwargs):
            pass

        def shape_to_atoms(self, text, calc_tight_bounds=True):
            atom = type("A", (), {"advance_px": 5.0, "is_space": False})()
            hy = type("A", (), {"advance_px": 3.0, "is_space": False})()
            if calc_tight_bounds:
                return [atom, atom], text, 8.0, 2.0
            return [hy], text, 0.0, 0.0

    class FakeTypesetter:
        def __init__(self, *args, **kwargs):
            self.leading_px = 10.0
            self.polygon = type("P", (), {"bounds": (0.0, 0.0, 100.0, 100.0)})()
            self._dic = True

        def _available_width_at_baseline(self, y):
            return 60.0

        def _get_break_candidates(self, atoms, preprocessed_text):
            return []

        def layout(self, *args, **kwargs):
            return []

    monkeypatch.setattr(module, "AdvancedTextShaper", FakeShaper)
    monkeypatch.setattr(module, "ShapeTypesetter", FakeTypesetter)
    monkeypatch.setattr(module, "_get_usable_start_y", lambda *args, **kwargs: 0.0)
    monkeypatch.setattr(module, "_layout_profile_for_shape", lambda *args, **kwargs: "oval")
    monkeypatch.setattr(module, "_preferred_line_count_for_layout", lambda *args, **kwargs: 3)
    monkeypatch.setattr(module, "collect_proportional_variants", fake_collect_proportional_variants)

    module.collect_candidates_for_size(
        text="test",
        poly=type("P", (), {"bounds": (0.0, 0.0, 100.0, 100.0)})(),
        style=object(),
        font_path="fake.ttf",
        font_size=20.0,
        dpi=72.0,
        shape_class="speech",
        max_variants_per_pass=12,
    )

    assert seen == [3, 2, 4, 1, 5, None]


def test_build_valid_breaks_keeps_hyphen_variant_and_terminal_break():
    module = load_module()

    valid = module._build_valid_breaks(
        8,
        [
            (2, False),
            (4, False),
            (4, True),
            (6, False),
        ],
    )

    assert valid == [(2, False), (4, False), (4, True), (6, False), (8, False)]


def test_ranges_to_bp_chain_and_back_roundtrip():
    module = load_module()

    valid = [(2, False), (4, False), (4, True), (6, False), (8, False)]
    ranges = [(0, 2), (2, 4), (4, 8)]
    hyphen_flags = [False, True, False]

    chain = module._ranges_to_bp_chain(valid, ranges, hyphen_flags)
    assert chain == [0, 2, 4]

    atoms = [
        type("A", (), {"is_space": False})(),
        type("A", (), {"is_space": False})(),
        type("A", (), {"is_space": True})(),
        type("A", (), {"is_space": False})(),
        type("A", (), {"is_space": False})(),
        type("A", (), {"is_space": True})(),
        type("A", (), {"is_space": False})(),
        type("A", (), {"is_space": False})(),
    ]
    rebuilt_ranges, rebuilt_hyphen_flags = module._bp_chain_to_ranges(atoms, 8, valid, chain)

    assert rebuilt_ranges == [(0, 2), (3, 4), (4, 8)]
    assert rebuilt_hyphen_flags == hyphen_flags
