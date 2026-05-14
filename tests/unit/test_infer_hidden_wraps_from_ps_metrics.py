from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


MODULE_PATH = Path(r"C:\Users\1\PycharmProjects\ManhwaHelperUI\tmp\infer_hidden_wraps_from_ps_metrics.py")


def load_module():
    spec = importlib.util.spec_from_file_location("infer_hidden_wraps_from_ps_metrics", MODULE_PATH)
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


def test_infer_hidden_wrap_cases_keeps_high_confidence_single_line_case(monkeypatch):
    module = load_module()

    dataset_rows = [
        {
            "index": 0,
            "candidates": [
                {
                    "formatted_text": "Подделать такой\nуродский почерк\nникому не под силу.",
                    "pred_line_count": 3,
                    "font_size": 18.0,
                    "target_loss": 0.1,
                }
            ],
        }
    ]
    match_rows = [
        {
            "title": "Друг детства",
            "chapter": "80",
            "page": "01",
            "class_name": "speech_background",
            "layer_name": "layer_1",
            "text": "Подделать такой уродский почерк никому не под силу.",
            "font_size": 18.0,
        }
    ]

    monkeypatch.setattr(
        module,
        "match_ps_row",
        lambda match_row, ps_index: {
            "raster_top": 10.0,
            "raster_bottom": 64.0,
            "font_size_pt": 18.0,
        },
    )
    monkeypatch.setattr(module, "infer_observed_lines", lambda *args, **kwargs: (3, 1.4))

    cases = module.infer_hidden_wrap_cases(dataset_rows, match_rows, {}, {})

    assert len(cases) == 1
    assert cases[0].observed_lines == 3
    assert cases[0].canonical_text == "Подделать такой\nуродский почерк\nникому не под силу."


def test_infer_hidden_wrap_cases_ignores_existing_multiline_targets(monkeypatch):
    module = load_module()

    dataset_rows = [
        {
            "index": 0,
            "candidates": [
                {
                    "formatted_text": "Я ещё вчера ощу-\nтил это, но вы\nвсё тот же, лидер\nклана Гу.",
                    "pred_line_count": 4,
                    "font_size": 18.0,
                    "target_loss": 0.1,
                }
            ],
        }
    ]
    match_rows = [
        {
            "title": "Друг детства",
            "chapter": "72",
            "page": "01",
            "class_name": "speech",
            "layer_name": "layer_2",
            "text": "Я ещё вчера\nощутил это, но вы\nвсё тот же, лидер клана Гу.",
            "font_size": 18.0,
        }
    ]

    monkeypatch.setattr(
        module,
        "match_ps_row",
        lambda match_row, ps_index: {
            "raster_top": 10.0,
            "raster_bottom": 72.0,
            "font_size_pt": 18.0,
        },
    )
    monkeypatch.setattr(module, "infer_observed_lines", lambda *args, **kwargs: (4, 1.2))

    cases = module.infer_hidden_wrap_cases(dataset_rows, match_rows, {}, {})

    assert cases == []


def test_infer_hidden_wrap_cases_ignores_short_single_word_exclamations(monkeypatch):
    module = load_module()

    dataset_rows = [
        {
            "index": 0,
            "candidates": [
                {
                    "formatted_text": "Чё\nтак?",
                    "pred_line_count": 2,
                    "font_size": 22.0,
                    "target_loss": 0.1,
                }
            ],
        }
    ]
    match_rows = [
        {
            "title": "Друг детства",
            "chapter": "72",
            "page": "02",
            "class_name": "thought",
            "layer_name": "layer_3",
            "text": "Чё?!",
            "font_size": 22.0,
        }
    ]

    monkeypatch.setattr(
        module,
        "match_ps_row",
        lambda match_row, ps_index: {
            "raster_top": 10.0,
            "raster_bottom": 48.0,
            "font_size_pt": 22.0,
        },
    )
    monkeypatch.setattr(module, "infer_observed_lines", lambda *args, **kwargs: (2, 1.0))

    cases = module.infer_hidden_wrap_cases(dataset_rows, match_rows, {}, {})

    assert cases == []
