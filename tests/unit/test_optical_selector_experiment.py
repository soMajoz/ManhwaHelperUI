from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


MODULE_PATH = Path(r"C:\Users\1\PycharmProjects\ManhwaHelperUI\tmp\optical_selector_experiment.py")


def load_module():
    spec = importlib.util.spec_from_file_location("optical_selector_experiment", MODULE_PATH)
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


def test_should_keep_anchor_for_stability_on_soft_hyphen_reduction_line_drop():
    module = load_module()

    anchor = {
        "formatted_text": "Простите\rза опоз-\rдание.",
        "font_size": 27.35,
        "pred_line_count": 3,
        "features": {
            "hyphen_count": 1.0,
            "avg_fill": 0.4898,
            "vertical_fill": 0.4291,
        },
    }
    candidate = {
        "formatted_text": "Простите за\rопоздание.",
        "font_size": 27.35,
        "pred_line_count": 2,
        "features": {
            "hyphen_count": 0.0,
            "avg_fill": 0.7073,
            "vertical_fill": 0.2861,
        },
    }

    assert module.should_keep_anchor_for_stability("speech", anchor, candidate, score_margin=1.118) is True


def test_should_not_keep_anchor_for_short_ellipsis_two_line_speech():
    module = load_module()

    anchor = {
        "formatted_text": "Пойду про-\rгуляюсь...",
        "font_size": 29.82,
        "pred_line_count": 2,
        "features": {
            "hyphen_count": 1.0,
            "avg_fill": 0.6755,
            "vertical_fill": 0.3013,
        },
    }
    candidate = {
        "formatted_text": "Пойду\rпрогуляюсь...",
        "font_size": 29.82,
        "pred_line_count": 2,
        "features": {
            "hyphen_count": 0.0,
            "avg_fill": 0.6232,
            "vertical_fill": 0.3013,
        },
    }

    assert module.should_keep_anchor_for_stability("speech", anchor, candidate, score_margin=0.8) is False


def test_should_keep_anchor_for_speech_background_when_optical_adds_cosmetic_hyphen():
    module = load_module()

    anchor = {
        "formatted_text": "Ешь\rпомедленней.",
        "font_size": 18.8,
        "pred_line_count": 2,
        "features": {
            "hyphen_count": 0.0,
            "avg_fill": 0.5277,
            "vertical_fill": 0.5289,
        },
    }
    candidate = {
        "formatted_text": "Ешь по-\rмедленней.",
        "font_size": 18.8,
        "pred_line_count": 2,
        "features": {
            "hyphen_count": 1.0,
            "avg_fill": 0.5767,
            "vertical_fill": 0.5289,
        },
    }

    assert module.should_keep_anchor_for_stability("speech_background", anchor, candidate, score_margin=0.6) is True


def test_should_keep_anchor_for_thought_when_hyphen_removal_makes_shape_rougher():
    module = load_module()

    anchor = {
        "formatted_text": "Она блоки-\rровала мою\rатаку?!",
        "font_size": 34.89,
        "pred_line_count": 3,
        "features": {
            "hyphen_count": 1.0,
            "avg_fill": 0.6011,
            "vertical_fill": 0.4213,
            "ratio_spread": 0.4205,
            "ratio_max_jump": 0.4205,
            "ratio_valley": 0.0,
        },
    }
    candidate = {
        "formatted_text": "Она\rблокировала\rмою атаку?!",
        "font_size": 34.89,
        "pred_line_count": 3,
        "features": {
            "hyphen_count": 0.0,
            "avg_fill": 0.5687,
            "vertical_fill": 0.4213,
            "ratio_spread": 0.7153,
            "ratio_max_jump": 0.7153,
            "ratio_valley": 0.0,
        },
    }

    assert module.should_keep_anchor_for_stability("thought", anchor, candidate, score_margin=1.393) is True


def test_should_keep_anchor_for_speech_when_line_drop_and_roughness_get_worse():
    module = load_module()

    anchor = {
        "formatted_text": "Что-то\rслучи-\rлось?..",
        "font_size": 33.83,
        "pred_line_count": 3,
        "features": {
            "hyphen_count": 1.0,
            "avg_fill": 0.4028,
            "vertical_fill": 0.4381,
            "ratio_spread": 0.0152,
            "ratio_max_jump": 0.0152,
            "ratio_valley": 0.0037,
        },
    }
    candidate = {
        "formatted_text": "Что-то\rслучилось?..",
        "font_size": 33.83,
        "pred_line_count": 2,
        "features": {
            "hyphen_count": 0.0,
            "avg_fill": 0.5766,
            "vertical_fill": 0.2921,
            "ratio_spread": 0.4653,
            "ratio_max_jump": 0.4653,
            "ratio_valley": 0.0,
        },
    }

    assert module.should_keep_anchor_for_stability("speech", anchor, candidate, score_margin=4.126) is True


def test_should_keep_anchor_for_thought_when_same_line_count_gets_rougher_and_smaller():
    module = load_module()

    anchor = {
        "formatted_text": "Чёрт, не-\rхорошо.",
        "font_size": 33.86,
        "pred_line_count": 2,
        "features": {
            "hyphen_count": 1.0,
            "avg_fill": 0.5789,
            "vertical_fill": 0.3150,
            "ratio_spread": 0.0655,
            "ratio_max_jump": 0.0655,
            "ratio_valley": 0.0,
        },
    }
    candidate = {
        "formatted_text": "Чёрт,\rнехорошо.",
        "font_size": 33.86,
        "pred_line_count": 2,
        "features": {
            "hyphen_count": 0.0,
            "avg_fill": 0.5225,
            "vertical_fill": 0.3150,
            "ratio_spread": 0.5431,
            "ratio_max_jump": 0.5431,
            "ratio_valley": 0.0,
        },
    }

    assert module.should_keep_anchor_for_stability("thought", anchor, candidate, score_margin=2.001) is True


def test_preference_model_learns_direction_from_labeled_pairs():
    module = load_module()

    rows = [
        {
            "label": 1.0,
            "features": {
                "delta_font": 0.0,
                "delta_lines": 0.0,
                "delta_fill": 0.18,
                "delta_vertical_fill": 0.05,
                "delta_roughness": -2.5,
                "delta_hyphen": -1.0,
                "delta_line_drop": 0.0,
            },
        },
        {
            "label": -1.0,
            "features": {
                "delta_font": 0.0,
                "delta_lines": -1.0,
                "delta_fill": 0.20,
                "delta_vertical_fill": -0.15,
                "delta_roughness": 4.0,
                "delta_hyphen": -1.0,
                "delta_line_drop": 1.0,
            },
        },
        {
            "label": 0.0,
            "features": {
                "delta_font": 0.0,
                "delta_lines": 0.0,
                "delta_fill": 0.01,
                "delta_vertical_fill": 0.0,
                "delta_roughness": 0.3,
                "delta_hyphen": 0.0,
                "delta_line_drop": 0.0,
            },
        },
    ]

    model = module.train_preference_model(rows)
    assert model is not None

    preferred = module.score_preference_model(
        model,
        {
            "delta_font": 0.0,
            "delta_lines": 0.0,
            "delta_fill": 0.16,
            "delta_vertical_fill": 0.04,
            "delta_roughness": -2.0,
            "delta_hyphen": -1.0,
            "delta_line_drop": 0.0,
        },
    )
    rejected = module.score_preference_model(
        model,
        {
            "delta_font": 0.0,
            "delta_lines": -1.0,
            "delta_fill": 0.18,
            "delta_vertical_fill": -0.14,
            "delta_roughness": 3.5,
            "delta_hyphen": -1.0,
            "delta_line_drop": 1.0,
        },
    )
    neutral = module.score_preference_model(
        model,
        {
            "delta_font": 0.0,
            "delta_lines": 0.0,
            "delta_fill": 0.0,
            "delta_vertical_fill": 0.0,
            "delta_roughness": 0.1,
            "delta_hyphen": 0.0,
            "delta_line_drop": 0.0,
        },
    )

    assert preferred > 0.1
    assert rejected < -0.1
    assert abs(neutral) < max(abs(preferred), abs(rejected))


def test_build_preference_training_rows_uses_raw_optical_candidate_for_current_preferences(monkeypatch):
    module = load_module()

    current_choice = {
        "formatted_text": "current",
        "font_size": 20.0,
        "pred_line_count": 2,
        "features": {
            "avg_fill": 0.5,
            "vertical_fill": 0.4,
            "hyphen_count": 0.0,
            "ratio_spread": 0.1,
            "ratio_max_jump": 0.1,
            "ratio_valley": 0.0,
        },
    }
    raw_optical = {
        "formatted_text": "raw-optical",
        "font_size": 20.0,
        "pred_line_count": 1,
        "features": {
            "avg_fill": 0.7,
            "vertical_fill": 0.25,
            "hyphen_count": 0.0,
            "ratio_spread": 0.5,
            "ratio_max_jump": 0.5,
            "ratio_valley": 0.0,
        },
    }

    monkeypatch.setattr(module, "best_selector_candidate", lambda *args, **kwargs: current_choice)
    monkeypatch.setattr(
        module,
        "select_optical_raw_candidate",
        lambda *args, **kwargs: (current_choice, raw_optical, 0.0, 0.0),
        raising=False,
    )

    rows = module.build_preference_training_rows(
        [{"index": 43, "class_name": "speech", "candidates": [current_choice, raw_optical]}],
        prototypes={},
        model_bundle={},
    )

    assert len(rows) == 1
    assert rows[0]["label"] == -1.0
    assert rows[0]["features"]["delta_lines"] == -1.0
