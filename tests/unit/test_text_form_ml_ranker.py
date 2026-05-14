import json
from types import SimpleNamespace

from application.services import text_form_ml_ranker
from application.services import text_form_service


def test_score_candidate_with_fake_model():
    model = {
        "version": 1,
        "class_models": {
            "speech": {
                "feature_names": ["font_size", "lines_count"],
                "feature_means": [10.0, 2.0],
                "feature_scales": [2.0, 1.0],
                "weights": [1.5, -0.5],
                "bias": 3.0,
            }
        },
    }
    score = text_form_ml_ranker.score_candidate(
        model,
        "speech",
        {
            "font_size": 14.0,
            "lines_count": 3.0,
        },
    )
    assert score == 5.5


def test_fit_text_to_bubble_prefers_ml_selected_candidate(monkeypatch):
    candidate_a = {
        "rank": (0.0, 0.0, 200.0, -10.0),
        "font_size": 10.0,
        "lines_count": 2,
        "placed_lines": [SimpleNamespace(line_width_px=50.0, baseline_y=10.0, atoms=[1])],
        "formatted_text": "bad\rchoice",
        "features": {"font_size": 10.0},
    }
    candidate_b = {
        "rank": (1.0, 0.0, 10.0, -9.0),
        "font_size": 9.0,
        "lines_count": 2,
        "placed_lines": [SimpleNamespace(line_width_px=45.0, baseline_y=10.0, atoms=[1])],
        "formatted_text": "good\rchoice",
        "features": {"font_size": 9.0},
    }

    monkeypatch.setattr(text_form_service, "_estimate_font_size", lambda *args, **kwargs: 10.0)
    monkeypatch.setattr(text_form_service, "_preferred_line_count_for_layout", lambda *args, **kwargs: 2)
    monkeypatch.setattr(
        text_form_service,
        "_collect_layout_candidates",
        lambda *args, **kwargs: [candidate_a, candidate_b],
    )
    monkeypatch.setattr(text_form_service, "load_ranker_model", lambda: {"fake": True})
    monkeypatch.setattr(
        text_form_service,
        "score_candidate",
        lambda model_bundle, class_name, features: 100.0 if features["font_size"] == 10.0 else 1.0,
    )

    size, lines, success, placed, formatted = text_form_service._fit_text_to_bubble(
        text="test",
        poly=SimpleNamespace(bounds=(0.0, 0.0, 100.0, 80.0)),
        style=SimpleNamespace(),
        font_path="fake.ttf",
        dpi=72.0,
        shape_class="speech",
    )

    assert success is True
    assert size == 9.0
    assert lines == 2
    assert placed == candidate_b["placed_lines"]
    assert formatted == "good\rchoice"


def test_load_ranker_model_prefers_wide_v2_bundle(tmp_path, monkeypatch):
    v1_path = tmp_path / "ranker_v1.json"
    v2_path = tmp_path / "ranker_v2.json"

    v1_path.write_text(json.dumps({"version": 1, "class_models": {"_default": {"feature_names": [], "weights": [], "bias": 0.0}}}), encoding="utf-8")
    v2_path.write_text(json.dumps({"version": 2, "class_models": {"_default": {"feature_names": [], "weights": [], "bias": 0.0}}}), encoding="utf-8")

    monkeypatch.setattr(text_form_ml_ranker, "MODEL_PATH", v1_path)
    monkeypatch.setattr(text_form_ml_ranker, "MODEL_VERSION", 2)
    monkeypatch.setattr(text_form_ml_ranker, "MODEL_CANDIDATE_PATHS", [v2_path, v1_path], raising=False)
    monkeypatch.setattr(text_form_ml_ranker, "_MODEL_CACHE", None)
    monkeypatch.setattr(text_form_ml_ranker, "_MODEL_CACHE_MTIME", None)

    model = text_form_ml_ranker.load_ranker_model()

    assert model is not None
    assert model["version"] == 2


def test_fit_text_to_bubble_v2_selector_prefers_neutral_rescue(monkeypatch):
    def make_candidate(mode, formatted_text, font_size, lines_count, hyphen_count, score):
        placed_lines = [SimpleNamespace(line_width_px=50.0, baseline_y=10.0 + idx * 12.0, atoms=[1]) for idx in range(lines_count)]
        features = {
            "font_size": float(font_size),
            "lines_count": float(lines_count),
            "preferred_line_count": 3.0,
            "line_delta": float(lines_count - 3),
            "heur_line_miss": 0.0,
            "heur_asymmetry": 0.0,
            "heur_shape_penalty": 0.0,
            "bubble_width": 120.0,
            "bubble_height": 100.0,
            "bubble_aspect": 1.2,
            "bubble_area": 12000.0,
            "chars_nonspace": 28.0,
            "words_count": 5.0,
            "longest_line_chars": 12.0,
            "avg_line_chars": 8.0,
            "hyphen_count": float(hyphen_count),
            "first_line_hyphen": 0.0,
            "short_inner_count": 0.0,
            "avg_fill": 0.72,
            "max_fill": 0.84,
            "vertical_fill": 0.66,
            "ratio_first": 0.86,
            "ratio_last": 0.79,
            "ratio_center": 0.82,
            "ratio_spread": 0.08,
            "ratio_max_jump": 0.08,
            "ratio_valley": 0.02,
            "cls_speech": 1.0,
        }
        return {
            "mode": mode,
            "rank": (0.0, 0.0, 0.0, -font_size),
            "font_size": float(font_size),
            "lines_count": lines_count,
            "placed_lines": placed_lines,
            "formatted_text": formatted_text,
            "features": features,
            "_test_score": float(score),
        }

    candidate_default = make_candidate("proportional_default", "Но я не\rполучила при-\rглашения.", 18.0, 3, 1, 1.0)
    candidate_neutral = make_candidate("proportional_neutral", "Но я не по-\rлучила при-\rглашения.", 17.5, 3, 0, 4.0)

    monkeypatch.setattr(text_form_service, "_estimate_font_size", lambda *args, **kwargs: 18.0)
    monkeypatch.setattr(text_form_service, "_preferred_line_count_for_layout", lambda *args, **kwargs: 3)
    monkeypatch.setattr(
        text_form_service,
        "_collect_layout_candidates",
        lambda *args, **kwargs: [candidate_default, candidate_neutral],
    )
    monkeypatch.setattr(text_form_service, "load_ranker_model", lambda: {"version": 2, "class_models": {"speech": {"feature_names": [], "weights": [], "bias": 0.0}}})
    monkeypatch.setattr(
        text_form_service,
        "score_candidate",
        lambda model_bundle, class_name, features: candidate_default["_test_score"] if features["font_size"] == 18.0 else candidate_neutral["_test_score"],
    )

    size, lines, success, placed, formatted = text_form_service._fit_text_to_bubble(
        text="Но я не получила приглашения.",
        poly=SimpleNamespace(bounds=(0.0, 0.0, 100.0, 80.0)),
        style=SimpleNamespace(),
        font_path="fake.ttf",
        dpi=72.0,
        shape_class="speech",
    )

    assert success is True
    assert size == 17.5
    assert lines == 3
    assert placed == candidate_neutral["placed_lines"]
    assert formatted == "Но я не по-\rлучила при-\rглашения."


def test_fit_text_to_bubble_v2_can_prefer_hyphenated_smoother_form(monkeypatch):
    def make_candidate(mode, formatted_text, font_size, lines_count, hyphen_count, score, ratio_spread, ratio_jump, ratio_valley):
        placed_lines = [SimpleNamespace(line_width_px=58.0, baseline_y=10.0 + idx * 13.0, atoms=[1]) for idx in range(lines_count)]
        features = {
            "font_size": float(font_size),
            "lines_count": float(lines_count),
            "preferred_line_count": 4.0,
            "line_delta": float(lines_count - 4),
            "heur_line_miss": 0.0,
            "heur_asymmetry": 0.0,
            "heur_shape_penalty": 0.0,
            "bubble_width": 140.0,
            "bubble_height": 118.0,
            "bubble_aspect": 1.18,
            "bubble_area": 16520.0,
            "chars_nonspace": 42.0,
            "words_count": 9.0,
            "longest_line_chars": 15.0,
            "avg_line_chars": 10.0,
            "hyphen_count": float(hyphen_count),
            "first_line_hyphen": 0.0,
            "short_inner_count": 0.0,
            "avg_fill": 0.70,
            "max_fill": 0.84,
            "vertical_fill": 0.64,
            "ratio_first": 0.86,
            "ratio_last": 0.78,
            "ratio_center": 0.82,
            "ratio_spread": float(ratio_spread),
            "ratio_max_jump": float(ratio_jump),
            "ratio_valley": float(ratio_valley),
            "cls_speech": 1.0,
        }
        return {
            "mode": mode,
            "rank": (0.0, 0.0, 0.0, -font_size),
            "font_size": float(font_size),
            "lines_count": lines_count,
            "placed_lines": placed_lines,
            "formatted_text": formatted_text,
            "features": features,
            "_test_score": float(score),
        }

    candidate_plain = make_candidate(
        "proportional_neutral",
        "И теперь\rты скалишь\rклыки, позабыв своё\rместо.",
        20.0,
        4,
        0,
        1.0,
        0.26,
        0.31,
        0.18,
    )
    candidate_hyphen = make_candidate(
        "proportional_default",
        "И теперь\rты скалишь\rклыки, по-\rзабыв своё место.",
        19.6,
        4,
        1,
        3.9,
        0.08,
        0.09,
        0.03,
    )

    monkeypatch.setattr(text_form_service, "_estimate_font_size", lambda *args, **kwargs: 20.0)
    monkeypatch.setattr(text_form_service, "_preferred_line_count_for_layout", lambda *args, **kwargs: 4)
    monkeypatch.setattr(
        text_form_service,
        "_collect_layout_candidates",
        lambda *args, **kwargs: [candidate_plain, candidate_hyphen],
    )
    monkeypatch.setattr(text_form_service, "load_ranker_model", lambda: {"version": 2, "class_models": {"speech": {"feature_names": [], "weights": [], "bias": 0.0}}})
    monkeypatch.setattr(
        text_form_service,
        "score_candidate",
        lambda model_bundle, class_name, features: candidate_plain["_test_score"] if features["font_size"] == 20.0 else candidate_hyphen["_test_score"],
    )

    size, lines, success, placed, formatted = text_form_service._fit_text_to_bubble(
        text="И теперь ты скалишь клыки, позабыв своё место.",
        poly=SimpleNamespace(bounds=(0.0, 0.0, 120.0, 100.0)),
        style=SimpleNamespace(),
        font_path="fake.ttf",
        dpi=72.0,
        shape_class="speech",
    )

    assert success is True
    assert size == 19.6
    assert lines == 4
    assert placed == candidate_hyphen["placed_lines"]
    assert formatted == "И теперь\rты скалишь\rклыки, по-\rзабыв своё место."
