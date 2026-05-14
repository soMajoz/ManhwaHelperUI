from tmp.render_ml_ranker_compare_sheets import collect_labeled_indices
from tmp.render_ml_ranker_compare_sheets import select_with_model


def test_collect_labeled_indices_matches_expected_count() -> None:
    indices = collect_labeled_indices()
    assert len(indices) == 50
    assert 43 in indices
    assert 1488 in indices


def test_select_with_model_uses_ml_score_then_rank() -> None:
    model_bundle = {
        "class_models": {
            "speech": {
                "feature_names": ["score_hint"],
                "feature_means": [0.0],
                "feature_scales": [1.0],
                "weights": [1.0],
                "bias": 0.0,
            }
        }
    }
    candidates = [
        {
            "formatted_text": "A",
            "font_size": 20.0,
            "rank": [0.2, 0.0, 0.0],
            "features": {"score_hint": 1.0},
        },
        {
            "formatted_text": "B",
            "font_size": 18.0,
            "rank": [0.0, 0.0, 0.0],
            "features": {"score_hint": -1.0},
        },
    ]

    choice = select_with_model(model_bundle, "speech", candidates)

    assert choice is not None
    assert choice["formatted_text"] == "B"
