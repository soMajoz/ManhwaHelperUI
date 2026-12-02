from pathlib import Path

import numpy as np
from PIL import Image

from experiments.directwrite_public_api_ablation import PHASE_COUNT, TILE_HEIGHT, TILE_WIDTH, evaluate


def test_public_directwrite_ablation_is_non_promotable_even_for_identical_pixels(tmp_path: Path) -> None:
    alpha = np.zeros((PHASE_COUNT * TILE_HEIGHT, TILE_WIDTH), dtype=np.uint8)
    alpha[0, 0] = 255
    reference = np.zeros((PHASE_COUNT * TILE_HEIGHT, TILE_WIDTH, 4), dtype=np.uint8)
    reference[:, :, 3] = alpha
    reference_path = tmp_path / "reference.png"
    candidate_path = tmp_path / "candidate.pgm"
    Image.fromarray(reference, "RGBA").save(reference_path)
    Image.fromarray(alpha, "L").save(candidate_path)

    report = evaluate(reference_path, candidate_path)

    assert report["metrics"]["zero_exact_alpha_phases"] == PHASE_COUNT
    assert report["parity_eligible"] is False
    assert "independent holdout" in report["reason"]


def test_public_directwrite_ablation_rejects_wrong_candidate_dimensions(tmp_path: Path) -> None:
    reference = np.zeros((PHASE_COUNT * TILE_HEIGHT, TILE_WIDTH, 4), dtype=np.uint8)
    reference_path = tmp_path / "reference.png"
    candidate_path = tmp_path / "candidate.pgm"
    Image.fromarray(reference, "RGBA").save(reference_path)
    Image.fromarray(np.zeros((1, 1), dtype=np.uint8), "L").save(candidate_path)

    try:
        evaluate(reference_path, candidate_path)
    except ValueError as exc:
        assert "candidate shape" in str(exc)
    else:
        raise AssertionError("wrong candidate dimensions must fail closed")
