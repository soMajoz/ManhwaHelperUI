from __future__ import annotations

import random
import json
from pathlib import Path

import numpy as np
import torch

from training.text_effect_segmentation.labels import GLOW, INNER_STROKE, OUTER_STROKE, TEXT
from training.text_effect_segmentation.model import TextEffectsUNet, build_text_effects_model
from training.text_effect_segmentation.synthetic import render_effect_text
from training.text_effect_segmentation.text_variants import TranslationCache
from training.text_effect_segmentation.train import CrossEntropyDiceLoss, IGNORE_INDEX, binary_lovasz_hinge, choose_validation_groups, fit_native_random_tile, fit_training_tile, hard_example_weights, page_balanced_weights, remove_invisible_scaled_labels, scale_exact_foreground_delta, variant_boost_weights
from training.text_effect_segmentation.evaluate import held_out_ids
from training.text_effect_segmentation.infer import predict
from training.text_effect_segmentation.prepare_exact_supervision import clean_negative_mask, sanitize_positive


def test_synthetic_renderer_generates_valid_exclusive_mask():
    background = np.full((256, 256, 3), 170, dtype=np.uint8)
    image, labels, style = render_effect_text(background, random.Random(9), min_font_size=36, max_font_size=36)
    assert image.shape == background.shape
    assert labels.shape == background.shape[:2]
    assert labels.dtype == np.uint8
    assert labels.max() <= GLOW
    assert np.count_nonzero(labels == TEXT) > 0
    assert set(np.unique(labels)).issubset({0, TEXT, INNER_STROKE, OUTER_STROKE, GLOW})
    assert "glow_radius" in style


def test_unet_preserves_spatial_shape():
    model = TextEffectsUNet(width=8)
    output = model(torch.zeros((2, 3, 128, 128)))
    assert output.shape == (2, 5, 128, 128)


def test_model_factory_loads_legacy_compact_config():
    model = build_text_effects_model({"num_classes": 5, "width": 8})
    output = model(torch.zeros((1, 3, 64, 64)))
    assert output.shape == (1, 5, 64, 64)


def test_residual_refiner_starts_identical_to_its_base():
    model = build_text_effects_model({
        "architecture": "residual_refined_unet", "num_classes": 5,
        "base_width": 8, "refine_width": 8,
    }).eval()
    image = torch.randn(1, 3, 64, 64)
    with torch.inference_mode():
        assert torch.equal(model(image), model.base(image))


def test_foreground_gate_starts_with_identical_argmax_and_conditional_classes():
    model = build_text_effects_model({
        "architecture": "foreground_gated_unet", "num_classes": 5, "gate_width": 8,
        "base_config": {"architecture": "compact_unet", "num_classes": 5, "width": 8},
    }).eval()
    image = torch.randn(1, 3, 64, 64)
    with torch.inference_mode():
        base = model.base(image)
        gated = model(image)
    assert torch.equal(gated.argmax(1), base.argmax(1))
    assert torch.allclose(torch.softmax(gated, 1)[:, 1:] / torch.softmax(gated, 1)[:, 1:].sum(1, keepdim=True), torch.softmax(base[:, 1:], 1), atol=1e-6)


def test_multiscale_foreground_gate_starts_identical_to_base():
    model = build_text_effects_model({
        "architecture": "foreground_gated_unet", "num_classes": 5, "gate_width": 8, "gate_kind": "unet",
        "base_config": {"architecture": "compact_unet", "num_classes": 5, "width": 8},
    }).eval()
    image = torch.randn(1, 3, 64, 64)
    with torch.inference_mode():
        assert torch.equal(model(image).argmax(1), model.base(image).argmax(1))


def test_resnet_foreground_gate_starts_identical_to_base():
    model = build_text_effects_model({
        "architecture": "foreground_gated_unet", "num_classes": 5, "gate_kind": "resnet34",
        "base_config": {"architecture": "compact_unet", "num_classes": 5, "width": 8},
    }).eval()
    image = torch.randn(1, 3, 64, 64)
    with torch.inference_mode():
        assert torch.equal(model(image).argmax(1), model.base(image).argmax(1))


def test_convnext_foreground_gate_starts_identical_to_base():
    model = build_text_effects_model({
        "architecture": "foreground_gated_unet", "num_classes": 5,
        "gate_kind": "convnext_tiny", "gate_width": 8,
        "base_config": {"architecture": "compact_unet", "num_classes": 5, "width": 8},
    }).eval()
    image = torch.randn(1, 3, 64, 64)
    with torch.inference_mode():
        assert torch.equal(model(image).argmax(1), model.base(image).argmax(1))


def test_conditional_refiner_preserves_binary_argmax_and_margin_exactly():
    model = build_text_effects_model({
        "architecture": "conditional_effects_refiner", "num_classes": 5,
        "refine_width": 8, "refine_kind": "local",
        "base_config": {"architecture": "compact_unet", "num_classes": 5, "width": 8},
    }).eval()
    image = torch.randn(1, 3, 64, 64)
    with torch.inference_mode():
        base = model.base(image)
        refined = model(image)
    base_margin = base[:, 1:].amax(1) - base[:, 0]
    refined_margin = refined[:, 1:].amax(1) - refined[:, 0]
    assert torch.equal(refined.argmax(1) > 0, base.argmax(1) > 0)
    assert torch.allclose(refined_margin, base_margin, atol=1e-6)
    assert torch.equal(refined.argmax(1), base.argmax(1))


def test_conditional_refiner_preserves_binary_mask_after_tiled_probability_fusion():
    model = build_text_effects_model({
        "architecture": "conditional_effects_refiner", "num_classes": 5,
        "refine_width": 8, "refine_kind": "local",
        "base_config": {"architecture": "compact_unet", "num_classes": 5, "width": 8},
    }).eval()
    image = np.random.default_rng(8).integers(0, 256, (96, 112, 3), dtype=np.uint8)
    refined_labels, _ = predict(image, model, tile=64, overlap=16, device="cpu")
    base_labels, _ = predict(image, model.base, tile=64, overlap=16, device="cpu")
    assert np.array_equal(refined_labels > 0, base_labels > 0)


def test_frozen_conditional_base_can_stay_eval_while_refiner_trains():
    model = build_text_effects_model({
        "architecture": "conditional_effects_refiner", "num_classes": 5,
        "refine_width": 8, "refine_kind": "unet",
        "base_config": {"architecture": "compact_unet", "num_classes": 5, "width": 8},
    })
    model.train()
    model.base.eval()
    assert model.training
    assert model.effect_unet.training
    assert not model.base.training


def test_group_validation_split_does_not_sacrifice_an_oversized_page():
    groups = [[f"huge-{i}" for i in range(279)], [f"medium-{i}" for i in range(55)], [f"small-{i}" for i in range(13)], [f"tiny-{i}" for i in range(7)], ["one"]]
    selected = choose_validation_groups(groups, target=71, seed=417)
    selected_count = sum(len(group) for group in selected)
    assert all(len(group) != 279 for group in selected)
    assert abs(71 - selected_count) < abs(71 - 279)


def test_training_tile_preserves_native_scale_and_ignores_padding():
    image = np.full((10, 20, 3), 127, np.uint8)
    mask = np.ones((10, 20), np.uint8)
    tiled_image, tiled_mask = fit_training_tile(image, mask, 32)
    assert tiled_image.shape == (32, 32, 3)
    assert tiled_mask.shape == (32, 32)
    assert np.all(tiled_mask[:10, :20] == TEXT)
    assert np.all(tiled_mask[10:, :] == IGNORE_INDEX)
    assert np.all(tiled_mask[:, 20:] == IGNORE_INDEX)


def test_training_tile_downscales_only_when_crop_exceeds_tile():
    image = np.zeros((40, 20, 3), np.uint8)
    mask = np.ones((40, 20), np.uint8)
    _, tiled_mask = fit_training_tile(image, mask, 32)
    assert np.all(tiled_mask[:, :16] == TEXT)
    assert np.all(tiled_mask[:, 16:] == IGNORE_INDEX)


def test_native_random_tile_preserves_pixel_scale_for_oversized_samples(monkeypatch):
    image = np.zeros((48, 64, 3), np.uint8)
    image[:, :, 0] = np.arange(64, dtype=np.uint8)[None, :]
    mask = np.ones((48, 64), np.uint8)
    monkeypatch.setattr(random, "randrange", lambda length: length // 2)
    monkeypatch.setattr(random, "randint", lambda low, high: low)
    cropped_image, cropped_mask = fit_native_random_tile(image, mask, 32)
    assert cropped_image.shape == (32, 32, 3)
    assert cropped_mask.shape == (32, 32)
    # Adjacent source pixels remain adjacent; no resize interpolation occurs.
    assert np.all(np.diff(cropped_image[0, :, 0].astype(int)) == 1)
    assert np.all(cropped_mask == TEXT)


def test_exact_foreground_delta_changes_only_the_photoshop_layer():
    background = np.full((4, 5, 3), 120, np.uint8)
    image = background.copy()
    image[1:3, 2:4] = 40
    faded = scale_exact_foreground_delta(image, background, 0.5)
    assert np.all(faded[0] == background[0])
    assert np.all(faded[:, :2] == background[:, :2])
    assert np.all(faded[1:3, 2:4] == 80)


def test_scaled_delta_removes_only_labels_that_fall_below_visibility_threshold():
    background = np.full((2, 3, 3), 100, np.uint8)
    image = background.copy()
    image[0, 0] = 60   # delta 40 -> 20 after scaling, still visible
    image[0, 1] = 84   # delta 16 -> 8 after scaling, no longer visible
    mask = np.full((2, 3), IGNORE_INDEX, np.uint8)
    mask[0, 0] = TEXT
    mask[0, 1] = GLOW
    mask[0, 2] = 0
    adjusted = remove_invisible_scaled_labels(image, background, mask, 0.5)
    assert adjusted[0, 0] == TEXT
    assert adjusted[0, 1] == 0
    assert adjusted[0, 2] == 0
    assert adjusted[1, 0] == IGNORE_INDEX


def test_fixed_page_holdout_selects_only_requested_source_page(tmp_path):
    (tmp_path / "images").mkdir()
    rows = []
    for index, page in enumerate(("page-a.psd", "page-a.psd", "page-b.psd")):
        sample_id = f"psd_{index:06d}"
        (tmp_path / "images" / f"{sample_id}.png").touch()
        rows.append({"id": sample_id, "psd": page, "layer_id": index})
    (tmp_path / "manifest.json").write_text(json.dumps(rows), encoding="utf-8")
    assert held_out_ids(tmp_path, 417, "page", {"page-b.psd"}) == ["psd_000002"]


def test_binary_union_loss_penalizes_false_effect_halo():
    criterion = CrossEntropyDiceLoss(torch.ones(5), binary_weight=0.75)
    target = torch.zeros((1, 8, 8), dtype=torch.long)
    target[:, 3:5, 3:5] = TEXT
    clean = torch.full((1, 5, 8, 8), -4.0); clean[:, 0] = 4.0; clean[:, 1, 3:5, 3:5] = 8.0
    halo = clean.clone(); halo[:, 4, 1:7, 1:7] = 8.0
    assert criterion(clean, target) < criterion(halo, target)


def test_argmax_margin_binary_loss_matches_deployed_class_decision():
    criterion = CrossEntropyDiceLoss(
        torch.ones(5), binary_weight=0.99, binary_logit_kind="argmax_margin",
    )
    target = torch.zeros((1, 4, 4), dtype=torch.long)
    target[:, 1:3, 1:3] = TEXT
    correct = torch.full((1, 5, 4, 4), -2.0)
    correct[:, 0] = 2.0
    correct[:, 1, 1:3, 1:3] = 4.0
    wrong = correct.clone()
    # Several moderate foreground classes have a large union probability,
    # but background remains the deployed argmax on true text pixels.
    wrong[:, 0, 1:3, 1:3] = 2.0
    wrong[:, 1:, 1:3, 1:3] = 1.5
    assert criterion(correct, target) < criterion(wrong, target)


def test_per_sample_binary_dice_does_not_hide_a_small_missed_text_sample():
    target = torch.zeros((2, 16, 16), dtype=torch.long)
    target[0, 2:14, 2:14] = TEXT
    target[1, 8, 8] = TEXT
    logits = torch.full((2, 5, 16, 16), -4.0)
    logits[:, 0] = 4.0
    logits[0, 1, 2:14, 2:14] = 8.0  # large sample is correct
    # The one-pixel foreground in sample 2 is completely missed.
    batch_dice = CrossEntropyDiceLoss(
        torch.ones(5), binary_weight=0.99, binary_logit_kind="argmax_margin",
        binary_dice_reduction="batch",
    )
    sample_dice = CrossEntropyDiceLoss(
        torch.ones(5), binary_weight=0.99, binary_logit_kind="argmax_margin",
        binary_dice_reduction="sample",
    )
    assert sample_dice(logits, target) > batch_dice(logits, target)


def test_lovasz_hinge_penalizes_false_foreground_union():
    target = torch.zeros((1, 8, 8))
    target[:, 3:5, 3:5] = 1
    clean = torch.full((1, 8, 8), -4.0); clean[:, 3:5, 3:5] = 4.0
    halo = clean.clone(); halo[:, 1:7, 1:7] = 4.0
    valid = torch.ones_like(target, dtype=torch.bool)
    assert binary_lovasz_hinge(clean, target, valid) < binary_lovasz_hinge(halo, target, valid)


def test_unframed_exact_supervision_ignores_unknown_distant_raster_text():
    mask = np.zeros((64, 64), np.uint8)
    mask[30:34, 30:34] = TEXT
    result, source = sanitize_positive(mask, {"bbox": [96, 96, 104, 104]}, local_radius=5)
    assert source == "local_foreground_band"
    assert np.all(result[30:34, 30:34] == TEXT)
    assert result[30, 25] == 0
    assert result[0, 0] == IGNORE_INDEX


def test_frame_supervision_keeps_known_bubble_and_exact_foreground():
    mask = np.zeros((64, 64), np.uint8)
    mask[2:5, 2:5] = TEXT
    record = {"bbox": [100, 100, 120, 120], "frame": [20, 20, 32, 24]}
    result, source = sanitize_positive(mask, record)
    assert source == "bubble_frame"
    assert np.all(result[2:5, 2:5] == TEXT)
    assert result[24, 24] == 0
    assert result[63, 63] == IGNORE_INDEX


def test_trusted_negative_scores_only_recorded_safe_polygon():
    record = {"safe_area": {"polygon": [[8, 8], [40, 8], [40, 40], [8, 40]]}}
    result, source = clean_negative_mask((64, 64), record)
    assert source == "sam_safe_polygon"
    assert result is not None
    assert result[20, 20] == 0
    assert result[0, 0] == IGNORE_INDEX


def test_translation_cache_rejects_google_error_page(tmp_path, monkeypatch):
    cache_path = tmp_path / "translations.json"
    cache_path.write_text(json.dumps({"ko\0Привет": "Error 500 (Server Error). Please try again later."}), encoding="utf-8")
    monkeypatch.setenv("TEXT_VARIANTS_OFFLINE", "1")
    cache = TranslationCache(cache_path)
    translated = cache.translate("Привет", "ko")
    assert "Error" not in translated
    assert any("가" <= character <= "힣" for character in translated)


def test_page_balanced_sampler_gives_each_psd_equal_mass(tmp_path):
    rows = [
        {"id": "a1", "psd": "page-a.psd"}, {"id": "a2", "psd": "page-a.psd"},
        {"id": "b1", "psd": "page-b.psd"},
    ]
    (tmp_path / "manifest.json").write_text(json.dumps(rows), encoding="utf-8")
    weights = page_balanced_weights(tmp_path, ["a1", "a2", "b1"])
    assert weights.tolist() == [0.5, 0.5, 1.0]
    assert weights[:2].sum() == weights[2]
    sqrt_weights = page_balanced_weights(tmp_path, ["a1", "a2", "b1"], power=0.5)
    assert abs(float(sqrt_weights[:2].sum() / sqrt_weights[2]) - 2 ** 0.5) < 1e-8


def test_plain_variant_boost_does_not_change_effect_samples(tmp_path):
    rows = [{"id": "plain", "variant": "plain_ko"}, {"id": "effect", "variant": "glow_ko"}]
    (tmp_path / "manifest.json").write_text(json.dumps(rows), encoding="utf-8")
    assert variant_boost_weights(tmp_path, ["plain", "effect"], 3.0).tolist() == [3.0, 1.0]


def test_hard_example_weights_use_iou_and_scaled_negative_false_positives(tmp_path):
    scores = {
        "rows": [
            {"id": "easy", "actual": 100, "iou": 0.9, "supervised": 1000, "false_positive": 5},
            {"id": "hard", "actual": 100, "iou": 0.2, "supervised": 1000, "false_positive": 50},
            {"id": "negative", "actual": 0, "iou": 1.0, "supervised": 1000, "false_positive": 10},
        ]
    }
    path = tmp_path / "scores.json"
    path.write_text(json.dumps(scores), encoding="utf-8")
    weights = hard_example_weights(["easy", "hard", "negative"], path, 4.0)
    assert np.allclose(weights.numpy(), [1.4, 4.2, 1.8])
