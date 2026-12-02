from __future__ import annotations

import numpy as np

from training.text_effect_segmentation.bubble_safe_area import largest_inscribed_rectangle, polygon_mask
from training.text_effect_segmentation.labels import GLOW, INNER_STROKE, OUTER_STROKE, TEXT
from training.text_effect_segmentation.psd_exact import TextLayer, complexity_score, has_visible_stroke_contrast, jsx, labels, layers_from_manifest, pages_from_manifest, select_pages, support, write_layer_manifest
from training.text_effect_segmentation.text_variants import TranslationCache, language_variant


def test_context_support_does_not_label_invisible_white_effect_on_white_page():
    background = np.full((4, 4, 3), 255, dtype=np.uint8)
    rendered = background.copy()
    rendered[1:3, 1:3] = 0
    mask = support(rendered, background)
    assert mask.sum() == 4


def test_pages_from_manifest_deduplicates_resolved_sources(tmp_path):
    page = tmp_path / "page.psd"
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        '[{"psd": "' + str(page).replace('\\', '\\\\') + '"}, {"psd": "' + str(page).replace('\\', '\\\\') + '"}]',
        encoding="utf-8",
    )
    assert pages_from_manifest(manifest) == {page.resolve()}


def test_layer_manifest_round_trips_discovery_without_psd_reparse(tmp_path):
    layer = TextLayer(tmp_path / "page.psd", 7, "bubble_3", (1, 2, 30, 40), "Text", ("stroke",), (3.0, 4.0, 20.0, 30.0), "speech")
    manifest = tmp_path / "layers.json"
    write_layer_manifest([layer], manifest)
    assert layers_from_manifest(manifest) == [layer]


def test_label_body_is_exact_when_full_and_plain_renders_match():
    body = np.zeros((9, 9), dtype=np.uint8)
    body[3:6, 3:6] = 1
    result = labels(body, body, ("outerglow", "stroke"))
    assert np.count_nonzero(result == TEXT) == 9
    assert not np.any(result == INNER_STROKE)
    assert not np.any(result == GLOW)


def test_double_stroke_uses_two_distinct_rings_and_glow():
    body = np.zeros((41, 41), dtype=np.uint8)
    body[18:23, 18:23] = 1
    visible = np.zeros_like(body)
    visible[2:39, 2:39] = 1
    result = labels(visible, body, (), augment="double")
    assert np.any(result == INNER_STROKE)
    assert np.any(result == OUTER_STROKE)
    assert np.any(result == GLOW)


def test_explicit_single_stroke_and_glow_variants_have_unambiguous_labels():
    body = np.zeros((15, 15), dtype=np.uint8); body[6:9, 6:9] = 1
    visible = np.zeros_like(body); visible[3:12, 3:12] = 1
    assert np.all(labels(visible, body, (), augment="stroke")[visible.astype(bool) & ~body.astype(bool)] == INNER_STROKE)
    assert np.all(labels(visible, body, (), augment="glow")[visible.astype(bool) & ~body.astype(bool)] == GLOW)
    assert not np.any(labels(visible, body, (), augment="plain") == INNER_STROKE)


def test_physical_stroke_requires_colour_contrast_from_text_body():
    body = np.zeros((15, 15), dtype=np.uint8); body[6:9, 6:9] = 1
    visible = np.zeros_like(body); visible[4:11, 4:11] = 1
    ring = visible.astype(bool) & ~body.astype(bool)
    contrasted = np.full((15, 15, 3), 255, np.uint8); contrasted[body.astype(bool)] = 0
    same_colour = np.full((15, 15, 3), 30, np.uint8)
    assert has_visible_stroke_contrast(contrasted, body, ring)
    assert not has_visible_stroke_contrast(same_colour, body, ring)
    glow_result = labels(visible, body, ("stroke", "outerglow"), full_bgr=same_colour)
    assert np.all(glow_result[ring] == GLOW)


def test_diverse_page_selection_round_robins_between_titles(tmp_path):
    for title in ("alpha", "beta"):
        for page in ("01.psd", "02.psd", "03.psd"):
            target = tmp_path / title / "1" / page
            target.parent.mkdir(parents=True, exist_ok=True)
            target.touch()
    selected = select_pages(tmp_path, pages=4, diverse=True)
    assert [path.relative_to(tmp_path).parts[0] for path in selected] == ["alpha", "beta", "alpha", "beta"]


def test_jsx_closes_its_source_document_in_a_finally_block(tmp_path):
    layer = TextLayer(tmp_path / "source.psd", 7, "bubble_1", (0, 0, 20, 20), "text", (), (0, 0, 20, 20))
    script = jsx(layer, tmp_path / "render", replacement="English", font="ArialMT")
    assert "finally" in script
    assert "doc.close(SaveOptions.DONOTSAVECHANGES)" in script
    assert "for(var fit=0;fit<30;fit++)" in script
    assert "boundsNoEffects" in script
    assert "var dx=frame[0]+frame[2]/2" in script


def test_complexity_score_prioritises_decorative_effect_text_over_plain_dialogue(tmp_path):
    plain = TextLayer(tmp_path / "page.psd", 1, "bubble_1", (0, 0, 250, 100), "dialogue", (), (0, 0, 250, 100))
    complex_text = TextLayer(tmp_path / "page.psd", 2, "SFX", (0, 0, 500, 55), "BANG", ("outerglow", "gradientoverlay", "stroke"), None)
    assert complexity_score(complex_text) > complexity_score(plain)


def test_layers_from_manifest_preserves_the_selected_editable_layer(tmp_path):
    manifest = tmp_path / "manifest.json"
    manifest.write_text('[{"sample":"sample_000007","psd":"source.psd","layer_id":4,"name":"bubble_1","bbox":[1,2,30,40],"text":"hi","effects":["stroke"],"frame":[1,2,30,40]}]', encoding="utf-8")
    layers = layers_from_manifest(manifest, {7})
    assert len(layers) == 1
    assert layers[0].layer_id == 4 and layers[0].effects == ("stroke",)


def test_largest_safe_rectangle_is_fully_inside_bubble_polygon():
    allowed = polygon_mask((40, 60), [[5, 20], [30, 3], [55, 20], [30, 37]])
    rectangle = largest_inscribed_rectangle(allowed)
    assert rectangle is not None
    x, y, width, height = rectangle
    assert width * height > 0
    assert np.all(allowed[y:y + height, x:x + width] == 1)


def test_language_variants_use_the_source_layer_text_and_keep_double_effect(tmp_path, monkeypatch):
    cache = TranslationCache(tmp_path / "translations.json")
    monkeypatch.setattr(cache, "translate", lambda text, language: f"{language}:{text}")
    assert language_variant("Первая реплика", "en", cache) == ("en:Первая реплика", "ArialMT", None)
    assert language_variant("Другая реплика", "double_ko", cache) == ("ko:Другая реплика", "MalgunGothic", "double")
