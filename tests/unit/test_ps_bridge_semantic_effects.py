from utils.ps_bridge import PhotoshopClient
from infrastructure.photoshop.jsx_generator import JSXScriptGenerator
from utils.types_struct import BubbleData


def build_jsx(text: str, *, stroke=None, double_stroke=None) -> str:
    client = PhotoshopClient.__new__(PhotoshopClient)
    return client._build_jsx_stringid(
        text=text,
        font="ArialMT",
        size=24,
        just="center",
        tc=(0, 0, 0),
        rect=(10, 20, 200, 80),
        group="AI_Export",
        stroke=stroke,
        double_stroke=double_stroke,
        typo={},
    )


def test_layer_name_is_visible_bubble_text_and_selection_uses_layer_id():
    jsx = build_jsx('Я сегодня выпил\nвыпил "выпил"...')

    assert 'layer.name = "Я сегодня выпил выпил \\"выпил\\"...";' in jsx
    assert 'ti.contents = "Я сегодня выпил\\rвыпил \\"выпил\\"...";' in jsx
    assert "putIdentifier" in jsx
    assert "putName" not in jsx
    assert "bubble_10" not in jsx


def test_korean_text_is_not_replaced_with_new_text():
    jsx = build_jsx("안녕하세요...")

    assert 'layer.name = "안녕하세요...";' in jsx
    assert 'ti.contents = "안녕하세요...";' in jsx
    assert "new_text" not in jsx


def test_double_stroke_uses_photoshop_multi_effect_and_cumulative_outer_size():
    jsx = build_jsx(
        "Double",
        stroke=(True, 2.0, 255, 0, 0, 100.0),
        double_stroke=(True, 3.0, 0, 0, 0, 100.0),
    )

    assert "frameFXMulti" in jsx
    assert "var strokeList = new ActionList();" in jsx
    assert "Math.min(256.0, stroke_px + double_stroke_px)" in jsx
    assert "strokeList.putObject" in jsx


def test_single_stroke_keeps_legacy_framefx_contract():
    jsx = build_jsx("Single", stroke=(True, 2.0, 255, 255, 255, 100.0))

    assert 'fx.putObject(stringIDToTypeID("frameFX")' in jsx
    assert "frameFXMulti" not in jsx


def test_legacy_ps_bridge_bounds_untrusted_effect_sizes():
    client = PhotoshopClient.__new__(PhotoshopClient)
    jsx = client._build_jsx_stringid(
        text="Clamp",
        font="ArialMT",
        size=24,
        just="center",
        tc=(0, 0, 0),
        rect=(10, 20, 200, 80),
        group="AI_Export",
        stroke=(True, 1000.0, 255, 0, 0, 100.0),
        double_stroke=(True, 1000.0, 0, 0, 0, 100.0),
        glow=(True, 1000.0, 0.0, 0, 255, 0, 100.0),
        typo={},
    )

    assert "var stroke_px = 128.000000;" in jsx
    assert "var double_stroke_px = 128.000000;" in jsx
    assert "Math.min(256.0, stroke_px + double_stroke_px)" in jsx
    assert "var blur_px = 250.000000;" in jsx
    assert "1000.000000" not in jsx


def active_generator_script(text: str, **effects) -> str:
    bubble = BubbleData(
        id=10,
        class_id=0,
        class_name="speech",
        x=10,
        y=20,
        w=200,
        h=80,
        text_content=text,
        **effects,
    )
    return JSXScriptGenerator().generate_text_layer_script(bubble)


def test_active_generator_names_layer_with_russian_text():
    jsx = active_generator_script('Я сегодня выпил\nвыпил "выпил"...')

    assert 'textLayer.name = "Я сегодня выпил выпил \\"выпил\\"...";' in jsx
    assert 'textItem.contents = "Я сегодня выпил\\rвыпил \\"выпил\\"...";' in jsx
    assert 'textLayer.name = "bubble_10";' not in jsx


def test_active_generator_preserves_korean_contents_and_name():
    jsx = active_generator_script("안녕하세요...")

    assert 'textLayer.name = "안녕하세요...";' in jsx
    assert 'textItem.contents = "안녕하세요...";' in jsx
    assert "new_text" not in jsx


def test_active_generator_exports_detected_double_stroke():
    jsx = active_generator_script(
        "Двойная",
        stroke_enabled=True,
        stroke_color="#FF0000",
        stroke_width=2.0,
        double_stroke_enabled=True,
        double_stroke_color="#000000",
        double_stroke_width=3.0,
    )

    assert "frameFXMulti" in jsx
    assert "var frameFXList = new ActionList();" in jsx
    assert "var outerStrokeWidthPx = 5.0;" in jsx


def test_active_generator_drops_duplicate_adjacent_stroke_color():
    jsx = active_generator_script(
        "Одна видимая",
        stroke_enabled=True,
        stroke_color="#FF0000",
        stroke_width=2.0,
        double_stroke_enabled=True,
        double_stroke_color="#ff0000",
        double_stroke_width=3.0,
    )

    assert "frameFXMulti" not in jsx
    assert 'layerEffects.putObject(stringIDToTypeID("frameFX")' in jsx


def test_active_generator_bounds_untrusted_effect_sizes():
    jsx = active_generator_script(
        "Clamp",
        stroke_enabled=True,
        stroke_color="#FF0000",
        stroke_width=1000.0,
        double_stroke_enabled=True,
        double_stroke_color="#000000",
        double_stroke_width=1000.0,
        glow_enabled=True,
        glow_color="#00FF00",
        glow_size=1000.0,
    )

    assert "var innerStrokeWidthPx = 128.0;" in jsx
    assert "var outerStrokeWidthPx = 256.0;" in jsx
    assert "var glowSizePx = 250.0;" in jsx
    assert "1000.0" not in jsx
