from types import SimpleNamespace

from application.services import text_form_service
from utils.types_struct import BubbleData
from shapely.geometry import Polygon


class _FakePreset:
    def get_style_merged(self, class_name):
        del class_name
        return SimpleNamespace(font_name="Arial", font_size=24)


class _FakePresetManager:
    def get_preset(self, name):
        del name
        return _FakePreset()


def test_run_form_uses_text_safe_polygon_when_available(monkeypatch):
    expected_bounds = (10.0, 5.0, 90.0, 55.0)
    bubble = BubbleData(
        id=1,
        class_id=0,
        class_name="speech",
        x=100,
        y=200,
        w=120,
        h=80,
        text_content="hello world",
        text_safe_polygon=[
            [110.0, 205.0],
            [190.0, 205.0],
            [190.0, 255.0],
            [110.0, 255.0],
        ],
    )

    def fake_resolve_font_path(name):
        del name
        return "fake.ttf"

    def fake_fit_text_to_bubble(
        text,
        poly,
        style,
        font_path,
        dpi,
        min_font_size,
        max_font_size,
        shape_class,
        use_mask_area_ceiling=False,
        estimation_poly=None,
    ):
        del text, style, font_path, dpi, min_font_size, max_font_size, shape_class, estimation_poly
        assert tuple(round(value, 2) for value in poly.bounds) == expected_bounds
        assert use_mask_area_ceiling is True
        return 22.0, 2, True, [
            SimpleNamespace(baseline_y=12.0, start_x=5.0, line_width_px=40.0, atoms=[1, 2]),
            SimpleNamespace(baseline_y=28.0, start_x=8.0, line_width_px=35.0, atoms=[3, 4]),
        ], "hello\rworld"

    monkeypatch.setattr(text_form_service, "_resolve_font_path", fake_resolve_font_path)
    monkeypatch.setattr(text_form_service, "_fit_text_to_bubble", fake_fit_text_to_bubble)

    processed, _ = text_form_service.run_form_for_bubbles(
        bubbles=[bubble],
        preset_manager=_FakePresetManager(),
        current_preset_name="Default",
        dpi=72.0,
    )

    assert processed == 1
    assert bubble.form_success is True
    assert bubble.text_content == "hello\rworld"


def test_run_form_rejects_known_exact_mask_that_leaves_its_frame(monkeypatch):
    bubble = BubbleData(
        id=9, class_id=0, class_name="speech", x=0, y=0, w=100, h=50, text_content="hello"
    )

    monkeypatch.setattr(text_form_service, "_resolve_font_path", lambda _name: "fake.ttf")
    monkeypatch.setattr(
        text_form_service,
        "_fit_text_to_bubble",
        lambda **_kwargs: (22.0, 1, True, [
            SimpleNamespace(baseline_y=12.0, start_x=5.0, line_width_px=40.0, atoms=[1])
        ], "hello"),
    )
    from application.services.export_psd_folder_service import ExportPSDFolderService
    monkeypatch.setattr(ExportPSDFolderService, "_build_exact_collision_spec", staticmethod(lambda *_args: object()))

    class _CollisionService:
        def route_and_validate_safe_polygon(self, spec, polygon, *, origin_x, origin_y):
            assert spec is not None
            assert list(polygon)
            assert (origin_x, origin_y) == (0.0, 0.0)
            return {"action": "use_exact_text_mask", "validated": False, "outside_pixels": 4}

    processed, debug_lines = text_form_service.run_form_for_bubbles(
        [bubble], _FakePresetManager(), "Default", dpi=72.0,
        document_size=(100, 50), exact_collision_service=_CollisionService(),
    )

    assert processed == 0
    assert bubble.form_success is False
    assert bubble.auto_centered_coords is None
    assert any("OUTSIDE_SAFE_MASK" in line for line in debug_lines)


def test_run_form_fails_closed_when_exact_validation_raises(monkeypatch):
    bubble = BubbleData(
        id=10, class_id=0, class_name="speech", x=0, y=0, w=100, h=50, text_content="hello"
    )
    monkeypatch.setattr(text_form_service, "_resolve_font_path", lambda _name: "fake.ttf")
    monkeypatch.setattr(
        text_form_service,
        "_fit_text_to_bubble",
        lambda **_kwargs: (22.0, 1, True, [
            SimpleNamespace(baseline_y=12.0, start_x=5.0, line_width_px=40.0, atoms=[1])
        ], "hello"),
    )
    from application.services.export_psd_folder_service import ExportPSDFolderService
    monkeypatch.setattr(ExportPSDFolderService, "_build_exact_collision_spec", staticmethod(lambda *_args: object()))

    class _BrokenCollisionService:
        def route_and_validate_safe_polygon(self, *_args, **_kwargs):
            raise RuntimeError("broken exact runtime")

    processed, debug_lines = text_form_service.run_form_for_bubbles(
        [bubble], _FakePresetManager(), "Default", dpi=72.0,
        document_size=(100, 50), exact_collision_service=_BrokenCollisionService(),
    )
    assert processed == 0
    assert bubble.form_success is False and bubble.auto_centered_coords is None
    assert any("UNAVAILABLE" in line for line in debug_lines)


def test_metric_detection_fallback_centers_ellipsis_without_a_profile():
    bubble = BubbleData(
        id=11, class_id=0, class_name="speech", x=10, y=100, w=120, h=200, text_content="..."
    )
    line = SimpleNamespace(
        baseline_y=60.0,
        atoms=[SimpleNamespace(is_space=False, vertical_extents=(20.0, -5.0))],
    )

    applied = text_form_service._apply_metric_centering_to_bubble(
        bubble, [line], font_size=24.0, dpi=72.0
    )

    assert applied is True
    assert bubble.auto_centered_coords == {
        "mode": "detection_center", "y": 187.5, "h": 200.0,
        "collision_source": "metric_detection_fallback",
    }


def test_flatten_text_for_forming_removes_manual_breaks_and_rejoins_soft_hyphen():
    text = "Какая \r\nнапрас-\r\nная \r\nтрата моего \r\nнаследия!"
    assert text_form_service._flatten_text_for_forming(text) == "Какая напрасная трата моего наследия!"


def test_sanitize_formatted_text_removes_accidental_empty_lines():
    text = "Какая\rнапрас-\rная\rтрата моего\r\rнаследия!"
    assert text_form_service._sanitize_formatted_text(text) == "Какая\rнапрас-\rная\rтрата моего\rнаследия!"


def test_fit_text_to_bubble_prefers_non_tiny_candidate_when_ml_picks_6pt(monkeypatch):
    poly = Polygon([(0.0, 0.0), (100.0, 0.0), (100.0, 100.0), (0.0, 100.0)])
    style = SimpleNamespace(font_name="Arial", font_size=24)

    candidates = [
        {
            "rank": (0.0, 0.0, 10.0, -6.0),
            "font_size": 6.0,
            "lines_count": 2,
            "placed_lines": [SimpleNamespace(line_width_px=40.0, baseline_y=10.0, atoms=[1])],
            "formatted_text": "tiny\rtext",
            "features": {},
        },
        {
            "rank": (1.0, 0.2, 25.0, -22.0),
            "font_size": 22.0,
            "lines_count": 2,
            "placed_lines": [SimpleNamespace(line_width_px=65.0, baseline_y=10.0, atoms=[1])],
            "formatted_text": "normal\rtext",
            "features": {},
        },
    ]

    monkeypatch.setattr(text_form_service, "_estimate_font_size", lambda *args, **kwargs: 12.0)
    monkeypatch.setattr(text_form_service, "_preferred_line_count_for_layout", lambda *args, **kwargs: 2)
    monkeypatch.setattr(text_form_service, "_collect_layout_candidates", lambda *args, **kwargs: candidates)
    monkeypatch.setattr(text_form_service, "_select_candidate_with_ml", lambda *args, **kwargs: candidates[0])

    size, lines, success, _, formatted = text_form_service._fit_text_to_bubble(
        text="Зачем ты\r\nлюдей до-\r\nстаёшь?",
        poly=poly,
        style=style,
        font_path="fake.ttf",
        dpi=72.0,
        min_font_size=6.0,
        max_font_size=30.0,
        shape_class="speech",
    )

    assert success is True
    assert lines == 2
    assert size == 22.0
    assert formatted == "normal\rtext"


def test_fit_text_to_bubble_calibrates_high_ppi_ml_choice_toward_manual_reference(monkeypatch):
    poly = Polygon([(0.0, 0.0), (1105.0, 0.0), (1105.0, 849.0), (0.0, 849.0)])
    style = SimpleNamespace(font_name="Arial", font_size=24)

    ml_small = {
        "rank": (1.0, 0.0, 1108.5, -11.58),
        "font_size": 11.58,
        "lines_count": 3,
        "placed_lines": [SimpleNamespace(line_width_px=520.0, baseline_y=10.0, atoms=[1])],
        "formatted_text": "Не ты ли говорил,\rчто способен выдержать\rсияние солнца?",
        "features": {},
    }
    large_valid = {
        "rank": (0.45, 0.05, 5578.7, -22.75),
        "font_size": 22.75,
        "lines_count": 5,
        "placed_lines": [SimpleNamespace(line_width_px=760.0, baseline_y=10.0, atoms=[1])],
        "formatted_text": "Не ты ли\rговорил, что\rспособен вы-\rдержать сия-\rние солнца?",
        "features": {},
    }

    monkeypatch.setattr(text_form_service, "_estimate_font_size", lambda *args, **kwargs: 60.0)
    monkeypatch.setattr(text_form_service, "_preferred_line_count_for_layout", lambda *args, **kwargs: 4)
    monkeypatch.setattr(text_form_service, "_collect_layout_candidates", lambda *args, **kwargs: [ml_small, large_valid])
    monkeypatch.setattr(text_form_service, "_select_candidate_with_ml", lambda *args, **kwargs: ml_small)

    size, lines, success, _, formatted = text_form_service._fit_text_to_bubble(
        text="Не ты ли говорил, что способен выдержать сияние солнца?",
        poly=poly,
        style=style,
        font_path="fake.ttf",
        dpi=350.0,
        min_font_size=6.0,
        max_font_size=70.0,
        shape_class="speech",
        document_size=(2300, 30000),
    )

    assert success is True
    assert 14.0 <= size <= 16.0
    assert lines == 3
    assert formatted == ml_small["formatted_text"]


def test_fit_text_to_bubble_keeps_small_high_ppi_documents_on_default_selector(monkeypatch):
    poly = Polygon([(0.0, 0.0), (1105.0, 0.0), (1105.0, 849.0), (0.0, 849.0)])
    style = SimpleNamespace(font_name="Arial", font_size=24)

    ml_small = {
        "rank": (1.0, 0.0, 1108.5, -11.58),
        "font_size": 11.58,
        "lines_count": 3,
        "placed_lines": [SimpleNamespace(line_width_px=520.0, baseline_y=10.0, atoms=[1])],
        "formatted_text": "Не ты ли говорил,\rчто способен выдержать\rсияние солнца?",
        "features": {},
    }
    large_valid = {
        "rank": (0.45, 0.05, 5578.7, -22.75),
        "font_size": 22.75,
        "lines_count": 5,
        "placed_lines": [SimpleNamespace(line_width_px=760.0, baseline_y=10.0, atoms=[1])],
        "formatted_text": "Не ты ли\rговорил, что\rспособен вы-\rдержать сия-\rние солнца?",
        "features": {},
    }

    monkeypatch.setattr(text_form_service, "_estimate_font_size", lambda *args, **kwargs: 60.0)
    monkeypatch.setattr(text_form_service, "_preferred_line_count_for_layout", lambda *args, **kwargs: 4)
    monkeypatch.setattr(text_form_service, "_collect_layout_candidates", lambda *args, **kwargs: [ml_small, large_valid])
    monkeypatch.setattr(text_form_service, "_select_candidate_with_ml", lambda *args, **kwargs: ml_small)

    size, lines, success, _, formatted = text_form_service._fit_text_to_bubble(
        text="Не ты ли говорил, что способен выдержать сияние солнца?",
        poly=poly,
        style=style,
        font_path="fake.ttf",
        dpi=350.0,
        min_font_size=6.0,
        max_font_size=70.0,
        shape_class="speech",
        document_size=(1200, 1800),
    )

    assert success is True
    assert size == 12.0
    assert lines == 3
    assert formatted == ml_small["formatted_text"]


def test_large_document_font_selector_is_based_on_scan_width_not_chapter_height():
    assert text_form_service._uses_large_document_font_selector((720, 25000)) is False
    assert text_form_service._uses_large_document_font_selector((1200, 30000)) is False
    assert text_form_service._uses_large_document_font_selector((2300, 9000)) is True
    assert text_form_service._uses_large_document_font_selector((2300, 30000)) is True


def test_optical_center_y_from_polygon_prefers_main_body_over_bbox_center():
    poly = Polygon([
        (20.0, 0.0), (80.0, 0.0), (90.0, 20.0), (90.0, 60.0),
        (60.0, 60.0), (50.0, 100.0), (40.0, 60.0), (10.0, 60.0),
        (10.0, 20.0),
    ])
    center = text_form_service._optical_center_y_from_polygon(poly, 50.0)
    assert center < 48.0


def test_calculate_auto_centering_uses_mask_optical_center_for_cached_screams():
    bubble = BubbleData(
        id=77,
        class_id=0,
        class_name="screams",
        x=100,
        y=200,
        w=100,
        h=100,
        text_content="Меч, поглощающий магию!",
        text_safe_polygon=[
            [120.0, 200.0], [180.0, 200.0], [190.0, 220.0], [190.0, 260.0],
            [160.0, 260.0], [150.0, 300.0], [140.0, 260.0], [110.0, 260.0], [110.0, 220.0],
        ],
    )
    bubble.computed_font_size = 24.0
    bubble._placed_lines = [
        SimpleNamespace(
            baseline_y=40.0,
            atoms=[SimpleNamespace(is_space=False, vertical_extents=(18.0, -4.0))],
        ),
        SimpleNamespace(
            baseline_y=62.0,
            atoms=[SimpleNamespace(is_space=False, vertical_extents=(18.0, -4.0))],
        ),
    ]
    bubble._layout_asc_px = 18.0
    bubble._layout_desc_px = -4.0
    bubble._layout_metric_asc_px = 16.0

    processed = text_form_service.calculate_auto_centering(
        bubbles=[bubble],
        preset_manager=None,
        current_preset_name="Default",
        dpi=72.0,
    )

    assert processed == 1
    assert bubble.auto_centered_coords is not None


def test_background_size_is_expanded_after_form_selection(monkeypatch):
    poly = Polygon([(0.0, 0.0), (100.0, 0.0), (100.0, 100.0), (0.0, 100.0)])
    style = SimpleNamespace(
        font_name="Arial",
        font_size=24,
        leading=None,
        justification="center",
        tracking=0,
        horizontal_scale=100,
        vertical_scale=100,
        faux_bold=False,
        faux_italic=False,
        all_caps=False,
        small_caps=False,
        ligatures=True,
        contextual_alternates=False,
    )

    monkeypatch.setattr(text_form_service, "_estimate_font_size", lambda *args, **kwargs: 10.0)
    monkeypatch.setattr(text_form_service, "_preferred_line_count_for_layout", lambda *args, **kwargs: 2)
    monkeypatch.setattr(text_form_service, "_reconstruct_text", lambda *args, **kwargs: "alpha\rbeta")

    def fake_try_layout(text, poly_arg, style_arg, font_path, font_size, dpi, shape_class="speech"):
        del text, style_arg, font_path, dpi, shape_class
        assert poly_arg.equals(poly)
        if font_size <= 18.0:
            leading = font_size * 1.2
            placed = [
                SimpleNamespace(baseline_y=20.0, start_x=5.0, line_width_px=font_size * 4.5, atoms=[1, 2]),
                SimpleNamespace(baseline_y=20.0 + leading, start_x=6.0, line_width_px=font_size * 5.0, atoms=[3, 4]),
            ]
            return True, 2, placed, "alpha beta"
        return False, 0, [], "alpha beta"

    monkeypatch.setattr(text_form_service, "_try_layout_at_size", fake_try_layout)

    size, lines, success, placed, formatted = text_form_service._fit_text_to_bubble(
        text="alpha beta",
        poly=poly,
        style=style,
        font_path="fake.ttf",
        dpi=72.0,
        min_font_size=6.0,
        max_font_size=30.0,
        shape_class="background",
    )

    assert success is True
    assert lines == 2
    assert size > 17.5
    assert placed
    assert formatted == "alpha\rbeta"


def test_screams_shape_penalty_rejects_hourglass_center():
    ugly_lines = [
        SimpleNamespace(line_width_px=84.0, baseline_y=10.0, atoms=[1]),
        SimpleNamespace(line_width_px=40.0, baseline_y=24.0, atoms=[2]),
        SimpleNamespace(line_width_px=88.0, baseline_y=38.0, atoms=[3]),
    ]
    balanced_lines = [
        SimpleNamespace(line_width_px=82.0, baseline_y=10.0, atoms=[1]),
        SimpleNamespace(line_width_px=70.0, baseline_y=24.0, atoms=[2]),
        SimpleNamespace(line_width_px=86.0, baseline_y=38.0, atoms=[3]),
    ]

    ugly_penalty = text_form_service._shape_penalty_for_candidate(
        shape_class="screams",
        lines_count=3,
        placed_lines=ugly_lines,
        formatted_text="ЧТО?.. \rЭТИ\rСКОТЫ...",
        include_internal_score=False,
    )
    balanced_penalty = text_form_service._shape_penalty_for_candidate(
        shape_class="screams",
        lines_count=3,
        placed_lines=balanced_lines,
        formatted_text="ЧТО?.. \rЭТИ СКО-\rТЫ...",
        include_internal_score=False,
    )

    assert ugly_penalty > balanced_penalty


def test_square_uses_box_layout_profile():
    assert text_form_service._layout_profile_for_shape("square") == "box"


def test_square_shape_penalty_rejects_flat_first_line_and_short_tail():
    ugly_lines = [
        SimpleNamespace(line_width_px=184.0, baseline_y=10.0, atoms=[1]),
        SimpleNamespace(line_width_px=96.0, baseline_y=28.0, atoms=[2]),
    ]
    balanced_lines = [
        SimpleNamespace(line_width_px=142.0, baseline_y=10.0, atoms=[1]),
        SimpleNamespace(line_width_px=132.0, baseline_y=28.0, atoms=[2]),
    ]

    ugly_penalty = text_form_service._shape_penalty_for_candidate(
        shape_class="square",
        lines_count=2,
        placed_lines=ugly_lines,
        formatted_text="КОРОЛЕВСТВО КАМИЛЛА, КАК\rЯ МОГУ ЗАБЫТЬ?",
        include_internal_score=False,
    )
    balanced_penalty = text_form_service._shape_penalty_for_candidate(
        shape_class="square",
        lines_count=2,
        placed_lines=balanced_lines,
        formatted_text="ЮПИТЕР, РЕЙНА И\rЮПИТЕР-МЛАДШАЯ.",
        include_internal_score=False,
    )

    assert ugly_penalty > balanced_penalty


def test_square_uses_v2_ml_selector(monkeypatch):
    candidate = {
        "mode": "proportional_default",
        "font_size": 10.0,
        "lines_count": 2,
        "rank": (0.0, 0.0, 0.0, -10.0),
        "formatted_text": "ЮПИТЕР,\rМЛАДШАЯ.",
        "placed_lines": [SimpleNamespace(line_width_px=70.0, baseline_y=10.0, atoms=[1])],
        "features": {
            "font_size": 10.0,
            "lines_count": 2.0,
            "preferred_line_count": 2.0,
            "line_delta": 0.0,
            "heur_line_miss": 0.0,
            "heur_asymmetry": 0.0,
            "heur_shape_penalty": 0.0,
            "bubble_width": 120.0,
            "bubble_height": 90.0,
            "bubble_aspect": 1.33,
            "bubble_area": 10800.0,
            "chars_nonspace": 15.0,
            "words_count": 2.0,
            "longest_line_chars": 8.0,
            "avg_line_chars": 7.5,
            "hyphen_count": 0.0,
            "first_line_hyphen": 0.0,
            "short_inner_count": 0.0,
            "avg_fill": 0.72,
            "max_fill": 0.80,
            "vertical_fill": 0.60,
            "ratio_first": 0.82,
            "ratio_last": 0.79,
            "ratio_center": 0.80,
            "ratio_spread": 0.03,
            "ratio_max_jump": 0.03,
            "ratio_valley": 0.0,
        },
    }

    monkeypatch.setattr(text_form_service, "load_ranker_model", lambda: {"version": 2, "class_models": {"square": {"feature_names": [], "weights": [], "bias": 0.0}}})
    monkeypatch.setattr(text_form_service, "score_candidate", lambda *args, **kwargs: 1.0)

    selected = text_form_service._select_candidate_with_ml("square", [candidate])

    assert selected is candidate


def test_speech_prefers_three_lines_for_short_lead_in_phrase():
    poly = SimpleNamespace(bounds=(0.0, 0.0, 403.0, 308.0), area=403.0 * 308.0)
    predicted = text_form_service._preferred_line_count_for_layout(
        poly,
        "Ты не помнишь королевство Камилла?",
        "speech",
    )
    assert predicted == 3


def test_screams_prefers_more_lines_for_compact_exclamations():
    poly_small = SimpleNamespace(bounds=(0.0, 0.0, 453.0, 287.0), area=453.0 * 287.0)
    poly_mid = SimpleNamespace(bounds=(0.0, 0.0, 471.0, 301.0), area=471.0 * 301.0)

    predicted_small = text_form_service._preferred_line_count_for_layout(
        poly_small,
        "Меч, поглощающий магию!",
        "screams",
    )
    predicted_mid = text_form_service._preferred_line_count_for_layout(
        poly_mid,
        "Где он достал такую реликвию?!",
        "screams",
    )

    assert predicted_small == 2
    assert predicted_mid == 3


def test_run_form_uses_bbox_for_formula_estimate_when_mask_exists(monkeypatch):
    bubble = BubbleData(
        id=2,
        class_id=0,
        class_name="speech",
        x=100,
        y=200,
        w=120,
        h=80,
        text_content="hello world again",
        text_safe_polygon=[
            [120.0, 220.0],
            [180.0, 220.0],
            [180.0, 240.0],
            [120.0, 240.0],
        ],
    )

    seen = {}

    def fake_resolve_font_path(name):
        del name
        return "fake.ttf"

    def fake_fit_text_to_bubble(
        text,
        poly,
        style,
        font_path,
        dpi,
        min_font_size,
        max_font_size,
        shape_class,
        use_mask_area_ceiling=False,
        estimation_poly=None,
    ):
        del text, style, font_path, dpi, min_font_size, max_font_size, shape_class
        seen["layout_bounds"] = tuple(round(value, 2) for value in poly.bounds)
        seen["estimation_bounds"] = tuple(round(value, 2) for value in estimation_poly.bounds)
        seen["use_mask_area_ceiling"] = use_mask_area_ceiling
        return 22.0, 3, True, [
            SimpleNamespace(baseline_y=12.0, start_x=5.0, line_width_px=40.0, atoms=[1, 2]),
            SimpleNamespace(baseline_y=28.0, start_x=8.0, line_width_px=35.0, atoms=[3, 4]),
            SimpleNamespace(baseline_y=44.0, start_x=8.0, line_width_px=32.0, atoms=[5, 6]),
        ], "hello\rworld\ragain"

    monkeypatch.setattr(text_form_service, "_resolve_font_path", fake_resolve_font_path)
    monkeypatch.setattr(text_form_service, "_fit_text_to_bubble", fake_fit_text_to_bubble)

    processed, _ = text_form_service.run_form_for_bubbles(
        bubbles=[bubble],
        preset_manager=_FakePresetManager(),
        current_preset_name="Default",
        dpi=72.0,
    )

    assert processed == 1
    assert seen["layout_bounds"] == (20.0, 20.0, 80.0, 40.0)
    assert seen["estimation_bounds"] == (0.0, 0.0, 120.0, 80.0)
    assert seen["use_mask_area_ceiling"] is True
