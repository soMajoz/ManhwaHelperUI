import numpy as np

from application.services.exact_text_collision_service import ExactTextCollisionService, collision_storage_root
from experiments.exact_paragraph_run_atlas import ExactParagraphRunAtlas, ExactParagraphRunSpec
from experiments.exact_text_constraint_runtime import ExactTextConstraintRuntime, collision_key
from experiments.local_cooltype_api import FontFaceIdentity
from utils.font_registry import get_font_path


def _spec(text="A"):
    return ExactParagraphRunSpec(FontFaceIdentity.from_file(get_font_path("ArialMT")), "sharp", 20, 72, text, 10, 10, 1, 1, 8, 8, 24, "left", phase_count=2)


def _runtime():
    spec = _spec(); phases = {phase: np.zeros((10, 10), dtype=np.uint8) for phase in range(2)}
    phases[0][3:7, 2:8] = 255; phases[1][3:7, 2:8] = 255
    atlas = ExactParagraphRunAtlas(spec, phases)
    return ExactTextConstraintRuntime((atlas,), eligible_request_keys=(collision_key(spec),))


def test_exact_service_replaces_scratch_measurement_with_local_mask(tmp_path):
    service = ExactTextCollisionService(None, tmp_path, runtime=_runtime())
    result = service.route_and_shrink(_spec(), y=10, h=12)
    assert result["applied"] and result["mode"] == "exact_text_collision_frame"
    assert result["ink_height"] == 4 and result["h"] == 6 and result["y"] == 13


def test_exact_service_ignores_thin_descenders_for_alt_drag_height(tmp_path):
    spec = _spec()
    phases = {phase: np.zeros((10, 10), dtype=np.uint8) for phase in range(2)}
    for phase in phases:
        phases[phase][2:6, 2:8] = 255   # glyph body: six pixels wide
        phases[phase][6:9, 4] = 255     # a thin hanging foot/descender
    runtime = ExactTextConstraintRuntime(
        (ExactParagraphRunAtlas(spec, phases),), eligible_request_keys=(collision_key(spec),)
    )
    result = ExactTextCollisionService(None, tmp_path, runtime=runtime).route_and_shrink(spec, y=0, h=10)

    assert result["applied"] is True
    assert result["ink_height"] == 4
    assert (result["y"], result["h"]) == (2.0, 6.0)


def test_exact_service_keeps_all_rows_for_an_entirely_thin_glyph(tmp_path):
    spec = _spec()
    phases = {phase: np.zeros((10, 10), dtype=np.uint8) for phase in range(2)}
    for phase in phases:
        phases[phase][2:8, 4] = 255
    runtime = ExactTextConstraintRuntime(
        (ExactParagraphRunAtlas(spec, phases),), eligible_request_keys=(collision_key(spec),)
    )
    result = ExactTextCollisionService(None, tmp_path, runtime=runtime).route_and_shrink(spec, y=0, h=12)

    assert result["applied"] is True and result["ink_height"] == 6


def test_exact_service_excludes_a_font_measured_descender_not_just_thin_tail(tmp_path):
    spec = _spec("y")
    phases = {phase: np.zeros((10, 10), dtype=np.uint8) for phase in range(2)}
    for phase in phases:
        phases[phase][1:9, 2:8] = 255
    runtime = ExactTextConstraintRuntime(
        (ExactParagraphRunAtlas(spec, phases),), eligible_request_keys=(collision_key(spec),)
    )
    result = ExactTextCollisionService(None, tmp_path, runtime=runtime).route_and_shrink(spec, y=0, h=12)

    # ArialMT's outline descender at 20pt/72dpi removes four bottom pixels.
    assert result["applied"] is True and result["ink_height"] == 4


def test_exact_service_centers_special_punctuation_from_visual_mask(tmp_path):
    service = ExactTextCollisionService(None, tmp_path, runtime=_runtime())
    result = service.route_and_center_detection(_spec(), y=10, h=20)

    assert result["applied"] is True
    assert result["mode"] == "exact_detection_center"
    assert result["center_rel_px"] == 4.0
    assert result["y"] == 16.0 and result["h"] == 20.0


def test_collision_storage_uses_existing_workspace_and_migrates_typo(tmp_path):
    legacy_request = tmp_path / ".manhwa_helper" / "text_collision" / "requests" / "run.json"
    legacy_request.parent.mkdir(parents=True)
    legacy_request.write_text('{"request": "keep"}', encoding="utf-8")

    root = collision_storage_root(tmp_path)

    assert root == tmp_path / ".manhwahelper" / "text_collision"
    assert (root / "requests" / "run.json").read_text(encoding="utf-8") == '{"request": "keep"}'
    assert not (tmp_path / ".manhwa_helper").exists()


def test_exact_service_queues_unknown_run_without_a_photoshop_fallback(tmp_path):
    service = ExactTextCollisionService(None, tmp_path, runtime=_runtime())
    result = service.route_and_shrink(_spec("B"), y=10, h=12)
    assert result["action"] == "queue_offline_exact_paragraph_run_calibration"
    assert not result["applied"] and len(list(tmp_path.glob("*.json"))) == 1


def test_exact_service_recovers_from_a_corrupted_catalog_by_queuing(tmp_path):
    catalog = tmp_path / "catalog.json"
    catalog.write_text("this is not json", encoding="utf-8")

    service = ExactTextCollisionService(catalog, tmp_path / "requests")
    result = service.route_and_shrink(_spec(), y=10, h=12)

    assert result["action"] == "queue_offline_exact_paragraph_run_calibration"
    assert not result["applied"]
    assert len(list((tmp_path / "requests").glob("*.json"))) == 1


def test_exact_service_validates_the_known_mask_against_its_frame(tmp_path):
    spec = ExactParagraphRunSpec(
        FontFaceIdentity.from_file(get_font_path("ArialMT")), "sharp", 20, 72,
        "A", 10, 10, 0, 0, 4, 10, 24, "left", phase_count=2,
    )
    phases = {phase: np.zeros((10, 10), dtype=np.uint8) for phase in range(2)}
    phases[0][3:7, 2:8] = 255
    phases[1][3:7, 2:8] = 255
    runtime = ExactTextConstraintRuntime(
        (ExactParagraphRunAtlas(spec, phases),), eligible_request_keys=(collision_key(spec),)
    )
    service = ExactTextCollisionService(None, tmp_path, runtime=runtime)
    result = service.route_and_validate_frame(spec)
    assert result["action"] == "use_exact_text_mask"
    assert result["validated"] is False and result["outside_pixels"] == 16


def test_exact_service_validates_the_known_mask_against_a_safe_polygon(tmp_path):
    spec = ExactParagraphRunSpec(
        FontFaceIdentity.from_file(get_font_path("ArialMT")), "sharp", 20, 72,
        "A", 10, 10, 0, 0, 10, 10, 24, "left", phase_count=2,
    )
    phases = {phase: np.zeros((10, 10), dtype=np.uint8) for phase in range(2)}
    phases[0][3:7, 2:8] = 255
    phases[1][3:7, 2:8] = 255
    runtime = ExactTextConstraintRuntime(
        (ExactParagraphRunAtlas(spec, phases),), eligible_request_keys=(collision_key(spec),)
    )
    service = ExactTextCollisionService(None, tmp_path, runtime=runtime)

    inside = service.route_and_validate_safe_polygon(
        spec, [(0, 0), (9, 0), (9, 9), (0, 9)], origin_x=0, origin_y=0,
    )
    outside = service.route_and_validate_safe_polygon(
        spec, [(0, 0), (3, 0), (3, 9), (0, 9)], origin_x=0, origin_y=0,
    )
    assert inside["validated"] is True
    assert outside["validated"] is False and outside["outside_pixels"] == 16


def test_exact_service_fails_closed_when_safe_polygon_is_malformed(tmp_path):
    spec = ExactParagraphRunSpec(
        FontFaceIdentity.from_file(get_font_path("ArialMT")), "sharp", 20, 72,
        "A", 10, 10, 0, 0, 10, 10, 24, "left", phase_count=2,
    )
    phases = {phase: np.zeros((10, 10), dtype=np.uint8) for phase in range(2)}
    phases[0][3:7, 2:8] = 255
    phases[1][3:7, 2:8] = 255
    runtime = ExactTextConstraintRuntime(
        (ExactParagraphRunAtlas(spec, phases),), eligible_request_keys=(collision_key(spec),)
    )
    result = ExactTextCollisionService(None, tmp_path, runtime=runtime).route_and_validate_safe_polygon(
        spec, [(0, 0), (1, 1)], origin_x=0, origin_y=0,
    )
    assert result["validated"] is False
    assert result["reason"] == "safe_polygon_validation_failed:ValueError"
